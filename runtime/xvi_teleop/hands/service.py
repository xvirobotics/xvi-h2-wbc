"""Independent dual-hand supervisor wired to real ``runtime/hands/hand_backend.py`` (Wuji Hand 2).

Uses the repository's battle-tested ``HandBackend`` (``wuji_sdk 2026.11.9``
``Wuji Hand 2`` position-mode contract: serial verification, handedness readback,
firmware >= 3.0.0 check, 25% effort cap, readback-seeded ``JointRamp``, fresh
diagnostic lease checks, and fenced ``emergency_stop`` / ``disable`` teardown).
"""

from __future__ import annotations

from collections.abc import Callable
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np

from xvi_teleop.adapters.base import HandActuatorAdapter
from xvi_teleop.core.bus import XrSnapshot
from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.core.config import HandsConfig, HandSideConfig
from xvi_teleop.core.telemetry import HandsTelemetry, SingleHandTelemetry
from xvi_teleop.hands.mapping import DualHandMapper, HandBoundsProfile


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_bounds_path(side: str) -> Path:
    return _repo_root() / "runtime/hands" / f"bounds_{side}.json"


# Retry interval for an offline/faulted real hand. Each attempt scans USB and arms
# the hand inside the 50 Hz head+hands loop, so retrying every tick would stall
# neck control (150 ms watchdog) whenever a hand is unplugged.
RECONNECT_BACKOFF_NS = 2_000_000_000

# Each real hand gets its own I/O thread (connect, 100 Hz step/hold, close), so a slow
# USB scan or arm of one hand never stalls the head loop or starves the other hand.
HAND_IO_PERIOD_S = 0.01
# JointRamp refuses dt > 50 ms. The ramp state is the last command, which the enabled
# hand has been holding (feedback verifies Enabled every step), so after a scheduler
# gap we continue from it with dt clamped: the command moves at most speed * 50 ms.
MAX_RAMP_DT_S = 0.05
HAND_THREAD_JOIN_S = 15.0


# wuji_sdk 2026.11.9 holds the GIL for the whole of SdkManager.connect() (USB + UDP
# scan, then bridge retries): ~5.3 s for a missing hand, and scan() alone ~1.25 s
# on Jetson AGX Thor. Every thread of this process (head loop, the other
# hand, workbench) freezes meanwhile, so a failed SDK connect is retried slowly.
# H2 Wuji2 hands are on Ethernet (192.168.124.x), so presence cannot be read from
# sysfs. Leave a missing hand out with HANDS_SIDES instead of letting it retry.
SDK_CONNECT_BACKOFF_NS = 15_000_000_000


def _log(msg: str) -> None:
    print(f"[hands] {msg}", flush=True)


def _is_disconnect_error(exc: Exception) -> bool:
    """Returns True for transient link/power drop faults safe to auto-reconnect."""
    msg = str(exc).lower()
    if any(
        k in msg
        for k in ("joint fault", "outside", "not enabled", "readback mismatch", "soft limit")
    ):
        return False
    return any(
        k in msg
        for k in (
            "device disconnected",
            "heartbeat timeout",
            "disconnected",
            "timed out",
            "timeout",
            "connection reset",
            "stale hand feedback",
            "hand clock reset",
            "sdk stream backlog cannot be drained",
            "complete fresh feedback unavailable",
        )
    )


def _discover_hand_ip(side: str, serial: str) -> str | None:
    """Best-effort non-blocking IP discovery for Ethernet Wuji2 hands."""
    env_ip = os.environ.get(f"XVI_WUJI_{side.upper()}_IP", "").strip()
    if env_ip:
        return env_ip
    try:
        out = subprocess.run(
            [
                (
                    os.path.expanduser("~/.local/bin/wuji")
                    if os.path.exists(os.path.expanduser("~/.local/bin/wuji"))
                    else "wuji"
                ),
                "device",
                "list",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        ).stdout
        for line in out.splitlines():
            if serial and serial in line:
                for token in line.replace("│", " ").replace("┆", " ").split():
                    if token.startswith("udp://") and ":" in token[6:]:
                        return token[6:].split(":", 1)[0]
    except Exception:
        pass
    return None


def _ping_reachable(ip: str) -> bool:
    """GIL-free 1s ICMP probe so unplugged Ethernet hands never stall SdkManager.connect()."""
    try:
        res = subprocess.run(
            ["ping", "-c", "1", "-W", "1", ip],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _wuji_session_lock_path() -> Path:
    """Same exclusive lock file ``./h2wbc teleop wuji live`` takes (``runtime/cli/host.py`` default)."""
    override = os.environ.get("XVI_WUJI_SESSION_LOCK", "").strip()
    if override:
        return Path(override)
    user = os.environ.get("USER") or Path.home().name
    return Path(f"/tmp/xvi-h2-wbc-wuji-{user}.lock")


class MockHandAdapter:
    """In-memory ``HandActuatorAdapter`` for offline testing and dry runs."""

    def __init__(self, side: str, *, online: bool = True, fail_on_write: bool = False) -> None:
        self._side = side
        self._online = online
        self._fail_on_write = fail_on_write
        self._connected = False
        self.last_targets: tuple[float, ...] = ()
        self.write_count = 0
        self.hold_count = 0

    @property
    def side(self) -> str:
        return self._side

    @property
    def is_connected(self) -> bool:
        return self._connected and self._online

    def set_online(self, online: bool) -> None:
        self._online = online
        if not online:
            self._connected = False

    def connect(self) -> bool:
        if not self._online:
            self._connected = False
            return False
        self._connected = True
        return True

    def write_joint_targets(self, targets_rad: Sequence[float] | None) -> None:
        if not self.is_connected or self._fail_on_write:
            self._connected = False
            raise OSError(f"Mock {self._side} hand offline")
        if targets_rad is None:
            self.hold_count += 1
            return
        if len(targets_rad) != 20:
            raise ValueError(f"Expected 20 joint targets, got {len(targets_rad)}")
        self.last_targets = tuple(float(v) for v in targets_rad)
        self.write_count += 1

    def close(self) -> None:
        self._connected = False


class Wuji2HandAdapter:
    """Real hardware adapter wired directly to ``runtime/hands/hand_backend.py`` (``Wuji Hand 2``).

    Implements the verified Thor Position-mode lifecycle from
    ``integration/hand_follow.py`` and ``runtime/hands/hand_backend.py``:
    - Connects via ``sdk.SdkManager.instance()`` with explicit serial & handedness check.
    - Verifies ``bounds_{left,right}.json`` ``joint_order`` and intersects firmware soft limits.
    - Verifies firmware >= 3.0.0, switches to ``ControlMode.Position`` (restoring on close).
    - Scales all 20 position-mode effort limits by ``torque_fraction`` (default 0.25).
    - Seeds ``JointRamp`` bumplessly from readback ``q`` before ``hand.enable()``.
    - Verifies fresh joint state & diagnostic leases on every step.
    - Runs fenced ``stop()`` + effort/mode restore + disconnect on close or fault.
    """

    def __init__(
        self,
        side: str,
        config: HandSideConfig,
        *,
        max_speed_rad_s: float = 0.5,
        torque_fraction: float = 0.25,
        sdk: Any | None = None,
        manager: Any | None = None,
        require_permit: Callable[[], None] | None = None,
    ) -> None:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if not 0.1 <= torque_fraction <= 1.0:
            raise ValueError("torque_fraction must be within [0.1, 1.0]")
        self._side = side
        self._config = config
        self._max_speed = float(max_speed_rad_s)
        self._torque_fraction = float(torque_fraction)
        self._factory_effort: list[float] | None = None
        self._peer_ip: str | None = (
            os.environ.get(f"XVI_WUJI_{side.upper()}_IP", "").strip() or None
        )
        self._injected_sdk = sdk
        self._injected_manager = manager
        self._require_permit = require_permit or (lambda: None)
        self._backend: Any = None
        self._restore_mode: Any = None
        self._arm_receipt: dict[str, Any] = {}
        self._last_error = ""
        self._abort: threading.Event | None = None
        self.sdk_attempted = False
        self.gap_count = 0
        self.max_gap_s = 0.0
        self.last_stop_receipt: dict[str, Any] | None = None

    def set_abort_event(self, event: threading.Event | None) -> None:
        """While ``event`` is set, connect/arm aborts at its next permit check."""
        self._abort = event

    def _permit(self) -> None:
        if self._abort is not None and self._abort.is_set():
            raise RuntimeError(f"{self._side} hand supervisor stopping")
        self._require_permit()

    @property
    def side(self) -> str:
        return self._side

    @property
    def is_connected(self) -> bool:
        return self._backend is not None and bool(getattr(self._backend, "armed", False))

    @property
    def arm_receipt(self) -> dict[str, Any]:
        return dict(self._arm_receipt)

    @property
    def last_error(self) -> str:
        return self._last_error

    def _resolve_bounds_path(self) -> Path:
        if self._config.bounds_path:
            return Path(self._config.bounds_path)
        return _default_bounds_path(self._side)

    def _import_hand_modules(self) -> tuple[Any, Any, Any]:
        root = _repo_root()
        hand_dir = root / "runtime/hands"
        wuji_override = os.environ.get("XVI_WUJI_PKG_DIR", "").strip()
        wuji_dirs = (
            [Path(wuji_override)]
            if wuji_override
            else [root / ".deps/wuji_sdk", root / "third_party/wuji_x86_64"]
        )
        for extra in (hand_dir, hand_dir / "src", *wuji_dirs):
            path_str = str(extra)
            if extra.is_dir() and path_str not in sys.path:
                sys.path.insert(0, path_str)
        import hand_adapter  # type: ignore[import-not-found]
        import hand_backend  # type: ignore[import-not-found]

        sdk = self._injected_sdk
        if sdk is None:
            import wuji_sdk  # type: ignore[import-not-found]

            sdk = wuji_sdk
        return hand_backend.HandBackend, hand_adapter.JointRamp, sdk

    @staticmethod
    def _intersect_firmware_soft_limits(backend: Any) -> tuple[np.ndarray, np.ndarray]:
        low = backend.low.copy()
        high = backend.high.copy()
        fingers = ("thumb", "index", "middle", "ring", "pinky")
        get_fn = getattr(backend.hand, "get", None)
        if not callable(get_fn):
            return low, high
        for i in range(20):
            resource = f"{fingers[i // 4]}/S{i % 4 + 1}"
            active = get_fn(resource + "/soft_limit_enabled")
            if active not in (0, 1):
                raise RuntimeError(f"Unreadable soft limit flag on {resource}")
            if active:
                lower = float(get_fn(resource + "/soft_pos_min"))
                upper = float(get_fn(resource + "/soft_pos_max"))
                if not np.isfinite([lower, upper]).all() or lower >= upper:
                    raise RuntimeError(f"Invalid firmware soft limit on {resource}")
                low[i] = max(low[i], lower)
                high[i] = min(high[i], upper)
        return low, high

    def connect(self) -> bool:
        """Connects, verifies handedness/bounds/firmware, and arms Wuji Hand 2."""
        if not self._config.enabled:
            self._last_error = f"{self._side} hand disabled"
            return False
        if not self._config.serial:
            self._last_error = f"{self._side} hand serial not configured"
            return False

        self.sdk_attempted = False
        bounds_path = self._resolve_bounds_path()
        try:
            HandBoundsProfile.from_file(bounds_path, expected_side=self._side)
            backend_cls, joint_ramp_cls, sdk = self._import_hand_modules()
            manager = (
                self._injected_manager
                if self._injected_manager is not None
                else sdk.SdkManager.instance()
            )
            self._permit()
            self.sdk_attempted = True
            backend = backend_cls(manager, self._config.serial, self._side, str(bounds_path), sdk)
            # Match bare-hand gesture mode (integration/hand_follow.py): Warning-severity codes such as
            # 0x0007 Stall (AutoClear during contact/friction) and 0x0003 Enc1BitRate are logged
            # without disabling/latching the hand; Error/Critical/unknown faults still trip stop.
            _err_catalog: dict[int, dict[str, Any]] = {}
            _active_warnings: set[str] = set()
            _side_lbl = self._side

            def _check_joint_errors_allow_warnings(joints: Any) -> None:
                nonlocal _active_warnings
                describe = getattr(getattr(sdk, "WujiHand2", None), "describe_error", None)
                warnings_now: set[str] = set()
                for j in joints:
                    code = int(getattr(j, "error_code_current", 0) or 0)
                    if not code:
                        continue
                    if code not in _err_catalog:
                        info = describe(code) if callable(describe) else None
                        _err_catalog[code] = info if isinstance(info, dict) else {}
                    entry = _err_catalog[code]
                    lbl = (
                        f"NID {getattr(j, 'nid', '?')} 0x{code:04x} {entry.get('name', 'Unknown')}"
                    )
                    if entry.get("severity") != "Warning":
                        raise RuntimeError(f"device reports an active joint fault ({lbl})")
                    warnings_now.add(lbl)
                for lbl in sorted(warnings_now - _active_warnings):
                    print(f"[hands] {_side_lbl}: joint warning (continuing): {lbl}", flush=True)
                for lbl in sorted(_active_warnings - warnings_now):
                    print(f"[hands] {_side_lbl}: joint warning cleared: {lbl}", flush=True)
                _active_warnings = warnings_now

            backend.check_joint_errors = _check_joint_errors_allow_warnings
            self._backend = backend

            self._permit()
            q_init, _ = backend.wait_feedback(enabled=False, require_permit=self._permit)
            fw_str = str(backend.hand.info.firmware_version)
            if int(fw_str.split(".")[0]) < 3:
                raise RuntimeError(f"Position mode requires firmware >= 3.0.0, got {fw_str}")

            try:
                orig_mode = backend.hand.control_mode().get()
            except Exception as mode_exc:
                _log(
                    f"{self._side}: non-uniform control_mode on connect ({mode_exc}); forcing Position"
                )
                orig_mode = getattr(sdk.ControlMode, "Mit", None)
                backend.hand.control_mode().set(sdk.ControlMode.Position)
            if orig_mode != sdk.ControlMode.Position:
                self._restore_mode = orig_mode
                backend.hand.control_mode().set(sdk.ControlMode.Position)
            if backend.hand.control_mode().get() != sdk.ControlMode.Position:
                raise RuntimeError("Wuji Hand 2 control_mode Position readback mismatch")

            effort = list(backend.hand.effort_limit().get())
            if len(effort) != 20 or any(
                x is None or not np.isfinite(float(x)) or float(x) <= 0.0 for x in effort
            ):
                raise RuntimeError("Missing valid 20-DoF position effort limits")
            if self._factory_effort is None:
                self._factory_effort = [float(x) for x in effort]
            base_effort = self._factory_effort
            backend.original_effort = list(base_effort)
            scaled_effort = [float(x) * self._torque_fraction for x in base_effort]
            self._permit()
            backend.hand.effort_limit().set(scaled_effort)
            observed = backend.hand.effort_limit().get()
            if len(observed) != 20 or not np.allclose(
                observed, scaled_effort, rtol=1e-5, atol=1e-6
            ):
                raise RuntimeError("Effort limit readback mismatch")

            lo, hi = self._intersect_firmware_soft_limits(backend)
            backend.low, backend.high = lo, hi
            q_init, _ = backend.wait_feedback(enabled=False, require_permit=self._permit)
            backend.ramp = joint_ramp_cls(
                np.clip(q_init[:, 0], lo, hi), lo, hi, speed=self._max_speed
            )
            backend.publisher = backend.hand.joint_command().publish()
            self._permit()
            backend.send(backend.ramp.q)
            backend.armed = True
            self._permit()
            backend.hand.enable()
            backend.wait_feedback(enabled=True, require_permit=self._permit)
            backend.last_step = time.monotonic()

            self._arm_receipt = {
                "serial_number": self._config.serial,
                "side": self._side,
                "firmware": fw_str,
                "effort_limits_nm": [float(v) for v in observed],
                "target_speed_limit_rad_s": self._max_speed,
                "first_target": backend.ramp.q.tolist(),
            }
            if self._injected_manager is None and self._peer_ip is None:
                self._peer_ip = _discover_hand_ip(self._side, self._config.serial)
            self._last_error = ""
            return True
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self.close()
            return False

    def write_joint_targets(self, targets_rad: Sequence[float] | None) -> None:
        """One position step: fresh Enabled/fault/limit feedback, ramp, send.

        ``None`` holds the last command (feedback is still checked every call), so
        a controller dropout never lets the ramp clock age into a fault.
        Same checks as ``HandBackend.step`` except dt is clamped (``MAX_RAMP_DT_S``).
        """
        if not self.is_connected:
            raise OSError(f"Wuji2 {self._side} hand not armed")
        if targets_rad is not None and len(targets_rad) != 20:
            raise ValueError(f"Expected 20 Wuji2 joint targets, got {len(targets_rad)}")
        backend = self._backend
        try:
            now = time.monotonic()
            backend.feedback(now, enabled=True)
            gap = now - backend.last_step
            if gap > MAX_RAMP_DT_S:
                self.gap_count += 1
                self.max_gap_s = max(self.max_gap_s, gap)
            dt = min(max(gap, 1e-4), MAX_RAMP_DT_S)
            q = backend.ramp.step(None if targets_rad is None else list(targets_rad), dt)
            self._permit()
            backend.send(q)
            backend.last_step = now
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self.close()
            raise OSError(f"Wuji2 {self._side} step failed: {exc}") from exc

    def close(self) -> None:
        """Executes fenced disable/emergency-stop, restores mode & effort, and disconnects."""
        backend, self._backend = self._backend, None
        if backend is None:
            return
        try:
            was_armed = bool(getattr(backend, "armed", False))
            receipt = backend.stop(emergency=False)
            if was_armed and not receipt.get("stop_confirmed"):
                receipt = backend.stop(emergency=True)
            if was_armed:
                self.last_stop_receipt = dict(receipt)
            if self._restore_mode is not None:
                try:
                    backend.hand.control_mode().set(self._restore_mode)
                finally:
                    self._restore_mode = None
        finally:
            for stream in (getattr(backend, "states", None), getattr(backend, "diags", None)):
                if stream is not None and getattr(stream, "sub", None) is not None:
                    try:
                        stream.sub.close()
                    except Exception:
                        pass
            pub = getattr(backend, "publisher", None)
            if pub is not None:
                try:
                    pub.close()
                except Exception:
                    pass
            try:
                backend.hand.disconnect()
            except Exception:
                pass


class _HandIo:
    """Owns all hardware I/O for one hand: lock-gated backed-off connect, step/hold, close.

    Threaded mode (real hands): ``run`` ticks at ``HAND_IO_PERIOD_S`` in its own thread
    and closes the adapter in that same thread. Sync mode (mocks/tests): the
    supervisor calls ``tick`` from ``step``.
    """

    def __init__(self, sup: DualHandSupervisor, side: str) -> None:
        self.sup = sup
        self.side = side
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._target: tuple[float, ...] | None = None
        self._target_ns = 0
        self._seed: list[float] | None = None
        self._logged_error = ""
        self._logged_gaps = 0
        # A joint/safety fault after the hand was armed is latched until restart.
        # Transient cable/power disconnect clears into auto-reconnect mode instead.
        self.latched = ""
        self._awaiting_replug = False
        adapter = sup._adapters[side]
        if isinstance(adapter, Wuji2HandAdapter):
            adapter.set_abort_event(self.stop_event)

    def post(self, targets: tuple[float, ...] | None, now_ns: int) -> None:
        with self._lock:
            self._target, self._target_ns = targets, now_ns

    def take_seed(self) -> list[float] | None:
        with self._lock:
            seed, self._seed = self._seed, None
        return seed

    def _latest(self, now_ns: int) -> tuple[float, ...] | None:
        with self._lock:
            target, stamp = self._target, self._target_ns
        if target is None:
            return None
        # A dead control loop stops posting: hold instead of chasing an old target.
        if now_ns - stamp > self.sup._config.stale_timeout_ms * 1_000_000:
            return None
        return target

    def _set_error(self, err: str) -> None:
        self.sup._last_error[self.side] = err
        if err and err != self._logged_error:
            _log(f"{self.side}: {err}")
        self._logged_error = err

    def connect_if_needed(self, now_ns: int) -> bool:
        adapter = self.sup._adapters[self.side]
        if adapter.is_connected:
            return True
        if self.latched:
            return False
        if self.stop_event.is_set():
            return False
        if (
            self._awaiting_replug
            and isinstance(adapter, Wuji2HandAdapter)
            and adapter._injected_manager is None
        ):
            if now_ns < self.sup._next_connect_ns[self.side]:
                return False
            peer_ip = adapter._peer_ip
            if peer_ip:
                if not _ping_reachable(peer_ip):
                    self.sup._next_connect_ns[self.side] = now_ns + RECONNECT_BACKOFF_NS
                    return False
                if self.stop_event.wait(0.6):
                    return False
        if not self.sup._try_connect(self.side, now_ns):
            return False
        if self._awaiting_replug:
            self._awaiting_replug = False
            _log(f"{self.side}: RECONNECTED after cable/link drop")
        if isinstance(adapter, Wuji2HandAdapter):
            receipt = adapter.arm_receipt
            first = receipt.get("first_target")
            if isinstance(first, list) and len(first) == 20:
                with self._lock:
                    self._seed = list(first)
            effort = receipt.get("effort_limits_nm") or []
            _log(
                f"{self.side}: ARMED sn={receipt.get('serial_number')} "
                f"fw={receipt.get('firmware')} speed={receipt.get('target_speed_limit_rad_s')} rad/s "
                f"effort_max={max(effort) if effort else 'n/a'} Nm"
            )
        self._set_error("")
        return True

    def tick(self, now_ns: int) -> None:
        adapter = self.sup._adapters[self.side]
        if not self.connect_if_needed(now_ns):
            return
        try:
            adapter.write_joint_targets(self._latest(now_ns))
            self._set_error("")
        except Exception as exc:  # adapter already ran its fenced stop on step faults
            if self.stop_event.is_set():
                return  # shutting down: close_adapter() reports the stop receipt
            if not adapter.is_connected:
                if _is_disconnect_error(exc):
                    self._awaiting_replug = True
                    self.sup._next_connect_ns[self.side] = now_ns + RECONNECT_BACKOFF_NS
                    self._set_error(
                        f"DISCONNECTED (auto-reconnecting when replugged): {type(exc).__name__}: {exc}"
                    )
                else:
                    self.latched = f"{type(exc).__name__}: {exc}"
                    self._set_error(
                        f"LATCHED (hand disabled; restart holo to re-arm): {self.latched}"
                    )
            else:
                self._set_error(f"{type(exc).__name__}: {exc}")
        gaps = getattr(adapter, "gap_count", 0)
        if gaps > self._logged_gaps:
            if self._logged_gaps == 0 or gaps % 50 == 0:
                _log(
                    f"{self.side}: hand I/O scheduler gap x{gaps}, max "
                    f"{getattr(adapter, 'max_gap_s', 0.0) * 1000:.0f} ms (command step clamped)"
                )
            self._logged_gaps = gaps

    def run(self) -> None:
        next_t = time.monotonic()
        try:
            while not self.stop_event.is_set():
                try:
                    self.tick(self.sup._clock.monotonic_ns())
                except Exception as exc:  # never let the hand thread die silently
                    self._set_error(f"{type(exc).__name__}: {exc}")
                next_t += HAND_IO_PERIOD_S
                delay = next_t - time.monotonic()
                if delay <= 0.0:
                    next_t = time.monotonic()
                    delay = 0.0
                self.stop_event.wait(delay)
        finally:
            self.close_adapter()

    def close_adapter(self) -> None:
        adapter = self.sup._adapters[self.side]
        try:
            adapter.close()
        except Exception as exc:
            _log(f"{self.side}: close error {type(exc).__name__}: {exc}")
        receipt = getattr(adapter, "last_stop_receipt", None)
        if receipt is not None:
            _log(
                f"{self.side}: STOPPED stop_confirmed={receipt.get('stop_confirmed')} "
                f"errors={receipt.get('errors')}"
            )
            adapter.last_stop_receipt = None


class DualHandSupervisor:
    """Supervises left and right Wuji2 hands independently with stale-safe hold.

    If one hand is disconnected or faults mid-session, only that side transitions
    to ``online=False`` while the remaining healthy hand continues operating.

    ``step`` (called from the 50 Hz head+hands loop) only maps controller input to
    targets. Hardware I/O for real Wuji2 hands runs in one thread per hand
    (``threaded_io``, default when any adapter is a ``Wuji2HandAdapter``); it steps
    every ``HAND_IO_PERIOD_S`` and holds (still verifying feedback) when the
    controller is stale.
    """

    def __init__(
        self,
        config: HandsConfig,
        *,
        left_adapter: HandActuatorAdapter | None = None,
        right_adapter: HandActuatorAdapter | None = None,
        clock: Clock | None = None,
        threaded_io: bool | None = None,
    ) -> None:
        self._config = config
        self._clock: Clock = clock or SystemClock()
        self._mapper = DualHandMapper(
            profile=config.profile,
            max_speed_rad_s=config.max_speed_rad_s,
        )
        self._adapters: dict[str, HandActuatorAdapter] = {
            "left": left_adapter
            or Wuji2HandAdapter(
                "left",
                config.left,
                max_speed_rad_s=config.max_speed_rad_s,
                torque_fraction=config.torque_fraction,
            ),
            "right": right_adapter
            or Wuji2HandAdapter(
                "right",
                config.right,
                max_speed_rad_s=config.max_speed_rad_s,
                torque_fraction=config.torque_fraction,
            ),
        }
        if threaded_io is None:
            threaded_io = any(isinstance(a, Wuji2HandAdapter) for a in self._adapters.values())
        self._threaded = bool(threaded_io)
        self._side_enabled = {"left": config.left.enabled, "right": config.right.enabled}
        self._last_error: dict[str, str] = {"left": "", "right": ""}
        self._map_error: dict[str, str] = {"left": "", "right": ""}
        self._last_step_ns: int = 0
        self._last_valid_ctrl_ns: int = 0
        self._prev_stick_click: bool = True  # Require release before first toggle edge.
        # Right stick X is also PLANNER turning in ./h2wbc teleop body, and the passive XR hook
        # keeps its last value while the manager stops reading it (POSE): thumb sweep
        # is opt-in only.
        self._thumb_sweep = os.environ.get("XVI_HANDS_THUMB_SWEEP", "") == "1"
        self._last_telemetry = HandsTelemetry(enabled=config.enabled, profile=config.profile)
        self._session_lock_fd: int | None = None
        self._session_lock_guard = threading.Lock()
        self._next_connect_ns: dict[str, int] = {"left": 0, "right": 0}
        self._io = {side: _HandIo(self, side) for side in ("left", "right")}
        self._closed = False

    def _side_active(self, side: str) -> bool:
        return self._config.enabled and self._side_enabled[side]

    def _needs_session_lock(self, side: str) -> bool:
        return isinstance(self._adapters[side], Wuji2HandAdapter)

    def _acquire_session_lock(self) -> str:
        """Takes the Wuji2 session lock shared with ``./h2wbc teleop wuji live``.

        Returns ``""`` on success, otherwise a human-readable error. Never blocks.
        """
        with self._session_lock_guard:
            if self._session_lock_fd is not None:
                return ""
            path = _wuji_session_lock_path()
            try:
                fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
            except OSError as exc:
                return f"cannot open Wuji2 session lock {path}: {exc}"
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                return f"Wuji2 hands owned by another session (lock {path}, e.g. ./h2wbc teleop wuji live)"
            self._session_lock_fd = fd
            return ""

    def _release_session_lock(self) -> None:
        with self._session_lock_guard:
            fd, self._session_lock_fd = self._session_lock_fd, None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _try_connect(self, side: str, now_ns: int) -> bool:
        """Lock-gated, backoff-limited connect attempt for one side."""
        adapter = self._adapters[side]
        if now_ns < self._next_connect_ns[side]:
            return False
        if self._needs_session_lock(side):
            lock_err = self._acquire_session_lock()
            if lock_err:
                self._io[side]._set_error(lock_err)
                self._next_connect_ns[side] = now_ns + RECONNECT_BACKOFF_NS
                return False
        ok = adapter.connect()
        if not ok:
            err = getattr(adapter, "last_error", "")
            self._io[side]._set_error(err or f"{side} hand offline")
            slow = bool(getattr(adapter, "sdk_attempted", False))
            self._next_connect_ns[side] = now_ns + (
                SDK_CONNECT_BACKOFF_NS if slow else RECONNECT_BACKOFF_NS
            )
        return ok

    @property
    def thumb_posture(self) -> str:
        return self._mapper.thumb_posture

    @property
    def threaded_io(self) -> bool:
        return self._threaded

    def connect_all(self) -> dict[str, bool]:
        """Sync mode: one connect attempt per enabled hand. Threaded mode: starts the
        per-hand I/O threads (non-blocking) and returns the current connection state."""
        status: dict[str, bool] = {}
        for side in ("left", "right"):
            io = self._io[side]
            if not self._side_active(side) or self._closed:
                status[side] = False
                continue
            if self._threaded:
                if io.thread is None:
                    io.thread = threading.Thread(
                        target=io.run, name=f"wuji2-{side}-io", daemon=True
                    )
                    io.thread.start()
                status[side] = self._adapters[side].is_connected
            else:
                status[side] = io.connect_if_needed(self._clock.monotonic_ns())
                self._apply_seed(side)
        return status

    def _apply_seed(self, side: str) -> None:
        seed = self._io[side].take_seed()
        if seed is not None:
            self._mapper.seed_measured(side, seed)

    def set_profile(self, profile: str) -> None:
        """Switches active grasp profile safely at runtime."""
        self._mapper.set_profile(profile)

    def step(self, snapshot: XrSnapshot | None) -> HandsTelemetry:
        """Processes one control tick for both hands and returns ``HandsTelemetry``."""
        now_ns = self._clock.monotonic_ns()
        dt = (
            0.02
            if self._last_step_ns <= 0
            else max(0.0, min(0.1, (now_ns - self._last_step_ns) / 1e9))
        )
        self._last_step_ns = now_ns

        ctrl = snapshot.controller if (snapshot is not None and snapshot.controller_fresh) else None
        if ctrl is not None:
            self._last_valid_ctrl_ns = now_ns
            if ctrl.right_stick_click and not self._prev_stick_click:
                self._mapper.toggle_thumb_posture()
            self._prev_stick_click = bool(ctrl.right_stick_click)

        stale = (
            ctrl is None
            or self._last_valid_ctrl_ns <= 0
            or (now_ns - self._last_valid_ctrl_ns) > self._config.stale_timeout_ms * 1_000_000
        )

        side_states: dict[str, SingleHandTelemetry] = {}
        for side in ("left", "right"):
            enabled = self._side_active(side)
            adapter = self._adapters[side]
            io = self._io[side]
            trigger = (
                (ctrl.left_trigger if side == "left" else ctrl.right_trigger)
                if ctrl is not None
                else 0.0
            )
            grip = (
                (ctrl.left_grip if side == "left" else ctrl.right_grip) if ctrl is not None else 0.0
            )
            thumb_axis = (
                ctrl.right_stick_x
                if (ctrl is not None and side == "right" and self._thumb_sweep)
                else 0.0
            )

            mean_closure = 0.0
            if enabled:
                self._apply_seed(side)
                target: tuple[float, ...] | None = None
                if not stale and ctrl is not None:
                    try:
                        result = self._mapper.compute(
                            side, grip=grip, trigger=trigger, thumb_axis=thumb_axis, dt=dt
                        )
                        target = result.joints_rad
                        mean_closure = result.mean_closure
                        self._map_error[side] = ""
                    except Exception as exc:  # hold; never kill the head+hands loop
                        err = f"mapper {type(exc).__name__}: {exc}"
                        if err != self._map_error[side]:
                            _log(f"{side}: {err}")
                        self._map_error[side] = err
                if target is None:
                    prev = self._mapper.current_targets(side)
                    mean_closure = round(sum(max(0.0, v) for v in prev) / (20.0 * 1.2), 4)
                io.post(target, now_ns)
                if not self._threaded and not self._closed:
                    io.tick(now_ns)

            error = self._last_error[side] or self._map_error[side]
            side_states[side] = SingleHandTelemetry(
                side=side,
                enabled=enabled,
                connected=adapter.is_connected,
                online=adapter.is_connected and not error,
                stale=stale,
                profile=f"{self._mapper.profile}:{self._mapper.thumb_posture}",
                trigger=round(trigger, 4),
                grip=round(grip, 4),
                thumb_axis=round(thumb_axis, 4),
                mean_closure=mean_closure,
                last_error=error,
            )

        self._last_telemetry = HandsTelemetry(
            enabled=self._config.enabled,
            profile=self._mapper.profile,
            left=side_states["left"],
            right=side_states["right"],
        )
        return self._last_telemetry

    def close(self) -> None:
        """Stops I/O threads (aborting any in-progress arm), disables both hands, releases lock."""
        self._closed = True
        try:
            for io in self._io.values():
                io.stop_event.set()
            for side, io in self._io.items():
                th = io.thread
                if th is not None:
                    th.join(timeout=HAND_THREAD_JOIN_S)
                    if th.is_alive():
                        _log(
                            f"{side}: I/O thread did not exit in {HAND_THREAD_JOIN_S:.0f} s; closing from caller"
                        )
                        io.close_adapter()
                else:
                    io.close_adapter()
        finally:
            self._release_session_lock()

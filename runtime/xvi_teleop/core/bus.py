"""Single-SDK shared XR snapshot hub and ZMQ pub/sub transport.

XRoboToolkit's native SDK allows only one ``init()`` owner per host. This
module isolates SDK access behind ``SharedXrSdkHub`` and fans out validated
JSON snapshots over local ZMQ IPC (with ``CONFLATE=1``) while maintaining
independent monotonic freshness trackers for headset, controller, and body
streams.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Protocol, Sequence
import uuid

import zmq

from xvi_teleop.core.clock import Clock, FreshnessTracker, SystemClock
from xvi_teleop.core.telemetry import XrTelemetry

XR_SNAPSHOT_SCHEMA = "xvi.xr-snapshot/1"


class XrSdkLike(Protocol):
    """Minimal duck-typed interface matching ``xrobotoolkit_sdk``."""

    def get_time_stamp_ns(self) -> int: ...

    def get_headset_pose(self) -> list[float] | tuple[float, ...]: ...

    def get_left_trigger(self) -> float: ...

    def get_left_grip(self) -> float: ...

    def get_right_trigger(self) -> float: ...

    def get_right_grip(self) -> float: ...

    def get_right_axis(self) -> list[float] | tuple[float, ...]: ...


@dataclass(frozen=True)
class XrHeadsetSample:
    """Validated headset pose sample in OpenXR XYZW quaternion convention."""

    source_stamp_ns: int
    observed_monotonic_ns: int
    position_xyz: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]


@dataclass(frozen=True)
class XrControllerSample:
    """Validated dual-controller trigger/grip/stick sample."""

    source_stamp_ns: int
    observed_monotonic_ns: int
    left_trigger: float
    left_grip: float
    right_trigger: float
    right_grip: float
    right_stick_x: float
    right_stick_y: float = 0.0
    right_stick_click: bool = False


@dataclass(frozen=True)
class XrBodySample:
    """Validated 24-joint full-body tracking snapshot (optional in PLANNER mode)."""

    source_stamp_ns: int
    observed_monotonic_ns: int
    body_poses_24x7: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class XrSnapshot:
    """Combined XR snapshot with independent stream freshness metadata."""

    schema: str = XR_SNAPSHOT_SCHEMA
    session_id: str = ""
    sequence: int = 0
    published_monotonic_ns: int = 0
    headset_fresh: bool = False
    controller_fresh: bool = False
    body_fresh: bool = False
    headset: XrHeadsetSample | None = None
    controller: XrControllerSample | None = None
    body: XrBodySample | None = None

    def to_bytes(self) -> bytes:
        """Encodes snapshot as strict compact UTF-8 JSON (no NaN/Inf)."""
        return json.dumps(asdict(self), allow_nan=False, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> XrSnapshot:
        """Decodes and validates an ``XrSnapshot`` from UTF-8 JSON bytes."""
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or data.get("schema") != XR_SNAPSHOT_SCHEMA:
            raise ValueError(f"Expected {XR_SNAPSHOT_SCHEMA!r} payload")
        headset = None
        if data.get("headset") is not None:
            hs = data["headset"]
            headset = XrHeadsetSample(
                source_stamp_ns=int(hs["source_stamp_ns"]),
                observed_monotonic_ns=int(hs["observed_monotonic_ns"]),
                position_xyz=tuple(float(v) for v in hs["position_xyz"]),
                quat_xyzw=tuple(float(v) for v in hs["quat_xyzw"]),
            )
        controller = None
        if data.get("controller") is not None:
            ct = data["controller"]
            controller = XrControllerSample(
                source_stamp_ns=int(ct["source_stamp_ns"]),
                observed_monotonic_ns=int(ct["observed_monotonic_ns"]),
                left_trigger=float(ct["left_trigger"]),
                left_grip=float(ct["left_grip"]),
                right_trigger=float(ct["right_trigger"]),
                right_grip=float(ct["right_grip"]),
                right_stick_x=float(ct["right_stick_x"]),
                right_stick_y=float(ct.get("right_stick_y", 0.0)),
                right_stick_click=bool(ct.get("right_stick_click", False)),
            )
        body = None
        if data.get("body") is not None:
            bd = data["body"]
            body = XrBodySample(
                source_stamp_ns=int(bd["source_stamp_ns"]),
                observed_monotonic_ns=int(bd["observed_monotonic_ns"]),
                body_poses_24x7=tuple(
                    tuple(float(v) for v in row) for row in bd["body_poses_24x7"]
                ),
            )
        return cls(
            schema=XR_SNAPSHOT_SCHEMA,
            session_id=str(data.get("session_id", "")),
            sequence=int(data.get("sequence", 0)),
            published_monotonic_ns=int(data.get("published_monotonic_ns", 0)),
            headset_fresh=bool(data.get("headset_fresh", False)),
            controller_fresh=bool(data.get("controller_fresh", False)),
            body_fresh=bool(data.get("body_fresh", False)),
            headset=headset,
            controller=controller,
            body=body,
        )


def _is_finite_seq(values: Any, expected_len: int) -> bool:
    if not isinstance(values, (list, tuple)) or len(values) != expected_len:
        return False
    return all(
        not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
        for v in values
    )


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Non-finite analog value")
    return max(0.0, min(1.0, float(value)))


def _clamp11(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Non-finite stick value")
    return max(-1.0, min(1.0, float(value)))


class SharedXrSdkHub:
    """Single-owner XR sampler enforcing independent stream freshness clocks."""

    def __init__(
        self,
        *,
        headset_max_age_ns: int = 150_000_000,
        controller_max_age_ns: int = 150_000_000,
        body_max_age_ns: int = 200_000_000,
        clock: Clock | None = None,
        session_id: str | None = None,
    ) -> None:
        self._clock: Clock = clock or SystemClock()
        self._session_id = session_id or uuid.uuid4().hex
        self._sequence = 0
        self._headset_fresh = FreshnessTracker(
            max_age_ns=headset_max_age_ns, min_distinct_samples=2, clock=self._clock
        )
        self._controller_fresh = FreshnessTracker(
            max_age_ns=controller_max_age_ns, min_distinct_samples=1, clock=self._clock
        )
        self._body_fresh = FreshnessTracker(
            max_age_ns=body_max_age_ns, min_distinct_samples=2, clock=self._clock
        )
        self._last_headset: XrHeadsetSample | None = None
        self._last_controller: XrControllerSample | None = None
        self._last_body: XrBodySample | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    def poll_sdk(
        self,
        sdk: XrSdkLike,
        *,
        body_stamp_ns: int | None = None,
        body_poses_24x7: Any | None = None,
    ) -> XrSnapshot:
        """Polls the single SDK owner once and builds an immutable ``XrSnapshot``.

        Body poses are updated ONLY when ``body_stamp_ns`` advances independently;
        controller ticks can never keep ``body_fresh`` alive.
        """
        now_ns = self._clock.monotonic_ns()

        # 1. Atomic headset pose bracket check (same timestamp before & after read).
        try:
            before = int(sdk.get_time_stamp_ns())
            raw_pose = list(sdk.get_headset_pose())
            after = int(sdk.get_time_stamp_ns())
            if before > 0 and before == after and _is_finite_seq(raw_pose, 7):
                qx, qy, qz, qw = (float(v) for v in raw_pose[3:7])
                norm_sq = qx * qx + qy * qy + qz * qz + qw * qw
                if 0.98 <= norm_sq <= 1.02:
                    inv = 1.0 / math.sqrt(norm_sq)
                    if self._headset_fresh.observe(before, observed_ns=now_ns):
                        self._last_headset = XrHeadsetSample(
                            source_stamp_ns=before,
                            observed_monotonic_ns=now_ns,
                            position_xyz=(
                                float(raw_pose[0]),
                                float(raw_pose[1]),
                                float(raw_pose[2]),
                            ),
                            quat_xyzw=(qx * inv, qy * inv, qz * inv, qw * inv),
                        )
        except Exception:
            pass

        # 2. Controller analog inputs (independent freshness clock).
        try:
            ctrl_stamp = int(sdk.get_time_stamp_ns())
            right_axis = list(sdk.get_right_axis())
            if ctrl_stamp > 0 and _is_finite_seq(right_axis, 2):
                lt = _clamp01(float(sdk.get_left_trigger()))
                lg = _clamp01(float(sdk.get_left_grip()))
                rt = _clamp01(float(sdk.get_right_trigger()))
                rg = _clamp01(float(sdk.get_right_grip()))
                rx = _clamp11(float(right_axis[0]))
                ry = _clamp11(float(right_axis[1]))
                if self._controller_fresh.observe(ctrl_stamp, observed_ns=now_ns):
                    self._last_controller = XrControllerSample(
                        source_stamp_ns=ctrl_stamp,
                        observed_monotonic_ns=now_ns,
                        left_trigger=lt,
                        left_grip=lg,
                        right_trigger=rt,
                        right_grip=rg,
                        right_stick_x=rx,
                        right_stick_y=ry,
                    )
        except Exception:
            pass

        # 3. Full-body pose (strictly independent body timestamp).
        if body_stamp_ns is not None and body_poses_24x7 is not None:
            try:
                rows = tuple(tuple(float(v) for v in row) for row in body_poses_24x7)
                if len(rows) == 24 and all(
                    len(r) == 7 and all(math.isfinite(x) for x in r) for r in rows
                ):
                    if self._body_fresh.observe(int(body_stamp_ns), observed_ns=now_ns):
                        self._last_body = XrBodySample(
                            source_stamp_ns=int(body_stamp_ns),
                            observed_monotonic_ns=now_ns,
                            body_poses_24x7=rows,
                        )
            except Exception:
                pass

        self._sequence += 1
        return XrSnapshot(
            session_id=self._session_id,
            sequence=self._sequence,
            published_monotonic_ns=now_ns,
            headset_fresh=self._headset_fresh.is_fresh(now_ns=now_ns),
            controller_fresh=self._controller_fresh.is_fresh(now_ns=now_ns),
            body_fresh=self._body_fresh.is_fresh(now_ns=now_ns),
            headset=self._last_headset if self._headset_fresh.is_fresh(now_ns=now_ns) else None,
            controller=(
                self._last_controller if self._controller_fresh.is_fresh(now_ns=now_ns) else None
            ),
            body=self._last_body if self._body_fresh.is_fresh(now_ns=now_ns) else None,
        )

    def ingest_pico_packet(
        self,
        packet: dict[str, Any],
        *,
        headset_pose_7: Sequence[float] | None = None,
        body_poses_24x7: Any | None = None,
    ) -> XrSnapshot:
        """Ingests one decoded ``AtomicPicoReader`` JSON snapshot without calling SDK.

        Maintains independent freshness clocks for headset, controller, and body
        streams so rapid controller packets never mask a stalled body or headset.
        """
        now_ns = self._clock.monotonic_ns()
        value = packet.get("value") if isinstance(packet, dict) else None
        if not isinstance(value, dict):
            value = {}
        stamp_ns = int(value.get("timeStampNs") or 0)

        # 1. Headset pose (from explicit SDK pose or packet Head.pose).
        raw_head = headset_pose_7
        if raw_head is None:
            head_block = value.get("Head")
            if isinstance(head_block, dict):
                pose_val = head_block.get("pose")
                if isinstance(pose_val, str):
                    try:
                        raw_head = [float(x) for x in pose_val.split(",")]
                    except ValueError:
                        raw_head = None
                elif isinstance(pose_val, (list, tuple)):
                    raw_head = pose_val
        if stamp_ns > 0 and raw_head is not None and _is_finite_seq(list(raw_head), 7):
            qx, qy, qz, qw = (float(v) for v in list(raw_head)[3:7])
            norm_sq = qx * qx + qy * qy + qz * qz + qw * qw
            if 0.98 <= norm_sq <= 1.02:
                inv = 1.0 / math.sqrt(norm_sq)
                if self._headset_fresh.observe(stamp_ns, observed_ns=now_ns):
                    self._last_headset = XrHeadsetSample(
                        source_stamp_ns=stamp_ns,
                        observed_monotonic_ns=now_ns,
                        position_xyz=(float(raw_head[0]), float(raw_head[1]), float(raw_head[2])),
                        quat_xyzw=(qx * inv, qy * inv, qz * inv, qw * inv),
                    )

        # 2. Controller analog & stick click inputs.
        ctrl = value.get("Controller")
        if stamp_ns > 0 and isinstance(ctrl, dict):
            left = ctrl.get("left")
            right = ctrl.get("right")
            if isinstance(left, dict) and isinstance(right, dict):
                try:
                    lt = _clamp01(float(left["trigger"]))
                    lg = _clamp01(float(left["grip"]))
                    rt = _clamp01(float(right["trigger"]))
                    rg = _clamp01(float(right["grip"]))
                    rx = _clamp11(float(right.get("axisX", 0.0)))
                    ry = _clamp11(float(right.get("axisY", 0.0)))
                    click = bool(right.get("axisClick", False))
                    if self._controller_fresh.observe(stamp_ns, observed_ns=now_ns):
                        self._last_controller = XrControllerSample(
                            source_stamp_ns=stamp_ns,
                            observed_monotonic_ns=now_ns,
                            left_trigger=lt,
                            left_grip=lg,
                            right_trigger=rt,
                            right_grip=rg,
                            right_stick_x=rx,
                            right_stick_y=ry,
                            right_stick_click=click,
                        )
                except (KeyError, TypeError, ValueError):
                    pass

        # 3. Full-body poses (only when 24 valid joints are present).
        if stamp_ns > 0 and body_poses_24x7 is not None:
            try:
                rows = tuple(tuple(float(v) for v in row) for row in body_poses_24x7)
                if len(rows) == 24 and all(
                    len(r) == 7 and all(math.isfinite(x) for x in r) for r in rows
                ):
                    if self._body_fresh.observe(stamp_ns, observed_ns=now_ns):
                        self._last_body = XrBodySample(
                            source_stamp_ns=stamp_ns,
                            observed_monotonic_ns=now_ns,
                            body_poses_24x7=rows,
                        )
            except Exception:
                pass

        self._sequence += 1
        return XrSnapshot(
            session_id=self._session_id,
            sequence=self._sequence,
            published_monotonic_ns=now_ns,
            headset_fresh=self._headset_fresh.is_fresh(now_ns=now_ns),
            controller_fresh=self._controller_fresh.is_fresh(now_ns=now_ns),
            body_fresh=self._body_fresh.is_fresh(now_ns=now_ns),
            headset=self._last_headset if self._headset_fresh.is_fresh(now_ns=now_ns) else None,
            controller=(
                self._last_controller if self._controller_fresh.is_fresh(now_ns=now_ns) else None
            ),
            body=self._last_body if self._body_fresh.is_fresh(now_ns=now_ns) else None,
        )

    def ingest_body_poses(
        self,
        *,
        source_stamp_ns: int,
        body_poses_24x7: Any,
        headset_pose_7: Sequence[float] | None = None,
        controller_values: dict[str, Any] | None = None,
    ) -> XrSnapshot:
        """Ingests already-fetched body poses & passive controller values with ZERO extra SDK calls.

        Used by single-thread SDK hooks (such as ``runtime/sidecar/input_entry.py``) to avoid any
        concurrent thread calling ``xrobotoolkit_sdk`` while publishing both anatomical
        24-joint body poses and headset pose (row 15 ``Head`` when no separate headset pose
        is supplied) onto the local ZMQ XR bus.
        """
        now_ns = self._clock.monotonic_ns()
        stamp_ns = int(source_stamp_ns)

        parsed_rows: tuple[tuple[float, ...], ...] | None = None
        if stamp_ns > 0 and body_poses_24x7 is not None:
            try:
                rows = tuple(tuple(float(v) for v in row) for row in body_poses_24x7)
                if len(rows) == 24 and all(
                    len(r) == 7 and all(math.isfinite(x) for x in r) for r in rows
                ):
                    parsed_rows = rows
                    if self._body_fresh.observe(stamp_ns, observed_ns=now_ns):
                        self._last_body = XrBodySample(
                            source_stamp_ns=stamp_ns,
                            observed_monotonic_ns=now_ns,
                            body_poses_24x7=rows,
                        )
            except Exception:
                pass

        raw_head = headset_pose_7
        if raw_head is None and parsed_rows is not None:
            raw_head = parsed_rows[15]  # XROBOT_HEAD_INDEX
        if stamp_ns > 0 and raw_head is not None and _is_finite_seq(list(raw_head), 7):
            qx, qy, qz, qw = (float(v) for v in list(raw_head)[3:7])
            norm_sq = qx * qx + qy * qy + qz * qz + qw * qw
            if 0.98 <= norm_sq <= 1.02:
                inv = 1.0 / math.sqrt(norm_sq)
                if self._headset_fresh.observe(stamp_ns, observed_ns=now_ns):
                    self._last_headset = XrHeadsetSample(
                        source_stamp_ns=stamp_ns,
                        observed_monotonic_ns=now_ns,
                        position_xyz=(float(raw_head[0]), float(raw_head[1]), float(raw_head[2])),
                        quat_xyzw=(qx * inv, qy * inv, qz * inv, qw * inv),
                    )

        if stamp_ns > 0 and isinstance(controller_values, dict):
            try:
                lt = _clamp01(float(controller_values["left_trigger"]))
                lg = _clamp01(float(controller_values["left_grip"]))
                rt = _clamp01(float(controller_values["right_trigger"]))
                rg = _clamp01(float(controller_values["right_grip"]))
                rx = _clamp11(float(controller_values.get("right_stick_x", 0.0)))
                ry = _clamp11(float(controller_values.get("right_stick_y", 0.0)))
                click = bool(controller_values.get("right_stick_click", False))
                if self._controller_fresh.observe(stamp_ns, observed_ns=now_ns):
                    self._last_controller = XrControllerSample(
                        source_stamp_ns=stamp_ns,
                        observed_monotonic_ns=now_ns,
                        left_trigger=lt,
                        left_grip=lg,
                        right_trigger=rt,
                        right_grip=rg,
                        right_stick_x=rx,
                        right_stick_y=ry,
                        right_stick_click=click,
                    )
            except (KeyError, TypeError, ValueError):
                pass

        self._sequence += 1
        return XrSnapshot(
            session_id=self._session_id,
            sequence=self._sequence,
            published_monotonic_ns=now_ns,
            headset_fresh=self._headset_fresh.is_fresh(now_ns=now_ns),
            controller_fresh=self._controller_fresh.is_fresh(now_ns=now_ns),
            body_fresh=self._body_fresh.is_fresh(now_ns=now_ns),
            headset=self._last_headset if self._headset_fresh.is_fresh(now_ns=now_ns) else None,
            controller=(
                self._last_controller if self._controller_fresh.is_fresh(now_ns=now_ns) else None
            ),
            body=self._last_body if self._body_fresh.is_fresh(now_ns=now_ns) else None,
        )

    def telemetry(self) -> XrTelemetry:
        """Builds ``XrTelemetry`` reflecting each stream's independent age."""
        now_ns = self._clock.monotonic_ns()
        hs_fresh = self._headset_fresh.is_fresh(now_ns=now_ns)
        bd_fresh = self._body_fresh.is_fresh(now_ns=now_ns)
        ct_fresh = self._controller_fresh.is_fresh(now_ns=now_ns)
        return XrTelemetry(
            connected=hs_fresh or bd_fresh or ct_fresh,
            headset_fresh=hs_fresh,
            body_fresh=bd_fresh,
            controller_fresh=ct_fresh,
            headset_age_ms=self._headset_fresh.age_ms(now_ns=now_ns),
            body_age_ms=self._body_fresh.age_ms(now_ns=now_ns),
            controller_age_ms=self._controller_fresh.age_ms(now_ns=now_ns),
            session_id=self._session_id,
        )


class XrSnapshotPublisher:
    """Non-blocking ZMQ PUB socket broadcasting ``XrSnapshot`` frames."""

    def __init__(self, endpoint: str, *, context: zmq.Context[Any] | None = None) -> None:
        self._own_context = context is None
        self._ctx = context or zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.SNDHWM, 4)
        self._sock.bind(endpoint)
        self._endpoint = str(self._sock.getsockopt_string(zmq.LAST_ENDPOINT))

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def publish(self, snapshot: XrSnapshot) -> None:
        """Publishes a single snapshot without blocking."""
        try:
            self._sock.send(snapshot.to_bytes(), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def close(self) -> None:
        self._sock.close(linger=0)


class XrSnapshotSubscriber:
    """Conflated non-blocking ZMQ SUB socket receiving the latest ``XrSnapshot``."""

    def __init__(self, endpoint: str, *, context: zmq.Context[Any] | None = None) -> None:
        self._ctx = context or zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.CONFLATE, 1)
        self._sock.setsockopt(zmq.RCVHWM, 2)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.connect(endpoint)

    def poll_latest(self, *, timeout_ms: int = 0) -> XrSnapshot | None:
        """Returns the newest valid ``XrSnapshot`` available, or ``None``."""
        if timeout_ms > 0:
            if self._sock.poll(timeout_ms, zmq.POLLIN) == 0:
                return None
        try:
            raw = self._sock.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return None
        try:
            return XrSnapshot.from_bytes(raw)
        except (ValueError, UnicodeDecodeError):
            return None

    def close(self) -> None:
        self._sock.close(linger=0)

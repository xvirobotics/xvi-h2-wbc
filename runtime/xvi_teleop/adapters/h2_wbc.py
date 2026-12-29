"""Deployment adapter for the XVI H2 WBC controller.

Reads policy metadata dynamically from ``configs/manifest.json`` (never hardcoding
policy filenames or model versions) and optionally subscribes to the C++
``h2_deploy_onnx_ref`` ZMQ telemetry output (``h2_debug``) for live Workbench
and Unity reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import zmq

from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.core.telemetry import BodyTelemetry


@dataclass(frozen=True)
class ReleaseManifest:
    """Parsed checkpoint metadata from a deployment repo's ``configs/manifest.json``."""

    policy_name: str = "unknown"
    policy_backend: str = "onnx"
    release_tag: str = ""
    manifest_path: str = ""

    @classmethod
    def discover(cls, repo_root: str | Path) -> ReleaseManifest:
        """Discovers checkpoint metadata from ``repo_root/configs/manifest.json`` if present."""
        root = Path(repo_root)
        candidates = (root / "configs/manifest.json",)
        for path in candidates:
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                policy_block = data.get("policy")
                if isinstance(policy_block, dict):
                    policy_name = str(
                        policy_block.get("name")
                        or policy_block.get("checkpoint")
                        or policy_block.get("release")
                        or ""
                    )
                    tag = str(policy_block.get("release") or policy_block.get("version") or "")
                else:
                    policy_name = ""
                    tag = ""
                if not policy_name:
                    policy_name = str(
                        data.get("checkpoint")
                        or data.get("policy_name")
                        or data.get("release")
                        or data.get("name")
                        or path.parent.name
                    )
                backend = str(data.get("backend") or data.get("runtime") or "tensorrt/onnx")
                tag = tag or str(data.get("version") or data.get("tag") or "")
                return cls(
                    policy_name=policy_name,
                    policy_backend=backend,
                    release_tag=tag,
                    manifest_path=str(path),
                )
            except (OSError, ValueError):
                continue
        return cls()


class H2WbcAdapter:
    """Plug-and-play read-only adapter for ``h2_deploy_onnx_ref`` ZMQ telemetry."""

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        zmq_endpoint: str = "tcp://127.0.0.1:5557",
        zmq_topic: str = "h2_debug",
        connect_zmq: bool = False,
        stale_timeout_ms: float = 500.0,
        clock: Clock | None = None,
    ) -> None:
        self._repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]
        self._manifest = ReleaseManifest.discover(self._repo_root)
        self._clock: Clock = clock or SystemClock()
        self._stale_timeout_ms = float(stale_timeout_ms)
        self._zmq_topic = zmq_topic.encode("utf-8")
        self._sock: zmq.Socket[bytes] | None = None
        self._last_rx_ns: int = 0
        self._last_tick_index: int = 0
        self._estimated_hz: float = 0.0
        self._cached_body = BodyTelemetry(
            connected=False,
            mode="IDLE",
            policy_name=self._manifest.policy_name,
            policy_backend=self._manifest.policy_backend,
        )
        if connect_zmq:
            ctx = zmq.Context.instance()
            sock = ctx.socket(zmq.SUB)
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.CONFLATE, 1)
            sock.setsockopt(zmq.RCVHWM, 2)
            sock.setsockopt(zmq.SUBSCRIBE, self._zmq_topic)
            sock.connect(zmq_endpoint)
            self._sock = sock

    @property
    def manifest(self) -> ReleaseManifest:
        return self._manifest

    def policy_name(self) -> str:
        return self._manifest.policy_name

    def update_from_payload(self, payload: dict[str, Any]) -> BodyTelemetry:
        """Updates cached ``BodyTelemetry`` from a decoded ``h2_debug`` map."""
        now_ns = self._clock.monotonic_ns()
        if self._last_rx_ns > 0 and now_ns > self._last_rx_ns:
            dt_s = (now_ns - self._last_rx_ns) / 1e9
            if dt_s > 0.0:
                inst_hz = 1.0 / dt_s
                self._estimated_hz = (
                    inst_hz
                    if self._estimated_hz <= 0.0
                    else 0.8 * self._estimated_hz + 0.2 * inst_hz
                )
        self._last_rx_ns = now_ns

        raw_quat = payload.get("base_quat", (1.0, 0.0, 0.0, 0.0))
        if isinstance(raw_quat, (list, tuple)) and len(raw_quat) == 4:
            quat = tuple(float(v) for v in raw_quat)
        else:
            quat = (1.0, 0.0, 0.0, 0.0)

        idx = int(payload.get("index", self._last_tick_index + 1))
        self._last_tick_index = idx
        mode = str(payload.get("mode", "CONTROL"))
        self._cached_body = BodyTelemetry(
            connected=True,
            mode=mode,
            armed=bool(payload.get("armed", True)),
            play=bool(payload.get("play", True)),
            stop=bool(payload.get("stop", False)),
            policy_name=self._manifest.policy_name,
            policy_backend=str(payload.get("control_loop_type", self._manifest.policy_backend)),
            loop_hz=round(self._estimated_hz, 2),
            state_age_ms=0.0,
            base_quat_wxyz=quat,
            fault_code=str(payload.get("fault_code", "")),
        )
        return self._cached_body

    def _poll_zmq_once(self) -> None:
        if self._sock is None:
            return
        try:
            raw = self._sock.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return
        if not raw.startswith(self._zmq_topic):
            return
        body_bytes = raw[len(self._zmq_topic) :]
        # Supports JSON test payloads as well as msgpack live payloads when msgpack is installed.
        decoded: Any = None
        if body_bytes.startswith(b"{"):
            try:
                decoded = json.loads(body_bytes.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return
        else:
            try:
                import msgpack  # type: ignore[import-not-found]

                decoded = msgpack.unpackb(body_bytes, raw=False)
            except Exception:
                return
        if isinstance(decoded, dict):
            self.update_from_payload(decoded)

    def read_body_telemetry(self) -> BodyTelemetry:
        """Polls ZMQ (non-blocking) and returns freshness-checked ``BodyTelemetry``."""
        self._poll_zmq_once()
        if self._last_rx_ns <= 0:
            return self._cached_body
        age_ms = max(0.0, (self._clock.monotonic_ns() - self._last_rx_ns) / 1e6)
        connected = age_ms <= self._stale_timeout_ms
        return BodyTelemetry(
            connected=connected,
            mode=self._cached_body.mode if connected else "STALE",
            armed=self._cached_body.armed and connected,
            play=self._cached_body.play and connected,
            stop=self._cached_body.stop,
            policy_name=self._cached_body.policy_name,
            policy_backend=self._cached_body.policy_backend,
            loop_hz=self._cached_body.loop_hz if connected else 0.0,
            state_age_ms=round(age_ms, 2),
            base_quat_wxyz=self._cached_body.base_quat_wxyz,
            fault_code=self._cached_body.fault_code,
        )

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None

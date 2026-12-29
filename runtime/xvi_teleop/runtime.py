"""Unified production ``TeleopRuntime`` orchestrating all LAN holographic subsystems.

Connects:
- ``XrSnapshotSubscriber`` (receiving single-SDK snapshots from ``integration/live_integration.py``)
- ``H2WbcAdapter`` (live ``h2_deploy_onnx_ref`` ZMQ body telemetry + ``configs/manifest.json``)
- ``HeadTrackingService`` (50 Hz CRC-32 UDP -> C++20 ``HeadTargetChannel``)
- ``DualHandSupervisor`` (50 Hz -> real ``Wuji2HandAdapter`` / ``HandBackend``)
- ``StereoVideoRuntime`` (Argus SHM -> I420 optics -> NVENC -> ``MechaPico`` TCP)
- ``CameraPreviewHub`` (4-camera Thor Argus + PC2 wrist JPEG feeds)
- ``UnityTelemetryBridge`` (25 Hz WebSocket + live safe RPC)
- ``WorkbenchServer`` (offline-first VIS console + live safe RPC + snapshots)
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from xvi_teleop.adapters.h2_wbc import H2WbcAdapter
from xvi_teleop.core.bus import XrSnapshot, XrSnapshotSubscriber
from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.core.config import TeleopConfig
from xvi_teleop.core.locks import HardwareWriterLock
from xvi_teleop.core.telemetry import (
    HandsTelemetry,
    HeadTelemetry,
    HolographicTelemetry,
    SafetyTelemetry,
    TeleopStateSnapshot,
    XrTelemetry,
)
from xvi_teleop.hands.service import DualHandSupervisor
from xvi_teleop.head.service import HeadTrackingService
from xvi_teleop.unity.bridge import UnityTelemetryBridge
from xvi_teleop.unity.protocol import RpcReply, RpcRequest
from xvi_teleop.video.recorder import HolographicRecorder
from xvi_teleop.video.runtime import StereoVideoRuntime
from xvi_teleop.workbench.media import CameraPreviewHub
from xvi_teleop.workbench.server import WorkbenchServer


def runtime_state_file(config: TeleopConfig) -> Path:
    """Returns the PID & endpoint runtime state file for ``h2ctl up/down/status``."""
    return config.resolved_state_dir() / "runtime.json"


class TeleopRuntime:
    """Real multi-subsystem LAN holographic teleoperation supervisor."""

    def __init__(
        self,
        config: TeleopConfig,
        *,
        repo_root: str | Path | None = None,
        head_service: HeadTrackingService | None = None,
        hand_supervisor: DualHandSupervisor | None = None,
        stereo_runtime: StereoVideoRuntime | None = None,
        camera_hub: CameraPreviewHub | None = None,
        clock: Clock | None = None,
        connect_controller_zmq: bool = True,
    ) -> None:
        self._config = config
        self._clock: Clock = clock or SystemClock()
        self._repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
        self._body_adapter = H2WbcAdapter(
            repo_root=self._repo_root,
            zmq_endpoint=config.controller_zmq_endpoint,
            zmq_topic=config.controller_zmq_topic,
            connect_zmq=connect_controller_zmq,
            clock=self._clock,
        )
        self._head_service = head_service or HeadTrackingService(config.head)
        self._hand_supervisor = hand_supervisor or DualHandSupervisor(
            config.hands, clock=self._clock
        )
        self._stereo_runtime = stereo_runtime or (
            StereoVideoRuntime(config.video, clock=self._clock) if config.video.enabled else None
        )
        self._attach_holo_recorder()
        self._camera_hub = camera_hub or CameraPreviewHub(
            head_preview_url=config.workbench.head_preview_url,
            wrist_pair_url=config.workbench.wrist_pair_url,
            clock=self._clock,
        )
        self._xr_sub: XrSnapshotSubscriber | None = None
        self._unity_bridge: UnityTelemetryBridge | None = None
        self._workbench: WorkbenchServer | None = None

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._control_thread: threading.Thread | None = None
        self._seq = 0
        self._last_xr_snap: XrSnapshot | None = None
        self._head_tel = HeadTelemetry(enabled=config.head.enabled)
        self._hands_tel = HandsTelemetry(enabled=config.hands.enabled, profile=config.hands.profile)

    @property
    def unity_port(self) -> int | None:
        return self._unity_bridge.bound_port if self._unity_bridge is not None else None

    @property
    def workbench_port(self) -> int | None:
        return self._workbench.bound_port if self._workbench is not None else None

    @property
    def stereo_port(self) -> int | None:
        return self._stereo_runtime.server.port if self._stereo_runtime is not None else None

    def handle_rpc(self, req: RpcRequest) -> RpcReply:
        """Executes allowlisted safe RPCs directly against live head & hand services."""
        if req.action == "neck_recenter":
            self._head_service.request_recenter()
            return RpcReply(req.request_id, req.action, True, message="Neck recentering to (0, 0)")
        if req.action == "neck_rezero":
            self._head_service.recalibrate_neutral()
            return RpcReply(
                req.request_id,
                req.action,
                True,
                message="Neck neutral pitch/yaw re-zeroed to current gaze",
            )
        if req.action == "neck_hold":
            self._head_service.request_hold()
            return RpcReply(req.request_id, req.action, True, message="Neck holding position")
        if req.action == "neck_resume":
            self._head_service.resume_tracking()
            return RpcReply(req.request_id, req.action, True, message="Neck tracking resumed")
        if req.action == "set_hand_profile":
            profile = str(req.params["profile"])
            self._hand_supervisor.set_profile(profile)
            return RpcReply(
                req.request_id, req.action, True, message=f"Hand profile set to {profile}"
            )
        return RpcReply(req.request_id, req.action, False, error="unsupported_action")

    def _evaluate_freshness(self, snap: XrSnapshot | None, now_ns: int) -> XrSnapshot | None:
        """Re-checks cached XR snapshot freshness against ``now_ns`` so stopped streams expire."""
        if snap is None:
            return None
        hs_limit_ns = self._config.xr_bus.headset_stale_ms * 1_000_000
        bd_limit_ns = self._config.xr_bus.body_stale_ms * 1_000_000
        ct_limit_ns = self._config.xr_bus.controller_stale_ms * 1_000_000

        hs_fresh = (
            snap.headset_fresh
            and snap.headset is not None
            and 0 <= (now_ns - snap.headset.observed_monotonic_ns) <= hs_limit_ns
        )
        bd_fresh = (
            snap.body_fresh
            and snap.body is not None
            and 0 <= (now_ns - snap.body.observed_monotonic_ns) <= bd_limit_ns
        )
        ct_fresh = (
            snap.controller_fresh
            and snap.controller is not None
            and 0 <= (now_ns - snap.controller.observed_monotonic_ns) <= ct_limit_ns
        )
        if (
            hs_fresh == snap.headset_fresh
            and bd_fresh == snap.body_fresh
            and ct_fresh == snap.controller_fresh
        ):
            return snap
        return XrSnapshot(
            schema=snap.schema,
            session_id=snap.session_id,
            sequence=snap.sequence,
            published_monotonic_ns=snap.published_monotonic_ns,
            headset_fresh=hs_fresh,
            controller_fresh=ct_fresh,
            body_fresh=bd_fresh,
            headset=snap.headset if hs_fresh else None,
            controller=snap.controller if ct_fresh else None,
            body=snap.body if bd_fresh else None,
        )

    def snapshot(self) -> TeleopStateSnapshot:
        """Builds a fresh unified ``xvi.teleop-state/1`` telemetry snapshot."""
        now_ns = self._clock.monotonic_ns()
        body_tel = self._body_adapter.read_body_telemetry()
        with self._lock:
            self._seq += 1
            seq = self._seq
            head_tel = self._head_tel
            hands_tel = self._hands_tel
            xr_snap = self._last_xr_snap

        if self._stereo_runtime is not None:
            holo_tel = self._stereo_runtime.telemetry()
        else:
            holo_tel = HolographicTelemetry(
                enabled=self._config.video.enabled,
                codec=self._config.video.codec,
                eye_width=self._config.video.eye_width,
                eye_height=self._config.video.eye_height,
                fps=self._config.video.fps,
                calibration_verified=self._config.video.calibration_verified,
                exposure_sync_verified=self._config.video.exposure_sync_verified,
            )

        if xr_snap is not None:
            live_xr = self._evaluate_freshness(xr_snap, now_ns)
            assert live_xr is not None
            hs_age = (
                round(max(0.0, (now_ns - xr_snap.headset.observed_monotonic_ns) / 1e6), 2)
                if xr_snap.headset is not None
                else None
            )
            bd_age = (
                round(max(0.0, (now_ns - xr_snap.body.observed_monotonic_ns) / 1e6), 2)
                if xr_snap.body is not None
                else None
            )
            ct_age = (
                round(max(0.0, (now_ns - xr_snap.controller.observed_monotonic_ns) / 1e6), 2)
                if xr_snap.controller is not None
                else None
            )
            xr_tel = XrTelemetry(
                connected=live_xr.headset_fresh or live_xr.body_fresh or live_xr.controller_fresh,
                headset_fresh=live_xr.headset_fresh,
                body_fresh=live_xr.body_fresh,
                controller_fresh=live_xr.controller_fresh,
                headset_age_ms=hs_age,
                body_age_ms=bd_age,
                controller_age_ms=ct_age,
                session_id=xr_snap.session_id,
            )
        else:
            xr_tel = XrTelemetry()

        lock_probe = HardwareWriterLock(
            "runtime-probe", state_dir=self._config.resolved_state_dir()
        )
        holder = lock_probe.inspect_holder()
        degraded: list[str] = []
        if self._config.hands.enabled:
            if self._config.hands.left.enabled and not hands_tel.left.online:
                degraded.append("left_hand")
            if self._config.hands.right.enabled and not hands_tel.right.online:
                degraded.append("right_hand")
        if self._config.head.enabled and head_tel.state == "HOLD_STALE":
            degraded.append("head_stale")
        if self._stereo_runtime is not None and self._stereo_runtime.state == "waiting_for_camera":
            degraded.append("stereo_camera")

        return TeleopStateSnapshot(
            sequence=seq,
            timestamp_monotonic_ns=now_ns,
            timestamp_wall_s=self._clock.wall_time_s(),
            robot_profile=self._config.robot_profile,
            body=body_tel,
            head=head_tel,
            hands=hands_tel,
            holographic=holo_tel,
            xr=xr_tel,
            safety=SafetyTelemetry(
                estop_active=body_tel.stop,
                single_writer_locked=bool(holder),
                hardware_writer_owner=str(holder.get("owner", "")),
                degraded_subsystems=tuple(degraded),
            ),
        )

    def _control_loop(self) -> None:
        period = 1.0 / max(10.0, self._config.head.send_hz)
        if self._config.hands.enabled:
            self._hand_supervisor.connect_all()
        next_health_s = time.monotonic() + 0.5
        prev_body_armed = False
        while not self._stop.is_set():
            snap = self._xr_sub.poll_latest(timeout_ms=0) if self._xr_sub is not None else None
            if snap is not None:
                with self._lock:
                    self._last_xr_snap = snap
            else:
                with self._lock:
                    snap = self._last_xr_snap

            live_snap = self._evaluate_freshness(snap, self._clock.monotonic_ns())
            body_tel = self._body_adapter.read_body_telemetry()
            if body_tel.armed and not prev_body_armed:
                self._head_service.recalibrate_neutral()
                print(
                    "[head] Body armed (ABXY) -> re-zeroed head pitch/yaw to current PICO gaze",
                    flush=True,
                )
            prev_body_armed = bool(body_tel.armed)
            prefer_pose = body_tel.mode.upper() == "POSE"
            head_tel = self._head_service.step(live_snap, prefer_pose_mode=prefer_pose)
            hands_tel = self._hand_supervisor.step(live_snap)
            with self._lock:
                self._head_tel = head_tel
                self._hands_tel = hands_tel

            now_s = time.monotonic()
            if self._stereo_runtime is not None and now_s >= next_health_s:
                self._stereo_runtime.check_health_and_recover()
                next_health_s = now_s + 0.5

            self._stop.wait(period)

    def _write_runtime_state(self) -> None:
        path = runtime_state_file(self._config)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "pid": os.getpid(),
            "started_wall_s": round(time.time(), 3),
            "robot_profile": self._config.robot_profile,
            "workbench_url": (
                f"http://{self._config.workbench.bind_host}:{self.workbench_port}"
                if self.workbench_port is not None
                else ""
            ),
            "unity_ws_url": (
                f"ws://{self._config.unity.bind_host}:{self.unity_port}/ws/teleop"
                if self.unity_port is not None
                else ""
            ),
            "stereo_port": self.stereo_port,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _clear_runtime_state(self) -> None:
        try:
            path = runtime_state_file(self._config)
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("pid") == os.getpid():
                    path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def _attach_holo_recorder(self) -> None:
        """Recording is optional: a bad setting must never keep video or hands from starting."""
        video = self._config.video
        if self._stereo_runtime is None or video.source_kind != "argus_shm":
            return
        if video.pixel_format != "I420":
            return
        try:
            width, height = self._stereo_runtime.output_size
            self._stereo_runtime.attach_recorder(
                HolographicRecorder.from_env(
                    width=width,
                    height=height,
                    fps=video.fps,
                    state_dir=self._config.resolved_state_dir(),
                )
            )
        except Exception as exc:
            print(f"[holo-rec] disabled: {type(exc).__name__}: {exc}", flush=True)

    async def start(self) -> None:
        """Starts all enabled subsystems and writes runtime discovery state."""
        self._stop.clear()
        self._xr_sub = XrSnapshotSubscriber(self._config.xr_bus.endpoint)
        self._camera_hub.start()
        if self._stereo_runtime is not None:
            self._stereo_runtime.start()

        if self._config.unity.enabled:
            self._unity_bridge = UnityTelemetryBridge(
                self._config.unity,
                snapshot_provider=self.snapshot,
                rpc_handler=self.handle_rpc,
                clock=self._clock,
            )
            await self._unity_bridge.start()

        if self._config.workbench.enabled:
            self._workbench = WorkbenchServer(
                self._config.workbench,
                snapshot_provider=self.snapshot,
                rpc_handler=self.handle_rpc,
                camera_provider=self._camera_hub.get_jpeg,
            )
            await self._workbench.start()

        self._control_thread = threading.Thread(
            target=self._control_loop, name="xvi-teleop-ctrl", daemon=True
        )
        self._control_thread.start()
        self._write_runtime_state()

    async def stop(self) -> None:
        """Stops all servers, hardware hands, stereo pipelines, and clears PID state."""
        self._stop.set()
        if self._control_thread is not None:
            self._control_thread.join(timeout=2.0)
            self._control_thread = None

        if self._unity_bridge is not None:
            await self._unity_bridge.stop()
            self._unity_bridge = None
        if self._workbench is not None:
            await self._workbench.stop()
            self._workbench = None

        if self._stereo_runtime is not None:
            self._stereo_runtime.close()
        self._camera_hub.close()
        self._hand_supervisor.close()
        self._head_service.close()
        self._body_adapter.close()
        if self._stereo_runtime is not None:
            self._stereo_runtime.finish_recording()  # only after the hands are disabled
        if self._xr_sub is not None:
            self._xr_sub.close()
            self._xr_sub = None
        self._clear_runtime_state()

    async def run_forever(self) -> None:
        """Starts the runtime and blocks until cancelled or interrupted."""
        await self.start()
        try:
            while not self._stop.is_set():
                await asyncio.sleep(0.5)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            await self.stop()

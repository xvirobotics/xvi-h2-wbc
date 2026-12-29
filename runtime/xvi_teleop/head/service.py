"""High-level head tracking service bridging ``XrSnapshot`` to C++ ``HeadTargetChannel``."""

from __future__ import annotations

import math
import time

from xvi_teleop.adapters.base import HeadTargetSink
from xvi_teleop.core.bus import XrSnapshot
from xvi_teleop.core.config import HeadConfig
from xvi_teleop.core.telemetry import HeadTelemetry
from xvi_teleop.head.kinematics import RelativeHeadsetRetargeter
from xvi_teleop.head.protocol import HeadTargetUdpClient, HeadTelemetryPacket


class HeadTrackingService:
    """Processes XR snapshots into safe neck targets without touching ``rt/lowcmd``."""

    def __init__(
        self,
        config: HeadConfig,
        *,
        sink: HeadTargetSink | None = None,
    ) -> None:
        self._config = config
        self._owns_sink = sink is None
        self._sink: HeadTargetSink = (
            sink
            if sink is not None
            else HeadTargetUdpClient(host=config.udp_host, port=config.udp_port)
        )
        self._retargeter = RelativeHeadsetRetargeter(
            pitch_limits_rad=(
                math.radians(config.pitch_limits_deg[0]),
                math.radians(config.pitch_limits_deg[1]),
            ),
            yaw_limits_rad=(
                math.radians(config.yaw_limits_deg[0]),
                math.radians(config.yaw_limits_deg[1]),
            ),
            pitch_sign=config.pitch_sign,
            yaw_sign=config.yaw_sign,
            pitch_offset_rad=math.radians(config.pitch_offset_deg),
            yaw_offset_rad=math.radians(config.yaw_offset_deg),
        )
        self._recenter_requested = False
        self._hold_requested = False
        self._last_source_mode = "none"
        self._last_cmd_pitch = 0.0
        self._last_cmd_yaw = 0.0
        self._last_session_id = ""
        self._logged_neutral = False
        self._zero_on_next_headset = False
        self._cpp_connected = False
        self._last_cpp_rx_count = 0
        self._last_cpp_tel_mono_s = 0.0
        self._last_rezero_mono_s = -1e9

    def request_recenter(self) -> None:
        """Queues a safe smooth recenter to ``(0, 0)`` on the next tick."""
        self._recenter_requested = True
        self._hold_requested = False

    def request_hold(self) -> None:
        """Commands the neck channel to brake smoothly and hold position."""
        self._hold_requested = True
        self._recenter_requested = False

    def resume_tracking(self) -> None:
        """Clears hold/recenter latches and rebases relative headset tracking bumplessly."""
        self._hold_requested = False
        self._recenter_requested = False
        self._retargeter.rebase((self._last_cmd_pitch, self._last_cmd_yaw))

    def recalibrate_neutral(self) -> None:
        """Re-zeroes neutral PICO pitch/yaw so the current straight gaze maps to (0, 0)."""
        self._hold_requested = False
        self._recenter_requested = False
        self._zero_on_next_headset = True
        self._last_cmd_pitch = 0.0
        self._last_cmd_yaw = 0.0
        self._retargeter.rebase((0.0, 0.0))
        self._logged_neutral = False
        self._last_rezero_mono_s = time.monotonic()

    def step(self, snapshot: XrSnapshot | None, *, prefer_pose_mode: bool = False) -> HeadTelemetry:
        """Computes and dispatches one head command tick from the latest ``XrSnapshot``."""
        cpp_tel: HeadTelemetryPacket | None = None
        now_mono_s = time.monotonic()
        if isinstance(self._sink, HeadTargetUdpClient):
            cpp_tel = self._sink.poll_telemetry()
            if cpp_tel is not None:
                reengaged = (not self._cpp_connected) or (
                    cpp_tel.rx_valid_count < self._last_cpp_rx_count
                )
                if reengaged and (now_mono_s - self._last_rezero_mono_s) > 1.0:
                    self.recalibrate_neutral()
                    print(
                        "[head] C++ neck channel engaged (ABXY/CONTROL) -> "
                        "re-zeroed head pitch/yaw to current PICO gaze",
                        flush=True,
                    )
                self._cpp_connected = True
                self._last_cpp_rx_count = int(cpp_tel.rx_valid_count)
                self._last_cpp_tel_mono_s = now_mono_s
            elif self._cpp_connected and (now_mono_s - self._last_cpp_tel_mono_s) > 1.0:
                self._cpp_connected = False

        if not self._config.enabled:
            return self._build_telemetry("DISABLED", cpp_tel)

        if self._recenter_requested:
            self._sink.send_recenter()
            self._last_source_mode = "recenter"
            self._last_cmd_pitch = 0.0
            self._last_cmd_yaw = 0.0
            if cpp_tel is not None and (
                abs(cpp_tel.command_pitch_rad) < 1e-3
                and abs(cpp_tel.command_yaw_rad) < 1e-3
                and abs(cpp_tel.velocity_pitch_rad_s) < 1e-2
                and abs(cpp_tel.velocity_yaw_rad_s) < 1e-2
            ):
                self._recenter_requested = False
                self._retargeter.rebase((0.0, 0.0))
            return self._build_telemetry("RECENTERING", cpp_tel)

        if self._hold_requested:
            self._sink.send_hold()
            self._last_source_mode = "hold"
            return self._build_telemetry("HOLDING", cpp_tel)

        if snapshot is None:
            self._sink.send_hold()
            self._last_source_mode = "none"
            return self._build_telemetry("HOLD_NO_XR", cpp_tel)

        sess = getattr(snapshot, "session_id", "") or ""
        if sess and sess != self._last_session_id:
            if self._last_session_id:
                self.recalibrate_neutral()
            self._last_session_id = sess

        if prefer_pose_mode:
            if snapshot.body_fresh and snapshot.body is not None:
                target = self._retargeter.compute_pose(
                    snapshot.body.body_poses_24x7,
                    calibrate_pitch_bias=True,
                    calibrate_yaw_bias=True,
                )
                self._sink.send_track(
                    target.pitch_rad,
                    target.yaw_rad,
                    max_speed_rad_s=self._config.max_speed_rad_s,
                    max_accel_rad_s2=self._config.max_accel_rad_s2,
                    pose_source=True,
                )
                self._zero_on_next_headset = False
                self._maybe_log_neutral(target.pitch_rad, target.yaw_rad)
                self._last_source_mode = "pose"
                self._last_cmd_pitch = target.pitch_rad
                self._last_cmd_yaw = target.yaw_rad
                return self._build_telemetry("TRACKING", cpp_tel)
            # In POSE mode, stale/missing body holds position rather than silently falling back.
            self._sink.send_hold()
            self._last_source_mode = "pose_stale"
            return self._build_telemetry("HOLDING", cpp_tel)

        # Prefer anatomical Spine3-relative neck tracking whenever fresh body poses exist so
        # torso rotation never drifts or inverts neck yaw; cleanly fall back to headset-only.
        if self._config.prefer_body_relative and snapshot.body_fresh and snapshot.body is not None:
            target = self._retargeter.compute_pose(
                snapshot.body.body_poses_24x7, calibrate_pitch_bias=True, calibrate_yaw_bias=True
            )
            self._sink.send_track(
                target.pitch_rad,
                target.yaw_rad,
                max_speed_rad_s=self._config.max_speed_rad_s,
                max_accel_rad_s2=self._config.max_accel_rad_s2,
                pose_source=True,
            )
            self._zero_on_next_headset = False
            self._maybe_log_neutral(target.pitch_rad, target.yaw_rad)
            self._last_source_mode = "body_relative"
            self._last_cmd_pitch = target.pitch_rad
            self._last_cmd_yaw = target.yaw_rad
            return self._build_telemetry("TRACKING", cpp_tel)

        if snapshot.headset_fresh and snapshot.headset is not None:
            if self._zero_on_next_headset:
                current = (
                    math.radians(self._config.pitch_offset_deg),
                    math.radians(self._config.yaw_offset_deg),
                )
                self._zero_on_next_headset = False
            else:
                current = (
                    (cpp_tel.command_pitch_rad, cpp_tel.command_yaw_rad)
                    if cpp_tel is not None
                    else (self._last_cmd_pitch, self._last_cmd_yaw)
                )
            target = self._retargeter.compute_headset(
                snapshot.headset.quat_xyzw, current_pitch_yaw=current
            )
            self._sink.send_track(
                target.pitch_rad,
                target.yaw_rad,
                max_speed_rad_s=self._config.max_speed_rad_s,
                max_accel_rad_s2=self._config.max_accel_rad_s2,
                pose_source=False,
            )
            self._last_source_mode = "headset"
            self._last_cmd_pitch = target.pitch_rad
            self._last_cmd_yaw = target.yaw_rad
            return self._build_telemetry("TRACKING", cpp_tel)

        self._sink.send_hold()
        self._last_source_mode = "headset_stale"
        return self._build_telemetry("HOLDING", cpp_tel)

    def _maybe_log_neutral(self, cmd_pitch_rad: float, cmd_yaw_rad: float) -> None:
        if self._logged_neutral:
            return
        bp = self._retargeter._pose_pitch_bias_rad
        by = self._retargeter._pose_yaw_bias_rad
        if bp is not None or by is not None:
            self._logged_neutral = True
            print(
                f"[head] neutral calibrated: raw_bias_pitch={math.degrees(bp or 0.0):+.1f}deg "
                f"raw_bias_yaw={math.degrees(by or 0.0):+.1f}deg -> "
                f"cmd=({math.degrees(cmd_pitch_rad):+.1f}, {math.degrees(cmd_yaw_rad):+.1f})deg",
                flush=True,
            )

    def _build_telemetry(
        self, fallback_state: str, cpp_tel: HeadTelemetryPacket | None
    ) -> HeadTelemetry:
        if cpp_tel is not None:
            return HeadTelemetry(
                enabled=self._config.enabled,
                state=cpp_tel.state.name,
                source_mode=self._last_source_mode,
                measured_pitch_rad=round(cpp_tel.measured_pitch_rad, 5),
                measured_yaw_rad=round(cpp_tel.measured_yaw_rad, 5),
                command_pitch_rad=round(cpp_tel.command_pitch_rad, 5),
                command_yaw_rad=round(cpp_tel.command_yaw_rad, 5),
                velocity_pitch_rad_s=round(cpp_tel.velocity_pitch_rad_s, 5),
                velocity_yaw_rad_s=round(cpp_tel.velocity_yaw_rad_s, 5),
                watchdog_trips=cpp_tel.watchdog_trips,
                rx_valid_count=cpp_tel.rx_valid_count,
                rx_rejected_count=cpp_tel.rx_rejected_count,
                packet_age_ms=cpp_tel.last_packet_age_ms,
            )
        return HeadTelemetry(
            enabled=self._config.enabled,
            state=fallback_state,
            source_mode=self._last_source_mode,
            command_pitch_rad=round(self._last_cmd_pitch, 5),
            command_yaw_rad=round(self._last_cmd_yaw, 5),
        )

    def close(self) -> None:
        if self._owns_sink and isinstance(self._sink, HeadTargetUdpClient):
            self._sink.close()

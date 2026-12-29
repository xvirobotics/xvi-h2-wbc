"""Tests for head kinematics, braking trajectory, service, and C++20 UDP wire interop."""

from __future__ import annotations

import math
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import numpy as np
import pytest

from xvi_teleop.core.bus import XrHeadsetSample, XrSnapshot
from xvi_teleop.core.config import HeadConfig
from xvi_teleop.head.kinematics import (
    H2_HEAD_PITCH_LIMITS_RAD,
    H2_HEAD_YAW_LIMITS_RAD,
    RelativeHeadsetRetargeter,
    openxr_look_pitch_yaw,
    spine3_relative_look_pitch_yaw,
)
from xvi_teleop.head.protocol import (
    HeadChannelState,
    HeadCommandMode,
    HeadTargetPacket,
    HeadTargetUdpClient,
    decode_head_target_packet,
    encode_head_target_packet,
)
from xvi_teleop.head.service import HeadTrackingService
from xvi_teleop.head.trajectory import step_bounded_trajectory


def _quat_from_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> tuple[float, ...]:
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    s = math.sin(angle_rad / 2.0) / norm
    return (ax * s, ay * s, az * s, math.cos(angle_rad / 2.0))


def test_openxr_sign_convention_and_roll_invariance() -> None:
    # Looking down 30 deg (rotation -30 deg about OpenXR +X) -> +30 deg pitch.
    q_down = _quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(-30.0))
    pitch, yaw = openxr_look_pitch_yaw(q_down)
    assert math.isclose(math.degrees(pitch), 30.0, abs_tol=1e-6)
    assert math.isclose(yaw, 0.0, abs_tol=1e-6)

    # Turning left 45 deg (rotation +45 deg about OpenXR +Y) -> +45 deg yaw.
    q_left = _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(45.0))
    pitch, yaw = openxr_look_pitch_yaw(q_left)
    assert math.isclose(pitch, 0.0, abs_tol=1e-6)
    assert math.isclose(math.degrees(yaw), 45.0, abs_tol=1e-6)

    # Pure roll about OpenXR -Z must produce zero pitch and zero yaw.
    q_roll = _quat_from_axis_angle((0.0, 0.0, -1.0), math.radians(35.0))
    pitch, yaw = openxr_look_pitch_yaw(q_roll)
    assert math.isclose(pitch, 0.0, abs_tol=1e-6)
    assert math.isclose(yaw, 0.0, abs_tol=1e-6)


def test_spine3_pose_retarget_and_bumpless_mode_handoff() -> None:
    # Neutral poses (Spine3 == Head) must map to (0, 0).
    poses = np.zeros((24, 7), dtype=np.float64)
    poses[:, 6] = 1.0
    p, y = spine3_relative_look_pitch_yaw(poses)
    assert math.isclose(p, 0.0, abs_tol=1e-9)
    assert math.isclose(y, 0.0, abs_tol=1e-9)

    # Switching from POSE -> headset must engage bumplessly from current target.
    retargeter = RelativeHeadsetRetargeter()
    poses[15, 3:7] = _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(25.0))
    pose_target = retargeter.compute_pose(poses)
    assert abs(pose_target.yaw_rad) > 0.3

    q_head = _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(-10.0))
    after_switch = retargeter.compute_headset(q_head)
    assert math.isclose(after_switch.pitch_rad, pose_target.pitch_rad, abs_tol=1e-6)
    assert math.isclose(after_switch.yaw_rad, pose_target.yaw_rad, abs_tol=1e-6)


def test_bounded_trajectory_never_overshoots_under_reversals() -> None:
    bounds = (H2_HEAD_PITCH_LIMITS_RAD, H2_HEAD_YAW_LIMITS_RAD)
    pos = (0.0, 0.0)
    vel = (0.0, 0.0)
    for step in range(300):
        desired = (3.0, 4.0) if (step // 75) % 2 == 0 else (-3.0, -4.0)
        pos, vel = step_bounded_trajectory(
            pos, vel, desired, bounds, max_speed=3.0, max_accel=12.0, dt=0.02
        )
        assert bounds[0][0] - 1e-9 <= pos[0] <= bounds[0][1] + 1e-9
        assert bounds[1][0] - 1e-9 <= pos[1] <= bounds[1][1] + 1e-9
        assert abs(vel[0]) <= 3.0 + 1e-9
        assert abs(vel[1]) <= 3.0 + 1e-9


def test_head_service_pose_stale_holds_without_falling_back() -> None:
    class _SpySink:
        def __init__(self) -> None:
            self.events: list[str] = []

        def send_track(self, *_a: object, **_k: object) -> int:
            self.events.append("track")
            return len(self.events)

        def send_hold(self) -> int:
            self.events.append("hold")
            return len(self.events)

        def send_recenter(self) -> int:
            self.events.append("recenter")
            return len(self.events)

        def send_release(self) -> int:
            self.events.append("release")
            return len(self.events)

    sink = _SpySink()
    svc = HeadTrackingService(HeadConfig(enabled=True), sink=sink)
    snap_headset_only = XrSnapshot(
        headset_fresh=True,
        body_fresh=False,
        headset=XrHeadsetSample(
            source_stamp_ns=100,
            observed_monotonic_ns=100,
            position_xyz=(0.0, 1.5, 0.0),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        ),
    )
    tel = svc.step(snap_headset_only, prefer_pose_mode=True)
    assert sink.events == ["hold"]
    assert tel.source_mode == "pose_stale"

    svc.request_recenter()
    tel2 = svc.step(snap_headset_only, prefer_pose_mode=False)
    assert sink.events[-1] == "recenter"
    assert tel2.state == "RECENTERING"


def test_cpp20_unit_tests_pass_under_o2_and_fast_math() -> None:
    cpp_dir = Path(__file__).resolve().parents[1] / "cpp"
    with tempfile.TemporaryDirectory() as td:
        for name, flags in (
            ("o2", ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]),
            ("fastmath", ["-std=c++20", "-O3", "-ffast-math", "-Wall", "-Wextra", "-Werror"]),
        ):
            exe = Path(td) / f"head_test_{name}"
            subprocess.run(
                [
                    "g++",
                    *flags,
                    f"-I{cpp_dir}",
                    str(cpp_dir / "head_target_channel_test.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            subprocess.run([str(exe)], check=True)


def test_python_to_cpp20_udp_wire_interop() -> None:
    """Proves Python HeadTargetUdpClient and C++20 HeadTargetChannel interoperate live over UDP."""
    cpp_dir = Path(__file__).resolve().parents[1] / "cpp"
    harness_src = r"""
#include "head_target_channel.hpp"
#include <iostream>
#include <thread>
int main() {
  xvi_teleop::HeadChannelConfig cfg;
  cfg.udp_port = 0;
  cfg.send_telemetry_reply = true;
  xvi_teleop::HeadTargetChannel ch(cfg);
  if (!ch.Open()) return 2;
  std::cout << ch.bound_port() << std::endl;
  for (int i = 0; i < 60; ++i) {
    (void)ch.Step(0.05, -0.05, 0.02, xvi_teleop::MonotonicNowNs());
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "harness.cpp"
        exe_path = Path(td) / "harness"
        src_path.write_text(harness_src, encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{cpp_dir}", str(src_path), "-o", str(exe_path)],
            check=True,
        )
        proc = subprocess.Popen([str(exe_path)], stdout=subprocess.PIPE, text=True)
        try:
            assert proc.stdout is not None
            port = int(proc.stdout.readline().strip())
            client = HeadTargetUdpClient(host="127.0.0.1", port=port)
            try:
                # Send one corrupted packet (must increment rx_rejected_count) + valid TRACK packets.
                bad = bytearray(
                    encode_head_target_packet(
                        HeadTargetPacket(
                            mode=HeadCommandMode.TRACK,
                            sequence=1,
                            session_id=client.session_id,
                            target_pitch_rad=0.25,
                            target_yaw_rad=-0.4,
                        )
                    )
                )
                bad[24] ^= 0xFF
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as raw_s:
                    raw_s.sendto(bytes(bad), ("127.0.0.1", port))

                tel = None
                for _ in range(15):
                    client.send_track(0.25, -0.40, max_speed_rad_s=1.8, max_accel_rad_s2=6.0)
                    time.sleep(0.025)
                    tel = client.poll_telemetry()
                    if tel is not None and tel.rx_valid_count >= 3:
                        break
                assert tel is not None
                assert tel.state == HeadChannelState.TRACKING
                assert tel.rx_valid_count >= 3
                assert tel.rx_rejected_count >= 1
                assert math.isclose(tel.measured_pitch_rad, 0.05, abs_tol=1e-4)
                assert tel.command_pitch_rad > 0.05
                assert tel.command_yaw_rad < -0.05
            finally:
                client.close()
        finally:
            proc.wait(timeout=5)
            assert proc.returncode == 0


def test_python_packet_codec_rejects_corrupted_crc() -> None:
    raw = bytearray(
        encode_head_target_packet(
            HeadTargetPacket(mode=HeadCommandMode.HOLD, sequence=5, session_id=9)
        )
    )
    raw[10] ^= 0x01
    with pytest.raises(ValueError, match="CRC-32"):
        decode_head_target_packet(bytes(raw))


def test_headset_retargeter_no_yaw_to_pitch_coupling_under_tilted_neutral() -> None:
    """Tilted calibration pose must never leak horizontal yaw turns into pitch."""
    retargeter = RelativeHeadsetRetargeter(
        pitch_limits_rad=(math.radians(-25.0), math.radians(45.0)),
        yaw_limits_rad=(math.radians(-90.0), math.radians(90.0)),
    )
    # Neutral captured while looking 20 deg down.
    q_neutral = _quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(-20.0))
    first = retargeter.compute_headset(q_neutral)
    assert math.isclose(first.pitch_rad, 0.0, abs_tol=1e-6)
    assert math.isclose(first.yaw_rad, 0.0, abs_tol=1e-6)

    # Rotate 70 deg left around world +Y while maintaining exact same 20 deg down tilt.
    from xvi_teleop.head.kinematics import quat_multiply_xyzw

    q_turn_left = quat_multiply_xyzw(
        _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(70.0)), q_neutral
    )
    turned = retargeter.compute_headset(q_turn_left)
    assert math.isclose(turned.pitch_rad, 0.0, abs_tol=1e-5)
    assert math.isclose(math.degrees(turned.yaw_rad), 70.0, abs_tol=1e-4)


def test_body_relative_head_tracking_ignores_torso_rotation_and_supports_signs() -> None:
    """Turning torso +60 deg while turning neck -20 deg right must command -20 deg right."""
    from xvi_teleop.core.bus import XrBodySample
    from xvi_teleop.head.kinematics import quat_multiply_xyzw

    def _make_poses(
        torso_yaw_deg: float, neck_yaw_deg: float, head_pitch_down_deg: float
    ) -> np.ndarray:
        poses = np.zeros((24, 7), dtype=np.float64)
        poses[:, 6] = 1.0
        q_torso = _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(torso_yaw_deg))
        q_head = quat_multiply_xyzw(
            _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(torso_yaw_deg + neck_yaw_deg)),
            _quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(-head_pitch_down_deg)),
        )
        poses[9, 3:7] = q_torso
        poses[15, 3:7] = q_head
        return poses

    # Startup with 10 deg facial-mount tilt, then torso rotates +60 deg while neck turns -20 deg right.
    ret = RelativeHeadsetRetargeter()
    p0 = _make_poses(0.0, 0.0, 10.0)
    s0 = ret.compute_pose(p0, calibrate_pitch_bias=True)
    assert math.isclose(s0.pitch_rad, 0.0, abs_tol=1e-6)
    assert math.isclose(s0.yaw_rad, 0.0, abs_tol=1e-6)

    p1 = _make_poses(60.0, -20.0, 25.0)
    s1 = ret.compute_pose(p1, calibrate_pitch_bias=True)
    assert math.isclose(math.degrees(s1.yaw_rad), -20.0, abs_tol=1e-4)
    assert math.isclose(math.degrees(s1.pitch_rad), 15.0, abs_tol=1e-4)

    # Explicit sign inversion flips both axes cleanly.
    ret_inv = RelativeHeadsetRetargeter(pitch_sign=-1.0, yaw_sign=-1.0)
    ret_inv.compute_pose(p0, calibrate_pitch_bias=True)
    s1_inv = ret_inv.compute_pose(p1, calibrate_pitch_bias=True)
    assert math.isclose(math.degrees(s1_inv.yaw_rad), 20.0, abs_tol=1e-4)
    assert math.isclose(math.degrees(s1_inv.pitch_rad), -15.0, abs_tol=1e-4)

    # HeadTrackingService prefers body_relative in PLANNER mode when body_fresh is True.
    class _RecSink:
        def __init__(self) -> None:
            self.cmds: list[tuple[float, float]] = []

        def send_track(self, p: float, y: float, **_k: object) -> int:
            self.cmds.append((p, y))
            return len(self.cmds)

        def send_hold(self) -> int:
            return 0

        def send_recenter(self) -> int:
            return 0

        def send_release(self) -> int:
            return 0

    sink = _RecSink()
    svc = HeadTrackingService(HeadConfig(enabled=True, prefer_body_relative=True), sink=sink)
    snap0 = XrSnapshot(
        body_fresh=True,
        body=XrBodySample(1, 100, tuple(tuple(float(x) for x in r) for r in p0)),
    )
    snap1 = XrSnapshot(
        body_fresh=True,
        body=XrBodySample(2, 200, tuple(tuple(float(x) for x in r) for r in p1)),
    )
    svc.step(snap0, prefer_pose_mode=False)
    tel = svc.step(snap1, prefer_pose_mode=False)
    assert tel.source_mode == "body_relative"
    assert math.isclose(math.degrees(sink.cmds[-1][1]), -20.0, abs_tol=1e-4)
    assert math.isclose(math.degrees(sink.cmds[-1][0]), 15.0, abs_tol=1e-4)


def test_head_recalibrate_neutral_zeroes_large_pitch_and_yaw_bias() -> None:
    """ABXY recalibration zeroes >15 deg pitch & yaw PICO mount/skeleton offsets to (0, 0)."""
    from xvi_teleop.core.bus import XrBodySample
    from xvi_teleop.head.kinematics import quat_multiply_xyzw

    def _make_poses(torso_yaw_deg: float, neck_yaw_deg: float, pitch_down_deg: float) -> np.ndarray:
        poses = np.zeros((24, 7), dtype=np.float64)
        poses[:, 6] = 1.0
        q_torso = _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(torso_yaw_deg))
        q_head_yaw = _quat_from_axis_angle(
            (0.0, 1.0, 0.0), math.radians(torso_yaw_deg + neck_yaw_deg)
        )
        q_pitch = _quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(-pitch_down_deg))
        q_head = quat_multiply_xyzw(q_head_yaw, q_pitch)
        poses[9, 3:7] = q_torso
        poses[15, 3:7] = q_head
        return poses

    class _RecSink:
        def __init__(self) -> None:
            self.cmds: list[tuple[float, float]] = []

        def send_track(self, p: float, y: float, **_k: object) -> int:
            self.cmds.append((p, y))
            return len(self.cmds)

        def send_hold(self) -> int:
            return 0

        def send_recenter(self) -> int:
            return 0

        def send_release(self) -> int:
            return 0

    sink = _RecSink()
    svc = HeadTrackingService(HeadConfig(enabled=True, prefer_body_relative=True), sink=sink)
    # Initial frame while operator looked down at laptop (+30 deg down, -18 deg right)
    snap_laptop = XrSnapshot(
        session_id="s1",
        body_fresh=True,
        body=XrBodySample(
            1, 100, tuple(tuple(float(x) for x in r) for r in _make_poses(0.0, -18.0, 30.0))
        ),
    )
    svc.step(snap_laptop, prefer_pose_mode=False)
    # Operator stands level (PICO raw Spine3->Head reads +24 deg pitch, -14 deg yaw)
    # and presses ABXY
    svc.recalibrate_neutral()
    snap_abxy = XrSnapshot(
        session_id="s1",
        body_fresh=True,
        body=XrBodySample(
            2, 200, tuple(tuple(float(x) for x in r) for r in _make_poses(0.0, -14.0, 24.0))
        ),
    )
    svc.step(snap_abxy, prefer_pose_mode=False)
    assert math.isclose(math.degrees(sink.cmds[-1][0]), 0.0, abs_tol=1e-4)
    assert math.isclose(math.degrees(sink.cmds[-1][1]), 0.0, abs_tol=1e-4)

    # Operator turns head +20 deg left and tilts +10 deg down relative to ABXY neutral
    snap_move = XrSnapshot(
        session_id="s1",
        body_fresh=True,
        body=XrBodySample(
            3, 300, tuple(tuple(float(x) for x in r) for r in _make_poses(0.0, 6.0, 34.0))
        ),
    )
    svc.step(snap_move, prefer_pose_mode=False)
    assert math.isclose(math.degrees(sink.cmds[-1][0]), 10.0, abs_tol=1e-3)
    assert math.isclose(math.degrees(sink.cmds[-1][1]), 20.0, abs_tol=1e-3)

    # Also verify headset-only fallback recalibrate_neutral zeroes tilted headset to (0, 0)
    sink_hs = _RecSink()
    svc_hs = HeadTrackingService(HeadConfig(enabled=True, prefer_body_relative=False), sink=sink_hs)
    q_tilted = _quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(-24.0))
    svc_hs.step(
        XrSnapshot(
            session_id="s1",
            headset_fresh=True,
            headset=XrHeadsetSample(1, 100, (0.0, 1.5, 0.0), q_tilted),
        ),
        prefer_pose_mode=False,
    )
    q_moved = _quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(-10.0))
    svc_hs.step(
        XrSnapshot(
            session_id="s1",
            headset_fresh=True,
            headset=XrHeadsetSample(2, 200, (0.0, 1.5, 0.0), q_moved),
        ),
        prefer_pose_mode=False,
    )
    assert abs(math.degrees(sink_hs.cmds[-1][0])) > 5.0
    svc_hs.recalibrate_neutral()
    svc_hs.step(
        XrSnapshot(
            session_id="s1",
            headset_fresh=True,
            headset=XrHeadsetSample(3, 300, (0.0, 1.5, 0.0), q_moved),
        ),
        prefer_pose_mode=False,
    )
    assert math.isclose(math.degrees(sink_hs.cmds[-1][0]), 0.0, abs_tol=1e-4)
    assert math.isclose(math.degrees(sink_hs.cmds[-1][1]), 0.0, abs_tol=1e-4)

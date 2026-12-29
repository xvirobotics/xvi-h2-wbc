#!/usr/bin/env python3
"""Motor-free end-to-end live ZMQ stress & wire-integrity test for H2 Locomotion Planner bridge.

Launches the real ``runtime/planner/bridge.py`` subprocess in the caller's Python (zero PyTorch),
drives it with a real-time 50 Hz simulated controller + PICO joystick stream across all
locomotion modes, Hybrid VR3PT, POSE/PLANNER switches, and operator stop, and verifies:
  - PLANNER_READY within 30 s
  - Zero rejected replans / zero PublicationErrors / zero non-finite wire values
  - Exact zero-snap startup from initial_hold_h2.csv
  - Consumer lookahead >= 45 frames (OBS_FUTURE) throughout active playback
  - Consumer-reconstructed trajectory passes root/joint/rotation step bounds
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation
import zmq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/planner"))
import bridge as B  # noqa: E402

import schedule  # noqa: E402


def _free_ports() -> tuple[int, int, int]:
    socks = [socket.socket(), socket.socket(), socket.socket(type=socket.SOCK_DGRAM)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return tuple(int(s.getsockname()[1]) for s in socks)
    finally:
        for s in socks:
            s.close()


def _pack_cmd_in(start: bool, stop: bool, planner: bool) -> bytes:
    return B.pack(
        b"command",
        1,
        1,
        {
            "start": ("u8", np.array([1 if start else 0], dtype="u1")),
            "stop": ("u8", np.array([1 if stop else 0], dtype="u1")),
            "planner": ("u8", np.array([1 if planner else 0], dtype="u1")),
        },
    )


def _pack_planner_in(
    mode: int, speed: float, mv: list[float], fc: list[float], vr3: bool = False
) -> bytes:
    fields = {
        "mode": ("i32", np.array([int(mode)], dtype="<i4")),
        "speed": ("f32", np.array([float(speed)], dtype="<f4")),
        "movement": ("f32", np.array(mv, dtype="<f4").reshape(3)),
        "facing": ("f32", np.array(fc, dtype="<f4").reshape(3)),
    }
    if vr3:
        fields["vr_position"] = (
            "f32",
            np.array([0.3, 0.2, 1.1, 0.3, -0.2, 1.1, 0.0, 0.0, 1.45], dtype="<f4"),
        )
        fields["vr_orientation"] = (
            "f32",
            np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype="<f4"),
        )
    return B.pack(b"planner", 1, 1, fields)


def _pack_smpl_pose_in(frame_idx: int) -> bytes:
    return B.pack(
        b"pose",
        3,
        1,
        {
            "joint_pos": ("f32", np.zeros((1, 31), dtype="<f4")),
            "frame_index": ("i64", np.array([frame_idx], dtype="<i8")),
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--save-wire",
        type=Path,
        default=None,
        help="Optional .npz output of reconstructed 50Hz wire trajectory",
    )
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Shortened 12s smoke run instead of full 60s steady-hold zero-freeze gate",
    )
    ap.add_argument(
        "--profile",
        default="standard",
        choices=("standard", "native"),
        help="H2WBC_PLANNER_PROFILE mode to test",
    )
    args = ap.parse_args()

    pin, pout, pfeed = _free_ports()
    tmp = Path(tempfile.mkdtemp(prefix="planner-bridge-test-"))
    report_path = tmp / "PLANNER.json"
    log_path = tmp / "bridge.log"

    ctx = zmq.Context()
    pub_in = ctx.socket(zmq.PUB)
    pub_in.setsockopt(zmq.LINGER, 0)
    pub_in.bind(f"tcp://127.0.0.1:{pin}")

    sub_out = ctx.socket(zmq.SUB)
    sub_out.setsockopt(zmq.SUBSCRIBE, b"")
    sub_out.setsockopt(zmq.RCVHWM, 2000)
    sub_out.connect(f"tcp://127.0.0.1:{pout}")

    udp_fb = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # Exact one_command.py planner environment (OMP=1, OPENBLAS=1, no torch)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/root"),
        "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TQDM_DISABLE": "1",
        "H2WBC_PLANNER_PROFILE": args.profile,
    }
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]

    log_f = log_path.open("w")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(ROOT / "runtime/planner/bridge.py"),
            "--input-port",
            str(pin),
            "--output-port",
            str(pout),
            "--feedback-port",
            str(pfeed),
            "--report",
            str(report_path),
        ],
        cwd=ROOT,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )

    try:
        t0 = time.monotonic()
        ready_line = None
        while time.monotonic() - t0 < 30.0:
            assert proc.poll() is None, f"bridge exited early:\n{log_path.read_text()}"
            txt = log_path.read_text()
            for line in txt.splitlines():
                if "PLANNER_READY" in line:
                    ready_line = line
                    break
            if ready_line:
                break
            time.sleep(0.05)
        assert ready_line is not None, f"PLANNER_READY timeout:\n{log_path.read_text()}"
        ready_ms = (time.monotonic() - t0) * 1000.0
        print(f"[TEST] Bridge ready in {ready_ms:.0f} ms: {ready_line}", flush=True)

        # Allow ZMQ SUB/PUB handshake to settle while streaming initial controller feedback
        epoch = 0
        play = False
        frame = 0
        pose_packets = 0
        vr3_packets = 0
        cmd_packets = 0
        pose_mode_packets = 0
        last_pkt_start = -1
        last_pkt_end = -1
        min_consumer_lookahead = 10**9

        # Consumer-side merged 50 Hz trajectory (epoch 1 PLANNER session)
        h2_joint_order = json.loads((ROOT / "configs/h2_joint_order.json").read_text())[
            "joint_order"
        ]
        import mujoco

        m_h2 = mujoco.MjModel.from_xml_path(
            str(ROOT / "runtime/planner/assets/h2_description/H2.xml")
        )
        # Inverse permutation: policy joint index -> MJCF dof index (0..30)
        pol_to_mj = np.array(
            [
                int(m_h2.jnt_qposadr[mujoco.mj_name2id(m_h2, mujoco.mjtObj.mjOBJ_JOINT, nm)]) - 7
                for nm in h2_joint_order
            ],
            dtype=np.int64,
        )
        consumer_qpos: dict[int, np.ndarray] = {}
        consumer_epoch1_done = False

        def send_fb():
            udp_fb.sendto(
                json.dumps(
                    dict(
                        ready=True,
                        armed=True,
                        epoch=epoch,
                        play=play,
                        frame=frame,
                        stamp_ns=time.monotonic_ns(),
                    )
                ).encode(),
                ("127.0.0.1", pfeed),
            )

        def drain_out():
            nonlocal epoch, pose_packets, vr3_packets, cmd_packets, pose_mode_packets
            nonlocal last_pkt_start, last_pkt_end, min_consumer_lookahead, play, frame
            while True:
                try:
                    raw = sub_out.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                topic, hdr, fields = B.unpack(raw)
                if topic == b"command":
                    cmd_packets += 1
                    ep = int(B.scalar(fields, "stream_epoch"))
                    if ep > epoch:
                        epoch = ep
                        frame = 0
                        play = False
                elif topic == b"vr3pt":
                    vr3_packets += 1
                elif topic == b"pose":
                    ep = int(B.scalar(fields, "stream_epoch"))
                    if hdr["v"] == 3:
                        pose_mode_packets += 1
                        continue
                    pose_packets += 1
                    fidx = fields["frame_index"][1].reshape(-1)
                    jpos_pol = fields["joint_pos"][1]  # (N, 31)
                    bpos = fields["body_pos"][1][:, 0, :]  # (N, 3)
                    bwxyz = fields["body_quat"][1][:, 0, :]  # (N, 4) wxyz
                    n = len(fidx)
                    assert 50 <= n <= 100, f"bad packet len {n}"
                    if ep == 1 and not consumer_epoch1_done:
                        s_i, e_i = int(fidx[0]), int(fidx[-1])
                        assert e_i - s_i + 1 == n, "non-contiguous frame_index"
                        assert (
                            s_i > last_pkt_start and e_i > last_pkt_end
                        ), f"non-monotonic packet ({s_i},{e_i}) vs ({last_pkt_start},{last_pkt_end})"
                        last_pkt_start, last_pkt_end = s_i, e_i
                        if play:
                            min_consumer_lookahead = min(min_consumer_lookahead, e_i - frame)
                        # Merge frames >= current playback cursor (exact C++ controller merge semantics!)
                        q_mj = np.empty((n, 31), dtype=np.float64)
                        q_mj[:, pol_to_mj] = jpos_pol
                        bxyzw = bwxyz[:, [1, 2, 3, 0]].astype(np.float64)
                        for k in range(n):
                            fi = int(fidx[k])
                            if fi >= frame or fi not in consumer_qpos:
                                consumer_qpos[fi] = np.concatenate(
                                    [bpos[k].astype(np.float64), bxyzw[k], q_mj[k]]
                                )
                        if not play and 0 in consumer_qpos:
                            play = True

        for _ in range(15):
            send_fb()
            drain_out()
            time.sleep(0.02)

        # Enter PLANNER mode (epoch 1)
        pub_in.send(_pack_cmd_in(start=True, stop=False, planner=True))
        t_wait = time.monotonic()
        while (epoch < 1 or not play) and time.monotonic() - t_wait < 5.0:
            send_fb()
            drain_out()
            time.sleep(0.01)
        assert epoch == 1 and play, f"failed to enter PLANNER epoch=1 play={play}"

        # Run real-time 50 Hz multi-phase teleop session (60s continuous steady-hold 0-freeze gate)!
        total_s = 12.0 if args.fast else 66.5
        n_ticks = int(round(total_s * 50))
        arc_yaw = 0.0
        stick_yaw = 0.0
        active_flags = np.zeros(n_ticks, dtype=bool)
        strafe_flags = np.zeros(n_ticks, dtype=bool)
        t_start = time.monotonic()

        for tick in range(n_ticks):
            t_sec = tick * 0.02
            frame = tick
            if args.fast:
                if t_sec < 1.0:
                    msg = _pack_planner_in(0, -1.0, [0, 0, 0], [1, 0, 0])
                elif t_sec < 4.0:
                    msg = _pack_planner_in(1, 0.65, [1, 0, 0], [1, 0, 0])
                    active_flags[tick] = True
                elif t_sec < 6.5:
                    msg = _pack_planner_in(1, 0.60, [0, 1, 0], [1, 0, 0])
                    active_flags[tick] = True
                    strafe_flags[tick] = True
                elif t_sec < 8.5:
                    msg = _pack_planner_in(0, -1.0, [0, 0, 0], [1, 0, 0])
                elif t_sec < 11.5:
                    msg = _pack_planner_in(0, -1.0, [0, 0, 0], [0, 1, 0], vr3=(t_sec > 10.0))
                else:
                    msg = _pack_planner_in(0, -1.0, [0, 0, 0], [0, 1, 0], vr3=False)
            else:
                if t_sec < 1.0:
                    # Pure initial stand hold
                    msg = _pack_planner_in(0, -1.0, [0, 0, 0], [1, 0, 0])
                elif t_sec < 11.0:
                    # 10s continuous steady-hold Forward walk 0.65 m/s (zero-freeze gate!)
                    msg = _pack_planner_in(1, 0.65, [1, 0, 0], [1, 0, 0])
                    active_flags[tick] = True
                elif t_sec < 21.0:
                    # 10s continuous steady-hold Backward walk 0.55 m/s
                    msg = _pack_planner_in(1, 0.55, [-1, 0, 0], [1, 0, 0])
                    active_flags[tick] = True
                elif t_sec < 31.0:
                    # 10s continuous steady-hold Left strafe 0.60 m/s (zero-crossover gate!)
                    msg = _pack_planner_in(1, 0.60, [0, 1, 0], [1, 0, 0])
                    active_flags[tick] = True
                    strafe_flags[tick] = True
                elif t_sec < 41.0:
                    # 10s continuous steady-hold Right strafe 0.60 m/s (L/R symmetry gate!)
                    msg = _pack_planner_in(1, 0.60, [0, -1, 0], [1, 0, 0])
                    active_flags[tick] = True
                    strafe_flags[tick] = True
                elif t_sec < 45.0:
                    # 4s continuous Forward + Left arc turn (+31.5 deg/s @ 20 Hz PICO cadence)
                    if tick % 2 == 0:
                        arc_yaw += math.radians(31.5) * 0.04
                    d_vec = [math.cos(arc_yaw), math.sin(arc_yaw), 0.0]
                    msg = _pack_planner_in(1, 0.60, d_vec, d_vec, vr3=(t_sec >= 43.5))
                    active_flags[tick] = True
                    stick_yaw = arc_yaw
                elif t_sec < 49.0:
                    # 4s continuous Forward + Right arc flip (S-curve, -31.5 deg/s @ 20 Hz)
                    if tick % 2 == 0:
                        arc_yaw -= math.radians(31.5) * 0.04
                    d_vec = [math.cos(arc_yaw), math.sin(arc_yaw), 0.0]
                    msg = _pack_planner_in(1, 0.60, d_vec, d_vec, vr3=False)
                    active_flags[tick] = True
                    stick_yaw = arc_yaw
                elif t_sec < 51.0:
                    # Release right stick while walking -> crisp straight walk along released arc_yaw
                    d_vec = [math.cos(arc_yaw), math.sin(arc_yaw), 0.0]
                    msg = _pack_planner_in(1, 0.60, d_vec, d_vec, vr3=False)
                    active_flags[tick] = True
                elif t_sec < 52.8:
                    # Stop & settle facing arc_yaw
                    f_vec = [math.cos(arc_yaw), math.sin(arc_yaw), 0.0]
                    msg = _pack_planner_in(0, -1.0, [0, 0, 0], f_vec, vr3=False)
                elif t_sec < 56.8:
                    # 4s continuous right-stick Left turn (+31.5 deg/s @ 20 Hz PICO cadence)
                    if tick % 2 == 0:
                        stick_yaw += math.radians(31.5) * 0.04
                    msg = _pack_planner_in(
                        0, -1.0, [0, 0, 0], [math.cos(stick_yaw), math.sin(stick_yaw), 0.0]
                    )
                    active_flags[tick] = True
                elif t_sec < 59.3:
                    # Release right stick -> crisp settle
                    msg = _pack_planner_in(
                        0, -1.0, [0, 0, 0], [math.cos(stick_yaw), math.sin(stick_yaw), 0.0]
                    )
                elif t_sec < 63.3:
                    # 4s continuous right-stick Right turn (-31.5 deg/s @ 20 Hz PICO cadence)
                    if tick % 2 == 0:
                        stick_yaw -= math.radians(31.5) * 0.04
                    msg = _pack_planner_in(
                        0, -1.0, [0, 0, 0], [math.cos(stick_yaw), math.sin(stick_yaw), 0.0]
                    )
                    active_flags[tick] = True
                else:
                    # Release right stick -> crisp settle
                    msg = _pack_planner_in(
                        0, -1.0, [0, 0, 0], [math.cos(stick_yaw), math.sin(stick_yaw), 0.0]
                    )

            pub_in.send(msg)
            send_fb()
            drain_out()
            if tick in consumer_qpos and last_pkt_end >= tick:
                min_consumer_lookahead = min(min_consumer_lookahead, last_pkt_end - tick)
            # Real-time 50 Hz pacing
            next_t = t_start + (tick + 1) * 0.02
            dt_sleep = next_t - time.monotonic()
            if dt_sleep > 0:
                time.sleep(dt_sleep)

        consumer_epoch1_done = True

        # Test rapid PLANNER <-> POSE switches (including mid-walk active replan) + PICO drop/recovery
        expected_modes = [0]
        n_cycles = 1 if args.fast else 6
        for cyc in range(n_cycles):
            # Switch PLANNER -> POSE
            pub_in.send(_pack_cmd_in(start=True, stop=False, planner=False))
            target_ep = epoch + 1
            for k in range(18):
                send_fb()
                if epoch >= target_ep:
                    pub_in.send(_pack_smpl_pose_in(cyc * 100 + k))
                drain_out()
                time.sleep(0.02)
            assert epoch == target_ep, f"POSE switch {cyc} failed: epoch={epoch}"
            expected_modes.append(2)

            # Switch POSE -> PLANNER and inject active walk before next switch
            pub_in.send(_pack_cmd_in(start=True, stop=False, planner=True))
            target_ep = epoch + 1
            for k in range(25):
                send_fb()
                if epoch >= target_ep and play:
                    frame += 1
                    pub_in.send(_pack_planner_in(1, 0.60, [1, 0, 0], [1, 0, 0]))
                drain_out()
                time.sleep(0.02)
            assert epoch == target_ep, f"POSE->PLANNER switch {cyc} failed: epoch={epoch}"
            expected_modes.append(0)
        assert pose_mode_packets >= 5, f"POSE packets too low: {pose_mode_packets}"

        # Test PICO Wi-Fi drop (1.7s silence in PLANNER) -> safe idle -> clean recovery
        if not args.fast:
            for _ in range(90):
                send_fb()
                if play:
                    frame += 1
                drain_out()
                time.sleep(0.02)
            for _ in range(15):
                send_fb()
                if play:
                    frame += 1
                pub_in.send(_pack_planner_in(0, -1.0, [0, 0, 0], [1, 0, 0]))
                drain_out()
                time.sleep(0.02)

        # Clean operator stop
        pub_in.send(_pack_cmd_in(start=False, stop=True, planner=False))
        rc = proc.wait(timeout=5.0)
        assert rc == 0, f"bridge exited with rc={rc}:\n{log_path.read_text()}"

        # Validate PLANNER.json report
        report = json.loads(report_path.read_text())
        assert report.get("operator_stop") is True, report
        assert report.get("rejected", 0) == 0, f"unexpected rejected replans: {report}"
        modes = [e["mode"] for e in report["events"] if e["event"] == "mode"]
        assert modes == expected_modes, f"unexpected mode transitions: {modes} vs {expected_modes}"
        if not args.fast:
            ev_names = [e["event"] for e in report["events"]]
            assert (
                "pico_input_stale_safe_idle" in ev_names
            ), f"missing stale safe idle event: {ev_names}"
            assert "pico_input_recovered" in ev_names, f"missing pico recovery event: {ev_names}"

        # Reconstruct & validate EVERY consumer-side 50 Hz frame!
        traj = np.stack([consumer_qpos[i] for i in range(n_ticks)], axis=0)
        hold = np.loadtxt(ROOT / "runtime/planner/initial_hold_h2.csv", delimiter=",", max_rows=1)
        f0_err = float(np.max(np.abs(traj[:40] - hold[None, :])))
        assert f0_err < 1e-6, f"initial stand hold drift: {f0_err}"
        assert np.isfinite(traj).all(), "non-finite frames in wire trajectory"
        ok_lim, max_root, max_jnt = schedule.step_limits(traj)
        q_norm_err = float(np.max(np.abs(np.linalg.norm(traj[:, 3:7], axis=1) - 1.0)))
        turns = (
            Rotation.from_quat(traj[1:, 3:7]) * Rotation.from_quat(traj[:-1, 3:7]).inv()
        ).magnitude()
        max_rot = float(np.max(turns))
        assert (
            ok_lim and max_rot <= 0.15 and q_norm_err < 1e-3
        ), f"wire seam violation: root={max_root:.4f}m joint={max_jnt:.4f}rad rot={max_rot:.4f}rad"
        assert (
            min_consumer_lookahead >= 45
        ), f"lookahead dropped below OBS_FUTURE(45): {min_consumer_lookahead}"
        assert vr3_packets >= 20, f"Hybrid VR3PT packets too low: {vr3_packets}"

        # Regression gate 1: ZERO mid-motion freezes during continuous steady-hold commands!
        rq_v = np.linalg.norm(np.diff(traj[:, 7:], axis=0, prepend=traj[:1, 7:]), axis=1) * 50.0
        mid_freezes = []
        i = 0
        while i < n_ticks:
            if active_flags[i] and rq_v[i] < 0.05:
                j = i
                while j < n_ticks and active_flags[j] and rq_v[j] < 0.05:
                    j += 1
                # Exclude initial 0.6s onset after switching from idle -> active
                was_steady = (i >= 30) and bool(active_flags[i - 30 : i].all())
                if was_steady and (j - i) >= 6:
                    mid_freezes.append(
                        (round(i * 0.02, 2), round(j * 0.02, 2), round((j - i) * 0.02, 2))
                    )
                i = j
            else:
                i += 1
        assert len(mid_freezes) == 0, f"MID-MOTION FREEZES DETECTED: {mid_freezes}"

        # Regression gate 2: ZERO leg crossovers during lateral strafe in standard profile!
        strafe_crossovers = 0
        if args.profile == "standard" and np.any(strafe_flags):
            from onnx_planner import fk_mujoco_np, load_h2_rig_arrays, quat_xyzw_to_yaw

            rig = load_h2_rig_arrays(ROOT / "models/planner/h2_rig_params.npz")
            s_idx = np.where(strafe_flags)[0]
            # Skip first 0.35s entry transition
            s_idx = s_idx[s_idx > s_idx[0] + 18]
            if len(s_idx):
                pts = fk_mujoco_np(traj[s_idx], rig)
                yws = np.array([quat_xyzw_to_yaw(r[3:7]) for r in traj[s_idx]])
                dw = pts[:, 6, :2] - pts[:, 12, :2]
                dy = np.sin(-yws) * dw[:, 0] + np.cos(-yws) * dw[:, 1]
                strafe_crossovers = int((dy < 0.0).sum())
                assert (
                    strafe_crossovers == 0
                ), f"strafe leg crossover frames={strafe_crossovers}, min_dy={dy.min():.3f}m"

        # Regression gate 3: Crisp turn stop overshoot on right-stick release + S-curve arc tracking!
        turn_overshoots_deg = []
        arc_yaw_metrics = {}
        if not args.fast:
            from onnx_planner import quat_xyzw_to_yaw

            yws_all = np.unwrap(np.array([quat_xyzw_to_yaw(r[3:7]) for r in traj]))
            # Verify forward + left arc (+126 deg cmd) -> right arc flip (-126 deg cmd) -> straight hold
            y_start = float(yws_all[int(round(41.0 * 50))])
            y_peak = float(yws_all[int(round(45.0 * 50))])
            y_flip = float(yws_all[int(round(49.0 * 50))])
            y_str = float(yws_all[int(round(51.0 * 50))])
            arc_left_deg = round(math.degrees(y_peak - y_start), 1)
            arc_right_deg = round(math.degrees(y_flip - y_peak), 1)
            arc_straight_drift_deg = round(math.degrees(y_str - y_flip), 1)
            arc_yaw_metrics = {
                "arc_left_deg": arc_left_deg,
                "arc_right_deg": arc_right_deg,
                "arc_straight_drift_deg": arc_straight_drift_deg,
            }
            assert arc_left_deg >= 85.0, f"forward+left arc turn too weak: {arc_left_deg} deg"
            assert (
                arc_right_deg <= -85.0
            ), f"forward+right S-curve flip too weak: {arc_right_deg} deg"
            for rel_s, end_s, sgn in ((56.8, 59.2, +1.0), (63.3, 66.2, -1.0)):
                i_rel = int(round(rel_s * 50))
                i_end = min(n_ticks - 1, int(round(end_s * 50)))
                ov = math.degrees((yws_all[i_end] - yws_all[i_rel]) * sgn)
                turn_overshoots_deg.append(round(ov, 1))
                assert ov <= 20.0, f"turn release overshoot too high at t={rel_s}s: {ov:+.1f} deg"

        if args.save_wire is not None:
            args.save_wire.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.save_wire, qpos_xyzw=traj, fps=50.0)

        print(
            json.dumps(
                {
                    "passed": True,
                    "profile": args.profile,
                    "frames": n_ticks,
                    "duration_s": total_s,
                    "ready_ms": round(ready_ms, 1),
                    "replans": report.get("replans", 0),
                    "rejected": report.get("rejected", 0),
                    "bridge_min_lookahead": report.get("min_lookahead"),
                    "consumer_min_lookahead": min_consumer_lookahead,
                    "mid_motion_freezes": len(mid_freezes),
                    "strafe_crossovers": strafe_crossovers,
                    "turn_release_overshoots_deg": turn_overshoots_deg,
                    "arc_yaw_metrics": arc_yaw_metrics,
                    "pose_packets": pose_packets,
                    "vr3pt_packets": vr3_packets,
                    "pose_mode_packets": pose_mode_packets,
                    "init_hold_err": f0_err,
                    "max_root_step_mm": round(max_root * 1000.0, 2),
                    "max_joint_step_rad": round(max_jnt, 4),
                    "max_rot_step_rad": round(max_rot, 4),
                    "modes": modes,
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_f.close()
        udp_fb.close()
        pub_in.close(0)
        sub_out.close(0)
        ctx.term()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline unit + end-to-end tests for Unitree Gamepad PLANNER <-> REPLAY mode.

Tests:
  1. GamepadReplayDriver pure state machine (sticks, deadzones, yaw pacing/lead cap, B stand,
     X settle-before-exit hold & timeout).
  2. Real runtime/planner/bridge.py --gamepad-replay subprocess driving repeated
     REPLAY -> PLANNER (walk/turn/strafe/B-stand) -> REPLAY -> PLANNER -> stop cycles.
  3. scripts/eval_replay_log.py skipping streamed planner segments while scoring reference replay clips.
"""

from __future__ import annotations

import csv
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
import zmq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/planner"))
sys.path.insert(0, str(ROOT / "scripts"))

from bridge import scalar, unpack  # noqa: E402
from eval_replay_log import score_session  # noqa: E402
from gamepad_driver import GamepadReplayDriver  # noqa: E402


def test_gamepad_driver_unit() -> None:
    drv = GamepadReplayDriver()
    drv.reset(cur_yaw=0.0, b_seq=0, now=0.0)

    # Deadzone holds IDLE
    cmd, exit_ready, ev = drv.step(
        now=0.04,
        lx=0.05,
        ly=-0.10,
        rx=0.08,
        b_seq=0,
        want_planner=True,
        cur_yaw=0.0,
        is_settled=True,
    )
    assert cmd["mode"] == 0 and cmd["target_vel_mps"] == -1.0 and not exit_ready and ev is None

    # Forward walk (ly > 0)
    cmd, exit_ready, _ = drv.step(
        now=0.08, lx=0.0, ly=1.0, rx=0.0, b_seq=0, want_planner=True, cur_yaw=0.0, is_settled=False
    )
    assert cmd["mode"] == 1
    assert abs(cmd["target_vel_mps"] - 0.70) < 1e-6
    assert cmd["movement_direction"][0] > 0.99 and abs(cmd["movement_direction"][1]) < 1e-6

    # Left strafe (lx < 0 -> +left = +Y)
    cmd, _, _ = drv.step(
        now=0.12, lx=-1.0, ly=0.0, rx=0.0, b_seq=0, want_planner=True, cur_yaw=0.0, is_settled=False
    )
    assert cmd["mode"] == 1
    assert abs(cmd["target_vel_mps"] - 0.70) < 1e-6
    # Backward walk (ly < 0) reaches back_walk (>= 0.52 m/s, full 0.70 m/s)
    cmd_b, _, _ = drv.step(
        now=0.14, lx=0.0, ly=-1.0, rx=0.0, b_seq=0, want_planner=True, cur_yaw=0.0, is_settled=False
    )
    assert cmd_b["mode"] == 1 and abs(cmd_b["target_vel_mps"] - 0.70) < 1e-6
    assert cmd_b["movement_direction"][0] < -0.99 and abs(cmd_b["movement_direction"][1]) < 1e-6
    assert abs(cmd["movement_direction"][0]) < 1e-6 and cmd["movement_direction"][1] > 0.99

    # Right stick CW turn (rx > 0 -> -yaw) paced at >= 40 ms and clamped to <= 38 deg lead
    yaws = []
    t = 0.20
    for _ in range(30):
        t += 0.04
        cmd, _, _ = drv.step(
            now=t, lx=0.0, ly=0.0, rx=1.0, b_seq=0, want_planner=True, cur_yaw=0.0, is_settled=False
        )
        yaws.append(math.atan2(cmd["facing_direction"][1], cmd["facing_direction"][0]))
    assert yaws[0] < 0.0 and yaws[-1] < yaws[0]
    assert abs(yaws[-1]) <= drv.TURN_MAX_LEAD_RAD + 1e-6

    # B button immediately stops motion & aligns facing to cur_yaw
    cmd, exit_ready, ev = drv.step(
        now=t + 0.04,
        lx=0.0,
        ly=0.8,
        rx=0.8,
        b_seq=1,
        want_planner=True,
        cur_yaw=0.25,
        is_settled=False,
    )
    assert ev == "planner_b_stand" and cmd["mode"] == 0 and not exit_ready
    assert abs(math.atan2(cmd["facing_direction"][1], cmd["facing_direction"][0]) - 0.25) < 1e-4

    # Exit via X (want_planner=False): waits until settled for >= SETTLE_HOLD_S
    t_exit = t + 0.10
    cmd, exit_ready, ev = drv.step(
        now=t_exit,
        lx=0.0,
        ly=0.9,
        rx=0.0,
        b_seq=1,
        want_planner=False,
        cur_yaw=0.25,
        is_settled=False,
    )
    assert ev == "planner_settle_requested" and cmd["mode"] == 0 and not exit_ready
    cmd, exit_ready, _ = drv.step(
        now=t_exit + 0.10,
        lx=0.0,
        ly=0.0,
        rx=0.0,
        b_seq=1,
        want_planner=False,
        cur_yaw=0.25,
        is_settled=True,
    )
    assert not exit_ready
    cmd, exit_ready, ev = drv.step(
        now=t_exit + 0.36,
        lx=0.0,
        ly=0.0,
        rx=0.0,
        b_seq=1,
        want_planner=False,
        cur_yaw=0.25,
        is_settled=True,
    )
    assert exit_ready and ev == "planner_settled_exit"

    # Timeout fallback if never settled
    drv.reset(cur_yaw=0.0, b_seq=1, now=10.0)
    _, exit_ready, _ = drv.step(
        now=10.0, lx=0.0, ly=0.0, rx=0.0, b_seq=1, want_planner=False, cur_yaw=0.0, is_settled=False
    )
    assert not exit_ready
    _, exit_ready, ev = drv.step(
        now=12.3, lx=0.0, ly=0.0, rx=0.0, b_seq=1, want_planner=False, cur_yaw=0.0, is_settled=False
    )
    assert exit_ready and ev == "planner_timeout_exit"
    print("GAMEPAD_DRIVER_UNIT_PASS")


def _free_port(udp: bool = False) -> int:
    kind = socket.SOCK_DGRAM if udp else socket.SOCK_STREAM
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_bridge_gamepad_replay_e2e() -> None:
    out_port = _free_port(udp=False)
    fb_port = _free_port(udp=True)
    with tempfile.TemporaryDirectory() as td:
        report = Path(td) / "PLANNER.json"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["TQDM_DISABLE"] = "1"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(ROOT / "runtime/planner/bridge.py"),
                "--gamepad-replay",
                "--output-port",
                str(out_port),
                "--feedback-port",
                str(fb_port),
                "--report",
                str(report),
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"command")
        sub.setsockopt(zmq.SUBSCRIBE, b"pose")
        sub.connect(f"tcp://127.0.0.1:{out_port}")
        fb_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        try:
            # Wait for PLANNER_READY
            assert proc.stdout is not None
            deadline = time.monotonic() + 30.0
            ready = False
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"bridge exited early: rc={proc.poll()}")
                if "PLANNER_READY" in line:
                    ready = True
                    break
            assert ready, "bridge did not report PLANNER_READY"

            # Simulated C++ PlannerPoseInput state
            state = {
                "epoch": 0,
                "mode": -1,
                "frame": 0,
                "ready": 0,
                "armed": 1,
                "play": 0,
                "stop": 0,
                "encoder": 0,
                "in_planner": 0,
                "want_planner": 0,
                "want_planner_seq": 0,
                "b_seq": 0,
                "pad_lx": 0.0,
                "pad_ly": 0.0,
                "pad_rx": 0.0,
                "pad_keys": 0,
            }
            pose_frames_by_epoch: dict[int, int] = {}
            jorder = json.loads((ROOT / "configs/h2_joint_order.json").read_text())["joint_order"]
            head_idx = [jorder.index("head_pitch_joint"), jorder.index("head_yaw_joint")]
            head_slices: list[tuple[np.ndarray, np.ndarray]] = []
            commands_seen: list[tuple[int, int]] = []

            def send_fb() -> None:
                msg = {**state, "stamp_ns": time.monotonic_ns()}
                fb_sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", fb_port))

            def pump(duration_s: float) -> None:
                end = time.monotonic() + duration_s
                while time.monotonic() < end:
                    send_fb()
                    while True:
                        try:
                            raw = sub.recv(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        topic, _, fields = unpack(raw)
                        ep = int(scalar(fields, "stream_epoch"))
                        if topic == b"command":
                            md = int(scalar(fields, "stream_mode"))
                            if ep > state["epoch"]:
                                state["epoch"] = ep
                                state["mode"] = md
                                state["in_planner"] = 1 if md == 0 else 0
                                state["play"] = 0
                                state["frame"] = 0
                                commands_seen.append((ep, md))
                        elif topic == b"pose" and ep == state["epoch"] and state["mode"] == 0:
                            idx_arr = fields["frame_index"][1]
                            pose_frames_by_epoch[ep] = max(
                                pose_frames_by_epoch.get(ep, 0), int(idx_arr[-1])
                            )
                            head_slices.append(
                                (
                                    fields["joint_pos"][1][:, head_idx].copy(),
                                    fields["joint_vel"][1][:, head_idx].copy(),
                                )
                            )
                            state["play"] = 1
                    if state["in_planner"] and state["play"]:
                        state["frame"] += 1
                    time.sleep(0.02)

            # 1. Idle in REPLAY: no mode switches
            pump(0.25)
            assert commands_seen == [], f"unexpected mode switch while idle: {commands_seen}"

            # 2. Press X -> enter PLANNER (epoch 1, mode 0)
            state["want_planner"] = 1
            state["want_planner_seq"] = 1
            pump(0.5)
            assert (1, 0) in commands_seen, commands_seen
            assert pose_frames_by_epoch.get(1, 0) >= 50, pose_frames_by_epoch

            # 3. Walk forward + backward (verify head stays locked!) + turn right + strafe + B stand
            state["pad_ly"] = 0.85
            pump(0.6)
            state["pad_ly"] = -0.95
            pump(0.8)
            state["pad_ly"] = 0.0
            state["pad_rx"] = 0.75
            pump(0.5)
            state["pad_rx"] = 0.0
            state["pad_lx"] = -0.80
            pump(0.5)
            state["pad_lx"] = 0.0
            state["b_seq"] = 1
            pump(0.4)

            # 4. Press X -> settle & return to REPLAY (epoch 2, mode 3)
            state["want_planner"] = 0
            state["want_planner_seq"] = 2
            pump(2.6)
            assert (2, 3) in commands_seen, f"expected return to REPLAY (2, 3), got {commands_seen}"
            assert state["in_planner"] == 0

            # 5. Re-enter PLANNER a second time (epoch 3, mode 0)
            state["want_planner"] = 1
            state["want_planner_seq"] = 3
            pump(0.6)
            assert (3, 0) in commands_seen, f"expected 2nd PLANNER (3, 0), got {commands_seen}"
            assert pose_frames_by_epoch.get(3, 0) >= 50, pose_frames_by_epoch

            # 6. Controller hardware stop -> clean bridge exit
            state["stop"] = 1
            for _ in range(5):
                send_fb()
                time.sleep(0.02)
            rc = proc.wait(timeout=10.0)
            assert rc == 0, f"bridge exited with rc={rc}"
            rep = json.loads(report.read_text())
            assert rep.get("stopped_by_controller") is True
            assert rep.get("rejected", 0) == 0, rep
            assert rep.get("replans", 0) >= 2, rep
            assert head_slices, "no pose packets observed"
            all_hp = np.concatenate([h[0] for h in head_slices], axis=0)
            all_hv = np.concatenate([h[1] for h in head_slices], axis=0)
            assert (
                float(np.max(np.ptp(all_hp, axis=0))) < 1e-5
            ), f"head moved in planner: {np.ptp(all_hp, axis=0)}"
            assert (
                float(np.max(np.abs(all_hv))) < 1e-5
            ), f"non-zero head vel: {np.max(np.abs(all_hv))}"
            print(
                f"BRIDGE_GAMEPAD_REPLAY_E2E_PASS commands={commands_seen} "
                f"replans={rep.get('replans')} rejected={rep.get('rejected')}"
            )
        finally:
            sub.close(0)
            fb_sock.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def test_eval_skips_streamed_planner() -> None:
    """Verify eval_replay_log ignores streamed planner rows and scores reference clips cleanly."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # 20 ticks of streamed planner + 20 ticks of lunge replay (frames 0..19 of 20)
        rows = [("streamed", 1, i, 60) for i in range(20)] + [
            ("lunge", 1, i, 20) for i in range(20)
        ]

        def write_csv(name: str, cols: list[str], vals_fn) -> None:
            with (d / name).open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["idx", "t_ms", "t_rel_ms", "t_ros", "cnt"] + cols)
                for idx, item in enumerate(rows):
                    w.writerow([idx, idx * 20, idx * 20, 0, idx] + vals_fn(item))

        write_csv("motion_name.csv", ["name"], lambda it: [it[0]])
        write_csv("motion_playing.csv", ["play"], lambda it: [it[1]])
        write_csv("reference_frame.csv", ["frame"], lambda it: [it[2]])
        write_csv("reference_timesteps.csv", ["total"], lambda it: [it[3]])
        write_csv("q.csv", [f"q{i}" for i in range(31)], lambda _: [0.0] * 31)
        write_csv("ref_q.csv", [f"q{i}" for i in range(31)], lambda _: [0.0] * 31)
        write_csv("base_quat.csv", ["w", "x", "y", "z"], lambda _: [1.0, 0.0, 0.0, 0.0])

        summary = score_session(d)
        assert summary["segment_count"] == 1, summary
        assert summary["completed_count"] == 1, summary
        assert summary["segments"][0]["clip"] == "lunge", summary
        print("EVAL_SKIP_STREAMED_PASS")


if __name__ == "__main__":
    test_gamepad_driver_unit()
    test_eval_skips_streamed_planner()
    test_bridge_gamepad_replay_e2e()
    print("ALL_GAMEPAD_REPLAY_PLANNER_TESTS_PASS")

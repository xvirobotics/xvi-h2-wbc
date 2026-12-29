#!/usr/bin/env python3
"""Unit tests for body-pose health gating and controller-only PICO PLANNER decoupling."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))

from h2wbc_teleop.utils.teleop.body_pose_guard import (
    check_body_pose_health,
    read_xrt_controller_snapshot,
    validate_body_poses_np,
)


class _DummyReader:
    def __init__(self, sample, disconnected=False):
        self._sample = sample
        self.disconnected = disconnected

    def get_latest(self):
        return self._sample


class _DummyXrtControllerOnly:
    def __init__(self, stamp_ns: int = 123_456_789):
        self._stamp = stamp_ns

    def get_time_stamp_ns(self):
        return 0  # Simulates body timestamp == 0 while controller snapshot is live

    def get_input_snapshot_json(self):
        ctrl = {
            side: {
                "axisX": 0.0,
                "axisY": 0.0,
                "grip": 0.0,
                "trigger": 0.0,
                "menuButton": False,
                "axisClick": False,
                "primaryButton": False,
                "secondaryButton": False,
            }
            for side in ("left", "right")
        }
        return json.dumps({"seq": 42, "value": {"timeStampNs": self._stamp, "Controller": ctrl}})


def main() -> None:
    # 1. All synthetic PICO validation frames pass
    with gzip.open(ROOT / "tests/input.jsonl.gz", "rt") as f:
        pkts = [json.loads(line)["value"] for line in f]
    assert len(pkts) > 100
    valid_pose = None
    for p in pkts:
        arr = np.array(
            [[float(x) for x in j["p"].split(",")] for j in p["Body"]["joints"]], dtype=np.float64
        )
        ok, reason = validate_body_poses_np(arr)
        assert ok, f"synthetic frame failed: {reason}"
        if valid_pose is None:
            valid_pose = arr

    # 2. Missing / disconnected / stale samples are blocked
    ok, _ = check_body_pose_health(_DummyReader(None))
    assert not ok, "None sample must be blocked"
    now = time.monotonic()
    ok, _ = check_body_pose_health(
        _DummyReader({"body_poses_np": valid_pose, "timestamp_monotonic": now - 1.0}),
        now_monotonic=now,
    )
    assert not ok, "stale sample must be blocked"
    ok, _ = check_body_pose_health(
        _DummyReader({"body_poses_np": valid_pose, "timestamp_monotonic": now}, disconnected=True),
        now_monotonic=now,
    )
    assert not ok, "disconnected reader must be blocked"
    ok, reason = check_body_pose_health(
        _DummyReader({"body_poses_np": valid_pose, "timestamp_monotonic": now - 0.05}),
        now_monotonic=now,
    )
    assert ok, f"fresh valid sample must pass: {reason}"

    # 2b. Deep squat & lying flat prone/supine on ground (vertical span ~0.2-0.3m) must pass
    squat = valid_pose.copy()
    pel_y = float(squat[0, 1])
    below = squat[:, 1] < pel_y
    squat[below, 1] = pel_y - (pel_y - squat[below, 1]) * 0.25
    ok, reason = validate_body_poses_np(squat)
    assert ok, f"deep squat must pass: {reason}"

    # Rotate standing pose 90 deg onto ground (swap Y and Z -> lying flat)
    prone = valid_pose.copy()
    prone[:, 1], prone[:, 2] = valid_pose[:, 2].copy(), valid_pose[:, 1].copy()
    span_prone_y = float(prone[:, 1].max() - prone[:, 1].min())
    assert (
        span_prone_y < 0.50
    ), f"expected low prone vertical span (<0.50m), got {span_prone_y:.2f}m"
    ok, reason = validate_body_poses_np(prone)
    assert ok, f"lying flat prone ({span_prone_y:.2f}m vertical span) must pass: {reason}"

    # 3. Unworn / collapsed / NaN / bad-quat / exploded poses are blocked
    zeros = np.zeros((24, 7), dtype=np.float64)
    zeros[:, 6] = 1.0
    assert not validate_body_poses_np(zeros)[0], "all-zero unworn pose must be blocked"

    desk = valid_pose.copy()
    desk[:, 1] *= 0.15  # collapsed onto desk
    assert not validate_body_poses_np(desk)[0], "collapsed vertical span must be blocked"

    nan_pose = valid_pose.copy()
    nan_pose[5, 0] = np.nan
    assert not validate_body_poses_np(nan_pose)[0], "NaN pose must be blocked"

    bad_q = valid_pose.copy()
    bad_q[0, 3:7] = 0.0
    assert not validate_body_poses_np(bad_q)[0], "zero-norm quat must be blocked"

    exploded = valid_pose.copy()
    exploded[22, :3] += 5.0
    assert not validate_body_poses_np(exploded)[0], "exploded tracker radius must be blocked"

    # 4. Controller-only XRT snapshot detected live even when body timestamp == 0
    ts, alive = read_xrt_controller_snapshot(_DummyXrtControllerOnly(987_654_321))
    assert alive and ts == 987_654_321, (ts, alive)

    print(f"BODY_POSE_GUARD_TESTS_PASS ({len(pkts)} synthetic frames + 8 negative checks)")


if __name__ == "__main__":
    main()

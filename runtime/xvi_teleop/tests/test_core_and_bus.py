"""Unit tests for core config, freshness clocks, flock writer lock, XR bus, and H2 WBC adapter."""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest
import zmq

from xvi_teleop.adapters.h2_wbc import H2WbcAdapter, ReleaseManifest
from xvi_teleop.core.bus import SharedXrSdkHub, XrSnapshotPublisher, XrSnapshotSubscriber
from xvi_teleop.core.clock import FreshnessTracker, ManualClock
from xvi_teleop.core.config import HeadConfig, TeleopConfig
from xvi_teleop.core.locks import HardwareLockError, HardwareWriterLock
from xvi_teleop.core.telemetry import TeleopStateSnapshot


class _FakeXrSdk:
    def __init__(self) -> None:
        self.stamp_ns = 1_000_000
        self.pose = [0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.lt = 0.2
        self.lg = 0.3
        self.rt = 0.4
        self.rg = 0.5
        self.axis = [0.1, -0.2]

    def get_time_stamp_ns(self) -> int:
        return self.stamp_ns

    def get_headset_pose(self) -> list[float]:
        return list(self.pose)

    def get_left_trigger(self) -> float:
        return self.lt

    def get_left_grip(self) -> float:
        return self.lg

    def get_right_trigger(self) -> float:
        return self.rt

    def get_right_grip(self) -> float:
        return self.rg

    def get_right_axis(self) -> list[float]:
        return list(self.axis)


def test_default_config_is_safe_and_example_files_validate() -> None:
    cfg = TeleopConfig()
    assert not cfg.head.enabled
    assert not cfg.hands.enabled
    assert not cfg.video.enabled
    assert not cfg.unity.enabled
    assert not cfg.workbench.enabled
    assert cfg.head.udp_host == "127.0.0.1"
    assert cfg.video.bind_host == "127.0.0.1"
    assert cfg.unity.bind_host == "127.0.0.1"
    assert cfg.workbench.bind_host == "127.0.0.1"

    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    example = TeleopConfig.from_json_file(configs_dir / "teleop.example.json")
    assert example.robot_profile == "h2-wbc"
    assert not example.video.calibration_verified
    repo_cfgs = Path(__file__).resolve().parents[3] / "configs" / "xvi-teleop"
    for mode in ("safe", "full", "full-fpv", "mono-fpv", "hands-only"):
        c = TeleopConfig.from_json_file(repo_cfgs / f"teleop.h2-{mode}.json")
        assert c.robot_profile == f"h2-wbc-{mode}"


def test_head_config_rejects_non_loopback_and_urdf_overflow() -> None:
    with pytest.raises(ValueError, match="loopback"):
        HeadConfig(udp_host="192.168.1.10")
    with pytest.raises(ValueError, match="URDF"):
        HeadConfig(pitch_limits_deg=(-45.0, 45.0))
    with pytest.raises(ValueError, match="URDF"):
        HeadConfig(yaw_limits_deg=(-120.0, 120.0))


def test_freshness_tracker_requires_priming_and_enforces_expiry() -> None:
    clk = ManualClock(monotonic_ns=10_000_000_000)
    tracker = FreshnessTracker(max_age_ns=150_000_000, min_distinct_samples=2, clock=clk)

    # First sample cannot arm (prevents stale cached startup sample from actuating).
    assert not tracker.observe(100)
    assert not tracker.is_fresh()

    # Duplicate source timestamp must not prime.
    clk.advance_ms(20)
    assert not tracker.observe(100)
    assert not tracker.is_fresh()

    # Second distinct timestamp within window arms stream.
    clk.advance_ms(20)
    assert tracker.observe(200)
    assert tracker.is_fresh()

    # Exceeding max_age expires freshness.
    clk.advance_ms(160)
    assert not tracker.is_fresh()


def test_hardware_writer_lock_prevents_dual_writers(tmp_path: Path) -> None:
    lock_file = tmp_path / "h2wbc-controller.lock"
    lock_a = HardwareWriterLock("primary-wbc", lock_path=lock_file)
    lock_b = HardwareWriterLock("standalone-neck-bench", lock_path=lock_file)

    lock_a.acquire()
    try:
        assert lock_a.is_held
        holder = lock_b.inspect_holder()
        assert holder["owner"] == "primary-wbc"
        with pytest.raises(HardwareLockError):
            lock_b.acquire()
    finally:
        lock_a.release()

    # Once primary releases, secondary can acquire cleanly.
    with lock_b:
        assert lock_b.is_held
        assert lock_a.inspect_holder()["owner"] == "standalone-neck-bench"


def test_shared_xr_hub_independent_freshness_and_zmq_conflation(tmp_path: Path) -> None:
    clk = ManualClock(monotonic_ns=1_000_000_000)
    hub = SharedXrSdkHub(
        headset_max_age_ns=150_000_000,
        controller_max_age_ns=150_000_000,
        body_max_age_ns=200_000_000,
        clock=clk,
    )
    sdk = _FakeXrSdk()
    body_24x7 = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for _ in range(24)]

    # Prime headset and body with two distinct samples.
    hub.poll_sdk(sdk, body_stamp_ns=10, body_poses_24x7=body_24x7)
    clk.advance_ms(20)
    sdk.stamp_ns = 2_000_000
    snap = hub.poll_sdk(sdk, body_stamp_ns=20, body_poses_24x7=body_24x7)
    assert snap.headset_fresh and snap.controller_fresh and snap.body_fresh

    # Advance 250 ms while ONLY controller/headset keeps ticking; body MUST go stale!
    for step in range(13):
        clk.advance_ms(20)
        sdk.stamp_ns += 1_000_000
        snap = hub.poll_sdk(sdk, body_stamp_ns=20, body_poses_24x7=body_24x7)
    assert snap.headset_fresh
    assert snap.controller_fresh
    assert not snap.body_fresh
    assert snap.body is None

    # ZMQ IPC PUB/SUB round-trip with CONFLATE.
    endpoint = f"ipc://{tmp_path / 'xr_test.ipc'}"
    pub = XrSnapshotPublisher(endpoint)
    sub = XrSnapshotSubscriber(endpoint)
    try:
        time.sleep(0.05)
        for seq in range(5):
            sdk.stamp_ns += 1_000_000
            clk.advance_ms(10)
            s = hub.poll_sdk(sdk)
            pub.publish(s)
        received = sub.poll_latest(timeout_ms=500)
        assert received is not None
        assert received.session_id == hub.session_id
        assert received.headset_fresh
    finally:
        sub.close()
        pub.close()


def test_h2_wbc_adapter_manifest_and_zmq_telemetry() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    manifest = ReleaseManifest.discover(repo_root)
    assert manifest.policy_name not in ("", "unknown") and ("h2-wbc" in manifest.policy_name)

    clk = ManualClock(monotonic_ns=5_000_000_000)
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    port = pub.bind_to_random_port("tcp://127.0.0.1")

    adapter = H2WbcAdapter(
        repo_root=repo_root,
        zmq_endpoint=f"tcp://127.0.0.1:{port}",
        zmq_topic="h2_debug",
        connect_zmq=True,
        stale_timeout_ms=200.0,
        clock=clk,
    )
    try:
        time.sleep(0.05)
        payload = json.dumps({"index": 7, "mode": "CONTROL", "armed": True, "play": True}).encode()
        pub.send(b"h2_debug" + payload)
        time.sleep(0.05)
        body = adapter.read_body_telemetry()
        assert body.connected
        assert body.mode == "CONTROL"
        assert body.policy_name == manifest.policy_name

        # Exceeding stale_timeout transitions cleanly to STALE.
        clk.advance_ms(300)
        stale_body = adapter.read_body_telemetry()
        assert not stale_body.connected
        assert stale_body.mode == "STALE"
    finally:
        adapter.close()
        pub.close(linger=0)

    snap = TeleopStateSnapshot(body=body)
    assert TeleopStateSnapshot.from_dict(json.loads(snap.to_json())) == snap

"""End-to-end tests covering real hardware contracts (Wuji Hand 2, I420 optics, 4-cam hub, TeleopRuntime)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import struct
import time
from typing import Any

from aiohttp import ClientSession
import numpy as np
import pytest

from xvi_teleop.core.bus import SharedXrSdkHub, XrSnapshotPublisher
from xvi_teleop.core.config import (
    HandsConfig,
    HandSideConfig,
    HeadConfig,
    TeleopConfig,
    UnityConfig,
    VideoConfig,
    WorkbenchConfig,
    XrBusConfig,
)
from xvi_teleop.core.locks import HardwareLockError, HardwareWriterLock
from xvi_teleop.hands.service import DualHandSupervisor, MockHandAdapter, Wuji2HandAdapter
from xvi_teleop.head.bench import StandaloneNeckBench
from xvi_teleop.runtime import TeleopRuntime, runtime_state_file
from xvi_teleop.unity.protocol import UNITY_RPC_SCHEMA
from xvi_teleop.video.optics import (
    StereoOpticsProcessor,
    stitch_i420_side_by_side,
    validate_calibration_provenance,
)
from xvi_teleop.video.runtime import StereoVideoRuntime
from xvi_teleop.workbench.media import (
    CameraPreviewHub,
    Pc2WristCameraServer,
    ThorArgusJpegServer,
    decode_jpeg_pair,
    encode_jpeg_pair,
    parse_jpeg_dimensions,
)


def _make_valid_jpeg(width: int = 640, height: int = 480) -> bytes:
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\x00"
    return (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        + sof0
        + b"\x00" * 160
        + b"\xff\xd9"
    )


# ---------------------------------------------------------------------------
# Authentic fake wuji_sdk 2026.11.9 objects to exercise real runtime/hands/hand_backend.py
# ---------------------------------------------------------------------------
class _FakeControlMode(IntEnum):
    Position = 2
    Idle = 0


@dataclass
class _FakeHeader:
    seq: int
    timestamp_us: int


@dataclass
class _FakeJointState:
    nid: int
    position: float
    velocity: float = 0.0
    effort: float = 0.0


@dataclass
class _FakeStatusWord:
    ext_state: int


@dataclass
class _FakeJointDiag:
    nid: int
    error_code_current: int
    status_word: _FakeStatusWord


@dataclass
class _FakeJointCommand:
    position: float
    velocity: float = 0.0
    effort: float = 0.0


class _FakeSub:
    def __init__(self, producer: Any) -> None:
        self._producer = producer
        self._seq = 0
        self._pending_in_drain = True
        self.closed = False

    def recv(self) -> Any:
        if not self._pending_in_drain:
            self._pending_in_drain = True
            return None
        self._pending_in_drain = False
        self._seq += 1
        return self._producer.make_frame(self._seq)

    def close(self) -> None:
        self.closed = True


class _FakeChannelProp:
    def __init__(self, value: Any) -> None:
        self._value = value

    def get(self) -> Any:
        return self._value

    def set(self, value: Any) -> None:
        self._value = value


class _FakeWujiHand2:
    @staticmethod
    def nid_to_joint_index(nid: int) -> int:
        return nid - 1

    def __init__(self, sn: str, side: str) -> None:
        self.info = type("Info", (), {"serial_number": sn, "firmware_version": "3.2.1"})()
        self._side = side
        self._mode = _FakeChannelProp(_FakeControlMode.Idle)
        self._effort = _FakeChannelProp([2.0] * 20)
        self.enabled = False
        self.disconnected = False
        self.sent_commands: list[list[_FakeJointCommand]] = []
        self.target_seq = 1

    def handedness(self) -> _FakeChannelProp:
        return _FakeChannelProp(self._side)

    def control_mode(self) -> _FakeChannelProp:
        return self._mode

    def effort_limit(self) -> _FakeChannelProp:
        return self._effort

    def get(self, resource: str) -> float:
        if resource.endswith("/soft_limit_enabled"):
            return 1
        if resource.endswith("/soft_pos_min"):
            return -1.0
        if resource.endswith("/soft_pos_max"):
            return 1.5
        raise KeyError(resource)

    def _state_producer(self) -> Any:
        hand = self

        class _Prod:
            @property
            def target_seq(self) -> int:
                hand.target_seq += 1
                return hand.target_seq

            def make_frame(self, seq: int) -> Any:
                return type(
                    "StateFrame",
                    (),
                    {
                        "header": _FakeHeader(seq=seq, timestamp_us=seq * 1000),
                        "joints": [_FakeJointState(nid=i + 1, position=0.05) for i in range(20)],
                    },
                )()

        return _Prod()

    def _diag_producer(self) -> Any:
        hand = self

        class _Prod:
            @property
            def target_seq(self) -> int:
                hand.target_seq += 1
                return hand.target_seq

            def make_frame(self, seq: int) -> Any:
                ext = 2 if hand.enabled else 1
                return type(
                    "DiagFrame",
                    (),
                    {
                        "header": _FakeHeader(seq=seq, timestamp_us=seq * 1000),
                        "joints": [
                            _FakeJointDiag(
                                nid=i + 1,
                                error_code_current=0,
                                status_word=_FakeStatusWord(ext_state=ext),
                            )
                            for i in range(20)
                        ],
                    },
                )()

        return _Prod()

    def joint_states(self) -> Any:
        hand = self
        return type("Stream", (), {"subscribe": lambda _s: _FakeSub(hand._state_producer())})()

    def joint_diagnostics(self) -> Any:
        hand = self
        return type("Stream", (), {"subscribe": lambda _s: _FakeSub(hand._diag_producer())})()

    def joint_command(self) -> Any:
        hand = self

        class _Pub:
            def send(self, cmds: list[_FakeJointCommand]) -> None:
                hand.sent_commands.append(cmds)

            def close(self) -> None:
                pass

        return type("CmdStream", (), {"publish": lambda _s: _Pub()})()

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def emergency_stop(self) -> None:
        self.enabled = False

    def disconnect(self) -> None:
        self.disconnected = True


def test_real_hand_backend_lifecycle_via_wuji2_adapter() -> None:
    """Exercises real runtime/hands/hand_backend.py through Wuji2HandAdapter with fake Wuji Hand 2 SDK."""
    fake_hand = _FakeWujiHand2("TEST_SN_LEFT_01", "left")
    fake_mgr = type("Mgr", (), {"connect": lambda _s, sn, device_name: fake_hand})()
    fake_sdk = type(
        "FakeWujiSdk",
        (),
        {
            "WujiHand2": _FakeWujiHand2,
            "ControlMode": _FakeControlMode,
            "JointCommand": _FakeJointCommand,
        },
    )()

    adapter = Wuji2HandAdapter(
        "left",
        HandSideConfig(enabled=True, serial="TEST_SN_LEFT_01"),
        max_speed_rad_s=0.5,
        torque_fraction=0.25,
        sdk=fake_sdk,
        manager=fake_mgr,
    )
    assert adapter.connect() is True
    assert adapter.is_connected
    # Effort cap scaled 2.0 * 0.25 = 0.5 Nm, firmware >= 3.0.0 verified, mode set to Position.
    assert fake_hand.control_mode().get() == _FakeControlMode.Position
    assert all(abs(e - 0.5) < 1e-6 for e in fake_hand.effort_limit().get())
    assert len(fake_hand.sent_commands) == 1  # initial measured hold before enable()

    time.sleep(0.01)
    adapter.write_joint_targets([0.2] * 20)
    assert len(fake_hand.sent_commands) == 2

    adapter.close()
    assert not adapter.is_connected
    assert not fake_hand.enabled
    assert fake_hand.disconnected
    # Effort and original control mode must both be restored cleanly on close.
    assert all(abs(e - 2.0) < 1e-6 for e in fake_hand.effort_limit().get())
    assert fake_hand.control_mode().get() == _FakeControlMode.Idle


def test_atomic_pico_packet_ingress_and_right_stick_posture_toggle() -> None:
    hub = SharedXrSdkHub()
    base_pkt: dict[str, Any] = {
        "seq": 1,
        "received_monotonic_ns": 1_000_000_000,
        "value": {
            "timeStampNs": 1_000_000,
            "Input": 1,
            "Head": {"pose": "0,1.5,0,0,0,0,1"},
            "Controller": {
                "left": {"trigger": 0.5, "grip": 0.5, "axisX": 0.0, "axisY": 0.0, "axisClick": 0},
                "right": {"trigger": 0.6, "grip": 0.6, "axisX": 0.2, "axisY": 0.0, "axisClick": 0},
            },
        },
    }
    hub.ingest_pico_packet(base_pkt)
    base_pkt["value"]["timeStampNs"] = 2_000_000
    snap1 = hub.ingest_pico_packet(base_pkt)
    assert snap1.headset_fresh and snap1.controller_fresh and not snap1.body_fresh

    sup = DualHandSupervisor(
        HandsConfig(enabled=True, right=HandSideConfig(enabled=True)),
        left_adapter=MockHandAdapter("left", online=False),
        right_adapter=MockHandAdapter("right", online=True),
    )
    sup.connect_all()
    assert sup.thumb_posture == "opposed"
    sup.step(snap1)  # Release edge observed (axisClick=0)
    assert sup.thumb_posture == "opposed"

    # Rising edge on right_stick_click toggles opposed -> ordinary.
    base_pkt["value"]["timeStampNs"] = 3_000_000
    base_pkt["value"]["Controller"]["right"]["axisClick"] = 1
    snap2 = hub.ingest_pico_packet(base_pkt)
    sup.step(snap2)
    assert sup.thumb_posture == "ordinary"


def test_i420_side_by_side_stitching_and_calibration_provenance() -> None:
    w, h = 64, 48
    left = np.zeros((h * 3 // 2, w), dtype=np.uint8)
    right = np.zeros((h * 3 // 2, w), dtype=np.uint8)
    left[:h, :] = 100
    right[:h, :] = 200
    sbs = stitch_i420_side_by_side(left, right, eye_width=w, eye_height=h)
    assert sbs.shape == (h * 3 // 2, 2 * w)
    assert int(sbs[0, 0]) == 100
    assert int(sbs[0, w]) == 200

    with pytest.raises(ValueError, match="provenance"):
        validate_calibration_provenance({})
    optics = StereoOpticsProcessor.uncalibrated_passthrough(eye_width=w, eye_height=h)
    assert not optics.calibration_verified


def test_four_cam_thor_pc2_http_preview_hub_end_to_end() -> None:
    jpeg = _make_valid_jpeg(640, 480)
    assert parse_jpeg_dimensions(jpeg) == (640, 480)
    assert decode_jpeg_pair(encode_jpeg_pair(jpeg, jpeg)) == (jpeg, jpeg)

    thor = ThorArgusJpegServer(port=0, frame_provider=lambda _s: jpeg)
    pc2 = Pc2WristCameraServer(port=0, frame_provider=lambda _s: jpeg)
    thor.start()
    pc2.start()
    hub = CameraPreviewHub(
        head_preview_url=f"http://127.0.0.1:{thor.port}",
        wrist_pair_url=f"http://127.0.0.1:{pc2.port}",
        poll_hz=25.0,
    )
    hub.start()
    try:
        deadline = time.monotonic() + 2.5
        while hub.cache.status()["live_count"] < 4 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert hub.cache.status()["live_count"] == 4
        for slot in ("head_left", "head_right", "wrist_left", "wrist_right"):
            assert hub.get_jpeg(slot) == jpeg
    finally:
        hub.close()
        pc2.close()
        thor.close()


def test_teleop_runtime_full_stack_and_head_bench_lock_exclusivity(tmp_path: Path) -> None:
    async def _run() -> None:
        xr_ep = f"ipc://{tmp_path / 'xr_full.ipc'}"
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tmp_udp:
            tmp_udp.bind(("127.0.0.1", 0))
            head_port = tmp_udp.getsockname()[1]

        cfg = TeleopConfig(
            robot_profile="h2-h2_wbc",
            state_dir=str(tmp_path / "state"),
            head=HeadConfig(enabled=True, udp_port=head_port, send_hz=50.0),
            hands=HandsConfig(
                enabled=True,
                left=HandSideConfig(enabled=True),
                right=HandSideConfig(enabled=True),
            ),
            video=VideoConfig(
                enabled=True,
                control_port=0,
                eye_width=160,
                eye_height=120,
                fps=30,
                source_kind="synthetic",
                pixel_format="I420",
            ),
            unity=UnityConfig(enabled=True, port=0, publish_hz=25.0),
            workbench=WorkbenchConfig(enabled=True, port=0, snapshot_dir=str(tmp_path / "snaps")),
            xr_bus=XrBusConfig(endpoint=xr_ep),
        )
        hands_sup = DualHandSupervisor(
            cfg.hands,
            left_adapter=MockHandAdapter("left", online=True),
            right_adapter=MockHandAdapter("right", online=True),
        )
        stereo_rt = StereoVideoRuntime(cfg.video)
        runtime = TeleopRuntime(
            cfg,
            hand_supervisor=hands_sup,
            stereo_runtime=stereo_rt,
            connect_controller_zmq=False,
        )
        pub = XrSnapshotPublisher(xr_ep)
        hub = SharedXrSdkHub()
        await runtime.start()
        try:
            assert runtime_state_file(cfg).is_file()
            assert runtime.workbench_port and runtime.unity_port and runtime.stereo_port

            # Publish two XR snapshots so headset & controller go fresh.
            pkt: dict[str, Any] = {
                "value": {
                    "timeStampNs": 10_000,
                    "Head": {"pose": "0,1.5,0,0,0,0,1"},
                    "Controller": {
                        "left": {"trigger": 0.4, "grip": 0.2, "axisX": 0.0},
                        "right": {"trigger": 0.7, "grip": 0.5, "axisX": 0.0},
                    },
                }
            }
            for step in range(4):
                pkt["value"]["timeStampNs"] += 20_000_000
                pub.publish(hub.ingest_pico_packet(pkt))
                await asyncio.sleep(0.03)

            async with ClientSession() as session:
                wb_base = f"http://127.0.0.1:{runtime.workbench_port}"
                async with session.get(f"{wb_base}/api/state") as resp:
                    assert resp.status == 200
                    st = await resp.json()
                    assert st["robot_profile"] == "h2-h2_wbc"
                    assert st["xr"]["headset_fresh"] is True
                    assert st["hands"]["left"]["online"] is True
                    assert st["holographic"]["video_active"] is True

                # Trigger live safe RPC through Workbench and confirm profile updates.
                rpc = {
                    "schema": UNITY_RPC_SCHEMA,
                    "request_id": "rt-rpc-1",
                    "action": "set_hand_profile",
                    "params": {"profile": "nominal"},
                }
                async with session.post(f"{wb_base}/api/rpc", json=rpc) as resp:
                    assert resp.status == 200
                    reply = await resp.json()
                    assert reply["ok"] is True

                await asyncio.sleep(0.05)
                async with session.get(f"{wb_base}/api/state") as resp:
                    st2 = await resp.json()
                    assert st2["hands"]["profile"] == "nominal"
        finally:
            pub.close()
            await runtime.stop()
        assert not runtime_state_file(cfg).exists()

        # Verify StandaloneNeckBench refuses to start while primary controller holds lock.
        lock_file = tmp_path / "state" / "bench.lock"
        primary_lock = HardwareWriterLock("h2_deploy_onnx_ref", lock_path=lock_file)
        bench = StandaloneNeckBench(
            cfg, dry_run=True, lock=HardwareWriterLock("bench", lock_path=lock_file)
        )
        with primary_lock:
            with pytest.raises(HardwareLockError):
                bench.run(duration_s=0.05)

    asyncio.run(_run())


def test_xr_bus_ingest_body_poses_and_runtime_freshness_expiry(tmp_path: Path) -> None:
    from xvi_teleop.core.clock import ManualClock

    clk = ManualClock(monotonic_ns=10_000_000_000)
    hub = SharedXrSdkHub(clock=clk)
    poses = np.zeros((24, 7), dtype=np.float64)
    poses[:, 6] = 1.0
    # Two advancing body timestamps arm both body_fresh and headset_fresh with zero SDK calls.
    hub.ingest_body_poses(source_stamp_ns=1_000_000, body_poses_24x7=poses)
    clk.advance_ms(20.0)
    snap = hub.ingest_body_poses(
        source_stamp_ns=21_000_000,
        body_poses_24x7=poses,
        controller_values={
            "left_trigger": 0.2,
            "left_grip": 0.1,
            "right_trigger": 0.8,
            "right_grip": 0.3,
            "right_stick_x": 0.5,
        },
    )
    assert snap.body_fresh and snap.headset_fresh and snap.controller_fresh

    cfg = TeleopConfig(
        state_dir=str(tmp_path / "state"),
        xr_bus=XrBusConfig(
            endpoint=f"ipc://{tmp_path / 'xr_exp.ipc'}",
            headset_stale_ms=150,
            body_stale_ms=200,
            controller_stale_ms=150,
        ),
    )
    rt = TeleopRuntime(cfg, clock=clk, connect_controller_zmq=False)
    rt._last_xr_snap = snap
    st_live = rt.snapshot()
    assert st_live.xr.connected is True
    assert st_live.xr.headset_fresh is True
    assert st_live.xr.body_fresh is True

    # Advance past stale threshold without receiving new packets -> must expire cleanly!
    clk.advance_ms(500.0)
    st_expired = rt.snapshot()
    assert st_expired.xr.connected is False
    assert st_expired.xr.headset_fresh is False
    assert st_expired.xr.body_fresh is False
    assert st_expired.xr.controller_fresh is False
    assert st_expired.xr.headset_age_ms is not None and st_expired.xr.headset_age_ms >= 500.0

"""Unit and loopback TCP tests for MechaPico-compatible RPS2 stereo video server."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import struct
import time

import pytest

from xvi_teleop.core.clock import ManualClock
from xvi_teleop.core.config import VideoConfig
from xvi_teleop.video.encoders import MockIdrEncoder
from xvi_teleop.video.pairer import EyeFrame, StereoPairer, build_capture_metadata
from xvi_teleop.video.protocol import (
    CAPABILITIES_SCHEMA,
    RAW_STEREO_PROTOCOL,
    STEREO_V3_PROTOCOL,
    ControlFrameBuffer,
    encode_camera_request,
    encode_control_command,
    is_independent_h264,
    is_independent_hevc,
    pack_rps2_frame,
    unpack_rps2_record,
)
from xvi_teleop.video.server import StereoVideoServer
from xvi_teleop.video.sources import SyntheticStereoSource


def test_idr_validators_and_optical_honesty() -> None:
    h264_idr = MockIdrEncoder(codec="h264").encode_pair(b"L", b"R")
    hevc_idr = MockIdrEncoder(codec="hevc").encode_pair(b"L", b"R")
    assert is_independent_h264(h264_idr)
    assert is_independent_hevc(hevc_idr)

    # Inter-predicted H.264 P-slice (NAL type 1 = 0x41) must be rejected.
    h264_p = h264_idr + b"\x00\x00\x00\x01\x41\x9a\x00"
    assert not is_independent_h264(h264_p)

    # raw-stereo/1 must reject forged calibration_verified=True.
    bad_raw_meta = {
        "schema": RAW_STEREO_PROTOCOL,
        "frame_id": 1,
        "projection": "flat",
        "view_lock": "head",
        "capture_monotonic_ns": 1_000_000,
        "calibration_verified": True,
        "exposure_sync_verified": False,
    }
    with pytest.raises(ValueError, match="uncalibrated"):
        pack_rps2_frame(bad_raw_meta, hevc_idr, codec="hevc")


def test_stereo_pairer_rejects_skew_and_epoch_mismatch() -> None:
    pairer = StereoPairer(max_skew_ns=5_000_000, max_age_ns=200_000_000)
    now = 1_000_000_000
    left = EyeFrame("left", 1, now - 20_000_000, "exposure_monotonic", "ep1", b"L")
    right_skewed = EyeFrame("right", 1, now - 10_000_000, "exposure_monotonic", "ep1", b"R")
    assert pairer.offer(left, now_ns=now) is None
    assert pairer.offer(right_skewed, now_ns=now) is None
    assert pairer.counts["skew_exceeded"] == 1

    right_bad_epoch = EyeFrame("right", 2, now - 8_000_000, "exposure_monotonic", "ep2", b"R")
    assert pairer.offer(right_bad_epoch, now_ns=now) is None
    assert pairer.counts["source_epoch_changed"] == 1

    left2 = EyeFrame("left", 2, now - 9_000_000, "exposure_monotonic", "ep1", b"L2")
    assert pairer.offer(left2, now_ns=now) is not None  # matches right_skewed (1 ms skew)

    left3 = EyeFrame("left", 3, now - 5_000_000, "exposure_monotonic", "ep1", b"L3")
    right3 = EyeFrame("right", 3, now - 3_000_000, "exposure_monotonic", "ep1", b"R3")
    assert pairer.offer(left3, now_ns=now) is None
    pair = pairer.offer(right3, now_ns=now)
    assert pair is not None
    assert pair.skew_ns == 2_000_000


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("EOF before expected bytes")
        buf.extend(chunk)
    return bytes(buf)


def test_stereo_server_full_mechapico_handshake_and_anti_ssrf() -> None:
    clk = ManualClock(monotonic_ns=20_000_000_000)
    cfg = VideoConfig(
        enabled=True,
        bind_host="127.0.0.1",
        control_port=0,
        eye_width=640,
        eye_height=480,
        fps=30,
        bitrate=4_000_000,
        codec="h264",
        allow_subnets=("127.0.0.0/8",),
    )
    server = StereoVideoServer(cfg, clock=clk)
    server.start()

    # Publish one valid RPS2 stereo frame.
    src = SyntheticStereoSource(eye_width=640, eye_height=480, clock=clk)
    pairer = StereoPairer()
    left, right = src.read_eye_pair()
    pairer.offer(left, now_ns=clk.monotonic_ns())
    pair = pairer.offer(right, now_ns=clk.monotonic_ns())
    assert pair is not None
    au = MockIdrEncoder(codec="h264").encode_pair(pair.left.payload, pair.right.payload)
    meta = build_capture_metadata(
        pair,
        frame_id=1,
        eye_width=640,
        eye_height=480,
        horizontal_fov_deg=90.0,
        calibration_id="test",
        calibration_verified=False,
        exposure_sync_verified=True,
    )
    server.publish_frame(pack_rps2_frame(meta, au, codec="h264"))

    try:
        # 1. Happy-path MechaPico client negotiation & RPS2 video receipt.
        vid_listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        vid_listen.bind(("127.0.0.1", 0))
        vid_listen.listen(1)
        vid_listen.settimeout(2.0)
        vid_port = vid_listen.getsockname()[1]

        with socket.create_connection(("127.0.0.1", server.port), timeout=2.0) as ctrl:
            ctrl.settimeout(2.0)
            buf = ControlFrameBuffer()

            caps_req = json.dumps(
                {"schema": CAPABILITIES_SCHEMA, "request_id": "nonce-1234567890abcd"}
            ).encode()
            ctrl.sendall(encode_control_command("MECHA_VIDEO_CAPABILITIES", caps_req))
            ctrl.sendall(encode_control_command("AUDIO_SESSION", b"audio_session_0123456789"))
            open_payload = encode_camera_request(
                width=1280,
                height=480,
                fps=30,
                bitrate=4_000_000,
                enable_mv_hevc=0,
                render_mode=server.render_mode,
                port=vid_port,
                camera="stereo",
                ip="127.0.0.1",
            )
            ctrl.sendall(encode_control_command("OPEN_CAMERA", open_payload))

            seen_cmds: dict[str, bytes] = {}
            deadline = time.monotonic() + 2.0
            while "AUDIO_CONFIG" not in seen_cmds and time.monotonic() < deadline:
                for name, payload in buf.feed(ctrl.recv(65_536)):
                    if name == "PING":
                        ctrl.sendall(encode_control_command("PONG", payload))
                    else:
                        seen_cmds[name] = payload

            assert "MECHA_VIDEO_CAPABILITIES" in seen_cmds
            caps = json.loads(seen_cmds["MECHA_VIDEO_CAPABILITIES"].decode())
            assert caps["protocol"] == STEREO_V3_PROTOCOL
            assert caps["calibration_verified"] is False
            assert "OPEN_CAMERA" in seen_cmds
            assert "AUDIO_CONFIG" in seen_cmds

            vid_conn, _ = vid_listen.accept()
            try:
                vid_conn.settimeout(2.0)
                hdr_len = struct.unpack(">I", _recv_exact(vid_conn, 4))[0]
                body = _recv_exact(vid_conn, hdr_len)
                rx_meta, rx_au = unpack_rps2_record(struct.pack(">I", hdr_len) + body)
                assert rx_meta["schema"] == STEREO_V3_PROTOCOL
                assert rx_meta["frame_id"] == 1
                assert rx_au == au
            finally:
                vid_conn.close()

            ctrl.sendall(encode_control_command("CLOSE_CAMERA", b""))
        vid_listen.close()

        # 2. Anti-SSRF check: requesting a third-party IP must be rejected.
        with socket.create_connection(("127.0.0.1", server.port), timeout=2.0) as ctrl:
            ctrl.settimeout(1.0)
            caps_req = json.dumps(
                {"schema": CAPABILITIES_SCHEMA, "request_id": "nonce-ssrf-1234567890"}
            ).encode()
            ctrl.sendall(encode_control_command("MECHA_VIDEO_CAPABILITIES", caps_req))
            ctrl.sendall(encode_control_command("AUDIO_SESSION", b"audio_ssrf_0123456789"))
            ssrf_req = encode_camera_request(
                width=1280,
                height=480,
                fps=30,
                bitrate=4_000_000,
                enable_mv_hevc=0,
                render_mode=server.render_mode,
                port=9999,
                camera="stereo",
                ip="192.0.2.99",  # mismatch with peer 127.0.0.1!
            )
            ctrl.sendall(encode_control_command("OPEN_CAMERA", ssrf_req))
            time.sleep(0.15)
        assert server.counts["rejected_requests"] >= 1
    finally:
        server.close()


def test_stereo_runtime_skips_encoding_when_idle_and_resumes_on_connect() -> None:
    from xvi_teleop.video.runtime import StereoVideoRuntime

    cfg = VideoConfig(
        enabled=True,
        bind_host="127.0.0.1",
        control_port=0,
        eye_width=160,
        eye_height=120,
        fps=30,
        bitrate=2_000_000,
        codec="h264",
        source_kind="synthetic",
        pixel_format="I420",
        encode_only_when_connected=True,
        socket_tos=0x20,
    )
    rt = StereoVideoRuntime(cfg)
    rt.start()
    try:
        time.sleep(0.15)
        assert rt.counts["pairs_skipped_idle"] > 0
        assert rt.counts["frames_encoded"] == 0
        assert rt.state == "idle_standby"
        assert rt.telemetry().video_active is False
        # Health monitor must not false-trip recovery while idle.
        rt.check_health_and_recover()
        assert rt.counts["recoveries"] == 0

        # Once a PICO client opens video, encoding resumes immediately.
        vid_listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        vid_listen.bind(("127.0.0.1", 0))
        vid_listen.listen(1)
        vid_listen.settimeout(2.0)
        vid_port = vid_listen.getsockname()[1]
        with socket.create_connection(("127.0.0.1", rt.server.port), timeout=2.0) as ctrl:
            ctrl.settimeout(2.0)
            caps_req = json.dumps(
                {"schema": CAPABILITIES_SCHEMA, "request_id": "nonce-idle-resume-12345"}
            ).encode()
            ctrl.sendall(encode_control_command("MECHA_VIDEO_CAPABILITIES", caps_req))
            ctrl.sendall(encode_control_command("AUDIO_SESSION", b"audio_idle_resume_123456"))
            open_payload = encode_camera_request(
                width=320,
                height=120,
                fps=30,
                bitrate=2_000_000,
                enable_mv_hevc=0,
                render_mode=rt.server.render_mode,
                port=vid_port,
                camera="stereo",
                ip="127.0.0.1",
            )
            ctrl.sendall(encode_control_command("OPEN_CAMERA", open_payload))
            vid_conn, _ = vid_listen.accept()
            try:
                vid_conn.settimeout(2.0)
                hdr_len = struct.unpack(">I", _recv_exact(vid_conn, 4))[0]
                body = _recv_exact(vid_conn, hdr_len)
                rx_meta, _ = unpack_rps2_record(struct.pack(">I", hdr_len) + body)
                assert rx_meta["frame_id"] >= 1
                assert rt.counts["frames_encoded"] >= 1
            finally:
                vid_conn.close()
        vid_listen.close()
    finally:
        rt.close()


def test_lowres_fpv_config_and_optics_output_scale(tmp_path: Path) -> None:
    """full-fpv config loads cleanly and StereoOpticsProcessor scales output while preserving HFOV."""
    import json
    from pathlib import Path

    from xvi_teleop.core.config import TeleopConfig
    from xvi_teleop.video.optics import StereoOpticsProcessor
    from xvi_teleop.video.server import StereoVideoServer

    cfg_path = Path(__file__).resolve().parents[3] / "configs/xvi-teleop/teleop.h2-full-fpv.json"
    cfg = TeleopConfig.from_json_file(cfg_path)
    assert cfg.video.eye_width == 2560 and cfg.video.eye_height == 1984
    assert cfg.video.effective_output_eye_size == (1280, 992)
    assert cfg.video.bitrate == 16_000_000

    # Verify StereoVideoServer advertises scaled 2560x992 SBS geometry
    srv_cfg = VideoConfig(
        enabled=True,
        bind_host="127.0.0.1",
        control_port=0,
        eye_width=2560,
        eye_height=1984,
        output_eye_width=1280,
        output_eye_height=992,
        fps=30,
        bitrate=8_000_000,
        codec="hevc",
        allow_subnets=("127.0.0.0/8",),
    )
    srv = StereoVideoServer(srv_cfg)
    try:
        caps = srv.describe_capabilities("r1")
        assert caps["width"] == 2560 and caps["height"] == 992 and caps["bitrate"] == 8_000_000
    finally:
        srv.close()

    # Verify pinhole optics output_size_override scales output maps cleanly while keeping HFOV identical
    k = [[1000.0, 0.0, 1280.0], [0.0, 1000.0, 992.0], [0.0, 0.0, 1.0]]
    eye = {
        "K": k,
        "D": [0.0, 0.0, 0.0, 0.0],
        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    prof = {
        "schema": "xvi.stereo-optics/1",
        "calibration_id": "test-scale",
        "source": "unit-test",
        "model": "pinhole",
        "input_size": [2560, 1984],
        "output_size": [2560, 1984],
        "rectified_K": k,
        "left": eye,
        "right": eye,
        "provenance": {
            "origin": "device-measured",
            "camera_model": "unit-test-stereo",
            "evidence": "unit-test-scale",
            "device_ids": {"left": "L0", "right": "R0"},
        },
    }
    p = tmp_path / "opt.json"
    p.write_text(json.dumps(prof), encoding="utf-8")
    p_full = StereoOpticsProcessor.from_calibration_profile(p)
    p_half = StereoOpticsProcessor.from_calibration_profile(p, output_size_override=(1280, 992))
    assert p_half.input_size == (2560, 1984)
    assert p_half.output_size == (1280, 992)
    assert abs(p_half.horizontal_fov_deg - p_full.horizontal_fov_deg) < 1e-6

    # Verify native 2560x1984 I420 input remaps directly in one pass to 2560x992 SBS I420
    from xvi_teleop.video.pairer import EyeFrame, StereoPair

    raw_eye = bytes(2560 * 1984 * 3 // 2)
    pair = StereoPair(
        left=EyeFrame("left", 1, 100, "exposure_monotonic", "e0", raw_eye),
        right=EyeFrame("right", 1, 100, "exposure_monotonic", "e0", raw_eye),
    )
    sbs_i420 = p_half.process_pair_i420(pair)
    assert sbs_i420.shape == (992 * 3 // 2, 2560)


def test_mono_fpv_single_eye_duplication_and_config(tmp_path) -> None:
    """mono-fpv loads cleanly, remaps only left eye, and ignores missing right eye."""
    import json
    from pathlib import Path

    import numpy as np

    from xvi_teleop.core.config import TeleopConfig
    from xvi_teleop.video.optics import StereoOpticsProcessor
    from xvi_teleop.video.pairer import EyeFrame, StereoPair
    from xvi_teleop.video.runtime import StereoVideoRuntime
    from xvi_teleop.video.server import StereoVideoServer

    cfg_path = Path(__file__).resolve().parents[3] / "configs/xvi-teleop/teleop.h2-mono-fpv.json"
    cfg = TeleopConfig.from_json_file(cfg_path)
    assert cfg.video.mono_eye == "left"
    assert cfg.video.eye_width == 2560 and cfg.video.eye_height == 1984
    assert cfg.video.effective_output_eye_size == (2560, 1984)
    assert cfg.video.bitrate == 32_000_000

    srv_cfg = VideoConfig(
        enabled=True,
        bind_host="127.0.0.1",
        control_port=0,
        eye_width=2560,
        eye_height=1984,
        output_eye_width=1920,
        output_eye_height=1488,
        mono_eye="left",
        fps=30,
        bitrate=12_000_000,
        codec="hevc",
        allow_subnets=("127.0.0.0/8",),
    )
    srv = StereoVideoServer(srv_cfg)
    try:
        caps = srv.describe_capabilities("r-mono")
        assert caps["width"] == 3840 and caps["height"] == 1488 and caps["bitrate"] == 12_000_000
    finally:
        srv.close()

    k = [[1000.0, 0.0, 1280.0], [0.0, 1000.0, 992.0], [0.0, 0.0, 1.0]]
    eye = {
        "K": k,
        "D": [0.0, 0.0, 0.0, 0.0],
        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    prof = {
        "schema": "xvi.stereo-optics/1",
        "calibration_id": "test-mono",
        "source": "unit-test",
        "model": "pinhole",
        "input_size": [2560, 1984],
        "output_size": [2560, 1984],
        "rectified_K": k,
        "left": eye,
        "right": eye,
        "provenance": {
            "origin": "device-measured",
            "camera_model": "unit-test-stereo",
            "evidence": "unit-test-mono",
            "device_ids": {"left": "L0", "right": "R0"},
        },
    }
    p = tmp_path / "opt_mono.json"
    p.write_text(json.dumps(prof), encoding="utf-8")
    p_mono = StereoOpticsProcessor.from_calibration_profile(
        p, output_size_override=(1920, 1488), mono_eye="left"
    )
    left_buf = np.full(2560 * 1984 * 3 // 2, 180, dtype=np.uint8).tobytes()
    right_buf = np.full(2560 * 1984 * 3 // 2, 20, dtype=np.uint8).tobytes()
    pair = StereoPair(
        left=EyeFrame("left", 1, 100, "exposure_monotonic", "e0", left_buf),
        right=EyeFrame("right", 1, 100, "exposure_monotonic", "e0", right_buf),
    )
    sbs = p_mono.process_pair_i420(pair)
    assert sbs.shape == (1488 * 3 // 2, 3840)
    assert np.array_equal(sbs[:1488, :1920], sbs[:1488, 1920:])
    assert int(sbs[744, 960]) == 180

    rt_cfg = VideoConfig(
        enabled=True,
        bind_host="127.0.0.1",
        control_port=0,
        eye_width=640,
        eye_height=480,
        mono_eye="left",
        fps=30,
        bitrate=4_000_000,
        codec="h264",
        source_kind="synthetic",
        allow_subnets=("127.0.0.0/8",),
    )
    rt = StereoVideoRuntime(rt_cfg)
    try:
        mono_l = EyeFrame("left", 1, 100, "exposure_monotonic", "e0", bytes(640 * 480 * 3 // 2))
        rt._on_eye_frame(mono_l)
        assert rt._pending_pair is not None
        assert rt._pending_pair.left.side == "left" and rt._pending_pair.right.side == "right"
    finally:
        rt.close()

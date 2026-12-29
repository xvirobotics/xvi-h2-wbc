"""Unit tests for PICO XRT SDK thread serialization, stale-body controller fallback, and sidecar clean exit."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/h2wbc_teleop"))
sys.path.insert(0, str(ROOT / "runtime/h2wbc_teleop/scripts"))


def _load_pico_manager(monkeypatch):
    # Provide lightweight stub modules so tests run without GPU/XRT hardware.
    fake_xrt = types.SimpleNamespace(
        is_body_data_available=lambda: False,
        get_time_stamp_ns=lambda: 0,
        get_body_joints_pose=lambda: np.zeros((24, 7), dtype=np.float32),
        get_left_axis=lambda: [0.0, 0.0],
        get_right_axis=lambda: [0.0, 0.0],
        get_A_button=lambda: False,
        get_B_button=lambda: False,
        get_X_button=lambda: False,
        get_Y_button=lambda: False,
        get_left_trigger=lambda: 0.0,
        get_right_trigger=lambda: 0.0,
        get_left_grip=lambda: 0.0,
        get_right_grip=lambda: 0.0,
        get_left_menu_button=lambda: False,
        get_right_menu_button=lambda: False,
        get_left_axis_click=lambda: False,
        get_right_axis_click=lambda: False,
        get_input_snapshot_json=lambda: "",
    )
    monkeypatch.setitem(sys.modules, "xrobotoolkit_sdk", fake_xrt)
    import importlib

    mod = importlib.import_module("pico_manager_thread_server")
    monkeypatch.setattr(mod, "xrt", fake_xrt)
    mod._XRT_ERR_LOG_AT.clear()
    return mod, fake_xrt


def test_get_controller_axes_logs_error_and_serializes(monkeypatch, capsys):
    mod, fake_xrt = _load_pico_manager(monkeypatch)

    in_flight = 0
    overlap = False

    def tracked_left():
        nonlocal in_flight, overlap
        in_flight += 1
        if in_flight > 1:
            overlap = True
        time.sleep(0.005)
        in_flight -= 1
        return [0.4, -0.6]

    def tracked_right():
        return [0.2, 0.1]

    fake_xrt.get_left_axis = tracked_left
    fake_xrt.get_right_axis = tracked_right

    results = []
    threads = [
        threading.Thread(target=lambda: results.append(mod.get_controller_axes())) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not overlap
    assert len(results) == 4
    assert all(r == (0.4, -0.6, 0.2, 0.1) for r in results)

    # Error path must fall back to zeros and emit a throttled diagnostic log instead of swallowing silently.
    def boom():
        raise RuntimeError("JSON parsing error: empty input")

    fake_xrt.get_left_axis = boom
    assert mod.get_controller_axes() == (0.0, 0.0, 0.0, 0.0)
    assert mod.get_controller_axes() == (0.0, 0.0, 0.0, 0.0)
    out = capsys.readouterr().out
    assert out.count("[PicoController] get_controller_axes error:") == 1


def test_pico_reader_stale_body_falls_back_to_controller_snapshot(monkeypatch):
    mod, fake_xrt = _load_pico_manager(monkeypatch)

    state = {"body_ts": 1_000_000_000, "ctrl_ts": 1_000_000_000, "ctrl_live": True}
    fake_xrt.is_body_data_available = lambda: True
    fake_xrt.get_time_stamp_ns = lambda: state["body_ts"]
    fake_xrt.get_body_joints_pose = lambda: np.zeros((24, 7), dtype=np.float32)

    def snap():
        if not state["ctrl_live"]:
            return ""
        state["ctrl_ts"] += 20_000_000
        return json.dumps(
            {
                "value": {
                    "timeStampNs": state["ctrl_ts"],
                    "Controller": {
                        "left": {
                            "axisX": 0.0,
                            "axisY": 0.5,
                            "grip": 0.0,
                            "trigger": 0.0,
                            "primaryButton": False,
                            "secondaryButton": False,
                            "menuButton": False,
                            "axisClick": False,
                        },
                        "right": {
                            "axisX": 0.0,
                            "axisY": 0.0,
                            "grip": 0.0,
                            "trigger": 0.0,
                            "primaryButton": False,
                            "secondaryButton": False,
                            "menuButton": False,
                            "axisClick": False,
                        },
                    },
                }
            }
        )

    fake_xrt.get_input_snapshot_json = snap

    reader = mod.PicoReader()
    reader.start()
    try:
        # Wait past the 0.15s stale-body threshold while body_ts stays stuck.
        time.sleep(0.28)
        ts1 = reader.get_timestamp_ns()
        assert ts1 > 1_000_000_000
        time.sleep(0.06)
        ts2 = reader.get_timestamp_ns()
        assert ts2 > ts1

        # When controllers also go dead (e.g. Wi-Fi disconnect), timestamp must stop advancing
        # so the bridge fail-safe fires.
        state["ctrl_live"] = False
        time.sleep(0.05)
        ts_frozen = reader.get_timestamp_ns()
        time.sleep(0.08)
        assert reader.get_timestamp_ns() == ts_frozen
    finally:
        reader.stop()


def test_sidecar_one_command_clean_exit_ignores_still_running_sibling():
    text = (ROOT / "runtime/sidecar/one_command.py").read_text()
    assert 'if n != "controller" and p.returncode is not None' in text
    assert "all(code == 0 for _, code in ended)" in text


def test_body_pose_guard_blocks_frozen_body_even_when_timestamp_fresh():
    from h2wbc_teleop.utils.teleop.body_pose_guard import check_body_pose_health

    body = np.zeros((24, 7), dtype=np.float64)
    body[:, 6] = 1.0  # identity quat
    body[12, 1] = 0.45  # neck
    body[15, 1] = 0.65  # head

    class _DummyReader:
        disconnected = False

        def __init__(self, sample):
            self._sample = sample

        def get_latest(self):
            return self._sample

    # Fresh timestamp + fresh change -> OK
    ok, reason = check_body_pose_health(
        _DummyReader(
            {"body_poses_np": body, "timestamp_monotonic": 100.0, "body_change_monotonic": 99.9}
        ),
        now_monotonic=100.0,
    )
    assert ok and reason == "ok"

    # Fresh timestamp (72 Hz ticking) but body_poses_np frozen > 0.8s -> BLOCKED
    ok, reason = check_body_pose_health(
        _DummyReader(
            {"body_poses_np": body, "timestamp_monotonic": 100.0, "body_change_monotonic": 98.5}
        ),
        now_monotonic=100.0,
    )
    assert not ok and reason.startswith("body_pose_frozen:")


def test_xr_hub_falls_back_to_live_headset_when_body_frozen():
    sys.path.insert(0, str(ROOT / "runtime"))
    from xvi_teleop.core.bus import SharedXrSdkHub

    class _FakeClock:
        def __init__(self, now_ns: int):
            self._now = now_ns

        def monotonic_ns(self) -> int:
            return self._now

        def wall_s(self) -> float:
            return self._now / 1e9

        def advance_ms(self, ms: int) -> None:
            self._now += ms * 1_000_000

    clk = _FakeClock(now_ns=1_000_000_000)
    hub = SharedXrSdkHub(clock=clk, body_max_age_ns=200_000_000, headset_max_age_ns=150_000_000)

    body = np.zeros((24, 7), dtype=np.float64)
    body[:, 6] = 1.0
    body[15, 3:7] = [0.0, 0.0, 0.0, 1.0]

    # Initially body + headset both fresh (FreshnessTracker needs 2 advancing timestamps)
    hub.ingest_body_poses(
        source_stamp_ns=100,
        body_poses_24x7=body,
        headset_pose_7=[0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    clk.advance_ms(20)
    snap1 = hub.ingest_body_poses(
        source_stamp_ns=120,
        body_poses_24x7=body,
        headset_pose_7=[0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    assert snap1.body_fresh and snap1.headset_fresh

    # Over 300ms at 20 Hz, frozen body is omitted (None) while live headset continues updating
    snap2 = snap1
    for step in range(1, 7):
        clk.advance_ms(50)
        snap2 = hub.ingest_body_poses(
            source_stamp_ns=120 + step * 50,
            body_poses_24x7=None,
            headset_pose_7=[0.0, 1.6, 0.0, 0.0, 0.258819, 0.0, 0.965926],
        )
    assert not snap2.body_fresh
    assert snap2.headset_fresh
    assert snap2.headset is not None
    assert abs(snap2.headset.quat_xyzw[1] - 0.258819) < 1e-4

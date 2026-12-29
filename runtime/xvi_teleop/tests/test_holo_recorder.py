"""Recorder isolation and lifecycle (no GStreamer: a fake sink stands in for NVENC)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from xvi_teleop.core.config import VideoConfig
from xvi_teleop.video import recorder as rec_mod
from xvi_teleop.video.recorder import MAX_QUEUED_FRAMES, HolographicRecorder
from xvi_teleop.video.runtime import StereoVideoRuntime

W, H = 32, 16
MS = 1_000_000


class FakeSink:
    def __init__(self, path: Path, *, delay: float = 0.0, fail_at: int = 0) -> None:
        self.path, self.delay, self.fail_at = path, delay, fail_at
        self.pts: list[int] = []
        self.finished = 0
        path.write_bytes(b"x")

    def write(self, image: np.ndarray, pts_ns: int) -> None:
        time.sleep(self.delay)
        if self.fail_at and len(self.pts) + 1 >= self.fail_at:
            raise RuntimeError("encoder died")
        self.pts.append(pts_ns)

    def finish(self) -> None:
        time.sleep(self.delay)
        self.finished += 1


def frame() -> np.ndarray:
    return np.zeros((H * 3 // 2, W), dtype=np.uint8)


def wait(cond, timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


class Rig:
    def __init__(self, tmp: Path, **sink_kw) -> None:
        self.sinks: list[FakeSink] = []
        self.state = tmp / "state"

        def factory(path: Path) -> FakeSink:
            self.sinks.append(FakeSink(path.with_name(f"{len(self.sinks)}.mp4"), **sink_kw))
            return self.sinks[-1]

        self.rec = HolographicRecorder(
            width=W,
            height=H,
            fps=30,
            state_dir=self.state,
            out_dir=tmp / "out",
            min_free_bytes=0,
            sink_factory=factory,
        )
        self.req = self.state / rec_mod.REQUEST_NAME

    def status(self) -> dict:
        return json.loads((self.state / rec_mod.STATUS_NAME).read_text())


@pytest.fixture
def rig(tmp_path):
    rigs = []

    def make(**kw) -> Rig:
        rigs.append(Rig(tmp_path, **kw))
        return rigs[-1]

    yield make
    for r in rigs:
        r.rec.request_stop()
        assert r.rec.join(5)


def test_start_stop_makes_one_file_with_capture_timing(rig):
    r = rig()
    r.rec.start()
    r.rec.offer(frame(), 1)
    assert not r.rec.active and not r.sinks
    r.req.touch()
    wait(lambda: r.rec.active)
    for t in (100, 133, 200):  # one missing frame keeps real time
        r.rec.offer(frame(), t * MS)
    wait(lambda: r.sinks and len(r.sinks[0].pts) == 3)
    r.req.unlink()
    wait(lambda: r.status()["state"] == "done")
    assert r.sinks[0].pts == [0, 33 * MS, 100 * MS]
    assert r.sinks[0].finished == 1 and not r.rec.active
    assert r.status()["frames"] == 3 and r.status()["dropped"] == 0
    r.req.touch()
    wait(lambda: r.rec.active)
    r.rec.offer(frame(), 5000 * MS)
    wait(lambda: len(r.sinks) == 2 and r.sinks[1].pts == [0])


def test_leftover_request_does_not_start_recording(rig):
    r = rig()
    r.state.mkdir()
    r.req.touch()
    r.rec.start()
    time.sleep(0.4)
    assert not r.rec.active and not r.sinks and not r.req.exists()


def test_slow_encoder_drops_recording_frames_and_never_blocks_live(rig):
    r = rig(delay=0.2)
    r.rec.start()
    r.req.touch()
    wait(lambda: r.rec.active)
    t0 = time.monotonic()
    for i in range(100):
        r.rec.offer(frame(), (i + 1) * MS)
    assert time.monotonic() - t0 < 0.1
    assert len(r.rec._queue) <= MAX_QUEUED_FRAMES
    r.req.unlink()
    wait(lambda: r.status()["state"] == "done", 5)
    s = r.status()
    assert s["frames"] + s["dropped"] == 100 and s["dropped"] > 80


def test_encoder_fault_ends_recording_only_and_does_not_retry_by_itself(rig):
    r = rig(fail_at=2)
    r.rec.start()
    r.req.touch()
    wait(lambda: r.rec.active)
    r.rec.offer(frame(), MS)
    r.rec.offer(frame(), 2 * MS)
    wait(lambda: r.status()["state"] == "failed")
    assert "encoder died" in r.status()["error"] and r.sinks[0].finished == 1
    r.rec.offer(frame(), 3 * MS)
    time.sleep(0.4)
    assert len(r.sinks) == 1 and not r.rec.active


def test_low_disk_refuses_to_record(tmp_path, rig):
    r = rig()
    r.rec._min_free = 1 << 62
    r.rec.start()
    r.req.touch()
    wait(lambda: r.status()["state"] == "failed")
    assert "GB free" in r.status()["error"] and not r.sinks


def test_request_stop_is_immediate_and_file_is_still_finalized(rig):
    r = rig(delay=0.3)
    r.rec.start()
    r.req.touch()
    wait(lambda: r.rec.active)
    r.rec.offer(frame(), MS)
    wait(lambda: bool(r.sinks))
    t0 = time.monotonic()
    r.rec.request_stop()
    assert time.monotonic() - t0 < 0.05
    assert r.rec.join(5) and r.sinks[0].finished == 1


def _video(tmp_path, *, connected: bool):
    cfg = VideoConfig(
        enabled=True, control_port=0, eye_width=64, eye_height=48, encode_only_when_connected=True
    )
    vid = StereoVideoRuntime(cfg)
    r = Rig(tmp_path)
    r.rec._shape = (48 * 3 // 2, 128)
    vid.attach_recorder(r.rec)
    if connected:
        vid.server.has_active_video = lambda: True
    return vid, r


@pytest.mark.parametrize("connected", [False, True])
def test_video_runtime_records_with_and_without_headset(tmp_path, connected):
    vid, r = _video(tmp_path, connected=connected)
    vid.start()
    try:
        time.sleep(0.3)
        assert (vid.counts["frames_encoded"] > 0) is connected
        r.req.touch()
        wait(lambda: r.sinks and len(r.sinks[0].pts) > 5)
        assert (vid.counts["frames_encoded"] > 0) is connected
        assert vid.counts["encode_errors"] == 0
    finally:
        vid.close()
        vid.finish_recording()
    assert r.sinks[0].finished == 1 and r.status()["state"] == "done"


def test_hands_are_disabled_before_waiting_for_the_file():
    import inspect

    from xvi_teleop.runtime import TeleopRuntime

    src = inspect.getsource(TeleopRuntime.stop)
    assert src.index("_hand_supervisor.close()") < src.index("finish_recording()")
    src = inspect.getsource(StereoVideoRuntime.close)
    assert "request_stop()" in src and "finish_recording()" not in src.replace(
        "see finish_recording()", ""
    )


def test_no_recorder_thread_left_behind(rig):
    r = rig()
    r.rec.start()
    r.rec.request_stop()
    assert r.rec.join(2)
    assert not any(t.name == "xvi-holo-rec" and t.is_alive() for t in threading.enumerate())


@pytest.mark.parametrize("eye", ["left", "right"])
def test_one_eye_is_cut_out_exactly(eye):
    from xvi_teleop.video.optics import stitch_i420_side_by_side

    rng = np.random.default_rng(1)
    eyes = {s: rng.integers(0, 256, (H * 3 // 2, W), dtype=np.uint8) for s in ("left", "right")}
    both = stitch_i420_side_by_side(eyes["left"], eyes["right"], eye_width=W, eye_height=H)
    assert np.array_equal(rec_mod.crop_eye(both, eye), eyes[eye])


def test_default_recording_is_one_eye_and_small(monkeypatch, tmp_path):
    for name in ("XVI_HOLO_REC_EYES", "XVI_HOLO_REC_MBPS"):
        monkeypatch.delenv(name, raising=False)
    made = {}
    monkeypatch.setattr(rec_mod, "GstHevcMp4Sink", lambda path, **kw: made.update(kw))

    def make(width=5120, height=1984):
        rec = HolographicRecorder.from_env(width=width, height=height, fps=30, state_dir=tmp_path)
        rec._sink_factory(tmp_path / "x.mp4")
        return made["width"], made["height"], made["bitrate"]

    assert make() == (2560, 1984, 6_000_000)  # 45 MB per minute
    assert make(2560, 992) == (1280, 992, 3_000_000)
    monkeypatch.setenv("XVI_HOLO_REC_EYES", "both")
    assert make() == (5120, 1984, 12_000_000)
    monkeypatch.setenv("XVI_HOLO_REC_MBPS", "20")
    assert make() == (5120, 1984, 20_000_000)
    monkeypatch.setenv("XVI_HOLO_REC_EYES", "middle")
    with pytest.raises(ValueError):
        make()


def test_recorder_writes_only_the_chosen_eye(tmp_path):
    seen = []

    class Sink(FakeSink):
        def write(self, image, pts_ns):
            seen.append(image.copy())
            super().write(image, pts_ns)

    rec = HolographicRecorder(
        width=2 * W,
        height=H,
        fps=30,
        state_dir=tmp_path / "s",
        out_dir=tmp_path / "o",
        min_free_bytes=0,
        sink_factory=Sink,
        eye="left",
    )
    rec.start()
    (tmp_path / "s" / rec_mod.REQUEST_NAME).touch()
    wait(lambda: rec.active)
    picture = np.zeros((H * 3 // 2, 2 * W), np.uint8)
    picture[:H, :W] = 9
    rec.offer(picture, MS)
    wait(lambda: seen)
    rec.request_stop()
    assert rec.join(5)
    assert (
        seen[0].shape == (H * 3 // 2, W) and np.all(seen[0][:H] == 9) and np.all(seen[0][H:] == 0)
    )

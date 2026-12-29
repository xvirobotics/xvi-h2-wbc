"""Live colour correction: neutral result, no pumping, switch, and never any harm to the video."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from xvi_teleop.video import grade as g  # noqa: E402
from xvi_teleop.video.optics import StereoOpticsProcessor  # noqa: E402
from xvi_teleop.video.pairer import EyeFrame, StereoPair  # noqa: E402

W, H = 1280, 992


def _scene(cast=(1.0, 1.0, 1.0), seed: int = 0) -> list[np.ndarray]:
    """Dim grey patches plus one red and one blue object, seen through a colour cast."""
    rng = np.random.default_rng(seed)
    img = np.repeat(rng.integers(30, 150, (31, 40, 1)), 3, 2).astype(np.float32)
    img[5:9, 5:9], img[20:24, 28:32] = (40, 40, 160), (160, 60, 40)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_NEAREST)
    img = np.clip(255 * (img / 255) * np.array(cast, np.float32) ** (1 / 2.2), 0, 255).astype(
        np.uint8
    )
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)
    return [
        yuv[:H].copy(),
        yuv[H : H + H // 4].reshape(H // 2, W // 2).copy(),
        yuv[H + H // 4 :].reshape(H // 2, W // 2).copy(),
    ]


def _copy(planes):
    return [p.copy() for p in planes]


def test_purple_cast_becomes_neutral_and_dim_scene_brighter():
    planes = _scene(cast=(1.35, 0.62, 1.0))
    before = [float(np.median(p)) for p in planes]
    grade = g.LiveGrade(control_file="")
    out = _copy(planes)
    grade.apply(*out)
    after = [float(np.median(p)) for p in out]
    assert not grade.error
    assert abs(before[1] - 128) > 8 and abs(before[2] - 128) > 4  # the cast is really there
    assert abs(after[1] - 128) <= 3 and abs(after[2] - 128) <= 3
    assert after[0] > before[0] + 5


def test_vivid_colours_soften_but_keep_their_hue():
    planes = _scene()
    out = _copy(planes)
    g.LiveGrade(control_file="").apply(*out)
    for row, col in ((7, 7), (22, 30)):  # red, blue
        r, c = int((row + 0.0) * 32 / 2), int((col + 0.0) * 32 / 2)
        a = np.array([planes[1][r, c], planes[2][r, c]], float) - 128
        b = np.array([out[1][r, c], out[2][r, c]], float) - 128
        assert np.hypot(*b) < np.hypot(*a)
        assert a @ b / (np.hypot(*a) * np.hypot(*b)) > 0.95


def test_no_pumping_when_the_scene_jumps():
    grade = g.LiveGrade(control_file="")
    first, second = _scene(), _scene(cast=(1.35, 0.62, 1.0))
    levels = []
    for i in range(150):
        out = _copy(first if i < 30 else second)
        grade.apply(*out)
        levels.append(float(np.median(out[2])))
    steps = np.abs(np.diff(levels[31:]))
    assert steps.max() <= 6  # moves over in small steps
    assert abs(levels[-1] - 128) <= 3


def test_black_and_white_stay_in_range_and_dark_frame_keeps_last_correction():
    grade = g.LiveGrade(control_file="")
    grade.apply(*_scene())
    kept = grade.params.copy()
    dark = [
        np.full((H, W), 16, np.uint8),
        np.full((H // 2, W // 2), 128, np.uint8),
        np.full((H // 2, W // 2), 128, np.uint8),
    ]
    for _ in range(9):
        out = _copy(dark)
        grade.apply(*out)
        assert out[0].max() <= 17 and abs(int(out[1].max()) - 128) <= 1
    assert np.allclose(grade.params, kept)
    white = [np.full((H, W), 235, np.uint8), dark[1], dark[2]]
    out = _copy(white)
    grade._apply(*out)
    assert out[0].min() >= 230


def test_strength_zero_is_bit_exact_and_file_switch_works(tmp_path):
    planes = _scene()
    off = g.LiveGrade(control_file="", strength=0.0)
    out = _copy(planes)
    for _ in range(3):
        off.apply(*out)
    assert all(np.array_equal(a, b) for a, b in zip(out, planes))

    switch = tmp_path / "holo_grade"
    switch.write_text("off")  # left over from an earlier session: ignored
    grade = g.LiveGrade(control_file=str(switch))
    out = _copy(planes)
    grade.apply(*out)
    assert not np.array_equal(out[0], planes[0])
    for text, changed in (
        ("off\n", False),
        ("on", True),
        ("0", False),
        ("0.5", True),
        ("off", False),
        ("nonsense", False),
    ):
        switch.write_text(text)
        os.utime(switch, ns=(1, grade._control_mtime + 1_000_000))
        for _ in range(g.ESTIMATE_EVERY + 1):
            out = _copy(planes)
            grade.apply(*out)
        assert np.array_equal(out[0], planes[0]) is not changed, text


def test_errors_disable_the_correction_and_leave_the_frame_alone(monkeypatch):
    planes = _scene()
    grade = g.LiveGrade(control_file="")
    grade.apply(*_copy(planes))

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(g.LiveGrade, "_apply", boom)
    out = _copy(planes)
    grade.apply(*out)
    grade.apply(*out)
    assert "boom" in grade.error
    assert all(np.array_equal(a, b) for a, b in zip(out, planes))


@pytest.mark.parametrize(
    "text,value",
    [("", 1.0), ("0", 0.0), ("off", 0.0), ("on", 1.0), ("0.6", 0.6), ("7", 1.0), ("nan", 1.0)],
)
def test_env_switch(monkeypatch, text, value):
    monkeypatch.setenv("XVI_HOLO_GRADE", text)
    assert g.LiveGrade.from_env().strength == value


def _profile(tmp_path):
    k = [[500.0, 0.0, W / 2], [0.0, 500.0, H / 2], [0.0, 0.0, 1.0]]
    eye = {"K": k, "D": [0.0] * 4, "R": np.eye(3).tolist()}
    path = tmp_path / "optics.json"
    path.write_text(
        json.dumps(
            {
                "schema": "xvi.stereo-optics/1",
                "calibration_id": "t",
                "source": "unit-test",
                "model": "pinhole",
                "input_size": [W, H],
                "output_size": [W, H],
                "rectified_K": k,
                "left": eye,
                "right": eye,
                "provenance": {
                    "origin": "device-measured",
                    "camera_model": "t",
                    "evidence": "t",
                    "device_ids": {"left": "L", "right": "R"},
                },
            }
        )
    )
    return path


@pytest.mark.parametrize("mono", ["", "left"])
def test_optics_applies_the_same_correction_to_both_eyes(tmp_path, mono):
    raw = np.concatenate([p.ravel() for p in _scene(cast=(1.35, 0.62, 1.0))]).tobytes()
    pair = StereoPair(
        *(EyeFrame(side, 1, 100, "exposure_monotonic", "e", raw) for side in ("left", "right"))
    )
    optics = StereoOpticsProcessor.from_calibration_profile(_profile(tmp_path), mono_eye=mono)
    plain = optics.process_pair_i420(pair)
    optics.attach_grade(g.LiveGrade(control_file=""))
    out = optics.process_pair_i420(pair)
    assert out.shape == plain.shape and not np.array_equal(out, plain)
    assert np.abs(out[:H, :W].astype(int) - out[:H, W:]).max() <= (0 if mono else 40)
    assert abs(float(out[:H, :W].mean()) - float(out[:H, W:].mean())) < 0.5
    uv = out.ravel()[2 * W * H :].reshape(2, H // 2, W)
    assert np.all(np.abs(np.median(uv, axis=(1, 2)) - 128) <= 3)


def _pair():
    raw = np.concatenate([p.ravel() for p in _scene(cast=(1.35, 0.62, 1.0))]).tobytes()
    return StereoPair(
        *(EyeFrame(side, 1, 100, "exposure_monotonic", "e", raw) for side in ("left", "right"))
    )


def test_gpu_that_is_missing_wrong_or_failing_leaves_the_cpu_result(tmp_path, monkeypatch):
    from xvi_teleop.video import gpu

    path, pair = _profile(tmp_path), _pair()
    want = StereoOpticsProcessor.from_calibration_profile(path).process_pair_i420(pair)

    monkeypatch.setattr(
        gpu, "GpuPipeline", lambda *_a: (_ for _ in ()).throw(OSError("no library"))
    )
    optics = StereoOpticsProcessor.from_calibration_profile(path)
    assert not optics.enable_gpu()
    assert np.array_equal(optics.process_pair_i420(pair), want)

    class Wrong:
        def __init__(self, *_a):
            pass

        def process(self, *_a):
            return np.zeros((H * 3 // 2, 2 * W), np.uint8), None

    monkeypatch.setattr(gpu, "GpuPipeline", Wrong)
    assert not optics.enable_gpu()

    class Dies:
        def process(self, *_a):
            raise RuntimeError("device lost")

    optics._gpu = Dies()
    assert np.array_equal(optics.process_pair_i420(pair), want)
    assert optics._gpu is None


@pytest.mark.parametrize("mono", ["", "left"])
def test_gpu_and_cpu_look_the_same(tmp_path, mono):
    from xvi_teleop.video import gpu

    if not gpu.LIBRARY.exists():
        pytest.skip("no GPU module on this machine")
    path, pair = _profile(tmp_path), _pair()
    cpu, fast = (
        StereoOpticsProcessor.from_calibration_profile(path, mono_eye=mono) for _ in range(2)
    )
    assert fast.enable_gpu()
    assert np.abs(cpu.process_pair_i420(pair).astype(int) - fast.process_pair_i420(pair)).max() <= 2
    switched_off = g.LiveGrade(control_file="", strength=0.0)
    fast.attach_grade(switched_off)
    assert np.abs(cpu.process_pair_i420(pair).astype(int) - fast.process_pair_i420(pair)).max() <= 2
    for optics in (cpu, fast):
        optics.attach_grade(g.LiveGrade(control_file=""))
    for _ in range(12):
        a, b = cpu.process_pair_i420(pair).astype(int), fast.process_pair_i420(pair).astype(int)
    assert fast._gpu is not None and not fast._grade.error
    assert np.abs(a - b)[H:].mean() < 1.5 and abs((a - b)[:H].mean()) < 1.5

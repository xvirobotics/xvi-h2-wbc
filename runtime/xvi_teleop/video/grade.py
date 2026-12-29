"""Live colour correction for the holographic picture (I420): look, scene tracking and CPU version.

The onboard camera ISP output is flat and dark indoors with a slight purple cast. This applies
calibrated grey-world white balance, tone stretch with a mid-tone lift,
mild local contrast and slightly lower saturation. White balance and tone follow the scene slowly
(time constant about 1.5 s) so the picture does not pump. Both eyes always get the same correction.

On Thor the pixels are corrected on the GPU (``holo_gpu.cu``) with the curves made here. The CPU
version is the fallback: it computes colour on a quarter-size copy and adds it back as smooth
offsets; full-resolution luma only goes through one table, so fine detail is kept.

Switches: ``XVI_HOLO_GRADE=0`` in host.env starts with the original colours. While running, the file
``~/.local/state/xvi-teleop/holo_grade`` with ``off`` / ``on`` / a strength in 0..1 takes effect
within a second. Any error turns the correction off and leaves the picture untouched.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

CONTROL_FILE = "~/.local/state/xvi-teleop/holo_grade"
ESTIMATE_EVERY = 8  # frames
BRIGHT = 0.31
SATURATION = 0.74
TAU_S = 1.5
_V = np.arange(256, dtype=np.float32) / 255.0
_LIN = _V**2.2
# BT.601 limited range, B G R order (same matrices as cv2.COLOR_YUV2BGR_I420 and back)
_TO_BGR = np.array(
    [[1.16438, 2.01723, 0.0], [1.16438, -0.39176, -0.81297], [1.16438, 0.0, 1.59603]], np.float32
)
_TO_YUV = np.array(
    [[0.09791, 0.50413, 0.25679], [0.43922, -0.29099, -0.14822], [-0.07143, -0.36779, 0.43922]],
    np.float32,
)
_YUV0 = np.array([16.0, 128.0, 128.0], np.float32)
_LUMA = np.array([0.114, 0.587, 0.299], np.float32)
_DROP = 16
_M_IN = np.hstack([_TO_BGR, -(_TO_BGR @ _YUV0)[:, None]])
_M_OUT = np.hstack([_TO_YUV, _YUV0[:, None]])


def _mix(pixels: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``pixels @ matrix`` without BLAS, whose worker threads would keep spinning on the video cores."""
    return np.einsum("ij,j->i" if matrix.ndim == 1 else "ij,jk->ik", pixels, matrix)


def parse_strength(text: str, default: float = 1.0) -> float:
    """``on``/``off`` or a number, clamped to 0..1; anything else returns ``default``."""
    word = text.strip().lower()
    if word in ("off", "no", "false"):
        return 0.0
    if word in ("on", "yes", "true"):
        return 1.0
    try:
        value = float(word)
    except ValueError:
        return default
    return min(1.0, max(0.0, value)) if np.isfinite(value) else default


def estimate(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray | None:
    """log white-balance gains (B, G, R) and dark / bright / median level of one sparse sample."""
    yuv = np.stack([y.ravel(), u.ravel(), v.ravel()], 1).astype(np.float32) - _YUV0
    lin = _LIN[np.clip(_mix(yuv, _TO_BGR.T), 0, 255).astype(np.uint8)]
    top = lin.max(1)
    keep = (top > 0.02) & (top < 0.85) & ((top - lin.min(1)) / (top + 1e-3) < 0.62)
    if (top > 0.02).mean() < 0.05:  # lens covered or lights off: keep the last correction
        return None
    gain = np.ones(3, np.float32)
    if keep.sum() > 0.05 * keep.size:
        grey = (lin[keep] ** 5).mean(0) ** 0.2
        gain = np.clip(grey.mean() / grey, 0.6, 1.7)
    luma = _mix(np.clip(lin * gain, 0, 1) ** (1 / 2.2), _LUMA)
    return np.concatenate([np.log(gain), np.percentile(luma, [0.5, 99.3, 50])]).astype(np.float32)


def tone_curves(p: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """3x256 float32 curves (B, G, R; 0..255) for one set of smoothed parameters."""
    lo, hi = p[3] * 0.45, max(float(p[4]), 0.70)
    mid = np.clip((p[5] - lo) / (hi - lo), 0.05, 0.95)
    gamma = np.clip(np.log(BRIGHT + 0.5 * mid) / np.log(mid), 0.55, 1.0)
    roll = np.clip((_V - 0.82) / 0.18, 0, 1)
    roll = roll * roll * (3 - 2 * roll)  # blown lamps stay white
    out = []
    for gain in np.exp(p[:3]):
        x = np.clip(_LIN * (gain + (1 - gain) * roll), 0, 1) ** (1 / 2.2)
        x = np.clip((x - lo) / (hi - lo), 0, 1) ** gamma
        x = np.clip(x + 0.025 * np.sin(2 * np.pi * (x - 0.5)), 0, 1)
        out.append((_V + strength * (x - _V)) * 255)
    return np.ascontiguousarray(np.stack(out), dtype=np.float32)


def saturation_table(strength: float = 1.0) -> np.ndarray:
    """256x256x2 uint8 (U, V) table indexed [v, u]; vivid colours are reduced more than soft ones."""
    axis = np.arange(256, dtype=np.float32) - 128
    u, v = np.meshgrid(axis, axis)
    k = SATURATION / (1 + np.maximum(np.hypot(u, v) - 12, 0) / 230)
    k = 1 + strength * (k - 1)
    return np.clip(np.stack([u * k, v * k], 2) + 128, 16, 240).round().astype(np.uint8)


class LiveGrade:
    """Corrects I420 planes in place. Not thread safe: use from the encode worker only."""

    def __init__(
        self, *, fps: int = 30, strength: float = 1.0, control_file: str = CONTROL_FILE
    ) -> None:
        import cv2  # type: ignore[import-not-found]

        self._cv2 = cv2
        self._control = Path(control_file).expanduser() if control_file else None
        self._control_mtime = -1
        if self._control is not None:
            try:  # a switch left over from an earlier session must not decide this one
                self._control_mtime = self._control.stat().st_mtime_ns
            except OSError:
                pass
        self._alpha = 1.0 - float(np.exp(-ESTIMATE_EVERY / fps / TAU_S))
        self._frame = 0
        self._recent: list[np.ndarray] = []
        self.params: np.ndarray | None = None
        self.strength = strength
        self.error = ""
        self._sat = saturation_table(strength)
        self.curves: np.ndarray | None = None
        self._lut_bgr: Any = None
        self._lut_y: Any = None
        self._lut_y_low: Any = None

    @classmethod
    def from_env(cls, *, fps: int = 30) -> LiveGrade | None:
        """Never raises: colour correction is optional, video is not."""
        try:
            grade = cls(
                fps=fps, strength=parse_strength(os.environ.get("XVI_HOLO_GRADE", "") or "on")
            )
        except Exception as exc:
            print(f"[holo-grade] off: {type(exc).__name__}: {exc}", flush=True)
            return None
        print(f"[holo-grade] strength {grade.strength:g}; switch: {grade._control}", flush=True)
        return grade

    def _poll_switch(self) -> None:
        if self._control is None:
            return
        try:
            mtime = self._control.stat().st_mtime_ns
            if mtime == self._control_mtime:
                return
            self._control_mtime = mtime
            with self._control.open("r", encoding="utf-8", errors="replace") as handle:
                value = parse_strength(handle.read(32), self.strength)
        except OSError:
            return
        if value != self.strength:
            self.strength = value
            self._sat = saturation_table(value)
            print(f"[holo-grade] strength {value:g}", flush=True)

    def _update(self, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        """Follows the scene from a sparse sample of the uncorrected picture."""
        self._poll_switch()
        if self.strength <= 0.0:
            return
        now = estimate(y, u, v)
        if now is not None:
            self._recent = (self._recent + [now])[-3:]
            target = np.median(np.stack(self._recent), 0)
            self.params = (
                target
                if self.params is None
                else self.params + self._alpha * (target - self.params)
            )
        if self.params is None:
            return
        curves = tone_curves(self.params, self.strength)
        self._lut_bgr = curves.T.round().astype(np.uint8).reshape(256, 1, 3)
        # luma table: the same curves applied to grey, in limited-range Y
        grey = np.clip((np.arange(256, dtype=np.float32) - 16) * 1.16438, 0, 255)
        level = np.stack([np.interp(grey, np.arange(256), c) for c in curves], 1).dot(_LUMA)
        self._lut_y = np.clip(level / 1.16438 + 16, 0, 255).round().astype(np.uint8)
        self._lut_y_low = np.maximum(self._lut_y, _DROP) - _DROP
        self.curves = curves

    def _fail(self, exc: Exception) -> None:
        self.error = f"{type(exc).__name__}: {exc}"
        print(f"[holo-grade] disabled after error: {self.error}", flush=True)

    # -- GPU: the picture is corrected in holo_gpu.cu with these settings -------------------
    def needs_first_sample(self) -> bool:
        return self._frame == 0 and not self.error

    def gpu_settings(self) -> tuple[np.ndarray | None, float, float]:
        """(curves or None for the original colours, strength, saturation)."""
        on = not self.error and self.strength > 0.0
        return (self.curves if on else None), self.strength, SATURATION

    def observe(self, sample: np.ndarray) -> None:
        """Sparse (eyes, 3, n) sample of the uncorrected picture; call once per frame."""
        if self.error:
            return
        try:
            if self._frame % ESTIMATE_EVERY == 0:
                self._update(sample[:, 0], sample[:, 1], sample[:, 2])
            self._frame += 1
        except Exception as exc:
            self._fail(exc)

    # -- CPU ----------------------------------------------------------------------------------
    def apply(self, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        """Corrects full-size ``y`` and half-size ``u``/``v`` planes in place."""
        if self.error:
            return
        try:
            if self._frame % ESTIMATE_EVERY == 0:
                self._update(y[8::32, 8::16], u[4::16, 4::8], v[4::16, 4::8])
            self._frame += 1
            if self.strength > 0.0 and self._lut_bgr is not None:
                self._apply(y, u, v)
        except Exception as exc:
            self._fail(exc)

    def _apply(self, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        cv2, s = self._cv2, self.strength
        full, half = (y.shape[1], y.shape[0]), (u.shape[1], u.shape[0])
        quarter = (half[0] // 2, half[1] // 2)
        y_in, u_in, v_in = (cv2.resize(p, quarter, interpolation=cv2.INTER_AREA) for p in (y, u, v))
        bgr = cv2.LUT(cv2.transform(cv2.merge((y_in, u_in, v_in)), _M_IN), self._lut_bgr)
        y_new, u_new, v_new = cv2.split(cv2.transform(bgr, _M_OUT))
        uv = cv2.remap(
            self._sat, cv2.merge((u_new, v_new)).astype(np.int16), None, cv2.INTER_NEAREST
        )
        u_new, v_new = cv2.split(uv)
        small = cv2.resize(y_new, (quarter[0] // 2, quarter[1] // 2), interpolation=cv2.INTER_AREA)
        low = cv2.resize(
            cv2.GaussianBlur(small, (0, 0), 5), quarter, interpolation=cv2.INTER_LINEAR
        )
        y_new = cv2.addWeighted(y_new, 1 + 0.18 * s, low, -0.18 * s, 0)  # local contrast

        # cv2.addWeighted costs 3.6 ms per eye on Thor, saturating add/subtract 0.2 ms: so each smooth
        # change is split into a part to add and a part to take away.
        def changes(new: np.ndarray, old: np.ndarray, size: tuple[int, int]) -> tuple[Any, Any]:
            parts = cv2.subtract(new, old), cv2.subtract(old, new)
            return tuple(
                cv2.resize(d, size, interpolation=cv2.INTER_LINEAR) if cv2.countNonZero(d) else None
                for d in parts
            )

        # limited-range black is 16, so the table can sit 16 lower and most luma changes only add
        y_low = cv2.LUT(y_in, self._lut_y_low)
        jobs = (
            (y, cv2.LUT(y, self._lut_y_low), changes(y_new, y_low, full)),
            (u, u, changes(u_new, u_in, half)),
            (v, v, changes(v_new, v_in, half)),
        )
        # nothing is written before this point, so an error cannot leave a half-corrected frame
        for out, base, (up, down) in jobs:
            if up is not None:
                base = cv2.add(base, up, dst=out)
            if down is not None:
                base = cv2.subtract(base, down, dst=out)
            if base is not out:
                np.copyto(out, base)

"""Pure-NumPy 70%->100% reviewed general grasp synergy profile for Wuji Hand 2.

Grip drives index finger closure; trigger drives middle, ring, and pinky
closure; thumb opposition is blended smoothly across a diagonal-split
two-input correction surface preserving the three reviewed calibration curves.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from xvi_teleop.hands.mapping import JOINT_SUFFIXES, SIM_LIMITS

PROFILE_PATH = Path(__file__).with_name("assets") / "general_grasp_70_100.json"
PROFILE_SHA256 = "808ecc3b58e7e4b1b090963bf636ee0de2b5650f996e1e0dedfd3bd50e85524b"


def input_activity(value: float) -> float:
    """Applies a 5% deadzone and maps a normalized ``[0, 1]`` analog input to ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, (float, int, np.floating)):
        raise ValueError("Grasp input must be numeric")
    fval = float(value)
    if not np.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise ValueError(f"Grasp input must be finite and in [0, 1], got {value!r}")
    return max(0.0, (fval - 0.05) / 0.95)


class GeneralGraspProfile:
    """SHA-256-verified continuous 20-DoF grasp surface for Wuji Hand 2."""

    def __init__(
        self,
        path: str | Path = PROFILE_PATH,
        *,
        expected_sha256: str = PROFILE_SHA256,
    ) -> None:
        profile_path = Path(path)
        if profile_path.stat().st_size > 2_000_000:
            raise ValueError(f"Grasp profile exceeds 2 MB safety limit: {profile_path}")
        raw = profile_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Grasp profile SHA-256 mismatch: {digest} != {expected_sha256}")
        self._load(json.loads(raw.decode("utf-8")))

    def _load(self, data: dict[str, object]) -> None:
        if data.get("schema") != "h2.wuji-general-grasp/1" or data.get("joint_suffixes") != list(
            JOINT_SUFFIXES
        ):
            raise ValueError("Grasp profile schema or joint order mismatch")
        curves_dict = data["curves"]
        if not isinstance(curves_dict, dict):
            raise ValueError("Grasp profile missing curves mapping")
        self._progress = np.asarray(data["progress"], dtype=np.float64)
        self._nodes = np.asarray(data["activity_nodes"], dtype=np.float64)
        self._curves = np.asarray(
            [curves_dict[k] for k in ("grip", "trigger", "combined")], dtype=np.float64
        )
        self._correction = np.asarray(data["thumb_correction_rad"], dtype=np.float64)

        for axis in (self._progress, self._nodes):
            if (
                axis.ndim != 1
                or len(axis) < 2
                or axis[0] != 0.0
                or axis[-1] != 1.0
                or not np.all(np.diff(axis) > 0.0)
                or not np.isfinite(axis).all()
            ):
                raise ValueError("Invalid grasp profile sampling axis")

        if (
            self._curves.shape != (3, len(self._progress), 20)
            or self._correction.shape != (len(self._nodes), len(self._nodes), 4)
            or not np.isfinite(self._curves).all()
            or not np.isfinite(self._correction).all()
        ):
            raise ValueError("Invalid grasp profile reference array shapes")

        self._bounds = np.array([SIM_LIMITS[name] for name in JOINT_SUFFIXES], dtype=np.float64)
        for i, name in enumerate(JOINT_SUFFIXES):
            if not name.endswith("_abd"):
                self._bounds[i, 0] = max(0.0, self._bounds[i, 0])

        if not np.all((self._curves >= self._bounds[:, 0]) & (self._curves <= self._bounds[:, 1])):
            raise ValueError("Grasp reference curve outside WujiHand model limits")

        diag = np.arange(len(self._nodes))
        if (
            np.any(self._correction[0])
            or np.any(self._correction[:, 0])
            or np.any(self._correction[diag, diag])
        ):
            raise ValueError("Thumb correction surface alters a reviewed calibration curve")

    @staticmethod
    def _interval(axis: np.ndarray, x: float) -> tuple[int, float]:
        idx = min(max(int(np.searchsorted(axis, x, side="right")) - 1, 0), len(axis) - 2)
        weight = float((x - axis[idx]) / (axis[idx + 1] - axis[idx]))
        return idx, weight

    def _sample_curve(self, kind: int, activity: float) -> np.ndarray:
        raw = 0.05 + 0.95 * activity
        idx, weight = self._interval(self._progress, raw)
        return self._curves[kind, idx] * (1.0 - weight) + self._curves[kind, idx + 1] * weight

    def _thumb_correction(self, grip_act: float, trigger_act: float) -> np.ndarray:
        i, u = self._interval(self._nodes, grip_act)
        j, v = self._interval(self._nodes, trigger_act)
        c = self._correction
        # Diagonal triangulation preserves exact zero correction along grip == trigger.
        if u >= v:
            return (1.0 - u) * c[i, j] + (u - v) * c[i + 1, j] + v * c[i + 1, j + 1]
        return (1.0 - v) * c[i, j] + (v - u) * c[i, j + 1] + u * c[i + 1, j + 1]

    def evaluate(self, *, grip: float, trigger: float) -> np.ndarray:
        """Evaluates 20-DoF joint angles (rad) for normalized ``grip`` and ``trigger``."""
        g_act = input_activity(grip)
        t_act = input_activity(trigger)
        index_pose = self._sample_curve(0, g_act)
        finger_pose = self._sample_curve(1, t_act)

        q = index_pose.copy()
        q[8:] = finger_pose[8:]
        maximum = max(g_act, t_act)
        if maximum > 0.0:
            dominant = index_pose if g_act >= t_act else finger_pose
            ratio = min(g_act, t_act) / maximum
            blend = ratio * ratio * (3.0 - 2.0 * ratio)
            diagonal = self._sample_curve(2, maximum)
            q[:4] = dominant[:4] * (1.0 - blend) + diagonal[:4] * blend
            q[:4] += self._thumb_correction(g_act, t_act)
            q[:4] = np.clip(q[:4], self._bounds[:4, 0], self._bounds[:4, 1])

        if not np.all((q >= self._bounds[:, 0] - 1e-10) & (q <= self._bounds[:, 1] + 1e-10)):
            raise ValueError("Evaluated grasp target escaped WujiHand model limits")
        return q

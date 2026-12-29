"""Controller-to-Wuji Hand 2 joint mapping, bounds verification, and slew limiter."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

JOINT_SUFFIXES: tuple[str, ...] = (
    "thumb_cmc_flex",
    "thumb_cmc_abd",
    "thumb_mcp",
    "thumb_ip",
    "index_finger_mcp_flex",
    "index_finger_mcp_abd",
    "index_finger_pip",
    "index_finger_dip",
    "middle_finger_mcp_flex",
    "middle_finger_mcp_abd",
    "middle_finger_pip",
    "middle_finger_dip",
    "ring_finger_mcp_flex",
    "ring_finger_mcp_abd",
    "ring_finger_pip",
    "ring_finger_dip",
    "pinky_mcp_flex",
    "pinky_mcp_abd",
    "pinky_pip",
    "pinky_dip",
)

# Canonical Wuji Hand 2 URDF reference joint limits (radians).
SIM_LIMITS: dict[str, tuple[float, float]] = {
    "thumb_cmc_flex": (-1.187, 1.291),
    "thumb_cmc_abd": (-1.484, 0.698),
    "thumb_mcp": (-1.047, 1.57),
    "thumb_ip": (-1.047, 1.57),
}
for _finger in ("index_finger", "middle_finger", "ring_finger", "pinky"):
    SIM_LIMITS[f"{_finger}_mcp_flex"] = (-1.047, 1.57)
    SIM_LIMITS[f"{_finger}_mcp_abd"] = (-0.698, 0.698)
    SIM_LIMITS[f"{_finger}_pip"] = (-1.047, 2.094)
    SIM_LIMITS[f"{_finger}_dip"] = (-1.047, 1.57)

_LOWER_LIMITS = np.array([SIM_LIMITS[name][0] for name in JOINT_SUFFIXES], dtype=np.float64)
_UPPER_LIMITS = np.array([SIM_LIMITS[name][1] for name in JOINT_SUFFIXES], dtype=np.float64)
_THUMB_ABD_INDEX = JOINT_SUFFIXES.index("thumb_cmc_abd")


@dataclass(frozen=True)
class HandBoundsProfile:
    """Validated ``hand/bounds_{left,right}.json`` hardware limit & joint-order contract."""

    side: str
    joint_order: tuple[str, ...]
    low: np.ndarray
    high: np.ndarray
    effort: tuple[float, ...] | None = None

    @classmethod
    def from_file(cls, path: str | Path, *, expected_side: str) -> HandBoundsProfile:
        """Loads and verifies a Wuji2 bounds JSON file against ``JOINT_SUFFIXES``."""
        if expected_side not in ("left", "right"):
            raise ValueError(f"expected_side must be 'left' or 'right', got {expected_side!r}")
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("side") != expected_side:
            raise ValueError(
                f"Bounds side mismatch: expected {expected_side!r}, got {raw.get('side')!r}"
            )
        prefix = "l_" if expected_side == "left" else "r_"
        expected_order = tuple(prefix + suffix for suffix in JOINT_SUFFIXES)
        actual_order = tuple(str(name) for name in raw.get("joint_order", ()))
        if actual_order != expected_order:
            raise ValueError(
                f"Wuji2 joint_order mismatch for {expected_side}: {actual_order[:4]} != {expected_order[:4]}"
            )
        low = np.asarray(raw["low"], dtype=np.float64)
        high = np.asarray(raw["high"], dtype=np.float64)
        if low.shape != (20,) or high.shape != (20,) or not np.all(np.isfinite(low)):
            raise ValueError("Bounds low/high must be finite 20-element arrays")
        if not np.all(np.isfinite(high)) or np.any(low >= high):
            raise ValueError("Bounds require low < high for all 20 joints")
        effort_raw = raw.get("effort")
        effort = tuple(float(v) for v in effort_raw) if isinstance(effort_raw, list) else None
        return cls(
            side=expected_side,
            joint_order=actual_order,
            low=low,
            high=high,
            effort=effort,
        )


def _deadzone(value: float, width: float = 0.05) -> float:
    if abs(value) <= width:
        return 0.0
    return math.copysign((abs(value) - width) / (1.0 - width), value)


def nominal_profile_targets(
    *,
    grip: float,
    trigger: float,
    thumb_axis: float = 0.0,
    thumb_posture: str = "opposed",
) -> np.ndarray:
    """Computes linear nominal 20-DoF closure targets with thumb posture & sweep."""
    g_act = max(0.0, (max(0.0, min(1.0, float(grip))) - 0.05) / 0.95)
    t_act = max(0.0, (max(0.0, min(1.0, float(trigger))) - 0.05) / 0.95)
    thumb_bias = _deadzone(max(-1.0, min(1.0, float(thumb_axis))), 0.08)
    abd_base = -0.35 if thumb_posture == "opposed" else 0.0

    out = np.zeros(len(JOINT_SUFFIXES), dtype=np.float64)
    for idx, name in enumerate(JOINT_SUFFIXES):
        if name == "thumb_cmc_abd":
            val = abd_base + 0.35 * thumb_bias
        elif name == "thumb_cmc_flex":
            val = 0.8 * max(g_act, t_act)
        elif name.startswith("thumb_"):
            val = 0.9 * max(g_act, t_act)
        elif name.startswith("index_"):
            if name.endswith("_abd"):
                val = 0.0
            elif name.endswith("_pip"):
                val = 1.2 * g_act
            elif name.endswith("mcp_flex"):
                val = 1.0 * g_act
            else:
                val = 0.9 * g_act
        else:
            if name.endswith("_abd"):
                val = 0.0
            elif name.endswith("_pip"):
                val = 1.2 * t_act
            elif name.endswith("mcp_flex"):
                val = 1.0 * t_act
            else:
                val = 0.9 * t_act
        out[idx] = val
    return np.clip(out, _LOWER_LIMITS, _UPPER_LIMITS)


@dataclass(frozen=True)
class HandTargetResult:
    """Slew-rate-bounded 20-DoF joint target vector for one hand."""

    joints_rad: tuple[float, ...]
    mean_closure: float
    profile: str
    thumb_posture: str = "opposed"


class DualHandMapper:
    """Stateful slew-limited mapper from controller analog axes to 20-DoF Wuji2 angles."""

    def __init__(
        self,
        *,
        profile: str = "general_70_100",
        max_speed_rad_s: float = 0.5,
        thumb_posture: str = "opposed",
    ) -> None:
        from xvi_teleop.hands.profile import GeneralGraspProfile

        if profile not in ("general_70_100", "nominal"):
            raise ValueError(f"Unsupported hand profile: {profile!r}")
        if thumb_posture not in ("opposed", "ordinary"):
            raise ValueError(f"Unsupported thumb posture: {thumb_posture!r}")
        if max_speed_rad_s <= 0.0 or not math.isfinite(max_speed_rad_s):
            raise ValueError("max_speed_rad_s must be positive and finite")
        self._profile_name = profile
        self._thumb_posture = thumb_posture
        self._max_speed = float(max_speed_rad_s)
        self._general_profile = GeneralGraspProfile()
        self._current: dict[str, np.ndarray] = {
            "left": np.zeros(len(JOINT_SUFFIXES), dtype=np.float64),
            "right": np.zeros(len(JOINT_SUFFIXES), dtype=np.float64),
        }

    @property
    def profile(self) -> str:
        return self._profile_name

    @property
    def thumb_posture(self) -> str:
        return self._thumb_posture

    def set_profile(self, profile: str) -> None:
        """Switches active grasp profile safely at runtime without resetting current pose."""
        if profile not in ("general_70_100", "nominal"):
            raise ValueError(f"Unsupported hand profile: {profile!r}")
        self._profile_name = profile

    def toggle_thumb_posture(self) -> str:
        """Toggles between ``'opposed'`` and ``'ordinary'`` thumb posture cleanly."""
        self._thumb_posture = "ordinary" if self._thumb_posture == "opposed" else "opposed"
        return self._thumb_posture

    def seed_measured(self, side: str, measured_rad: Sequence[float]) -> None:
        """Seeds the slew filter bumplessly from real readback joint angles."""
        arr = np.asarray(measured_rad, dtype=np.float64)
        if arr.shape != (20,) or not np.all(np.isfinite(arr)):
            raise ValueError("Measured hand positions must be 20 finite floats")
        self._current[side] = np.clip(arr, _LOWER_LIMITS, _UPPER_LIMITS)

    def compute(
        self,
        side: str,
        *,
        grip: float,
        trigger: float,
        thumb_axis: float = 0.0,
        dt: float = 0.02,
    ) -> HandTargetResult:
        """Computes slew-rate-limited 20-DoF targets for ``'left'`` or ``'right'``."""
        if side not in self._current:
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        safe_dt = max(0.0, min(0.1, float(dt)))

        if self._profile_name == "general_70_100" and self._thumb_posture == "opposed":
            desired = self._general_profile.evaluate(grip=grip, trigger=trigger)
            if side == "right":
                sweep = 0.35 * _deadzone(max(-1.0, min(1.0, float(thumb_axis))), 0.08)
                desired[_THUMB_ABD_INDEX] = float(
                    np.clip(
                        desired[_THUMB_ABD_INDEX] + sweep,
                        _LOWER_LIMITS[_THUMB_ABD_INDEX],
                        _UPPER_LIMITS[_THUMB_ABD_INDEX],
                    )
                )
        else:
            desired = nominal_profile_targets(
                grip=grip,
                trigger=trigger,
                thumb_axis=thumb_axis if side == "right" else 0.0,
                thumb_posture=self._thumb_posture,
            )

        prev = self._current[side]
        max_step = self._max_speed * safe_dt
        delta = np.clip(desired - prev, -max_step, max_step)
        updated = np.clip(prev + delta, _LOWER_LIMITS, _UPPER_LIMITS)
        self._current[side] = updated

        flex_indices = [i for i, n in enumerate(JOINT_SUFFIXES) if not n.endswith("_abd")]
        mean_closure = float(np.mean(np.clip(updated[flex_indices] / 1.2, 0.0, 1.0)))
        return HandTargetResult(
            joints_rad=tuple(float(v) for v in updated),
            mean_closure=round(mean_closure, 4),
            profile=self._profile_name,
            thumb_posture=self._thumb_posture,
        )

    def current_targets(self, side: str) -> Sequence[float]:
        """Returns the last commanded 20-DoF vector for ``side``."""
        return tuple(float(v) for v in self._current[side])

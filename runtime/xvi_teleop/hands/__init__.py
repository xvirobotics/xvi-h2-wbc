"""Independent dual-hand Wuji2 control with reviewed 70%->100% grasp synergies."""

from __future__ import annotations

from xvi_teleop.hands.mapping import (
    JOINT_SUFFIXES,
    SIM_LIMITS,
    DualHandMapper,
    HandBoundsProfile,
    HandTargetResult,
    nominal_profile_targets,
)
from xvi_teleop.hands.profile import PROFILE_PATH, PROFILE_SHA256, GeneralGraspProfile
from xvi_teleop.hands.service import DualHandSupervisor, MockHandAdapter, Wuji2HandAdapter

__all__ = [
    "DualHandMapper",
    "DualHandSupervisor",
    "GeneralGraspProfile",
    "HandBoundsProfile",
    "HandTargetResult",
    "JOINT_SUFFIXES",
    "MockHandAdapter",
    "PROFILE_PATH",
    "PROFILE_SHA256",
    "SIM_LIMITS",
    "Wuji2HandAdapter",
    "nominal_profile_targets",
]

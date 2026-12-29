"""Repository-agnostic deployment adapters for XVI H2 teleoperation."""

from __future__ import annotations

from xvi_teleop.adapters.base import (
    BodyControllerAdapter,
    HandActuatorAdapter,
    HeadTargetSink,
    StereoSourceAdapter,
)
from xvi_teleop.adapters.h2_wbc import H2WbcAdapter, ReleaseManifest

__all__ = [
    "BodyControllerAdapter",
    "HandActuatorAdapter",
    "HeadTargetSink",
    "ReleaseManifest",
    "H2WbcAdapter",
    "StereoSourceAdapter",
]

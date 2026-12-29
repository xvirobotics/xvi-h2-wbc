"""Core primitives for the XVI H2 holographic teleoperation stack."""

from __future__ import annotations

from xvi_teleop.core.clock import Clock, FreshnessTracker, ManualClock, SystemClock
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
from xvi_teleop.core.telemetry import (
    BodyTelemetry,
    HandsTelemetry,
    HeadTelemetry,
    HolographicTelemetry,
    SafetyTelemetry,
    SingleHandTelemetry,
    TeleopStateSnapshot,
    XrTelemetry,
)

__all__ = [
    "BodyTelemetry",
    "Clock",
    "FreshnessTracker",
    "HandSideConfig",
    "HandsConfig",
    "HandsTelemetry",
    "HardwareLockError",
    "HardwareWriterLock",
    "HeadConfig",
    "HeadTelemetry",
    "HolographicTelemetry",
    "ManualClock",
    "SafetyTelemetry",
    "SingleHandTelemetry",
    "SystemClock",
    "TeleopConfig",
    "TeleopStateSnapshot",
    "UnityConfig",
    "VideoConfig",
    "WorkbenchConfig",
    "XrBusConfig",
    "XrTelemetry",
]

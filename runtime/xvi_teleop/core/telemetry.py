"""Versioned ``xvi.teleop-state/1`` telemetry snapshot models.

Shared across the operator workbench UI, the PICO Unity WebSocket bridge, and
the ``h2ctl status`` CLI so all consumers observe one strictly typed contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

from xvi_teleop import TELEOP_STATE_SCHEMA


@dataclass(frozen=True)
class BodyTelemetry:
    """Whole-body controller runtime state."""

    connected: bool = False
    mode: str = "IDLE"
    armed: bool = False
    play: bool = False
    stop: bool = False
    policy_name: str = ""
    policy_backend: str = "unknown"
    loop_hz: float = 0.0
    state_age_ms: float | None = None
    base_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    fault_code: str = ""


@dataclass(frozen=True)
class HeadTelemetry:
    """Decoupled 2-DOF H2 neck channel state."""

    enabled: bool = False
    state: str = "IDLE"
    source_mode: str = "none"
    measured_pitch_rad: float = 0.0
    measured_yaw_rad: float = 0.0
    command_pitch_rad: float = 0.0
    command_yaw_rad: float = 0.0
    velocity_pitch_rad_s: float = 0.0
    velocity_yaw_rad_s: float = 0.0
    watchdog_trips: int = 0
    rx_valid_count: int = 0
    rx_rejected_count: int = 0
    packet_age_ms: int = 0


@dataclass(frozen=True)
class SingleHandTelemetry:
    """Single Wuji2 dexterous hand status."""

    side: str = "left"
    enabled: bool = False
    connected: bool = False
    online: bool = False
    stale: bool = True
    profile: str = "general_70_100"
    trigger: float = 0.0
    grip: float = 0.0
    thumb_axis: float = 0.0
    mean_closure: float = 0.0
    last_error: str = ""


@dataclass(frozen=True)
class HandsTelemetry:
    """Combined dual-hand subsystem telemetry."""

    enabled: bool = False
    profile: str = "general_70_100"
    left: SingleHandTelemetry = field(default_factory=lambda: SingleHandTelemetry(side="left"))
    right: SingleHandTelemetry = field(default_factory=lambda: SingleHandTelemetry(side="right"))


@dataclass(frozen=True)
class HolographicTelemetry:
    """Binocular holographic stereo stream metrics and optical honesty flags."""

    enabled: bool = False
    protocol: str = "realpilot.stereo/3"
    codec: str = "h264"
    projection: str = "perspective"
    eye_width: int = 1280
    eye_height: int = 960
    fps: int = 30
    client_connected: bool = False
    video_active: bool = False
    frames_sent: int = 0
    expired_frames: int = 0
    skew_ms: float | None = None
    send_last_ms: float = 0.0
    calibration_verified: bool = False
    exposure_sync_verified: bool = False
    last_error: str = ""


@dataclass(frozen=True)
class XrTelemetry:
    """Shared PICO XR SDK ingress health with independent stream ages."""

    connected: bool = False
    headset_fresh: bool = False
    body_fresh: bool = False
    controller_fresh: bool = False
    headset_age_ms: float | None = None
    body_age_ms: float | None = None
    controller_age_ms: float | None = None
    session_id: str = ""


@dataclass(frozen=True)
class SafetyTelemetry:
    """System-wide safety invariants and degradation flags."""

    estop_active: bool = False
    single_writer_locked: bool = False
    hardware_writer_owner: str = ""
    degraded_subsystems: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TeleopStateSnapshot:
    """Canonical ``xvi.teleop-state/1`` unified telemetry payload."""

    schema: str = TELEOP_STATE_SCHEMA
    sequence: int = 0
    timestamp_monotonic_ns: int = 0
    timestamp_wall_s: float = 0.0
    robot_profile: str = "h2-h2_wbc"
    body: BodyTelemetry = field(default_factory=BodyTelemetry)
    head: HeadTelemetry = field(default_factory=HeadTelemetry)
    hands: HandsTelemetry = field(default_factory=HandsTelemetry)
    holographic: HolographicTelemetry = field(default_factory=HolographicTelemetry)
    xr: XrTelemetry = field(default_factory=XrTelemetry)
    safety: SafetyTelemetry = field(default_factory=SafetyTelemetry)

    def to_dict(self) -> dict[str, Any]:
        """Converts snapshot into a JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Serializes snapshot to strict compact JSON (rejects NaN/Inf)."""
        return json.dumps(self.to_dict(), allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TeleopStateSnapshot:
        """Deserializes and validates a snapshot dictionary."""
        if not isinstance(data, dict) or data.get("schema") != TELEOP_STATE_SCHEMA:
            raise ValueError(f"Expected {TELEOP_STATE_SCHEMA!r} telemetry snapshot")
        body_raw = dict(data.get("body", {}))
        if "base_quat_wxyz" in body_raw:
            body_raw["base_quat_wxyz"] = tuple(float(x) for x in body_raw["base_quat_wxyz"])

        hands_raw = dict(data.get("hands", {}))
        left_raw = dict(hands_raw.get("left", {"side": "left"}))
        right_raw = dict(hands_raw.get("right", {"side": "right"}))
        hands_raw["left"] = SingleHandTelemetry(**left_raw)
        hands_raw["right"] = SingleHandTelemetry(**right_raw)

        safety_raw = dict(data.get("safety", {}))
        if "degraded_subsystems" in safety_raw:
            safety_raw["degraded_subsystems"] = tuple(safety_raw["degraded_subsystems"])
        if "warnings" in safety_raw:
            safety_raw["warnings"] = tuple(safety_raw["warnings"])

        return cls(
            schema=TELEOP_STATE_SCHEMA,
            sequence=int(data.get("sequence", 0)),
            timestamp_monotonic_ns=int(data.get("timestamp_monotonic_ns", 0)),
            timestamp_wall_s=float(data.get("timestamp_wall_s", 0.0)),
            robot_profile=str(data.get("robot_profile", "h2-h2_wbc")),
            body=BodyTelemetry(**body_raw),
            head=HeadTelemetry(**dict(data.get("head", {}))),
            hands=HandsTelemetry(**hands_raw),
            holographic=HolographicTelemetry(**dict(data.get("holographic", {}))),
            xr=XrTelemetry(**dict(data.get("xr", {}))),
            safety=SafetyTelemetry(**safety_raw),
        )

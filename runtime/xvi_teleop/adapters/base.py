"""Pluggable adapter protocols decoupling ``xvi_teleop`` from any specific policy repo.

Implementing these minimal protocols lets the same holographic teleop stack
(head tracking, dual-hand control, stereo video, Unity bridge, and workbench)
run unchanged across ``xvi-h2-wbc`` (H2 WBC) and future finalized H2
H2 WBC deployment repositories.
"""

from __future__ import annotations

from typing import Protocol, Sequence

from xvi_teleop.core.telemetry import BodyTelemetry


class BodyControllerAdapter(Protocol):
    """Read-only status & release-contract adapter for the whole-body controller."""

    def read_body_telemetry(self) -> BodyTelemetry:
        """Returns the latest observed whole-body controller state."""

    def policy_name(self) -> str:
        """Returns the active policy checkpoint identifier."""

    def close(self) -> None:
        """Releases any open sockets or handles."""


class HeadTargetSink(Protocol):
    """Target transport carrying bounded neck commands to the single motor owner."""

    def send_track(
        self,
        pitch_rad: float,
        yaw_rad: float,
        *,
        max_speed_rad_s: float = 0.0,
        max_accel_rad_s2: float = 0.0,
        pose_source: bool = False,
    ) -> int:
        """Sends a bounded tracking command and returns its wire sequence number."""

    def send_hold(self) -> int:
        """Commands the neck controller to brake and hold current angles."""

    def send_recenter(self) -> int:
        """Commands the neck controller to smoothly return to (0, 0)."""

    def send_release(self) -> int:
        """Relinquishes external head control cleanly."""


class HandActuatorAdapter(Protocol):
    """20-DoF dexterous hand actuator interface (e.g. Wuji2 SDK or mock)."""

    @property
    def side(self) -> str:
        """Returns ``'left'`` or ``'right'``."""

    @property
    def is_connected(self) -> bool:
        """Returns whether the hardware hand is currently online."""

    def connect(self) -> bool:
        """Attempts to open the hand interface; returns ``False`` if offline."""

    def write_joint_targets(self, targets_rad: Sequence[float] | None) -> None:
        """Commands 20-DoF joint angles in canonical Wuji Hand 2 order; ``None`` holds."""

    def close(self) -> None:
        """Safely shuts down the hand interface."""


class StereoSourceAdapter(Protocol):
    """Source interface yielding stereo camera frames for the holographic pipeline."""

    def read_pair(self) -> tuple[bytes, bytes, int, int, str] | None:
        """Returns ``(left_bytes, right_bytes, left_ns, right_ns, time_kind)`` or ``None``."""

    def close(self) -> None:
        """Releases camera handles or shared-memory mappings."""

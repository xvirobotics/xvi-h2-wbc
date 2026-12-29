"""Unitree wireless gamepad locomotion & settle-before-exit driver for the GPU planner.

Translates analog sticks (``lx``, ``ly``, ``rx``) and button sequence counters
forwarded from C++ ``PlannerPoseInput`` (``--input-type replay_planner``) into
``LocomotionPlannerEngine`` commands without any PICO / XR dependency.

Matches the PICO ``PlannerStreamer`` velocity and yaw-rate profiles identically:
  - Deadzone: ``0.15``
  - Omnidirectional velocity (forward / backward / strafe / diagonal): ``0.25 .. 0.70 m/s``
  - Right-stick yaw rate: ``clip(1.5 * (-rx), -0.55, +0.55) rad/s``

Unitree stick conventions (matching ``gamepad.hpp``):
  - ``ly > 0`` (up)    -> forward,  ``ly < 0`` (down)  -> backward
  - ``lx < 0`` (left)  -> strafe left, ``lx > 0`` (right) -> strafe right
  - ``rx < 0`` (left)  -> turn left (CCW, +yaw), ``rx > 0`` (right) -> turn right (CW, -yaw)
"""

from __future__ import annotations

import math

from kinematics import wrap_angle


class GamepadReplayDriver:
    """Pure state machine for Unitree handheld stick steering and safe PLANNER -> REPLAY exit."""

    # Aligned with PICO PlannerStreamer (pico_manager_thread_server.py):
    STICK_DEADZONE = 0.15
    SPEED_MIN_MPS = 0.25
    SPEED_MAX_MPS = 0.70
    YAW_GAIN = 1.5
    MAX_YAW_RATE_RPS = 0.55
    TURN_MAX_LEAD_RAD = math.radians(38.0)
    # Paced to >= 40 ms so LocomotionPlannerEngine's yaw-velocity estimator (dt > 15 ms) sees
    # exact angular rate without 200 Hz loop jitter.
    YAW_UPDATE_DT = 0.04
    SETTLE_HOLD_S = 0.25
    EXIT_TIMEOUT_S = 2.2

    def __init__(self) -> None:
        self._target_yaw = 0.0
        self._stick_active = False
        self._stick_turning = False
        self._last_yaw_update_t: float | None = None
        self._last_b_seq = 0
        self._exit_requested_at: float | None = None
        self._settled_since: float | None = None

    def reset(self, cur_yaw: float = 0.0, b_seq: int = 0, now: float | None = None) -> None:
        """Initialize state for a fresh PLANNER epoch."""
        self._target_yaw = wrap_angle(float(cur_yaw))
        self._stick_active = False
        self._stick_turning = False
        self._last_yaw_update_t = now
        self._last_b_seq = int(b_seq)
        self._exit_requested_at = None
        self._settled_since = None

    @property
    def exit_pending(self) -> bool:
        """True while settling before switching back to REPLAY."""
        return self._exit_requested_at is not None

    def idle_command(self, yaw: float | None = None) -> dict:
        """Build an IDLE standing command aligned to ``yaw`` (or current target yaw)."""
        y = self._target_yaw if yaw is None else wrap_angle(float(yaw))
        return {
            "mode": 0,
            "target_vel_mps": -1.0,
            "movement_direction": [0.0, 0.0, 0.0],
            "facing_direction": [math.cos(y), math.sin(y), 0.0],
        }

    def step(
        self,
        *,
        now: float,
        lx: float,
        ly: float,
        rx: float,
        b_seq: int,
        want_planner: bool,
        cur_yaw: float,
        is_settled: bool,
    ) -> tuple[dict, bool, str | None]:
        """Advance one control tick.

        Returns:
            ``(planner_cmd, exit_ready, event_name)`` where ``exit_ready`` becomes True once
            ``want_planner`` is False and the robot has settled cleanly (or timeout reached).
        """
        cur_yaw = wrap_angle(float(cur_yaw))
        event: str | None = None

        # Handle operator exit request (X / F1 -> want_planner becomes False).
        if not want_planner:
            if self._exit_requested_at is None:
                self._exit_requested_at = now
                self._settled_since = None
                self._stick_active = False
                self._stick_turning = False
                self._target_yaw = cur_yaw
                event = "planner_settle_requested"
            if is_settled:
                if self._settled_since is None:
                    self._settled_since = now
                if now - self._settled_since >= self.SETTLE_HOLD_S:
                    return self.idle_command(cur_yaw), True, "planner_settled_exit"
            else:
                self._settled_since = None
            if now - self._exit_requested_at >= self.EXIT_TIMEOUT_S:
                return self.idle_command(cur_yaw), True, "planner_timeout_exit"
            return self.idle_command(self._target_yaw), False, event

        # Immediate stand/settle on Unitree B press.
        if int(b_seq) != self._last_b_seq:
            self._last_b_seq = int(b_seq)
            self._stick_active = False
            self._stick_turning = False
            self._target_yaw = cur_yaw
            self._last_yaw_update_t = now
            return self.idle_command(cur_yaw), False, "planner_b_stand"

        dz = self.STICK_DEADZONE
        # 1. Right stick horizontal -> smooth yaw turning (exact PICO YawAccumulator curve).
        if abs(rx) >= dz:
            yaw_rate = max(
                -self.MAX_YAW_RATE_RPS, min(self.MAX_YAW_RATE_RPS, self.YAW_GAIN * (-float(rx)))
            )
            if not self._stick_turning and not self._stick_active:
                self._target_yaw = cur_yaw
                self._last_yaw_update_t = now - self.YAW_UPDATE_DT
            if (
                self._last_yaw_update_t is None
                or (now - self._last_yaw_update_t) >= self.YAW_UPDATE_DT
            ):
                dt = (
                    self.YAW_UPDATE_DT
                    if self._last_yaw_update_t is None
                    else min(0.12, now - self._last_yaw_update_t)
                )
                cand = wrap_angle(self._target_yaw + yaw_rate * dt)
                lead = wrap_angle(cand - cur_yaw)
                lead = max(-self.TURN_MAX_LEAD_RAD, min(self.TURN_MAX_LEAD_RAD, lead))
                self._target_yaw = wrap_angle(cur_yaw + lead)
                self._last_yaw_update_t = now
            self._stick_turning = True
        elif self._stick_turning:
            self._target_yaw = cur_yaw
            self._stick_turning = False
            self._last_yaw_update_t = now

        # 2. Left stick -> uniform 0.25..0.70 m/s omnidirectional walk (matches PICO PlannerStreamer).
        fwd = float(ly)
        left = float(-lx)
        radius = min(1.0, math.hypot(fwd, left))
        if radius >= dz:
            mag = min(1.0, (radius - dz) / (1.0 - dz))
            local_ang = math.atan2(left, fwd)
            vel = self.SPEED_MIN_MPS + (self.SPEED_MAX_MPS - self.SPEED_MIN_MPS) * mag
            if not self._stick_active and not self._stick_turning:
                self._target_yaw = cur_yaw
            self._stick_active = True
            ang = self._target_yaw + local_ang
            return (
                {
                    "mode": 1,
                    "target_vel_mps": float(vel),
                    "movement_direction": [math.cos(ang), math.sin(ang), 0.0],
                    "facing_direction": [
                        math.cos(self._target_yaw),
                        math.sin(self._target_yaw),
                        0.0,
                    ],
                },
                False,
                event,
            )

        if self._stick_active:
            self._stick_active = False
            if not self._stick_turning:
                self._target_yaw = cur_yaw
        return self.idle_command(self._target_yaw), False, event

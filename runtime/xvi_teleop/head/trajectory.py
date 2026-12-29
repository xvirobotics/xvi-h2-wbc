"""Time-optimal bounded velocity/acceleration trajectory filter.

Matches ``xvi_teleop::detail::StepAxisBounded`` in ``head_target_channel.hpp``
so Python offline simulations and the real-time C++20 controller obey identical
braking dynamics and zero-overshoot boundary envelopes.
"""

from __future__ import annotations

import math
from typing import Sequence


def step_bounded_trajectory(
    position: Sequence[float],
    velocity: Sequence[float],
    desired: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    *,
    max_speed: float,
    max_accel: float,
    dt: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Advances a multi-DOF joint state by ``dt`` with braking boundary envelopes.

    Args:
        position: Current joint positions (rad).
        velocity: Current joint velocities (rad/s).
        desired: Target joint positions (rad).
        bounds: Per-joint ``(min_rad, max_rad)`` physical limits.
        max_speed: Positive maximum joint velocity (rad/s).
        max_accel: Positive maximum joint acceleration (rad/s^2).
        dt: Timestep in seconds, bounded to ``[0.0, 0.05]``.

    Returns:
        ``(next_positions, next_velocities)`` tuples guaranteed inside ``bounds``.
    """
    if not 0.0 <= dt <= 0.05:
        raise ValueError(f"dt must be in [0.0, 0.05], got {dt}")
    if (
        max_speed <= 0.0
        or max_accel <= 0.0
        or not math.isfinite(max_speed)
        or not math.isfinite(max_accel)
    ):
        raise ValueError("max_speed and max_accel must be positive finite numbers")
    if dt == 0.0:
        clamped = tuple(max(lo, min(hi, q)) for q, (lo, hi) in zip(position, bounds))
        return clamped, tuple(float(v) for v in velocity)

    next_pos: list[float] = []
    next_vel: list[float] = []
    margin = max_accel * (0.05 + dt)

    for q, v, wanted, (lo, hi) in zip(position, velocity, desired, bounds):
        clamped_target = max(lo, min(hi, wanted))
        error = clamped_target - q
        stop_speed = (
            math.sqrt((max_accel * dt) ** 2 + 2.0 * max_accel * abs(error)) - max_accel * dt
        )
        requested_vel = math.copysign(stop_speed, error)
        requested_vel = max(-max_speed, min(max_speed, requested_vel))

        v_next = max(v - max_accel * dt, min(v + max_accel * dt, requested_vel))
        lower_env = -(math.sqrt(margin * margin + 2.0 * max_accel * max(0.0, q - lo)) - margin)
        upper_env = math.sqrt(margin * margin + 2.0 * max_accel * max(0.0, hi - q)) - margin
        v_next = max(lower_env, min(upper_env, v_next))

        q_next = max(lo, min(hi, q + v_next * dt))
        if (q_next <= lo and v_next < 0.0) or (q_next >= hi and v_next > 0.0):
            v_next = 0.0
        next_pos.append(q_next)
        next_vel.append(v_next)

    return tuple(next_pos), tuple(next_vel)

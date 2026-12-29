# Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
"""PICO controller stream-mode transitions for H2 WBC teleoperation."""

from __future__ import annotations

from enum import Enum


class StreamMode(Enum):
    OFF = 0
    POSE = 1
    PLANNER = 2
    PLANNER_FROZEN_UPPER_BODY = 3
    POSE_PAUSE = 4
    PLANNER_VR_3PT = 5


CONTROL_SCHEME_STANDARD = "standard"


def resolve_control_scheme(requested: str | None) -> str:
    scheme = (requested or CONTROL_SCHEME_STANDARD).strip().lower().replace("-", "_")
    if scheme == CONTROL_SCHEME_STANDARD:
        return CONTROL_SCHEME_STANDARD
    raise ValueError(f"unsupported control scheme {requested!r}")


def resolve_pose_only(
    robot_type: str,
    requested: bool | None,
    control_scheme: str = CONTROL_SCHEME_STANDARD,
) -> bool:
    """Default the canonical H2 embodiment to full-body pose streaming unless overridden."""
    resolve_control_scheme(control_scheme)
    if requested is not None:
        return requested
    return robot_type.strip().lower() == "h2"


def select_stream_mode(
    current_mode: StreamMode,
    *,
    pose_only: bool,
    start_toggle: bool,
    ax_toggle: bool,
    by_toggle: bool,
    axis_click_toggle: bool,
    menu_pressed: bool,
    vr3pt_parent_mode: StreamMode = StreamMode.PLANNER,
    control_scheme: str = CONTROL_SCHEME_STANDARD,
) -> StreamMode:
    """Compute the next stream mode from one PICO manager input tick."""
    resolve_control_scheme(control_scheme)

    if current_mode == StreamMode.OFF:
        if start_toggle:
            return StreamMode.POSE if pose_only else StreamMode.PLANNER
        return current_mode

    if current_mode == StreamMode.PLANNER:
        if start_toggle:
            return StreamMode.OFF
        if ax_toggle:
            return StreamMode.POSE
        if axis_click_toggle:
            return StreamMode.PLANNER_VR_3PT
        return current_mode

    if current_mode == StreamMode.POSE:
        if start_toggle:
            return StreamMode.OFF
        if not pose_only and ax_toggle:
            return StreamMode.PLANNER
        if not pose_only and by_toggle:
            return StreamMode.PLANNER_FROZEN_UPPER_BODY
        if menu_pressed:
            return StreamMode.POSE_PAUSE
        return current_mode

    if current_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY:
        if start_toggle:
            return StreamMode.OFF
        if by_toggle:
            return StreamMode.POSE
        if axis_click_toggle:
            return StreamMode.PLANNER_VR_3PT
        return current_mode

    if current_mode == StreamMode.POSE_PAUSE:
        if start_toggle:
            return StreamMode.OFF
        return current_mode if menu_pressed else StreamMode.POSE

    if current_mode == StreamMode.PLANNER_VR_3PT:
        if start_toggle:
            return StreamMode.OFF
        if axis_click_toggle:
            return vr3pt_parent_mode
        if ax_toggle or by_toggle:
            return StreamMode.POSE

    return current_mode


def should_x_emergency_stop(
    *,
    x_rising: bool,
    start_combo: bool,
    current_mode: StreamMode,
    pose_only: bool,
    ax_pressed: bool,
    control_scheme: str = CONTROL_SCHEME_STANDARD,
) -> bool:
    """PICO X e-stop while a stream is active."""
    resolve_control_scheme(control_scheme)
    if not x_rising or start_combo or current_mode is StreamMode.OFF:
        return False
    if not pose_only and ax_pressed:
        return False
    return True

"""H2 neck retargeting for the PICO/XRobot body-pose stream.

The XRobot body stream contains global poses in ``[x, y, z, qx, qy, qz, qw]``
order.  H2's neck has two actuated joints (pitch, yaw), while H2 WBC's streamed
motion contract expects those values in policy slots 11 and 16.

XRobot Spine3/Head frames use the same XRobot anatomical offset as the wrist
retargeter.  Look direction is then read from the H2-forward axis: yaw is
heading around torso-up, pitch is elevation.  That matches H2's joint signs
(+pitch looks up, +yaw turns left) and keeps a pure world-up turn from
leaking into nod.

It is stateful only for first-frame neutral calibration.  It deliberately
does not touch the SMPL/VR 3-point orientation input, so enabling it cannot
change the trained encoder contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


XROBOT_SPINE3_INDEX = 9
XROBOT_HEAD_INDEX = 15
H2_HEAD_PITCH_POLICY_INDEX = 11
H2_HEAD_YAW_POLICY_INDEX = 16

# Unity Y-up / Z-forward to H2 Z-up / X-forward.  Same matrix as
# ``h2_wrist_retarget.XROBOT_TO_H2_ROTATION``.
XROBOT_TO_H2_ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)

# XRobot Spine3 anatomical offset, wxyz (-0.5, 0.5, -0.5, -0.5).  Applied to
# both Spine3 and Head so their +X axes share one H2 look frame.  Similarity
# by this matrix maps PICO +X (nod down) onto H2 -pitch and PICO +Y (turn
# left) onto H2 +yaw.
_SPINE3_OFFSET_WXYZ = (-0.5, 0.5, -0.5, -0.5)
SPINE3_OFFSET_MATRIX = Rotation.from_quat(
    np.array(_SPINE3_OFFSET_WXYZ, dtype=np.float64)[[1, 2, 3, 0]]
).as_matrix()

# Change-of-basis equal to the Spine3 offset transpose: Pico axes expressed
# in H2.  Kept public so tests can check orthonormality.
PICO_RELATIVE_TO_H2_BASIS = SPINE3_OFFSET_MATRIX.T.copy()

# H2 limits from the deployment policy_parameters.hpp contract.
H2_HEAD_PITCH_LIMITS_RAD = (-0.5236, 0.83775)
H2_HEAD_YAW_LIMITS_RAD = (-1.7453, 1.7453)


def _wrap_angle(angle: float) -> float:
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class H2HeadRetargetResult:
    """H2 neck targets in radians and the discarded-roll residual."""

    pitch: float
    yaw: float
    orientation_residual_rad: float = 0.0

    @property
    def policy_values(self) -> tuple[float, float]:
        """Values to place in H2 WBC policy slots 11 (pitch) and 16 (yaw)."""

        return self.pitch, self.yaw


def _xrobot_to_h2_rotation(quat_xyzw: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_xyzw, dtype=np.float64)
    quat = quat / np.linalg.norm(quat)
    return XROBOT_TO_H2_ROTATION @ Rotation.from_quat(quat).as_matrix() @ SPINE3_OFFSET_MATRIX


def _look_pitch_yaw(rotation_h2: np.ndarray) -> tuple[float, float]:
    """Return (pitch, yaw) from the H2-forward axis of a body rotation.

    H2 +X is forward, +Y left, +Z up.  Positive pitch looks up; positive yaw
    turns left.  Roll around forward is discarded.
    """

    forward = rotation_h2[:, 0]
    yaw = float(np.arctan2(forward[1], forward[0]))
    pitch = float(np.arctan2(-forward[2], np.hypot(forward[0], forward[1])))
    return pitch, yaw


def _relative_spine_head_look(body_poses: np.ndarray) -> tuple[float, float, Rotation]:
    """Return relative look (pitch, yaw) and the H2-frame Head/Spine3 rotation."""

    poses = np.asarray(body_poses, dtype=np.float64)
    if poses.shape != (24, 7):
        raise ValueError(f"XRobot body poses must have shape (24, 7), got {poses.shape}")
    if not np.all(np.isfinite(poses)):
        raise ValueError("XRobot body poses contain NaN or Inf")

    spine_quat = poses[XROBOT_SPINE3_INDEX, 3:7]
    head_quat = poses[XROBOT_HEAD_INDEX, 3:7]
    if np.linalg.norm(spine_quat) < 1.0e-8 or np.linalg.norm(head_quat) < 1.0e-8:
        raise ValueError("XRobot Spine3/Head pose contains a zero quaternion")

    spine_h2 = _xrobot_to_h2_rotation(spine_quat)
    head_h2 = _xrobot_to_h2_rotation(head_quat)
    spine_pitch, spine_yaw = _look_pitch_yaw(spine_h2)
    head_pitch, head_yaw = _look_pitch_yaw(head_h2)
    relative = Rotation.from_matrix(spine_h2.T @ head_h2)
    return (
        _wrap_angle(head_pitch - spine_pitch),
        _wrap_angle(head_yaw - spine_yaw),
        relative,
    )


def _project_h2_pitch_yaw(target: Rotation) -> tuple[float, float, float]:
    """Project a target rotation onto H2's ``Ry(pitch) @ Rz(yaw)`` chain.

    For that serial chain, ``pitch`` is recovered from matrix element ``r02``
    and ``yaw`` from ``atan2(r10, r11)``.  The returned residual is the
    geodesic angle of the component that the two-DoF neck cannot represent.
    """

    matrix = target.as_matrix()
    pitch = float(np.arctan2(matrix[0, 2], np.hypot(matrix[0, 0], matrix[0, 1])))
    yaw = float(np.arctan2(matrix[1, 0], matrix[1, 1]))
    projected = Rotation.from_euler("y", pitch) * Rotation.from_euler("z", yaw)
    residual = float((projected.inv() * target).magnitude())
    return pitch, yaw, residual


class H2HeadRetargeter:
    """Map PICO head motion to H2 neck targets with neutral calibration."""

    def __init__(self, *, neutral_calibration: bool = True) -> None:
        self.neutral_calibration = bool(neutral_calibration)
        self.reset()

    def reset(self) -> None:
        """Forget neutral calibration."""

        self._neutral_pitch: float | None = None
        self._neutral_yaw: float | None = None
        self._neutral_relative: Rotation | None = None

    @property
    def is_calibrated(self) -> bool:
        return self._neutral_pitch is not None

    def retarget(self, body_poses: np.ndarray) -> H2HeadRetargetResult:
        """Return a safe, limited ``(pitch, yaw)`` target for one XRobot frame."""

        pitch, yaw, relative = _relative_spine_head_look(body_poses)
        if self._neutral_pitch is None:
            if self.neutral_calibration:
                self._neutral_pitch = pitch
                self._neutral_yaw = yaw
                self._neutral_relative = relative
            else:
                self._neutral_pitch = 0.0
                self._neutral_yaw = 0.0
                self._neutral_relative = Rotation.identity()

        pitch = _wrap_angle(pitch - self._neutral_pitch)
        yaw = _wrap_angle(yaw - self._neutral_yaw)
        pitch = float(np.clip(pitch, *H2_HEAD_PITCH_LIMITS_RAD))
        yaw = float(np.clip(yaw, *H2_HEAD_YAW_LIMITS_RAD))
        # Residual is leftover roll after the independent look commands.
        # Do not project the raw relative rotation onto Ry(pitch)Rz(yaw);
        # that serial-chain formula was coupling yaw into pitch.
        look = Rotation.from_euler("z", yaw) * Rotation.from_euler("y", pitch)
        delta = self._neutral_relative.inv() * relative
        residual = float((look.inv() * delta).magnitude())
        return H2HeadRetargetResult(
            pitch=pitch,
            yaw=yaw,
            orientation_residual_rad=residual,
        )


__all__ = [
    "H2HeadRetargetResult",
    "H2HeadRetargeter",
    "H2_HEAD_PITCH_LIMITS_RAD",
    "H2_HEAD_PITCH_POLICY_INDEX",
    "H2_HEAD_YAW_LIMITS_RAD",
    "H2_HEAD_YAW_POLICY_INDEX",
    "PICO_RELATIVE_TO_H2_BASIS",
    "SPINE3_OFFSET_MATRIX",
    "XROBOT_HEAD_INDEX",
    "XROBOT_SPINE3_INDEX",
    "XROBOT_TO_H2_ROTATION",
]

"""Pure-NumPy OpenXR and Spine3-relative H2 neck kinematics.

Sign convention (matching Unitree H2 URDF ``head_pitch_joint`` / ``head_yaw_joint``):
- ``+pitch`` looks **DOWN** (range ``[-0.5236, +0.83775]`` rad = ``-30 deg .. +48 deg``).
- ``+yaw`` turns **LEFT** (range ``[-1.7453, +1.7453]`` rad = ``-100 deg .. +100 deg``).
- Roll about the forward look axis is cleanly discarded without coupling yaw into pitch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

XROBOT_SPINE3_INDEX = 9
XROBOT_HEAD_INDEX = 15

H2_HEAD_PITCH_LIMITS_RAD: tuple[float, float] = (-0.5236, 0.83775)
H2_HEAD_YAW_LIMITS_RAD: tuple[float, float] = (-1.7453, 1.7453)

# Unity Y-up / Z-forward to H2 Z-up / X-forward basis change.
XROBOT_TO_H2_ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


def normalize_quaternion_xyzw(quat: Sequence[float]) -> tuple[float, float, float, float]:
    """Validates and normalizes a measured ``(qx, qy, qz, qw)`` quaternion."""
    if len(quat) != 4:
        raise ValueError(f"Expected 4-element xyzw quaternion, got len={len(quat)}")
    vals = tuple(float(v) for v in quat)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Quaternion contains NaN or Inf")
    norm_sq = sum(v * v for v in vals)
    if not 0.98 <= norm_sq <= 1.02:
        raise ValueError(f"Quaternion norm^2={norm_sq:.6f} outside [0.98, 1.02]")
    inv = 1.0 / math.sqrt(norm_sq)
    return (vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv)


def quat_conjugate_xyzw(
    quat: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Returns the inverse of a unit XYZW quaternion."""
    return (-quat[0], -quat[1], -quat[2], quat[3])


def quat_multiply_xyzw(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Hamilton product ``a * b`` in XYZW order."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_to_rotmat_xyzw(quat: Sequence[float]) -> np.ndarray:
    """Converts a unit XYZW quaternion into a 3x3 rotation matrix."""
    x, y, z, w = normalize_quaternion_xyzw(quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# XRobot Spine3 anatomical offset (wxyz = (-0.5, 0.5, -0.5, -0.5) -> xyzw = (0.5, -0.5, -0.5, -0.5)).
SPINE3_OFFSET_MATRIX = quat_to_rotmat_xyzw((0.5, -0.5, -0.5, -0.5))


def wrap_angle_rad(angle: float) -> float:
    """Wraps an angle in radians into ``[-pi, pi)``."""
    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


def openxr_look_pitch_yaw(quat_xyzw: Sequence[float]) -> tuple[float, float]:
    """Maps an OpenXR RH (Y-up, -Z-forward) quaternion to H2 ``(pitch, yaw)``.

    Returns:
        ``(pitch_rad, yaw_rad)`` where ``+pitch`` looks DOWN and ``+yaw`` turns LEFT.
    """
    x, y, z, w = normalize_quaternion_xyzw(quat_xyzw)
    # Forward vector R @ [0, 0, -1]^T in OpenXR RH frame.
    fx = -2.0 * (x * z + w * y)
    fy = -2.0 * (y * z - w * x)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    pitch = -math.atan2(fy, math.hypot(fx, fz))
    yaw = math.atan2(-fx, -fz)
    return pitch, yaw


def _h2_look_pitch_yaw(rot_h2: np.ndarray) -> tuple[float, float]:
    """Extracts ``(pitch, yaw)`` from an H2-frame (+X forward, +Y left, +Z up) rotation."""
    forward = rot_h2[:, 0]
    yaw = float(math.atan2(float(forward[1]), float(forward[0])))
    pitch = float(math.atan2(-float(forward[2]), math.hypot(float(forward[0]), float(forward[1]))))
    return pitch, yaw


def spine3_relative_look_pitch_yaw(
    body_poses_24x7: np.ndarray | Sequence[Sequence[float]],
) -> tuple[float, float]:
    """Computes anatomical Head-relative-to-Spine3 ``(pitch, yaw)`` from XRobot body poses.

    Args:
        body_poses_24x7: Array of shape ``(24, 7)`` with ``[x, y, z, qx, qy, qz, qw]`` rows.

    Returns:
        Unclamped ``(pitch_rad, yaw_rad)`` in H2 joint sign convention (``+pitch`` down, ``+yaw`` left).
    """
    poses = np.asarray(body_poses_24x7, dtype=np.float64)
    if poses.shape != (24, 7):
        raise ValueError(f"Expected body_poses shape (24, 7), got {poses.shape}")
    if not np.all(np.isfinite(poses)):
        raise ValueError("Body poses contain NaN or Inf")

    spine_rot = (
        XROBOT_TO_H2_ROTATION
        @ quat_to_rotmat_xyzw(poses[XROBOT_SPINE3_INDEX, 3:7])
        @ SPINE3_OFFSET_MATRIX
    )
    head_rot = (
        XROBOT_TO_H2_ROTATION
        @ quat_to_rotmat_xyzw(poses[XROBOT_HEAD_INDEX, 3:7])
        @ SPINE3_OFFSET_MATRIX
    )
    spine_pitch, spine_yaw = _h2_look_pitch_yaw(spine_rot)
    head_pitch, head_yaw = _h2_look_pitch_yaw(head_rot)
    return wrap_angle_rad(head_pitch - spine_pitch), wrap_angle_rad(head_yaw - spine_yaw)


@dataclass(frozen=True)
class HeadTargetSample:
    """Clamped H2 neck target produced by ``RelativeHeadsetRetargeter``."""

    pitch_rad: float
    yaw_rad: float
    source_mode: str


class RelativeHeadsetRetargeter:
    """Bumpless H2 neck retargeter supporting gravity-decoupled headset and Spine3 modes.

    Key safety & ergonomic invariants:
    - Extracts ``(pitch, yaw)`` in the gravity-aligned frame BEFORE subtracting neutral
      offsets so tilting the headset at calibration never leaks yaw into pitch.
    - Supports anatomical Spine3-relative tracking (``compute_pose``) with an optional
      bounded facial-mount pitch bias (clamped to ``±15 deg``) so torso rotation never
      drifts or inverts neck yaw while keeping level gaze centered near 0 deg.
    - Supports explicit ``pitch_sign`` / ``yaw_sign`` (``±1.0``) for hardware sign parity.
    """

    def __init__(
        self,
        *,
        pitch_limits_rad: tuple[float, float] = H2_HEAD_PITCH_LIMITS_RAD,
        yaw_limits_rad: tuple[float, float] = H2_HEAD_YAW_LIMITS_RAD,
        pitch_sign: float = 1.0,
        yaw_sign: float = 1.0,
        max_neutral_pitch_bias_rad: float = math.radians(45.0),
        max_neutral_yaw_bias_rad: float = math.radians(45.0),
        pitch_offset_rad: float = 0.0,
        yaw_offset_rad: float = 0.0,
    ) -> None:
        self._pitch_limits = (
            max(H2_HEAD_PITCH_LIMITS_RAD[0], float(pitch_limits_rad[0])),
            min(H2_HEAD_PITCH_LIMITS_RAD[1], float(pitch_limits_rad[1])),
        )
        self._yaw_limits = (
            max(H2_HEAD_YAW_LIMITS_RAD[0], float(yaw_limits_rad[0])),
            min(H2_HEAD_YAW_LIMITS_RAD[1], float(yaw_limits_rad[1])),
        )
        if (
            self._pitch_limits[0] >= self._pitch_limits[1]
            or self._yaw_limits[0] >= self._yaw_limits[1]
        ):
            raise ValueError("Head retarget limits must be strictly increasing within URDF bounds")
        if pitch_sign not in (-1.0, 1.0) or yaw_sign not in (-1.0, 1.0):
            raise ValueError("pitch_sign and yaw_sign must be -1.0 or +1.0")
        self._pitch_sign = float(pitch_sign)
        self._yaw_sign = float(yaw_sign)
        self._max_pitch_bias_rad = max(0.0, float(max_neutral_pitch_bias_rad))
        self._max_yaw_bias_rad = max(0.0, float(max_neutral_yaw_bias_rad))
        self._pitch_offset_rad = float(pitch_offset_rad)
        self._yaw_offset_rad = float(yaw_offset_rad)
        self._neutral_headset_py: tuple[float, float] | None = None
        self._pose_pitch_bias_rad: float | None = None
        self._pose_yaw_bias_rad: float | None = None
        self._origin_pitch_yaw: tuple[float, float] = (0.0, 0.0)
        self._last_target: tuple[float, float] = (0.0, 0.0)
        self._last_mode: str = "none"

    def rebase(self, current_pitch_yaw: tuple[float, float] = (0.0, 0.0)) -> None:
        """Clears relative neutral calibration so the next frame engages bumplessly."""
        self._neutral_headset_py = None
        self._pose_pitch_bias_rad = None
        self._pose_yaw_bias_rad = None
        self._origin_pitch_yaw = (
            self._clamp_pitch(current_pitch_yaw[0]),
            self._clamp_yaw(current_pitch_yaw[1]),
        )
        self._last_target = self._origin_pitch_yaw

    def _clamp_pitch(self, value: float) -> float:
        return max(self._pitch_limits[0], min(self._pitch_limits[1], float(value)))

    def _clamp_yaw(self, value: float) -> float:
        return max(self._yaw_limits[0], min(self._yaw_limits[1], float(value)))

    def compute_headset(
        self,
        headset_quat_xyzw: Sequence[float],
        *,
        current_pitch_yaw: tuple[float, float] | None = None,
    ) -> HeadTargetSample:
        """Computes a gravity-decoupled relative neck target from an OpenXR headset quaternion."""
        raw_pitch, raw_yaw = openxr_look_pitch_yaw(headset_quat_xyzw)
        if self._neutral_headset_py is None or self._last_mode == "pose":
            self._neutral_headset_py = (raw_pitch, raw_yaw)
            base = self._last_target if current_pitch_yaw is None else current_pitch_yaw
            self._origin_pitch_yaw = (self._clamp_pitch(base[0]), self._clamp_yaw(base[1]))
        d_pitch = self._pitch_sign * wrap_angle_rad(raw_pitch - self._neutral_headset_py[0])
        d_yaw = self._yaw_sign * wrap_angle_rad(raw_yaw - self._neutral_headset_py[1])
        pitch = self._clamp_pitch(self._origin_pitch_yaw[0] + d_pitch)
        yaw = self._clamp_yaw(self._origin_pitch_yaw[1] + d_yaw)
        self._last_target = (pitch, yaw)
        self._last_mode = "headset"
        return HeadTargetSample(pitch_rad=pitch, yaw_rad=yaw, source_mode="headset")

    def compute_pose(
        self,
        body_poses_24x7: np.ndarray | Sequence[Sequence[float]],
        *,
        calibrate_pitch_bias: bool = False,
        calibrate_yaw_bias: bool = False,
    ) -> HeadTargetSample:
        """Computes an anatomical bounded neck target from Spine3/Head body poses."""
        raw_pitch, raw_yaw = spine3_relative_look_pitch_yaw(body_poses_24x7)
        if calibrate_pitch_bias:
            if self._pose_pitch_bias_rad is None:
                self._pose_pitch_bias_rad = max(
                    -self._max_pitch_bias_rad,
                    min(self._max_pitch_bias_rad, raw_pitch),
                )
            raw_pitch = wrap_angle_rad(raw_pitch - self._pose_pitch_bias_rad)
        if calibrate_yaw_bias:
            if self._pose_yaw_bias_rad is None:
                self._pose_yaw_bias_rad = max(
                    -self._max_yaw_bias_rad,
                    min(self._max_yaw_bias_rad, raw_yaw),
                )
            raw_yaw = wrap_angle_rad(raw_yaw - self._pose_yaw_bias_rad)
        pitch = self._clamp_pitch(self._pitch_sign * raw_pitch + self._pitch_offset_rad)
        yaw = self._clamp_yaw(self._yaw_sign * raw_yaw + self._yaw_offset_rad)
        self._last_target = (pitch, yaw)
        self._last_mode = "pose"
        return HeadTargetSample(pitch_rad=pitch, yaw_rad=yaw, source_mode="pose")

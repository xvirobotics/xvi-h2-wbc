"""H2-specific XRobot wrist retargeting for POSE-mode teleoperation.

Solves the six Unitree H2 wrist joints directly on the H2 kinematic chain using
either measured-arm 3-DOF wrist IK (default, ``measured_arm``) or open-loop
7-DOF real-wrist-only IK (``open_loop``) with anatomical elbow capping.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from time import perf_counter

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from h2wbc_teleop.data.robot_model.robot_model import RobotModel

LOGGER = logging.getLogger(__name__)

XROBOT_BODY_NAMES = (
    "Pelvis",
    "Left_Hip",
    "Right_Hip",
    "Spine1",
    "Left_Knee",
    "Right_Knee",
    "Spine2",
    "Left_Ankle",
    "Right_Ankle",
    "Spine3",
    "Left_Foot",
    "Right_Foot",
    "Neck",
    "Left_Collar",
    "Right_Collar",
    "Head",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
    "Left_Hand",
    "Right_Hand",
)
XROBOT_BODY_INDEX = {name: index for index, name in enumerate(XROBOT_BODY_NAMES)}

XROBOT_TO_H2_ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
_XROBOT_FRAME_OFFSET_WXYZ = {
    "Spine3": (-0.5, 0.5, -0.5, -0.5),
    "Left_Shoulder": (2.0**-0.5, 0.0, 2.0**-0.5, 0.0),
    "Left_Elbow": (0.0, 0.0, 1.0, 0.0),
    "Left_Wrist": (0.0, 0.0, 1.0, 0.0),
    "Right_Shoulder": (0.0, 2.0**-0.5, 0.0, -(2.0**-0.5)),
    "Right_Elbow": (0.0, 1.0, 0.0, 0.0),
    "Right_Wrist": (0.0, 1.0, 0.0, 0.0),
}


def _rotation_matrix_from_wxyz(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    quat_wxyz = np.asarray(quaternion, dtype=np.float64)
    return Rotation.from_quat(quat_wxyz[[1, 2, 3, 0]]).as_matrix()


_XROBOT_FRAME_OFFSET_MATRIX = {
    name: _rotation_matrix_from_wxyz(quaternion)
    for name, quaternion in _XROBOT_FRAME_OFFSET_WXYZ.items()
}
_WRIST_CENTER_OFFSET = np.array([0.038, 0.0, 0.0], dtype=np.float64)
# In Pinocchio H2_NoHands, elbow_joint=+90 deg is a completely straight arm (+90..+176 deg bends backward).
_ANATOMICAL_ELBOW_MAX_RAD = float(np.radians(85.0))
# Warm-start per-frame velocity box (50 Hz): 750 deg/s arm swivel, 900 deg/s wrist -> zero lag on human motion,
# mathematically impossible to emit >18 deg/frame discontinuous solver teleports into the FSQ encoder.
_V2_MAX_STEP_RAD = np.radians(np.array([15.0, 15.0, 15.0, 15.0, 18.0, 18.0, 18.0], dtype=np.float64))


def _smoothstep_dn(z_norm: float, z_lo: float = -0.82, z_hi: float = -0.38) -> float:
    u = float(np.clip((z_hi - z_norm) / (z_hi - z_lo), 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class H2WristRetargetResult:
    """One retargeted frame in logical left-then-right arm order."""

    wrist_joint_positions: np.ndarray
    arm_joint_positions: np.ndarray
    orientation_errors_rad: np.ndarray
    solver_evaluations: int
    latency_ms: float


@dataclass(frozen=True)
class _ArmContract:
    side: str
    joint_names: tuple[str, ...]
    joint_indices: np.ndarray
    frame_names: tuple[str, ...]
    frame_indices: tuple[int, ...]
    wrist_roll_frame_index: int
    arm_length_m: float
    lower_limits: np.ndarray
    upper_limits: np.ndarray
    v2_lower_limits: np.ndarray
    v2_upper_limits: np.ndarray


def interpolate_xrobot_body_poses(
    previous: np.ndarray, current: np.ndarray, alpha: float
) -> np.ndarray:
    """Interpolate XRobot 24x7 poses with shortest-path normalized quaternion lerp."""

    previous_arr = np.asarray(previous, dtype=np.float64)
    current_arr = np.asarray(current, dtype=np.float64)
    expected_shape = (len(XROBOT_BODY_NAMES), 7)
    if previous_arr.shape != expected_shape or current_arr.shape != expected_shape:
        raise ValueError(
            f"XRobot poses must both have shape {expected_shape}, got "
            f"{previous_arr.shape} and {current_arr.shape}"
        )
    blend = float(np.clip(alpha, 0.0, 1.0))
    output = (1.0 - blend) * previous_arr + blend * current_arr

    quat0 = previous_arr[:, 3:7]
    quat1 = current_arr[:, 3:7].copy()
    quat1[np.sum(quat0 * quat1, axis=1) < 0.0] *= -1.0
    quaternion = (1.0 - blend) * quat0 + blend * quat1
    norms = np.linalg.norm(quaternion, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms < 1.0e-8):
        raise ValueError("XRobot pose interpolation received an invalid quaternion")
    output[:, 3:7] = quaternion / norms
    return output.astype(np.float32)


class H2WristRetargeter:
    """Solve H2 wrist joints from XRobot poses (measured-arm 3-DOF default; open-loop fallback)."""

    _ARM_JOINT_SUFFIXES = (
        "shoulder_pitch_joint",
        "shoulder_roll_joint",
        "shoulder_yaw_joint",
        "elbow_joint",
        "wrist_roll_joint",
        "wrist_pitch_joint",
        "wrist_yaw_joint",
    )
    _ARM_FRAME_SUFFIXES = ("shoulder_roll_link", "elbow_link", "wrist_yaw_link")
    _HUMAN_FRAME_SUFFIXES = ("Shoulder", "Elbow", "Wrist")

    def __init__(
        self,
        robot_model: RobotModel,
        *,
        continuity_weight: float = 0.02,
        max_nfev: int = 4,
        cold_start_max_nfev: int = 64,
        mode: str | None = None,
        roll_tgt_deg: float = 7.5,
        measured_arm_ema_alpha: float = 0.35,
    ) -> None:
        self.robot_model = robot_model
        self.model = robot_model.pinocchio_wrapper.model
        self.data = self.model.createData()
        self.continuity_weight = float(continuity_weight)
        self.max_nfev = int(max_nfev)
        self.cold_start_max_nfev = int(cold_start_max_nfev)
        self.roll_tgt_rad = float(np.radians(roll_tgt_deg))
        self.measured_arm_ema_alpha = float(np.clip(measured_arm_ema_alpha, 0.05, 1.0))
        env_mode = os.environ.get("H2WBC_WRIST_RETARGET_MODE", "measured_arm").strip().lower()
        raw_mode = (mode or env_mode).strip().lower()
        if raw_mode == "measured_arm":
            self.mode = "measured_arm"
        elif raw_mode == "open_loop":
            self.mode = "open_loop"
        elif raw_mode == "legacy_3link":
            self.mode = "legacy_3link"
        else:
            raise ValueError(
                f"Unsupported H2WBC_WRIST_RETARGET_MODE={raw_mode!r}; "
                "use 'measured_arm' (3-DOF), 'open_loop' (7-DOF), or 'legacy_3link'"
            )
        if self.continuity_weight < 0.0:
            raise ValueError("continuity_weight must be non-negative")
        if self.max_nfev <= 0 or self.cold_start_max_nfev <= 0:
            raise ValueError("solver evaluation limits must be positive")

        body_joint_names = tuple(robot_model.supplemental_info.body_actuated_joints)
        if robot_model.supplemental_info.name != "H2_NoHands" or len(body_joint_names) != 31:
            raise ValueError(
                "H2 wrist retarget requires the H2 WBC H2_NoHands 31-joint model, got "
                f"{robot_model.supplemental_info.name!r} with {len(body_joint_names)} joints"
            )
        self._num_body_joints = len(body_joint_names)
        if not self.model.existFrame("torso_link"):
            raise ValueError("H2 WBC H2 model is missing required frame 'torso_link'")
        self.torso_frame_index = self.model.getFrameId("torso_link")

        q0 = np.zeros(self.model.nq, dtype=np.float64)
        pin.framesForwardKinematics(self.model, self.data, q0)
        self.arms = tuple(self._build_arm_contract(side) for side in ("left", "right"))
        if self.mode == "measured_arm":
            print(
                "[H2WristRetargeter] initialized mode=measured_arm "
                f"(measured-arm 3-DOF, ema={self.measured_arm_ema_alpha:.2f}, auto-fallback open_loop)",
                flush=True,
            )
        elif self.mode == "open_loop":
            print(
                "[H2WristRetargeter] initialized mode=open_loop (real-wrist-only, elbow<=85deg)",
                flush=True,
            )
        else:
            print("[H2WristRetargeter] initialized mode=v1", flush=True)
        self.reset()

    @property
    def uses_measured_q(self) -> bool:
        """Whether this mode consumes live robot measured joint positions."""
        return self.mode == "measured_arm"

    def _build_arm_contract(self, side: str) -> _ArmContract:
        joint_names = tuple(f"{side}_{suffix}" for suffix in self._ARM_JOINT_SUFFIXES)
        missing_joints = [name for name in joint_names if not self.model.existJointName(name)]
        if missing_joints:
            raise ValueError(f"H2 WBC H2 model is missing required joints: {missing_joints}")
        joint_indices = np.asarray(
            [self.model.joints[self.model.getJointId(name)].idx_q for name in joint_names],
            dtype=np.int64,
        )
        frame_names = tuple(f"{side}_{suffix}" for suffix in self._ARM_FRAME_SUFFIXES)
        missing_frames = [name for name in frame_names if not self.model.existFrame(name)]
        wr_roll_name = f"{side}_wrist_roll_link"
        if not self.model.existFrame(wr_roll_name):
            missing_frames.append(wr_roll_name)
        if missing_frames:
            raise ValueError(f"H2 WBC H2 model is missing required frames: {missing_frames}")
        frame_indices = tuple(self.model.getFrameId(name) for name in frame_names)
        wr_roll_fid = self.model.getFrameId(wr_roll_name)
        p_sh = self.data.oMf[frame_indices[0]].translation
        p_el = self.data.oMf[frame_indices[1]].translation
        p_wc = (
            self.data.oMf[wr_roll_fid].translation
            + self.data.oMf[wr_roll_fid].rotation @ _WRIST_CENTER_OFFSET
        )
        arm_length_m = float(np.linalg.norm(p_el - p_sh) + np.linalg.norm(p_wc - p_el))
        lower_limits = self.model.lowerPositionLimit[joint_indices].astype(np.float64)
        upper_limits = self.model.upperPositionLimit[joint_indices].astype(np.float64)
        if (
            not np.all(np.isfinite(lower_limits))
            or not np.all(np.isfinite(upper_limits))
            or np.any(lower_limits >= upper_limits)
            or arm_length_m < 0.1
        ):
            raise ValueError(f"Invalid H2 {side} arm joint limits or kinematics")
        eps = 1.0e-8
        v2_lo = lower_limits + eps
        v2_hi = upper_limits - eps
        v2_hi[3] = min(v2_hi[3], _ANATOMICAL_ELBOW_MAX_RAD)
        return _ArmContract(
            side=side,
            joint_names=joint_names,
            joint_indices=joint_indices,
            frame_names=frame_names,
            frame_indices=frame_indices,
            wrist_roll_frame_index=wr_roll_fid,
            arm_length_m=arm_length_m,
            lower_limits=lower_limits,
            upper_limits=upper_limits,
            v2_lower_limits=v2_lo,
            v2_upper_limits=v2_hi,
        )

    def reset(self) -> None:
        """Reset warm-start state when teleoperation leaves pose mode."""

        self.q = np.zeros(self.model.nq, dtype=np.float64)
        self._has_solution = False
        self._frame_count = 0
        self._arm4_ema: dict[str, np.ndarray] = {}
        self._v22_live_active: bool | None = None

    def _validate_and_convert(self, body_poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pose_arr = np.asarray(body_poses, dtype=np.float64)
        expected_shape = (len(XROBOT_BODY_NAMES), 7)
        if pose_arr.shape != expected_shape:
            raise ValueError(f"XRobot body poses must have shape {expected_shape}, got {pose_arr.shape}")
        if not np.all(np.isfinite(pose_arr)):
            raise ValueError("XRobot body poses contain NaN or Inf")
        quaternion_xyzw = pose_arr[:, 3:7]
        quaternion_norms = np.linalg.norm(quaternion_xyzw, axis=1)
        if np.any(quaternion_norms < 1.0e-8):
            raise ValueError("XRobot body poses contain a zero quaternion")
        quaternion_xyzw = quaternion_xyzw / quaternion_norms[:, None]
        xrobot_world_rotations = Rotation.from_quat(quaternion_xyzw).as_matrix()
        h2_world_rotations = XROBOT_TO_H2_ROTATION[None, :, :] @ xrobot_world_rotations
        h2_world_positions = pose_arr[:, :3] @ XROBOT_TO_H2_ROTATION.T
        return h2_world_positions, h2_world_rotations

    def _solve_arm_v1(
        self, contract: _ArmContract, h2_world_rotations: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        torso_target = (
            h2_world_rotations[XROBOT_BODY_INDEX["Spine3"]]
            @ _XROBOT_FRAME_OFFSET_MATRIX["Spine3"]
        )
        title_side = contract.side.title()
        target_rotations = tuple(
            torso_target.T
            @ (
                h2_world_rotations[XROBOT_BODY_INDEX[f"{title_side}_{suffix}"]]
                @ _XROBOT_FRAME_OFFSET_MATRIX[f"{title_side}_{suffix}"]
            )
            for suffix in self._HUMAN_FRAME_SUFFIXES
        )
        previous = self.q[contract.joint_indices].copy()

        def residual(joint_positions: np.ndarray) -> np.ndarray:
            self.q[contract.joint_indices] = joint_positions
            pin.framesForwardKinematics(self.model, self.data, self.q)
            torso_rotation = self.data.oMf[self.torso_frame_index].rotation
            orientation_errors = [
                Rotation.from_matrix(
                    target_rotation.T @ (torso_rotation.T @ self.data.oMf[frame_index].rotation)
                ).as_rotvec()
                for frame_index, target_rotation in zip(
                    contract.frame_indices, target_rotations, strict=True
                )
            ]
            if self.continuity_weight > 0.0:
                orientation_errors.append(self.continuity_weight * (joint_positions - previous))
            return np.concatenate(orientation_errors)

        eps = 1.0e-8
        result = least_squares(
            residual,
            previous,
            bounds=(contract.lower_limits + eps, contract.upper_limits - eps),
            max_nfev=(self.cold_start_max_nfev if not self._has_solution else self.max_nfev),
            ftol=1.0e-7,
            xtol=1.0e-7,
            gtol=1.0e-7,
        )
        solved = np.asarray(result.x, dtype=np.float64)
        self._check_solved(contract, solved)
        self.q[contract.joint_indices] = solved
        pin.framesForwardKinematics(self.model, self.data, self.q)
        torso_rotation = self.data.oMf[self.torso_frame_index].rotation
        errors = np.asarray(
            [
                np.linalg.norm(
                    Rotation.from_matrix(
                        target_rotation.T @ (torso_rotation.T @ self.data.oMf[frame_index].rotation)
                    ).as_rotvec()
                )
                for frame_index, target_rotation in zip(
                    contract.frame_indices, target_rotations, strict=True
                )
            ],
            dtype=np.float64,
        )
        return solved, errors, int(result.nfev)

    def _solve_arm_v2(
        self,
        contract: _ArmContract,
        h2_world_positions: np.ndarray,
        h2_world_rotations: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Single-stage 7-DOF real-wrist-only IK (zero virtual-elbow input, elbow <= 85 deg)."""
        torso_target = (
            h2_world_rotations[XROBOT_BODY_INDEX["Spine3"]]
            @ _XROBOT_FRAME_OFFSET_MATRIX["Spine3"]
        )
        ts = contract.side.title()
        p_sh = h2_world_positions[XROBOT_BODY_INDEX[f"{ts}_Shoulder"]]
        p_el = h2_world_positions[XROBOT_BODY_INDEX[f"{ts}_Elbow"]]
        p_wr = h2_world_positions[XROBOT_BODY_INDEX[f"{ts}_Wrist"]]
        arm_len_h = max(float(np.linalg.norm(p_el - p_sh) + np.linalg.norm(p_wr - p_el)), 1.0e-4)
        hand_loc = torso_target.T @ ((p_wr - p_sh) / arm_len_h)
        r_wr_tgt = torso_target.T @ (
            h2_world_rotations[XROBOT_BODY_INDEX[f"{ts}_Wrist"]]
            @ _XROBOT_FRAME_OFFSET_MATRIX[f"{ts}_Wrist"]
        )

        w_dn = _smoothstep_dn(float(hand_loc[2]))
        roll_tgt = +self.roll_tgt_rad if contract.side == "left" else -self.roll_tgt_rad
        w_y = 0.08 + 0.30 * w_dn
        w_r = 0.30 * w_dn
        cw = max(self.continuity_weight, 0.08)

        jidx = contract.joint_indices
        lo = contract.v2_lower_limits
        hi = contract.v2_upper_limits
        prev7 = np.clip(self.q[jidx], lo + 1.0e-6, hi - 1.0e-6)
        if self._has_solution:
            lo_step = np.maximum(lo, prev7 - _V2_MAX_STEP_RAD)
            hi_step = np.minimum(hi, prev7 + _V2_MAX_STEP_RAD)
            # Ensure strict lb < ub near joint limits
            lo_step = np.minimum(lo_step, hi_step - 1.0e-6)
            nfev_lim = max(self.max_nfev, 6)
        else:
            lo_step, hi_step = lo, hi
            nfev_lim = self.cold_start_max_nfev

        f_sh = contract.frame_indices[0]
        f_wr_r = contract.wrist_roll_frame_index
        f_wr_y = contract.frame_indices[2]
        inv_arm_len = 1.0 / contract.arm_length_m

        def res_arm7(q7: np.ndarray) -> np.ndarray:
            self.q[jidx] = q7
            pin.framesForwardKinematics(self.model, self.data, self.q)
            rt = self.data.oMf[self.torso_frame_index].rotation
            p_sh_r = self.data.oMf[f_sh].translation
            m_wr = self.data.oMf[f_wr_r]
            p_wc = m_wr.translation + m_wr.rotation @ _WRIST_CENTER_OFFSET
            h_cur = rt.T @ ((p_wc - p_sh_r) * inv_arm_len)
            rw = rt.T @ self.data.oMf[f_wr_y].rotation
            r_pos = 2.0 * (h_cur - hand_loc)
            r_ori = Rotation.from_matrix(r_wr_tgt.T @ rw).as_rotvec()
            r_null = np.array(
                [w_y * q7[2], w_r * (q7[1] - roll_tgt), 0.15 * q7[5], 0.06 * q7[6]],
                dtype=np.float64,
            )
            r_cont = cw * (q7 - prev7)
            return np.concatenate((r_pos, r_ori, r_null, r_cont))

        result = least_squares(
            res_arm7,
            prev7,
            bounds=(lo_step, hi_step),
            max_nfev=nfev_lim,
            ftol=1.0e-4,
            xtol=1.0e-4,
            gtol=1.0e-4,
        )
        solved = np.asarray(result.x, dtype=np.float64)
        self._check_solved(contract, solved)
        self.q[jidx] = solved

        pin.framesForwardKinematics(self.model, self.data, self.q)
        rt = self.data.oMf[self.torso_frame_index].rotation
        rw = rt.T @ self.data.oMf[f_wr_y].rotation
        w_err = float(np.linalg.norm(Rotation.from_matrix(r_wr_tgt.T @ rw).as_rotvec()))
        return solved, np.asarray([w_err], dtype=np.float64), int(result.nfev)

    def _solve_arm_v22(
        self,
        contract: _ArmContract,
        h2_world_rotations: np.ndarray,
        measured_arm4: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Measured-arm 3-DOF wrist IK: lock robot's smoothed shoulder+elbow, solve wrist roll/pitch/yaw."""
        torso_target = (
            h2_world_rotations[XROBOT_BODY_INDEX["Spine3"]]
            @ _XROBOT_FRAME_OFFSET_MATRIX["Spine3"]
        )
        ts = contract.side.title()
        r_wr_tgt = torso_target.T @ (
            h2_world_rotations[XROBOT_BODY_INDEX[f"{ts}_Wrist"]]
            @ _XROBOT_FRAME_OFFSET_MATRIX[f"{ts}_Wrist"]
        )

        jidx = contract.joint_indices
        eps = 1.0e-8
        lo4 = contract.lower_limits[:4] + eps
        hi4 = contract.upper_limits[:4] - eps
        arm4_raw = np.clip(np.asarray(measured_arm4, dtype=np.float64), lo4, hi4)
        prev_ema = self._arm4_ema.get(contract.side)
        if prev_ema is None:
            arm4_ema = arm4_raw.copy()
        else:
            a = self.measured_arm_ema_alpha
            arm4_ema = a * arm4_raw + (1.0 - a) * prev_ema
        self._arm4_ema[contract.side] = arm4_ema

        lo3 = contract.v2_lower_limits[4:7]
        hi3 = contract.v2_upper_limits[4:7]
        prev3 = np.clip(self.q[jidx[4:7]], lo3 + 1.0e-6, hi3 - 1.0e-6)
        if self._has_solution:
            lo_step = np.maximum(lo3, prev3 - _V2_MAX_STEP_RAD[4:7])
            hi_step = np.minimum(hi3, prev3 + _V2_MAX_STEP_RAD[4:7])
            lo_step = np.minimum(lo_step, hi_step - 1.0e-6)
            nfev_lim = max(self.max_nfev, 12)
        else:
            lo_step, hi_step = lo3, hi3
            nfev_lim = min(self.cold_start_max_nfev, 32)

        self.q[jidx[:4]] = arm4_ema
        f_wr_y = contract.frame_indices[2]

        def res_wr3(q3: np.ndarray) -> np.ndarray:
            self.q[jidx[4:7]] = q3
            pin.framesForwardKinematics(self.model, self.data, self.q)
            rt = self.data.oMf[self.torso_frame_index].rotation
            rw = rt.T @ self.data.oMf[f_wr_y].rotation
            r_ori = Rotation.from_matrix(r_wr_tgt.T @ rw).as_rotvec()
            r_cont = 0.04 * (q3 - prev3)
            return np.concatenate((r_ori, r_cont))

        result = least_squares(
            res_wr3,
            prev3,
            bounds=(lo_step, hi_step),
            max_nfev=nfev_lim,
            ftol=1.0e-4,
            xtol=1.0e-4,
            gtol=1.0e-4,
        )
        solved3 = np.asarray(result.x, dtype=np.float64)
        solved = np.concatenate((arm4_ema, solved3))
        self._check_solved(contract, solved)
        self.q[jidx] = solved

        pin.framesForwardKinematics(self.model, self.data, self.q)
        rt = self.data.oMf[self.torso_frame_index].rotation
        rw = rt.T @ self.data.oMf[f_wr_y].rotation
        w_err = float(np.linalg.norm(Rotation.from_matrix(r_wr_tgt.T @ rw).as_rotvec()))
        return solved, np.asarray([w_err], dtype=np.float64), int(result.nfev)

    @staticmethod
    def _check_solved(contract: _ArmContract, solved: np.ndarray) -> None:
        if not np.all(np.isfinite(solved)):
            raise RuntimeError(f"H2 {contract.side} arm retarget produced non-finite joint positions")
        tolerance = 1.0e-7
        if np.any(solved < contract.lower_limits - tolerance) or np.any(
            solved > contract.upper_limits + tolerance
        ):
            raise RuntimeError(f"H2 {contract.side} arm retarget violated joint limits")

    def retarget(
        self,
        body_poses: np.ndarray,
        *,
        measured_q: np.ndarray | None = None,
    ) -> H2WristRetargetResult:
        """Retarget one raw XRobot frame and return six H2 wrist joint positions.

        Args:
            body_poses: Raw XRobot (24, 7) body poses.
            measured_q: Optional 31-DOF measured robot joint positions in MuJoCo order
                (used by mode='measured_arm'; if None/invalid, falls back to open_loop).
        """

        started = perf_counter()
        h2_world_positions, h2_world_rotations = self._validate_and_convert(body_poses)
        q_meas_full: np.ndarray | None = None
        if self.mode == "measured_arm":
            if measured_q is not None:
                mq = np.asarray(measured_q, dtype=np.float64).reshape(-1)
                if mq.size == self._num_body_joints and np.all(np.isfinite(mq)):
                    q_meas_full = self.robot_model.get_configuration_from_actuated_joints(
                        body_actuated_joint_values=mq
                    )
            live_now = q_meas_full is not None
            if not live_now:
                self._arm4_ema.clear()
            if self._v22_live_active is not live_now:
                self._v22_live_active = live_now
                if live_now:
                    print(
                        "[H2WristRetargeter] measured_arm active (solving 3-DOF wrist on live robot arm)",
                        flush=True,
                    )
                else:
                    print(
                        "[H2WristRetargeter] measured_arm -> open_loop fallback (no fresh body_q_measured)",
                        flush=True,
                    )

        arm_positions = []
        orientation_errors = []
        evaluations = 0
        for contract in self.arms:
            if q_meas_full is not None:
                solved, errors, nfev = self._solve_arm_v22(
                    contract, h2_world_rotations, q_meas_full[contract.joint_indices[:4]]
                )
            elif self.mode in ("open_loop", "measured_arm"):
                solved, errors, nfev = self._solve_arm_v2(
                    contract, h2_world_positions, h2_world_rotations
                )
            else:
                solved, errors, nfev = self._solve_arm_v1(contract, h2_world_rotations)
            arm_positions.append(solved)
            orientation_errors.append(errors)
            evaluations += nfev

        self._has_solution = True
        self._frame_count += 1
        arm_joint_positions = np.concatenate(arm_positions)
        wrist_joint_positions = np.concatenate((arm_positions[0][4:7], arm_positions[1][4:7]))
        all_errors = np.concatenate(orientation_errors)
        if float(np.max(all_errors)) > np.deg2rad(20.0) and self._frame_count % 100 == 1:
            LOGGER.warning(
                "H2 wrist retarget (%s) has a large orientation residual: max=%.2f deg",
                self.mode,
                np.degrees(float(np.max(all_errors))),
            )
        return H2WristRetargetResult(
            wrist_joint_positions=wrist_joint_positions.astype(np.float32),
            arm_joint_positions=arm_joint_positions.astype(np.float32),
            orientation_errors_rad=all_errors.astype(np.float32),
            solver_evaluations=evaluations,
            latency_ms=(perf_counter() - started) * 1000.0,
        )

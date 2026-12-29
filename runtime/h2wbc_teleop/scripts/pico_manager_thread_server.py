# Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
# Pico SMPL stream server for body tracking visualization

"""

# Recommended Command Line Arguments:
    # With VR3 PT visualization (by --vis_vr3pt) and optional SMPL body visualization (by --vis_smpl)
    # If you want to enable waist tracking in the VR3 PT visualization, please add --waist_tracking
    python pico_manager_thread_server.py --manager \
        --vis_vr3pt --vis_smpl \
        --waist_tracking

    # VR3 PT visualization only (without SMPL body) — lower latency
    python pico_manager_thread_server.py --manager --vis_vr3pt

# DEBUG VR3 PT VISUALIZATION:
    # A standalone test mode that captures one live frame and visualizes it.
    python pico_manager_thread_server.py --vr3pt_live

# TIMING COMPARISON:
    # The visualizer automatically reports timing every 5 seconds when running:
    #   [Vis Timing] vr3pt: X.XXms | smpl: X.XXms | render: X.XXms | vr3pt_only: X.XXms | both(vr3pt+smpl): X.XXms

"""

from collections import defaultdict, deque
from enum import IntEnum
import os
import subprocess
import threading
import time

import msgpack
import numpy as np
from scipy.spatial.transform import Rotation as R, Rotation as sRot
import torch
import zmq
from h2wbc_teleop.utils.bounded_capture import capture

from h2wbc_teleop.data.robot_model import (
    get_body_group_indices,
    get_robot_embodiment,
    instantiate_robot_model,
)
from h2wbc_teleop.trl.utils.rotation_conversion import decompose_rotation_aa
from h2wbc_teleop.trl.utils.torch_transform import (
    angle_axis_to_quaternion,
    compute_human_joints,
    quat_apply,
    quat_inv,
    quaternion_to_angle_axis,
    quaternion_to_rotation_matrix,
)
from h2wbc_teleop.utils.teleop import input_readers
from h2wbc_teleop.utils.teleop.body_pose_guard import (
    check_body_pose_health,
    read_xrt_controller_snapshot,
    validate_body_poses_np,
)
from h2wbc_teleop.utils.teleop.h2_wrist_retarget import (
    H2WristRetargeter,
    interpolate_xrobot_body_poses,
)
from h2wbc_teleop.utils.teleop.h2_head_retarget import (
    H2HeadRetargeter,
    H2_HEAD_PITCH_POLICY_INDEX,
    H2_HEAD_YAW_POLICY_INDEX,
)
from h2wbc_teleop.utils.teleop.pico_stream_mode import (
    StreamMode,
    resolve_control_scheme,
    resolve_pose_only,
    select_stream_mode,
    should_x_emergency_stop,
)
from h2wbc_teleop.utils.teleop.zmq.zmq_poller import ZMQPoller

try:
    from h2wbc_teleop.utils.teleop.zmq.zmq_planner_sender import (
        build_command_message,
        build_planner_message,
        pack_pose_message,
    )
except ImportError:

    def build_command_message(*args, **kwargs) -> bytes:
        raise RuntimeError("build_command_message unavailable")

    def build_planner_message(*args, **kwargs) -> bytes:
        raise RuntimeError("build_planner_message unavailable")

    def pack_pose_message(*args, **kwargs) -> bytes:
        raise RuntimeError("pack_pose_message unavailable")


try:
    from h2wbc_teleop.isaac_utils.rotations import remove_smpl_base_rot, smpl_root_ytoz_up
except ImportError:
    print("Warning: h2wbc_teleop.isaac_utils.rotations not available.")
    remove_smpl_base_rot = None
    smpl_root_ytoz_up = None

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None


def _maybe_autostart_xrt_service() -> None:
    """Spawn XRT only when the operator has not already started it."""
    if os.environ.get("XRT_SKIP_AUTOSTART", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return
    script = os.environ.get(
        "XRT_SERVICE_SCRIPT",
        "/opt/apps/roboticsservice/runService.sh",
    )
    if os.path.isfile(script):
        subprocess.Popen(["bash", script])

GripperInverseKinematicsSolver = None
VR3PtPoseVisualizer = None
from h2wbc_teleop.utils.teleop.key_frames import get_key_frame_poses


class LocomotionMode(IntEnum):
    """Locomotion mode enum for robot movement."""

    IDLE = 0
    SLOW_WALK = 1
    WALK = 2
    RUN = 3
    IDLE_SQUAT = 4
    IDLE_KNEEL_TWO_LEGS = 5
    IDLE_KNEEL = 6
    IDLE_LYING_FACE_DOWN = 7
    CRAWLING = 8
    IDLE_BOXING = 9
    WALK_BOXING = 10
    LEFT_PUNCH = 11
    RIGHT_PUNCH = 12
    RANDOM_PUNCH = 13
    ELBOW_CRAWLING = 14
    LEFT_HOOK = 15
    RIGHT_HOOK = 16
    FORWARD_JUMP = 17
    STEALTH_WALK = 18
    INJURED_WALK = 19


### Parse 3 point pose from SMPL
#
# OFFSETS: Rotation corrections applied to each keypoint to align SMPL joint frames
# with the desired robot/visualization coordinate convention.
#
# Index mapping (based on [0, 22, 23, 12].index(joint_id)):
#   - OFFSETS[0]: Root/Pelvis (joint 0)
#   - OFFSETS[1]: Left Wrist (joint 22)
#   - OFFSETS[2]: Right Wrist (joint 23)
#   - OFFSETS[3]: Neck (joint 12) - more stable than Head (joint 15) for body tracking
#
# Scipy euler rotation convention:
#   - Lowercase "xyz" = EXTRINSIC rotations (about the FIXED/ORIGINAL frame's axes)
#   - Uppercase "XYZ" = INTRINSIC rotations (about the ROTATING body's axes)
#
# For EXTRINSIC "xyz" with angles [a, b, c]:
#   All rotations are about the ORIGINAL frame's axes (before any rotation):
#     R_total = R_z(c) @ R_y(b) @ R_x(a)   (matrix multiplication order)
#   Applied as: first rotate 'a' about original X, then 'b' about original Y, then 'c' about original Z
#
# For INTRINSIC "XYZ" with angles [a, b, c]:
#   Each rotation is about the CURRENT (rotated) frame's axis:
#     R_total = R_x(a) @ R_y(b) @ R_z(c)   (matrix multiplication order)
#   Applied as: first rotate 'a' about X, then 'b' about NEW Y, then 'c' about NEW Z
#
OFFSETS = [
    sRot.from_euler("xyz", [0, 0, -90], degrees=True),  # Root: yaw -90° about fixed Z
    sRot.from_euler("xyz", [90, 0, 0], degrees=True),  # L-Wrist: roll +90° about fixed X
    sRot.from_euler(
        "xyz", [-90, 0, 180], degrees=True
    ),  # R-Wrist: roll -90° about fixed X, then yaw 180° about fixed Z
    sRot.from_euler("xyz", [0, 0, -90], degrees=True),  # Neck: yaw -90° about fixed Z
]


def _compute_rel_transform(pose, world_frame, scalar_first=True):
    """
    Transform a pose from Unity coordinate frame to robot coordinate frame.

    Args:
        pose: np.ndarray shape (7,) - [x, y, z, qx, qy, qz, qw] in Unity frame
        world_frame: np.ndarray shape (7,) - reference frame to compute relative transform
        scalar_first: bool - if True, quaternion is [qw, qx, qy, qz]; if False, [qx, qy, qz, qw]

    Returns:
        rel_pos: np.ndarray (3,) - position in robot frame
        rel_rot: np.ndarray (4,) - quaternion [qw, qx, qy, qz] in robot frame

    Coordinate transform matrix Q converts Unity (Y-up, left-handed) to Robot (Z-up, right-handed):
        Unity:  X-right, Y-up, Z-forward
        Robot:  X-forward, Y-left, Z-up
    """
    world_frame = world_frame.copy()

    # Q transforms Unity coordinates to Robot coordinates
    # Unity [x, y, z] -> Robot [-x, z, y]
    Q = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0.0]])
    pose[:3] = Q @ pose[:3]
    world_frame[:3] = Q @ world_frame[:3]
    rot_base = sRot.from_quat(world_frame[3:], scalar_first=scalar_first).as_matrix()
    rot = sRot.from_quat(pose[3:], scalar_first=scalar_first).as_matrix()
    rel_rot = sRot.from_matrix(Q @ (rot_base.T @ rot) @ Q.T)
    rel_pos = sRot.from_matrix(Q @ rot_base.T @ Q.T).apply(pose[:3] - world_frame[:3])
    return rel_pos, rel_rot.as_quat(scalar_first=True)


def _process_3pt_pose(smpl_pose_np):
    """
    Extract 3-point VR pose (L-Wrist, R-Wrist, Neck) from full SMPL body joint poses.

    NOTE: We use Neck (joint 12) instead of Head (joint 15) because:
      - Neck is more rigidly coupled to the torso
      - Head has high DoF (looking around) which doesn't reflect body pose
      - Neck provides more stable tracking for upper body orientation

    Args:
        smpl_pose_np: np.ndarray shape (24, 7) - 24 SMPL joints, each [x, y, z, qx, qy, qz, qw]
                      in Unity frame (scalar-last quaternion format)

    Returns:
        vr_3pt_pose: np.ndarray shape (3, 7) - 3 keypoints in robot frame
                     Each row is [x, y, z, qw, qx, qy, qz] (scalar-FIRST quaternion format)
                     Row 0: Left Wrist (SMPL joint 22)
                     Row 1: Right Wrist (SMPL joint 23)
                     Row 2: Neck (SMPL joint 12)

                     IMPORTANT: Positions and orientations are RELATIVE TO ROOT (pelvis).

    Processing Steps:
        1. Transform all 24 joints from Unity frame to robot frame
        2. Extract 4 keypoints: Root(0), L-Wrist(22), R-Wrist(23), Neck(12)
        3. Apply per-joint rotation OFFSETS to align joint frames
        4. Make L-Wrist, R-Wrist, Neck relative to Root (both position and orientation)
        5. Return only the 3 non-root keypoints

    Note: Position calibration (wrist offsets, neck kinematic chain) is done in
          ThreePointPose.apply_calibration() to ensure consistency with calibrated
          orientations.
    """

    # Defensive copy: _compute_rel_transform modifies pose[:3] in-place, which would
    # corrupt the caller's array (e.g. PicoReader._latest) and cause wrong results
    # if the same sample is processed more than once.
    smpl_pose_np = smpl_pose_np.copy()

    # =========================================================================
    # STEP 1: Transform all joints from Unity frame to robot frame
    # =========================================================================
    # Input: smpl_pose_np[i] = [x, y, z, qx, qy, qz, qw] in Unity frame (scalar-last)
    # Output: body_poses[i] = [x, y, z, qw, qx, qy, qz] in robot frame (scalar-first)
    body_poses = np.zeros((smpl_pose_np.shape[0], 7), dtype=np.float32)
    for i in range(smpl_pose_np.shape[0]):
        pos, orn = _compute_rel_transform(
            smpl_pose_np[i], [0, 0, 0, 0, 0, 0, 1], scalar_first=False
        )
        body_poses[i, :3] = pos  # Position in robot frame
        body_poses[i, 3:] = orn  # Quaternion [qw, qx, qy, qz] in robot frame

    # =========================================================================
    # STEP 2 & 3: Extract 4 keypoints and apply rotation OFFSETS
    # =========================================================================
    # We only care about these SMPL joint indices:
    #   - Joint 0:  Root/Pelvis (reference frame)
    #   - Joint 22: Left Wrist
    #   - Joint 23: Right Wrist
    #   - Joint 12: Neck (more stable than Head joint 15)
    #
    # kp_poses maps these to indices 0, 1, 2, 3 respectively
    positions = np.array([[p[0], p[1], p[2]] for p in body_poses])
    kp_poses = np.zeros((4, 7), dtype=np.float32)

    for i, pose in enumerate(body_poses):
        if i not in [0, 22, 23, 12]:
            continue  # Skip joints we don't care about

        pos = positions[i]

        # Map SMPL joint index to our keypoint index (0-3)
        # rel_i: 0=Root, 1=L-Wrist, 2=R-Wrist, 3=Neck
        rel_i = [0, 22, 23, 12].index(i)

        # Extract quaternion and apply rotation offset
        # pose[3:7] is [qw, qx, qy, qz] (scalar-first from _compute_rel_transform)
        quat = np.array([pose[3], pose[4], pose[5], pose[6]])

        # Apply offset: new_rotation = original_rotation * OFFSET
        # This post-multiplies the offset (intrinsic rotation)
        rot_quat = (sRot.from_quat(quat, scalar_first=True) * OFFSETS[rel_i]).as_quat(
            scalar_first=False
        )

        kp_poses[rel_i, 3:] = rot_quat  # Store as scalar-last temporarily for scipy compatibility
        kp_poses[rel_i, :3] = pos

    # =========================================================================
    # STEP 4: Make positions and orientations RELATIVE TO ROOT
    # =========================================================================
    # This transforms everything into the root's local coordinate frame.
    # After this step:
    #   - Root's position would be (0,0,0) and orientation identity (but we don't return root)
    #   - Other keypoints are expressed relative to root
    root_pos = kp_poses[0, :3].copy()
    root_quat = kp_poses[0, 3:].copy()  # Still scalar-last for scipy

    for i in range(1, 4):
        # Position: subtract root position, then rotate by inverse of root orientation
        kp_poses[i, :3] = sRot.from_quat(root_quat).inv().apply(kp_poses[i, :3] - root_pos)

        # Orientation: compute relative rotation (root_inv * keypoint_rot)
        # Result stored as scalar-FIRST [qw, qx, qy, qz]
        kp_poses[i, 3:] = (
            sRot.from_quat(root_quat).inv() * sRot.from_quat(kp_poses[i, 3:])
        ).as_quat(scalar_first=True)

    # =========================================================================
    # STEP 5: Return only L-Wrist, R-Wrist, Neck (skip Root)
    # =========================================================================
    # NOTE: Position and orientation calibration (including neck position via kinematic
    #       chain) is done in ThreePointPose.apply_calibration() to ensure consistency
    #       between calibrated orientation and computed neck position.
    # kp_poses[1:] = indices 1, 2, 3 = L-Wrist, R-Wrist, Neck
    # Each row: [x, y, z, qw, qx, qy, qz] relative to root, scalar-first quaternion
    return kp_poses[1:]


# =============================================================================
# VR 3-Point Pose Visualization Functions
# =============================================================================


def run_vr3pt_visualizer_test():
    """
    Standalone test for VR 3-point pose visualizer using PyVista.
    Run this to verify the reference frames are displayed correctly.
    """
    if VR3PtPoseVisualizer is None:
        raise ImportError("VR3PtPoseVisualizer not available. Install pyvista: pip install pyvista")

    print("=" * 60)
    print("VR 3-Point Pose Visualizer Test (PyVista)")
    print("=" * 60)
    print("\nExpected reference frames (all with RGB axes for XYZ):")
    print("  1. WHITE ball at origin (0, 0, 0) - World frame")
    print("  2. CYAN ball at (0, 0, 0.35) - Looking forward (identity)")
    print("  3. MAGENTA ball at (0, 0.4, 0.25) - Looking left (yaw +90°)")
    print("  4. YELLOW ball at (0.4, 0, 0.15) - Looking down (pitch +90°)")
    print("\nClose the window to exit.")
    print("=" * 60)

    visualizer = VR3PtPoseVisualizer(axis_length=0.08, ball_radius=0.015, with_robot_vis=True)
    visualizer.show_static()


def run_vr3pt_live_visualizer():
    """
    Live visualizer for real VR 3-point pose data from Pico.
    Captures one frame from Pico and displays it alongside reference frames.
    """
    if xrt is None:
        raise ImportError(
            "XRoboToolkit SDK not available. Install xrobotoolkit_sdk to use live visualizer."
        )

    if VR3PtPoseVisualizer is None:
        raise ImportError("VR3PtPoseVisualizer not available. Install pyvista: pip install pyvista")

    print("=" * 60)
    print("VR 3-Point Pose Live Visualizer (PyVista)")
    print("=" * 60)

    # Initialize XRT
    _maybe_autostart_xrt_service()
    xrt.init()
    print("Waiting for body tracking data...")
    while not xrt.is_body_data_available():
        print("waiting for body data...")
        time.sleep(1)

    print("Body data available! Capturing VR 3-point pose...")

    # Capture body poses and compute vr_3pt_pose
    body_poses = xrt.get_body_joints_pose()
    body_poses_np = np.array(body_poses)

    # Process to get 3-point pose (L-Wrist, R-Wrist, Neck)
    vr_3pt_pose = _process_3pt_pose(body_poses_np)

    print(f"\nCaptured vr_3pt_pose shape: {vr_3pt_pose.shape}")
    print(f"  L-Wrist: pos={vr_3pt_pose[0, :3]}, quat_wxyz={vr_3pt_pose[0, 3:]}")
    print(f"  R-Wrist: pos={vr_3pt_pose[1, :3]}, quat_wxyz={vr_3pt_pose[1, 3:]}")
    print(f"  Neck:    pos={vr_3pt_pose[2, :3]}, quat_wxyz={vr_3pt_pose[2, 3:]}")

    print("\nDisplaying visualization...")
    print("Close the window to exit.")
    print("=" * 60)

    visualizer = VR3PtPoseVisualizer(axis_length=0.08, ball_radius=0.015, with_robot_vis=True)
    visualizer.show_with_vr_pose(vr_3pt_pose)


def run_vr3pt_realtime_visualizer(update_hz: int = 10):
    """
    Real-time visualizer for VR 3-point pose data from Pico.
    Continuously updates the visualization with live data.

    Args:
        update_hz: Update rate in Hz (default 10)
    """
    if xrt is None:
        raise ImportError(
            "XRoboToolkit SDK not available. Install xrobotoolkit_sdk to use realtime visualizer."
        )

    if VR3PtPoseVisualizer is None:
        raise ImportError("VR3PtPoseVisualizer not available. Install pyvista: pip install pyvista")

    print("=" * 60)
    print("VR 3-Point Pose Real-time Visualizer (PyVista)")
    print("=" * 60)

    # Initialize XRT
    _maybe_autostart_xrt_service()
    xrt.init()
    print("Waiting for body tracking data...")
    while not xrt.is_body_data_available():
        print("waiting for body data...")
        time.sleep(1)

    print("Body data available! Starting real-time visualization...")
    print(f"Update rate: {update_hz} Hz")
    print("Close the window or press 'q' to exit.")
    print("=" * 60)

    # Use the VR3PtPoseVisualizer for real-time visualization with H2 robot
    visualizer = VR3PtPoseVisualizer(axis_length=0.08, ball_radius=0.015, with_robot_vis=True)
    visualizer.create_realtime_plotter(interactive=True)

    try:
        while visualizer.is_open:
            # Get new data from Pico
            body_poses = xrt.get_body_joints_pose()
            body_poses_np = np.array(body_poses)
            vr_3pt_pose = _process_3pt_pose(body_poses_np)

            # Update visualization
            visualizer.update_vr_poses(vr_3pt_pose)
            visualizer.render()

            time.sleep(1.0 / update_hz)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        visualizer.close()


def process_smpl_joints(body_pose, global_orient, transl):
    """Process SMPL parameters to compute local joints.

    Args:
        body_pose: Body pose tensor, shape (T, 69)
        global_orient: Global orientation tensor, shape (T, 3)
        transl: Translation tensor, shape (T, 3)

    Returns:
        Dictionary with processed joints and parameters
    """
    # Convert global_orient to quaternion and apply transformations (robust if utils missing)
    global_orient_quat = angle_axis_to_quaternion(global_orient)
    if smpl_root_ytoz_up is not None:
        global_orient_quat = smpl_root_ytoz_up(global_orient_quat)
    global_orient_new = quaternion_to_angle_axis(global_orient_quat)

    # Compute joints and vertices using SMPL model (single forward pass)
    joints = compute_human_joints(
        body_pose=body_pose[..., :63],
        global_orient=global_orient_new,
    )  # (*, 24, 3)

    # Apply base rotation removal and compute local joints
    if remove_smpl_base_rot is not None:
        global_orient_quat = remove_smpl_base_rot(global_orient_quat, w_last=False)

    global_orient_quat_inv = quat_inv(global_orient_quat).unsqueeze(1).repeat(1, joints.shape[1], 1)
    smpl_joints_local = quat_apply(global_orient_quat_inv, joints)
    global_orient_mat = quaternion_to_rotation_matrix(global_orient_quat)
    global_orient_6d = global_orient_mat[..., :2].reshape(1, 6)

    return {
        "smpl_pose": body_pose,
        "joints": joints,
        "smpl_joints_local": smpl_joints_local,
        "global_orient_quat": global_orient_quat,
        "global_orient_6d": global_orient_6d,
        "adjusted_transl": transl,
    }


def generate_finger_data(hand: str, trigger: float, grip: float) -> np.ndarray:
    """
    Generate finger position data from Pico controller button states.

    Args:
        hand: "left" or "right"
        trigger: Trigger button value (0-1)
        grip: Grip button value (0-1)

    Returns:
        Array of shape [25, 4, 4] representing fingertip positions
    """
    fingertips = np.zeros([25, 4, 4])

    thumb = 0
    middle = 10
    # Control thumb based on shoulder button state (index 4 is thumb tip)
    fingertips[4 + thumb, 0, 3] = 1.0  # open thumb
    if trigger > 0.5:
        fingertips[4 + middle, 0, 3] = 1.0  # close middle

    return fingertips


# Joystick deadzone threshold
JOYSTICK_DEADZONE = 0.15


class YawAccumulator:
    """Accumulates yaw heading angle based on joystick input."""

    def __init__(
        self,
        yaw_gain: float = 1.5,
        deadzone: float = JOYSTICK_DEADZONE,
        max_yaw_rate_rps: float | None = None,
    ):
        self.yaw_gain = yaw_gain
        self.deadzone = deadzone
        self.max_yaw_rate_rps = max_yaw_rate_rps
        self.reset(quiet=True)

    def reset(self, quiet: bool = False):
        """Reset facing direction to default (1,0,0)."""
        self.heading = [1.0, 0.0, 0.0]
        self.yaw_angle_rad = 0.0
        self.dyaw = 0.0
        if not quiet:
            print("YawAccumulator: reset yaw angle to 0.0")

    def yaw_angle(self) -> float:
        """Get current yaw angle in radians."""
        return self.yaw_angle_rad

    def yaw_angle_change(self) -> float:
        """Get current yaw angle change in radians."""
        return self.dyaw

    def update(self, rx: float, dt: float) -> list[float]:
        """
        Update facing direction based on right stick x-axis input.

        Args:
            rx: Right stick x-axis value (-1 to 1)
            dt: Time delta in seconds

        Returns:
            Facing direction as [x, y, 0.0]
        """
        self.dyaw = 0.0
        if abs(rx) < self.deadzone:
            return self.heading
        yaw_rate = self.yaw_gain * (-rx)
        if self.max_yaw_rate_rps is not None:
            limit = abs(float(self.max_yaw_rate_rps))
            yaw_rate = float(np.clip(yaw_rate, -limit, limit))
        self.dyaw = yaw_rate * dt
        self.yaw_angle_rad += self.dyaw
        self.heading = [np.cos(self.yaw_angle_rad), np.sin(self.yaw_angle_rad), 0.0]
        return self.heading


def compute_from_body_poses(parent_indices: list, device, body_poses_np: np.ndarray):
    """
    Compute local joints and body orientation from provided body_poses_np.
    """
    positions = body_poses_np[:, :3]
    global_quats = body_poses_np[:, [6, 3, 4, 5]]

    # Convert to local rotations
    global_rots = sRot.from_quat(global_quats, scalar_first=True)
    global_rots = global_rots * sRot.from_euler("y", 180, degrees=True)

    local_rots = []
    for i in range(24):
        if parent_indices[i] == -1:
            local_rots.append(global_rots[i])
        else:
            local_rot = global_rots[parent_indices[i]].inv() * global_rots[i]
            local_rots.append(local_rot)

    pose_aa = np.array([rot.as_rotvec() for rot in local_rots])

    body_pose = torch.from_numpy(pose_aa[1:].flatten()).float().to(device).unsqueeze(0)
    global_orient = torch.from_numpy(pose_aa[0]).float().to(device).unsqueeze(0)
    transl = torch.from_numpy(positions[0]).float().to(device).unsqueeze(0)

    return process_smpl_joints(body_pose, global_orient, transl)


# def compute_latest_frame(parent_indices: list, device) -> tuple[np.ndarray, np.ndarray]:
#     """
#     Pull body data from XRoboToolkit, compute local SMPL joints and body orientation.
#     Returns (smpl_joints_local_np [24,3], global_orient_quat_np [4,])
#     """
#     body_poses = xrt.get_body_joints_pose()
#     body_poses_np = np.array(body_poses)
#     return compute_from_body_poses(parent_indices, device, body_poses_np)


_HAND_IK_LOGGED = False


def init_hand_ik_solvers():
    """Initialize hand IK solvers if available."""
    global _HAND_IK_LOGGED
    if GripperInverseKinematicsSolver is not None:
        left_solver = GripperInverseKinematicsSolver(side="left")
        right_solver = GripperInverseKinematicsSolver(side="right")
        if not _HAND_IK_LOGGED:
            print("Hand IK solvers initialized")
            _HAND_IK_LOGGED = True
        return left_solver, right_solver
    if not _HAND_IK_LOGGED:
        print("Warning: Hand IK solvers not available")
        _HAND_IK_LOGGED = True
    return None, None


# Serialize all calls into the native xrobotoolkit_sdk C++ library (not thread-safe).
_XRT_LOCK = threading.RLock()
_XRT_ERR_LOG_AT: dict[str, float] = {}


def _log_xrt_error(label: str, exc: Exception, interval_s: float = 2.0) -> None:
    now = time.monotonic()
    last = _XRT_ERR_LOG_AT.get(label, 0.0)
    if now - last >= interval_s:
        _XRT_ERR_LOG_AT[label] = now
        print(f"[PicoController] {label} error: {exc}", flush=True)


# Readers that expose `get_controller_data()` returning the IsaacTeleop
# controller_data dict schema (left/right trigger/squeeze, thumbstick, clicks).
# Tuple form keeps the dispatch sites uniform if/when a second reader speaks
# the same schema.
_ISAAC_TELEOP_READERS = (
    input_readers.IsaacTeleopReader,
    input_readers.XRobotReplayReader,
)


def get_controller_inputs(reader=None):
    """Fetch controller button/trigger states from XRoboToolkit or IsaacTeleop."""
    if isinstance(reader, _ISAAC_TELEOP_READERS):
        ctrl = reader.get_controller_data()
        if ctrl is None:
            return False, 0.0, 0.0, 0.0, 0.0
        return (
            False,
            float(ctrl.get("left_trigger_value", 0.0)),
            float(ctrl.get("right_trigger_value", 0.0)),
            float(ctrl.get("left_squeeze_value", 0.0)),
            float(ctrl.get("right_squeeze_value", 0.0)),
        )
    try:
        with _XRT_LOCK:
            left_trigger = xrt.get_left_trigger()
            right_trigger = xrt.get_right_trigger()
            left_grip = xrt.get_left_grip()
            right_grip = xrt.get_right_grip()
            left_menu_button = xrt.get_left_menu_button()
        return left_menu_button, left_trigger, right_trigger, left_grip, right_grip
    except Exception as exc:
        _log_xrt_error("get_controller_inputs", exc)
        return False, 0.0, 0.0, 0.0, 0.0


def get_controller_axes(reader=None):
    """Fetch joystick axes (lx, ly, rx, ry). Falls back to zeros if not available."""
    if isinstance(reader, _ISAAC_TELEOP_READERS):
        ctrl = reader.get_controller_data()
        if ctrl is None:
            return 0.0, 0.0, 0.0, 0.0
        left_thumbstick = ctrl.get("left_thumbstick", [0.0, 0.0])
        right_thumbstick = ctrl.get("right_thumbstick", [0.0, 0.0])
        return (
            float(left_thumbstick[0]),
            float(left_thumbstick[1]),
            float(right_thumbstick[0]),
            float(right_thumbstick[1]),
        )
    if xrt is None:
        return 0.0, 0.0, 0.0, 0.0
    try:
        with _XRT_LOCK:
            left_axis = xrt.get_left_axis()  # expected [x, y]
            right_axis = xrt.get_right_axis()  # expected [x, y]
        lx = float(left_axis[0]) if len(left_axis) >= 1 else 0.0
        ly = float(left_axis[1]) if len(left_axis) >= 2 else 0.0
        rx = float(right_axis[0]) if len(right_axis) >= 1 else 0.0
        ry = float(right_axis[1]) if len(right_axis) >= 2 else 0.0
        return lx, ly, rx, ry
    except Exception as exc:
        _log_xrt_error("get_controller_axes", exc)
        return 0.0, 0.0, 0.0, 0.0


def get_menu_buttons(reader=None):
    """Fetch both menu buttons (left, right). Falls back to False if not available."""
    if isinstance(reader, _ISAAC_TELEOP_READERS):
        return False, False
    if xrt is None:
        return False, False

    def _safe_btn(attr):
        try:
            with _XRT_LOCK:
                fn = getattr(xrt, attr)
                return bool(fn())
        except Exception as exc:
            _log_xrt_error(attr, exc)
            return False

    left = _safe_btn("get_left_menu_button")
    right = _safe_btn("get_right_menu_button")
    return left, right


def get_axis_clicks(reader=None):
    """Fetch both axis click buttons (left, right). Falls back to False if not available."""
    if isinstance(reader, _ISAAC_TELEOP_READERS):
        ctrl = reader.get_controller_data()
        if ctrl is None:
            return False, False
        return (
            float(ctrl.get("left_thumbstick_click", 0.0)) > 0.5,
            float(ctrl.get("right_thumbstick_click", 0.0)) > 0.5,
        )
    if xrt is None:
        return False, False

    def _safe_btn(attr):
        try:
            with _XRT_LOCK:
                fn = getattr(xrt, attr)
                return bool(fn())
        except Exception as exc:
            _log_xrt_error(attr, exc)
            return False

    left = _safe_btn("get_left_axis_click")
    right = _safe_btn("get_right_axis_click")
    return left, right


def get_face_buttons(reader=None):
    """Fetch primary face buttons A and X. Returns (a_pressed, x_pressed)."""
    if isinstance(reader, _ISAAC_TELEOP_READERS):
        ctrl = reader.get_controller_data()
        if ctrl is None:
            return False, False
        return (
            float(ctrl.get("right_primary_click", 0.0)) > 0.5,
            float(ctrl.get("left_primary_click", 0.0)) > 0.5,
        )
    if xrt is None:
        return False, False
    try:
        with _XRT_LOCK:
            a_pressed = bool(xrt.get_A_button())
            x_pressed = bool(xrt.get_X_button())
        return a_pressed, x_pressed
    except Exception as exc:
        _log_xrt_error("get_face_buttons", exc)
        return False, False


def get_abxy_buttons(reader=None):
    """Fetch A,B,X,Y face buttons as booleans (a,b,x,y)."""
    if isinstance(reader, _ISAAC_TELEOP_READERS):
        ctrl = reader.get_controller_data()
        if ctrl is None:
            return False, False, False, False
        return (
            float(ctrl.get("right_primary_click", 0.0)) > 0.5,
            float(ctrl.get("right_secondary_click", 0.0)) > 0.5,
            float(ctrl.get("left_primary_click", 0.0)) > 0.5,
            float(ctrl.get("left_secondary_click", 0.0)) > 0.5,
        )
    if xrt is None:
        return False, False, False, False
    try:
        with _XRT_LOCK:
            a_pressed = bool(xrt.get_A_button())
            b_pressed = bool(xrt.get_B_button())
            x_pressed = bool(xrt.get_X_button())
            y_pressed = bool(xrt.get_Y_button())
        return a_pressed, b_pressed, x_pressed, y_pressed
    except Exception as exc:
        _log_xrt_error("get_abxy_buttons", exc)
        return False, False, False, False


def compute_hand_joints_from_inputs(
    left_solver, right_solver, left_trigger, left_grip, right_trigger, right_grip
) -> tuple[np.ndarray, np.ndarray]:
    """Compute left/right hand joints using IK solvers, or zeros if unavailable."""
    if left_solver is not None and right_solver is not None:
        left_finger_data = generate_finger_data("left", left_trigger, left_grip)
        right_finger_data = generate_finger_data("right", right_trigger, right_grip)
        left_hand_joints = left_solver({"position": left_finger_data})
        right_hand_joints = right_solver({"position": right_finger_data})
    else:
        left_hand_joints = np.zeros((1, 7), dtype=np.float32)
        right_hand_joints = np.zeros((1, 7), dtype=np.float32)
    return left_hand_joints, right_hand_joints


def _quat_lerp_normalized(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """
    Linear interpolate two quaternions and renormalize. Input shape (4,), xyzw order.
    Ensures shortest path by flipping sign if dot < 0.
    """
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
    q = (1.0 - alpha) * q0 + alpha * q1
    norm = np.linalg.norm(q)
    if norm > 0:
        q = q / norm
    return q


def _interp_pose_axis_angle(
    prev_pose: np.ndarray, curr_pose: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Interpolate axis-angle joint poses by converting to quats, lerp-normalize, then back.
    prev_pose, curr_pose: (21,3) axis-angle (rotvec)
    Returns (21,3) axis-angle.
    """
    prev_quats = sRot.from_rotvec(prev_pose.reshape(-1, 3)).as_quat()  # (N,4) xyzw
    curr_quats = sRot.from_rotvec(curr_pose.reshape(-1, 3)).as_quat()
    out_quats = np.empty_like(prev_quats)
    for i in range(prev_quats.shape[0]):
        out_quats[i] = _quat_lerp_normalized(prev_quats[i], curr_quats[i], alpha)
    out_pose = sRot.from_quat(out_quats).as_rotvec().reshape(prev_pose.shape)
    return out_pose


_POSE_BLEND_S = max(0.0, float(os.environ.get("H2WBC_POSE_BLEND_S", "0.0")))


def _blend_body(neutral: np.ndarray, live: np.ndarray, w: float) -> np.ndarray:
    """Root (joint 0) stays at ``live[0]``. Other 23 joints ease root-relative
    rotation & position from ``neutral`` toward ``live``. w=1 returns ``live``."""
    if w >= 1.0:
        return live
    if (
        neutral is None
        or live is None
        or neutral.shape != (24, 7)
        or live.shape != (24, 7)
    ):
        return live
    out = live.copy()
    rn, rl = sRot.from_quat(neutral[0, 3:7]), sRot.from_quat(live[0, 3:7])  # x,y,z,w
    jn, jl = sRot.from_quat(neutral[1:, 3:7]), sRot.from_quat(live[1:, 3:7])
    reln, rell = rn.inv() * jn, rl.inv() * jl
    rel = reln * sRot.from_rotvec((reln.inv() * rell).as_rotvec() * w)
    out[1:, 3:7] = (rl * rel).as_quat()
    pn = rn.inv().apply(neutral[1:, :3] - neutral[0, :3])
    pl = rl.inv().apply(live[1:, :3] - live[0, :3])
    out[1:, :3] = live[0, :3] + rl.apply(pn + (pl - pn) * w)
    return out


class PicoReader:
    """
    Background reader that pulls Pico/XRT data as fast as possible and computes dt/FPS.
    """

    def __init__(self, max_queue_size: int = 15):
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._last_t = None
        self._fps_ema = 0.0
        self._last_stamp_ns = None
        self._last_ctrl_stamp_ns = 0
        self._prev_body_np = None
        self._last_body_change_mono = None
        self._body_frozen_logged = False
        self._latest = None
        self._lock = threading.Lock()
        self.neutral_body = None
        self._blend_mode = None  # None | "enter" | "exit"
        self._blend_start = None
        self._blend_duration = _POSE_BLEND_S
        self._blend_from = None

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def start_enter_pose_blend(self, from_body=None, duration: float | None = None):
        dur = _POSE_BLEND_S if duration is None else max(0.0, float(duration))
        src = from_body if from_body is not None else self.neutral_body
        if src is None or dur <= 0.0:
            self.cancel_blend()
            return
        self._blend_from = np.array(src, dtype=float, copy=True)
        self._blend_duration = dur
        self._blend_mode = "enter"
        self._blend_start = time.monotonic()
        print(f"[Manager] PLANNER -> POSE smooth transition ({dur:.1f} s)", flush=True)

    def start_exit_pose_blend(self, start_body, duration: float | None = None) -> bool:
        dur = _POSE_BLEND_S if duration is None else max(0.0, float(duration))
        if self.neutral_body is None or start_body is None or dur <= 0.0:
            self.cancel_blend()
            return False
        self._blend_from = np.array(start_body, dtype=float, copy=True)
        self._blend_duration = dur
        self._blend_mode = "exit"
        self._blend_start = time.monotonic()
        print(
            f"[Manager] POSE -> PLANNER smooth return ({dur:.1f} s)",
            flush=True,
        )
        return True

    def cancel_blend(self):
        self._blend_mode = None
        self._blend_start = None
        self._blend_from = None

    def exit_blend_done(self) -> bool:
        if self._blend_mode != "exit" or self._blend_start is None:
            return False
        return (time.monotonic() - self._blend_start) >= self._blend_duration

    def get_latest(self):
        with self._lock:
            latest = self._latest
        if latest is None or self._blend_mode is None or self._blend_start is None:
            return latest
        f = min(1.0, max(0.0, (time.monotonic() - self._blend_start) / max(1e-6, self._blend_duration)))
        w = f * f * (3.0 - 2.0 * f)
        if self._blend_mode == "enter":
            if f >= 1.0:
                self.cancel_blend()
                return latest
            return {
                **latest,
                "body_poses_np": _blend_body(self._blend_from, latest["body_poses_np"], w),
            }
        if self._blend_mode == "exit":
            return {
                **latest,
                "body_poses_np": _blend_body(self.neutral_body, self._blend_from, 1.0 - w),
            }
        return latest

    @property
    def disconnected(self) -> bool:
        return False

    def clear_disconnect(self):
        pass

    def get_timestamp_ns(self) -> int:
        if xrt is None:
            return 0
        try:
            with _XRT_LOCK:
                ts = int(xrt.get_time_stamp_ns())
        except Exception as exc:
            _log_xrt_error("get_time_stamp_ns", exc)
            ts = 0
        return max(ts, int(self._last_ctrl_stamp_ns))

    def _run(self):
        last_report = time.time()
        last_ctrl_report = 0.0
        last_body_advance_mono = time.monotonic()
        last_stale_ctrl_poll = 0.0
        while not self._stop.is_set():
            try:
                with _XRT_LOCK:
                    body_avail = bool(xrt.is_body_data_available())
            except Exception as exc:
                _log_xrt_error("is_body_data_available", exc)
                time.sleep(0.005)
                continue
            if not body_avail:
                with _XRT_LOCK:
                    ctrl_ts, ctrl_alive = read_xrt_controller_snapshot(xrt)
                if ctrl_alive and ctrl_ts > 0 and ctrl_ts != self._last_ctrl_stamp_ns:
                    self._last_ctrl_stamp_ns = ctrl_ts
                    now_c = time.time()
                    if now_c - last_ctrl_report >= 5.0:
                        print("[PicoController] live (no body tracking; PLANNER only)", flush=True)
                        last_ctrl_report = now_c
                time.sleep(0.005)
                continue
            try:
                with _XRT_LOCK:
                    stamp_ns = int(xrt.get_time_stamp_ns())
            except Exception as exc:
                _log_xrt_error("get_time_stamp_ns", exc)
                time.sleep(0.005)
                continue
            prev_stamp_ns = self._last_stamp_ns
            if prev_stamp_ns is not None and stamp_ns == prev_stamp_ns:
                now_m = time.monotonic()
                # If body tracking stops advancing while XRT keeps reporting cached body_avail=True,
                # poll controller snapshot timestamps so PLANNER stays responsive when controllers are live.
                if now_m - last_body_advance_mono >= 0.15 and now_m - last_stale_ctrl_poll >= 0.02:
                    last_stale_ctrl_poll = now_m
                    with _XRT_LOCK:
                        ctrl_ts, ctrl_alive = read_xrt_controller_snapshot(xrt)
                    if ctrl_alive and ctrl_ts > prev_stamp_ns and ctrl_ts != self._last_ctrl_stamp_ns:
                        self._last_ctrl_stamp_ns = ctrl_ts
                        now_c = time.time()
                        if now_c - last_ctrl_report >= 5.0:
                            print(
                                "[PicoController] live (body frame stale; PLANNER controller fallback)",
                                flush=True,
                            )
                            last_ctrl_report = now_c
                time.sleep(0.001)
                continue
            # Compute device-based dt/fps using timestamp deltas (ns -> s)
            device_dt = ((stamp_ns - prev_stamp_ns) * 1e-9) if prev_stamp_ns is not None else 0.0
            if device_dt > 0.0:
                inst = 1.0 / device_dt
                self._fps_ema = inst if self._fps_ema == 0.0 else (0.9 * self._fps_ema + 0.1 * inst)
            self._last_stamp_ns = stamp_ns
            last_body_advance_mono = time.monotonic()
            t_realtime = time.time()
            t_monotonic = time.monotonic()
            try:
                with _XRT_LOCK:
                    body_poses = xrt.get_body_joints_pose()

                body_poses_np = np.array(body_poses)
                if (
                    self._prev_body_np is None
                    or body_poses_np.shape != self._prev_body_np.shape
                    or float(np.max(np.abs(body_poses_np - self._prev_body_np))) > 1e-7
                ):
                    self._prev_body_np = body_poses_np.copy()
                    self._last_body_change_mono = t_monotonic
                    if self._body_frozen_logged:
                        print("[PicoReader] PICO 24-joint body tracking resumed (live)", flush=True)
                        self._body_frozen_logged = False
                elif (
                    self._last_body_change_mono is not None
                    and (t_monotonic - self._last_body_change_mono) >= 0.80
                    and not self._body_frozen_logged
                ):
                    print(
                        "[PicoReader] WARNING: PICO 24-joint body pose frozen (>0.8s identical); "
                        "POSE blocked until body resumes (PLANNER/headset/hands stay active)",
                        flush=True,
                    )
                    self._body_frozen_logged = True

                sample = {
                    "body_poses_np": body_poses_np,
                    "timestamp_realtime": t_realtime,
                    "timestamp_monotonic": t_monotonic,
                    "body_change_monotonic": self._last_body_change_mono,
                    "timestamp_ns": stamp_ns,
                    "dt": device_dt,
                    "fps": self._fps_ema,
                }
                with self._lock:
                    self._latest = sample
                capture('xrt_body_sample', **sample)
                now = time.time()
                if now - last_report >= 5.0:
                    print(
                        f"[PicoReader] dt_ts: {device_dt*1000.0:.2f} ms, fps: {self._fps_ema:.2f}"
                    )
                    last_report = now
            except Exception as e:
                print(f"[PicoReader] read error: {e}")


def _pose_stream_common(
    socket,
    buffer_size: int,
    num_frames_to_send: int,
    target_fps: int,
    use_cuda: bool,
    record_dir: str,
    record_format: str,
    stop_event: threading.Event | None = None,
    log_prefix: str = "PoseLoop",
    enable_vis_vr3pt: bool = False,
    with_robot_vis: bool = True,
    enable_waist_tracking: bool = False,
    enable_smpl_vis: bool = False,
    reader=None,
    robot_type: str = "h2",
    enable_head_tracking: bool = False,
):
    """Shared pose streaming loop used by run_pico."""
    if reader is None:
        if xrt is None:
            raise ImportError(
                "XRoboToolkit SDK not available. Install xrobotoolkit_sdk to run pose streaming."
            )

        # Create reader and start it
        reader = PicoReader(max_queue_size=buffer_size)
        reader.start()

    robot_model = instantiate_robot_model(robot_type)
    three_point = ThreePointPose(
        enable_vis_vr3pt=enable_vis_vr3pt,
        with_robot_vis=with_robot_vis,
        enable_waist_tracking=enable_waist_tracking,
        enable_smpl_vis=enable_smpl_vis,
        log_prefix=log_prefix,
        robot_model=robot_model,
        robot_type=robot_type,
    )

    streamer = PoseStreamer(
        socket=socket,
        reader=reader,
        three_point=three_point,
        robot_model=robot_model,
        robot_type=robot_type,
        num_frames_to_send=num_frames_to_send,
        target_fps=target_fps,
        use_cuda=use_cuda,
        record_dir=record_dir,
        record_format=record_format,
        log_prefix=log_prefix,
        enable_head_tracking=enable_head_tracking,
    )

    if stop_event is None:
        stop_event = threading.Event()

    try:
        while not stop_event.is_set():
            streamer.run_once()
    except KeyboardInterrupt:
        pass
    finally:
        # Cleanup resources
        reader.stop()
        three_point.close()


class ThreePointPose:
    """
    Encapsulates everything around calculating 3-point pose from SMPL input.

    This includes:
    - Processing SMPL poses to extract 3-point VR pose (L-Wrist, R-Wrist, Neck)
    - Calibration logic to align VR poses with H2 robot
    - Optional visualization of 3-point poses

    Calibration is done in two steps:
    1. Neck orientation: Captures initial neck orientation to align subsequent poses as upright
    2. Wrist positions: Aligns wrist positions to match H2 robot key frame positions
    """

    # Kinematic chain constants for neck position (matches VR3PtPoseVisualizer)
    TORSO_LINK_OFFSET_Z = 0.05  # meters from root to torso_link
    def __init__(
        self,
        enable_vis_vr3pt: bool = False,
        with_robot_vis: bool = True,
        enable_waist_tracking: bool = False,
        enable_smpl_vis: bool = False,
        log_prefix: str = "ThreePointPose",
        robot_model=None,
        robot_type: str = "h2",
    ):
        """
        Initialize 3-point pose processor.

        Args:
            enable_vis_vr3pt: Whether to enable VR 3pt pose visualization (requires display)
            with_robot_vis: Whether to include H2 robot in visualization
            enable_waist_tracking: Whether to enable waist tracking in visualization
            enable_smpl_vis: Whether to render SMPL body joints in the VR3pt visualizer
            log_prefix: Prefix for log messages
            robot_model: Optional pre-instantiated RobotModel. If None, will create one.
                        Used for FK-based calibration (no display required).
        """
        self.log_prefix = log_prefix
        self.with_robot_vis = with_robot_vis
        self.enable_waist_tracking = enable_waist_tracking
        self.enable_smpl_vis = enable_smpl_vis
        self.embodiment = get_robot_embodiment(robot_type)
        self.neck_link_length = self.embodiment.teleop_neck_link_length

        # Robot model for FK-based calibration (headless, no display required)
        self._robot_model = robot_model
        if self._robot_model is None:
            self._robot_model = instantiate_robot_model(robot_type)
            print(f"[{log_prefix}] Robot model loaded for FK calibration")

        # Optional visualization (requires display + PyVista)
        self.vr3pt_visualizer = None
        if enable_vis_vr3pt:
            if VR3PtPoseVisualizer is None:
                raise ImportError(
                    "VR3PtPoseVisualizer could not be imported but --vis_vr3pt was requested. "
                    "Ensure pyvista is installed: pip install pyvista"
                )
            self.vr3pt_visualizer = VR3PtPoseVisualizer(
                axis_length=0.08,
                ball_radius=0.015,
                with_robot_vis=with_robot_vis,
                robot_model=self._robot_model,
                enable_waist_tracking=enable_waist_tracking,
                enable_smpl_vis=enable_smpl_vis,
            )
            self.vr3pt_visualizer.create_realtime_plotter(interactive=True)
            robot_vis_str = " with H2 robot" if with_robot_vis else ""
            waist_str = " + waist tracking" if enable_waist_tracking else ""
            smpl_str = " + SMPL body" if enable_smpl_vis else ""
            print(f"[{log_prefix}] VR 3pt pose visualization enabled{robot_vis_str}{waist_str}{smpl_str}")

        # Calibration state — triggered explicitly by calibrate_now() or reset_with_measured_q()
        self._calibration_pending = False
        self._calibration_neck_quat_inv: np.ndarray | None = None  # inv(initial neck quat)
        self._calibration_lwrist_offset: np.ndarray | None = None  # position offset
        self._calibration_rwrist_offset: np.ndarray | None = None
        self._calibration_lwrist_rot_offset: sRot | None = None  # orientation offset
        self._calibration_rwrist_rot_offset: sRot | None = None
        # Override robot q for FK during recalibration (e.g. measured joints for VR 3PT)
        self._override_robot_q: np.ndarray | None = None

    @property
    def is_pending(self) -> bool:
        """Check if calibration is pending."""
        return self._calibration_pending

    @property
    def is_calibrated(self) -> bool:
        """Check if calibration has been captured."""
        return self._calibration_neck_quat_inv is not None

    def process_smpl_pose(
        self,
        smpl_pose_np: np.ndarray,
        smpl_joints_local: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Process SMPL pose to extract and calibrate 3-point VR pose.

        Args:
            smpl_pose_np: np.ndarray shape (24, 7) - 24 SMPL joints
            smpl_joints_local: Optional np.ndarray shape (24, 3) - SMPL local joint
                               positions for body visualization. If provided and SMPL
                               visualization is enabled, the joint spheres are updated.

        Returns:
            vr_3pt_pose: np.ndarray shape (3, 7) - Calibrated 3-point pose
                         [L-Wrist, R-Wrist, Neck], each row [x, y, z, qw, qx, qy, qz]
        """
        # Extract raw 3-point pose from SMPL
        vr_3pt_pose_raw = _process_3pt_pose(smpl_pose_np)

        # Capture calibration on first valid frame (or after reset)
        if self._calibration_pending:
            self._capture_calibration(vr_3pt_pose_raw)

        # Apply calibration to get the final pose
        vr_3pt_pose = self._apply_calibration(vr_3pt_pose_raw)

        if self.vr3pt_visualizer is not None:
            self.vr3pt_visualizer.update_from_vr_pose(vr_3pt_pose, waist_scale=1.0)
            if smpl_joints_local is not None:
                self.vr3pt_visualizer.update_smpl_joints(smpl_joints_local)
            self.vr3pt_visualizer.render()

        return vr_3pt_pose

    def close(self) -> None:
        """Close and cleanup visualizer resources."""
        if self.vr3pt_visualizer is not None:
            try:
                self.vr3pt_visualizer.close()
            except Exception as e:
                print(f"[{self.log_prefix}] Warning: Error closing VR3pt visualizer: {e}")

    def calibrate_now(self, body_poses_np: np.ndarray) -> bool:
        """Calibrate using current SMPL frame against FK of all-zero body joints.
        Operator should be in zero-reference pose when calling this."""
        try:
            vr_3pt_pose_raw = _process_3pt_pose(body_poses_np)
            self._override_robot_q = np.zeros(
                len(self._robot_model.supplemental_info.body_actuated_joints),
                dtype=np.float64,
            )
            self._capture_calibration(vr_3pt_pose_raw)
            print(f"[{self.log_prefix}] Calibration completed (zero-pose reference)")
            return True
        except Exception as e:
            print(f"[{self.log_prefix}] Calibration failed: {e}")
            import traceback

            traceback.print_exc()
            return False

    def _capture_calibration(self, vr_3pt_pose: np.ndarray) -> None:
        """Capture calibration offsets from vr_3pt_pose against H2 FK reference.
        If neck calibration already exists (e.g. from calibrate_now), it is preserved
        to avoid jumps from SMPL noise during recalibration."""

        # Step 1: Neck orientation — only capture if not already set
        if self._calibration_neck_quat_inv is None:
            neck_quat_wxyz = vr_3pt_pose[2, 3:].copy()
            neck_rot = sRot.from_quat(neck_quat_wxyz, scalar_first=True)
            self._calibration_neck_quat_inv = neck_rot.inv().as_quat(scalar_first=True)
        calib_inv_rot = sRot.from_quat(self._calibration_neck_quat_inv, scalar_first=True)

        # Step 2: Rotate VR wrist positions/orientations by neck inverse
        lwrist_pos_corrected = calib_inv_rot.apply(vr_3pt_pose[0, :3].copy())
        rwrist_pos_corrected = calib_inv_rot.apply(vr_3pt_pose[1, :3].copy())
        lwrist_rot_corrected = calib_inv_rot * sRot.from_quat(vr_3pt_pose[0, 3:], scalar_first=True)
        rwrist_rot_corrected = calib_inv_rot * sRot.from_quat(vr_3pt_pose[1, 3:], scalar_first=True)

        # Step 3: Get H2 FK reference poses
        if self._robot_model is None:
            raise RuntimeError(
                "Robot model is required for calibration but was not loaded. "
                "Ensure the H2 robot model and URDF are available."
            )
        if get_key_frame_poses is None:
            raise RuntimeError(
                "get_key_frame_poses could not be imported. "
                "Ensure h2wbc_teleop.utils.teleop.key_frames is available."
            )

        # Convert 29-DOF override to full model config if needed
        if self._override_robot_q is not None:
            robot_q = self._robot_model.get_configuration_from_actuated_joints(
                body_actuated_joint_values=self._override_robot_q
            )
        else:
            robot_q = None
        ref_poses = get_key_frame_poses(self._robot_model, q=robot_q)

        g1_lwrist_pos = ref_poses["left_wrist"]["position"]
        g1_rwrist_pos = ref_poses["right_wrist"]["position"]
        g1_lwrist_rot = sRot.from_quat(
            ref_poses["left_wrist"]["orientation_wxyz"], scalar_first=True
        )
        g1_rwrist_rot = sRot.from_quat(
            ref_poses["right_wrist"]["orientation_wxyz"], scalar_first=True
        )

        # Compute position offsets: calibrated = neck_corrected - offset
        self._calibration_lwrist_offset = lwrist_pos_corrected - g1_lwrist_pos
        self._calibration_rwrist_offset = rwrist_pos_corrected - g1_rwrist_pos

        # Compute orientation offsets: calibrated = rot_offset * neck_corrected
        self._calibration_lwrist_rot_offset = g1_lwrist_rot * lwrist_rot_corrected.inv()
        self._calibration_rwrist_rot_offset = g1_rwrist_rot * rwrist_rot_corrected.inv()

        capture('calibration', neck_quat_inv=self._calibration_neck_quat_inv,
                left_offset=self._calibration_lwrist_offset, right_offset=self._calibration_rwrist_offset,
                left_rot_offset=self._calibration_lwrist_rot_offset.as_quat(scalar_first=True),
                right_rot_offset=self._calibration_rwrist_rot_offset.as_quat(scalar_first=True),
                reference_q=self._override_robot_q)
        self._calibration_pending = False
        self._override_robot_q = None

        # Log summary
        source = "override q" if g1_lwrist_pos.any() else "default/zero"
        print(
            f"[{self.log_prefix}] Calibration captured (FK ref: {source}):\n"
            f"  L-Wrist pos offset: [{self._calibration_lwrist_offset[0]:.4f}, "
            f"{self._calibration_lwrist_offset[1]:.4f}, {self._calibration_lwrist_offset[2]:.4f}]\n"
            f"  R-Wrist pos offset: [{self._calibration_rwrist_offset[0]:.4f}, "
            f"{self._calibration_rwrist_offset[1]:.4f}, {self._calibration_rwrist_offset[2]:.4f}]"
        )

    def _apply_calibration(self, vr_3pt_pose: np.ndarray) -> np.ndarray:
        """Apply stored calibration offsets to raw VR 3-point pose."""
        if self._calibration_neck_quat_inv is None:
            return vr_3pt_pose

        calibrated = vr_3pt_pose.copy()
        calib_inv_rot = sRot.from_quat(self._calibration_neck_quat_inv, scalar_first=True)

        # Neck orientation: calibrated = inv(initial) * current
        neck_rot = sRot.from_quat(vr_3pt_pose[2, 3:], scalar_first=True)
        calibrated[2, 3:] = (calib_inv_rot * neck_rot).as_quat(scalar_first=True)

        # Wrist positions: rotate by neck inverse, then subtract offset
        if self._calibration_lwrist_offset is not None:
            calibrated[0, :3] = (
                calib_inv_rot.apply(vr_3pt_pose[0, :3]) - self._calibration_lwrist_offset
            )
        if self._calibration_rwrist_offset is not None:
            calibrated[1, :3] = (
                calib_inv_rot.apply(vr_3pt_pose[1, :3]) - self._calibration_rwrist_offset
            )

        # Wrist orientations: rot_offset * (neck_inv * current)
        if self._calibration_lwrist_rot_offset is not None:
            lw_corrected = calib_inv_rot * sRot.from_quat(vr_3pt_pose[0, 3:], scalar_first=True)
            calibrated[0, 3:] = (self._calibration_lwrist_rot_offset * lw_corrected).as_quat(
                scalar_first=True
            )
        if self._calibration_rwrist_rot_offset is not None:
            rw_corrected = calib_inv_rot * sRot.from_quat(vr_3pt_pose[1, 3:], scalar_first=True)
            calibrated[1, 3:] = (self._calibration_rwrist_rot_offset * rw_corrected).as_quat(
                scalar_first=True
            )

        # Neck position via kinematic chain: root → torso_link (+Z) → neck (along calibrated Z)
        neck_z = sRot.from_quat(calibrated[2, 3:], scalar_first=True).apply([0, 0, 1])
        calibrated[2, :3] = (
            np.array([0, 0, self.TORSO_LINK_OFFSET_Z]) + self.neck_link_length * neck_z
        ).astype(np.float32)

        return calibrated

    def _clear_calibration(self):
        """Clear all calibration state."""
        self._calibration_neck_quat_inv = None
        self._calibration_lwrist_offset = None
        self._calibration_rwrist_offset = None
        self._calibration_lwrist_rot_offset = None
        self._calibration_rwrist_rot_offset = None
        self._override_robot_q = None

    def reset(self) -> None:
        """Reset calibration. Next process_smpl_pose() call will recalibrate."""
        self._clear_calibration()
        self._calibration_pending = True
        print(f"[{self.log_prefix}] Calibration reset, will re-calibrate on next frame")

    def reset_with_measured_q(self, body_q_measured: np.ndarray) -> None:
        """Recalibrate wrist offsets using measured robot body joints.
        Preserves neck calibration to avoid jumps from SMPL noise.
        Next process_smpl_pose() will recompute wrist offsets against FK of these joints."""
        # Preserve neck calibration — only clear wrist offsets
        self._calibration_lwrist_offset = None
        self._calibration_rwrist_offset = None
        self._calibration_lwrist_rot_offset = None
        self._calibration_rwrist_rot_offset = None
        self._override_robot_q = body_q_measured.copy()
        self._calibration_pending = True
        print(f"[{self.log_prefix}] Wrist recalibration pending (neck preserved, measured q)")


class PoseStreamer:
    """Encapsulates the pose streaming loop state and logic."""

    def __init__(
        self,
        socket,
        reader: "PicoReader | input_readers.IsaacTeleopReader",
        three_point: ThreePointPose,
        robot_model,
        robot_type: str,
        num_frames_to_send: int,
        target_fps: int,
        use_cuda: bool,
        record_dir: str,
        record_format: str,
        log_prefix: str = "PoseLoop",
        enable_head_tracking: bool = False,
        zmq_feedback_host: str | None = None,
        zmq_feedback_port: int | None = None,
    ):
        self.socket = socket
        self.reader = reader
        self.robot_model = robot_model
        self.embodiment = get_robot_embodiment(robot_type)
        self.num_frames_to_send = num_frames_to_send
        self.target_fps = target_fps
        self.record_dir = record_dir
        self.log_prefix = log_prefix

        # Injected dependencies
        self.reader = reader
        self.three_point = three_point

        self.device = (
            torch.device("cuda") if use_cuda and torch.cuda.is_available() else torch.device("cpu")
        )

        if record_dir:
            os.makedirs(record_dir, exist_ok=True)
        self.record_idx = 0

        self.left_hand_ik_solver, self.right_hand_ik_solver = init_hand_ik_solvers()
        self.h2_wrist_retargeter = (
            H2WristRetargeter(robot_model) if self.embodiment.robot_type == "h2" else None
        )
        self._wrist_fb_poller = (
            ZMQPoller(host=zmq_feedback_host, port=zmq_feedback_port, topic="h2_debug")
            if (
                self.h2_wrist_retargeter is not None
                and self.h2_wrist_retargeter.uses_measured_q
                and zmq_feedback_host
                and zmq_feedback_port is not None
            )
            else None
        )
        self._last_measured_q: np.ndarray | None = None
        self._last_measured_q_time: float = 0.0
        self._wrist_fb_stale_s: float = 0.25
        self.h2_head_retargeter = (
            H2HeadRetargeter()
            if self.embodiment.robot_type == "h2" and enable_head_tracking
            else None
        )
        if enable_head_tracking and self.h2_head_retargeter is None:
            raise ValueError("head tracking is currently supported only for --robot-type h2")
        if self.h2_head_retargeter is not None:
            print(
                "[PoseLoop] H2 PICO head tracking enabled "
                "(Spine3→Head neutral-calibrated, reference-PD targets)"
            )
        self._last_head_report_time = 0.0
        self.parent_indices = [
            -1,
            0,
            0,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            9,
            9,
            12,
            13,
            14,
            16,
            17,
            18,
            19,
            20,
            22,
            23,
        ][:24]

        self.step = 0
        self.last_fps_report = time.time()
        self.fps_counter = 0
        # NOTE: Sleep budget set to 95% of the ideal frame period so that the actual
        # FPS lands closer to target_fps despite per-frame processing overhead.
        self.frame_time = 0.95 / max(1, target_fps)
        self.frame_buffer = defaultdict(lambda: deque(maxlen=num_frames_to_send))

        self.prev_stamp_ns = None
        self.prev_smpl_pose_np = None
        self.prev_smpl_joints_np = None
        self.prev_legacy_smpl_joints_np = None
        self.prev_body_quat_np = None
        self.prev_body_poses_np = None
        self.next_target_ns = None
        self.frame_start = time.time()

        # Data collection button state tracking (edge-triggered)
        self.toggle_data_collection_last = False
        self.toggle_data_abort_last = False

        self.buffer_cleared = (
            True  # Start with buffer cleared - wait for full buffer before first send
        )
        self.yaw_accumulator = YawAccumulator(max_yaw_rate_rps=0.55)

    def reset_yaw(self):
        """Called when entering pose mode. Resets yaw only.
        Calibration is triggered separately by the operator (A+B+X+Y → calibrate_now)."""
        self.yaw_accumulator.reset()
        self.fps_counter = 0
        self.last_fps_report = time.time()

    def on_mode_exit(self):
        capture('pose_segment_end', frame_index=int(self.step))
        self.frame_buffer.clear()
        self.prev_stamp_ns = None
        self.prev_smpl_pose_np = None
        self.prev_smpl_joints_np = None
        self.prev_legacy_smpl_joints_np = None
        self.prev_body_quat_np = None
        self.prev_body_poses_np = None
        self.next_target_ns = None
        self.buffer_cleared = True
        self.step = 0
        self.fps_counter = 0
        self.last_fps_report = time.time()
        if self.h2_wrist_retargeter is not None:
            self.h2_wrist_retargeter.reset()
        self._last_measured_q = None
        self._last_measured_q_time = 0.0
        if self.h2_head_retargeter is not None:
            self.h2_head_retargeter.reset()

    def _poll_measured_q(self) -> np.ndarray | None:
        """Non-blocking read of latest 31-DOF body_q_measured for closed-loop H2 wrist tracking (None if stale)."""
        if self._wrist_fb_poller is None:
            return None
        now = time.monotonic()
        try:
            data = self._wrist_fb_poller.get_data(silent=True)
            if data is not None:
                unpacked = msgpack.unpackb(data, raw=False)
                raw_q = unpacked.get("body_q_measured") if isinstance(unpacked, dict) else None
                if raw_q is not None:
                    arr = np.asarray(raw_q, dtype=np.float64).reshape(-1)
                    if arr.size == self.embodiment.policy_num_joints and np.all(np.isfinite(arr)):
                        self._last_measured_q = arr
                        self._last_measured_q_time = now
        except Exception:
            pass
        if (
            self._last_measured_q is not None
            and (now - self._last_measured_q_time) <= self._wrist_fb_stale_s
        ):
            return self._last_measured_q
        return None

    def run_once(self):
        """Execute one iteration of the pose streaming loop."""
        sample = self.reader.get_latest()

        if sample is None:
            time.sleep(0.005)
            return
        body_ok, body_reason = validate_body_poses_np(sample.get("body_poses_np"))
        if not body_ok:
            now_bad = time.monotonic()
            if now_bad - getattr(self, "_last_bad_body_log", 0.0) >= 2.0:
                print(
                    f"[{self.log_prefix}] Skipping invalid body-tracking frame ({body_reason}); pausing POSE reference",
                    flush=True,
                )
                self._last_bad_body_log = now_bad
            time.sleep(0.005)
            return

        latest_data = compute_from_body_poses(
            self.parent_indices, self.device, sample["body_poses_np"]
        )
        left_menu_button, left_trigger, right_trigger, left_grip, right_grip = get_controller_inputs(
            self.reader
        )
        # Get A and B button states for data collection control
        a_pressed, b_pressed, x_pressed, y_pressed = get_abxy_buttons(self.reader)

        # Data collection toggle logic (edge-triggered)
        # Left grip + A = toggle_data_collection
        # Left grip + B = toggle_data_abort
        toggle_data_collection_tmp = a_pressed and left_grip > 0.5
        toggle_data_abort_tmp = b_pressed and left_grip > 0.5

        # Detect rising edge
        toggle_data_collection = toggle_data_collection_tmp and not self.toggle_data_collection_last
        toggle_data_abort = toggle_data_abort_tmp and not self.toggle_data_abort_last
        self.toggle_data_collection_last = toggle_data_collection_tmp
        self.toggle_data_abort_last = toggle_data_abort_tmp

        left_hand_joints, right_hand_joints = compute_hand_joints_from_inputs(
            self.left_hand_ik_solver,
            self.right_hand_ik_solver,
            left_trigger,
            left_grip,
            right_trigger,
            right_grip,
        )
        smpl_pose_np = (
            latest_data["smpl_pose"].detach().cpu().numpy()[:, :63].reshape(-1, 21, 3)[0]
        ).astype(np.float32)
        smpl_joints_np = (
            latest_data["smpl_joints_local"].detach().cpu().numpy()[0].astype(np.float32)
        )
        body_quat_np = (
            latest_data["global_orient_quat"].detach().cpu().numpy()[0].astype(np.float32)
        )
        curr_stamp_ns = int(sample.get("timestamp_ns", 0))
        step_ns = int(1e9 / max(1, self.target_fps))
        if self.prev_stamp_ns is None:
            self.prev_stamp_ns = curr_stamp_ns
            self.prev_smpl_pose_np = smpl_pose_np
            self.prev_smpl_joints_np = smpl_joints_np
            self.prev_legacy_smpl_joints_np = smpl_joints_np
            self.prev_body_quat_np = body_quat_np
            self.prev_body_poses_np = np.asarray(sample["body_poses_np"], dtype=np.float32).copy()
            self.next_target_ns = curr_stamp_ns
            return
        if curr_stamp_ns <= self.prev_stamp_ns:
            return
        if self.next_target_ns is None:
            self.next_target_ns = self.prev_stamp_ns + step_ns
        if self.next_target_ns < self.prev_stamp_ns:
            self.next_target_ns = self.prev_stamp_ns
        if self.next_target_ns > curr_stamp_ns:
            return
        denom = float(curr_stamp_ns - self.prev_stamp_ns)
        alpha = float(self.next_target_ns - self.prev_stamp_ns) / denom if denom > 0.0 else 1.0
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0
        use_legacy_joints = (
            (1.0 - alpha) * self.prev_legacy_smpl_joints_np + alpha * smpl_joints_np
        )
        use_pose = _interp_pose_axis_angle(self.prev_smpl_pose_np, smpl_pose_np, alpha).astype(
            np.float32
        )
        use_body_quat = _quat_lerp_normalized(self.prev_body_quat_np, body_quat_np, alpha).astype(
            np.float32
        )
        use_body_poses = interpolate_xrobot_body_poses(
            self.prev_body_poses_np, sample["body_poses_np"], alpha
        )
        N = len(self.frame_buffer["frame_index"])

        ##### From @Jiefeng for directly setting the joint position ######
        joint_pos = np.zeros(self.embodiment.policy_num_joints)
        body_pose = use_pose.reshape(-1, 21, 3)

        # Head tracking is an explicit opt-in side channel.  The SMPL/VR
        # 3-point input remains unchanged; only H2 WBC policy slots 11/16 are
        # populated.  Under the H2 reference-pd contract the deployer follows
        # these targets while policy head actions remain frozen.
        if self.h2_head_retargeter is not None:
            head_result = self.h2_head_retargeter.retarget(use_body_poses)
            joint_pos[H2_HEAD_PITCH_POLICY_INDEX], joint_pos[H2_HEAD_YAW_POLICY_INDEX] = (
                head_result.policy_values
            )
            now = time.monotonic()
            if now - self._last_head_report_time >= 5.0:
                print(
                    f"[{self.log_prefix}] head target pitch={head_result.pitch:+.3f} "
                    f"yaw={head_result.yaw:+.3f} residual="
                    f"{np.degrees(head_result.orientation_residual_rad):.1f}deg"
                )
                self._last_head_report_time = now

        SMPL_L_ELBOW_IDX = 17
        SMPL_L_WRIST_IDX = 19
        SMPL_R_ELBOW_IDX = 18
        SMPL_R_WRIST_IDX = 20

        left_wrist_roll_idx, left_wrist_pitch_idx, left_wrist_yaw_idx = (
            self.embodiment.left_wrist_policy_indices
        )
        right_wrist_roll_idx, right_wrist_pitch_idx, right_wrist_yaw_idx = (
            self.embodiment.right_wrist_policy_indices
        )
        if self.h2_wrist_retargeter is not None:
            h2_wrist_result = self.h2_wrist_retargeter.retarget(
                use_body_poses, measured_q=self._poll_measured_q()
            )
            (
                left_wrist_roll,
                left_wrist_pitch,
                left_wrist_yaw,
                right_wrist_roll,
                right_wrist_pitch,
                right_wrist_yaw,
            ) = h2_wrist_result.wrist_joint_positions
            joint_pos[left_wrist_roll_idx] = left_wrist_roll
            joint_pos[left_wrist_pitch_idx] = left_wrist_pitch
            joint_pos[left_wrist_yaw_idx] = left_wrist_yaw
            joint_pos[right_wrist_roll_idx] = right_wrist_roll
            joint_pos[right_wrist_pitch_idx] = right_wrist_pitch
            joint_pos[right_wrist_yaw_idx] = right_wrist_yaw
        else:
            smpl_l_elbow_aa = body_pose[:, SMPL_L_ELBOW_IDX]
            smpl_l_wrist_aa = body_pose[:, SMPL_L_WRIST_IDX]
            smpl_r_elbow_aa = body_pose[:, SMPL_R_ELBOW_IDX]
            smpl_r_wrist_aa = body_pose[:, SMPL_R_WRIST_IDX]

            g1_l_elbow_axis = np.array([0, 1, 0])
            g1_l_elbow_q_twist, g1_l_elbow_q_swing = decompose_rotation_aa(
                smpl_l_elbow_aa, g1_l_elbow_axis
            )

            g1_r_elbow_axis = np.array([0, 1, 0])
            g1_r_elbow_q_twist, g1_r_elbow_q_swing = decompose_rotation_aa(
                smpl_r_elbow_aa, g1_r_elbow_axis
            )

            # Move elbow roll/yaw into wrist while preserving wrist pitch from SMPL
            l_elbow_swing_euler = R.from_quat(
                g1_l_elbow_q_swing[:, [1, 2, 3, 0]]
            ).as_euler("XYZ", degrees=False)
            r_elbow_swing_euler = R.from_quat(
                g1_r_elbow_q_swing[:, [1, 2, 3, 0]]
            ).as_euler("XYZ", degrees=False)

            l_wrist_euler = R.from_rotvec(smpl_l_wrist_aa).as_euler("XYZ", degrees=False)
            r_wrist_euler = R.from_rotvec(smpl_r_wrist_aa).as_euler("XYZ", degrees=False)

            g1_l_wrist_roll = l_elbow_swing_euler[:, 0] + l_wrist_euler[:, 0]
            g1_l_wrist_pitch = -l_wrist_euler[:, 1]
            g1_l_wrist_yaw = l_elbow_swing_euler[:, 2] + l_wrist_euler[:, 2]

            g1_r_wrist_roll = -(r_elbow_swing_euler[:, 0] + r_wrist_euler[:, 0])
            g1_r_wrist_pitch = -r_wrist_euler[:, 1]
            g1_r_wrist_yaw = r_elbow_swing_euler[:, 2] + r_wrist_euler[:, 2]

            joint_pos[left_wrist_roll_idx] = g1_l_wrist_roll[0]
            joint_pos[left_wrist_pitch_idx] = -g1_l_wrist_pitch[0]
            joint_pos[left_wrist_yaw_idx] = g1_l_wrist_yaw[0]

            joint_pos[right_wrist_roll_idx] = g1_r_wrist_roll[0]
            joint_pos[right_wrist_pitch_idx] = g1_r_wrist_pitch[0]
            joint_pos[right_wrist_yaw_idx] = g1_r_wrist_yaw[0]

        # Mode 2 was trained on these generic human-SMPL landmarks. H2-specific
        # retargeting belongs only in the six wrist-q side channel above.
        use_joints = use_legacy_joints

        # Process SMPL pose to get calibrated 3-point VR pose and update visualization
        # Pass SMPL local joints for optional body visualization in the VR3Pt viewer
        smpl_joints_for_vis = (
            use_joints if self.three_point.enable_smpl_vis else None
        )
        vr_3pt_pose = self.three_point.process_smpl_pose(
            sample["body_poses_np"], smpl_joints_local=smpl_joints_for_vis
        )
        capture('smpl_resampled_frame', frame_index=int(self.step), target_device_ns=int(self.next_target_ns),
                source_device_ns=curr_stamp_ns, source_previous_ns=int(self.prev_stamp_ns), alpha=float(alpha),
                smpl_pose=use_pose, smpl_joints=use_joints, body_quat_w=use_body_quat,
                joint_pos=joint_pos, vr_3pt_pose=vr_3pt_pose)
        ##### From @Jiefeng for directly setting the joint position ######

        self.frame_buffer["smpl_pose"].append(use_pose)
        self.frame_buffer["smpl_joints"].append(use_joints)
        self.frame_buffer["body_quat_w"].append(use_body_quat)
        self.frame_buffer["frame_index"].append(int(self.step))
        self.frame_buffer["joint_pos"].append(joint_pos)
        pico_dt = float(sample.get("dt", 0.0))
        pico_fps = float(sample.get("fps", 0.0))
        N = len(self.frame_buffer["frame_index"])

        # Wait for buffer to be completely filled before sending first message after clearing
        buffer_is_full = len(self.frame_buffer["frame_index"]) >= self.num_frames_to_send
        if buffer_is_full and self.buffer_cleared:
            # Buffer is now full with fresh data, can start sending
            self.buffer_cleared = False

        # Get joystick axes for yaw accumulation
        _, _, rx, _ = get_controller_axes(self.reader)
        self.yaw_accumulator.update(rx, self.frame_time)

        # Only send if buffer is full and we're not waiting for fresh data
        if buffer_is_full and not self.buffer_cleared:
            numpy_data = {
                "smpl_pose": np.stack((self.frame_buffer["smpl_pose"]), axis=0),
                "smpl_joints": np.stack((self.frame_buffer["smpl_joints"]), axis=0),
                "body_quat_w": np.stack((self.frame_buffer["body_quat_w"]), axis=0),
                "joint_pos": np.stack((self.frame_buffer["joint_pos"]), axis=0),
                "joint_vel": np.zeros((N, self.embodiment.policy_num_joints)),
                "vr_position": vr_3pt_pose[:, :3].flatten(),
                "vr_orientation": vr_3pt_pose[:, 3:].flatten(),
                "frame_index": np.array((self.frame_buffer["frame_index"]), dtype=np.int64),
                "left_trigger": np.array([left_trigger], dtype=np.float32),
                "right_trigger": np.array([right_trigger], dtype=np.float32),
                "left_grip": np.array([left_grip], dtype=np.float32),
                "right_grip": np.array([right_grip], dtype=np.float32),
                "pico_dt": np.array([pico_dt], dtype=np.float32),
                "pico_fps": np.array([pico_fps], dtype=np.float32),
                "timestamp_realtime": np.array(
                    [sample.get("timestamp_realtime", 0.0)], dtype=np.float64
                ),
                "timestamp_monotonic": np.array(
                    [sample.get("timestamp_monotonic", 0.0)], dtype=np.float64
                ),
                "left_hand_joints": left_hand_joints.reshape(-1).astype(np.float32),
                "right_hand_joints": right_hand_joints.reshape(-1).astype(np.float32),
                "toggle_data_collection": np.array([toggle_data_collection], dtype=bool),
                "toggle_data_abort": np.array([toggle_data_abort], dtype=bool),
                "heading_increment": np.array(
                    [self.yaw_accumulator.yaw_angle_change()], dtype=np.float32
                ),
            }

            packed_message = pack_pose_message(numpy_data, topic="pose")
            self.socket.send(packed_message)

            if self.record_dir:
                out_path = os.path.join(self.record_dir, f"pose_{self.record_idx:06d}.npz")
                np.savez_compressed(out_path, **numpy_data)
                self.record_idx += 1

        self.step += 1
        self.next_target_ns += step_ns
        self.prev_stamp_ns = curr_stamp_ns
        self.prev_smpl_pose_np = smpl_pose_np
        self.prev_smpl_joints_np = smpl_joints_np
        self.prev_legacy_smpl_joints_np = smpl_joints_np
        self.prev_body_quat_np = body_quat_np
        self.prev_body_poses_np = np.asarray(sample["body_poses_np"], dtype=np.float32).copy()
        self.fps_counter += 1
        current_time = time.time()
        if current_time - self.last_fps_report >= 5.0:
            fps = self.fps_counter / (current_time - self.last_fps_report)
            print(f"[{self.log_prefix}] FPS: {fps:.2f}, Step: {self.step}")
            self.fps_counter = 0
            self.last_fps_report = current_time
        elapsed = time.time() - self.frame_start
        if elapsed < self.frame_time:
            time.sleep(self.frame_time - elapsed)
        self.frame_start = time.time()


def _init_input_source(
    input_source: str,
    buffer_size: int,
    replay_input: str = "",
    replay_loop: bool = True,
) -> "PicoReader | input_readers.IsaacTeleopReader | input_readers.XRobotReplayReader":
    """Create, start, and wait for readiness of the requested teleop input source."""
    if input_source == "replay":
        if not replay_input:
            raise ValueError("--replay-input is required with --input-source replay")
        reader = input_readers.XRobotReplayReader(replay_input, loop=replay_loop)
        reader.start()
        print(f"Using XRobot replay: {reader.path} ({reader.fps:.2f} FPS)")
        while reader.get_latest() is None:
            time.sleep(0.001)
        return reader

    if input_source == "isaac-teleop":
        reader = input_readers.IsaacTeleopReader(max_queue_size=buffer_size)
        reader.start()
        print("Using Isaac Teleop (in-process CloudXR / DeviceIO), waiting for data...")
        while reader.get_latest() is None:
            print("waiting for Isaac Teleop body data (connect the headset to CloudXR)...")
            time.sleep(1)
        return reader

    if xrt is None:
        raise ImportError(
            "XRoboToolkit SDK not available. Install xrobotoolkit_sdk to run Pico streaming."
        )

    _maybe_autostart_xrt_service()
    xrt.init()
    print("Waiting for PICO controller or body tracking data...", flush=True)
    while not xrt.is_body_data_available():
        _, ctrl_alive = read_xrt_controller_snapshot(xrt)
        if ctrl_alive:
            print(
                "[PicoInit] PICO controllers online (no full-body trackers detected); continuing in PLANNER mode",
                flush=True,
            )
            break
        print("waiting for PICO controller / body data...", flush=True)
        time.sleep(0.5)

    reader = PicoReader(max_queue_size=buffer_size)
    reader.start()
    return reader


def run_pico(
    buffer_size: int = 15,
    port: int = 5556,
    num_frames_to_send: int = 5,
    target_fps: int = 50,
    use_cuda: bool = False,
    record_dir: str = "",
    record_format: str = "npz",
    enable_vis_vr3pt: bool = False,
    with_robot_vis: bool = True,
    enable_waist_tracking: bool = False,
    enable_smpl_vis: bool = False,
    input_source: str = "xrt",
    replay_input: str = "",
    replay_loop: bool = True,
    robot_type: str = "h2",
    enable_head_tracking: bool = False,
):
    """Run body tracking with real-time visualization and ZMQ streaming."""
    reader = _init_input_source(input_source, buffer_size, replay_input, replay_loop)
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.bind(f"tcp://{os.environ.get('H2WBC_ZMQ_BIND_HOST', '127.0.0.1')}:{port}")
    time.sleep(0.1)
    print(f"ZMQ socket bound to port {port}")
    if build_command_message is not None and build_planner_message is not None:
        try:
            socket.send(build_command_message(start=False, stop=False, planner=False))
            socket.send(build_planner_message(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], -1.0, -1.0))
        except Exception as e:
            print(f"Warning: failed to send initial command/planner messages: {e}")
    try:
        _pose_stream_common(
            socket=socket,
            buffer_size=buffer_size,
            num_frames_to_send=num_frames_to_send,
            target_fps=target_fps,
            use_cuda=use_cuda,
            record_dir=record_dir,
            record_format=record_format,
            stop_event=None,
            log_prefix="Main",
            enable_vis_vr3pt=enable_vis_vr3pt,
            with_robot_vis=with_robot_vis,
            enable_waist_tracking=enable_waist_tracking,
            enable_smpl_vis=enable_smpl_vis,
            reader=reader,
            robot_type=robot_type,
            enable_head_tracking=enable_head_tracking,
        )
    finally:
        socket.close()
        context.term()
        print("Threads stopped, ZMQ socket closed")


class FeedbackReader:
    """Reads feedback from robot via ZMQ and processes measured upper body position to use as frozen targets."""

    def __init__(
        self,
        robot_model,
        zmq_feedback_host: str = "localhost",
        zmq_feedback_port: int = 5557,
    ):
        self.robot_model = robot_model
        self.poller = ZMQPoller(host=zmq_feedback_host, port=zmq_feedback_port, topic="h2_debug")

        self.upper_body_joint_indices = self._get_upper_body_joint_indices()

        self.upper_body_position_target = None
        self.left_hand_position_target = None
        self.right_hand_position_target = None
        # Full body joint configuration (29 DOFs) as measured from robot,
        # used for FK when recalibrating VR 3PT tracking against actual robot pose
        self.full_body_q_measured: np.ndarray | None = None

    def _get_upper_body_joint_indices(self) -> list[int]:
        try:
            return list(get_body_group_indices(self.robot_model, "planner_upper_body"))
        except ValueError:
            return list(get_body_group_indices(self.robot_model, "upper_body_no_hands"))

    def poll_feedback(self):
        """Poll for feedback once, and update internal state."""
        (
            self.upper_body_position_target,
            self.left_hand_position_target,
            self.right_hand_position_target,
            self.full_body_q_measured,
        ) = self._process_upper_body_position_targets()
        print("[PlannerLoop] Saved upper body position target:", self.upper_body_position_target)

    def _process_upper_body_position_targets(
        self,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        data = self.poller.get_data()

        if data is None:
            print("[PlannerLoop] No feedback data received")
            return None, None, None, None

        unpacked = msgpack.unpackb(data, raw=False)
        full_body_q = None
        if "body_q_measured" in unpacked:
            body_q_swizzled = unpacked["body_q_measured"]
            full_body_q = np.array(body_q_swizzled, dtype=np.float64)
            body_q = [body_q_swizzled[i] for i in self.upper_body_joint_indices]
        else:
            print("[PlannerLoop] body_q_measured not in feedback data")
            body_q = None

        if "left_hand_q_measured" in unpacked:
            left_hand_q = unpacked["left_hand_q_measured"]
        else:
            print("[PlannerLoop] left_hand_q_measured not in feedback data")
            left_hand_q = None

        if "right_hand_q_measured" in unpacked:
            right_hand_q = unpacked["right_hand_q_measured"]
        else:
            print("[PlannerLoop] right_hand_q_measured not in feedback data")
            right_hand_q = None

        return body_q, left_hand_q, right_hand_q, full_body_q


class PlannerStreamer:
    """Encapsulates the planner control loop state and logic."""

    def __init__(
        self,
        socket,
        reader: "PicoReader | input_readers.IsaacTeleopReader",
        three_point: ThreePointPose,
        robot_model,
        poll_hz: int = 20,
        zmq_feedback_host: str = "localhost",
        zmq_feedback_port: int = 5557,
        control_scheme: str = "standard",
    ):
        self.socket = socket
        self.reader = reader
        self.three_point = three_point
        self.feedback_reader = FeedbackReader(
            robot_model=robot_model,
            zmq_feedback_host=zmq_feedback_host, zmq_feedback_port=zmq_feedback_port
        )

        self.dt = 1.0 / max(1, poll_hz)
        # Current locomotion mode, default IDLE
        self.mode = LocomotionMode.IDLE
        self.prev_ab = False
        self.prev_xy = False
        self.control_scheme = resolve_control_scheme(control_scheme)
        # Persistent facing buffer (unit vector on XY plane)
        self.yaw_accumulator = YawAccumulator(max_yaw_rate_rps=0.55)
        self.last_send = time.time()
        self.last_xrt_timestamp = None

        # Hand IK solvers for trigger-controlled hand open/close in VR 3PT mode
        self.left_hand_ik_solver, self.right_hand_ik_solver = init_hand_ik_solvers()

    def reset_yaw(self):
        """Called when entering planner mode. Resets state for fresh start."""
        self.yaw_accumulator.reset()

    def save_upper_body_position_target(self):
        """Poll feedback and save upper body position target."""
        self.feedback_reader.poll_feedback()

    def recalibrate_for_vr3pt(self):
        """
        Recalibrate VR 3-point pose tracking using the robot's current measured joints.

        Polls the h2_debug feedback to get the robot's actual joint state, then
        schedules recalibration so VR tracking aligns with the robot's current pose.
        This prevents sudden jumps when entering VR 3PT mode from PLANNER mode.
        """
        self.feedback_reader.poll_feedback()
        if self.feedback_reader.full_body_q_measured is not None:
            self.three_point.reset_with_measured_q(self.feedback_reader.full_body_q_measured)
            print("[PlannerLoop] VR 3PT recalibration scheduled with measured robot pose")
        else:
            # Fallback: use zeros if no feedback available
            print(
                "[PlannerLoop] WARNING: No feedback data for VR 3PT recalibration, "
                "using zero body_q as fallback"
            )
            self.three_point.reset_with_measured_q(
                np.zeros(
                    len(self.three_point._robot_model.supplemental_info.body_actuated_joints),
                    dtype=np.float64,
                )
            )

    def run_once(self, stream_mode: StreamMode):
        """Execute one iteration of the planner control loop."""
        try:
            # Avoid sending old commands if XRT timestamp hasn't advanced, in case of headset disconnect
            xrt_timestamp = self.reader.get_timestamp_ns()
            if xrt_timestamp == self.last_xrt_timestamp:
                return
            self.last_xrt_timestamp = xrt_timestamp

            # A+B => next mode; X+Y => previous mode (rising edges).
            # Standard stick scheme keeps walk/stand on buttons.
            a_pressed, b_pressed, x_pressed, y_pressed = get_abxy_buttons(self.reader)
            ab_now = bool(a_pressed) and bool(b_pressed) and not (x_pressed or y_pressed)
            xy_now = bool(x_pressed) and bool(y_pressed) and not (a_pressed or b_pressed)
            if ab_now and not self.prev_ab:
                self.mode = LocomotionMode(min(LocomotionMode.SLOW_WALK, self.mode + 1))
                label = (
                    "1: WALK (0.25-0.70 m/s)"
                    if self.mode == LocomotionMode.SLOW_WALK
                    else f"{self.mode.value}: {self.mode.name}"
                )
                print(f"[PlannerLoop] Mode -> {label}")
            if xy_now and not self.prev_xy:
                self.mode = LocomotionMode(max(LocomotionMode.IDLE, self.mode - 1))
                label = (
                    "0: IDLE (stand)"
                    if self.mode == LocomotionMode.IDLE
                    else f"{self.mode.value}: {self.mode.name}"
                )
                print(f"[PlannerLoop] Mode -> {label}")
            self.prev_ab = ab_now
            self.prev_xy = xy_now

            # Read axes/joysticks to control movement, facing, speed and mode
            lx, ly, rx, ry = get_controller_axes(self.reader)

            # Facing from RIGHT stick: continuous yaw based on rx
            facing = self.yaw_accumulator.update(rx, self.dt)

            raw_mag = np.hypot(lx, ly)
            raw_mag = np.clip(raw_mag, 0.0, 1.0)
            if np.abs(raw_mag) < JOYSTICK_DEADZONE:
                mag = 0.0
                speed = -1.0
                mode_to_send = LocomotionMode.IDLE
            else:
                mag = (raw_mag - JOYSTICK_DEADZONE) / (1.0 - JOYSTICK_DEADZONE)
                if mag > 1.0:
                    mag = 1.0
                mode_to_send = self.mode

                if self.mode == LocomotionMode.SLOW_WALK:
                    speed = 0.25 + 0.45 * mag  # 0.25 .. 0.70 (single full-speed omni gear)
                elif self.mode == LocomotionMode.WALK:
                    speed = 0.6 + 0.6 * mag  # 0.6 .. 1.2
                elif self.mode == LocomotionMode.RUN:
                    speed = 1.2 + 0.6 * mag  # 1.2 .. 1.8
                else:
                    speed = mag  # default 0 .. 1.0

            denom = raw_mag if raw_mag > 0.0 else 1.0
            scale = mag / denom
            movement_local = np.array([-lx, ly]) * scale
            perp_x, perp_y = -facing[1], facing[0]
            rotation_facing = np.array([[perp_x, perp_y], [facing[0], facing[1]]])
            movement_global = rotation_facing @ movement_local
            movement = [movement_global[0], movement_global[1], 0.0]

            upper_body_position = None
            left_hand_position = None
            right_hand_position = None
            if stream_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY:
                upper_body_position = self.feedback_reader.upper_body_position_target
                left_hand_position = self.feedback_reader.left_hand_position_target
                right_hand_position = self.feedback_reader.right_hand_position_target

            vr_3pt_position = None
            vr_3pt_orientation = None
            vr_3pt_compliance = None
            if stream_mode == StreamMode.PLANNER_VR_3PT:
                sample = self.reader.get_latest()
                if sample is not None:
                    pass  # Hybrid VR3PT active (logged on mode entry)
                    vr_3pt_pose = self.three_point.process_smpl_pose(sample["body_poses_np"])
                    vr_3pt_position = (vr_3pt_pose[:, :3].flatten()).tolist()
                    vr_3pt_orientation = vr_3pt_pose[:, 3:].flatten().tolist()

                # Compute hand joints from trigger/grip inputs so operator can
                # control hand open/close while in VR 3PT mode
                (
                    left_menu_button,
                    left_trigger,
                    right_trigger,
                    left_grip,
                    right_grip,
                ) = get_controller_inputs(self.reader)
                lh_joints, rh_joints = compute_hand_joints_from_inputs(
                    self.left_hand_ik_solver,
                    self.right_hand_ik_solver,
                    left_trigger,
                    left_grip,
                    right_trigger,
                    right_grip,
                )
                left_hand_position = lh_joints.reshape(-1).astype(np.float32).tolist()
                right_hand_position = rh_joints.reshape(-1).astype(np.float32).tolist()

            msg = build_planner_message(
                mode_to_send.value,
                movement,
                facing,
                speed=speed,
                height=-1.0,
                upper_body_position=upper_body_position,
                left_hand_position=left_hand_position,
                right_hand_position=right_hand_position,
                vr_3pt_position=vr_3pt_position,
                vr_3pt_orientation=vr_3pt_orientation,
                vr_3pt_compliance=vr_3pt_compliance,
            )
            self.socket.send(msg)
        except Exception as e:
            import traceback

            print(f"[PlannerLoop] error: {e}")
            traceback.print_exc()
            raise

        # pacing
        now = time.time()
        sleep_t = self.dt - (now - self.last_send)
        if sleep_t > 0:
            time.sleep(sleep_t)
        self.last_send = time.time()


def run_pico_manager(
    port: int = 5556,
    buffer_size: int = 15,
    num_frames_to_send: int = 5,
    target_fps: int = 50,
    use_cuda: bool = False,
    record_dir: str = "",
    record_format: str = "npz",
    zmq_feedback_host: str = "localhost",
    zmq_feedback_port: int = 5557,
    enable_vis_vr3pt: bool = False,
    with_robot_vis: bool = True,
    enable_waist_tracking: bool = False,
    enable_smpl_vis: bool = False,
    input_source: str = "xrt",
    replay_input: str = "",
    replay_loop: bool = True,
    robot_type: str = "h2",
    pose_only: bool | None = None,
    control_scheme: str = "standard",
    enable_head_tracking: bool = False,
):
    """
    Manager: creates shared PUB socket and runs pose/planner streamers based on current mode.
    PICO controller input:
      A+X: Toggle between planner and pose mode
      A+B+X+Y: Toggle policy start/stop
      right-stick click: toggle pose / planner
      X: e-stop
    """
    control_scheme = resolve_control_scheme(control_scheme)
    pose_only = resolve_pose_only(robot_type, pose_only, control_scheme=control_scheme)
    reader = _init_input_source(input_source, buffer_size, replay_input, replay_loop)

    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.bind(f"tcp://{os.environ.get('H2WBC_ZMQ_BIND_HOST', '127.0.0.1')}:{port}")
    time.sleep(0.1)
    print(f"[Manager] ZMQ socket bound to port {port}")

    # Print available locomotion modes only when a planner-backed mode is enabled.
    if not pose_only:
        print("[Manager] Available planner modes (single omni walking gear):")
        print("  0: IDLE (stand)")
        print("  1: WALK (0.25-0.70 m/s omni)")

    robot_model = instantiate_robot_model(robot_type)
    three_point = ThreePointPose(
        enable_vis_vr3pt=enable_vis_vr3pt,
        with_robot_vis=with_robot_vis,
        enable_waist_tracking=enable_waist_tracking,
        enable_smpl_vis=enable_smpl_vis,
        log_prefix="PoseLoop",
        robot_model=robot_model,
        robot_type=robot_type,
    )

    pose_streamer = PoseStreamer(
        socket=socket,
        reader=reader,
        three_point=three_point,
        robot_model=robot_model,
        robot_type=robot_type,
        num_frames_to_send=num_frames_to_send,
        target_fps=target_fps,
        use_cuda=use_cuda,
        record_dir=record_dir,
        record_format=record_format,
        log_prefix="PoseLoop",
        enable_head_tracking=enable_head_tracking,
        zmq_feedback_host=zmq_feedback_host,
        zmq_feedback_port=zmq_feedback_port,
    )
    planner_streamer = None
    if not pose_only:
        planner_streamer = PlannerStreamer(
            socket=socket,
            reader=reader,
            three_point=three_point,
            robot_model=robot_model,
            poll_hz=20,
            zmq_feedback_host=zmq_feedback_host,
            zmq_feedback_port=zmq_feedback_port,
            control_scheme=control_scheme,
        )

    # State machine diagram:
    #
    #   Chain 1 (by_pressed enters/exits, left_axis_click toggles sub-mode):
    #     POSE <--(by)--> PLANNER_FROZEN_UPPER_BODY <--(left_axis_click)--> PLANNER_VR_3PT
    #                                                                         |
    #                                                                    (by)--> POSE
    #
    #   Chain 2 (ax_pressed enters/exits, left_axis_click toggles sub-mode):
    #     POSE <--(ax)--> PLANNER <--(left_axis_click)--> PLANNER_VR_3PT
    #                                                        |
    #                                                   (ax)--> POSE
    #
    #   Upstream emergency stop from any active mode: A+B+X+Y --> OFF
    #   POSE_PAUSE: left_menu_button held --> POSE_PAUSE, released --> POSE
    #
    if pose_only:
        print("Manager controls (POSE only): A+B+X+Y=start, X=e-stop, left menu=pause")
    else:
        print(
            "Manager controls: A+B+X+Y=start/stop, A+X=PLANNER/POSE, "
            "A+B=walk enable, X+Y=stand/idle; single X has no stop action"
        )
    current_mode = StreamMode.OFF
    # Track which mode VR_3PT was entered from, so left_axis_click returns to it.
    # Will be either PLANNER or PLANNER_FROZEN_UPPER_BODY.
    vr3pt_parent_mode = StreamMode.PLANNER
    prev_toggle_dc = False
    prev_toggle_da = False
    try:
        prev_ax_pressed = False
        prev_by_pressed = False
        prev_start_combo = False
        prev_axis_click = False
        prev_x_pressed = False
        last_pause_stamp = None
        last_mgr_state_send = 0.0
        last_mgr_state_val = None
        pending_exit_mode = None
        while True:
            # Poll Pico controller for buttons/axes
            a_pressed, b_pressed, x_pressed, y_pressed = get_abxy_buttons(reader)

            left_menu_button, _, _, left_grip_mgr, _ = get_controller_inputs(reader)

            left_axis_click, right_axis_click = get_axis_clicks(reader)
            axis_click = left_axis_click

            # Rising edge: A+X pressed together -> toggle POSE/PLANNER mode
            ax_pressed = (a_pressed) and (x_pressed)

            # Rising edge: B+Y pressed together -> toggle POSE/PLANNER_FROZEN_UPPER_BODY mode
            by_pressed = (b_pressed) and (y_pressed)

            # Rising edge: A+B+X+Y pressed together -> toggle policy start/stop
            start_combo = (a_pressed) and (b_pressed) and (x_pressed) and (y_pressed)

            start_toggle = start_combo and not prev_start_combo
            new_mode = select_stream_mode(
                current_mode,
                start_toggle=start_toggle,
                ax_toggle=ax_pressed and not prev_ax_pressed,
                by_toggle=False,
                axis_click_toggle=axis_click and not prev_axis_click,
                menu_pressed=left_menu_button,
                pose_only=pose_only,
                vr3pt_parent_mode=vr3pt_parent_mode,
                control_scheme=control_scheme,
            )

            # Runtime body-pose health gate: block POSE (A+X) and Hybrid VR3PT whenever
            # body tracking is unworn, stale, or anatomically invalid; keep PLANNER unlocked.
            if new_mode in (StreamMode.POSE, StreamMode.PLANNER_VR_3PT):
                body_ok, body_reason = check_body_pose_health(reader)
                if not body_ok:
                    if new_mode != current_mode:
                        print(
                            f"[Manager] Blocked {current_mode.name} -> {new_mode.name}: "
                            f"no valid body tracking ({body_reason}); PLANNER mode only",
                            flush=True,
                        )
                        new_mode = current_mode
                    elif current_mode == StreamMode.PLANNER_VR_3PT:
                        print(
                            f"[Manager] Body tracking invalid ({body_reason}); falling back to PLANNER",
                            flush=True,
                        )
                        new_mode = StreamMode.PLANNER

            if current_mode == StreamMode.OFF and new_mode != StreamMode.OFF:
                # The operator should hold the zero-reference pose for startup calibration.
                sample = reader.get_latest()
                if sample is not None:
                    three_point.calibrate_now(sample["body_poses_np"])
                    if hasattr(reader, "neutral_body"):
                        reader.neutral_body = np.array(sample["body_poses_np"], dtype=float, copy=True)
                else:
                    print("[Manager] WARNING: No SMPL data available for calibration")

            # Bidirectional smooth blend between PLANNER and POSE (never delays OFF/stop).
            if pending_exit_mode is not None:
                if new_mode == StreamMode.OFF:
                    pending_exit_mode = None
                    if hasattr(reader, "cancel_blend"):
                        reader.cancel_blend()
                elif (ax_pressed and not prev_ax_pressed):
                    # Operator toggled A+X again during exit blend -> smoothly resume POSE.
                    cur_sample = reader.get_latest()
                    pending_exit_mode = None
                    if hasattr(reader, "start_enter_pose_blend"):
                        reader.start_enter_pose_blend(
                            from_body=cur_sample["body_poses_np"] if cur_sample is not None else None
                        )
                    new_mode = StreamMode.POSE
                elif hasattr(reader, "exit_blend_done") and reader.exit_blend_done():
                    new_mode = pending_exit_mode
                    pending_exit_mode = None
                    reader.cancel_blend()
                elif new_mode == StreamMode.POSE_PAUSE:
                    pass
                else:
                    # Keep streaming POSE ease-out frames until standing neutral is reached.
                    body_ok_exit, _ = check_body_pose_health(reader)
                    if not body_ok_exit:
                        new_mode = pending_exit_mode
                        pending_exit_mode = None
                        if hasattr(reader, "cancel_blend"):
                            reader.cancel_blend()
                    else:
                        new_mode = StreamMode.POSE
            elif (
                current_mode == StreamMode.POSE
                and new_mode in (StreamMode.PLANNER, StreamMode.PLANNER_FROZEN_UPPER_BODY)
                and hasattr(reader, "start_exit_pose_blend")
            ):
                cur_sample = reader.get_latest()
                if cur_sample is not None and reader.start_exit_pose_blend(cur_sample["body_poses_np"]):
                    pending_exit_mode = new_mode
                    new_mode = StreamMode.POSE

            # Handle mode transitions before running loop
            if new_mode != current_mode:
                if current_mode == StreamMode.POSE:
                    pose_streamer.on_mode_exit()
                    if hasattr(reader, "cancel_blend"):
                        reader.cancel_blend()

                # Track parent when entering VR_3PT
                if new_mode == StreamMode.PLANNER_VR_3PT:
                    vr3pt_parent_mode = current_mode
                    print(f"[Manager] VR_3PT parent: {vr3pt_parent_mode.name}")

                if new_mode == StreamMode.POSE:
                    pose_streamer.reset_yaw()
                    if (
                        current_mode not in (StreamMode.POSE, StreamMode.POSE_PAUSE)
                        and hasattr(reader, "start_enter_pose_blend")
                    ):
                        reader.start_enter_pose_blend()
                elif new_mode == StreamMode.PLANNER and current_mode != StreamMode.PLANNER_VR_3PT:
                    # Only reset yaw when freshly entering PLANNER from POSE,
                    # not when returning from VR_3PT sub-mode
                    assert planner_streamer is not None
                    planner_streamer.reset_yaw()
                elif new_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY:
                    assert planner_streamer is not None
                    if current_mode != StreamMode.PLANNER_VR_3PT:
                        # Freshly entering from POSE: reset yaw and grab initial targets
                        planner_streamer.reset_yaw()
                    # Always re-grab the latest robot state as frozen targets,
                    # whether entering from POSE or returning from VR_3PT
                    # (the old targets are stale after VR_3PT moved the arms)
                    planner_streamer.save_upper_body_position_target()
                elif new_mode == StreamMode.PLANNER_VR_3PT:
                    assert planner_streamer is not None
                    # Recalibrate VR tracking against the robot's actual current pose
                    # (read via h2_debug feedback + FK) to prevent sudden jumps
                    planner_streamer.recalibrate_for_vr3pt()

            # Run one iteration of the new mode
            if new_mode == StreamMode.POSE:
                pose_streamer.run_once()
            elif (
                new_mode == StreamMode.PLANNER
                or new_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY
                or new_mode == StreamMode.PLANNER_VR_3PT
            ):
                assert planner_streamer is not None
                planner_streamer.run_once(new_mode)

            if new_mode == StreamMode.POSE_PAUSE:
                stamp = reader.get_timestamp_ns()
                if stamp != last_pause_stamp:
                    socket.send(pack_pose_message(
                        {"paused": np.array([True], dtype=bool)}, topic="pose_pause"))
                    last_pause_stamp = stamp
                time.sleep(0.01)

            # Make sure to send command messages after loop iteration to ensure data arrives before mode switch
            if new_mode != current_mode:
                if new_mode == StreamMode.OFF:
                    # Preserve the upstream ABXY stop, repeat briefly for PUB delivery.
                    for _ in range(8):
                        socket.send(build_command_message(start=False, stop=True, planner=not pose_only))
                        time.sleep(0.002)
                    exit()
                elif (
                    new_mode == StreamMode.PLANNER
                    or new_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY
                    or new_mode == StreamMode.PLANNER_VR_3PT
                ):
                    socket.send(build_command_message(start=True, stop=False, planner=True))
                elif new_mode == StreamMode.POSE:
                    socket.send(build_command_message(start=True, stop=False, planner=False))

                print(f"[Manager] StreamMode switch: {current_mode.name} -> {new_mode.name}")
                current_mode = new_mode

            # Mode-independent: send manager_state for data exporter
            toggle_dc_tmp = bool(a_pressed) and left_grip_mgr > 0.5
            toggle_da_tmp = bool(b_pressed) and left_grip_mgr > 0.5
            toggle_dc = toggle_dc_tmp and not prev_toggle_dc
            toggle_da = toggle_da_tmp and not prev_toggle_da
            prev_toggle_dc = toggle_dc_tmp
            prev_toggle_da = toggle_da_tmp
            mgr_state_val = (current_mode.value, toggle_dc, toggle_da)
            now_mgr_send = time.monotonic()
            if mgr_state_val != last_mgr_state_val or (now_mgr_send - last_mgr_state_send) >= 0.05:
                socket.send(
                    pack_pose_message(
                        {
                            "stream_mode": np.array([current_mode.value], dtype=np.int32),
                            "toggle_data_collection": np.array([toggle_dc], dtype=bool),
                            "toggle_data_abort": np.array([toggle_da], dtype=bool),
                        },
                        topic="manager_state",
                    )
                )
                last_mgr_state_val = mgr_state_val
                last_mgr_state_send = now_mgr_send

            prev_ax_pressed = ax_pressed
            prev_by_pressed = by_pressed
            prev_start_combo = start_combo
            prev_axis_click = axis_click
            prev_x_pressed = bool(x_pressed)

    except KeyboardInterrupt:
        print("\nStopping manager...")
    finally:
        # Cleanup resources
        reader.stop()
        three_point.close()
        socket.close()
        context.term()
        print("[Manager] Shutdown complete")


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer_size", type=int, default=15, help="Sliding window buffer size")
    parser.add_argument("--port", type=int, default=5556, help="ZMQ server port (default: 5556)")
    parser.add_argument(
        "--num_frames_to_send", type=int, default=5, help="Number of frames to send (default: 200)"
    )
    parser.add_argument("--target_fps", type=int, default=50, help="Target loop FPS (default: 50)")
    parser.add_argument(
        "--cuda", action="store_true", help="Use CUDA for tensors and model (default: CPU)"
    )
    parser.add_argument(
        "--record_dir",
        type=str,
        default="",
        help="Directory to save sent batches (default: disabled)",
    )
    parser.add_argument(
        "--record_format",
        type=str,
        default="npz",
        help="Recording format: 'npz' or 'bin' (default: npz)",
    )
    parser.add_argument(
        "--manager",
        action="store_true",
        help="Run manager with planner and pose threads (interactive)",
    )
    parser.add_argument(
        "--zmq_feedback_host",
        type=str,
        default="localhost",
        help="ZMQ feedback host (default: localhost)",
    )
    parser.add_argument(
        "--zmq_feedback_port",
        type=int,
        default=5557,
        help="ZMQ feedback port (default: 5557)",
    )
    parser.add_argument(
        "--vr3pt_test",
        action="store_true",
        help="Run VR 3-point pose visualizer test (reference frames only)",
    )
    parser.add_argument(
        "--vr3pt_live",
        action="store_true",
        help="Capture one frame of VR 3-point pose and visualize with reference frames",
    )
    parser.add_argument(
        "--vr3pt_realtime",
        action="store_true",
        help="Run standalone real-time VR 3-point pose visualizer",
    )
    parser.add_argument(
        "--vis_vr3pt",
        action="store_true",
        help="Enable inline VR 3-point pose visualization in pose streaming mode",
    )
    parser.add_argument(
        "--vr3pt_hz",
        type=int,
        default=10,
        help="Update rate for real-time VR visualization in Hz (default: 10)",
    )
    parser.add_argument(
        "--no_robot_vis",
        action="store_true",
        help="Disable H2 robot visualization in VR 3pt pose view",
    )
    parser.add_argument(
        "--waist_tracking",
        action="store_true",
        help="Enable H2 robot waist to follow VR head orientation (disabled by default for performance)",
    )
    parser.add_argument(
        "--vis_smpl",
        action="store_true",
        help="Enable SMPL body joint visualization (24 joint spheres) in the VR3pt viewer",
    )
    parser.add_argument(
        "--head-tracking",
        action="store_true",
        help=(
            "Opt in to PICO Spine3→Head tracking for H2 neck targets; "
            "default keeps H2 head actions locked"
        ),
    )
    parser.add_argument(
        "--input-source",
        type=str,
        default="xrt",
        choices=["xrt", "isaac-teleop", "replay"],
        help=(
            "Input source: 'xrt' for XRoboToolkit SDK (default), "
            "'isaac-teleop' for in-process IsaacTeleop / CloudXR DeviceIO, "
            "or 'replay' for a recorded XRobot NPZ"
        ),
    )
    parser.add_argument(
        "--replay-input",
        type=str,
        default="",
        help="Recorded XRobot NPZ used by --input-source replay",
    )
    parser.add_argument(
        "--replay-loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Loop recorded XRobot input (default: true)",
    )
    parser.add_argument(
        "--robot-type",
        type=str,
        default="h2",
        choices=["h2"],
        help="H2 WBC robot embodiment used for FK, policy order, and feedback mapping",
    )
    parser.add_argument(
        "--pose-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Disable planner modes and stream full-body pose only (default: enabled for H2)",
    )
    parser.add_argument(
        "--control-scheme",
        type=str,
        default="standard",
        choices=["standard"],
        help=(
            "PICO stick/button mapping (standard H2 WBC layout). "
            "forward 0.50-0.85 m/s, right X to yaw while walking, and right-stick click "
            "to pose/planner (default: standard)"
        ),
    )
    args = parser.parse_args()

    # Standalone VR3Pt test modes (exit after finishing)
    if args.vr3pt_test:
        print("Running VR 3-point pose visualizer test...")
        run_vr3pt_visualizer_test()
        print("VR 3-point pose visualizer test completed")
        exit(0)

    if args.vr3pt_live:
        print("Running VR 3-point pose live capture...")
        run_vr3pt_live_visualizer()
        print("VR 3-point pose live visualizer completed")
        exit(0)

    if args.vr3pt_realtime:
        print("Running VR 3-point pose real-time visualizer...")
        run_vr3pt_realtime_visualizer(update_hz=args.vr3pt_hz)
        print("VR 3-point pose real-time visualizer completed")
        exit(0)

    # Main execution modes
    # Robot visualization is enabled by default when vis_vr3pt is used
    with_robot_vis = not args.no_robot_vis

    if args.manager:
        run_pico_manager(
            port=args.port,
            buffer_size=args.buffer_size,
            num_frames_to_send=args.num_frames_to_send,
            target_fps=args.target_fps,
            use_cuda=args.cuda,
            record_dir=args.record_dir,
            record_format=args.record_format,
            zmq_feedback_host=args.zmq_feedback_host,
            zmq_feedback_port=args.zmq_feedback_port,
            enable_vis_vr3pt=args.vis_vr3pt,
            with_robot_vis=with_robot_vis,
            enable_waist_tracking=args.waist_tracking,
            enable_smpl_vis=args.vis_smpl,
            input_source=args.input_source,
            replay_input=args.replay_input,
            replay_loop=args.replay_loop,
            robot_type=args.robot_type,
            pose_only=args.pose_only,
            control_scheme=args.control_scheme,
            enable_head_tracking=args.head_tracking,
        )
    else:
        # Run legacy single-thread pose streaming
        run_pico(
            buffer_size=args.buffer_size,
            port=args.port,
            num_frames_to_send=args.num_frames_to_send,
            target_fps=args.target_fps,
            use_cuda=args.cuda,
            record_dir=args.record_dir,
            record_format=args.record_format,
            enable_vis_vr3pt=args.vis_vr3pt,
            with_robot_vis=with_robot_vis,
            enable_waist_tracking=args.waist_tracking,
            enable_smpl_vis=args.vis_smpl,
            input_source=args.input_source,
            replay_input=args.replay_input,
            replay_loop=args.replay_loop,
            robot_type=args.robot_type,
            enable_head_tracking=args.head_tracking,
        )

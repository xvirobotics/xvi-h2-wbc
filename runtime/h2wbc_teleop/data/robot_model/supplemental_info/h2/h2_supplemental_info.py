"""H2-specific joint groups and default pose for H2 WBC and VLA tooling."""

from dataclasses import dataclass

import numpy as np

from h2wbc_teleop.data.robot_model.supplemental_info.robot_supplemental_info import (
    RobotSupplementalInfo,
)


@dataclass
class H2SupplementalInfo(RobotSupplementalInfo):
    def __init__(self):
        left_leg = [
            "left_hip_pitch_joint",
            "left_hip_roll_joint",
            "left_hip_yaw_joint",
            "left_knee_joint",
            "left_ankle_roll_joint",
            "left_ankle_pitch_joint",
        ]
        right_leg = [
            "right_hip_pitch_joint",
            "right_hip_roll_joint",
            "right_hip_yaw_joint",
            "right_knee_joint",
            "right_ankle_roll_joint",
            "right_ankle_pitch_joint",
        ]
        waist = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        head = ["head_pitch_joint", "head_yaw_joint"]
        left_arm = [
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
        ]
        right_arm = [
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        ]

        joint_groups = {
            "left_leg": {"joints": left_leg, "groups": []},
            "right_leg": {"joints": right_leg, "groups": []},
            "legs": {"joints": [], "groups": ["left_leg", "right_leg"]},
            "waist": {"joints": waist, "groups": []},
            "head": {"joints": head, "groups": []},
            "left_arm": {"joints": left_arm, "groups": []},
            "right_arm": {"joints": right_arm, "groups": []},
            "arms": {"joints": [], "groups": ["left_arm", "right_arm"]},
            "left_hand": {"joints": [], "groups": []},
            "right_hand": {"joints": [], "groups": []},
            "hands": {"joints": [], "groups": ["left_hand", "right_hand"]},
            "lower_body": {"joints": [], "groups": ["legs", "waist"]},
            "upper_body_no_hands": {"joints": [], "groups": ["head", "arms"]},
            "upper_body": {"joints": [], "groups": ["upper_body_no_hands"]},
            "planner_upper_body": {"joints": [], "groups": ["waist", "arms"]},
            "body": {"joints": [], "groups": ["lower_body", "upper_body_no_hands"]},
        }

        joint_name_mapping = {
            "waist_pitch": "waist_pitch_joint",
            "waist_roll": "waist_roll_joint",
            "waist_yaw": "waist_yaw_joint",
            "shoulder_pitch": {
                "left": "left_shoulder_pitch_joint",
                "right": "right_shoulder_pitch_joint",
            },
            "shoulder_roll": {
                "left": "left_shoulder_roll_joint",
                "right": "right_shoulder_roll_joint",
            },
            "shoulder_yaw": {
                "left": "left_shoulder_yaw_joint",
                "right": "right_shoulder_yaw_joint",
            },
            "elbow_pitch": {"left": "left_elbow_joint", "right": "right_elbow_joint"},
            "wrist_pitch": {
                "left": "left_wrist_pitch_joint",
                "right": "right_wrist_pitch_joint",
            },
            "wrist_roll": {
                "left": "left_wrist_roll_joint",
                "right": "right_wrist_roll_joint",
            },
            "wrist_yaw": {
                "left": "left_wrist_yaw_joint",
                "right": "right_wrist_yaw_joint",
            },
            "hip_pitch": {"left": "left_hip_pitch_joint", "right": "right_hip_pitch_joint"},
            "knee": {"left": "left_knee_joint", "right": "right_knee_joint"},
            "ankle_pitch": {
                "left": "left_ankle_pitch_joint",
                "right": "right_ankle_pitch_joint",
            },
        }

        default_joint_q = {
            "hip_pitch": {"left": -0.312, "right": -0.312},
            "knee": {"left": 0.669, "right": 0.669},
            "ankle_pitch": {"left": -0.363, "right": -0.363},
            "shoulder_pitch": {"left": 0.2, "right": 0.2},
            "shoulder_roll": {"left": 0.2, "right": -0.2},
            "elbow_pitch": {"left": 0.6, "right": 0.6},
        }

        super().__init__(
            name="H2_NoHands",
            body_actuated_joints=left_leg + right_leg + waist + head + left_arm + right_arm,
            left_hand_actuated_joints=[],
            right_hand_actuated_joints=[],
            joint_limits={},
            joint_groups=joint_groups,
            root_frame_name="pelvis",
            hand_frame_names={
                "left": "left_wrist_yaw_link",
                "right": "right_wrist_yaw_link",
            },
            calibration_joint_q={"elbow_pitch": {"left": 0.0, "right": 0.0}},
            joint_name_mapping=joint_name_mapping,
            hand_rotation_correction=np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
            default_joint_q=default_joint_q,
            teleop_upper_body_motion_scale=1.0,
        )

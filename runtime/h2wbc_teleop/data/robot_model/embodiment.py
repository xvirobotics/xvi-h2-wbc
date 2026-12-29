# Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
"""Shared H2 WBC embodiment metadata and robot-model factories."""

from __future__ import annotations

from dataclasses import dataclass

from h2wbc_teleop.data.robot_model.robot_model import RobotModel


@dataclass(frozen=True)
class RobotEmbodiment:
    robot_type: str
    aliases: tuple[str, ...]
    wbc_version: str
    default_embodiment_tag: str
    has_model_hands: bool
    teleop_neck_link_length: float
    policy_num_joints: int
    left_wrist_policy_indices: tuple[int, int, int]
    right_wrist_policy_indices: tuple[int, int, int]
    default_deploy_policy: str = ""
    default_deploy_reference: str = ""
    default_control_contract: str = ""


_EMBODIMENTS = {
    "h2": RobotEmbodiment(
        robot_type="h2",
        aliases=("h2", "unitree_h2", "h1_2", "h1-2"),
        wbc_version="h2_wbc",
        default_embodiment_tag="unitree_h2_wbc",
        has_model_hands=False,
        teleop_neck_link_length=0.45,
        policy_num_joints=31,
        left_wrist_policy_indices=(25, 27, 29),
        right_wrist_policy_indices=(26, 28, 30),
        default_deploy_policy="models/h2_wbc",
        default_deploy_reference="reference/stand",
        default_control_contract="reference-pd-40x2",
    ),
}


def get_robot_embodiment(robot_type: str) -> RobotEmbodiment:
    normalized = str(robot_type).strip().lower()
    for embodiment in _EMBODIMENTS.values():
        if normalized in embodiment.aliases:
            return embodiment
    supported = sorted(alias for item in _EMBODIMENTS.values() for alias in item.aliases)
    raise ValueError(f"Unsupported H2 WBC robot type '{robot_type}'. Expected one of: {supported}")


def instantiate_robot_model(
    robot_type: str,
    *,
    waist_location: str = "lower_and_upper_body",
    high_elbow_pose: bool = False,
) -> RobotModel:
    embodiment = get_robot_embodiment(robot_type)
    if embodiment.robot_type == "h2":
        from h2wbc_teleop.data.robot_model.instantiation.h2 import instantiate_h2_robot_model

        return instantiate_h2_robot_model()

    raise ValueError(f"Unsupported robot_type={robot_type!r}; only Unitree H2 is supported.")


def get_wrist_joint_indices(robot_model: RobotModel, side: str) -> tuple[int, int, int]:
    normalized_side = side.lower()
    if normalized_side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")

    mapping = robot_model.supplemental_info.joint_name_mapping
    names = (
        mapping["wrist_roll"][normalized_side],
        mapping["wrist_pitch"][normalized_side],
        mapping["wrist_yaw"][normalized_side],
    )
    return tuple(robot_model.dof_index(name) for name in names)


def get_body_group_indices(robot_model: RobotModel, group_name: str) -> tuple[int, ...]:
    full_indices = robot_model.get_joint_group_indices(group_name)
    group_joint_names = {robot_model.joint_names[index] for index in full_indices}
    return tuple(
        index
        for index, joint_name in enumerate(robot_model.supplemental_info.body_actuated_joints)
        if joint_name in group_joint_names
    )

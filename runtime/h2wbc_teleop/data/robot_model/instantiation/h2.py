"""Factory function for the H2 robot model used by H2 WBC tooling."""

from pathlib import Path

from h2wbc_teleop.data.robot_model.robot_model import RobotModel
from h2wbc_teleop.data.robot_model.supplemental_info.h2 import H2SupplementalInfo


def instantiate_h2_robot_model() -> RobotModel:
    asset_path = (
        Path(__file__).resolve().parents[2]
        / "assets"
        / "robot_description"
        / "urdf"
        / "h2"
    )
    return RobotModel(
        str(asset_path / "h2.urdf"),
        str(asset_path),
        supplemental_info=H2SupplementalInfo(),
    )

"""Decoupled 2-DOF H2 neck kinematics, trajectory envelope, IPC client, and service."""

from __future__ import annotations

from xvi_teleop.head.bench import NeckBenchStep, StandaloneNeckBench
from xvi_teleop.head.kinematics import (
    H2_HEAD_PITCH_LIMITS_RAD,
    H2_HEAD_YAW_LIMITS_RAD,
    HeadTargetSample,
    RelativeHeadsetRetargeter,
    openxr_look_pitch_yaw,
    spine3_relative_look_pitch_yaw,
)
from xvi_teleop.head.protocol import (
    HEAD_CMD_MAGIC,
    HEAD_CMD_PACKET_BYTES,
    HEAD_TELEMETRY_MAGIC,
    HEAD_TELEMETRY_PACKET_BYTES,
    HeadChannelState,
    HeadCommandMode,
    HeadTargetPacket,
    HeadTargetUdpClient,
    HeadTelemetryPacket,
    decode_head_target_packet,
    decode_head_telemetry_packet,
    encode_head_target_packet,
    encode_head_telemetry_packet,
)
from xvi_teleop.head.service import HeadTrackingService
from xvi_teleop.head.trajectory import step_bounded_trajectory

__all__ = [
    "H2_HEAD_PITCH_LIMITS_RAD",
    "H2_HEAD_YAW_LIMITS_RAD",
    "HEAD_CMD_MAGIC",
    "HEAD_CMD_PACKET_BYTES",
    "HEAD_TELEMETRY_MAGIC",
    "HEAD_TELEMETRY_PACKET_BYTES",
    "HeadChannelState",
    "HeadCommandMode",
    "HeadTargetPacket",
    "HeadTargetSample",
    "HeadTargetUdpClient",
    "HeadTelemetryPacket",
    "HeadTrackingService",
    "NeckBenchStep",
    "RelativeHeadsetRetargeter",
    "StandaloneNeckBench",
    "decode_head_target_packet",
    "decode_head_telemetry_packet",
    "encode_head_target_packet",
    "encode_head_telemetry_packet",
    "openxr_look_pitch_yaw",
    "spine3_relative_look_pitch_yaw",
    "step_bounded_trajectory",
]

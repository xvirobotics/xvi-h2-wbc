"""MechaPico-compatible RPS2 binocular holographic stereo video stack."""

from __future__ import annotations

from xvi_teleop.video.encoders import MockIdrEncoder, NvencGStreamerEncoder, StereoEncoder
from xvi_teleop.video.optics import (
    StereoOpticsProcessor,
    stitch_bgr_side_by_side,
    stitch_i420_side_by_side,
    validate_calibration_provenance,
)
from xvi_teleop.video.pairer import EyeFrame, StereoPair, StereoPairer, build_capture_metadata
from xvi_teleop.video.protocol import (
    CAPABILITIES_SCHEMA,
    RAW_PREVIEW_PROTOCOL,
    RAW_STEREO_PROTOCOL,
    RENDER_MODE_LEGACY_RAW,
    RENDER_MODE_RPS2_H264,
    RENDER_MODE_RPS2_HEVC,
    STEREO_V3_PROTOCOL,
    ControlFrameBuffer,
    EncodedStereoFrame,
    decode_camera_request,
    encode_camera_request,
    encode_control_command,
    is_independent_h264,
    is_independent_hevc,
    pack_rps2_frame,
    unpack_rps2_record,
)
from xvi_teleop.video.runtime import StereoVideoRuntime
from xvi_teleop.video.server import LatestEncodedSlot, StereoVideoServer
from xvi_teleop.video.sources import (
    ArgusShmStereoSource,
    SyntheticStereoSource,
    V4L2WristCameraSource,
)

__all__ = [
    "ArgusShmStereoSource",
    "CAPABILITIES_SCHEMA",
    "ControlFrameBuffer",
    "EncodedStereoFrame",
    "EyeFrame",
    "LatestEncodedSlot",
    "MockIdrEncoder",
    "NvencGStreamerEncoder",
    "RAW_PREVIEW_PROTOCOL",
    "RAW_STEREO_PROTOCOL",
    "RENDER_MODE_LEGACY_RAW",
    "RENDER_MODE_RPS2_H264",
    "RENDER_MODE_RPS2_HEVC",
    "STEREO_V3_PROTOCOL",
    "StereoEncoder",
    "StereoOpticsProcessor",
    "StereoPair",
    "StereoPairer",
    "StereoVideoRuntime",
    "StereoVideoServer",
    "SyntheticStereoSource",
    "V4L2WristCameraSource",
    "build_capture_metadata",
    "decode_camera_request",
    "encode_camera_request",
    "encode_control_command",
    "is_independent_h264",
    "is_independent_hevc",
    "pack_rps2_frame",
    "stitch_bgr_side_by_side",
    "stitch_i420_side_by_side",
    "unpack_rps2_record",
    "validate_calibration_provenance",
]

"""Validated immutable configuration schema for the H2 holographic teleop stack.

All hardware-affecting capabilities default to ``enabled=False`` and bind to
loopback (``127.0.0.1``) so no network listener or actuator activates without
explicit operator opt-in. Zero machine IPs, user home paths, or device serials
are hardcoded in defaults.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ipaddress
import json
import math
import os
from pathlib import Path
from typing import Any

from xvi_teleop import TELEOP_CONFIG_SCHEMA

# Unitree H2 URDF hard neck limits in degrees (-30..+48 pitch, -100..+100 yaw).
URDF_HEAD_PITCH_LIMITS_DEG: tuple[float, float] = (-30.0, 48.0)
URDF_HEAD_YAW_LIMITS_DEG: tuple[float, float] = (-100.0, 100.0)


def _check_port(port: int, name: str, *, allow_zero: bool = False) -> None:
    lo = 0 if allow_zero else 1
    if type(port) is not int or not lo <= port <= 65535:
        raise ValueError(f"{name} must be an integer in [{lo}, 65535], got {port!r}")


def _check_positive_finite(value: float, name: str, *, upper: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value <= 0.0 or (upper is not None and value > upper):
        raise ValueError(f"{name} out of valid range (0, {upper}], got {value!r}")


def _validate_subnets(subnets: tuple[str, ...], name: str) -> None:
    if not subnets:
        raise ValueError(f"{name} must include at least one CIDR subnet")
    for raw in subnets:
        ipaddress.ip_network(raw, strict=False)


@dataclass(frozen=True)
class HeadConfig:
    """Configuration for decoupled H2 neck tracking via C++ HeadTargetChannel."""

    enabled: bool = False
    udp_host: str = "127.0.0.1"
    udp_port: int = 5588
    pitch_limits_deg: tuple[float, float] = (-25.0, 45.0)
    yaw_limits_deg: tuple[float, float] = (-90.0, 90.0)
    max_speed_rad_s: float = 2.0
    max_accel_rad_s2: float = 8.0
    watchdog_ms: int = 150
    send_hz: float = 50.0
    motion_profile: str = "human-follow-v1"
    pitch_sign: float = 1.0
    yaw_sign: float = 1.0
    pitch_offset_deg: float = 0.0
    yaw_offset_deg: float = 0.0
    prefer_body_relative: bool = True

    def __post_init__(self) -> None:
        if ipaddress.ip_address(self.udp_host) != ipaddress.ip_address("127.0.0.1"):
            raise ValueError("HeadConfig.udp_host must be loopback 127.0.0.1")
        _check_port(self.udp_port, "head.udp_port", allow_zero=False)
        if len(self.pitch_limits_deg) != 2 or self.pitch_limits_deg[0] >= self.pitch_limits_deg[1]:
            raise ValueError("head.pitch_limits_deg must be a strictly increasing (min, max) pair")
        if (
            self.pitch_limits_deg[0] < URDF_HEAD_PITCH_LIMITS_DEG[0]
            or self.pitch_limits_deg[1] > URDF_HEAD_PITCH_LIMITS_DEG[1]
        ):
            raise ValueError(
                f"head.pitch_limits_deg {self.pitch_limits_deg} exceeds H2 URDF "
                f"{URDF_HEAD_PITCH_LIMITS_DEG}"
            )
        if len(self.yaw_limits_deg) != 2 or self.yaw_limits_deg[0] >= self.yaw_limits_deg[1]:
            raise ValueError("head.yaw_limits_deg must be a strictly increasing (min, max) pair")
        if (
            self.yaw_limits_deg[0] < URDF_HEAD_YAW_LIMITS_DEG[0]
            or self.yaw_limits_deg[1] > URDF_HEAD_YAW_LIMITS_DEG[1]
        ):
            raise ValueError(
                f"head.yaw_limits_deg {self.yaw_limits_deg} exceeds H2 URDF "
                f"{URDF_HEAD_YAW_LIMITS_DEG}"
            )
        _check_positive_finite(self.max_speed_rad_s, "head.max_speed_rad_s", upper=4.0)
        _check_positive_finite(self.max_accel_rad_s2, "head.max_accel_rad_s2", upper=16.0)
        _check_positive_finite(self.send_hz, "head.send_hz", upper=200.0)
        if type(self.watchdog_ms) is not int or not 20 <= self.watchdog_ms <= 2000:
            raise ValueError("head.watchdog_ms must be an int in [20, 2000]")
        if self.pitch_sign not in (-1.0, 1.0) or isinstance(self.pitch_sign, bool):
            raise ValueError(f"head.pitch_sign must be -1.0 or 1.0, got {self.pitch_sign!r}")
        if self.yaw_sign not in (-1.0, 1.0) or isinstance(self.yaw_sign, bool):
            raise ValueError(f"head.yaw_sign must be -1.0 or 1.0, got {self.yaw_sign!r}")
        if not isinstance(self.prefer_body_relative, bool):
            raise ValueError("head.prefer_body_relative must be a bool")
        for _name, _val in (
            ("head.pitch_offset_deg", self.pitch_offset_deg),
            ("head.yaw_offset_deg", self.yaw_offset_deg),
        ):
            if (
                isinstance(_val, bool)
                or not isinstance(_val, (int, float))
                or not math.isfinite(float(_val))
                or not -45.0 <= float(_val) <= 45.0
            ):
                raise ValueError(f"{_name} must be finite within [-45, 45] deg")


@dataclass(frozen=True)
class HandSideConfig:
    """Per-side Wuji2 hand hardware configuration."""

    enabled: bool = False
    serial: str = ""
    device: str = ""
    bounds_path: str = ""


@dataclass(frozen=True)
class HandsConfig:
    """Configuration for independent dual-hand control."""

    enabled: bool = False
    profile: str = "general_70_100"
    max_speed_rad_s: float = 0.5
    torque_fraction: float = 0.85
    stale_timeout_ms: int = 250
    publish_hz: float = 50.0
    left: HandSideConfig = field(default_factory=HandSideConfig)
    right: HandSideConfig = field(default_factory=HandSideConfig)

    def __post_init__(self) -> None:
        if self.profile not in ("general_70_100", "nominal"):
            raise ValueError(f"Unsupported hand profile: {self.profile!r}")
        _check_positive_finite(self.max_speed_rad_s, "hands.max_speed_rad_s", upper=10.0)
        if (
            isinstance(self.torque_fraction, bool)
            or not isinstance(self.torque_fraction, (int, float))
            or not 0.1 <= float(self.torque_fraction) <= 1.0
        ):
            raise ValueError("hands.torque_fraction must be within [0.1, 1.0]")
        _check_positive_finite(self.publish_hz, "hands.publish_hz", upper=200.0)
        if type(self.stale_timeout_ms) is not int or not 50 <= self.stale_timeout_ms <= 2000:
            raise ValueError("hands.stale_timeout_ms must be an int in [50, 2000]")


@dataclass(frozen=True)
class VideoConfig:
    """Configuration for MechaPico-compatible RPS2 binocular stereo video."""

    enabled: bool = False
    bind_host: str = "127.0.0.1"
    control_port: int = 26706
    eye_width: int = 1280
    eye_height: int = 960
    output_eye_width: int = 0
    output_eye_height: int = 0
    fps: int = 30
    bitrate: int = 8_000_000
    codec: str = "h264"
    raw_preview: bool = False
    horizontal_fov_deg: float = 90.0
    allow_subnets: tuple[str, ...] = ("127.0.0.0/8",)
    max_skew_ns: int = 10_000_000
    max_age_ns: int = 200_000_000
    calibration_id: str = "uncalibrated"
    calibration_profile: str = ""
    calibration_verified: bool = False
    exposure_sync_verified: bool = False
    source_kind: str = "synthetic"
    pixel_format: str = "I420"
    left_shm_path: str = "/tmp/h2camL"
    right_shm_path: str = "/tmp/h2camR"
    encode_only_when_connected: bool = False
    remap_threads: int = 2
    socket_tos: int = 0x20
    mono_eye: str = ""

    def __post_init__(self) -> None:
        ipaddress.ip_address(self.bind_host)
        _check_port(self.control_port, "video.control_port", allow_zero=True)
        if self.codec not in ("h264", "hevc"):
            raise ValueError(f"video.codec must be 'h264' or 'hevc', got {self.codec!r}")
        max_width = 8192 if self.codec == "hevc" else 4096
        if (
            type(self.eye_width) is not int
            or type(self.eye_height) is not int
            or self.eye_width < 2
            or self.eye_height < 2
            or self.eye_width % 2 != 0
            or self.eye_height % 2 != 0
            or self.eye_width * 2 > max_width
            or self.eye_height > 4096
        ):
            raise ValueError(f"Invalid stereo eye dimensions: {self.eye_width}x{self.eye_height}")
        if type(self.fps) is not int or not 1 <= self.fps <= 60:
            raise ValueError("video.fps must be an int in [1, 60]")
        if type(self.bitrate) is not int or not 100_000 <= self.bitrate <= 200_000_000:
            raise ValueError("video.bitrate out of valid range")
        _check_positive_finite(self.horizontal_fov_deg, "video.horizontal_fov_deg", upper=150.0)
        if self.horizontal_fov_deg < 30.0:
            raise ValueError("video.horizontal_fov_deg must be >= 30.0")
        _validate_subnets(self.allow_subnets, "video.allow_subnets")
        if self.max_skew_ns <= 0 or self.max_age_ns <= 0:
            raise ValueError("video.max_skew_ns and max_age_ns must be positive")
        if type(self.remap_threads) is not int or not 1 <= self.remap_threads <= 8:
            raise ValueError("video.remap_threads must be an int in [1, 8]")
        if type(self.socket_tos) is not int or not 0 <= self.socket_tos <= 255:
            raise ValueError("video.socket_tos must be an int in [0, 255]")
        if not isinstance(self.encode_only_when_connected, bool):
            raise ValueError("video.encode_only_when_connected must be a bool")
        if self.mono_eye not in ("", "left", "right"):
            raise ValueError(f"video.mono_eye must be empty, left, or right, got {self.mono_eye!r}")
        if (self.output_eye_width == 0) != (self.output_eye_height == 0):
            raise ValueError(
                "video.output_eye_width and output_eye_height must both be 0 or both be set"
            )
        if self.output_eye_width != 0:
            if (
                type(self.output_eye_width) is not int
                or type(self.output_eye_height) is not int
                or self.output_eye_width < 2
                or self.output_eye_height < 2
                or self.output_eye_width % 2 != 0
                or self.output_eye_height % 2 != 0
                or self.output_eye_width * 2 > max_width
                or self.output_eye_height > 4096
            ):
                raise ValueError(
                    f"Invalid stereo output eye dimensions: {self.output_eye_width}x{self.output_eye_height}"
                )

    @property
    def effective_output_eye_size(self) -> tuple[int, int]:
        if self.output_eye_width > 0 and self.output_eye_height > 0:
            return (self.output_eye_width, self.output_eye_height)
        return (self.eye_width, self.eye_height)


@dataclass(frozen=True)
class UnityConfig:
    """Configuration for the PICO Unity WebSocket telemetry & safe-RPC bridge."""

    enabled: bool = False
    bind_host: str = "127.0.0.1"
    port: int = 26800
    publish_hz: float = 25.0
    allow_subnets: tuple[str, ...] = ("127.0.0.0/8",)
    auth_token: str = ""

    def __post_init__(self) -> None:
        ipaddress.ip_address(self.bind_host)
        _check_port(self.port, "unity.port", allow_zero=True)
        _check_positive_finite(self.publish_hz, "unity.publish_hz", upper=60.0)
        _validate_subnets(self.allow_subnets, "unity.allow_subnets")


@dataclass(frozen=True)
class WorkbenchConfig:
    """Configuration for the local VIS Operator Workbench HTTP/WS server."""

    enabled: bool = False
    bind_host: str = "127.0.0.1"
    port: int = 26880
    snapshot_dir: str = ""
    head_preview_url: str = ""
    wrist_pair_url: str = ""

    def __post_init__(self) -> None:
        ipaddress.ip_address(self.bind_host)
        _check_port(self.port, "workbench.port", allow_zero=True)


@dataclass(frozen=True)
class XrBusConfig:
    """Configuration for the single-SDK shared XR snapshot publisher/subscriber."""

    endpoint: str = "ipc:///tmp/xvi-teleop-xr.ipc"
    publish_hz: float = 100.0
    headset_stale_ms: int = 150
    controller_stale_ms: int = 150
    body_stale_ms: int = 200

    def __post_init__(self) -> None:
        if not self.endpoint.startswith(("ipc://", "tcp://127.0.0.1:")):
            raise ValueError(
                "xr_bus.endpoint must use local ipc:// or loopback tcp://127.0.0.1:<port>"
            )
        _check_positive_finite(self.publish_hz, "xr_bus.publish_hz", upper=250.0)
        for name, ms in (
            ("headset_stale_ms", self.headset_stale_ms),
            ("controller_stale_ms", self.controller_stale_ms),
            ("body_stale_ms", self.body_stale_ms),
        ):
            if type(ms) is not int or not 20 <= ms <= 2000:
                raise ValueError(f"xr_bus.{name} must be an int in [20, 2000]")


@dataclass(frozen=True)
class TeleopConfig:
    """Root validated configuration for the XVI H2 holographic teleoperation stack."""

    schema: str = TELEOP_CONFIG_SCHEMA
    robot_profile: str = "h2-h2-wbc"
    state_dir: str = ""
    controller_zmq_endpoint: str = "tcp://127.0.0.1:5557"
    controller_zmq_topic: str = "h2_debug"
    head: HeadConfig = field(default_factory=HeadConfig)
    hands: HandsConfig = field(default_factory=HandsConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    unity: UnityConfig = field(default_factory=UnityConfig)
    workbench: WorkbenchConfig = field(default_factory=WorkbenchConfig)
    xr_bus: XrBusConfig = field(default_factory=XrBusConfig)

    def __post_init__(self) -> None:
        if self.schema != TELEOP_CONFIG_SCHEMA:
            raise ValueError(f"Expected schema {TELEOP_CONFIG_SCHEMA!r}, got {self.schema!r}")
        if not self.robot_profile:
            raise ValueError("robot_profile must be non-empty")

    def resolved_state_dir(self) -> Path:
        """Returns the state directory, expanding environment variables if set."""
        if self.state_dir:
            return Path(os.path.expandvars(self.state_dir)).expanduser()
        xdg_state = os.environ.get("XDG_STATE_HOME")
        if xdg_state:
            return Path(xdg_state) / "xvi-teleop"
        return Path.home() / ".local" / "state" / "xvi-teleop"

    def to_dict(self) -> dict[str, Any]:
        """Serializes config to a plain JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TeleopConfig:
        """Constructs and validates a ``TeleopConfig`` from a mapping."""
        if not isinstance(raw, dict):
            raise ValueError("TeleopConfig requires a JSON object")

        head_raw = dict(raw.get("head", {}))
        if "pitch_limits_deg" in head_raw:
            head_raw["pitch_limits_deg"] = tuple(float(v) for v in head_raw["pitch_limits_deg"])
        if "yaw_limits_deg" in head_raw:
            head_raw["yaw_limits_deg"] = tuple(float(v) for v in head_raw["yaw_limits_deg"])

        hands_raw = dict(raw.get("hands", {}))
        if "left" in hands_raw and isinstance(hands_raw["left"], dict):
            hands_raw["left"] = HandSideConfig(**hands_raw["left"])
        if "right" in hands_raw and isinstance(hands_raw["right"], dict):
            hands_raw["right"] = HandSideConfig(**hands_raw["right"])

        video_raw = dict(raw.get("video", {}))
        if "allow_subnets" in video_raw:
            video_raw["allow_subnets"] = tuple(str(s) for s in video_raw["allow_subnets"])

        unity_raw = dict(raw.get("unity", {}))
        if "allow_subnets" in unity_raw:
            unity_raw["allow_subnets"] = tuple(str(s) for s in unity_raw["allow_subnets"])

        return cls(
            schema=str(raw.get("schema", TELEOP_CONFIG_SCHEMA)),
            robot_profile=str(raw.get("robot_profile", "h2-h2-wbc")),
            state_dir=str(raw.get("state_dir", "")),
            controller_zmq_endpoint=str(raw.get("controller_zmq_endpoint", "tcp://127.0.0.1:5557")),
            controller_zmq_topic=str(raw.get("controller_zmq_topic", "h2_debug")),
            head=HeadConfig(**head_raw),
            hands=HandsConfig(**hands_raw),
            video=VideoConfig(**video_raw),
            unity=UnityConfig(**unity_raw),
            workbench=WorkbenchConfig(**dict(raw.get("workbench", {}))),
            xr_bus=XrBusConfig(**dict(raw.get("xr_bus", {}))),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> TeleopConfig:
        """Loads and validates a ``TeleopConfig`` from a JSON file."""
        file_path = Path(path)
        if file_path.stat().st_size > 1_000_000:
            raise ValueError(f"Config file too large: {file_path}")
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

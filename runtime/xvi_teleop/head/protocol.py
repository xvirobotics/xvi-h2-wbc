"""Binary loopback UDP wire protocol matching ``xvi_teleop/cpp/head_target_channel.hpp``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
import secrets
import socket
import struct
import zlib

HEAD_CMD_MAGIC = 0x48324858  # "XH2H" little-endian
HEAD_TELEMETRY_MAGIC = 0x54324858  # "XH2T" little-endian
HEAD_PROTOCOL_VERSION = 1
HEAD_CMD_PACKET_BYTES = 44
HEAD_TELEMETRY_PACKET_BYTES = 60
HEAD_FLAG_SOURCE_POSE = 1 << 0

_CMD_BODY_STRUCT = struct.Struct("<IHHQIIffff")
_TEL_BODY_STRUCT = struct.Struct("<IHHQIIIIffffff")


class HeadCommandMode(IntEnum):
    """Mode field inside ``HeadTargetPacket``."""

    HOLD = 0
    TRACK = 1
    RECENTER = 2
    RELEASE = 3


class HeadChannelState(IntEnum):
    """State field inside ``HeadTelemetryPacket``."""

    IDLE = 0
    TRACKING = 1
    HOLDING = 2
    RECENTERING = 3
    HOLD_STALE = 4
    RELEASED = 5


@dataclass(frozen=True)
class HeadTargetPacket:
    """44-byte command datagram sent from Python to C++ ``HeadTargetChannel``."""

    mode: HeadCommandMode
    sequence: int
    session_id: int
    target_pitch_rad: float = 0.0
    target_yaw_rad: float = 0.0
    max_speed_rad_s: float = 0.0
    max_accel_rad_s2: float = 0.0
    flags: int = 0


@dataclass(frozen=True)
class HeadTelemetryPacket:
    """60-byte telemetry datagram replied by C++ ``HeadTargetChannel``."""

    state: HeadChannelState
    active_sequence: int
    rx_valid_count: int
    rx_rejected_count: int
    watchdog_trips: int
    last_packet_age_ms: int
    measured_pitch_rad: float
    measured_yaw_rad: float
    command_pitch_rad: float
    command_yaw_rad: float
    velocity_pitch_rad_s: float
    velocity_yaw_rad_s: float


def encode_head_target_packet(packet: HeadTargetPacket) -> bytes:
    """Serializes ``HeadTargetPacket`` into 44 little-endian bytes with IEEE CRC-32."""
    if packet.sequence <= 0 or packet.session_id <= 0:
        raise ValueError("sequence and session_id must be positive integers")
    for name, val in (
        ("target_pitch_rad", packet.target_pitch_rad),
        ("target_yaw_rad", packet.target_yaw_rad),
        ("max_speed_rad_s", packet.max_speed_rad_s),
        ("max_accel_rad_s2", packet.max_accel_rad_s2),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if packet.max_speed_rad_s < 0.0 or packet.max_accel_rad_s2 < 0.0:
        raise ValueError("max_speed_rad_s and max_accel_rad_s2 must be nonnegative")

    body = _CMD_BODY_STRUCT.pack(
        HEAD_CMD_MAGIC,
        HEAD_PROTOCOL_VERSION,
        int(packet.mode),
        packet.sequence,
        packet.session_id,
        packet.flags,
        float(packet.target_pitch_rad),
        float(packet.target_yaw_rad),
        float(packet.max_speed_rad_s),
        float(packet.max_accel_rad_s2),
    )
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_head_target_packet(raw: bytes) -> HeadTargetPacket:
    """Decodes and CRC-validates a 44-byte ``HeadTargetPacket``."""
    if len(raw) != HEAD_CMD_PACKET_BYTES:
        raise ValueError(f"Expected {HEAD_CMD_PACKET_BYTES} bytes, got {len(raw)}")
    body, (wire_crc,) = raw[:-4], struct.unpack_from("<I", raw, HEAD_CMD_PACKET_BYTES - 4)
    if (zlib.crc32(body) & 0xFFFFFFFF) != wire_crc:
        raise ValueError("HeadTargetPacket CRC-32 mismatch")
    magic, version, raw_mode, seq, session_id, flags, pitch, yaw, speed, accel = (
        _CMD_BODY_STRUCT.unpack(body)
    )
    if magic != HEAD_CMD_MAGIC or version != HEAD_PROTOCOL_VERSION:
        raise ValueError("HeadTargetPacket magic/version mismatch")
    if seq == 0 or session_id == 0:
        raise ValueError("HeadTargetPacket requires positive sequence and session_id")
    if not all(math.isfinite(v) for v in (pitch, yaw, speed, accel)) or speed < 0.0 or accel < 0.0:
        raise ValueError("HeadTargetPacket contains non-finite or negative speed/accel")
    return HeadTargetPacket(
        mode=HeadCommandMode(raw_mode),
        sequence=seq,
        session_id=session_id,
        flags=flags,
        target_pitch_rad=pitch,
        target_yaw_rad=yaw,
        max_speed_rad_s=speed,
        max_accel_rad_s2=accel,
    )


def encode_head_telemetry_packet(packet: HeadTelemetryPacket) -> bytes:
    """Serializes ``HeadTelemetryPacket`` into 60 little-endian bytes with IEEE CRC-32."""
    body = _TEL_BODY_STRUCT.pack(
        HEAD_TELEMETRY_MAGIC,
        HEAD_PROTOCOL_VERSION,
        int(packet.state),
        packet.active_sequence,
        packet.rx_valid_count,
        packet.rx_rejected_count,
        packet.watchdog_trips,
        packet.last_packet_age_ms,
        float(packet.measured_pitch_rad),
        float(packet.measured_yaw_rad),
        float(packet.command_pitch_rad),
        float(packet.command_yaw_rad),
        float(packet.velocity_pitch_rad_s),
        float(packet.velocity_yaw_rad_s),
    )
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_head_telemetry_packet(raw: bytes) -> HeadTelemetryPacket:
    """Decodes and CRC-validates a 60-byte ``HeadTelemetryPacket``."""
    if len(raw) != HEAD_TELEMETRY_PACKET_BYTES:
        raise ValueError(f"Expected {HEAD_TELEMETRY_PACKET_BYTES} bytes, got {len(raw)}")
    body, (wire_crc,) = raw[:-4], struct.unpack_from("<I", raw, HEAD_TELEMETRY_PACKET_BYTES - 4)
    if (zlib.crc32(body) & 0xFFFFFFFF) != wire_crc:
        raise ValueError("HeadTelemetryPacket CRC-32 mismatch")
    (
        magic,
        version,
        raw_state,
        active_seq,
        rx_valid,
        rx_rejected,
        wd_trips,
        age_ms,
        m_pitch,
        m_yaw,
        c_pitch,
        c_yaw,
        v_pitch,
        v_yaw,
    ) = _TEL_BODY_STRUCT.unpack(body)
    if magic != HEAD_TELEMETRY_MAGIC or version != HEAD_PROTOCOL_VERSION:
        raise ValueError("HeadTelemetryPacket magic/version mismatch")
    return HeadTelemetryPacket(
        state=HeadChannelState(raw_state),
        active_sequence=active_seq,
        rx_valid_count=rx_valid,
        rx_rejected_count=rx_rejected,
        watchdog_trips=wd_trips,
        last_packet_age_ms=age_ms,
        measured_pitch_rad=m_pitch,
        measured_yaw_rad=m_yaw,
        command_pitch_rad=c_pitch,
        command_yaw_rad=c_yaw,
        velocity_pitch_rad_s=v_pitch,
        velocity_yaw_rad_s=v_yaw,
    )


class HeadTargetUdpClient:
    """Loopback UDP sender and non-blocking telemetry receiver for C++ ``HeadTargetChannel``."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 5588,
        session_id: int | None = None,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("HeadTargetUdpClient is restricted to loopback 127.0.0.1")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(
                f"HeadTargetUdpClient destination port must be in [1, 65535], got {port!r}"
            )
        self._target = (host, int(port))
        self._session_id = session_id or (secrets.randbits(31) | 1)
        self._sequence = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.setblocking(False)
        self._latest_telemetry: HeadTelemetryPacket | None = None

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def latest_telemetry(self) -> HeadTelemetryPacket | None:
        return self._latest_telemetry

    def _send(self, packet: HeadTargetPacket) -> int:
        payload = encode_head_target_packet(packet)
        try:
            self._sock.sendto(payload, self._target)
        except BlockingIOError:
            pass
        return packet.sequence

    def send_track(
        self,
        pitch_rad: float,
        yaw_rad: float,
        *,
        max_speed_rad_s: float = 0.0,
        max_accel_rad_s2: float = 0.0,
        pose_source: bool = False,
    ) -> int:
        self._sequence += 1
        return self._send(
            HeadTargetPacket(
                mode=HeadCommandMode.TRACK,
                sequence=self._sequence,
                session_id=self._session_id,
                target_pitch_rad=pitch_rad,
                target_yaw_rad=yaw_rad,
                max_speed_rad_s=max_speed_rad_s,
                max_accel_rad_s2=max_accel_rad_s2,
                flags=HEAD_FLAG_SOURCE_POSE if pose_source else 0,
            )
        )

    def send_hold(self) -> int:
        self._sequence += 1
        return self._send(
            HeadTargetPacket(
                mode=HeadCommandMode.HOLD,
                sequence=self._sequence,
                session_id=self._session_id,
            )
        )

    def send_recenter(self) -> int:
        self._sequence += 1
        return self._send(
            HeadTargetPacket(
                mode=HeadCommandMode.RECENTER,
                sequence=self._sequence,
                session_id=self._session_id,
            )
        )

    def send_release(self) -> int:
        self._sequence += 1
        return self._send(
            HeadTargetPacket(
                mode=HeadCommandMode.RELEASE,
                sequence=self._sequence,
                session_id=self._session_id,
            )
        )

    def poll_telemetry(self) -> HeadTelemetryPacket | None:
        """Drains available loopback telemetry replies and returns the newest valid one."""
        for _ in range(32):
            try:
                raw, addr = self._sock.recvfrom(128)
            except BlockingIOError:
                break
            except OSError:
                break
            if addr[0] != "127.0.0.1":
                continue
            try:
                self._latest_telemetry = decode_head_telemetry_packet(raw)
            except ValueError:
                continue
        return self._latest_telemetry

    def close(self) -> None:
        self._sock.close()

"""Wire-compatible ``MechaPico`` control framing and ``RPS2`` stereo video records.

Preserves 100% compatibility with the existing PICO ``MechaPico`` client:
- Control channel framing: ``>I`` body_len + ``<I`` name_len + ASCII name +
  ``<I`` payload_len + payload.
- ``OPEN_CAMERA`` binary payload: ``\\xca\\xfe\\x01`` + ``<7i`` + 2 length-prefixed
  UTF-8 strings (``camera``, ``ip``).
- ``RPS2`` video packet: ``>I4sI`` (``8 + len(meta) + len(au)``, ``b"RPS2"``,
  ``len(meta)``) + compact JSON metadata + independently decodable H.264/HEVC
  IDR access unit.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import struct
from typing import Any

MAX_CONTROL_BUFFER_BYTES = 131_072
MAX_CONTROL_RECORD_BYTES = 66_000
MAX_VIDEO_RECORD_BYTES = 8 * 1024 * 1024

STEREO_V3_PROTOCOL = "realpilot.stereo/3"
RAW_STEREO_PROTOCOL = "realpilot.raw-stereo/1"
RAW_PREVIEW_PROTOCOL = "robot.raw-stereo-preview/1"
CAPABILITIES_SCHEMA = "mecha.video-capabilities/1"

RENDER_MODE_RPS2_H264 = 0x52505332  # "RPS2"
RENDER_MODE_RPS2_HEVC = 0x52505348  # "RPSH"
RENDER_MODE_LEGACY_RAW = 2

_ANNEX_B_SPLIT = re.compile(rb"\x00\x00(?:\x00)?\x01")


@dataclass(frozen=True)
class EncodedStereoFrame:
    """Immutable framed stereo access unit ready for TCP transmission."""

    frame_id: int
    captured_ns: int
    data: bytes
    skew_ns: int = 0


def encode_control_command(name: str, payload: bytes = b"") -> bytes:
    """Packs one Mecha TCP control command record."""
    raw_name = name.encode("ascii")
    if not 1 <= len(raw_name) <= 128 or len(payload) > 65_536:
        raise ValueError("Control command name or payload exceeds bounds")
    body = struct.pack("<I", len(raw_name)) + raw_name + struct.pack("<I", len(payload)) + payload
    return struct.pack(">I", len(body)) + body


class ControlFrameBuffer:
    """Incremental framed parser for incoming Mecha TCP control streams."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, raw: bytes) -> list[tuple[str, bytes]]:
        """Appends bytes and extracts all complete ``(command_name, payload)`` pairs."""
        self._buf.extend(raw)
        if len(self._buf) > MAX_CONTROL_BUFFER_BYTES:
            raise ValueError("Control buffer exceeded 128 KiB safety cap")

        commands: list[tuple[str, bytes]] = []
        while len(self._buf) >= 4:
            size = struct.unpack_from(">I", self._buf, 0)[0]
            if not 8 <= size <= MAX_CONTROL_RECORD_BYTES:
                raise ValueError(f"Invalid control record size: {size}")
            if len(self._buf) < size + 4:
                break
            body = bytes(self._buf[4 : 4 + size])
            del self._buf[: 4 + size]
            name_len = struct.unpack_from("<I", body, 0)[0]
            if not 1 <= name_len <= 128 or name_len + 8 > len(body):
                raise ValueError("Invalid control command name length")
            payload_len = struct.unpack_from("<I", body, 4 + name_len)[0]
            if 8 + name_len + payload_len != len(body):
                raise ValueError("Control payload length mismatch")
            name = body[4 : 4 + name_len].decode("ascii")
            payload = body[8 + name_len :]
            commands.append((name, payload))
        return commands


def encode_camera_request(
    *,
    width: int,
    height: int,
    fps: int,
    bitrate: int,
    enable_mv_hevc: int,
    render_mode: int,
    port: int,
    camera: str,
    ip: str,
) -> bytes:
    """Packs an ``OPEN_CAMERA`` binary request matching MechaPico's wire format."""
    cam_bytes = camera.encode("utf-8")
    ip_bytes = ip.encode("utf-8")
    if len(cam_bytes) > 255 or len(ip_bytes) > 255:
        raise ValueError("Camera request string exceeds 255-byte limit")
    header = b"\xca\xfe\x01" + struct.pack(
        "<7i", width, height, fps, bitrate, enable_mv_hevc, render_mode, port
    )
    return header + bytes([len(cam_bytes)]) + cam_bytes + bytes([len(ip_bytes)]) + ip_bytes


def decode_camera_request(raw: bytes) -> dict[str, Any]:
    """Unpacks and strictly validates an ``OPEN_CAMERA`` binary request."""
    if len(raw) < 33 or raw[:3] != b"\xca\xfe\x01":
        raise ValueError("Invalid OPEN_CAMERA magic or version")
    values = struct.unpack_from("<7i", raw, 3)
    pos = 31
    strings: list[str] = []
    for _ in range(2):
        if pos >= len(raw):
            raise ValueError("Missing length-prefixed string in OPEN_CAMERA")
        str_len = raw[pos]
        pos += 1
        if pos + str_len > len(raw):
            raise ValueError("Truncated string in OPEN_CAMERA")
        strings.append(raw[pos : pos + str_len].decode("utf-8"))
        pos += str_len
    if pos != len(raw):
        raise ValueError("Unexpected trailing bytes in OPEN_CAMERA")
    keys = (
        "width",
        "height",
        "fps",
        "bitrate",
        "enableMvHevc",
        "renderMode",
        "port",
        "camera",
        "ip",
    )
    return dict(zip(keys, (*values, *strings)))


def is_independent_h264(access_unit: bytes) -> bool:
    """Returns ``True`` iff Annex-B H.264 AU contains SPS/PPS/IDR and no inter slices."""
    nals = [nal for nal in _ANNEX_B_SPLIT.split(access_unit) if nal]
    if not nals:
        return False
    nal_types = {nal[0] & 0x1F for nal in nals}
    return {5, 7, 8}.issubset(nal_types) and not (nal_types & {1, 2, 3, 4})


def is_independent_hevc(access_unit: bytes) -> bool:
    """Returns ``True`` iff Annex-B HEVC AU contains VPS/SPS/PPS/IDR and no trail slices."""
    nals = [nal for nal in _ANNEX_B_SPLIT.split(access_unit) if len(nal) >= 2]
    if not nals:
        return False
    nal_types = {(nal[0] >> 1) & 0x3F for nal in nals}
    return (
        {32, 33, 34}.issubset(nal_types)
        and bool(nal_types & {19, 20})
        and not (nal_types & set(range(19)))
    )


def pack_rps2_frame(
    metadata: dict[str, Any],
    access_unit: bytes,
    *,
    codec: str = "h264",
) -> EncodedStereoFrame:
    """Validates optical honesty + IDR independence and wraps into an ``RPS2`` record."""
    if codec not in ("h264", "hevc"):
        raise ValueError(f"Unsupported stereo video codec: {codec!r}")
    is_idr = is_independent_hevc if codec == "hevc" else is_independent_h264
    schema = metadata.get("schema")

    if schema == RAW_STEREO_PROTOCOL:
        if (
            metadata.get("projection") != "flat"
            or metadata.get("view_lock") != "head"
            or metadata.get("calibration_verified") is not False
            or metadata.get("exposure_sync_verified") is not False
        ):
            raise ValueError("raw-stereo/1 must remain explicitly uncalibrated and head-locked")
        if not is_idr(access_unit):
            raise ValueError("raw-stereo/1 requires independently decodable IDR access units")
        return _pack_paired_rps2(dict(metadata, video_codec=codec), access_unit)

    if schema == RAW_PREVIEW_PROTOCOL:
        if (
            codec != "h264"
            or not is_independent_h264(access_unit)
            or not 0 < len(access_unit) <= MAX_VIDEO_RECORD_BYTES
        ):
            raise ValueError("raw-stereo-preview/1 requires bounded H.264 SPS/PPS/IDR")
        return EncodedStereoFrame(
            frame_id=int(metadata["frame_id"]),
            captured_ns=int(metadata["capture_monotonic_ns"]),
            data=struct.pack(">I", len(access_unit)) + access_unit,
            skew_ns=int(metadata.get("eye_skew_ns", 0)),
        )

    if schema != STEREO_V3_PROTOCOL:
        raise ValueError(f"Unsupported stereo metadata schema: {schema!r}")
    if not is_idr(access_unit):
        raise ValueError("realpilot.stereo/3 requires independently decodable IDR access units")
    return _pack_paired_rps2(dict(metadata, video_codec=codec), access_unit)


def _pack_paired_rps2(metadata: dict[str, Any], access_unit: bytes) -> EncodedStereoFrame:
    meta_bytes = json.dumps(metadata, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if (
        not 2 <= len(meta_bytes) <= 4096
        or len(access_unit) == 0
        or len(meta_bytes) + len(access_unit) + 8 > MAX_VIDEO_RECORD_BYTES
    ):
        raise ValueError("RPS2 metadata or access unit size out of bounds")
    header = struct.pack(">I4sI", 8 + len(meta_bytes) + len(access_unit), b"RPS2", len(meta_bytes))
    return EncodedStereoFrame(
        frame_id=int(metadata["frame_id"]),
        captured_ns=int(metadata["capture_monotonic_ns"]),
        data=header + meta_bytes + access_unit,
        skew_ns=int(metadata.get("eye_skew_ns", 0)),
    )


def unpack_rps2_record(record: bytes) -> tuple[dict[str, Any], bytes]:
    """Unpacks and validates one ``RPS2`` wire record into ``(metadata, access_unit)``."""
    if len(record) < 12:
        raise ValueError("Truncated RPS2 header")
    body_len, magic, meta_len = struct.unpack_from(">I4sI", record, 0)
    if magic != b"RPS2":
        raise ValueError(f"Expected RPS2 magic, got {magic!r}")
    if body_len + 4 != len(record):
        raise ValueError("RPS2 length header mismatch")
    if meta_len < 2 or 12 + meta_len >= len(record):
        raise ValueError("Invalid RPS2 metadata length")
    meta = json.loads(record[12 : 12 + meta_len].decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("RPS2 metadata must be a JSON object")
    access_unit = record[12 + meta_len :]
    return meta, access_unit

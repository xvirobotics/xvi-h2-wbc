"""Anti-SSRF TCP stereo video server compatible with the PICO ``MechaPico`` client."""

from __future__ import annotations

from collections import Counter
import ipaddress
import json
import socket
import threading
import time
from typing import Any

from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.core.config import VideoConfig
from xvi_teleop.core.telemetry import HolographicTelemetry
from xvi_teleop.video.protocol import (
    CAPABILITIES_SCHEMA,
    RAW_STEREO_PROTOCOL,
    RENDER_MODE_LEGACY_RAW,
    RENDER_MODE_RPS2_H264,
    RENDER_MODE_RPS2_HEVC,
    STEREO_V3_PROTOCOL,
    ControlFrameBuffer,
    EncodedStereoFrame,
    decode_camera_request,
    encode_control_command,
)


class LatestEncodedSlot:
    """Single-slot monotonic frame holder guaranteeing latest IDR wins without queueing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: EncodedStereoFrame | None = None
        self._last_frame_id = 0

    def publish(self, frame: EncodedStereoFrame) -> None:
        with self._lock:
            if frame.frame_id <= self._last_frame_id:
                raise ValueError("Encoded frame_id must be strictly monotonic")
            self._frame = frame
            self._last_frame_id = frame.frame_id

    def get(self) -> EncodedStereoFrame | None:
        with self._lock:
            return self._frame

    def clear(self) -> None:
        with self._lock:
            self._frame = None


class StereoVideoServer:
    """``MechaPico``-compatible LAN stereo control & outbound ``RPS2`` video server.

    Security & safety guarantees:
    - Restricts TCP peers strictly to ``config.allow_subnets``.
    - Enforces anti-SSRF ``request["ip"] == peer`` on ``OPEN_CAMERA``.
    - Rejects unnegotiated geometry/fps/bitrate/renderMode requests.
    - Drops expired (> ``max_age_ns``) IDR frames before transmission.
    - Never touches DDS, ``rt/lowcmd``, or XR SDK state.
    """

    def __init__(
        self,
        config: VideoConfig,
        *,
        clock: Clock | None = None,
    ) -> None:
        self._config = config
        self._clock: Clock = clock or SystemClock()
        out_w, out_h = config.effective_output_eye_size
        self._geometry = (2 * out_w, out_h)
        self._protocol = (
            (RAW_STEREO_PROTOCOL if config.codec == "hevc" else "legacy")
            if config.raw_preview
            else STEREO_V3_PROTOCOL
        )
        self._projection = "flat" if config.raw_preview else "perspective"
        self._render_mode = (
            RENDER_MODE_RPS2_HEVC
            if config.codec == "hevc"
            else (RENDER_MODE_LEGACY_RAW if config.raw_preview else RENDER_MODE_RPS2_H264)
        )
        self._allow_nets = [
            ipaddress.ip_network(cidr, strict=False) for cidr in config.allow_subnets
        ]

        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((config.bind_host, config.control_port))
        self._port = int(self._server.getsockname()[1])
        self._server.listen(2)
        self._server.settimeout(0.1)

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._client_connected = False
        self._video_lock = threading.Lock()
        self._video_sock: socket.socket | None = None
        self._video_stop: threading.Event | None = None
        self._video_desired = False
        self._slot = LatestEncodedSlot()

        self.counts: Counter[str] = Counter(
            {
                "unallowed_peer": 0,
                "control_disconnects": 0,
                "video_connections": 0,
                "video_disconnects": 0,
                "video_frames_sent": 0,
                "expired_before_send": 0,
                "rejected_requests": 0,
            }
        )
        self._last_error = ""
        self._send_last_ms = 0.0
        self._last_skew_ms: float | None = None

    @property
    def port(self) -> int:
        return self._port

    @property
    def protocol(self) -> str:
        return self._protocol

    @property
    def render_mode(self) -> int:
        return self._render_mode

    @property
    def slot(self) -> LatestEncodedSlot:
        return self._slot

    def has_active_video(self) -> bool:
        """Returns True while a PICO video stream has been opened or is actively sending."""
        with self._video_lock:
            return self._video_desired or self._video_sock is not None

    def publish_frame(self, frame: EncodedStereoFrame) -> None:
        """Publishes a newly encoded ``RPS2`` frame for streaming."""
        self._last_skew_ms = round(frame.skew_ns / 1e6, 3)
        self._slot.publish(frame)

    def describe_capabilities(self, request_id: str) -> dict[str, Any]:
        """Builds the ``MECHA_VIDEO_CAPABILITIES`` response payload."""
        return {
            "schema": CAPABILITIES_SCHEMA,
            "family": "Mecha",
            "protocol": self._protocol,
            "request_id": request_id,
            "width": self._geometry[0],
            "height": self._geometry[1],
            "fps": self._config.fps,
            "bitrate": self._config.bitrate,
            "projection": self._projection,
            "stereo_layout": "side_by_side",
            "codecs": [self._config.codec],
            "calibration_verified": self._config.calibration_verified,
            "exposure_sync_verified": self._config.exposure_sync_verified,
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._accept_loop, name="xvi-stereo-ctrl", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._close_video()
        try:
            self._server.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _is_peer_allowed(self, peer_ip: str) -> bool:
        addr = ipaddress.ip_address(peer_ip)
        return any(addr in net for net in self._allow_nets)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, addr = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            peer_ip = addr[0]
            if not self._is_peer_allowed(peer_ip):
                conn.close()
                self.counts["unallowed_peer"] += 1
                continue
            self._client_connected = True
            try:
                self._serve_control_session(conn, peer_ip)
            except (OSError, ValueError, UnicodeError) as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self.counts["control_disconnects"] += 1
            finally:
                self._close_video()
                try:
                    conn.close()
                except OSError:
                    pass
                self._client_connected = False

    def _close_video(self) -> None:
        with self._video_lock:
            self._video_desired = False
            if self._video_stop is not None:
                self._video_stop.set()
            old_sock, self._video_sock = self._video_sock, None
        if old_sock is not None:
            try:
                old_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            old_sock.close()

    def _serve_control_session(self, conn: socket.socket, peer_ip: str) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(0.1)
        frame_buf = ControlFrameBuffer()
        audio_session_id = ""
        negotiated = False
        now_init_s = time.monotonic()
        next_ping_s = now_init_s + 1.5
        last_pong_s = now_init_s

        while not self._stop.is_set():
            now_s = time.monotonic()
            if now_s >= next_ping_s:
                conn.sendall(encode_control_command("PING", str(time.time_ns()).encode("ascii")))
                next_ping_s = now_s + 1.0
            if now_s - last_pong_s > 15.0:
                raise TimeoutError("Control channel heartbeat timed out")
            try:
                chunk = conn.recv(65_536)
            except TimeoutError:
                continue
            if not chunk:
                return

            for name, payload in frame_buf.feed(chunk):
                if name == "PONG":
                    last_pong_s = time.monotonic()
                elif name == "PING":
                    conn.sendall(encode_control_command("PONG", payload))
                elif name == "MECHA_VIDEO_CAPABILITIES":
                    req = json.loads(payload.decode("utf-8"))
                    if not isinstance(req, dict):
                        self.counts["rejected_requests"] += 1
                        raise ValueError("MECHA_VIDEO_CAPABILITIES requires JSON object")
                    nonce = req.get("request_id")
                    if (
                        req.get("schema") != CAPABILITIES_SCHEMA
                        or not isinstance(nonce, str)
                        or not 16 <= len(nonce) <= 128
                    ):
                        self.counts["rejected_requests"] += 1
                        raise ValueError("Invalid capabilities request_id or schema")
                    reply = json.dumps(
                        self.describe_capabilities(nonce), separators=(",", ":")
                    ).encode("utf-8")
                    conn.sendall(encode_control_command(name, reply))
                    negotiated = True
                elif name == "AUDIO_SESSION":
                    text = payload.decode("ascii")
                    if not 16 <= len(text) <= 128 or not all(
                        ch.isalnum() or ch in "-_" for ch in text
                    ):
                        self.counts["rejected_requests"] += 1
                        raise ValueError("Invalid AUDIO_SESSION identifier")
                    audio_session_id = text
                elif name == "OPEN_CAMERA":
                    if not negotiated or not audio_session_id:
                        self.counts["rejected_requests"] += 1
                        raise ValueError("OPEN_CAMERA requires capabilities + AUDIO_SESSION first")
                    req = decode_camera_request(payload)
                    if (
                        req["ip"] != peer_ip
                        or not 1024 <= req["port"] <= 65535
                        or (req["width"], req["height"]) != self._geometry
                        or req["renderMode"] != self._render_mode
                        or req["enableMvHevc"] != 0
                        or req["fps"] != self._config.fps
                        or req["bitrate"] != self._config.bitrate
                    ):
                        self.counts["rejected_requests"] += 1
                        raise ValueError("OPEN_CAMERA rejected (SSRF or unnegotiated parameters)")
                    self._close_video()
                    video_stop = threading.Event()
                    with self._video_lock:
                        self._video_stop = video_stop
                        self._video_desired = True
                    threading.Thread(
                        target=self._send_video_loop,
                        args=(peer_ip, int(req["port"]), video_stop),
                        name="xvi-stereo-tx",
                        daemon=True,
                    ).start()
                    conn.sendall(encode_control_command("OPEN_CAMERA", b""))
                    ack = {
                        "schema": "g1_wuji_audio_ports_v2",
                        "audio_request_id": audio_session_id,
                        "audio_stream_port": 0,
                        "microphone_upload_port": 0,
                        "microphone_upload_token": "",
                        "microphone_upload_protocol": "g1_wuji_audio_uplink_v1",
                        "sample_rate": 16000,
                        "channels": 1,
                        "sample_format": "s16le",
                        "video_projection": self._projection,
                        "video_stereo_layout": "side_by_side",
                        "video_view_lock": "head",
                        "video_protocol": self._protocol,
                    }
                    conn.sendall(
                        encode_control_command(
                            "AUDIO_CONFIG", json.dumps(ack, separators=(",", ":")).encode("utf-8")
                        )
                    )
                    audio_session_id = ""
                elif name == "CLOSE_CAMERA":
                    self._close_video()
                    conn.sendall(encode_control_command("CLOSE_CAMERA", b""))

    def _send_video_loop(self, peer_ip: str, port: int, stop_event: threading.Event) -> None:
        sock: socket.socket | None = None
        try:
            sock = socket.create_connection((peer_ip, port), timeout=1.0)
            sock.settimeout(0.2)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65_536)
            if self._config.socket_tos:
                try:
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, self._config.socket_tos)
                except OSError:
                    pass
            with self._video_lock:
                if stop_event.is_set():
                    return
                self._video_sock = sock
            self.counts["video_connections"] += 1

            last_sent_id = 0
            while not stop_event.is_set() and not self._stop.is_set():
                frame = self._slot.get()
                if frame is None or frame.frame_id <= last_sent_id:
                    time.sleep(0.002)
                    continue
                last_sent_id = frame.frame_id
                age_ns = self._clock.monotonic_ns() - frame.captured_ns
                if age_ns < 0 or age_ns > self._config.max_age_ns:
                    self.counts["expired_before_send"] += 1
                    continue

                t_start = time.monotonic()
                pending = memoryview(frame.data)
                last_progress = t_start
                while pending and not stop_event.is_set() and not self._stop.is_set():
                    try:
                        written = sock.send(pending)
                    except TimeoutError:
                        if time.monotonic() - last_progress > 8.0:
                            raise TimeoutError("Video send stalled for >8s")
                        continue
                    if written <= 0:
                        raise ConnectionResetError("Peer closed video socket")
                    pending = pending[written:]
                    last_progress = time.monotonic()

                self._send_last_ms = round((time.monotonic() - t_start) * 1000.0, 2)
                self.counts["video_frames_sent"] += 1
        except OSError as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self.counts["video_disconnects"] += 1
        finally:
            with self._video_lock:
                if self._video_sock is sock:
                    self._video_sock = None
                if self._video_stop is stop_event:
                    self._video_desired = False
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def telemetry(self) -> HolographicTelemetry:
        """Builds ``HolographicTelemetry`` for Unity and Workbench display."""
        with self._video_lock:
            video_active = self._video_sock is not None
        return HolographicTelemetry(
            enabled=self._config.enabled,
            protocol=self._protocol,
            codec=self._config.codec,
            projection=self._projection,
            eye_width=self._config.eye_width,
            eye_height=self._config.eye_height,
            fps=self._config.fps,
            client_connected=self._client_connected,
            video_active=video_active,
            frames_sent=int(self.counts["video_frames_sent"]),
            expired_frames=int(self.counts["expired_before_send"]),
            skew_ms=self._last_skew_ms,
            send_last_ms=self._send_last_ms,
            calibration_verified=self._config.calibration_verified,
            exposure_sync_verified=self._config.exposure_sync_verified,
            last_error=self._last_error,
        )

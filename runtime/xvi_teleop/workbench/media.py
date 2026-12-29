"""Real Thor Argus & PC2 wrist 4-camera preview servers and bounded Workbench media hub.

Implements the exact read-only LAN camera contracts for H2:
- Thor Argus JPEG bridge: ``GET /head_left.jpg``, ``/head_right.jpg``, ``/status``
- PC2 dual-wrist V4L2 HTTP service: ``GET /pair`` (``<II`` binary JPEG pair), ``/status``
- Workbench ``CameraPreviewHub``: polls both hosts with ``ProxyHandler({})``,
  pure-Python JPEG SOF dimension validation, and 2.0 s freshness expiry.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import struct
import threading
import time
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.video.sources import V4L2WristCameraSource

CAMERA_SLOTS = ("head_left", "head_right", "wrist_left", "wrist_right")
MIN_JPEG_BYTES = 128
MAX_JPEG_BYTES = 5_000_000
FRESH_WINDOW_S = 2.0
_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def parse_jpeg_dimensions(raw: bytes) -> tuple[int, int]:
    """Parses ``(width, height)`` from a JPEG bitstream without OpenCV."""
    if not MIN_JPEG_BYTES <= len(raw) <= MAX_JPEG_BYTES or not raw.startswith(b"\xff\xd8"):
        raise ValueError("Invalid JPEG magic or length")
    pos = 2
    end = len(raw)
    while pos + 4 <= end:
        while pos < end and raw[pos] != 0xFF:
            pos += 1
        while pos < end and raw[pos] == 0xFF:
            pos += 1
        if pos >= end:
            break
        marker = raw[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > end:
            break
        seg_len = struct.unpack_from(">H", raw, pos)[0]
        if seg_len < 2 or pos + seg_len > end:
            raise ValueError("Truncated JPEG segment")
        if marker in _SOF_MARKERS:
            if seg_len < 7:
                raise ValueError("Invalid JPEG SOF segment")
            height, width = struct.unpack_from(">HH", raw, pos + 3)
            if not (16 <= width <= 4096 and 16 <= height <= 4096):
                raise ValueError(f"JPEG dimensions out of bounds: {width}x{height}")
            return int(width), int(height)
        pos += seg_len
    raise ValueError("JPEG missing SOF dimensions")


def validate_jpeg(raw: bytes) -> bytes:
    """Validates JPEG magic, bounds, and SOF dimensions; returns ``raw`` unchanged."""
    parse_jpeg_dimensions(raw)
    return raw


def encode_jpeg_pair(left_jpeg: bytes, right_jpeg: bytes) -> bytes:
    """Packs left/right JPEGs into PC2's ``<II`` binary stereo pair format."""
    validate_jpeg(left_jpeg)
    validate_jpeg(right_jpeg)
    return struct.pack("<II", len(left_jpeg), len(right_jpeg)) + left_jpeg + right_jpeg


def decode_jpeg_pair(raw: bytes) -> tuple[bytes, bytes]:
    """Unpacks and validates a PC2 ``<II`` binary JPEG pair."""
    if len(raw) < 8 or len(raw) > 2 * MAX_JPEG_BYTES + 8:
        raise ValueError("Invalid JPEG pair payload length")
    left_len, right_len = struct.unpack_from("<II", raw, 0)
    if 8 + left_len + right_len != len(raw):
        raise ValueError("Incomplete JPEG pair payload")
    left = validate_jpeg(raw[8 : 8 + left_len])
    right = validate_jpeg(raw[8 + left_len :])
    if parse_jpeg_dimensions(left) != parse_jpeg_dimensions(right):
        raise ValueError("Mismatched left/right JPEG dimensions in pair")
    return left, right


@dataclass(frozen=True)
class CachedCameraFrame:
    """Latest validated JPEG frame for a single Workbench slot."""

    jpeg: bytes
    received_s: float
    counter: int
    source: str


class CameraPreviewCache:
    """Single-slot per-camera preview cache with automatic freshness expiry."""

    def __init__(
        self, *, fresh_window_s: float = FRESH_WINDOW_S, clock: Clock | None = None
    ) -> None:
        self._fresh_window_s = float(fresh_window_s)
        self._clock: Clock = clock or SystemClock()
        self._lock = threading.Lock()
        self._frames: dict[str, CachedCameraFrame] = {}
        self._errors: dict[str, str] = {"head": "waiting", "wrist": "waiting"}

    def publish(self, slot: str, jpeg: bytes, *, source: str) -> None:
        if slot not in CAMERA_SLOTS:
            raise ValueError(f"Unknown camera slot: {slot!r}")
        validate_jpeg(jpeg)
        now_s = self._clock.monotonic_ns() / 1e9
        with self._lock:
            prev = self._frames.get(slot)
            counter = 1 if prev is None else prev.counter + 1
            self._frames[slot] = CachedCameraFrame(
                jpeg=jpeg, received_s=now_s, counter=counter, source=source
            )
            group = "head" if slot.startswith("head_") else "wrist"
            self._errors[group] = ""

    def set_error(self, group: str, error: str) -> None:
        with self._lock:
            self._errors[group] = str(error)[:180]

    def get_jpeg(self, slot: str) -> bytes | None:
        now_s = self._clock.monotonic_ns() / 1e9
        with self._lock:
            frame = self._frames.get(slot)
            if frame is None or not (0.0 <= now_s - frame.received_s < self._fresh_window_s):
                return None
            return frame.jpeg

    def status(self) -> dict[str, Any]:
        now_s = self._clock.monotonic_ns() / 1e9
        with self._lock:
            slots: dict[str, Any] = {}
            live_count = 0
            for slot in CAMERA_SLOTS:
                frame = self._frames.get(slot)
                age = None if frame is None else round(now_s - frame.received_s, 3)
                live = age is not None and 0.0 <= age < self._fresh_window_s
                if live:
                    live_count += 1
                slots[slot] = {
                    "live": live,
                    "age_s": age,
                    "counter": frame.counter if frame else 0,
                    "source": frame.source if frame else "",
                }
            return {
                "live_count": live_count,
                "slots": slots,
                "errors": dict(self._errors),
                "read_only": True,
            }


class CameraPreviewHub:
    """Background HTTP poller pulling live Thor head & PC2 wrist previews into Workbench."""

    def __init__(
        self,
        *,
        head_preview_url: str = "",
        wrist_pair_url: str = "",
        poll_hz: float = 10.0,
        timeout_s: float = 1.5,
        clock: Clock | None = None,
    ) -> None:
        self._head_url = head_preview_url.rstrip("/")
        self._wrist_url = wrist_pair_url.rstrip("/")
        self._poll_period = 1.0 / max(1.0, min(30.0, float(poll_hz)))
        self._timeout_s = float(timeout_s)
        self._cache = CameraPreviewCache(clock=clock)
        self._opener = build_opener(ProxyHandler({}))  # Never proxy robot LAN traffic.
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def cache(self) -> CameraPreviewCache:
        return self._cache

    def get_jpeg(self, slot: str) -> bytes | None:
        return self._cache.get_jpeg(slot)

    def start(self) -> None:
        self._stop.clear()
        if self._head_url:
            t = threading.Thread(target=self._poll_head_loop, name="xvi-cam-head", daemon=True)
            t.start()
            self._threads.append(t)
        if self._wrist_url:
            t = threading.Thread(target=self._poll_wrist_loop, name="xvi-cam-wrist", daemon=True)
            t.start()
            self._threads.append(t)

    def _fetch(self, url: str) -> bytes:
        req = Request(url, headers={"Accept": "*/*"})
        with self._opener.open(req, timeout=self._timeout_s) as resp:
            if resp.status != 200:
                raise OSError(f"HTTP {resp.status} from {url}")
            return bytes(resp.read(2 * MAX_JPEG_BYTES + 16))

    def _poll_head_loop(self) -> None:
        while not self._stop.is_set():
            try:
                for slot in ("head_left", "head_right"):
                    raw = self._fetch(f"{self._head_url}/{slot}.jpg")
                    self._cache.publish(slot, raw, source=self._head_url)
            except (OSError, URLError, ValueError) as exc:
                self._cache.set_error("head", str(exc))
            self._stop.wait(self._poll_period)

    def _poll_wrist_loop(self) -> None:
        pair_url = (
            self._wrist_url if self._wrist_url.endswith("/pair") else f"{self._wrist_url}/pair"
        )
        while not self._stop.is_set():
            try:
                raw = self._fetch(pair_url)
                left_jpeg, right_jpeg = decode_jpeg_pair(raw)
                self._cache.publish("wrist_left", left_jpeg, source=pair_url)
                self._cache.publish("wrist_right", right_jpeg, source=pair_url)
            except (OSError, URLError, ValueError) as exc:
                self._cache.set_error("wrist", str(exc))
            self._stop.wait(self._poll_period)

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.5)
        self._threads.clear()


class _ArgusJpegEyeReader:
    """Read-only GStreamer ``shmsrc ! jpegenc ! appsink`` reader for one Thor eye."""

    def __init__(self, side: str, socket_path: str, width: int, height: int) -> None:
        self.side = side
        self.socket_path = socket_path
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._frame = b""
        self._timestamp = 0.0
        self._received = 0
        self._error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name=f"xvi-argus-jpg-{self.side}", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst  # type: ignore[import-not-found]

        Gst.init(None)
        jpeg_elem = "nvjpegenc" if Gst.ElementFactory.find("nvjpegenc") else "jpegenc"
        launch = (
            "shmsrc name=shared is-live=true do-timestamp=true ! "
            f"video/x-raw,format=I420,width={self.width},height={self.height},framerate=30/1 ! "
            f"{jpeg_elem} ! image/jpeg ! appsink name=jpg max-buffers=1 drop=true sync=false"
        )
        while not self._stop.is_set():
            pipeline = None
            try:
                pipeline = Gst.parse_launch(launch)
                pipeline.get_by_name("shared").set_property("socket-path", self.socket_path)
                sink = pipeline.get_by_name("jpg")
                if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                    raise RuntimeError(f"Failed to start Argus JPEG reader on {self.socket_path}")
                idle_polls = 0
                while not self._stop.is_set():
                    sample = sink.emit("try-pull-sample", 200_000_000)
                    if sample is None:
                        idle_polls += 1
                        if idle_polls >= 10:
                            raise RuntimeError(f"Argus SHM reader stalled on {self.socket_path}")
                        continue
                    idle_polls = 0
                    buf = sample.get_buffer()
                    ok, mapped = buf.map(Gst.MapFlags.READ)
                    if not ok:
                        continue
                    try:
                        raw = bytes(mapped.data)
                    finally:
                        buf.unmap(mapped)
                    validate_jpeg(raw)
                    with self._lock:
                        self._frame = raw
                        self._timestamp = time.monotonic()
                        self._received += 1
                        self._error = ""
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)[:160]
            finally:
                if pipeline is not None:
                    pipeline.set_state(Gst.State.NULL)
            self._stop.wait(1.0)

    def get_jpeg(self) -> bytes | None:
        with self._lock:
            if not self._frame or (time.monotonic() - self._timestamp) >= FRESH_WINDOW_S:
                return None
            return self._frame

    def status(self) -> dict[str, Any]:
        with self._lock:
            age = round(time.monotonic() - self._timestamp, 3) if self._timestamp else None
            return {
                "live": age is not None and 0.0 <= age < FRESH_WINDOW_S and bool(self._frame),
                "age_s": age,
                "frames_received": self._received,
                "error": self._error,
            }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class ThorArgusJpegServer:
    """Read-only HTTP bridge serving ``/head_left.jpg``, ``/head_right.jpg``, and ``/status``."""

    def __init__(
        self,
        *,
        bind_host: str = "127.0.0.1",
        port: int = 18088,
        allow_subnets: tuple[str, ...] = ("127.0.0.0/8",),
        left_shm_path: str = "/tmp/h2camL",
        right_shm_path: str = "/tmp/h2camR",
        width: int = 1280,
        height: int = 960,
        frame_provider: Callable[[str], bytes | None] | None = None,
    ) -> None:
        self._allow_nets = [ipaddress.ip_network(c, strict=False) for c in allow_subnets]
        self._frame_provider = frame_provider
        self._readers: dict[str, _ArgusJpegEyeReader] = {}
        if frame_provider is None:
            self._readers = {
                "head_left": _ArgusJpegEyeReader("left", left_shm_path, width, height),
                "head_right": _ArgusJpegEyeReader("right", right_shm_path, width, height),
            }
        self._httpd = ThreadingHTTPServer((bind_host, port), self._make_handler())
        self._port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._port

    def _get_eye_jpeg(self, slot: str) -> bytes | None:
        if self._frame_provider is not None:
            return self._frame_provider(slot)
        reader = self._readers.get(slot)
        return reader.get_jpeg() if reader is not None else None

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: object) -> None:
                return None

            def do_GET(self) -> None:
                peer = ipaddress.ip_address(self.client_address[0])
                if not any(peer in net for net in parent._allow_nets):
                    self.send_error(403)
                    return
                if self.path == "/status":
                    body = json.dumps(
                        {
                            "source": "Thor Argus SHM JPEG bridge",
                            "readonly": True,
                            "starts_argus": False,
                            "left": (
                                parent._readers["head_left"].status()
                                if "head_left" in parent._readers
                                else {"live": parent._get_eye_jpeg("head_left") is not None}
                            ),
                            "right": (
                                parent._readers["head_right"].status()
                                if "head_right" in parent._readers
                                else {"live": parent._get_eye_jpeg("head_right") is not None}
                            ),
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path in ("/head_left.jpg", "/head_right.jpg"):
                    slot = self.path.lstrip("/").removesuffix(".jpg")
                    jpeg = parent._get_eye_jpeg(slot)
                    if not jpeg:
                        self.send_error(503, f"{slot} offline")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                self.send_error(404)

        return _Handler

    def start(self) -> None:
        for reader in self._readers.values():
            reader.start()
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        for reader in self._readers.values():
            reader.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class Pc2WristCameraServer:
    """Read-only HTTP server on PC2 serving dual V4L2 wrist cameras on ``GET /pair``."""

    def __init__(
        self,
        *,
        bind_host: str = "127.0.0.1",
        port: int = 5565,
        allow_subnets: tuple[str, ...] = ("127.0.0.0/8",),
        left_device: str = "",
        right_device: str = "",
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        frame_provider: Callable[[str], bytes | None] | None = None,
    ) -> None:
        self._allow_nets = [ipaddress.ip_network(c, strict=False) for c in allow_subnets]
        self._frame_provider = frame_provider
        self._sources: dict[str, V4L2WristCameraSource] = {}
        self._cache = CameraPreviewCache()
        self._stop = threading.Event()
        self._poll_thread: threading.Thread | None = None
        if frame_provider is None:
            if left_device:
                self._sources["wrist_left"] = V4L2WristCameraSource(
                    device_path=left_device, width=width, height=height, fps=fps
                )
            if right_device:
                self._sources["wrist_right"] = V4L2WristCameraSource(
                    device_path=right_device, width=width, height=height, fps=fps
                )
        self._fps = max(1, int(fps))
        self._httpd = ThreadingHTTPServer((bind_host, port), self._make_handler())
        self._port = int(self._httpd.server_address[1])
        self._server_thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._port

    def _get_pair(self) -> tuple[bytes | None, bytes | None]:
        if self._frame_provider is not None:
            return self._frame_provider("wrist_left"), self._frame_provider("wrist_right")
        return self._cache.get_jpeg("wrist_left"), self._cache.get_jpeg("wrist_right")

    def _capture_loop(self) -> None:
        for src in self._sources.values():
            src.open()
        period = 1.0 / self._fps
        while not self._stop.is_set():
            for slot, src in self._sources.items():
                jpeg = src.read_jpeg()
                if jpeg:
                    try:
                        self._cache.publish(slot, jpeg, source="v4l2")
                    except ValueError:
                        pass
            self._stop.wait(period)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: object) -> None:
                return None

            def do_GET(self) -> None:
                peer = ipaddress.ip_address(self.client_address[0])
                if not any(peer in net for net in parent._allow_nets):
                    self.send_error(403)
                    return
                left, right = parent._get_pair()
                ready = left is not None and right is not None
                if self.path == "/status":
                    body = json.dumps(
                        {
                            "ready": ready,
                            "left_live": left is not None,
                            "right_live": right is not None,
                            "actuator_commands": False,
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path != "/pair":
                    self.send_error(404)
                    return
                if not ready or left is None or right is None:
                    self.send_error(503, "wrist stereo not fresh")
                    return
                payload = encode_jpeg_pair(left, right)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-h2-stereo-jpeg-pair")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        return _Handler

    def start(self) -> None:
        self._stop.clear()
        if self._sources:
            self._poll_thread = threading.Thread(
                target=self._capture_loop, name="xvi-pc2-v4l2", daemon=True
            )
            self._poll_thread.start()
        self._server_thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
        )
        self._server_thread.start()

    def close(self) -> None:
        self._stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=2.0)
        for src in self._sources.values():
            src.close()
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)

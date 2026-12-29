"""Real Jetson/Thor NVENC GStreamer all-IDR encoder and deterministic mock encoder."""

from __future__ import annotations

from collections.abc import Callable
import threading
from typing import Any, Protocol

import numpy as np

from xvi_teleop.video.protocol import EncodedStereoFrame, pack_rps2_frame

EncodedCallback = Callable[[EncodedStereoFrame], None]


class StereoEncoder(Protocol):
    """Encodes stitched side-by-side stereo images into framed ``RPS2`` IDR records."""

    @property
    def codec(self) -> str:
        """Returns ``'h264'`` or ``'hevc'``."""

    def start(self, on_frame: EncodedCallback) -> None:
        """Starts the encoder and registers the framed output callback."""

    def submit(self, image: np.ndarray, metadata: dict[str, Any]) -> None:
        """Submits one side-by-side image and its capture-time metadata."""

    def bus_error(self) -> str:
        """Returns a non-empty fault string if the encoder has failed."""

    def close(self) -> None:
        """Releases underlying hardware encoder resources."""


class MockIdrEncoder:
    """Produces syntactically valid Annex-B independent IDR access units for testing."""

    def __init__(self, *, codec: str = "h264") -> None:
        if codec not in ("h264", "hevc"):
            raise ValueError(f"Unsupported codec: {codec!r}")
        self._codec = codec
        self._counter = 0
        self._on_frame: EncodedCallback | None = None

    @property
    def codec(self) -> str:
        return self._codec

    def start(self, on_frame: EncodedCallback) -> None:
        self._on_frame = on_frame

    def encode_pair(self, left_bytes: bytes, right_bytes: bytes) -> bytes:
        self._counter += 1
        tag = f"{self._counter}:{len(left_bytes)}:{len(right_bytes)}".encode("ascii")
        if self._codec == "hevc":
            return (
                b"\x00\x00\x00\x01\x40\x01\x0c\x01"
                b"\x00\x00\x00\x01\x42\x01\x01\x01"
                b"\x00\x00\x00\x01\x44\x01\xc0\xf0"
                b"\x00\x00\x00\x01\x26\x01" + tag
            )
        return (
            b"\x00\x00\x00\x01\x67\x42\xc0\x1f"
            b"\x00\x00\x00\x01\x68\xce\x3c\x80"
            b"\x00\x00\x00\x01\x65\x88" + tag
        )

    def submit(self, image: np.ndarray, metadata: dict[str, Any]) -> None:
        au = self.encode_pair(image.tobytes()[:32], image.tobytes()[-32:])
        framed = pack_rps2_frame(metadata, au, codec=self._codec)
        if self._on_frame is not None:
            self._on_frame(framed)

    def bus_error(self) -> str:
        return ""

    def close(self) -> None:
        self._on_frame = None


class NvencGStreamerEncoder:
    """Real Jetson/Thor all-IDR hardware encoder via GStreamer ``nvv4l2h264enc/h265enc``.

    Matches the verified Thor pipeline contract:
    - All-intra (`iframeinterval=1 idrinterval=1 num-B-Frames=0 insert-sps-pps=true`)
      so dropping a superseded access unit never corrupts downstream PICO decoding.
    - Tracks exact ``frame_id -> metadata`` correspondence across GStreamer's
      asynchronous buffer PTS so metadata timestamps are never restamped.
    - Never silently falls back to CPU software encoding on live robot runs.
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        fps: int = 30,
        bitrate: int = 8_000_000,
        codec: str = "h264",
        pixel_format: str = "I420",
        chroma_site: str | None = None,
    ) -> None:
        if codec not in ("h264", "hevc"):
            raise ValueError(f"Unsupported codec: {codec!r}")
        if pixel_format not in ("I420", "BGR"):
            raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
        if chroma_site is not None and (
            pixel_format != "I420" or chroma_site not in ("jpeg", "mpeg2", "cosited")
        ):
            raise ValueError(f"Unsupported chroma_site: {chroma_site!r}")
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)
        self._bitrate = int(bitrate)
        self._codec = codec
        self._pixel_format = pixel_format
        self._chroma_site = chroma_site

        self._gst: Any = None
        self._pipeline: Any = None
        self._appsrc: Any = None
        self._on_frame: EncodedCallback | None = None
        self._lock = threading.Lock()
        self._pending: dict[int, dict[str, Any]] = {}
        self._last_emitted_id = 0
        self._fault = ""
        self._closed = False

    @property
    def codec(self) -> str:
        return self._codec

    def pipeline_description(self) -> str:
        """Returns the all-IDR NVENC GStreamer launch string for Jetson/Thor."""
        enc = "nvv4l2h265enc" if self._codec == "hevc" else "nvv4l2h264enc"
        parse = "h265parse" if self._codec == "hevc" else "h264parse"
        caps_codec = "h265" if self._codec == "hevc" else "h264"
        chroma = f",chroma-site={self._chroma_site}" if self._chroma_site else ""
        conv = "videoconvert ! video/x-raw,format=I420 ! " if self._pixel_format == "BGR" else ""
        return (
            f"appsrc name=raw is-live=true format=time block=false max-buffers=2 "
            f'leaky-type=downstream caps="video/x-raw,format={self._pixel_format},'
            f'width={self._width},height={self._height},framerate={self._fps}/1{chroma}" ! '
            f"queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
            f"{conv}nvvidconv ! video/x-raw(memory:NVMM),format=NV12{chroma} ! "
            f"{enc} bitrate={self._bitrate} iframeinterval=1 idrinterval=1 "
            f"insert-sps-pps=true num-B-Frames=0 ! "
            f"{parse} config-interval=-1 ! "
            f"video/x-{caps_codec},stream-format=byte-stream,alignment=au ! "
            f"appsink name=encoded emit-signals=true max-buffers=2 drop=false sync=false"
        )

    def start(self, on_frame: EncodedCallback) -> None:
        """Verifies GStreamer hardware elements and transitions NVENC pipeline to PLAYING."""
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst  # type: ignore[import-not-found]

        Gst.init(None)
        enc = "nvv4l2h265enc" if self._codec == "hevc" else "nvv4l2h264enc"
        parse = "h265parse" if self._codec == "hevc" else "h264parse"
        for elem in ("appsrc", "queue", "nvvidconv", enc, parse, "appsink"):
            if Gst.ElementFactory.find(elem) is None:
                raise RuntimeError(f"Required GStreamer NVENC element missing: {elem}")

        self._gst = Gst
        self._on_frame = on_frame
        self._closed = False
        self._fault = ""
        self._pending.clear()
        self._last_emitted_id = 0

        pipeline = Gst.parse_launch(self.pipeline_description())
        self._pipeline = pipeline
        self._appsrc = pipeline.get_by_name("raw")
        pipeline.get_by_name("encoded").connect("new-sample", self._handle_output)
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
            raise RuntimeError("Failed to start Thor NVENC GStreamer pipeline")

    def submit(self, image: np.ndarray, metadata: dict[str, Any]) -> None:
        """Pushes one exact-size SBS image into ``appsrc`` preserving ``frame_id`` PTS."""
        if self._closed or self._fault or self._appsrc is None:
            raise RuntimeError(self._fault or "NVENC encoder not started")
        expected_shape = (
            (self._height * 3 // 2, self._width)
            if self._pixel_format == "I420"
            else (self._height, self._width, 3)
        )
        if image.shape != expected_shape or image.dtype != np.uint8:
            raise ValueError(
                f"Expected {self._pixel_format} image {expected_shape} uint8, got {image.shape}"
            )

        # Scale frame_id to whole milliseconds (1_000_000 ns) so Linux V4L2
        # microsecond timeval buffers inside nvv4l2h264enc/h265enc round-trip
        # exact frame_ids without sub-microsecond truncation or reordering.
        pts_unit_ns = 1_000_000
        frame_id = int(metadata["frame_id"])
        raw_bytes = np.ascontiguousarray(image).tobytes()
        buf = self._gst.Buffer.new_allocate(None, len(raw_bytes), None)
        buf.fill(0, raw_bytes)
        buf.pts = frame_id * pts_unit_ns
        buf.duration = int(1_000_000_000 // self._fps)

        with self._lock:
            self._pending[frame_id] = dict(metadata)
            if len(self._pending) > 32:
                oldest = min(self._pending)
                self._pending.pop(oldest, None)

        ret = self._appsrc.emit("push-buffer", buf)
        if ret != self._gst.FlowReturn.OK:
            with self._lock:
                self._pending.pop(frame_id, None)
            self._fault = f"nvenc_push_failed:{ret}"
            raise RuntimeError(self._fault)

    def _handle_output(self, sink: Any) -> Any:
        gst = self._gst
        if self._closed:
            return gst.FlowReturn.FLUSHING
        sample = sink.emit("pull-sample")
        if sample is None:
            return gst.FlowReturn.ERROR
        buf = sample.get_buffer()
        pts_unit_ns = 1_000_000
        frame_id = int(round(int(buf.pts) / pts_unit_ns))
        with self._lock:
            metadata = self._pending.pop(frame_id, None)
            if metadata is None or frame_id <= self._last_emitted_id:
                return gst.FlowReturn.OK
            self._last_emitted_id = frame_id

        ok, mapped = buf.map(gst.MapFlags.READ)
        if not ok:
            self._fault = "nvenc_output_map_failed"
            return gst.FlowReturn.ERROR
        try:
            au = bytes(mapped.data)
            framed = pack_rps2_frame(metadata, au, codec=self._codec)
            if self._on_frame is not None:
                self._on_frame(framed)
            return gst.FlowReturn.OK
        except Exception as exc:
            self._fault = f"nvenc_pack_{type(exc).__name__}: {exc}"
            return gst.FlowReturn.ERROR
        finally:
            buf.unmap(mapped)

    def bus_error(self) -> str:
        if self._fault:
            return self._fault
        if self._gst is None or self._pipeline is None:
            return ""
        mask = self._gst.MessageType.ERROR | self._gst.MessageType.EOS
        if self._pipeline.get_bus().pop_filtered(mask) is not None:
            return "nvenc_pipeline_ended"
        return ""

    def close(self) -> None:
        self._closed = True
        if self._pipeline is not None and self._gst is not None:
            try:
                if self._appsrc is not None:
                    self._appsrc.emit("end-of-stream")
                self._pipeline.set_state(self._gst.State.NULL)
            except Exception:
                pass
        self._pipeline = None
        self._appsrc = None
        with self._lock:
            self._pending.clear()

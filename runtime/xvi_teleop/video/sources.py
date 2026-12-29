"""Real Thor Argus SHM, PC2 V4L2 wrist, and synthetic stereo camera sources."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time
from typing import Any
import uuid

import numpy as np

from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.video.pairer import EyeFrame


class SyntheticStereoSource:
    """Deterministic in-memory stereo frame generator (native I420 or BGR8)."""

    def __init__(
        self,
        *,
        eye_width: int = 640,
        eye_height: int = 480,
        pixel_format: str = "I420",
        skew_ns: int = 500_000,
        time_kind: str = "exposure_monotonic",
        clock: Clock | None = None,
    ) -> None:
        if pixel_format not in ("I420", "BGR"):
            raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
        self._eye_width = int(eye_width)
        self._eye_height = int(eye_height)
        self._pixel_format = pixel_format
        self._skew_ns = int(skew_ns)
        self._time_kind = time_kind
        self._clock: Clock = clock or SystemClock()
        self._epoch = f"synthetic-{uuid.uuid4().hex[:8]}"
        self._seq = 0

    def _make_eye_bytes(self, luma_seed: int) -> bytes:
        if self._pixel_format == "I420":
            y_bytes = self._eye_width * self._eye_height
            uv_bytes = y_bytes // 2
            buf = np.empty(y_bytes + uv_bytes, dtype=np.uint8)
            buf[:y_bytes] = luma_seed & 0xFF
            buf[y_bytes:] = 128
            return buf.tobytes()
        img = np.full((self._eye_height, self._eye_width, 3), luma_seed & 0xFF, dtype=np.uint8)
        return img.tobytes()

    def read_eye_pair(self) -> tuple[EyeFrame, EyeFrame]:
        """Produces one synchronized left/right ``EyeFrame`` pair with real pixel buffers."""
        self._seq += 1
        base_ns = self._clock.monotonic_ns()
        left = EyeFrame(
            side="left",
            sequence=self._seq,
            captured_ns=base_ns - self._skew_ns,
            time_kind=self._time_kind,
            source_epoch=self._epoch,
            payload=self._make_eye_bytes(32 + (self._seq % 180)),
        )
        right = EyeFrame(
            side="right",
            sequence=self._seq,
            captured_ns=base_ns,
            time_kind=self._time_kind,
            source_epoch=self._epoch,
            payload=self._make_eye_bytes(64 + (self._seq % 180)),
        )
        return left, right

    def close(self) -> None:
        return None


class ArgusShmStereoSource:
    """Real Jetson/Thor GStreamer ``shmsrc`` reader for ``/tmp/h2camL`` and ``/tmp/h2camR``.

    Strictly read-only: never spawns or restarts the Argus daemon, sets
    ``socket-path`` via GObject property (never interpolated into a launch
    string), and honestly tags frames with ``time_kind="arrival_monotonic"``
    rather than claiming unverified hardware exposure sync.
    """

    def __init__(
        self,
        *,
        left_shm_path: str | Path = "/tmp/h2camL",
        right_shm_path: str | Path = "/tmp/h2camR",
        eye_width: int = 1280,
        eye_height: int = 960,
        fps: int = 30,
        pixel_format: str = "I420",
        sides: tuple[str, ...] = ("left", "right"),
    ) -> None:
        if pixel_format not in ("I420", "BGR"):
            raise ValueError(f"Unsupported Argus SHM pixel_format: {pixel_format!r}")
        if pixel_format == "I420" and eye_width % 8 != 0:
            raise ValueError("I420 SHM capture requires eye_width divisible by 8")
        if not sides or any(s not in ("left", "right") for s in sides):
            raise ValueError(f"Unsupported Argus SHM sides: {sides!r}")
        self._sides = tuple(dict.fromkeys(sides))
        self._left_path = Path(left_shm_path)
        self._right_path = Path(right_shm_path)
        self._width = int(eye_width)
        self._height = int(eye_height)
        self._fps = int(fps)
        self._pixel_format = pixel_format
        self._epoch = f"argus-shm-{uuid.uuid4().hex[:8]}"
        self._gst: Any = None
        self._pipelines: list[Any] = []
        self._on_frame: Callable[[EyeFrame], None] | None = None
        self._counts = {"left": 0, "right": 0}
        self._closed = False
        self._fault = ""

    def _active_side_paths(self) -> tuple[tuple[str, Path], ...]:
        mapping = {"left": self._left_path, "right": self._right_path}
        return tuple((side, mapping[side]) for side in self._sides)

    def is_available(self) -> bool:
        """Returns ``True`` when all configured Argus shared-memory sockets exist."""
        return all(path.exists() for _, path in self._active_side_paths())

    @property
    def fault(self) -> str:
        return self._fault

    def start(self, on_frame: Callable[[EyeFrame], None]) -> None:
        """Starts non-blocking GStreamer ``shmsrc`` pipelines for both eyes."""
        if not self.is_available():
            raise FileNotFoundError(
                f"Argus SHM sockets missing: {self._left_path}, {self._right_path}"
            )
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst  # type: ignore[import-not-found]

        Gst.init(None)
        self._gst = Gst
        self._on_frame = on_frame
        self._closed = False
        self._fault = ""

        conversion = (
            "videoconvert ! video/x-raw,format=BGR ! " if self._pixel_format == "BGR" else ""
        )
        launch = (
            "shmsrc name=shared is-live=true do-timestamp=true ! "
            f"video/x-raw,format=I420,width={self._width},height={self._height},"
            f"framerate={self._fps}/1 ! {conversion}"
            "appsink name=eye emit-signals=true max-buffers=1 drop=true sync=false"
        )
        try:
            for side, sock_path in self._active_side_paths():
                pipeline = Gst.parse_launch(launch)
                pipeline.get_by_name("shared").set_property("socket-path", str(sock_path))
                pipeline.get_by_name("eye").connect("new-sample", self._handle_sample, side)
                self._pipelines.append(pipeline)
                if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                    raise RuntimeError(f"Failed to start Argus shmsrc pipeline for {side}")
        except Exception:
            self.close()
            raise

    def _handle_sample(self, sink: Any, side: str) -> Any:
        gst = self._gst
        if self._closed:
            return gst.FlowReturn.FLUSHING
        sample = sink.emit("pull-sample")
        if sample is None:
            return gst.FlowReturn.ERROR
        buf = sample.get_buffer()
        ok, mapped = buf.map(gst.MapFlags.READ)
        if not ok:
            self._fault = "argus_buffer_map_failed"
            return gst.FlowReturn.ERROR
        try:
            if self._pixel_format == "I420":
                expected = self._width * self._height * 3 // 2
                if len(mapped.data) != expected:
                    raise ValueError(f"I420 frame size mismatch: {len(mapped.data)} != {expected}")
                payload = bytes(mapped.data)
            else:
                stride = (self._width * 3 + 3) & ~3
                if len(mapped.data) != stride * self._height:
                    raise ValueError("BGR stride/size mismatch")
                arr = np.frombuffer(mapped.data, dtype=np.uint8).reshape(self._height, stride)
                payload = np.ascontiguousarray(arr[:, : self._width * 3]).tobytes()
            self._counts[side] += 1
            frame = EyeFrame(
                side=side,
                sequence=self._counts[side],
                captured_ns=time.monotonic_ns(),
                time_kind="arrival_monotonic",
                source_epoch=self._epoch,
                payload=payload,
            )
            if self._on_frame is not None:
                self._on_frame(frame)
            return gst.FlowReturn.OK
        except Exception as exc:
            self._fault = f"argus_sample_{type(exc).__name__}: {exc}"
            return gst.FlowReturn.ERROR
        finally:
            buf.unmap(mapped)

    def bus_error(self) -> str:
        """Checks GStreamer pipeline buses for ``ERROR`` or ``EOS``."""
        if self._fault:
            return self._fault
        if self._gst is None:
            return ""
        mask = self._gst.MessageType.ERROR | self._gst.MessageType.EOS
        for pipeline in self._pipelines:
            msg = pipeline.get_bus().pop_filtered(mask)
            if msg is not None:
                return "argus_shm_bus_ended"
        return ""

    def close(self) -> None:
        self._closed = True
        if self._gst is not None:
            for pipeline in self._pipelines:
                try:
                    pipeline.set_state(self._gst.State.NULL)
                except Exception:
                    pass
        self._pipelines.clear()


class V4L2WristCameraSource:
    """Lazy OpenCV/V4L2 wrist camera reader keyed by stable ``/dev/v4l/by-path``."""

    def __init__(
        self,
        *,
        device_path: str,
        width: int = 640,
        height: int = 480,
        fps: int = 15,
    ) -> None:
        self._device_path = str(device_path)
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)
        self._cap: Any = None

    def open(self) -> bool:
        """Attempts to open the V4L2 camera lazily; returns ``False`` if unavailable."""
        if not self._device_path or not Path(self._device_path).exists():
            return False
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            return False
        cap = cv2.VideoCapture(self._device_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._fps)
        self._cap = cap
        return True

    def read_jpeg(self, *, quality: int = 80) -> bytes | None:
        """Captures one wrist frame as JPEG bytes for Workbench preview, or ``None``."""
        if self._cap is None:
            return None
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return bytes(buf.tobytes()) if ok else None

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

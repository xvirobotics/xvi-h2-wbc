#!/usr/bin/env python3
"""Jetson Thor read-only Argus SHM -> HTTP JPEG preview bridge (/head_left.jpg, /head_right.jpg, /status).

Ultra-low-CPU design (<5% CPU):
- Subsamples native I420 4x directly in NumPy (2560x1984 -> 640x496 in <0.5 ms) before
  YUV->BGR and JPEG encoding at 2 Hz, capped to 1 OpenCV thread.
"""

from pathlib import Path
import signal
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))

import cv2
import gi
import numpy as np

cv2.setNumThreads(1)
gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

Gst.init(None)

from xvi_teleop.workbench.media import ThorArgusJpegServer, validate_jpeg  # noqa: E402


class FixedEyeReader:
    def __init__(
        self,
        side: str,
        sock: str,
        w: int = 2560,
        h: int = 1984,
        fps: int = 30,
        preview_hz: float = 2.0,
    ):
        self.side, self.sock, self.w, self.h, self.fps = side, sock, w, h, fps
        self._min_period = 1.0 / max(0.5, preview_hz)
        self._lock = threading.Lock()
        self._frame = b""
        self._ts = 0.0
        self._rx = 0
        self._err = ""
        self._stop = threading.Event()
        self._t = None

    def start(self) -> None:
        self._t = threading.Thread(target=self._run, name=f"argus-jpg-{self.side}", daemon=True)
        self._t.start()

    def _run(self) -> None:
        launch = (
            f"shmsrc name=shared is-live=true do-timestamp=true ! "
            f"video/x-raw,format=I420,width={self.w},height={self.h},framerate={self.fps}/1 ! "
            f"appsink name=raw max-buffers=1 drop=true sync=false"
        )
        expected_bytes = self.w * self.h * 3 // 2
        y_len = self.w * self.h
        uv_len = y_len // 4
        sw, sh = self.w // 4, self.h // 4  # 640 x 496
        last_encode = 0.0
        while not self._stop.is_set():
            pipe = None
            try:
                pipe = Gst.parse_launch(launch)
                pipe.get_by_name("shared").set_property("socket-path", self.sock)
                sink = pipe.get_by_name("raw")
                if pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                    raise RuntimeError(f"failed start {self.sock}")
                idle_polls = 0
                while not self._stop.is_set():
                    sample = sink.emit("try-pull-sample", 200_000_000)
                    if sample is None:
                        idle_polls += 1
                        if idle_polls >= 10:
                            raise RuntimeError(f"stalled on {self.sock}, reconnecting")
                        continue
                    idle_polls = 0
                    now = time.monotonic()
                    if (now - last_encode) < self._min_period:
                        continue
                    buf = sample.get_buffer()
                    ok, m = buf.map(Gst.MapFlags.READ)
                    if not ok:
                        continue
                    try:
                        if len(m.data) != expected_bytes:
                            continue
                        flat = np.frombuffer(m.data, dtype=np.uint8)
                        y_small = flat[:y_len].reshape(self.h, self.w)[::4, ::4]
                        u_small = flat[y_len : y_len + uv_len].reshape(self.h // 2, self.w // 2)[
                            ::4, ::4
                        ]
                        v_small = flat[y_len + uv_len :].reshape(self.h // 2, self.w // 2)[::4, ::4]
                        i420_small = np.empty((sh * 3 // 2, sw), dtype=np.uint8)
                        i420_small[:sh, :] = y_small
                        i420_small[sh : sh + sh // 4, :] = u_small.reshape(sh // 4, sw)
                        i420_small[sh + sh // 4 :, :] = v_small.reshape(sh // 4, sw)
                        bgr = cv2.cvtColor(i420_small, cv2.COLOR_YUV2BGR_I420)
                    finally:
                        buf.unmap(m)
                    ok_jpg, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                    if not ok_jpg:
                        continue
                    raw = enc.tobytes()
                    validate_jpeg(raw)
                    last_encode = now
                    with self._lock:
                        self._frame = raw
                        self._ts = now
                        self._rx += 1
                        self._err = ""
            except Exception as exc:
                with self._lock:
                    self._err = str(exc)[:160]
            finally:
                if pipe is not None:
                    pipe.set_state(Gst.State.NULL)
            self._stop.wait(0.8)

    def get_jpeg(self):
        with self._lock:
            return self._frame if self._frame and (time.monotonic() - self._ts) < 5.0 else None

    def status(self):
        with self._lock:
            age = round(time.monotonic() - self._ts, 3) if self._ts else None
            return {
                "live": age is not None and age < 5.0 and bool(self._frame),
                "age_s": age,
                "frames_received": self._rx,
                "error": self._err,
            }

    def close(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=2.0)


left = FixedEyeReader("left", "/tmp/h2camL")
right = FixedEyeReader("right", "/tmp/h2camR")
srv = ThorArgusJpegServer(
    bind_host="127.0.0.1",
    port=26881,
    allow_subnets=("127.0.0.0/8",),
    frame_provider=lambda slot: left.get_jpeg() if slot == "head_left" else right.get_jpeg(),
)
srv._readers = {"head_left": left, "head_right": right}
srv.start()
print(
    "Ultra-low-CPU Thor Argus JPEG bridge (2Hz 4x I420 subsample) listening on http://127.0.0.1:26881",
    flush=True,
)
stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: stop.set())
signal.signal(signal.SIGINT, lambda *_: stop.set())
while not stop.is_set():
    stop.wait(0.5)
srv.close()

"""Compact recording of the rectified (and colour-corrected) holographic picture.

Records the picture that is about to be encoded for the headset, through a second hardware
HEVC session. By default one eye only, 6 Mbps at full size: about 45 MB per minute, 1 GB per
20 minutes. Unlike the live link it may predict between frames, so it needs far fewer bits:
measured on real footage, 6 Mbps for one eye is as good as about 40 Mbps on the live link.

Isolation rules:
- ``offer()`` is called by the live encode worker and never blocks, copies or raises.
  If the recorder cannot keep up it drops recording frames, never live ones.
- Any recorder fault ends the recording only; live video, neck and hands are unaffected.
- ``request_stop()`` never blocks. The runtime disables the hands first and only then
  waits for the file in ``join()``.

Control is a local request file (see ``scripts/holo_rec.sh``), no network surface:
the file exists -> record; the file is removed -> finish the MP4. The MP4 is fragmented
once per second, so a crash or power loss loses about the last second, not the file.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Protocol

import numpy as np

REQUEST_NAME = "holo_record.request"
STATUS_NAME = "holo_record.status.json"
MAX_QUEUED_FRAMES = 6
MIN_FREE_BYTES = 20 * 1024**3
DEFAULT_BITRATE = 6_000_000  # one 2560x1984 eye; scaled with the picture size
REFERENCE_PIXELS = 2560 * 1984
GOP_SECONDS = 2
SINK_STALL_S = 3.0
FINISH_TIMEOUT_S = 6.0


class RecordingSink(Protocol):
    """Destination of one recording; every method runs on the recorder thread."""

    def write(self, image: np.ndarray, pts_ns: int) -> None: ...

    def finish(self) -> None: ...


def default_bitrate(width: int, height: int) -> int:
    return max(DEFAULT_BITRATE // 2, DEFAULT_BITRATE * width * height // REFERENCE_PIXELS)


def crop_eye(image: np.ndarray, eye: str) -> np.ndarray:
    """One eye of a side-by-side I420 picture, as a new contiguous I420 picture."""
    rows, double = image.shape
    height, width = rows * 2 // 3, double // 2
    flat = image.reshape(-1)
    first = 0 if eye == "left" else 1
    out = np.empty(width * height * 3 // 2, np.uint8)
    src = dst = 0
    for scale in (1, 2, 2):
        w, h = width // scale, height // scale
        plane = flat[src : src + 2 * w * h].reshape(h, 2 * w)
        out[dst : dst + w * h].reshape(h, w)[:] = plane[:, first * w : (first + 1) * w]
        src, dst = src + 2 * w * h, dst + w * h
    return out.reshape(height * 3 // 2, width)


class GstHevcMp4Sink:
    """I420 frames -> ``nvv4l2h265enc`` (2 s GOP) -> fragmented MP4."""

    def __init__(self, path: Path, *, width: int, height: int, fps: int, bitrate: int) -> None:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst  # type: ignore[import-not-found]

        Gst.init(None)
        self._gst = Gst
        self._duration = 1_000_000_000 // fps
        self._pipeline = Gst.parse_launch(self.describe(width, height, fps, bitrate))
        self._pipeline.get_by_name("out").set_property("location", str(path))
        self._src = self._pipeline.get_by_name("raw")
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self._pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("recording pipeline failed to start")

    @staticmethod
    def describe(width: int, height: int, fps: int, bitrate: int) -> str:
        return (
            "appsrc name=raw is-live=true format=time block=false max-buffers=0 max-bytes=0 "
            f'caps="video/x-raw,format=I420,width={width},height={height},framerate={fps}/1" ! '
            "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! "
            f"nvv4l2h265enc control-rate=0 bitrate={bitrate} peak-bitrate={bitrate * 2} "
            f"iframeinterval={GOP_SECONDS * fps} idrinterval={GOP_SECONDS * fps} "
            "num-B-Frames=0 insert-sps-pps=true ! "
            "h265parse ! video/x-h265,stream-format=hvc1,alignment=au ! "
            "mp4mux fragment-duration=1000 ! filesink name=out sync=false"
        )

    def _raise_bus_error(self) -> None:
        msg = self._pipeline.get_bus().pop_filtered(self._gst.MessageType.ERROR)
        if msg is not None:
            raise RuntimeError(f"recording pipeline: {msg.parse_error()[0]}")

    def write(self, image: np.ndarray, pts_ns: int) -> None:
        self._raise_bus_error()
        deadline = time.monotonic() + SINK_STALL_S
        while self._src.get_property("current-level-buffers") >= 3:
            if time.monotonic() > deadline:
                raise RuntimeError(f"recording encoder stalled for {SINK_STALL_S:.0f} s")
            time.sleep(0.002)
        raw = image.tobytes()
        buf = self._gst.Buffer.new_allocate(None, len(raw), None)
        buf.fill(0, raw)
        buf.pts = pts_ns
        buf.duration = self._duration
        ret = self._src.emit("push-buffer", buf)
        if ret != self._gst.FlowReturn.OK:
            self._raise_bus_error()
            raise RuntimeError(f"recording push failed: {ret}")

    def finish(self) -> None:
        gst = self._gst
        try:
            self._src.emit("end-of-stream")
            msg = self._pipeline.get_bus().timed_pop_filtered(
                int(FINISH_TIMEOUT_S * gst.SECOND), gst.MessageType.EOS | gst.MessageType.ERROR
            )
            if msg is None:
                raise RuntimeError("recording did not finish cleanly (EOS timeout)")
            if msg.type == gst.MessageType.ERROR:
                raise RuntimeError(f"recording pipeline: {msg.parse_error()[0]}")
        finally:
            self._pipeline.set_state(gst.State.NULL)


class HolographicRecorder:
    """Owns the request file, the recorder thread and at most one open recording."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        fps: int,
        state_dir: Path,
        out_dir: Path,
        bitrate: int = DEFAULT_BITRATE,
        min_free_bytes: int = MIN_FREE_BYTES,
        sink_factory: Callable[[Path], RecordingSink] | None = None,
        eye: str = "both",
    ) -> None:
        """``width`` is the side-by-side width; ``eye`` left / right keeps only that half."""
        if eye not in ("left", "right", "both"):
            raise ValueError(f"recorded eye must be left, right or both, got {eye!r}")
        self._shape = (height * 3 // 2, width)
        self._eye = eye
        out_width = width if eye == "both" else width // 2
        self._state_dir = Path(state_dir)
        self._out_dir = Path(out_dir)
        self._bitrate = bitrate
        self._min_free = min_free_bytes
        self._sink_factory = sink_factory or (
            lambda path: GstHevcMp4Sink(
                path, width=out_width, height=height, fps=fps, bitrate=bitrate
            )
        )
        self._request = self._state_dir / REQUEST_NAME
        self._status_path = self._state_dir / STATUS_NAME
        self._cond = threading.Condition()
        self._queue: deque[tuple[np.ndarray, int]] = deque()
        self._active = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._info: dict[str, Any] = {"state": "idle"}
        self._dropped = 0

    @classmethod
    def from_env(cls, *, width: int, height: int, fps: int, state_dir: Path) -> HolographicRecorder:
        out_dir = os.environ.get("XVI_HOLO_REC_DIR", "").strip() or "~/holo_recordings"
        eye = os.environ.get("XVI_HOLO_REC_EYES", "").strip().lower() or "left"
        pixels_wide = width if eye == "both" else width // 2
        mbps = float(
            os.environ.get("XVI_HOLO_REC_MBPS", "").strip()
            or default_bitrate(pixels_wide, height) / 1e6
        )
        if not 1 <= mbps <= 200:
            raise ValueError("XVI_HOLO_REC_MBPS must be within [1, 200]")
        return cls(
            width=width,
            height=height,
            fps=fps,
            state_dir=state_dir,
            out_dir=Path(out_dir).expanduser(),
            bitrate=int(mbps * 1e6),
            eye=eye,
        )

    # -- called by the live video worker -------------------------------------------------
    @property
    def active(self) -> bool:
        """True while recording frames are wanted (lets video run without a headset)."""
        return self._active

    def offer(self, image: np.ndarray, captured_ns: int) -> None:
        """Hands over one freshly built frame by reference; the caller must not reuse it."""
        if not self._active:
            return
        with self._cond:
            if len(self._queue) >= MAX_QUEUED_FRAMES:
                self._dropped += 1
                return
            self._queue.append((image, captured_ns))
            self._cond.notify()

    # -- lifecycle -----------------------------------------------------------------------
    def start(self) -> None:
        try:
            self._state_dir.mkdir(parents=True, exist_ok=True)
            self._request.unlink(missing_ok=True)  # a leftover request must not start a recording
        except OSError as exc:
            print(f"[holo-rec] disabled: {exc}", flush=True)
            return
        self._publish(state="idle")
        self._thread = threading.Thread(target=self._run, name="xvi-holo-rec", daemon=True)
        self._thread.start()

    def request_stop(self) -> None:
        self._active = False
        self._stop.set()

    def join(self, timeout: float = FINISH_TIMEOUT_S + 2.0) -> bool:
        if self._thread is not None:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    # -- recorder thread -----------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            if self._request.exists():
                try:
                    self._record_one()
                except Exception as exc:
                    self._active = False
                    print(f"[holo-rec] FAILED: {type(exc).__name__}: {exc}", flush=True)
                    self._publish(state="failed", error=f"{type(exc).__name__}: {exc}")
                # One request makes one file: wait for it to be withdrawn.
                while self._request.exists() and not self._stop.wait(0.2):
                    pass
            else:
                self._stop.wait(0.2)

    def _check_disk(self) -> None:
        free = shutil.disk_usage(self._out_dir).free
        if free < self._min_free:
            raise RuntimeError(f"only {free / 1e9:.0f} GB free in {self._out_dir}")

    def _record_one(self) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._check_disk()
        with self._cond:
            self._queue.clear()
            self._dropped = 0
        self._publish(state="waiting_for_video", file="", frames=0, dropped=0, error="")
        self._active = True
        sink: RecordingSink | None = None
        path = Path()
        first_ns = last_pts = frames = 0
        next_check = time.monotonic() + 1.0
        try:
            while True:
                wanted = self._request.exists() and not self._stop.is_set()
                if not wanted:
                    self._active = False
                with self._cond:
                    if not self._queue and wanted:
                        self._cond.wait(timeout=0.1)
                    item = self._queue.popleft() if self._queue else None
                if item is None:
                    if not wanted:
                        break
                    continue
                image, captured_ns = item
                if image.shape != self._shape or image.dtype != np.uint8:
                    raise ValueError(f"expected I420 {self._shape}, got {image.shape}")
                if sink is None:
                    path = self._out_dir / time.strftime("holo_%Y%m%dT%H%M%SZ.mp4", time.gmtime())
                    sink = self._sink_factory(path)
                    first_ns = captured_ns
                    print(f"[holo-rec] RECORDING {path}", flush=True)
                # Real capture times keep playback speed right when a frame is missing.
                pts = captured_ns - first_ns
                if frames and pts <= last_pts:
                    self._dropped += 1
                    continue
                sink.write(image if self._eye == "both" else crop_eye(image, self._eye), pts)
                last_pts = pts
                frames += 1
                if time.monotonic() >= next_check or frames == 1:
                    next_check = time.monotonic() + 1.0
                    self._check_disk()
                    self._publish_progress("recording", path, frames, last_pts)
        finally:
            self._active = False
            with self._cond:
                self._queue.clear()
            if sink is not None:
                sink.finish()
        if sink is None:
            self._publish(state="failed", error="no video frames arrived while recording")
            return
        self._publish_progress("done", path, frames, last_pts)
        print(
            f"[holo-rec] DONE {path} {last_pts / 1e9:.1f}s frames={frames} dropped={self._dropped}",
            flush=True,
        )

    def _publish_progress(self, state: str, path: Path, frames: int, last_pts: int) -> None:
        self._publish(
            state=state,
            file=str(path),
            frames=frames,
            dropped=self._dropped,
            seconds=round(last_pts / 1e9, 1),
            bytes=path.stat().st_size if path.exists() else 0,
            mbps=self._bitrate / 1e6,
            error="",
        )

    def _publish(self, **fields: Any) -> None:
        self._info.update(fields)
        self._info["pid"] = os.getpid()
        tmp = self._status_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self._info), encoding="utf-8")
            tmp.replace(self._status_path)
        except OSError as exc:
            print(f"[holo-rec] status write failed: {exc}", flush=True)

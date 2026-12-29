"""Bounded supplemental reference capture. Not part of inference or control.

Each record: uint32 LE payload length, uint32 CRC32, UTF-8 JSON payload.
Arrays carry dtype/shape/base64 bytes; wire messages are saved byte-exact.
"""

import atexit
import base64
import json
import os
from pathlib import Path
import queue
import struct
import threading
import time
import zlib

DEFAULT_CAP_BYTES = 4 * 1024 * 1024 * 1024
MIN_CAP_BYTES = 16 * 1024 * 1024


class Capture:
    """Non-blocking chunked binary writer with a hard disk-usage cap."""

    def __init__(self, root, cap=None, chunk=64 * 1024 * 1024, slots=256):
        if cap is None:
            env_cap = os.environ.get("H2WBC_REFERENCE_CAPTURE_CAP_BYTES", "").strip()
            cap = (
                int(env_cap)
                if env_cap.isdigit() and int(env_cap) >= MIN_CAP_BYTES
                else DEFAULT_CAP_BYTES
            )
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.cap = cap
        self.chunk = chunk
        self.q = queue.Queue(maxsize=slots)
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.disabled = False
        self.attempts = 0
        self.dropped = 0
        self.written = 0
        self.bytes = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def owned(x):
        if hasattr(x, "dtype") and hasattr(x, "shape"):
            return {
                "__array__": True,
                "dtype": x.dtype.str,
                "shape": list(x.shape),
                "data": x.tobytes(),
            }
        if isinstance(x, dict):
            return {k: Capture.owned(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [Capture.owned(v) for v in x]
        if hasattr(x, "item"):
            return x.item()
        if isinstance(x, (bytes, str, int, float, bool)) or x is None:
            return x
        raise TypeError(type(x).__name__)

    def put(self, event, data):
        if not self.lock.acquire(False):
            self.dropped += 1
            return
        try:
            seq = self.attempts
            self.attempts += 1
            if self.disabled or self.done.is_set():
                self.dropped += 1
                return
            row = {
                "sequence": seq,
                "event": event,
                "monotonic_ns": time.monotonic_ns(),
                "realtime_ns": time.time_ns(),
                "data": self.owned(data),
            }
            try:
                self.q.put_nowait(row)
            except queue.Full:
                self.dropped += 1
        except Exception as e:
            self.dropped += 1
            self.error = "producer: " + repr(e)
        finally:
            self.lock.release()

    @staticmethod
    def encode(x):
        if isinstance(x, bytes):
            return {"__bytes_b64__": base64.b64encode(x).decode("ascii")}
        raise TypeError(type(x).__name__)

    def status(self, clean=False):
        p = self.root / "STATUS.tmp"
        p.write_text(
            json.dumps(
                dict(
                    schema="xvi-h2-wbc-reference-capture/v1",
                    attempts=self.attempts,
                    dropped=self.dropped,
                    written=self.written,
                    bytes=self.bytes,
                    cap_bytes=self.cap,
                    disabled=self.disabled,
                    error=self.error,
                    clean_close=clean,
                )
            )
        )
        p.replace(self.root / "STATUS.json")

    def _run(self):
        f = None
        part = 0
        size = 0
        last = time.monotonic()
        try:
            self.status()
            while not self.done.is_set() or not self.q.empty():
                try:
                    row = self.q.get(timeout=0.1)
                except queue.Empty:
                    row = None
                if row is not None:
                    raw = json.dumps(
                        row, default=self.encode, separators=(",", ":"), allow_nan=False
                    ).encode()
                    b = struct.pack("<II", len(raw), zlib.crc32(raw)) + raw
                    if self.disabled or self.bytes + len(b) > self.cap:
                        self.disabled = True
                        self.dropped += 1
                    else:
                        if f is None or size + len(b) > self.chunk:
                            if f:
                                f.close()
                            f = (self.root / ("reference-%04d.bin" % part)).open("xb")
                            part += 1
                            size = 0
                        f.write(b)
                        self.bytes += len(b)
                        size += len(b)
                        self.written += 1
                if time.monotonic() - last >= 1:
                    if f:
                        f.flush()
                    self.status()
                    last = time.monotonic()
            if f:
                f.flush()
            self.status(True)
        except Exception as e:
            self.error = "writer: " + repr(e)
            self.disabled = True
            print("[CAPTURE] Supplemental capture stopped: " + self.error, flush=True)
            try:
                self.status()
            except Exception:
                pass
        finally:
            if f:
                f.close()

    def close(self):
        self.done.set()
        self.thread.join(timeout=3)


_recorder = None
_init_failed = False
_init_lock = threading.Lock()


def capture(event, **data):
    global _recorder, _init_failed
    root = os.environ.get("H2WBC_REFERENCE_CAPTURE_DIR")
    if not root or _init_failed:
        return
    try:
        if _recorder is None:
            if not _init_lock.acquire(False):
                return
            try:
                if _recorder is None:
                    _recorder = Capture(root)
                    atexit.register(_recorder.close)
            finally:
                _init_lock.release()
        _recorder.put(event, data)
    except Exception as e:
        _init_failed = True
        print("[CAPTURE] disabled: " + repr(e), flush=True)


def close_capture():
    if _recorder is not None:
        _recorder.close()

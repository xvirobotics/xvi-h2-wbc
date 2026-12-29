"""Auto-recovering stereo capture -> optics -> NVENC -> RPS2 server runtime."""

from __future__ import annotations

from collections import Counter
import os
import threading
from typing import Any

from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.core.config import VideoConfig
from xvi_teleop.core.telemetry import HolographicTelemetry
from xvi_teleop.video.encoders import MockIdrEncoder, NvencGStreamerEncoder, StereoEncoder
from xvi_teleop.video.grade import LiveGrade
from xvi_teleop.video.optics import StereoOpticsProcessor
from xvi_teleop.video.pairer import (
    EyeFrame,
    StereoPair,
    StereoPairer,
    build_capture_metadata,
)
from xvi_teleop.video.protocol import EncodedStereoFrame
from xvi_teleop.video.recorder import HolographicRecorder
from xvi_teleop.video.server import StereoVideoServer
from xvi_teleop.video.sources import ArgusShmStereoSource, SyntheticStereoSource

GRADE_MAX_PIXELS_CPU = 2560 * 1984  # one full-size eye


class StereoVideoRuntime:
    """Drives the end-to-end binocular stereo pipeline with bounded fault recovery.

    Pipeline:
    ``ArgusShmStereoSource`` (or ``SyntheticStereoSource``)
      -> ``StereoPairer`` (skew/age/epoch guard)
      -> single-slot latest-pair worker (supersedes stale pairs, never queues)
      -> ``StereoOpticsProcessor`` (native I420 SBS / calibrated remap)
      -> ``NvencGStreamerEncoder`` (or ``MockIdrEncoder``)
      -> ``StereoVideoServer.publish_frame()`` (``RPS2`` TCP streaming).
    """

    def __init__(
        self,
        config: VideoConfig,
        *,
        server: StereoVideoServer | None = None,
        optics: StereoOpticsProcessor | None = None,
        encoder_factory: Any | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._config = config
        self._recorder: HolographicRecorder | None = None
        self._clock: Clock = clock or SystemClock()
        self._server = server or StereoVideoServer(config, clock=self._clock)
        self._owns_server = server is None

        if optics is not None:
            self._optics = optics
        elif config.calibration_profile:
            out_ovr = (
                (config.output_eye_width, config.output_eye_height)
                if (config.output_eye_width > 0 and config.output_eye_height > 0)
                else None
            )
            self._optics = StereoOpticsProcessor.from_calibration_profile(
                config.calibration_profile,
                remap_threads=config.remap_threads,
                output_size_override=out_ovr,
                mono_eye=config.mono_eye,
            )
            self._accelerate_and_grade()
        else:
            self._optics = StereoOpticsProcessor.uncalibrated_passthrough(
                eye_width=config.eye_width,
                eye_height=config.eye_height,
                horizontal_fov_deg=config.horizontal_fov_deg,
                calibration_id=config.calibration_id,
                mono_eye=config.mono_eye,
            )

        self._encoder_factory = encoder_factory or self._default_encoder_factory
        self._pairer = StereoPairer(
            max_skew_ns=config.max_skew_ns,
            max_age_ns=config.max_age_ns,
            allow_unverified_timing=not config.exposure_sync_verified,
        )
        self._condition = threading.Condition()
        self._pending_pair: StereoPair | None = None
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._synthetic_thread: threading.Thread | None = None
        self._source: ArgusShmStereoSource | SyntheticStereoSource | None = None
        self._encoder: StereoEncoder | None = None

        self._frame_seq = 0
        self._state = "stopped"
        self._last_error = ""
        self._last_output_ns = 0
        self._started_ns = 0
        self._was_idle = False
        self._next_retry_ns = 0
        self._retry_backoff_s = 1
        self.counts: Counter[str] = Counter()

    def _accelerate_and_grade(self) -> None:
        """GPU processing and live colour correction, real cameras only.

        ``XVI_HOLO_GPU=0`` in host.env keeps everything on the CPU. Without the GPU a full-size
        stereo picture is too slow to also correct its colours at 30 fps, so it keeps the original ones.
        """
        config = self._config
        if config.source_kind != "argus_shm" or config.pixel_format != "I420":
            return
        gpu = os.environ.get("XVI_HOLO_GPU", "").strip() != "0" and self._optics.enable_gpu()
        width, height = self._optics.output_size
        if not gpu and width * height * (1 if config.mono_eye else 2) > GRADE_MAX_PIXELS_CPU:
            print("[holo-grade] off: full-size stereo needs the GPU", flush=True)
            return
        self._optics.attach_grade(LiveGrade.from_env(fps=config.fps))

    @property
    def output_size(self) -> tuple[int, int]:
        """Side-by-side (width, height) of the rectified picture."""
        return 2 * self._optics.output_size[0], self._optics.output_size[1]

    def attach_recorder(self, recorder: HolographicRecorder) -> None:
        """Attaches the optional recorder; call before ``start()``."""
        self._recorder = recorder

    @property
    def server(self) -> StereoVideoServer:
        return self._server

    @property
    def state(self) -> str:
        return self._state

    def _default_encoder_factory(self) -> StereoEncoder:
        if self._config.source_kind == "synthetic":
            return MockIdrEncoder(codec=self._config.codec)
        return NvencGStreamerEncoder(
            width=2 * self._optics.output_size[0],
            height=self._optics.output_size[1],
            fps=self._config.fps,
            bitrate=self._config.bitrate,
            codec=self._config.codec,
            pixel_format=self._config.pixel_format,
        )

    def start(self) -> None:
        """Starts the ``MechaPico`` TCP control server and capture/encode session."""
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()
        if self._owns_server:
            self._server.start()
        if self._recorder is not None:
            self._recorder.start()
        self._worker = threading.Thread(
            target=self._encode_worker_loop, name="xvi-stereo-encode", daemon=True
        )
        self._worker.start()
        self._start_session()

    def _start_session(self) -> None:
        self._stop_session()
        self._pairer = StereoPairer(
            max_skew_ns=self._config.max_skew_ns,
            max_age_ns=self._config.max_age_ns,
            allow_unverified_timing=not self._config.exposure_sync_verified,
        )
        self._started_ns = self._clock.monotonic_ns()
        self._last_output_ns = 0
        try:
            encoder = self._encoder_factory()
            encoder.start(self._on_encoded_frame)
            self._encoder = encoder

            if self._config.source_kind == "argus_shm":
                active_sides = (
                    (self._config.mono_eye,) if self._config.mono_eye else ("left", "right")
                )
                src = ArgusShmStereoSource(
                    left_shm_path=self._config.left_shm_path,
                    right_shm_path=self._config.right_shm_path,
                    eye_width=self._config.eye_width,
                    eye_height=self._config.eye_height,
                    fps=self._config.fps,
                    pixel_format=self._config.pixel_format,
                    sides=active_sides,
                )
                src.start(self._on_eye_frame)
                self._source = src
            else:
                syn = SyntheticStereoSource(
                    eye_width=self._config.eye_width,
                    eye_height=self._config.eye_height,
                    pixel_format=self._config.pixel_format,
                    time_kind=(
                        "exposure_monotonic"
                        if self._config.exposure_sync_verified
                        else "arrival_monotonic"
                    ),
                    clock=self._clock,
                )
                self._source = syn
                self._synthetic_thread = threading.Thread(
                    target=self._synthetic_loop,
                    args=(syn,),
                    name="xvi-stereo-syn",
                    daemon=True,
                )
                self._synthetic_thread.start()

            self._state = "starting"
            self._last_error = ""
            self.counts["sessions_started"] += 1
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._stop_session()
            self._state = "waiting_for_camera"
            self._next_retry_ns = self._clock.monotonic_ns() + self._retry_backoff_s * 1_000_000_000
            self._retry_backoff_s = min(5, self._retry_backoff_s * 2)
            self.counts["start_failures"] += 1

    def _synthetic_loop(self, source: SyntheticStereoSource) -> None:
        period = 1.0 / self._config.fps
        while not self._stop.is_set() and self._source is source:
            left, right = source.read_eye_pair()
            self._on_eye_frame(left)
            self._on_eye_frame(right)
            self._stop.wait(period)

    def _on_eye_frame(self, frame: EyeFrame) -> None:
        if self._stop.is_set():
            return
        if self._config.mono_eye:
            if frame.side != self._config.mono_eye:
                return
            other_side = "right" if frame.side == "left" else "left"
            other = EyeFrame(
                side=other_side,
                sequence=frame.sequence,
                captured_ns=frame.captured_ns,
                time_kind=frame.time_kind,
                source_epoch=frame.source_epoch,
                payload=frame.payload,
            )
            pair = (
                StereoPair(left=frame, right=other)
                if frame.side == "left"
                else StereoPair(left=other, right=frame)
            )
        else:
            pair = self._pairer.offer(frame, now_ns=self._clock.monotonic_ns())
            if pair is None:
                return
        with self._condition:
            if self._pending_pair is not None:
                self.counts["pairs_superseded"] += 1
            self._pending_pair = pair
            self._condition.notify()

    def _encode_worker_loop(self) -> None:
        while not self._stop.is_set():
            with self._condition:
                while not self._stop.is_set() and self._pending_pair is None:
                    self._condition.wait(timeout=0.1)
                pair, self._pending_pair = self._pending_pair, None
            if pair is None or self._stop.is_set():
                continue
            encoder = self._encoder
            if encoder is None:
                continue
            live = not self._config.encode_only_when_connected or self._server.has_active_video()
            recorder = self._recorder
            recording = recorder is not None and recorder.active
            if not live:
                self._state = "idle_standby"
                self._was_idle = True
                self.counts["pairs_skipped_idle"] += 1
                if not recording:
                    continue
            elif self._was_idle:
                self._started_ns = self._clock.monotonic_ns()
                self._was_idle = False
            try:
                if self._config.pixel_format == "I420":
                    sbs = self._optics.process_pair_i420(pair)
                else:
                    sbs = self._optics.process_pair_bgr(pair)
                if recording:
                    recorder.offer(sbs, pair.captured_ns)
                if not live:
                    continue
                self._frame_seq += 1
                meta = build_capture_metadata(
                    pair,
                    frame_id=self._frame_seq,
                    eye_width=self._optics.output_size[0],
                    eye_height=self._optics.output_size[1],
                    horizontal_fov_deg=self._optics.horizontal_fov_deg,
                    calibration_id=self._optics.calibration_id,
                    calibration_verified=self._optics.calibration_verified,
                    exposure_sync_verified=self._config.exposure_sync_verified,
                    raw_stereo=self._config.raw_preview,
                )
                encoder.submit(sbs, meta)
            except Exception as exc:
                self._last_error = f"encode_{type(exc).__name__}: {exc}"
                self.counts["encode_errors"] += 1

    def _on_encoded_frame(self, frame: EncodedStereoFrame) -> None:
        self._last_output_ns = self._clock.monotonic_ns()
        self._state = "streaming"
        self._retry_backoff_s = 1
        self._server.publish_frame(frame)
        self.counts["frames_encoded"] += 1

    def check_health_and_recover(self) -> None:
        """Monitors source/encoder buses and stalls, recovering with bounded backoff."""
        if self._stop.is_set():
            return
        now_ns = self._clock.monotonic_ns()
        fault = ""
        if isinstance(self._source, ArgusShmStereoSource):
            fault = self._source.bus_error()
        if not fault and self._encoder is not None:
            fault = self._encoder.bus_error()
        idle_standby = (
            self._config.encode_only_when_connected and not self._server.has_active_video()
        )
        if (
            not fault
            and not idle_standby
            and self._source is not None
            and (now_ns - self._started_ns) > 5_000_000_000
            and (self._last_output_ns == 0 or (now_ns - self._last_output_ns) > 2_000_000_000)
        ):
            fault = "stereo_output_stalled"

        if fault:
            self._last_error = fault
            self._stop_session()
            self._server.slot.clear()
            self._state = "waiting_for_camera"
            self._next_retry_ns = now_ns + self._retry_backoff_s * 1_000_000_000
            self._retry_backoff_s = min(5, self._retry_backoff_s * 2)
            self.counts["recoveries"] += 1
        elif self._source is None and now_ns >= self._next_retry_ns:
            self._start_session()

    def _stop_session(self) -> None:
        src, self._source = self._source, None
        if src is not None:
            src.close()
        enc, self._encoder = self._encoder, None
        if enc is not None:
            enc.close()
        if self._synthetic_thread is not None and self._synthetic_thread.is_alive():
            self._synthetic_thread.join(timeout=1.0)
        self._synthetic_thread = None

    def telemetry(self) -> HolographicTelemetry:
        base = self._server.telemetry()
        return HolographicTelemetry(
            enabled=base.enabled,
            protocol=base.protocol,
            codec=base.codec,
            projection=base.projection,
            eye_width=self._optics.output_size[0],
            eye_height=self._optics.output_size[1],
            fps=base.fps,
            client_connected=base.client_connected,
            video_active=(
                base.video_active
                or (not self._config.encode_only_when_connected and self._state == "streaming")
            ),
            frames_sent=base.frames_sent,
            expired_frames=base.expired_frames,
            skew_ms=base.skew_ms,
            send_last_ms=base.send_last_ms,
            calibration_verified=self._optics.calibration_verified,
            exposure_sync_verified=base.exposure_sync_verified,
            last_error=self._last_error or base.last_error,
        )

    def finish_recording(self) -> None:
        """Waits for the MP4 to be finalized; call after the hands are disabled."""
        if self._recorder is not None and not self._recorder.join():
            print("[holo-rec] WARNING: recording was not finalized in time", flush=True)

    def close(self) -> None:
        if self._recorder is not None:
            self._recorder.request_stop()  # non-blocking, see finish_recording()
        self._stop.set()
        with self._condition:
            self._pending_pair = None
            self._condition.notify_all()
        self._stop_session()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None
        if self._owns_server:
            self._server.close()
        self._state = "stopped"

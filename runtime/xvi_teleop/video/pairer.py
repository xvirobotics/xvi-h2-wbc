"""Skew-bounded stereo eye pairer and immutable capture metadata builder."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from typing import Any

from xvi_teleop.video.protocol import RAW_STEREO_PROTOCOL, STEREO_V3_PROTOCOL

VALID_TIME_KINDS = ("exposure_monotonic", "arrival_monotonic")


def _positive_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True)
class EyeFrame:
    """Single left or right eye frame with explicit timing domain and epoch."""

    side: str
    sequence: int
    captured_ns: int
    time_kind: str
    source_epoch: str
    payload: bytes

    def __post_init__(self) -> None:
        if self.side not in ("left", "right"):
            raise ValueError(f"EyeFrame.side must be 'left' or 'right', got {self.side!r}")
        if self.time_kind not in VALID_TIME_KINDS:
            raise ValueError(f"Unsupported time_kind: {self.time_kind!r}")
        _positive_int(self.sequence, "EyeFrame.sequence")
        _positive_int(self.captured_ns, "EyeFrame.captured_ns")
        if not self.source_epoch:
            raise ValueError("EyeFrame.source_epoch must be non-empty")


@dataclass(frozen=True)
class StereoPair:
    """Matched left/right stereo pair sharing one epoch and timing domain."""

    left: EyeFrame
    right: EyeFrame

    def __post_init__(self) -> None:
        if (
            self.left.side != "left"
            or self.right.side != "right"
            or self.left.time_kind != self.right.time_kind
            or self.left.source_epoch != self.right.source_epoch
        ):
            raise ValueError("StereoPair eyes must share source_epoch and time_kind")

    @property
    def captured_ns(self) -> int:
        return min(self.left.captured_ns, self.right.captured_ns)

    @property
    def skew_ns(self) -> int:
        return abs(self.left.captured_ns - self.right.captured_ns)


class StereoPairer:
    """Matches binocular frames under strict skew, age, and epoch invariants.

    Maintains at most 3 buffered frames per eye; every source frame is paired
    at most once and never silently spliced across camera restarts.
    """

    def __init__(
        self,
        *,
        max_skew_ns: int = 10_000_000,
        max_age_ns: int = 200_000_000,
        allow_unverified_timing: bool = False,
    ) -> None:
        self._max_skew_ns = _positive_int(max_skew_ns, "max_skew_ns")
        self._max_age_ns = _positive_int(max_age_ns, "max_age_ns")
        self._allow_unverified_timing = bool(allow_unverified_timing)
        self._queues: dict[str, deque[EyeFrame]] = {
            "left": deque(maxlen=3),
            "right": deque(maxlen=3),
        }
        self._last_seen: dict[str, tuple[int, int]] = {}
        self._epoch: str | None = None
        self.counts: Counter[str] = Counter()

    def offer(self, frame: EyeFrame, *, now_ns: int) -> StereoPair | None:
        """Offers a single eye frame and returns a matched ``StereoPair`` if ready."""
        _positive_int(now_ns, "now_ns")
        if frame.time_kind != "exposure_monotonic" and not self._allow_unverified_timing:
            self.counts["unverified_timing"] += 1
            return None
        if frame.captured_ns > now_ns or (now_ns - frame.captured_ns) > self._max_age_ns:
            self.counts["expired_source"] += 1
            return None
        if self._epoch is None:
            self._epoch = frame.source_epoch
        elif frame.source_epoch != self._epoch:
            self.counts["source_epoch_changed"] += 1
            return None

        prior = self._last_seen.get(frame.side)
        if prior is not None and (frame.sequence <= prior[0] or frame.captured_ns <= prior[1]):
            self.counts["duplicate_or_reordered"] += 1
            return None
        self._last_seen[frame.side] = (frame.sequence, frame.captured_ns)

        queue = self._queues[frame.side]
        if len(queue) == queue.maxlen:
            self.counts["raw_overwritten"] += 1
        queue.append(frame)

        for q in self._queues.values():
            while q and (now_ns - q[0].captured_ns) > self._max_age_ns:
                q.popleft()
                self.counts["expired_queued"] += 1

        left_q, right_q = self._queues["left"], self._queues["right"]
        if not left_q or not right_q:
            return None

        candidates = [
            (abs(a.captured_ns - b.captured_ns), a, b)
            for a in left_q
            for b in right_q
            if a.time_kind == b.time_kind
        ]
        if not candidates:
            return None

        skew_ns, left_frame, right_frame = min(
            candidates, key=lambda item: (item[0], -min(item[1].captured_ns, item[2].captured_ns))
        )
        if skew_ns > self._max_skew_ns:
            self.counts["skew_exceeded"] += 1
            return None

        while left_q and left_q[0].sequence <= left_frame.sequence:
            left_q.popleft()
        while right_q and right_q[0].sequence <= right_frame.sequence:
            right_q.popleft()

        self.counts["pairs"] += 1
        return StereoPair(left=left_frame, right=right_frame)


def build_capture_metadata(
    pair: StereoPair,
    *,
    frame_id: int,
    eye_width: int,
    eye_height: int,
    horizontal_fov_deg: float,
    calibration_id: str,
    calibration_verified: bool,
    exposure_sync_verified: bool,
    raw_stereo: bool = False,
    view_lock: str = "head",
) -> dict[str, Any]:
    """Constructs immutable capture metadata without ever faking calibration flags."""
    _positive_int(frame_id, "frame_id")
    if not math.isfinite(horizontal_fov_deg) or not 30.0 <= horizontal_fov_deg <= 150.0:
        raise ValueError("horizontal_fov_deg must be finite and in [30, 150]")
    if view_lock not in ("head", "capture_pose"):
        raise ValueError("view_lock must be 'head' or 'capture_pose'")

    # Exposure sync cannot be claimed unless hardware exposure timestamps are present.
    honest_exposure_sync = bool(
        exposure_sync_verified and pair.left.time_kind == "exposure_monotonic"
    )

    if raw_stereo:
        return {
            "schema": RAW_STEREO_PROTOCOL,
            "frame_id": frame_id,
            "projection": "flat",
            "stereo_layout": "side_by_side",
            "eye_width": eye_width,
            "eye_height": eye_height,
            "view_lock": "head",
            "capture_monotonic_ns": pair.captured_ns,
            "left_capture_monotonic_ns": pair.left.captured_ns,
            "right_capture_monotonic_ns": pair.right.captured_ns,
            "left_source_sequence": pair.left.sequence,
            "right_source_sequence": pair.right.sequence,
            "pair_skew_ns": pair.skew_ns,
            "eye_skew_ns": pair.skew_ns,
            "source_time_kind": pair.left.time_kind,
            "time_kind": pair.left.time_kind,
            "source_epoch": pair.left.source_epoch,
            "calibration_id": calibration_id,
            "calibration_verified": False,
            "exposure_sync_verified": False,
        }

    return {
        "schema": STEREO_V3_PROTOCOL,
        "frame_id": frame_id,
        "projection": "perspective",
        "stereo_layout": "side_by_side",
        "eye_width": eye_width,
        "eye_height": eye_height,
        "horizontal_fov_degrees": horizontal_fov_deg,
        "view_lock": view_lock,
        "capture_monotonic_ns": pair.captured_ns,
        "left_capture_monotonic_ns": pair.left.captured_ns,
        "right_capture_monotonic_ns": pair.right.captured_ns,
        "left_source_sequence": pair.left.sequence,
        "right_source_sequence": pair.right.sequence,
        "pair_skew_ns": pair.skew_ns,
        "eye_skew_ns": pair.skew_ns,
        "source_time_kind": pair.left.time_kind,
        "time_kind": pair.left.time_kind,
        "source_epoch": pair.left.source_epoch,
        "calibration_id": calibration_id,
        "calibration_verified": bool(calibration_verified),
        "exposure_sync_verified": honest_exposure_sync,
    }

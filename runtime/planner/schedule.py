"""H2 locomotion planner scheduling, seam guards, publication ledger, and async replan job.

Blends each 50 Hz planner rollout onto the committed H2 trajectory and enforces
per-frame root, joint, and orientation step limits before any window is
published to the controller.
"""

from __future__ import annotations

import threading

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FPS = 50
LOOKAHEAD_FRAMES = 2
BLEND_FRAMES = 8
OBS_FUTURE = 45
REFILL_SLACK = 25
ROOT_STEP_LIMIT_M = 0.05
JOINT_STEP_LIMIT_RAD = 0.25
MIN_PACKET = 50
MAX_PACKET = 100


class PublicationError(RuntimeError):
    """Raised when a candidate packet window violates consumer merge invariants."""


def blend_xyzw(old: np.ndarray, new: np.ndarray, weight: float) -> np.ndarray:
    """Blend two 38-D H2 reference frames ``[pos3, quat_xyzw4, dof31]``."""
    out = (1.0 - weight) * old + weight * new
    out[3:7] = Slerp([0.0, 1.0], Rotation.from_quat([old[3:7], new[3:7]]))(weight).as_quat()
    return out


def step_limits(frames: np.ndarray) -> tuple[bool, float, float]:
    """Return ``(within_bounds, max_root_step_m, max_joint_step_rad)`` for H2 frames."""
    if len(frames) < 2:
        return True, 0.0, 0.0
    root_step = float(np.max(np.linalg.norm(np.diff(frames[:, :3], axis=0), axis=1)))
    joint_step = float(np.max(np.abs(np.diff(frames[:, 7:], axis=0))))
    ok = root_step <= ROOT_STEP_LIMIT_M and joint_step <= JOINT_STEP_LIMIT_RAD
    return ok, root_step, joint_step


def next_packet(length: int, playback: int, last_start: int, last_end: int, window: int = 100):
    """Compute the next strictly increasing ``(start, end)`` packet window or ``None``."""
    window = max(MIN_PACKET, min(MAX_PACKET, int(window)))
    if last_start < 0:
        return (0, window - 1) if length >= window else None
    if length - 1 <= last_end:
        return None
    end = min(length - 1, max(last_end + 1, playback + window - 1))
    start = max(last_start + 1, end - window + 1)
    if start > last_end + 1:
        start = last_end + 1
        end = min(length - 1, start + window - 1)
    if end - start + 1 < MIN_PACKET:
        start = max(last_start + 1, end - MIN_PACKET + 1)
    if end <= last_end or start <= last_start or end - start + 1 < MIN_PACKET:
        return None
    return start, end


class PublicationLedger:
    """Tracks previously published frames to validate receiver merge continuity.

    ``prepare()`` is side-effect free; ``accept()`` commits only after ZMQ send.
    """

    def __init__(self):
        self.sent = None
        self.start = -1
        self.end = -1

    def prepare(self, trajectory, start: int, end: int, playback: int, revised_from=None):
        if not (
            start > self.start and end > self.end and MIN_PACKET <= end - start + 1 <= MAX_PACKET
        ):
            raise PublicationError("non-increasing or invalid packet window")
        if revised_from is not None and not start <= revised_from <= end:
            raise PublicationError("packet would omit revised transition")
        incoming = np.asarray(trajectory[start : end + 1], dtype=np.float64)
        if incoming.shape != (end - start + 1, 38) or not np.isfinite(incoming).all():
            raise PublicationError("invalid H2 packet trajectory")
        if self.sent is None:
            if start != 0:
                raise PublicationError("first packet must include initial frame zero")
            merged = incoming.copy()
        else:
            if start > self.end + 1:
                raise PublicationError("gap beyond previously published trajectory")
            lo = max(0, int(playback))
            if start > lo:
                old, new = self.sent[lo:start], trajectory[lo:start]
                if old.shape != new.shape or not np.allclose(old, new, atol=1e-8, rtol=0):
                    raise PublicationError("changed future prefix would not reach consumer")
            merged = np.concatenate([self.sent[:start], incoming])
        check = merged[max(0, start - 1) : end + 1]
        ok, root_step, joint_step = step_limits(check)
        quat = check[:, 3:7]
        if np.max(abs(np.linalg.norm(quat, axis=1) - 1)) > 1e-3:
            raise PublicationError("invalid reference quaternion")
        turns = (Rotation.from_quat(quat[1:]) * Rotation.from_quat(quat[:-1]).inv()).magnitude()
        turn_step = float(np.max(turns)) if len(turns) else 0.0
        if not ok or turn_step > 0.15:
            raise PublicationError(
                f"consumer seam exceeds bounds: root={root_step} joint={joint_step} rotation={turn_step}"
            )
        return merged, dict(
            root_step_m=root_step, joint_step_rad=joint_step, rotation_step_rad=turn_step
        )

    def accept(self, merged: np.ndarray, start: int, end: int) -> None:
        self.sent = merged
        self.start, self.end = int(start), int(end)


class ReplanJob:
    """Single background worker thread executing planner inference and IK."""

    def __init__(self):
        self._thread = None
        self._lock = threading.Lock()
        self._ready = False
        self._value = None

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, fn) -> None:
        if self.running():
            raise RuntimeError("replan already running")
        with self._lock:
            self._ready = False
            self._value = None

        def wrap():
            try:
                value = ("ok", fn())
            except Exception as exc:
                value = ("err", repr(exc))
            with self._lock:
                self._value = value
                self._ready = True

        self._thread = threading.Thread(target=wrap, daemon=True)
        self._thread.start()

    def poll(self):
        with self._lock:
            if not self._ready:
                return None
            value = self._value
            self._ready = False
            self._value = None
            return value

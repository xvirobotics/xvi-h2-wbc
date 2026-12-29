"""PICO OpenXR index mapping -> official Wuji Hand 2 IK. No hardware calls.

Index and basis provenance: Teleopit pico_landmarks.py f9263865. XR coordinates
and left/right physical direction still require a no-motor live comparison.
"""

import os

os.environ.setdefault("WUJI_TELEMETRY_DISABLE", "1")
import numpy as np

PICO_TO_MP = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25])
BASIS = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


def landmarks(poses, flags):
    p = np.asarray(poses, dtype=float)
    f = np.asarray(flags)
    if p.shape != (26, 7) or f.shape != (26,):
        raise ValueError("PICO shape must be 26x7 plus 26 flags")
    if not np.isfinite(p).all() or not np.isfinite(f).all():
        raise ValueError("nonfinite hand")
    if not np.equal(f, np.floor(f)).all():
        raise ValueError("invalid flag type")
    # Positions must be both valid and currently tracked; SDK cached isActive
    # alone is insufficient. Orientations are not used in this position IK.
    if not np.all((f[PICO_TO_MP].astype(np.int64) & 0x0A) == 0x0A):
        raise ValueError("untracked hand landmark")
    pts = p[PICO_TO_MP, :3] @ BASIS.T
    pts -= pts[0]
    span = float(np.linalg.norm(pts[9]))
    if not 0.015 <= span <= 0.2:
        raise ValueError("hand scale/units invalid")
    return pts.astype(np.float32)


class HandRetarget:
    def __init__(self, side):
        from wuji_sdk import Handedness, HandModel, RetargetSession

        if side not in ("left", "right"):
            raise ValueError("explicit handedness required")
        self.session = RetargetSession.for_hand(
            HandModel.WujiHand2, side=Handedness.Left if side == "left" else Handedness.Right
        )
        self.valid = False

    def reset(self):
        self.session.reset()
        self.valid = False

    def step(self, poses, flags):
        try:
            x = landmarks(poses, flags)
            q = np.asarray(self.session.step(x), dtype=float)
            if q.shape != (20,) or not np.isfinite(q).all():
                raise ValueError("invalid IK output")
            self.valid = True
            return q
        except Exception:
            self.reset()
            raise


class JointRamp:
    """Bound candidate q commands using read-back initial q + firmware limits.
    The speed parameter is for evaluation, NOT a claim about safe grasp force.
    On missing frames hold, never synthesize an open hand. Caller must enforce
    stop/watchdog through the hardware backend; returning None is NOT a stop.
    """

    def __init__(self, measured, low, high, speed=1.0):
        self.q = np.array(measured, dtype=float)
        self.low = np.asarray(low, float)
        self.high = np.asarray(high, float)
        if any(a.shape != (20,) or not np.isfinite(a).all() for a in [self.q, self.low, self.high]):
            raise ValueError("20 finite joints required")
        if np.any(self.low >= self.high) or np.any(self.q < self.low) or np.any(self.q > self.high):
            raise ValueError("invalid readback/limits")
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("invalid speed")
        self.speed = speed

    def step(self, target, dt):
        if not 0 < dt <= 0.05:
            raise ValueError("scheduler gap requires rearm from measured q")
        if target is None:
            return self.q.copy()
        t = np.asarray(target, float)
        if t.shape != (20,) or not np.isfinite(t).all():
            raise ValueError("invalid target")
        t = np.clip(t, self.low, self.high)
        self.q += np.clip(t - self.q, -self.speed * dt, self.speed * dt)
        return self.q.copy()

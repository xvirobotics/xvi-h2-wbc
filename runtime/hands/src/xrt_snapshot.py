"""Validate atomic XRoboToolkit raw snapshots without changing body coordinates."""

import json
import math

import numpy as np

from hand_adapter import landmarks
from supervisor import Sample


def pose(p):
    a = np.asarray([float(x) for x in p.split(",")] if isinstance(p, str) else p, float)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError("invalid pose")
    if not 0.8 <= np.linalg.norm(a[3:]) <= 1.2:
        raise ValueError("invalid pose quaternion")
    return a


def recent(stamp, frame_stamp):
    return (
        isinstance(stamp, int)
        and stamp > 0
        and isinstance(frame_stamp, int)
        and 0 <= frame_stamp - stamp <= 150_000_000
    )


def decode(raw, now, mode="pose", aligned=False, stationary=False):
    """All channels must be present in this packet. No merging stale caches.
    aligned/stationary are never inferred from the headset: supplied by a future
    verified body consumer. Observe mode leaves both False deliberately.
    """
    s = json.loads(raw) if isinstance(raw, str) else raw
    value = s.get("value", {})
    received = s.get("received_monotonic_ns", 0) / 1e9
    frame_stamp = value.get("timeStampNs", 0)
    if not isinstance(frame_stamp, int) or frame_stamp <= 0:
        frame_stamp = -1
    reasons = []
    hands = {}
    body = None
    source = {1: "controller", 2: "hands"}.get(value.get("Input"), "unknown")
    hm = value.get("Head", {}).get("handMode")
    if hm is not None and hm != value.get("Input"):
        source = "unknown"
        reasons.append("input_head_mode_disagree")
    if not math.isfinite(received) or not 0 <= now - received <= 0.15:
        reasons.append("snapshot_stale")
    try:
        b = value["Body"]
        j = b["joints"]
        if len(j) != 24 or not recent(b.get("timeStampNs"), frame_stamp):
            raise ValueError("body missing/stale")
        body = np.stack([pose(x["p"]) for x in j])
    except (KeyError, TypeError, ValueError):
        reasons.append("body_missing_invalid_or_stale")
    for side in ("left", "right"):
        try:
            h = value["Hand"][side + "Hand"]
            if h.get("isActive") != 1 or not recent(h.get("timeStampNs"), frame_stamp):
                raise ValueError("hand inactive/stale")
            if len(h["HandJointLocations"]) != 26:
                raise ValueError("hand count")
            p = np.stack([pose(x["p"]) for x in h["HandJointLocations"]])
            f = np.array([x["s"] for x in h["HandJointLocations"]])
            landmarks(p, f)
            hands[side] = (p, f)
        except (KeyError, TypeError, ValueError):
            reasons.append(side + "_hand_missing_invalid_or_stale")
    valid_controller = False
    neutral = False
    try:
        c = value["Controller"]
        if not recent(c.get("timeStampNs"), frame_stamp):
            raise ValueError("controller stale")
        for side in ("left", "right"):
            pose(c[side]["pose"])
        values = [
            float(c[side][k])
            for side in ("left", "right")
            for k in ("axisX", "axisY", "trigger", "grip")
        ]
        if not np.isfinite(values).all():
            raise ValueError("nonfinite controller")
        valid_controller = True
        neutral = max(abs(x) for x in values) <= 0.15 and not any(
            c[side].get(k, True)
            for side in ("left", "right")
            for k in ("primaryButton", "secondaryButton", "axisClick", "menuButton")
        )
    except (KeyError, TypeError, ValueError):
        reasons.append("controller_missing_invalid_or_stale")
    # In bare-hand mode, missing controllers are expected; pocket buttons are ignored
    # rather than accepted as commands. No-controller does not prove hand mode.
    if source == "hands":
        neutral = True
    # Use the DEVICE frame counter, not callback count: retransmitting the same
    # device frame with a newer local receipt time must not renew the lease.
    sample = Sample(
        seq=frame_stamp,
        captured_s=received,
        source=source,
        body_valid=body is not None,
        hands_valid=len(hands) == 2,
        controller_valid=valid_controller,
        neutral=neutral,
        aligned=aligned,
        stationary=stationary,
        mode=mode,
    )
    return sample, hands, body, reasons

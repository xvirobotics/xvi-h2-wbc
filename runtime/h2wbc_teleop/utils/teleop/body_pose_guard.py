"""Runtime body-tracking health validator and controller-only XRT liveness helper.

Allows PLANNER-only operation with PICO controllers even when full-body tracking is
disabled or unworn, while strictly blocking ``POSE`` (``A+X``) and ``Hybrid VR3PT``
(left-stick click) whenever valid, fresh, anatomically plausible SMPL-24 body data
is absent.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

# SMPL-24 Unity Y-up joint indices used by XRoboToolkit SDK.
SMPL_PELVIS_IDX = 0
SMPL_NECK_IDX = 12
SMPL_HEAD_IDX = 15

# Generous 3D rotation-invariant anatomical bounds allowing deep squats, kneeling,
# crawling, and lying flat prone/supine
# on the ground with arbitrary vertical height, while rejecting unworn/all-zero trackers,
# collapsed desk poses, non-finite values, bad quaternions, and exploded skeletons).
MIN_PELVIS_HEAD_M = 0.35
MAX_PELVIS_HEAD_M = 0.95
MIN_PELVIS_NECK_M = 0.25
MAX_PELVIS_NECK_M = 0.80
MAX_JOINT_RADIUS_M = 2.50
MAX_QUAT_NORM_ERR = 0.05

_CTRL_SIDES = ("left", "right")
_CTRL_BUTTONS = ("primaryButton", "secondaryButton", "menuButton", "axisClick")
_CTRL_ANALOG = ("axisX", "axisY", "grip", "trigger")


def validate_body_poses_np(body_poses_np: Any) -> tuple[bool, str]:
    """Validate one ``(24, 7)`` XRT SMPL body pose array ``[x, y, z, qx, qy, qz, qw]``."""
    if body_poses_np is None:
        return False, "body_poses_missing"
    arr = np.asarray(body_poses_np, dtype=np.float64)
    if arr.shape != (24, 7):
        return False, f"invalid_shape:{arr.shape}"
    if not np.isfinite(arr).all():
        return False, "nonfinite_body_data"

    pos = arr[:, :3]
    quat = arr[:, 3:7]

    q_norms = np.linalg.norm(quat, axis=-1)
    if float(np.max(np.abs(q_norms - 1.0))) > MAX_QUAT_NORM_ERR:
        return False, f"invalid_quat_norm:{float(np.min(q_norms)):.3f}..{float(np.max(q_norms)):.3f}"

    pel_head = float(np.linalg.norm(pos[SMPL_HEAD_IDX] - pos[SMPL_PELVIS_IDX]))
    if not (MIN_PELVIS_HEAD_M <= pel_head <= MAX_PELVIS_HEAD_M):
        return False, f"pelvis_head_out_of_range:{pel_head:.2f}m"

    pel_neck = float(np.linalg.norm(pos[SMPL_NECK_IDX] - pos[SMPL_PELVIS_IDX]))
    if not (MIN_PELVIS_NECK_M <= pel_neck <= MAX_PELVIS_NECK_M):
        return False, f"pelvis_neck_out_of_range:{pel_neck:.2f}m"

    max_rad = float(np.max(np.linalg.norm(pos - pos[SMPL_PELVIS_IDX : SMPL_PELVIS_IDX + 1], axis=-1)))
    if max_rad > MAX_JOINT_RADIUS_M:
        return False, f"joint_exploded_radius:{max_rad:.2f}m"

    return True, "ok"


def check_body_pose_health(
    reader: Any,
    *,
    max_age_s: float = 0.50,
    now_monotonic: float | None = None,
) -> tuple[bool, str]:
    """Check whether ``reader`` currently provides fresh, valid, worn SMPL-24 body tracking."""
    if reader is None:
        return False, "no_reader"
    if getattr(reader, "disconnected", False):
        return False, "reader_disconnected"
    sample = reader.get_latest() if hasattr(reader, "get_latest") else None
    if not isinstance(sample, dict):
        return False, "no_body_sample"

    now = time.monotonic() if now_monotonic is None else float(now_monotonic)
    ts_mono = sample.get("timestamp_monotonic")
    if ts_mono is not None:
        age = now - float(ts_mono)
        if age > max_age_s:
            return False, f"body_sample_stale:{age:.2f}s"

    change_mono = sample.get("body_change_monotonic")
    if change_mono is not None:
        frozen_s = now - float(change_mono)
        if frozen_s > max(max_age_s, 0.80):
            return False, f"body_pose_frozen:{frozen_s:.2f}s"

    return validate_body_poses_np(sample.get("body_poses_np"))


def read_xrt_controller_snapshot(xrt_mod: Any) -> tuple[int, bool]:
    """Read ``(timestamp_ns, controller_live)`` from XRT even when body tracking is disabled."""
    if xrt_mod is None:
        return 0, False

    ts_direct = 0
    try:
        ts_direct = int(xrt_mod.get_time_stamp_ns())
    except Exception:
        ts_direct = 0

    try:
        raw = xrt_mod.get_input_snapshot_json()
    except Exception:
        raw = None

    if raw:
        try:
            pkt = json.loads(raw)
            v = pkt.get("value") if isinstance(pkt, dict) else None
            if isinstance(v, dict):
                stamp = int(v.get("timeStampNs", 0) or 0)
                c = v.get("Controller") or {}
                valid_ctrl = all(
                    isinstance(c.get(s), dict)
                    and all(isinstance(c[s].get(k), (bool, int)) and c[s][k] in (0, 1) for k in _CTRL_BUTTONS)
                    and all(isinstance(c[s].get(k), (float, int)) and np.isfinite(c[s][k]) for k in _CTRL_ANALOG)
                    for s in _CTRL_SIDES
                )
                ts_best = max(ts_direct, stamp)
                if valid_ctrl and ts_best > 0:
                    return ts_best, True
        except Exception:
            pass

    if ts_direct > 0:
        return ts_direct, True
    return 0, False

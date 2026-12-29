"""PICO body-only teleop input entry with SMPL FK preflight, XR SDK cleanup, and zero-race XR bus.

Safety design:
- NEVER spawns a second thread calling ``xrobotoolkit_sdk`` (the native C++ SDK is not
  thread-safe; concurrent polling previously caused ``JSON parsing error: empty input``
  and 24s ``PicoReader`` freezes).
- Passively observes return values from ``PicoReader`` / ``Manager`` calls on their own
  threads and reads independent ``get_headset_pose()`` inside the same serialized SDK call
  so head tracking seamlessly falls back to live headset orientation if PICO pauses 24-joint
  body tracking (frozen ``body_poses_24x7`` is never stamped as fresh).
"""

import os
from pathlib import Path
import runpy
import signal
import sys
import time

import numpy as np
import xrobotoolkit_sdk as xrt

initialized = False
_orig_init = xrt.init
_orig_get_ts = xrt.get_time_stamp_ns
_orig_get_body = xrt.get_body_joints_pose
_orig_get_headset = getattr(xrt, "get_headset_pose", None)
_orig_get_lt = getattr(xrt, "get_left_trigger", None)
_orig_get_lg = getattr(xrt, "get_left_grip", None)
_orig_get_rt = getattr(xrt, "get_right_trigger", None)
_orig_get_rg = getattr(xrt, "get_right_grip", None)
_orig_get_ra = getattr(xrt, "get_right_axis", None)

_xr_bus_hub = None
_xr_bus_pub = None
_last_stamp_ns = 0
_last_pub_mono = 0.0
_PUB_MIN_PERIOD_S = 0.018  # ~50 Hz cap
_BODY_FROZEN_TIMEOUT_S = 0.35
_ctrl_cache = {}
_prev_body_arr = None
_last_body_change_mono = 0.0
_in_xr_publish = False


def _init_opt_in_xr_bus() -> None:
    global _xr_bus_hub, _xr_bus_pub
    endpoint = os.environ.get("XVI_TELEOP_XR_BUS_ENDPOINT", "").strip()
    if not endpoint or _xr_bus_pub is not None:
        return
    try:
        from xvi_teleop.core.bus import SharedXrSdkHub, XrSnapshotPublisher

        _xr_bus_hub = SharedXrSdkHub()
        _xr_bus_pub = XrSnapshotPublisher(endpoint)
        print(
            f"[xvi_teleop] Passive zero-race XR observer publishing on {endpoint}",
            flush=True,
        )
    except Exception as exc:
        _xr_bus_hub = None
        _xr_bus_pub = None
        print(f"[xvi_teleop] Opt-in XR bus disabled ({exc})", flush=True)


def _publish_xr_bus(*, stamp: int, poses=None, now: float | None = None) -> None:
    global _last_pub_mono, _prev_body_arr, _last_body_change_mono, _in_xr_publish
    pub = _xr_bus_pub
    hub = _xr_bus_hub
    if pub is None or hub is None or stamp <= 0 or _in_xr_publish:
        return
    now_m = time.monotonic() if now is None else now
    if now_m - _last_pub_mono < _PUB_MIN_PERIOD_S:
        return
    _in_xr_publish = True
    try:
        _last_pub_mono = now_m
        live_body = None
        if poses is not None:
            arr = np.asarray(poses, dtype=np.float64)
            if arr.shape == (24, 7) and np.isfinite(arr).all():
                if _prev_body_arr is None or float(np.max(np.abs(arr - _prev_body_arr))) > 1e-7:
                    _prev_body_arr = arr.copy()
                    _last_body_change_mono = now_m
                if (now_m - _last_body_change_mono) <= _BODY_FROZEN_TIMEOUT_S:
                    live_body = poses

        headset_pose = None
        if callable(_orig_get_headset):
            try:
                headset_pose = _orig_get_headset()
            except Exception:
                headset_pose = None

        ctrl = (
            dict(_ctrl_cache)
            if all(
                k in _ctrl_cache
                for k in ("left_trigger", "left_grip", "right_trigger", "right_grip")
            )
            else None
        )
        snap = hub.ingest_body_poses(
            source_stamp_ns=stamp,
            body_poses_24x7=live_body,
            headset_pose_7=headset_pose,
            controller_values=ctrl,
        )
        pub.publish(snap)
    except Exception:
        pass
    finally:
        _in_xr_publish = False


def _tracked_init(*args, **kwargs):
    global initialized
    result = _orig_init(*args, **kwargs)
    initialized = True
    _init_opt_in_xr_bus()
    return result


def _tracked_get_ts(*args, **kwargs):
    global _last_stamp_ns
    val = _orig_get_ts(*args, **kwargs)
    if isinstance(val, int) and val > 0:
        advanced = val != _last_stamp_ns
        _last_stamp_ns = val
        # Controller/headset-only fallback when body tracking is disabled (is_body_data_available() == False).
        if advanced and _xr_bus_pub is not None:
            now_m = time.monotonic()
            if now_m - _last_pub_mono >= 0.05:
                _publish_xr_bus(stamp=val, poses=None, now=now_m)
    return val


def _tracked_get_body(*args, **kwargs):
    poses = _orig_get_body(*args, **kwargs)
    if poses is not None:
        _publish_xr_bus(stamp=_last_stamp_ns, poses=poses)
    return poses


def _wrap_scalar(orig_fn, key):
    if orig_fn is None:
        return None

    def _wrapped(*args, **kwargs):
        val = orig_fn(*args, **kwargs)
        try:
            _ctrl_cache[key] = float(val)
        except Exception:
            pass
        return val

    return _wrapped


def _wrap_right_axis(orig_fn):
    if orig_fn is None:
        return None

    def _wrapped(*args, **kwargs):
        val = orig_fn(*args, **kwargs)
        try:
            if val is not None and len(val) >= 2:
                _ctrl_cache["right_stick_x"] = float(val[0])
                _ctrl_cache["right_stick_y"] = float(val[1])
        except Exception:
            pass
        return val

    return _wrapped


xrt.init = _tracked_init
xrt.get_time_stamp_ns = _tracked_get_ts
xrt.get_body_joints_pose = _tracked_get_body
if _orig_get_lt is not None:
    xrt.get_left_trigger = _wrap_scalar(_orig_get_lt, "left_trigger")
if _orig_get_lg is not None:
    xrt.get_left_grip = _wrap_scalar(_orig_get_lg, "left_grip")
if _orig_get_rt is not None:
    xrt.get_right_trigger = _wrap_scalar(_orig_get_rt, "right_trigger")
if _orig_get_rg is not None:
    xrt.get_right_grip = _wrap_scalar(_orig_get_rg, "right_grip")
if _orig_get_ra is not None:
    xrt.get_right_axis = _wrap_right_axis(_orig_get_ra)

entry = (
    Path(__file__).resolve().parents[2]
    / "runtime/h2wbc_teleop/scripts/pico_manager_thread_server.py"
)
os.chdir(entry.parents[2])

# Exercise the lazy human asset before reporting input readiness or allowing control.
import torch

from h2wbc_teleop.trl.utils.torch_transform import compute_human_joints

joints = compute_human_joints(torch.zeros(1, 63), torch.zeros(1, 3))
assert tuple(joints.shape) == (1, 24, 3) and torch.isfinite(joints).all()
print("[SMPL] Human asset and FK preflight passed", flush=True)

sys.argv[0] = str(entry)
try:
    runpy.run_path(str(entry), run_name="__main__")
except KeyboardInterrupt:
    print("[XR] Input session ended by operator", flush=True)
finally:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if _xr_bus_pub is not None:
        try:
            _xr_bus_pub.close()
        except Exception:
            pass
    if initialized:
        xrt.close()
        print("[XR] SDK closed", flush=True)

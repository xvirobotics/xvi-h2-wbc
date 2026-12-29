"""PICO combined body + Wuji2 hand input entry with SMPL FK preflight and XR cleanup."""

import os
from pathlib import Path
import runpy
import signal
import sys

import xrobotoolkit_sdk as xrt

initialized = False
original_init = xrt.init


def tracked_init(*args, **kwargs):
    global initialized
    result = original_init(*args, **kwargs)
    initialized = True
    return result


xrt.init = tracked_init
entry = Path(__file__).resolve().with_name("manager.py")
os.chdir(entry.parents[1])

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
    if initialized:
        xrt.close()
        print("[XR] SDK closed", flush=True)

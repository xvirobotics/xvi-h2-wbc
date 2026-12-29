"""XVI Robotics H2 plug-and-play holographic teleoperation stack.

Provides decoupled, safety-bounded teleoperation subsystems designed to drop
cleanly into both H2 WBC (``xvi-h2-wbc``) and future finalized H2
H2 WBC deployment repositories without contending over ``rt/lowcmd``:

- ``xvi_teleop.core``: configuration, monotonic freshness clocks, OS-level
  single-writer locks, shared XR snapshot bus, and ``xvi.teleop-state/1``
  telemetry schemas.
- ``xvi_teleop.adapters``: repository-agnostic adapter protocols and the
  H2 WBC deployment adapter.
- ``xvi_teleop.head``: OpenXR/Spine3 neck kinematics, time-optimal bounded
  braking trajectory, and C++20 ``HeadTargetChannel`` UDP client.
- ``xvi_teleop.hands``: reviewed 70%->100% general grasp profile, Trigger/Grip
  mapping, and independent dual-hand supervisor with graceful degradation.
- ``xvi_teleop.video``: ``MechaPico``-compatible ``RPS2`` binocular stereo
  protocol (``realpilot.stereo/3`` and ``realpilot.raw-stereo/1``), skew-bounded
  pairer, pluggable sources/encoders, and anti-SSRF TCP server.
- ``xvi_teleop.unity``: PICO Unity WebSocket telemetry and safe-RPC bridge.
- ``xvi_teleop.workbench``: self-contained VIS dark-mode operator console.
- ``xvi_teleop.cli``: unified ``h2ctl`` command-line interface.
"""

from __future__ import annotations

__version__ = "1.0"

TELEOP_CONFIG_SCHEMA = "xvi.teleop-config/1"
TELEOP_STATE_SCHEMA = "xvi.teleop-state/1"

__all__ = [
    "TELEOP_CONFIG_SCHEMA",
    "TELEOP_STATE_SCHEMA",
    "__version__",
]

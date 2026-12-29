"""OS-flock-guarded standalone 2-DOF H2 neck bench controller (body WBC OFF only).

Never runs concurrently with ``h2_deploy_onnx_ref``: acquiring
``HardwareWriterLock`` is mandatory before touching Unitree SDK2 ``rt/lowcmd``.
Commands ONLY Unitree SDK2 physical neck indices 29 (HeadPitch) and 30 (HeadYaw)
at conservative bench velocity (<= 0.5 rad/s) and sends damping-only
(``kp=0, kd=8``) on exit or interrupt.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

from xvi_teleop.core.bus import XrSnapshotSubscriber
from xvi_teleop.core.config import TeleopConfig
from xvi_teleop.core.locks import HardwareWriterLock
from xvi_teleop.head.kinematics import (
    H2_HEAD_PITCH_LIMITS_RAD,
    H2_HEAD_YAW_LIMITS_RAD,
    RelativeHeadsetRetargeter,
)
from xvi_teleop.head.trajectory import step_bounded_trajectory

H2_SDK_HEAD_PITCH_INDEX = 29
H2_SDK_HEAD_YAW_INDEX = 30
BENCH_MAX_SPEED_RAD_S = 0.5
BENCH_MAX_ACCEL_RAD_S2 = 2.0
BENCH_KP = 30.0
BENCH_KD = 1.0


@dataclass(frozen=True)
class NeckBenchStep:
    """Single bench iteration telemetry record."""

    command_pitch_rad: float
    command_yaw_rad: float
    velocity_pitch_rad_s: float
    velocity_yaw_rad_s: float
    source_fresh: bool


class StandaloneNeckBench:
    """Lock-guarded standalone neck test runner for bench validation without body WBC."""

    def __init__(
        self,
        config: TeleopConfig,
        *,
        dry_run: bool = True,
        network_interface: str = "",
        lock: HardwareWriterLock | None = None,
    ) -> None:
        self._config = config
        self._dry_run = bool(dry_run)
        self._network_interface = network_interface
        self._lock = lock or HardwareWriterLock(
            "xvi-teleop-head-bench", state_dir=config.resolved_state_dir()
        )
        self._bounds = (
            (
                max(H2_HEAD_PITCH_LIMITS_RAD[0], math.radians(config.head.pitch_limits_deg[0])),
                min(H2_HEAD_PITCH_LIMITS_RAD[1], math.radians(config.head.pitch_limits_deg[1])),
            ),
            (
                max(H2_HEAD_YAW_LIMITS_RAD[0], math.radians(config.head.yaw_limits_deg[0])),
                min(H2_HEAD_YAW_LIMITS_RAD[1], math.radians(config.head.yaw_limits_deg[1])),
            ),
        )
        self._retargeter = RelativeHeadsetRetargeter(
            pitch_limits_rad=self._bounds[0], yaw_limits_rad=self._bounds[1]
        )
        self._pos = (0.0, 0.0)
        self._vel = (0.0, 0.0)
        self._publisher: Any = None
        self._crc: Any = None
        self._msg_factory: Any = None

    def _open_dds_if_live(self) -> None:
        if self._dry_run:
            return
        if not self._network_interface:
            raise ValueError("Live head-bench requires --network <dds_interface> (e.g. eth0)")
        from unitree_sdk2py.core.channel import (  # type: ignore[import-not-found]
            ChannelFactoryInitialize,
            ChannelPublisher,
        )
        from unitree_sdk2py.idl.default import (  # type: ignore[import-not-found]
            unitree_hg_msg_dds__LowCmd_,
        )
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (  # type: ignore[import-not-found]
            LowCmd_,
        )
        from unitree_sdk2py.utils.crc import CRC  # type: ignore[import-not-found]

        ChannelFactoryInitialize(0, self._network_interface)
        pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        pub.Init()
        self._publisher = pub
        self._crc = CRC()
        self._msg_factory = unitree_hg_msg_dds__LowCmd_

    def _publish_neck(
        self, pitch_rad: float, yaw_rad: float, *, damping_only: bool = False
    ) -> None:
        if self._dry_run or self._publisher is None:
            return
        cmd = self._msg_factory()
        for idx, q in (
            (H2_SDK_HEAD_PITCH_INDEX, pitch_rad),
            (H2_SDK_HEAD_YAW_INDEX, yaw_rad),
        ):
            motor = cmd.motor_cmd[idx]
            motor.mode = 1
            motor.q = 0.0 if damping_only else float(q)
            motor.dq = 0.0
            motor.tau = 0.0
            motor.kp = 0.0 if damping_only else BENCH_KP
            motor.kd = 8.0 if damping_only else BENCH_KD
        cmd.crc = self._crc.Crc(cmd)
        self._publisher.Write(cmd)

    def step_once(
        self, desired_pitch_yaw: tuple[float, float] | None, *, dt: float = 0.02
    ) -> NeckBenchStep:
        """Advances the bounded bench trajectory by one 50 Hz step."""
        target = desired_pitch_yaw if desired_pitch_yaw is not None else self._pos
        self._pos, self._vel = step_bounded_trajectory(
            self._pos,
            self._vel,
            target,
            self._bounds,
            max_speed=min(BENCH_MAX_SPEED_RAD_S, self._config.head.max_speed_rad_s),
            max_accel=min(BENCH_MAX_ACCEL_RAD_S2, self._config.head.max_accel_rad_s2),
            dt=dt,
        )
        self._publish_neck(self._pos[0], self._pos[1], damping_only=False)
        return NeckBenchStep(
            command_pitch_rad=self._pos[0],
            command_yaw_rad=self._pos[1],
            velocity_pitch_rad_s=self._vel[0],
            velocity_yaw_rad_s=self._vel[1],
            source_fresh=desired_pitch_yaw is not None,
        )

    def run(self, *, duration_s: float = 0.0) -> None:
        """Acquires OS hardware lock and runs the 50 Hz standalone neck bench loop."""
        with self._lock:
            self._open_dds_if_live()
            sub = XrSnapshotSubscriber(self._config.xr_bus.endpoint)
            start = time.monotonic()
            try:
                while duration_s <= 0.0 or (time.monotonic() - start) < duration_s:
                    snap = sub.poll_latest(timeout_ms=20)
                    desired = None
                    if snap is not None and snap.headset_fresh and snap.headset is not None:
                        sample = self._retargeter.compute_headset(
                            snap.headset.quat_xyzw, current_pitch_yaw=self._pos
                        )
                        desired = (sample.pitch_rad, sample.yaw_rad)
                    self.step_once(desired, dt=0.02)
            except KeyboardInterrupt:
                pass
            finally:
                self._publish_neck(0.0, 0.0, damping_only=True)
                sub.close()

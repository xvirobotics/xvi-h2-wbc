"""Unit tests for the reviewed 70%->100% Wuji2 grasp profile and dual-hand supervisor."""

from __future__ import annotations

import numpy as np
import pytest

from xvi_teleop.core.bus import XrControllerSample, XrSnapshot
from xvi_teleop.core.clock import ManualClock
from xvi_teleop.core.config import HandsConfig, HandSideConfig
from xvi_teleop.hands.mapping import JOINT_SUFFIXES, SIM_LIMITS, DualHandMapper
from xvi_teleop.hands.profile import GeneralGraspProfile


def test_general_grasp_profile_sha_and_bounds() -> None:
    profile = GeneralGraspProfile()
    with pytest.raises(ValueError, match="SHA-256"):
        GeneralGraspProfile(expected_sha256="0" * 64)

    lo = np.array([SIM_LIMITS[name][0] for name in JOINT_SUFFIXES])
    hi = np.array([SIM_LIMITS[name][1] for name in JOINT_SUFFIXES])

    q_open = profile.evaluate(grip=0.0, trigger=0.0)
    q_deadzone = profile.evaluate(grip=0.04, trigger=0.04)
    np.testing.assert_allclose(q_open, q_deadzone, atol=1e-12)

    q_mid = profile.evaluate(grip=0.5, trigger=0.5)
    q_closed = profile.evaluate(grip=1.0, trigger=1.0)
    for vec in (q_open, q_mid, q_closed):
        assert vec.shape == (20,)
        assert np.all(vec >= lo - 1e-9) and np.all(vec <= hi + 1e-9)
    assert q_closed.mean() > q_mid.mean() > q_open.mean()


def test_dual_hand_mapper_enforces_slew_rate_and_profile_switch() -> None:
    mapper = DualHandMapper(profile="general_70_100", max_speed_rad_s=0.5)
    prev = np.zeros(20)
    for _ in range(10):
        res = mapper.compute("left", grip=1.0, trigger=1.0, dt=0.02)
        arr = np.asarray(res.joints_rad)
        assert np.max(np.abs(arr - prev)) <= 0.5 * 0.02 + 1e-9
        prev = arr

    mapper.set_profile("nominal")
    res_nom = mapper.compute("left", grip=0.8, trigger=0.8, thumb_axis=0.5, dt=0.02)
    assert res_nom.profile == "nominal"
    assert np.max(np.abs(np.asarray(res_nom.joints_rad) - prev)) <= 0.5 * 0.02 + 1e-9


def test_dual_hand_supervisor_graceful_single_hand_degradation_and_stale_hold() -> None:
    from xvi_teleop.hands.service import DualHandSupervisor, MockHandAdapter

    clk = ManualClock(monotonic_ns=1_000_000_000)
    cfg = HandsConfig(
        enabled=True,
        profile="general_70_100",
        max_speed_rad_s=0.5,
        stale_timeout_ms=150,
        left=HandSideConfig(enabled=True),
        right=HandSideConfig(enabled=True),
    )
    left_mock = MockHandAdapter("left", online=False)
    right_mock = MockHandAdapter("right", online=True)
    sup = DualHandSupervisor(cfg, left_adapter=left_mock, right_adapter=right_mock, clock=clk)
    connected = sup.connect_all()
    assert connected == {"left": False, "right": True}

    snap = XrSnapshot(
        controller_fresh=True,
        controller=XrControllerSample(
            source_stamp_ns=100,
            observed_monotonic_ns=clk.monotonic_ns(),
            left_trigger=0.9,
            left_grip=0.9,
            right_trigger=0.8,
            right_grip=0.8,
            right_stick_x=0.0,
        ),
    )
    clk.advance_ms(20)
    tel = sup.step(snap)
    assert not tel.left.online
    assert tel.right.online
    assert right_mock.write_count == 1
    assert left_mock.write_count == 0
    saved_right = right_mock.last_targets

    # Stale controller must hold right hand without commanding jumps.
    clk.advance_ms(200)
    stale_tel = sup.step(XrSnapshot(controller_fresh=False, controller=None))
    assert stale_tel.right.stale
    assert right_mock.write_count == 1
    assert right_mock.last_targets == saved_right

"""Hand-safety regression tests for controller-grasp Wuji2 I/O.

Drives the real ``runtime/hands/hand_backend.py`` through ``Wuji2HandAdapter`` and
``DualHandSupervisor`` against a fake Wuji Hand 2 (no hardware), the same way
``TeleopRuntime._control_loop`` does: ``connect_all()`` then 50 Hz ``step()``.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import threading
import time

import numpy as np

from xvi_teleop.core.bus import XrControllerSample, XrSnapshot
from xvi_teleop.core.config import HandsConfig, HandSideConfig
from xvi_teleop.hands.service import DualHandSupervisor, Wuji2HandAdapter
from xvi_teleop.tests._fake_wuji import FAKE_SDK, FakeManager, FakeWujiHand2

SPEED = 0.5
SN = {"left": "WH2J-TEST-L", "right": "WH2K-TEST-R"}
SOFT_LO, SOFT_HI = -1.0, 1.5  # fake firmware soft limits (intersected with bounds JSON)


def _snap(grip: float = 0.5, trigger: float = 0.3) -> XrSnapshot:
    now = time.monotonic_ns()
    return XrSnapshot(
        controller_fresh=True,
        controller=XrControllerSample(
            source_stamp_ns=now,
            observed_monotonic_ns=now,
            left_trigger=trigger,
            left_grip=grip,
            right_trigger=trigger,
            right_grip=grip,
            right_stick_x=0.0,
        ),
    )


STALE = XrSnapshot(controller_fresh=False, controller=None)


def _make(
    tmp_path: Path, monkeypatch, *, sides=("left", "right"), connect_delay_s=0.0, present=True
):
    monkeypatch.setenv("XVI_WUJI_SESSION_LOCK", str(tmp_path / "wuji.lock"))
    hands = {SN[s]: FakeWujiHand2(SN[s], s) for s in ("left", "right")} if present else {}
    mgr = FakeManager(hands, connect_delay_s=connect_delay_s)
    side_cfg = {s: HandSideConfig(enabled=s in sides, serial=SN[s]) for s in ("left", "right")}
    cfg = HandsConfig(
        enabled=True,
        max_speed_rad_s=SPEED,
        stale_timeout_ms=250,
        left=side_cfg["left"],
        right=side_cfg["right"],
    )
    adapters = {
        s: Wuji2HandAdapter(s, side_cfg[s], max_speed_rad_s=SPEED, sdk=FAKE_SDK, manager=mgr)
        for s in ("left", "right")
    }
    sup = DualHandSupervisor(cfg, left_adapter=adapters["left"], right_adapter=adapters["right"])
    by_side = {s: hands.get(SN[s]) for s in ("left", "right")}
    return sup, by_side, mgr


def _run(sup, seconds, snap_fn, period=0.02, connect=True):
    """Mimics TeleopRuntime._control_loop; returns per-step durations (s)."""
    durations = []
    if connect:
        t = time.monotonic()
        sup.connect_all()
        durations.append(time.monotonic() - t)
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        t = time.monotonic()
        sup.step(snap_fn(time.monotonic() - t0))
        durations.append(time.monotonic() - t)
        time.sleep(period)
    return durations


def _assert_safe_commands(hand: FakeWujiHand2) -> None:
    qs = np.asarray([q for _, q in hand.commands])
    assert len(qs), "hand never commanded"
    assert np.all(qs >= SOFT_LO - 1e-9) and np.all(qs <= SOFT_HI + 1e-9)
    # Commands seed from measured q; per-command change never exceeds speed * 50 ms.
    assert np.all(np.abs(np.diff(qs, axis=0)) <= SPEED * 0.05 + 1e-9)


def test_startup_and_reconnect_do_not_cycle_the_other_hand(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch, connect_delay_s=0.3)
    try:
        _run(sup, 4.0, lambda t: _snap())
        tel = sup.step(_snap())
    finally:
        sup.close()
    for side in ("left", "right"):
        h = hands[side]
        assert (h.count("enable"), h.count("disable"), h.count("estop")) == (1, 1, 0), (
            side,
            h.events,
            tel,
        )
        _assert_safe_commands(h)
        assert not h.enabled and h.disconnected


def test_controller_dropout_holds_hand_enabled(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch, sides=("right",))
    h = hands["right"]
    try:
        _run(sup, 1.5, lambda t: STALE if 0.5 <= t < 1.0 else _snap(grip=0.8, trigger=0.6))
        assert h.enabled, h.events
        assert h.count("disable") == 0, h.events
    finally:
        sup.close()
    _assert_safe_commands(h)


def test_hand_connect_never_blocks_control_loop(tmp_path, monkeypatch):
    # Hands absent: every connect attempt takes 1 s (real USB scan took ~5 s on Jetson Thor).
    sup, _, mgr = _make(tmp_path, monkeypatch, connect_delay_s=1.0, present=False)
    try:
        durations = _run(sup, 3.0, lambda t: _snap())
    finally:
        sup.close()
    # One SDK attempt per side in 3 s: a failed connect is retried only after 15 s
    # (the real SDK holds the GIL ~5 s per failed attempt; time.sleep here does not).
    assert mgr.connect_calls == 2
    assert max(durations) < 0.05, f"control loop stalled {max(durations):.3f} s"


def test_mapper_error_holds_hand_and_loop_survives(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch, sides=("right",))
    h = hands["right"]
    real = sup._mapper.compute
    state = {"fail": False}

    def flaky(*a, **k):
        if state["fail"]:
            raise ValueError("injected mapper failure")
        return real(*a, **k)

    monkeypatch.setattr(sup._mapper, "compute", flaky)
    try:

        def snaps(t):
            state["fail"] = 0.4 <= t < 0.8
            return _snap(grip=0.9)

        _run(sup, 1.2, snaps)
        assert h.enabled and h.count("disable") == 0, h.events
    finally:
        sup.close()
    _assert_safe_commands(h)


def test_scheduler_gap_bounded_not_disabled(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch, sides=("right",))
    h = hands["right"]
    ad = sup._adapters["right"]
    try:
        assert ad.connect()
        ad.write_joint_targets([1.0] * 20)
        time.sleep(0.2)  # e.g. CPU contention on Thor cores 10-13
        ad.write_joint_targets([1.0] * 20)
        assert ad.is_connected and h.enabled, h.events
    finally:
        ad.close()
    _assert_safe_commands(h)


def test_shutdown_during_slow_connect_leaves_hand_disabled(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch, sides=("right",), connect_delay_s=2.5)
    h = hands["right"]
    stop = threading.Event()

    def control_loop():  # TeleopRuntime._control_loop
        sup.connect_all()
        while not stop.is_set():
            sup.step(_snap())
            stop.wait(0.02)

    th = threading.Thread(target=control_loop, daemon=True)
    th.start()
    time.sleep(0.3)
    stop.set()  # TeleopRuntime.stop(): join(2.0) then supervisor.close()
    th.join(timeout=2.0)
    sup.close()
    time.sleep(3.0)
    assert not h.enabled, ("hand left enabled after shutdown", h.events)
    with open(tmp_path / "wuji.lock", "a+") as fh:  # session lock released
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_close_restores_effort_mode_and_lock(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch)
    try:
        _run(sup, 0.6, lambda t: _snap(grip=1.0, trigger=1.0))
    finally:
        sup.close()
    for h in hands.values():
        assert not h.enabled and h.disconnected
        assert h.effort.get() == [2.0] * 20
        assert int(h.mode.get()) == 0
        assert all(
            e is False for e in h.enabled_at_command[:1]
        )  # first command = hold before enable
    fd = os.open(str(tmp_path / "wuji.lock"), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


def test_stale_and_dead_loop_hold_command_constant(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch, sides=("right",))
    h = hands["right"]
    try:
        _run(sup, 0.6, lambda t: _snap(grip=1.0, trigger=1.0))  # still ramping when it stops
        t_stale = time.monotonic()
        _run(sup, 0.5, lambda t: STALE, connect=False)  # controller dropout
        t_dead = time.monotonic()
        sup.step(_snap(grip=0.0, trigger=0.0))  # one target, then the head loop "dies"
        time.sleep(0.6)
        assert h.enabled and h.count("disable") == 0, h.events
    finally:
        sup.close()
    cmds = [(t, q) for t, q in h.commands]
    stale = [q for t, q in cmds if t_stale + 0.05 <= t < t_dead]
    assert len(stale) > 20 and all(q == stale[0] for q in stale), "stale must hold, not drift"
    dead = [q for t, q in cmds if t_dead + 0.30 <= t]
    assert len(dead) > 10 and all(q == dead[0] for q in dead), "dead loop must hold"
    _assert_safe_commands(h)


def test_joint_fault_stops_and_stays_latched(tmp_path, monkeypatch):
    sup, hands, _ = _make(tmp_path, monkeypatch, sides=("right",))
    h = hands["right"]
    try:
        _run(sup, 0.4, lambda t: _snap(grip=0.6))
        assert h.enabled
        h.fault_code = 0x21  # firmware reports a joint fault while enabled
        _run(sup, 2.6, lambda t: _snap(grip=0.6), connect=False)  # > one reconnect backoff
        assert not h.enabled and h.count("enable") == 1, h.events
        tel = sup.step(_snap(grip=0.6))
        assert not tel.right.online and tel.right.last_error
        assert "LATCHED" in tel.right.last_error
        h.fault_code = 0  # fault clears by itself: still no automatic re-enable
        _run(sup, 2.5, lambda t: _snap(grip=0.6), connect=False)
        assert not h.enabled and h.count("enable") == 1, h.events
    finally:
        sup.close()
    assert not h.enabled


def test_disconnect_error_classifier():
    from xvi_teleop.hands.service import _is_disconnect_error

    assert _is_disconnect_error(OSError("Wuji2 right step failed: stale hand feedback"))
    assert _is_disconnect_error(OSError("Wuji2 right step failed: hand clock reset"))
    assert _is_disconnect_error(OSError("Wuji2 right step failed: Device disconnected"))
    assert _is_disconnect_error(OSError("Wuji2 right step failed: Heartbeat timeout"))
    assert not _is_disconnect_error(
        OSError("Wuji2 right step failed: device reports an active joint fault")
    )
    assert not _is_disconnect_error(
        OSError("Wuji2 right step failed: measured position outside selected model limits")
    )
    assert not _is_disconnect_error(
        OSError("Wuji2 right step failed: Position mode readback mismatch")
    )

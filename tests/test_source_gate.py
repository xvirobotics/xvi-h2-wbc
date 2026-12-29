"""Unit tests for the PICO controller <-> bare-hand ownership gate (SourceGate)."""

from pathlib import Path
import sys

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "runtime/integration"), str(R / "runtime/hands/src")]
from source_gate import SourceGate
from supervisor import Sample

g = SourceGate()
t = 0.0
seq = 0
log = []
mode = "OFF"
modes = []
last_rx = 0.0


def run(
    dur,
    src="controller",
    body=True,
    hands=False,
    neutral=True,
    clutch=False,
    abxy=False,
    started=True,
    stale=False,
):
    global t, seq, mode
    out = None
    end = t + dur
    while t < end - 1e-9:
        t += 0.02
        if not stale:
            seq += 1
        s = Sample(seq, t if not stale else last_rx, src, body, hands, src == "controller", neutral)
        out = g.step(
            t, s, started=started, mode=mode, clutch=clutch, abxy=abxy and src == "controller"
        )
        if out.reason not in log[-1:]:
            log.append(out.reason)
        if out.want_mode and out.want_mode != mode and mode in ("PLANNER", "POSE"):
            mode = out.want_mode
            modes.append(mode)
        if out.stop:
            return out
    return out


def fresh_gate(initial_mode="PLANNER"):
    global g, mode
    g = SourceGate()
    mode = initial_mode
    log.clear()
    run(1.0)


def main() -> None:
    global last_rx, mode

    # Full handoff lifecycle: controller -> auth -> hands -> loss -> rearm -> timeout -> ABXY stop.
    o = run(1.0, started=False)
    assert o.controls
    mode = "PLANNER"
    o = run(1.0)
    last_rx = t
    o = run(3.0, stale=True)
    assert not o.stop and o.controls and not o.axes_live
    o = run(0.5)
    o = run(1.0, body=False)
    assert not o.stop and o.controls and o.axes_live
    mode = "POSE"
    o = run(0.6)
    o = run(1.1, clutch=True)
    o = run(0.1)
    assert "hands_pre_authorized" in log and mode == "PLANNER", (log, mode)
    o = run(20.0)
    o = run(3.0, src="hands", hands=False)
    assert mode == "PLANNER" and not o.hands
    o = run(0.6, src="hands", hands=True)
    assert o.hands and mode == "POSE", (o, mode, log)
    o = run(0.6, src="hands", hands=False)
    assert o.hands and mode == "POSE"
    o = run(0.2, src="hands", hands=True)
    o = run(1.2, src="hands", hands=False)
    assert o.hands and mode == "POSE"
    o = run(1.1, src="hands", hands=False)
    assert not o.hands and mode == "PLANNER" and "hands_lost_released" in log, log
    o = run(0.6)
    o = run(0.3, clutch=True)
    o = run(0.1)
    assert o.controls and "controller_rearmed" in log
    o = run(0.6)
    o = run(1.1, clutch=True)
    o = run(0.1)
    assert mode == "PLANNER"
    o = run(1.0, src="hands", hands=True)
    assert o.hands and mode == "POSE"
    o = run(0.1)
    assert not o.hands and mode == "PLANNER" and "hands_ended_controller" in log, log
    o = run(0.6)
    o = run(0.3, clutch=True)
    o = run(0.6)
    o = run(1.1, clutch=True)
    o = run(0.1)
    o = run(31.0)
    o = run(1.0, src="hands", hands=True)
    assert not o.hands and mode == "PLANNER"
    o = run(0.6)
    o = run(0.3, clutch=True)
    o = run(0.6)
    o = run(0.3, abxy=True, neutral=False)
    assert o.stop and o.reason == "operator_ABXY_stop"
    print("SOURCE_GATE_LIFECYCLE_PASS", modes)

    # Authorization fires while held (>= 1 s) without requiring trigger release.
    fresh_gate("POSE")
    o = run(0.6)
    o = run(0.98, clutch=True)
    assert "hands_pre_authorized" not in log
    o = run(0.06, clutch=True)
    assert "hands_pre_authorized" in log and mode == "PLANNER", (log, mode)
    o = run(2.0, clutch=True)
    assert log.count("hands_pre_authorized") == 1
    o = run(0.1)
    assert "controller_rearmed" not in log and "clutch_short:hold_1s_to_authorize" not in log, log
    print("SOURCE_GATE_HOLD_PASS")

    # Press immediately after stick movement is reported and ignored; clean press succeeds.
    fresh_gate()
    o = run(0.2, neutral=False)
    o = run(1.2, clutch=True)
    o = run(0.1)
    assert (
        "clutch_ignored:release_sticks_and_buttons_0.5s" in log
        and "hands_pre_authorized" not in log
    ), log
    o = run(0.6)
    o = run(1.1, clutch=True)
    assert "hands_pre_authorized" in log, log
    print("SOURCE_GATE_IGNORED_PASS")

    # Short press while controller is already owned reports short-press feedback.
    fresh_gate()
    o = run(0.6)
    o = run(0.4, clutch=True)
    o = run(0.1)
    assert "clutch_short:hold_1s_to_authorize" in log, log
    print("SOURCE_GATE_SHORT_PASS")

    # Stick nudge during hold rejects, then re-centering while still holding authorizes.
    fresh_gate()
    o = run(0.6)
    o = run(0.5, clutch=True)
    o = run(0.7, clutch=True, neutral=False)
    assert (
        any(r.startswith("hands_preauth_rejected:release_sticks_and_buttons") for r in log)
        and "hands_pre_authorized" not in log
    ), log
    o = run(0.2, clutch=True)
    assert "hands_pre_authorized" in log, log
    print("SOURCE_GATE_RECOVER_PASS")

    # Hands takeover after an in-hold authorization.
    o = run(0.1)
    o = run(1.0, src="hands", hands=True)
    assert o.hands and mode == "POSE", (o, mode)
    print("SOURCE_GATE_ALL_PASS")


if __name__ == "__main__":
    main()

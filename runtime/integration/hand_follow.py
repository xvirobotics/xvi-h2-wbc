"""Operator-run PICO to a single Wuji Hand 2 using firmware Position mode on Thor."""

from collections import deque
import json
import os
from pathlib import Path
import time

import numpy as np
import wuji_sdk as sdk

from hand_adapter import PICO_TO_MP, HandRetarget, JointRamp
from hand_backend import HandBackend
from xrt_snapshot import pose

ROOT = Path(__file__).resolve().parents[1] / "hands"
SERIALS = {
    "left": os.environ.get("XVI_WUJI_LEFT_SN", ""),
    "right": os.environ.get("XVI_WUJI_RIGHT_SN", ""),
}
MAX_SPEED = float(os.environ.get("WUJI_MAX_SPEED", "6.0"))  # command slew rate (rad/s)
TORQUE_FRACTION = float(
    os.environ.get("WUJI_TORQUE_FRACTION", "0.85")
)  # fraction of each joint's Position-mode effort limit
if not (0.5 <= MAX_SPEED <= 10.0 and 0.1 <= TORQUE_FRACTION <= 1.0):
    raise SystemExit(
        f"hand speed {MAX_SPEED} rad/s / torque {TORQUE_FRACTION} outside 0.5-10 rad/s / 0.1-1.0"
    )
_FACTORY_EFFORT = None
BLEND_SECONDS = 0.4
LEASE = 0.15
HOLD_S = 2.0  # hold last command through brief tracking loss before releasing


class TrackingLost(RuntimeError):
    pass


class TracedHand(HandBackend):
    """Retain recent SDK publications and feedback; serialize only after stop."""

    def __init__(self, *args):
        super().__init__(*args)
        self.trace = deque(maxlen=6500)
        self.ik_target = None
        self.previous_pair = None
        self.trace_start = time.monotonic_ns()
        self.restore_mode = None
        self.active_warnings = set()
        self.warning_counts = {}
        self.error_catalog = {}

    def enter_position(self):
        self.wait_feedback(enabled=False)
        if int(self.hand.info.firmware_version.split(".")[0]) < 3:
            raise RuntimeError("Position mode requires firmware 3.0.0 or newer")
        try:
            original = self.hand.control_mode().get()
        except Exception as exc:
            print(f"control_mode readback mismatch ({exc}); forcing Position mode", flush=True)
            original = getattr(self.sdk.ControlMode, "Mit", None)
            self.hand.control_mode().set(self.sdk.ControlMode.Position)
        if original != self.sdk.ControlMode.Position:
            self.restore_mode = original
            self.hand.control_mode().set(self.sdk.ControlMode.Position)
        check_mode(self)
        self.recorded_mode = "position"

    def restore_control_mode(self):
        if self.restore_mode is not None:
            self.hand.control_mode().set(self.restore_mode)
            if self.hand.control_mode().get() != self.restore_mode:
                raise RuntimeError("original control mode restore mismatch")
            self.restore_mode = None

    def send(self, q):
        super().send(q)
        self.trace.append((time.monotonic_ns(), "sent", (np.array(q, copy=True), self.ik_target)))

    def check_joint_errors(self, joints):
        warnings = set()
        for joint in joints:
            code = joint.error_code_current
            if not code:
                continue
            if code not in self.error_catalog:
                self.error_catalog[code] = self.sdk.WujiHand2.describe_error(code) or {}
            entry = self.error_catalog[code]
            index = self.sdk.WujiHand2.nid_to_joint_index(joint.nid)
            label = (
                f"{self.profile['joint_order'][index]} (NID {joint.nid}) 0x{code:04x} "
                f"{entry.get('name', 'Unknown')}"
            )
            if entry.get("severity") != "Warning":
                raise RuntimeError(f"device requires stop or unknown error level: {label}")
            warnings.add(label)
        for label in sorted(warnings - self.active_warnings):
            self.warning_counts[label] = self.warning_counts.get(label, 0) + 1
            print(f"joint warning, continuing tracking: {label}", flush=True)
        for label in sorted(self.active_warnings - warnings):
            print(f"joint warning cleared: {label}", flush=True)
        self.active_warnings = warnings

    def feedback(self, now, enabled=None):
        try:
            return super().feedback(now, enabled)
        finally:
            pair = self.states.seq, self.diags.seq
            if (
                pair != self.previous_pair
                and self.states.value is not None
                and self.diags.value is not None
            ):
                self.trace.append(
                    (time.monotonic_ns(), "feedback", (self.states.value, self.diags.value))
                )
                self.previous_pair = pair

    def save_trace(self, actuated, receipt):
        folder = Path(os.environ["WUJI_RUN"])
        folder.mkdir(exist_ok=True)
        path = folder / f"wuji-{self.side}-{self.trace_start}.jsonl"
        with path.open("x") as f:
            print(
                json.dumps(
                    dict(
                        sn=self.sn,
                        side=self.side,
                        mode=getattr(self, "recorded_mode", None),
                        operator_selected_actuation=actuated,
                        stop_receipt=receipt,
                        warning_counts=self.warning_counts,
                        joint_order=self.profile["joint_order"],
                    )
                ),
                file=f,
            )
            for stamp, kind, payload in self.trace:
                row = dict(t_ns=stamp, event=kind)
                if kind == "sent":
                    cmd, ik = payload
                    row["q_target_rad"] = cmd.tolist()
                    if ik is not None:
                        row["q_ik_rad"] = ik.tolist()
                else:
                    s, d = payload
                    row.update(
                        state_seq=s.header.seq,
                        diag_seq=d.header.seq,
                        state_us=s.header.timestamp_us,
                        diag_us=d.header.timestamp_us,
                        states=[[j.nid, j.position, j.velocity, j.effort] for j in s.joints],
                        diagnostics=[
                            [j.nid, j.current, j.error_code_current, j.status_word.ext_state]
                            for j in d.joints
                        ],
                    )
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
        return path


class Gesture:
    def __init__(self, side, read_packet):
        self.read_packet = read_packet
        self.side = side
        self.ik = HandRetarget(side)
        self.seq = self.stamp = self.rx = 0
        self.points = self.q = None
        self.changed = self.last_good = 0.0
        self.gap_reason = None

    def reset(self):
        self.ik.reset()
        self.points = self.q = None
        self.changed = self.last_good = 0.0
        self.gap_reason = None

    def read(self, allow_gap=False):
        """Return the latest IK target, None to hold (allow_gap), or raise TrackingLost."""
        packet = self.read_packet()
        now = time.monotonic()
        seq = packet.get("seq", 0)
        rx = packet.get("received_monotonic_ns", 0)
        if not seq:
            raise TrackingLost("no PICO data yet")
        if seq != self.seq:
            value = packet["value"]
            stamp = value.get("timeStampNs", 0)
            good = seq > self.seq and stamp > self.stamp and rx > self.rx
            self.seq, self.stamp, self.rx = seq, stamp, rx
            if not good:
                self.q = None
                raise TrackingLost(f"PICO timestamp or sequence went backward, seq={seq}")
            mode = value.get("Input")
            hand = (value.get("Hand") or {}).get(self.side + "Hand") or {}
            active = hand.get("isActive")
            if mode != 2:
                self.gap_reason = f"PICO not in bare-hand mode (Input={mode})"
            elif active != 1:
                self.gap_reason = f"{self.side} hand tracking inactive (isActive={active})"
            else:
                try:
                    js = hand["HandJointLocations"]
                    pts = np.stack([pose(j["p"]) for j in js])
                    flags = np.asarray([j["s"] for j in js], dtype=float)
                    if (
                        pts.shape != (26, 7)
                        or flags.shape != (26,)
                        or not np.isfinite(flags).all()
                        or not np.equal(flags, np.floor(flags)).all()
                    ):
                        raise ValueError("invalid hand joint count or flags")
                    if not np.all((flags[PICO_TO_MP].astype(np.int64) & 10) == 10):
                        self.gap_reason = f"{self.side} hand skeleton not tracked"
                    else:
                        q = self.ik.step(pts, flags)
                        xyz = pts[PICO_TO_MP, :3]
                        if self.points is None or not np.array_equal(xyz, self.points):
                            self.changed = rx / 1e9
                        self.points, self.last_good, self.q = xyz, rx / 1e9, q
                        self.gap_reason = None
                except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                    self.gap_reason = f"bare-hand skeleton error: {exc}"
        reason = self.gap_reason
        if not reason and now - self.rx / 1e9 > LEASE:
            reason = "PICO data stream interrupted"
        if not reason and self.q is not None and now - self.changed >= LEASE:
            reason = "no fresh valid hand skeleton updates"
        if self.q is None:
            raise TrackingLost(reason or "no valid hand pose yet")
        if reason:
            age = now - min(self.last_good, self.changed)
            if allow_gap and 0 <= age < HOLD_S:
                return None
            raise TrackingLost(f"{reason}, seq={seq}, stale for {age*1000:.0f} ms")
        return self.q.copy()


def wait_for_hand(gesture, backend):
    deadline = time.monotonic() + 25
    since = None
    reason = "no bare-hand input yet"
    while time.monotonic() < deadline:
        backend.feedback(time.monotonic(), enabled=False)
        try:
            gesture.read()
        except TrackingLost as exc:
            reason = str(exc)
            since = None
            gesture.reset()
        else:
            now = time.monotonic()
            if since is None:
                since = now
            if now - since >= 0.5:
                return
        time.sleep(0.008)
    raise TrackingLost(f"timed out waiting for bare hands: {reason}")


def current_limits(hand):
    values = np.asarray(hand.effort_limit().get(), float)
    if values.shape != (20,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise RuntimeError("missing 20 valid Position torque limits")
    return values


def check_mode(backend):
    if backend.hand.control_mode().get() != sdk.ControlMode.Position:
        raise RuntimeError("hand did not report Position mode; exiting")


def ready_window(backend, permit):
    # Fence queued feedback, then require advancing state and diagnostic streams.
    backend.states.read_new(time.monotonic())
    backend.diags.read_new(time.monotonic())
    first = (backend.states.seq, backend.diags.seq)
    until = time.monotonic() + 0.2
    while time.monotonic() < until:
        permit()
        state, _ = backend.feedback(time.monotonic(), enabled=False)
        time.sleep(0.006)
    if backend.states.seq <= first[0] or backend.diags.seq <= first[1]:
        raise RuntimeError("joint feedback stopped updating")
    return state


def joint_bounds(backend):
    low, high = backend.low.copy(), backend.high.copy()
    for i in range(20):
        resource = f"{('thumb','index','middle','ring','pinky')[i//4]}/S{i%4+1}"
        active = backend.hand.get(resource + "/soft_limit_enabled")
        if active not in (0, 1):
            raise RuntimeError(f"{resource} soft-limit status unreadable")
        if active:
            lower = backend.hand.get(resource + "/soft_pos_min")
            upper = backend.hand.get(resource + "/soft_pos_max")
            if not np.isfinite([lower, upper]).all() or lower >= upper:
                raise RuntimeError(f"{resource} soft-limit range invalid")
            low[i], high[i] = max(low[i], lower), min(high[i], upper)
    return low, high


def follow_target(ramp, human, origin, blend_elapsed, dt):
    fraction = min(1.0, max(0.0, blend_elapsed / BLEND_SECONDS))
    weight = fraction * fraction * (3.0 - 2.0 * fraction)
    desired = origin + weight * (np.clip(human, ramp.low, ramp.high) - origin)
    return ramp.step(desired, dt)


def run(backend, gesture, side, actuate):
    backend.enter_position()
    lo, hi = joint_bounds(backend)
    backend.wait_feedback(enabled=False)
    current_limits(backend.hand)
    print(
        f"{side}  {backend.sn}  FW {backend.hand.info.firmware_version}  Position, 20 joints ready.",
        flush=True,
    )
    print("Waiting for selected bare hand...", flush=True)
    wait_for_hand(gesture, backend)
    ready_window(backend, gesture.read)

    def permit(allow_gap=False):
        return gesture.read(allow_gap=allow_gap)

    check_mode(backend)
    global _FACTORY_EFFORT
    effort = current_limits(backend.hand)
    if _FACTORY_EFFORT is None:
        _FACTORY_EFFORT = effort.copy()
    base_effort = _FACTORY_EFFORT
    reduced = (
        base_effort * TORQUE_FRACTION
    )  # Each joint's own Position-mode output torque limit in N·m.
    permit()
    if actuate:
        backend.original_effort = base_effort.tolist()
        backend.hand.effort_limit().set(reduced.tolist())
        if not np.allclose(current_limits(backend.hand), reduced, rtol=1e-5, atol=1e-6):
            raise RuntimeError("Position torque limit readback mismatch")
    measured = ready_window(backend, permit)
    start_q = np.clip(measured[:, 0].copy(), lo, hi)
    backend.ramp = JointRamp(start_q, lo, hi, speed=MAX_SPEED)
    permit()
    if actuate:
        backend.publisher = backend.hand.joint_command().publish()
        permit()
        backend.send(start_q)
        permit()
        backend.armed = True
        backend.hand.enable()
        # A fault during enable is terminal. Only the Ready -> Enabled transition may take time.
        deadline = time.monotonic() + 2
        while True:
            permit()
            _, ext = backend.feedback(time.monotonic())
            if all(s == 2 for s in ext):
                break
            if any(s not in (1, 2) for s in ext) or time.monotonic() >= deadline:
                raise RuntimeError("joint enable not confirmed")
            time.sleep(0.004)
    backend.last_step = time.monotonic()
    start = backend.last_step
    print(
        ("LIVE" if actuate else "CHECK")
        + f"  {side} gesture follow, {MAX_SPEED:g} rad/s, torque {TORQUE_FRACTION*100:.0f}%; "
        f"hold <= {HOLD_S:g} s on tracking loss; exits on controller reclaim or stop.",
        flush=True,
    )
    hold = False
    origin = start_q.copy()
    blend_start = start
    previous_q = start_q.copy()
    while True:
        time.sleep(0.008)
        backend.feedback(time.monotonic(), enabled=actuate)
        human = permit(allow_gap=True)
        now = time.monotonic()
        dt = now - backend.last_step
        backend.last_step = now
        if dt <= 0:
            dt = 0.008
        elif dt > 0.25:
            raise TrackingLost(f"control loop overrun {dt*1000:.0f} ms; aborted")
        elif dt > 0.05:
            dt = 0.05
        if human is None:
            if not hold:
                print(f"HOLD  pausing target updates: {gesture.gap_reason}", flush=True)
            hold = True
            continue
        if hold:
            # Blend back into the absolute pose from the last issued command.
            origin, blend_start = previous_q.copy(), now
            hold = False
        target = follow_target(backend.ramp, human, origin, now - blend_start, dt)
        gesture.read_packet()  # Recheck the current ownership epoch before publication.
        if actuate:
            backend.ik_target = human
            backend.send(target)
        previous_q = target

"""PICO input ownership gate arbitrating controller and bare-hand Wuji2 handoff.

Long-pressing the right trigger (1 s after 0.5 s neutral sticks/buttons) authorizes
a bare-hand takeover and requests standing PLANNER mode while the operator sets
down the controllers. Once bare hands are tracked for 0.5 s, the gate requests
POSE mode and enables hand retargeting. Losing both hands for > 1 s or picking up
the controllers returns the robot to PLANNER mode.
"""

from dataclasses import dataclass
import math

CONTROL_LEASE_S = 0.15  # stale packets: sticks/triggers read neutral, buttons hold
HAND_HOLD_S = 2.0  # hands ownership kept through tracking loss up to this
LONG_PRESS_S = 1.0  # right-trigger hold that authorizes hands
CLEAN_S = 0.5  # sticks/buttons neutral this long before a press counts


@dataclass
class Output:
    controls: bool = False
    hands: bool = False
    stop: bool = False
    reason: str = "waiting"
    axes_live: bool = False
    want_mode: str = None  # 'PLANNER' / 'POSE': manager applies via the A+X transition


class SourceGate:
    def __init__(self):
        self.owner = None
        self.source = None
        self.since = None
        self.neutral_since = None
        self.clean = False
        self.press = None
        self.fired = False
        self.press_ignored = False
        self.token_until = -math.inf
        self.last_device = -1
        self.device_seen_at = -math.inf
        self.had_controller = False
        self.hand_lost_at = None
        self.valid_hands_since = None
        self.prev_abxy = False
        self.stopped = False
        self.want = None

    def step(
        self,
        now,
        sample,
        *,
        started,
        mode,
        clutch=False,
        abxy=False,
        stationary=True,
        hand_only=False,
    ):
        if self.stopped:
            return Output(stop=True, reason="operator_ABXY_stop")
        if sample is not None and sample.seq > self.last_device:
            self.last_device, self.device_seen_at = sample.seq, now
        fresh = (
            sample is not None
            and sample.seq == self.last_device
            and sample.seq > 0
            and 0 <= now - sample.captured_s <= CONTROL_LEASE_S
            and now - self.device_seen_at <= CONTROL_LEASE_S
        )
        controller = fresh and sample.source == "controller" and sample.controller_valid
        if started and controller and abxy and not self.prev_abxy:
            self.stopped, self.owner = True, None
            return Output(stop=True, reason="operator_ABXY_stop")
        if fresh:
            self.prev_abxy = bool(controller and abxy)
        observed = "stale"
        reason = None
        if fresh:
            observed = sample.source
            if observed == "controller" and not controller:
                observed = "unknown"
            if observed in ("controller", "hands") and observed != self.source:
                if self.owner == "hands":
                    # Controller picked up during hand control: hands end, stand.
                    self.want = "PLANNER"
                    reason = "hands_ended_controller"
                if observed == "hands" and self.token_until > now:
                    self.token_until = max(self.token_until, now + 10)
                self.source, self.since = observed, now
                self.clean, self.press = False, None
                self.fired = self.press_ignored = False
                self.neutral_since = self.valid_hands_since = None
                self.hand_lost_at = None
                self.owner = None
        hand_mode = mode in ("POSE", "PLANNER") or hand_only
        if self.want == mode:
            self.want = None
        if not hand_mode:
            self.token_until = -math.inf
            self.want = None
            if self.owner == "hands":
                self.owner = None
        if controller:
            if not clutch and not abxy and sample.neutral:
                if self.neutral_since is None:
                    self.neutral_since = now
                if now - self.neutral_since >= CLEAN_S:
                    self.clean = True
            elif not clutch:
                self.neutral_since = None
                self.clean = False
            if not self.had_controller and self.clean and now - self.since >= 0.5:
                self.owner = "controller"
                self.had_controller = True
            if clutch:
                if self.press is None and not self.press_ignored:
                    if self.clean:
                        self.press, self.fired = now, False
                        self.token_until = -math.inf
                    else:
                        self.press_ignored = True
                        reason = "clutch_ignored:release_sticks_and_buttons_0.5s"
                if self.press is not None and not self.fired and now - self.press >= LONG_PRESS_S:
                    # Long press also works right after hands ended (owner None):
                    # it is an explicit controller action from a clean neutral start.
                    missing = [
                        name
                        for name, ok in (
                            ("controller_not_ready", self.owner in ("controller", None)),
                            ("requires_PLANNER_or_POSE", hand_mode),
                            ("release_sticks_and_buttons", sample.neutral and not abxy),
                        )
                        if not ok
                    ]
                    if missing:
                        reason = "hands_preauth_rejected:" + ",".join(missing)
                    else:
                        self.fired = True
                        self.owner = "controller"
                        self.token_until = now + 30
                        reason = "hands_pre_authorized"
                        if mode != "PLANNER":
                            self.want = "PLANNER"
            else:
                self.press_ignored = False
                if self.press is not None and not self.fired and now - self.press < LONG_PRESS_S:
                    if sample.neutral and not abxy and self.clean:
                        reason = (
                            "controller_rearmed"
                            if self.owner != "controller"
                            else "clutch_short:hold_1s_to_authorize"
                        )
                        self.owner = "controller"
                self.press = None
            if clutch and self.press is None:
                self.neutral_since = None
        if self.source == "hands":
            if fresh and observed == "hands" and sample.hands_valid:
                if self.valid_hands_since is None:
                    self.valid_hands_since = now
                self.hand_lost_at = None
                if self.owner == "hands" or (
                    now <= self.token_until and now - self.valid_hands_since >= 0.5 and hand_mode
                ):
                    if self.owner != "hands":
                        reason = "hands"
                        if mode != "POSE":
                            self.want = "POSE"
                    self.owner = "hands"
                    self.token_until = -math.inf
            else:
                self.valid_hands_since = None
                if self.hand_lost_at is None:
                    self.hand_lost_at = now
                # Before takeover the token just waits (PICO may take seconds).
                if now - self.hand_lost_at > HAND_HOLD_S and self.owner == "hands":
                    reason = "hands_lost_released"
                    self.want = "PLANNER"
                    self.owner = None
                    self.token_until = -math.inf
        else:
            self.hand_lost_at = None
        controls = self.owner == "controller" and (controller or not fresh)
        return Output(
            controls=controls,
            axes_live=controls and controller,
            hands=self.owner == "hands",
            reason=reason or str(self.owner),
            want_mode=self.want,
        )


class BodyFeedback:
    """Kept for interface compatibility; read-only, never gates or stops anything."""

    def __init__(self):
        self.row = None

    def update(self, row, now):
        self.row = row

    def stationary(self, now):
        return True

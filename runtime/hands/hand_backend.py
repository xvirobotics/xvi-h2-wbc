"""Wuji Hand 2 adapter. SDK 2026.11.9, official position-mode example semantics.

Connecting/probing never changes mode, origin, effort, faults or enable state.
Only an explicit actuator entry calls arm(). Joint limits are model limits,
NOT asserted firmware-readback limits. No first-generation Hand API is used.
"""

from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import time

import numpy as np

MEASURED_MARGIN = 0.25  # rad tolerance (~14 deg) for loaded contact/overshoot past URDF limits


def drain(sub):
    last = None
    for _ in range(8192):
        value = sub.recv()
        if value is None:
            return last
        last = value
    raise RuntimeError("SDK stream backlog cannot be drained")


def ordered(entries, fields, map_nid):
    out = [None] * 20
    for e in entries:
        i = map_nid(e.nid)
        if not 0 <= i < 20 or out[i] is not None:
            raise ValueError("duplicate/invalid joint NID")
        out[i] = [float(getattr(e, f)) for f in fields]
    if any(x is None for x in out):
        raise ValueError("missing joint; expected 20 unique NIDs")
    result = np.asarray(out, float)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite joint feedback")
    return result


class LeaseStream:
    def __init__(self, sub):
        self.sub, self.seq, self.stamp = sub, -1, -1
        self.at, self.value = -math.inf, None

    def read_new(self, now):
        f = drain(self.sub)
        if f is not None:
            h = f.header
            if h.timestamp_us < self.stamp:
                raise RuntimeError("hand clock reset")
            if h.seq > self.seq and h.timestamp_us > self.stamp:
                self.seq, self.stamp, self.at, self.value = h.seq, h.timestamp_us, now, f
                return f
        return None

    def poll(self, now):
        self.read_new(now)
        if now - self.at > 0.15:
            raise RuntimeError("stale hand feedback")
        return self.value


class HandBackend:
    def __init__(self, manager, sn, side, profile, sdk):
        self.sdk = sdk
        if not sn or side not in ("left", "right"):
            raise ValueError("explicit SN and side required")
        self.side, self.sn = side, sn
        self.bounds_path = Path(profile)
        self.profile = json.loads(self.bounds_path.read_text())
        if self.profile["side"] != side:
            raise RuntimeError("limit profile handedness mismatch")
        self.low = np.asarray(self.profile["low"], float)
        self.high = np.asarray(self.profile["high"], float)
        with ExitStack() as cleanup:
            self.hand = manager.connect(sn=sn, device_name=f"pico_wuji2_{side}")
            cleanup.callback(self.hand.disconnect)
            if not isinstance(self.hand, sdk.WujiHand2) or self.hand.info.serial_number != sn:
                raise RuntimeError("device is not the requested Wuji Hand 2")
            # WujiHand2.handedness().get() returns a string in both reviewed SDKs.
            if self.hand.handedness().get() != side:
                raise RuntimeError("physical handedness does not match requested side")
            self.states = LeaseStream(self.hand.joint_states().subscribe())
            cleanup.callback(self.states.sub.close)
            self.diags = LeaseStream(self.hand.joint_diagnostics().subscribe())
            cleanup.pop_all()  # close() owns both subscriptions and the hand now.
        self.publisher = None
        self.ramp = None
        self.armed = False
        self.original_effort = None
        self.stop_receipt = None
        self.last_step = None

    def feedback(self, now, enabled=None):
        s = self.states.poll(now)
        d = self.diags.poll(now)
        state = ordered(
            s.joints, ("position", "velocity", "effort"), self.sdk.WujiHand2.nid_to_joint_index
        )
        # NID coverage must also hold in diagnostic frames, not just len==20.
        ordered(d.joints, ("error_code_current",), self.sdk.WujiHand2.nid_to_joint_index)
        self.check_joint_errors(d.joints)
        ext = [e.status_word.ext_state for e in d.joints]
        if enabled is True and any(x != 2 for x in ext):
            raise RuntimeError("joint is not Enabled")
        if enabled is False and any(x != 1 for x in ext):
            raise RuntimeError("probe requires all joints Ready/disabled")
        # Allow slight contact/overshoot past model limits before flagging a fault.
        if np.any(state[:, 0] < self.low - MEASURED_MARGIN) or np.any(
            state[:, 0] > self.high + MEASURED_MARGIN
        ):
            raise RuntimeError("measured position outside selected model limits")
        return state, ext

    def check_joint_errors(self, joints):
        if any(j.error_code_current != 0 for j in joints):
            raise RuntimeError("device reports an active joint fault")

    def wait_feedback(self, enabled=None, timeout=3, require_permit=None):
        end = time.monotonic() + timeout
        last = None
        while time.monotonic() < end:
            if require_permit is not None:
                require_permit()
            try:
                return self.feedback(time.monotonic(), enabled)
            except (RuntimeError, ValueError) as e:
                last = e
            time.sleep(0.01)
        raise RuntimeError(f"complete fresh feedback unavailable: {last}")

    def probe(self):
        q, states = self.wait_feedback(enabled=False)
        version = self.hand.info.firmware_version
        match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
        compatible = bool(match and tuple(map(int, match.groups())) >= (3, 0, 0))
        return {
            "serial_number": self.sn,
            "side": self.side,
            "firmware": version,
            "position_mode_firmware_compatible": compatible,
            "hardware_version": str(self.hand.hw_version().get()),
            "measured_q": q[:, 0].tolist(),
            "ext_states": states,
            "limit_source": self.profile.get("source", str(self.bounds_path)),
            "model_profile": self.profile.get("model", "Wuji Hand 2"),
            "motor_commands_sent": False,
        }

    def send(self, q):
        self.publisher.send(
            [self.sdk.JointCommand(position=float(x), velocity=0.0, effort=0.0) for x in q]
        )

    def step(self, target, now, require_permit=None):
        if not self.armed:
            raise RuntimeError("not armed")
        self.feedback(now, enabled=True)
        dt = now - self.last_step
        q = self.ramp.step(target, dt)
        if require_permit is not None:
            require_permit()
        self.send(q)
        self.last_step = now
        return q

    def stop(self, emergency=True):
        errors = []
        barrier = None
        confirmed_seq = None
        if self.armed:
            for name in (("emergency_stop", "disable") if emergency else ("disable",)):
                try:
                    getattr(self.hand, name)()
                except Exception as e:
                    errors.append(name + ": " + str(e))
            try:
                # Discard the host queue after both RPCs have returned. The next
                # observed device frame is a fence, never the confirmation itself.
                self.diags.read_new(time.monotonic())
                deadline = time.monotonic() + 3
                confirmed = False
                while time.monotonic() < deadline:
                    d = self.diags.read_new(time.monotonic())
                    if d is not None:
                        if barrier is None:
                            barrier = self.diags.seq
                        else:
                            ordered(
                                d.joints,
                                ("error_code_current",),
                                self.sdk.WujiHand2.nid_to_joint_index,
                            )
                            if all(e.status_word.ext_state in (1, 3) for e in d.joints):
                                confirmed_seq = self.diags.seq
                                confirmed = True
                                break
                    time.sleep(0.01)
                if not confirmed:
                    errors.append("no fresh all-Ready/Stopped frame after stop")
            except Exception as e:
                errors.append("stop readback: " + str(e))
        # Keep an uncertain stop eligible for another real stop/readback attempt.
        self.armed = bool(errors)
        if self.original_effort is not None and not errors:
            try:
                self.hand.effort_limit().set(self.original_effort)
                if not np.allclose(self.hand.effort_limit().get(), self.original_effort):
                    errors.append("effort restore readback mismatch")
            except Exception as e:
                errors.append("effort restore: " + str(e))
        self.stop_receipt = {
            "stop_confirmed": not errors,
            "errors": errors,
            "post_command_fence_seq": barrier,
            "confirmed_seq": confirmed_seq,
        }
        if not errors:
            self.original_effort = None
        return self.stop_receipt

    def close(self):
        result = self.stop()
        for stream in (self.states, self.diags):
            stream.sub.close()
        if self.publisher is not None:
            self.publisher.close()
        self.hand.disconnect()
        return result

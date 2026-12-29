"""Unified PICO input callback serving body teleoperation and independent Wuji2 hand workers."""

import json
import os
from pathlib import Path
import time

import msgpack
import numpy as np
import zmq

from source_gate import BodyFeedback, SourceGate
from stream import Sender
from supervisor import Sample

BUTTONS = ("primaryButton", "secondaryButton", "menuButton", "axisClick")
ANALOG = ("axisX", "axisY", "grip", "trigger")
STICKS = ("axisX", "axisY")
CLUTCH_ON, CLUTCH_OFF = 0.6, 0.15  # right-trigger hand-clutch hysteresis
SIDES = ("left", "right")


def body_poses(value):
    joints = (value.get("Body") or {}).get("joints", [])
    if len(joints) != 24:
        return None
    try:
        rows = np.asarray(
            [j["p"].split(",") if isinstance(j["p"], str) else j["p"] for j in joints], dtype=float
        )
        if rows.shape == (24, 7) and np.isfinite(rows).all():
            norms = np.linalg.norm(rows[:, 3:], axis=1)
            if np.all((norms >= 0.8) & (norms <= 1.2)):
                return rows
    except (KeyError, TypeError, ValueError):
        pass
    return None


BLEND_S = 2.0  # auto PLANNER->POSE: body pose eases from standing to live over this


def blend_body(neutral, live, w):
    """Root (joint 0) stays live. Other joints: root-relative rotation/position
    eased from the standing reference toward live. w=1 returns live exactly."""
    if w >= 1.0:
        return live
    from scipy.spatial.transform import Rotation as sRot

    out = live.copy()
    rn, rl = sRot.from_quat(neutral[0, 3:7]), sRot.from_quat(live[0, 3:7])  # x,y,z,w
    jn, jl = sRot.from_quat(neutral[1:, 3:7]), sRot.from_quat(live[1:, 3:7])
    reln, rell = rn.inv() * jn, rl.inv() * jl
    rel = reln * sRot.from_rotvec((reln.inv() * rell).as_rotvec() * w)
    out[1:, 3:7] = (rl * rel).as_quat()
    pn = rn.inv().apply(neutral[1:, :3] - neutral[0, :3])
    pl = rl.inv().apply(live[1:, :3] - live[0, :3])
    out[1:, :3] = live[0, :3] + rl.apply(pn + (pl - pn) * w)
    return out


WRIST_MAX_RAD_S = 4.0  # bare-hand mode only: PICO wrist jumps up to 122 deg/frame
WRISTS = ((20, 18), (21, 19))  # (joint, parent) SMPL L/R wrist


UPPER = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]  # spine1 subtree


def torso_lean(body):
    """Signed pelvis->neck sagittal lean (rad) in PICO's y-up frame, or None."""
    up = np.array([0.0, 1.0, 0.0])
    side = body[2, :3] - body[1, :3]
    side[1] = 0.0
    if np.linalg.norm(side) < 1e-3:
        return None
    side = side / np.linalg.norm(side)
    v = body[12, :3] - body[0, :3]
    a, f = float(v @ up), float(v @ np.cross(side, up))
    return np.arctan2(f, a) if a > 1e-3 else None


def limit_lean(body, cap_deg, base=0.0):
    """Bare-hand mode only. Looking down at the hands makes PICO report a large
    torso lean (seen ~18-20 deg; robot torso then leans 22-31 deg and steps
    forward). Soft-cap the pelvis->neck sagittal lean at cap*tanh(lean/cap) by
    rotating the whole upper-body subtree about the pelvis; arm poses relative
    to the torso, the pelvis and the legs are unchanged."""
    if cap_deg >= 90:
        return body
    from scipy.spatial.transform import Rotation as sRot

    up = np.array([0.0, 1.0, 0.0])
    side = body[2, :3] - body[1, :3]
    side[1] = 0.0
    if np.linalg.norm(side) < 1e-3:
        return body
    side /= np.linalg.norm(side)
    fwd = np.cross(side, up)
    v = body[12, :3] - body[0, :3]
    a, f = float(v @ up), float(v @ fwd)
    if a <= 1e-3:
        return body
    lean = np.arctan2(f, a)
    cap = np.radians(cap_deg)
    # Relative to the operator's own upright posture at authorization.
    target = base + (cap * np.tanh((lean - base) / cap) if cap > 0 else 0.0)
    if abs(target - lean) < 1e-4:
        return body
    cur = up * np.cos(lean) + fwd * np.sin(lean)
    tgt = up * np.cos(target) + fwd * np.sin(target)
    axis = np.cross(cur, tgt)
    if np.linalg.norm(axis) < 1e-9:
        return body
    rc = sRot.from_rotvec(axis / np.linalg.norm(axis) * abs(target - lean))
    out = body.copy()
    out[UPPER, 3:7] = (rc * sRot.from_quat(body[UPPER, 3:7])).as_quat()
    out[UPPER, :3] = body[0, :3] + rc.apply(body[UPPER, :3] - body[0, :3])
    return out


class WristLimiter:
    """Rate-limit wrist local rotations in bare-hand mode; pass-through in controller mode."""

    def __init__(self):
        self.prev = None
        self.stamp = None

    def __call__(self, body, stamp_ns, limit):
        from scipy.spatial.transform import Rotation as sRot

        g = sRot.from_quat(body[:, 3:7])
        cur = [g[p].inv() * g[j] for j, p in WRISTS]
        out = body
        if limit and self.prev is not None:
            dt = min(0.05, max(0.0, (stamp_ns - self.stamp) * 1e-9))
            step = WRIST_MAX_RAD_S * dt
            out = body.copy()
            for k, (j, p) in enumerate(WRISTS):
                delta = (self.prev[k].inv() * cur[k]).as_rotvec()
                angle = np.linalg.norm(delta)
                if angle > step:
                    cur[k] = self.prev[k] * sRot.from_rotvec(delta * (step / angle))
                    out[j, 3:7] = (g[p] * cur[k]).as_quat()
        self.prev, self.stamp = cur, stamp_ns
        return out


class AtomicPicoReader:
    def __init__(self, max_queue_size=15, sdk=None):
        if sdk is None:
            import xrobotoolkit_sdk as sdk
        self.sdk = sdk
        self.controls = self.pause_latched = False
        self.axes_live = False
        self.packet, self.latest, self.raw = {}, None, b"{}"
        self.last_observed = None
        self.sample = Sample(-1, 0.0, "unknown")
        self.stamp = self.seq = self.rx = 0
        self.selected = os.environ.get("WUJI_SIDES", "left,right").split(",")
        self.controls_raw = {}
        self.report_at = 0.0
        self.neutral_body = None
        self.blend_start = None
        self.wrist = WristLimiter()
        self.lean_cap = float(os.environ.get("WUJI_LEAN_MAX_DEG", "5"))
        self.lean_base = 0.0
        self._teleop_xr_hub = None
        self._teleop_xr_pub = None
        xr_endpoint = os.environ.get("XVI_TELEOP_XR_BUS_ENDPOINT", "").strip()
        if xr_endpoint:
            try:
                from xvi_teleop.core.bus import SharedXrSdkHub, XrSnapshotPublisher

                self._teleop_xr_hub = SharedXrSdkHub()
                self._teleop_xr_pub = XrSnapshotPublisher(xr_endpoint)
            except Exception as exc:
                print(f"[xvi_teleop] XR bus disabled ({exc})", flush=True)
                self._teleop_xr_hub = None
                self._teleop_xr_pub = None

    def start(self):
        pass

    def stop(self):
        if self._teleop_xr_pub is not None:
            try:
                self._teleop_xr_pub.close()
            except Exception:
                pass
            self._teleop_xr_pub = None

    def clear_disconnect(self):
        pass

    @property
    def disconnected(self):
        return False

    def refresh(self, report_ready=True):
        raw = self.sdk.get_input_snapshot_json() or "{}"
        encoded = raw.encode() if isinstance(raw, str) else raw
        if encoded == self.last_observed:
            return False
        pkt = json.loads(encoded)
        self.last_observed = encoded
        v = pkt.get("value") or {}
        seq, rx, stamp = (
            pkt.get("seq", 0),
            pkt.get("received_monotonic_ns", 0),
            v.get("timeStampNs", 0),
        )
        if stamp == self.stamp and self.seq and seq >= self.seq:
            # Duplicate device frame: reuse the original receive time until its lease ends.
            return False
        self.raw, self.packet = encoded, pkt
        body = body_poses(v)
        advanced = seq > self.seq and rx > self.rx and stamp > self.stamp
        previous = self.stamp
        self.seq, self.rx, self.stamp = seq, rx, stamp
        c = v.get("Controller") or {}
        self.controls_raw = c
        src = {1: "controller", 2: "hands"}.get(v.get("Input"), "unknown")
        if (v.get("Head") or {}).get("handMode", v.get("Input")) != v.get("Input"):
            src = "unknown"
        valid_controller = all(
            isinstance(c.get(s), dict)
            and all(isinstance(c[s].get(k), (bool, int)) and c[s][k] in (0, 1) for k in BUTTONS)
            and all(isinstance(c[s].get(k), (float, int)) and np.isfinite(c[s][k]) for k in ANALOG)
            for s in SIDES
        )
        # Neutral requires released buttons and centered sticks; grips/triggers are ignored
        # because fingers rest on grips and the right trigger serves as the hand clutch.
        neutral = (
            valid_controller
            and all(not c[s][k] for s in SIDES for k in BUTTONS)
            and all(abs(c[s][k]) <= 0.15 for s in SIDES for k in STICKS)
        )
        hands = v.get("Hand") or {}
        available = any((hands.get(s + "Hand") or {}).get("isActive") == 1 for s in self.selected)
        self.sample = Sample(
            stamp if advanced else -1,
            rx * 1e-9,
            src,
            body is not None and advanced,
            available,
            valid_controller,
            neutral,
        )
        # Retain the last valid body frame across brief tracking dropouts.
        if self.sample.body_valid:
            if v.get("Input") == 2:
                body = limit_lean(body, self.lean_cap, self.lean_base)
            body = self.wrist(body, stamp, v.get("Input") == 2)
            dt = (stamp - previous) * 1e-9 if previous else 0.0
            self.latest = dict(
                body_poses_np=body,
                timestamp_ns=stamp,
                timestamp_realtime=time.time(),
                timestamp_monotonic=rx * 1e-9,
                dt=dt,
                fps=1.0 / dt if dt > 0 else 0.0,
            )
            from h2wbc_teleop.utils.bounded_capture import capture

            capture("xrt_body_sample", **self.latest)
            if (
                report_ready
                and time.monotonic() - self.report_at >= 5
                and 0 <= time.monotonic() - rx * 1e-9 <= 0.15
            ):
                print(f"[PicoReader] dt_ts: {dt*1000:.2f} ms, source={src}, seq={seq}", flush=True)
                self.report_at = time.monotonic()
        elif (
            report_ready
            and self.sample.controller_valid
            and advanced
            and time.monotonic() - self.report_at >= 5
            and 0 <= time.monotonic() - rx * 1e-9 <= 0.25
        ):
            print(f"[PicoController] live (no body tracking; PLANNER only), seq={seq}", flush=True)
            self.report_at = time.monotonic()
        if self._teleop_xr_hub is not None and self._teleop_xr_pub is not None:
            try:
                headset_pose = None
                get_head_fn = getattr(self.sdk, "get_headset_pose", None)
                if callable(get_head_fn):
                    headset_pose = get_head_fn()
                snap = self._teleop_xr_hub.ingest_pico_packet(
                    pkt,
                    headset_pose_7=headset_pose,
                    body_poses_24x7=body if self.sample.body_valid else None,
                )
                self._teleop_xr_pub.publish(snap)
            except Exception:
                pass
        return True

    def start_blend(self):
        if self.neutral_body is not None:
            self.blend_start = time.monotonic()
            print(
                f"[PICO_HAND_GATE] Blending body from stand to current pose ({BLEND_S:.0f} s)",
                flush=True,
            )

    def get_latest(self):
        if self.latest is None or self.blend_start is None:
            return self.latest
        f = min(1.0, max(0.0, (time.monotonic() - self.blend_start) / BLEND_S))
        if f >= 1.0:
            self.blend_start = None
            return self.latest
        w = f * f * (3.0 - 2.0 * f)
        return {
            **self.latest,
            "body_poses_np": blend_body(self.neutral_body, self.latest["body_poses_np"], w),
        }

    def get_timestamp_ns(self):
        return self.stamp

    def ctrl(self, side, key, default=0.0):
        if not self.controls or (key in ANALOG and not self.axes_live):
            return default
        if side == "right" and key == "trigger":
            return default  # reserved for the hand clutch
        return self.controls_raw.get(side, {}).get(key, default)


def get_abxy_buttons(reader):
    return tuple(
        bool(reader.ctrl(s, k))
        for s, k in (
            ("right", "primaryButton"),
            ("right", "secondaryButton"),
            ("left", "primaryButton"),
            ("left", "secondaryButton"),
        )
    )


def get_controller_inputs(reader):
    return (
        reader.pause_latched or bool(reader.ctrl("left", "menuButton")),
        *(float(reader.ctrl(s, k)) for k in ("trigger", "grip") for s in SIDES),
    )


def get_controller_axes(reader):
    return tuple(float(reader.ctrl(s, k)) for s in SIDES for k in ("axisX", "axisY"))


def get_axis_clicks(reader):
    return tuple(bool(reader.ctrl(s, "axisClick")) for s in SIDES)


def get_menu_buttons(reader):
    return tuple(bool(reader.ctrl(s, "menuButton")) for s in SIDES)


def get_face_buttons(reader):
    a, _, x, _ = get_abxy_buttons(reader)
    return a, x


class ManagerGate:
    def __init__(self, reader, host, port):
        self.reader = reader
        self.gate, self.feedback = SourceGate(), BodyFeedback()
        self.sub = zmq.Context.instance().socket(zmq.SUB)
        self.sub.setsockopt(zmq.CONFLATE, 1)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"h2_debug")
        self.sub.connect(f"tcp://{host}:{port}")
        self.tx = Sender(os.environ["WUJI_STREAM"])
        self.last_reason = None
        self.clutch = False
        self.trig_attempt = None  # (start, peak, engaged) of the current trigger pull
        self.shadow = os.environ.get("WUJI_OPERATOR_MODE") == "shadow"
        self.run = Path(os.environ["WUJI_RUN"])
        self.parent = int(os.environ["WUJI_PARENT_PID"])

    def poll(self, mode):
        if os.getppid() != self.parent:
            raise RuntimeError("launch terminal exited")
        changed = self.reader.refresh()
        now = time.monotonic()
        try:
            message = self.sub.recv(zmq.DONTWAIT)
        except zmq.Again:
            pass
        else:
            try:
                self.feedback.update(msgpack.unpackb(message[len(b"h2_debug") :], raw=False), now)
            except Exception:
                pass
        c = self.reader.controls_raw
        # Hand clutch uses right trigger (press > 0.6, release < 0.15).
        trig = (c.get("right") or {}).get("trigger", 0.0)
        trig = float(trig) if isinstance(trig, (int, float)) and np.isfinite(trig) else 0.0
        if trig > CLUTCH_ON:
            self.clutch = True
        elif trig < CLUTCH_OFF:
            self.clutch = False
        clutch = self.clutch
        # Log peak and hold duration per trigger pull so rejected pulls are diagnosable.
        if trig > 0.3 and self.trig_attempt is None:
            self.trig_attempt = [now, trig, False]
        if self.trig_attempt is not None:
            self.trig_attempt[1] = max(self.trig_attempt[1], trig)
            self.trig_attempt[2] |= clutch
            if trig < CLUTCH_OFF:
                t0, peak, engaged = self.trig_attempt
                print(
                    f"[PICO_HAND_GATE] Right trigger peak {peak:.2f} held {now-t0:.1f} s"
                    f'{"" if engaged else f" (below {CLUTCH_ON} threshold)"}',
                    flush=True,
                )
                self.trig_attempt = None
        abxy = all((c.get(s) or {}).get(k, False) for s in SIDES for k in BUTTONS[:2])
        decision = self.gate.step(
            now,
            self.reader.sample,
            started=mode != "OFF",
            mode=mode,
            clutch=clutch,
            abxy=abxy,
            stationary=self.feedback.stationary(now),
        )
        self.reader.controls = decision.controls
        self.reader.axes_live = decision.axes_live
        self.reader.pause_latched = mode == "POSE_PAUSE" and not decision.controls
        allowed = decision.hands and not decision.stop and mode == "POSE"
        if allowed and not self.shadow:
            allowed = (self.run / "BODY_ACTIVE").exists() and not (self.run / "STOP").exists()
        if changed or allowed or allowed != self.tx.allowed:  # heartbeat while hands own
            self.tx.emit(allowed, self.reader.raw if allowed else b"{}")
        if decision.reason == "hands_pre_authorized" and self.reader.latest is not None:
            # Blend start = operator's controller-holding posture at authorization
            # (matches the robot's PLANNER stance; the ABXY calibration frame does not).
            self.reader.neutral_body = np.array(
                self.reader.latest["body_poses_np"], dtype=float, copy=True
            )
            base = torso_lean(self.reader.neutral_body)
            if base is not None and abs(base) < np.radians(15):
                self.reader.lean_base = float(base)
            print(
                f"[PICO_HAND_GATE] Stand pitch reference {np.degrees(self.reader.lean_base):+.1f} deg; "
                f"bare-hand torso pitch limit {self.reader.lean_cap:g} deg",
                flush=True,
            )
        if decision.reason != self.last_reason:
            print("[PICO_HAND_GATE]", decision.reason, flush=True)
            self.last_reason = decision.reason
        if mode == "OFF" or not changed:
            time.sleep(0.001)
        return decision

    def close(self):
        self.tx.close()
        self.sub.close(0)

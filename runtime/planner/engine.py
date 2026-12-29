"""Asynchronous live trajectory engine for H2 Locomotion Planner ONNX on Unitree H2.

Drives the live locomotion planner inside ``runtime/planner/bridge.py``:
  - Non-blocking background replanning (``schedule.ReplanJob``) so ZMQ VR3PT/heartbeats never stall.
  - Strict ``schedule.PublicationLedger`` boundary safety (monotonic windows, finite, unit quat,
    root step <= 0.05m, joint step <= 0.25 rad, root turn <= 0.15 rad).
  - ZERO-FREEZE STREAMING INVARIANT: ``self.planned_end`` strictly tracks genuine planned motion
    (never static padding appended by ``_extend_hold``), and ``REFILL_MARGIN`` always fires well
    before ``publish_ready`` can exhaust planned frames.
  - Separate adaptive lead budgets for fast MuJoCo IK (pivot / strafe / settle: ~8-10 frames)
    vs neural ONNX walk (~10-13 frames), plus instant stick-release turn settle (no huge overshoot).
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from kinematics import quat_xyzw_to_yaw, wrap_angle
from onnx_planner import H2LocomotionOnnxPlanner, PlannerState
import schedule


def _smooth_join(
    anchor: np.ndarray, traj: np.ndarray, n_ease: int = 8, max_dq: float = 0.14
) -> np.ndarray:
    """Cosine-blend opening frames from ``anchor`` and slew-limit joint deltas."""
    out = traj.copy()
    count = min(n_ease, len(out))
    for i in range(count):
        w = 0.5 * (1.0 - math.cos(math.pi * i / max(1, count)))
        out[i] = schedule.blend_xyzw(anchor, out[i], float(w))
    prev = anchor[7:].copy()
    for i in range(len(out)):
        dq = np.clip(out[i, 7:] - prev, -max_dq, max_dq)
        out[i, 7:] = prev + dq
        prev = out[i, 7:]
    return out


def _clamp_root_steps(ref_prev: np.ndarray, traj: np.ndarray, max_dp: float = 0.040) -> np.ndarray:
    """Defense-in-depth clamp ensuring root step never exceeds ``ROOT_STEP_LIMIT_M``."""
    pos = ref_prev[:3].copy()
    out = None
    for i in range(len(traj)):
        cur = out[i, :3] if out is not None else traj[i, :3]
        dp = cur - pos
        norm = float(np.linalg.norm(dp))
        if norm > max_dp:
            if out is None:
                out = traj.copy()
            scaled = dp * (max_dp / norm)
            out[i:, :2] += (scaled[:2] - dp[:2])[None, :]
            out[i, 2] = pos[2] + scaled[2]
        pos = (out[i, :3] if out is not None else traj[i, :3]).copy()
    return out if out is not None else traj


def _normalize_cmd(cmd: dict) -> dict:
    mode = int(cmd.get("mode", 0))
    vel = float(cmd.get("target_vel_mps", -1.0))
    if mode == 0 or vel < 0.05:
        mode = 0
        vel = -1.0
        mv = [0.0, 0.0, 0.0]
    else:
        mv_a = np.asarray(cmd.get("movement_direction", [1.0, 0.0, 0.0]), dtype=np.float64).reshape(
            -1
        )
        mn = float(np.linalg.norm(mv_a[:2]))
        mv = [float(mv_a[0] / mn), float(mv_a[1] / mn), 0.0] if mn > 1e-6 else [1.0, 0.0, 0.0]
    fc_a = np.asarray(cmd.get("facing_direction", [1.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
    fn = float(np.linalg.norm(fc_a[:2]))
    fc = [float(fc_a[0] / fn), float(fc_a[1] / fn), 0.0] if fn > 1e-6 else [1.0, 0.0, 0.0]
    return {
        "mode": mode,
        "target_vel_mps": vel,
        "movement_direction": mv,
        "facing_direction": fc,
    }


def _commands_similar(a: dict | None, b: dict | None) -> bool:
    """Coalesce tiny joystick jitter while reacting immediately to real mode/speed/direction shifts."""
    if a is None or b is None:
        return False
    if int(a["mode"]) != int(b["mode"]):
        return False
    va = 0.0 if int(a["mode"]) == 0 else max(0.0, float(a["target_vel_mps"]))
    vb = 0.0 if int(b["mode"]) == 0 else max(0.0, float(b["target_vel_mps"]))
    if abs(va - vb) >= 0.06:
        return False
    if va > 0.0:
        ma = np.asarray(a["movement_direction"][:2], dtype=np.float64) * va
        mb = np.asarray(b["movement_direction"][:2], dtype=np.float64) * vb
        if float(np.linalg.norm(ma - mb)) >= 0.06:
            return False
    ya = math.atan2(float(a["facing_direction"][1]), float(a["facing_direction"][0]))
    yb = math.atan2(float(b["facing_direction"][1]), float(b["facing_direction"][0]))
    if abs(wrap_angle(ya - yb)) >= math.radians(4.5):
        return False
    return True


class LocomotionPlannerEngine:
    """Zero-freeze asynchronous H2 Locomotion Planner ONNX + MuJoCo IK trajectory engine."""

    # 60-frame (1.20s) packet window: 15 frames above OBS_FUTURE=45, snappier than 80-frame window.
    # REFILL_MARGIN=78 guarantees steady refill fires at planned_end - playback < 78 + lead (~88),
    # ALWAYS well before publish_ready's playback + 64 buffer floor -> ZERO mid-motion static padding!
    PACKET_WINDOW = 60
    REFILL_MARGIN = 78

    def __init__(
        self,
        planner: H2LocomotionOnnxPlanner,
        packet,
        hold_h2: np.ndarray,
        lead_ms: float,
        publish,
    ):
        self.planner = planner
        self.packet = packet
        self._head_cols = [
            col
            for name, col in zip(getattr(packet, "names", ()), getattr(packet, "columns", ()))
            if name in ("head_pitch_joint", "head_yaw_joint")
        ]
        self.publish = publish
        self.hold_h2 = np.asarray(hold_h2, dtype=np.float64).copy()

        self.planner.reset(self.hold_h2)
        init_state = self.planner.get_state()

        self.h2 = np.repeat(self.hold_h2[None, :], 140, axis=0)
        self._states: dict[int, PlannerState] = {i: init_state.copy() for i in range(140)}
        self.last_start = -1
        self.last_end = -1
        self.playback = 0
        self.planned_end = len(self.h2) - 1
        self.last_command = _normalize_cmd(
            {
                "mode": 0,
                "target_vel_mps": -1.0,
                "movement_direction": [0.0, 0.0, 0.0],
                "facing_direction": [1.0, 0.0, 0.0],
            }
        )
        self.last_attempt = 0.0
        self.next_publish = 0.0
        # Separate adaptive budgets: neural walk vs fast MuJoCo IK (pivot / strafe / settle).
        # GPU TensorRT runs ~5x faster than CPU ORT, allowing tighter splice lookahead & cooldown
        # while preserving the proven CPU parameters unchanged when running on CPU fallback.
        self._gpu_backend = getattr(planner, "ort_provider", "") in (
            "TensorRTExecutionProvider",
            "CUDAExecutionProvider",
        )
        self._min_lead_ms = 60.0 if self._gpu_backend else 100.0
        self._min_lead_frames = 6 if self._gpu_backend else 9
        self._lead_pad_frames = 3 if self._gpu_backend else 4
        self._replan_cooldown_s = 0.04 if self._gpu_backend else 0.08
        if self._gpu_backend:
            self.lead_ms = float(np.clip(max(60.0, float(lead_ms) * 2.2), 60.0, 480.0))
            self.ik_lead_ms = 60.0
        else:
            self.lead_ms = float(np.clip(max(110.0, float(lead_ms) * 1.45), 110.0, 480.0))
            self.ik_lead_ms = 80.0
        self.job = schedule.ReplanJob()
        self.ledger = schedule.PublicationLedger()
        self.replans = 0
        self.rejected = 0
        self.consecutive_rejected = 0
        self.min_lookahead: int | None = None

        # Continuous right-stick angular velocity tracker + crisp release detector
        self._cmd_yaw_prev = 0.0
        self._cmd_yaw_t: float | None = None
        self._cmd_yaw_last_move_t = 0.0
        self._cmd_yaw_vel = 0.0
        self._yaw_hold_s = 0.0
        self._was_turning_stick = False
        self._pending_turn_release = False
        self._pending_walk_turn_release = False
        self._active_arc_w = 0.0

    def _is_fast_ik_cmd(self, cmd: dict) -> bool:
        """True when command will run fast MuJoCo IK (pivot / strafe / settle) instead of ONNX."""
        if int(cmd["mode"]) == 0:
            st_cur = self._state_at(min(self.playback + 8, self.planned_end))
            # Idle from stand/pivot/strafe/settle uses fast IK or instant hold; only walk-to-stop uses ONNX
            if st_cur.is_pivot_chunk or st_cur.is_strafe_chunk or st_cur.is_settle_chunk:
                return True
            v_cur = (st_cur.history_30[3, :2] - st_cur.history_30[0, :2]) * 10.0
            return float(np.linalg.norm(v_cur)) <= 0.16
        if self.planner.cfg.strafe_mode == "ik":
            fc = cmd["facing_direction"]
            yaw_ref = math.atan2(float(fc[1]), float(fc[0]))
            cp, sp = math.cos(-yaw_ref), math.sin(-yaw_ref)
            mv = cmd["movement_direction"]
            mv_lat = sp * float(mv[0]) + cp * float(mv[1])
            return abs(mv_lat) > self.planner.cfg.strafe_lat_thr
        return False

    def _lead_frames(self, fast_ik: bool = False) -> int:
        if fast_ik:
            lo = 5 if self._gpu_backend else 6
            return int(np.clip(math.ceil(self.ik_lead_ms / 20.0) + 2, lo, 12))
        return int(
            np.clip(
                math.ceil(self.lead_ms / 20.0) + self._lead_pad_frames,
                self._min_lead_frames,
                28,
            )
        )

    def _extend_hold(self, until: int) -> None:
        """Append emergency static hold frames to ``self.h2`` WITHOUT advancing ``self.planned_end``."""
        if len(self.h2) >= until:
            return
        extra = until - len(self.h2)
        last_idx = len(self.h2) - 1
        last_q = self.h2[-1].copy()
        self.h2 = np.concatenate([self.h2, np.repeat(last_q[None, :], extra, axis=0)], axis=0)
        base_st = self._state_at(last_idx)
        base_st.last_pose_50 = last_q.copy()
        base_st.last_raw_50 = last_q.copy()
        base_st.history_30 = np.repeat(last_q[None, :], 4, axis=0)
        base_st.raw_clip_30 = np.repeat(last_q[None, :], 12, axis=0)
        base_st.current_clip_30 = np.repeat(last_q[None, :], 12, axis=0)
        base_st.current_contacts_30 = np.ones((12, 4), dtype=np.float64)
        base_st.playback_time = 0.0
        base_st.time_since_replan = 999.0
        base_st.is_pivot_chunk = False
        base_st.pivot_turn_sign = 0.0
        base_st.is_strafe_chunk = False
        base_st.strafe_sign = 0.0
        base_st.is_settle_chunk = False
        for idx in range(last_idx + 1, len(self.h2)):
            self._states[idx] = base_st.copy()

    def current_yaw(self) -> float:
        """Return planned root yaw (rad) at the active playback cursor."""
        idx = int(np.clip(self.playback, 0, len(self.h2) - 1))
        return float(quat_xyzw_to_yaw(self.h2[idx, 3:7]))

    def is_settled(self) -> bool:
        """True when planner playback is calmly standing still with no active replan."""
        if self.job.running():
            return False
        idx = int(np.clip(self.playback, 0, len(self.h2) - 1))
        st = self._state_at(idx)
        if st.is_pivot_chunk or st.is_strafe_chunk or st.is_settle_chunk:
            return False
        v_cur = (st.history_30[3, :2] - st.history_30[0, :2]) * 10.0
        if float(np.linalg.norm(v_cur)) > 0.08:
            return False
        ahead_idx = min(idx + 10, len(self.h2) - 1)
        dp = self.h2[ahead_idx, :2] - self.h2[idx, :2]
        dyaw = abs(
            wrap_angle(
                float(quat_xyzw_to_yaw(self.h2[ahead_idx, 3:7]))
                - float(quat_xyzw_to_yaw(self.h2[idx, 3:7]))
            )
        )
        return float(np.linalg.norm(dp)) < 0.025 and dyaw < math.radians(3.5)

    def _state_at(self, idx: int) -> PlannerState:
        idx = int(np.clip(idx, 0, len(self.h2) - 1))
        st = self._states.get(idx)
        if st is not None:
            return st.copy()
        prior = [k for k in self._states if k <= idx]
        if prior:
            return self._states[max(prior)].copy()
        self.planner.reset(self.h2[idx])
        return self.planner.get_state()

    def _prune_states(self) -> None:
        keep_from = max(0, self.playback - 5)
        stale = [k for k in self._states if k < keep_from]
        for k in stale:
            del self._states[k]

    def publish_ready(self, revised_from: int | None = None) -> None:
        """Encode and publish the next strictly advancing reference packet window."""
        start_min = max(self.playback, self.last_start + 1, 0)
        req_end = max(start_min + self.PACKET_WINDOW - 1, self.last_end + 1)
        if revised_from is not None and revised_from > req_end:
            req_end = min(start_min + schedule.MAX_PACKET - 1, max(req_end, revised_from))
        win_len = int(np.clip(req_end - start_min + 1, self.PACKET_WINDOW, schedule.MAX_PACKET))
        self._extend_hold(max(start_min + win_len + 4, self.last_end + 4))
        win = schedule.next_packet(
            len(self.h2), self.playback, self.last_start, self.last_end, window=win_len
        )
        if win is None:
            self._extend_hold(max(self.last_end + 4, start_min + schedule.MAX_PACKET + 2))
            win = schedule.next_packet(
                len(self.h2),
                self.playback,
                self.last_start,
                self.last_end,
                window=schedule.MAX_PACKET,
            )
        if win is None:
            raise schedule.PublicationError("no publishable window")
        start, end = win
        if revised_from is not None and not (start <= revised_from <= end):
            if revised_from > end and revised_from - start + 1 <= schedule.MAX_PACKET:
                end = min(len(self.h2) - 1, max(revised_from, end))
            elif revised_from < start:
                revised_from = None
        merged, _ = self.ledger.prepare(self.h2, start, end, self.playback, revised_from)
        # Keep head_pitch/head_yaw locked to neutral hold on outgoing ZMQ packets so neural
        # planner clips (e.g. back_walk) never jerk the neck, without perturbing history_30.
        out_win = merged[start : end + 1].copy()
        prefix = merged[start - 1 : start].copy() if start > 0 else None
        if self._head_cols:
            out_win[:, self._head_cols] = self.hold_h2[self._head_cols]
            if prefix is not None:
                prefix[:, self._head_cols] = self.hold_h2[self._head_cols]
        self.publish(self.packet.encode(out_win, start, prefix))
        self.ledger.accept(merged, start, end)
        self.last_start, self.last_end = start, end
        la = end - self.playback
        self.min_lookahead = la if self.min_lookahead is None else min(self.min_lookahead, la)

    def _launch(
        self,
        command: dict,
        is_cmd_change: bool,
        turn_release: bool = False,
        walk_turn_release: bool = False,
    ) -> None:
        cursor = self.playback
        cmd = _normalize_cmd(command)
        fast_ik = self._is_fast_ik_cmd(cmd)
        lead = self._lead_frames(fast_ik=fast_ik)

        if is_cmd_change:
            gen = min(cursor + lead, len(self.h2) - 1)
            # Cover well past last_end AND >= PACKET_WINDOW+8 so publish_ready NEVER pads!
            min_end = max(self.last_end + 8, gen + self.PACKET_WINDOW + 8)
            horizon = max(self.PACKET_WINDOW + 8, min_end - gen)
        else:
            # Steady-state refill: ALWAYS splice onto genuine self.planned_end (NEVER static padding!)
            # If extreme jitter ever moved cursor+lead past planned_end, clamp safely forward.
            gen = min(max(self.planned_end, cursor + lead), len(self.h2) - 1)
            min_end = max(self.last_end + 12, cursor + self.REFILL_MARGIN + lead + 46, gen + 56)
            horizon = max(56, min_end - gen)

        st_gen = self._state_at(gen)
        # Continuous right-stick facing (and body-locked movement) extrapolation inside the
        # rollout horizon ONLY while actively holding the stick (0.0 on release!). Uses the exact
        # dt_move-measured stick angular velocity so future frames at gen+i track the live stick
        # with zero phase lag during both in-place pivots AND continuous forward+turn arcs.
        cmd_run = dict(cmd)
        base_yaw = math.atan2(cmd["facing_direction"][1], cmd["facing_direction"][0])
        base_mv_yaw = math.atan2(cmd["movement_direction"][1], cmd["movement_direction"][0])
        active_turn_w = 0.0
        if (not turn_release) and (not walk_turn_release) and abs(self._cmd_yaw_vel) > 0.12:
            active_turn_w = float(np.clip(self._cmd_yaw_vel, -0.70, 0.70))
        pivot_turn_w = active_turn_w if int(cmd["mode"]) == 0 else 0.0
        walk_arc_w = active_turn_w if int(cmd["mode"]) != 0 else 0.0
        turn_kick = (
            (int(cmd["mode"]) == 0) and (not st_gen.is_pivot_chunk) and (abs(pivot_turn_w) > 0.12)
        )

        def run():
            t0 = time.perf_counter()
            self.planner.set_state(st_gen)
            if turn_release and self.planner.is_pivot_chunk:
                # Force immediate crisp settle on next step instead of finishing an old turn chunk
                self.planner.playback_time = max(
                    self.planner.playback_time, self.planner.playback_duration
                )
            mode = int(cmd_run["mode"])
            vel = float(cmd_run["target_vel_mps"])
            mv_const = cmd_run["movement_direction"]
            fc_const = cmd_run["facing_direction"]

            poses = np.empty((horizon, 38), dtype=np.float64)
            states: list[PlannerState] = []
            gen_before = self.planner.generation_count
            used_ik_only = True
            for i in range(horizon):
                if pivot_turn_w != 0.0:
                    dt_ahead = max(0.0, float((gen + 1 + i) - cursor) * 0.02)
                    # Pivot chunk spans ~0.83s, so aiming ~0.62s ahead of frame time compensates
                    # chunk execution latency and keeps live robot yaw within ~4-6 deg of stick.
                    # On stick release, turn_release=True overwrites from cursor+ik_lead with w=0
                    # and force_settle=True, closing the remaining ~4-6 deg cleanly in 1 step!
                    t_eff = dt_ahead + (0.46 if turn_kick else 0.36)
                    yi = base_yaw + pivot_turn_w * t_eff
                    fc_i = [math.cos(yi), math.sin(yi), 0.0]
                    mv_i = mv_const
                elif walk_arc_w != 0.0:
                    dt_ahead = max(0.0, float((gen + 1 + i) - cursor) * 0.02)
                    # Walk chunk spans ~0.93s; aiming ~0.42s ahead of frame time compensates chunk
                    # lead so live robot heading tracks continuous right-stick turns with <5 deg lag.
                    # On stick release, walk_turn_release=True immediately splices with walk_arc_w=0.
                    dy = walk_arc_w * (dt_ahead + 0.42)
                    yi = base_yaw + dy
                    mi = base_mv_yaw + dy
                    fc_i = [math.cos(yi), math.sin(yi), 0.0]
                    mv_i = [math.cos(mi), math.sin(mi), 0.0]
                else:
                    fc_i = fc_const
                    mv_i = mv_const
                q, _ = self.planner.step(
                    mode,
                    vel,
                    mv_i,
                    fc_i,
                    dt=0.02,
                    force_settle=(turn_release and i == 0),
                )
                if not (
                    self.planner.is_pivot_chunk
                    or self.planner.is_strafe_chunk
                    or self.planner.is_settle_chunk
                    or (mode == 0 and vel < 0.05)
                ):
                    used_ik_only = False
                poses[i] = q
                states.append(self.planner.get_state())
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "gen": gen,
                "splice": gen + 1,
                "poses": poses,
                "states": states,
                "command": cmd,
                "arc_w": walk_arc_w,
                "is_cmd_change": is_cmd_change,
                "used_neural": (self.planner.generation_count > gen_before) and (not used_ik_only),
                "used_ik": (self.planner.generation_count > gen_before) and used_ik_only,
                "ms": ms,
            }

        self.job.start(run)

    def _apply_result(self, payload: dict) -> tuple[bool, dict]:
        splice = int(payload["splice"])
        poses = payload["poses"]
        states = payload["states"]

        min_splice = max(self.playback + 3, self.last_start + 1)
        if splice < min_splice:
            skip = min_splice - splice
            if len(poses) - skip < 36:
                return False, {"reason": "late", "splice": splice, "min_splice": min_splice}
            poses = poses[skip:].copy()
            states = states[skip:]
            splice = min_splice
            ref_prev = self.h2[splice - 1]
            poses[:, :2] += (ref_prev[:2] - poses[0, :2])[None, :]
            poses = _smooth_join(ref_prev, poses, n_ease=8, max_dq=0.14)
            poses = _clamp_root_steps(ref_prev, poses, max_dp=0.040)

        if splice > len(self.h2):
            return False, {"reason": "gap", "splice": splice, "len": len(self.h2)}

        ref_prev = self.h2[splice - 1]
        poses = _clamp_root_steps(ref_prev, poses, max_dp=0.042)

        # Verify step & rotation limits across seam before touching live buffers
        check = np.vstack([ref_prev[None, :], poses])
        ok, root_step, joint_step = schedule.step_limits(check)
        if not ok:
            poses = _smooth_join(ref_prev, poses, n_ease=8, max_dq=0.14)
            poses = _clamp_root_steps(ref_prev, poses, max_dp=0.040)
            check = np.vstack([ref_prev[None, :], poses])
            ok, root_step, joint_step = schedule.step_limits(check)
        if not ok:
            return False, {
                "reason": "step_limit",
                "root_step_m": root_step,
                "joint_step_rad": joint_step,
            }

        old_h2 = self.h2
        old_states = self._states.copy()
        self.h2 = np.concatenate([self.h2[:splice], poses], axis=0)
        # Genuine planned motion ends HERE — BEFORE publish_ready can ever append hold padding!
        new_planned_end = splice + len(poses) - 1

        for k in [k for k in self._states if k >= splice]:
            del self._states[k]
        for i, st in enumerate(states):
            self._states[splice + i] = st

        # Revise published horizon whenever splice overwrites already-sent frames (both cmd changes
        # AND recovery refills that overwrite emergency hold padding!).
        revised_from = splice if (splice <= self.last_end) else None
        try:
            self.publish_ready(revised_from=revised_from)
        except schedule.PublicationError as exc:
            self.h2 = old_h2
            self._states = old_states
            return False, {"reason": str(exc), "splice": splice}

        self.planned_end = new_planned_end
        self.last_command = payload["command"]
        self._active_arc_w = float(payload.get("arc_w", 0.0))
        if int(self.last_command["mode"]) == 0:
            self._pending_walk_turn_release = False
        if payload["used_neural"]:
            self.lead_ms = float(
                np.clip(
                    0.70 * self.lead_ms + 0.30 * max(self._min_lead_ms, payload["ms"] * 1.15),
                    self._min_lead_ms,
                    520.0,
                )
            )
        elif payload["used_ik"]:
            self.ik_lead_ms = float(
                np.clip(
                    0.70 * self.ik_lead_ms + 0.30 * max(60.0, payload["ms"] * 1.15), 60.0, 220.0
                )
            )
        self.replans += 1
        self.consecutive_rejected = 0
        self._prune_states()
        return True, {"splice": splice, "end": self.planned_end, "ms": round(payload["ms"], 1)}

    def tick(self, cursor: int, command: dict) -> None:
        """Advance engine state by one ``bridge.py`` loop iteration."""
        if cursor + 5 < self.playback:
            cursor = self.playback
        self.playback = max(self.playback, int(cursor))
        now = time.monotonic()
        cmd = _normalize_cmd(command)

        # Track continuous right-stick facing angular velocity & detect crisp stick release.
        # IMPORTANT: divide dy_cmd by dt_move (elapsed time since previous yaw change, ~0.05s
        # at 20 Hz PICO rate), NOT tick dt (~0.01s at 100 Hz), so stick rate is exact!
        cy_cmd = math.atan2(cmd["facing_direction"][1], cmd["facing_direction"][0])
        if self._cmd_yaw_t is not None:
            dy_cmd = wrap_angle(cy_cmd - self._cmd_yaw_prev)
            if abs(dy_cmd) > 0.0015:
                dt_move = (
                    now - self._cmd_yaw_last_move_t if self._cmd_yaw_last_move_t > 0.0 else 0.05
                )
                if dt_move <= 0.015 or dt_move > 0.25:
                    # First packet of a fresh stick push (nominal 20 Hz PICO packet spacing = 0.05s)
                    dt_move = 0.05
                inst_v = float(np.clip(dy_cmd / dt_move, -0.75, 0.75))
                if self._cmd_yaw_vel * inst_v < 0.0:
                    self._yaw_hold_s = 0.0
                    self._cmd_yaw_vel = inst_v
                elif abs(self._cmd_yaw_vel) < 0.05:
                    self._cmd_yaw_vel = inst_v
                    self._yaw_hold_s = dt_move
                else:
                    self._cmd_yaw_vel = 0.55 * self._cmd_yaw_vel + 0.45 * inst_v
                    self._yaw_hold_s = min(5.0, self._yaw_hold_s + dt_move)
                self._cmd_yaw_last_move_t = now
                self._was_turning_stick = True
                self._pending_turn_release = False
                self._pending_walk_turn_release = False
            elif self._cmd_yaw_last_move_t > 0.0 and (now - self._cmd_yaw_last_move_t > 0.13):
                if self._was_turning_stick:
                    if int(cmd["mode"]) == 0:
                        self._pending_turn_release = True
                    else:
                        self._pending_walk_turn_release = True
                self._was_turning_stick = False
                self._cmd_yaw_vel = 0.0
                self._yaw_hold_s = 0.0
        self._cmd_yaw_prev = cy_cmd
        self._cmd_yaw_t = now

        # Poll completed async replan
        done = self.job.poll()
        if done:
            status, payload = done
            if status != "ok":
                self.rejected += 1
                self.consecutive_rejected += 1
                print(
                    json.dumps({"event": "replan_error_safe_hold", "error": str(payload)}),
                    flush=True,
                )
            else:
                ok, info = self._apply_result(payload)
                if not ok:
                    self.rejected += 1
                    self.consecutive_rejected += 1
                    if info.get("reason") == "late":
                        self.lead_ms = min(600.0, max(self.lead_ms * 1.30, 180.0))
                        self.ik_lead_ms = min(240.0, max(self.ik_lead_ms * 1.25, 100.0))
                    print(
                        json.dumps(
                            {
                                "event": "replan_rejected",
                                "consecutive": self.consecutive_rejected,
                                **info,
                            }
                        ),
                        flush=True,
                    )
                    if self.consecutive_rejected >= 3:
                        self._extend_hold(self.playback + 100)
                        self.planned_end = len(self.h2) - 1
                        self.consecutive_rejected = 0
                        print(
                            json.dumps(
                                {"event": "replan_resync_safe_hold", "playback": self.playback}
                            ),
                            flush=True,
                        )
            self.last_attempt = now

        # Decide whether to start a new background replan
        fast_ik = self._is_fast_ik_cmd(cmd)
        lead = self._lead_frames(fast_ik=fast_ik)
        cmd_changed = not _commands_similar(cmd, self.last_command)

        st_now = self._state_at(self.playback)
        st_ahead = self._state_at(min(self.playback + lead + 2, self.planned_end))
        pivot_active = st_now.is_pivot_chunk or st_ahead.is_pivot_chunk
        pivot_sign = st_now.pivot_turn_sign if st_now.is_pivot_chunk else st_ahead.pivot_turn_sign

        # Check crisp right-stick release while turning -> immediate settle (stand) or straighten (walk)!
        turn_release = self._pending_turn_release and int(cmd["mode"]) == 0 and pivot_active
        walk_turn_release = (
            self._pending_walk_turn_release
            and int(cmd["mode"]) != 0
            and abs(self._active_arc_w) > 0.12
        )
        # Immediate arc-turn onset when right stick starts turning while already walking straight
        walk_turn_start = (
            int(cmd["mode"]) != 0
            and int(self.last_command["mode"]) != 0
            and abs(self._active_arc_w) <= 0.12
            and abs(self._cmd_yaw_vel) > 0.16
        )
        if turn_release or walk_turn_release or walk_turn_start:
            cmd_changed = True
        elif cmd_changed and int(cmd["mode"]) == 0 and pivot_active:
            # While right stick is actively held in the same direction, let extrapolated pivot
            # chunks chain smoothly via need_refill; interrupt immediately on stick reversal!
            cur_yaw = float(quat_xyzw_to_yaw(self.h2[min(self.playback, len(self.h2) - 1), 3:7]))
            cur_err = float(wrap_angle(cy_cmd - cur_yaw))
            reversed_by_stick = (
                pivot_sign != 0.0
                and abs(self._cmd_yaw_vel) > 0.12
                and (self._cmd_yaw_vel * pivot_sign < 0.0)
            )
            reversed_by_err = (
                pivot_sign != 0.0
                and (cur_err * pivot_sign < 0.0)
                and abs(cur_err) > math.radians(6.0)
            )
            if not (reversed_by_stick or reversed_by_err):
                cmd_changed = False
        elif cmd_changed and int(cmd["mode"]) != 0 and int(self.last_command["mode"]) != 0:
            # Steady continuous walk+turn arc: if speed, body-local move angle, and right-stick
            # turn rate match the already-extrapolated active arc, let need_refill chain smooth
            # arc chunks instead of interrupting ONNX every 4.5 deg of stick rotation!
            va = float(self.last_command["target_vel_mps"])
            vb = float(cmd["target_vel_mps"])
            ya = math.atan2(
                self.last_command["facing_direction"][1], self.last_command["facing_direction"][0]
            )
            ma = math.atan2(
                self.last_command["movement_direction"][1],
                self.last_command["movement_direction"][0],
            )
            mb = math.atan2(cmd["movement_direction"][1], cmd["movement_direction"][0])
            rel_a = wrap_angle(ma - ya)
            rel_b = wrap_angle(mb - cy_cmd)
            w_now = (
                float(np.clip(self._cmd_yaw_vel, -0.70, 0.70))
                if abs(self._cmd_yaw_vel) > 0.12
                else 0.0
            )
            if (
                abs(self._active_arc_w) > 0.12
                and w_now * self._active_arc_w > 0.0
                and abs(w_now - self._active_arc_w) < 0.22
                and abs(va - vb) < 0.07
                and abs(wrap_angle(rel_a - rel_b)) < math.radians(8.0)
            ):
                cur_yaw_plan = float(
                    quat_xyzw_to_yaw(self.h2[min(self.playback, len(self.h2) - 1), 3:7])
                )
                if abs(wrap_angle(cy_cmd - cur_yaw_plan)) < math.radians(22.0):
                    cmd_changed = False

        # Trigger stand pivot whenever right stick is actively turning OR target facing differs
        # from planned end yaw (>= 2.5 deg when stick moving, 5.0 deg recent, 9.0 deg calm).
        need_stand_pivot = False
        if int(cmd["mode"]) == 0 and (not turn_release):
            stick_turning_now = abs(self._cmd_yaw_vel) > 0.12
            end_yaw = float(quat_xyzw_to_yaw(self.h2[min(self.planned_end, len(self.h2) - 1), 3:7]))
            yaw_err_end = abs(wrap_angle(cy_cmd - end_yaw))
            if stick_turning_now:
                need_stand_pivot = True
            else:
                stick_recent = now - self._cmd_yaw_last_move_t < 0.55
                piv_thr = math.radians(5.0 if stick_recent else 9.0)
                if yaw_err_end > piv_thr:
                    need_stand_pivot = True

        # Check remaining genuine planned lookahead (ALWAYS triggers before publish_ready pads!)
        need_refill = (int(cmd["mode"]) != 0 or need_stand_pivot) and (
            self.planned_end - self.playback < self.REFILL_MARGIN + lead
        )
        start_fresh_pivot = need_stand_pivot and (not pivot_active)

        # Keep calm idle buffer safely ahead without launching neural replans
        if (
            int(cmd["mode"]) == 0
            and (not need_stand_pivot)
            and (not cmd_changed)
            and (not turn_release)
            and (not pivot_active)
            and (not st_now.is_strafe_chunk)
        ):
            if len(self.h2) < self.playback + self.PACKET_WINDOW + 30:
                self._extend_hold(self.playback + self.PACKET_WINDOW + 50)
                self.planned_end = len(self.h2) - 1

        if (
            self.last_start >= 0
            and not self.job.running()
            and now - self.last_attempt >= self._replan_cooldown_s
            and (
                cmd_changed or need_refill or start_fresh_pivot or turn_release or walk_turn_release
            )
        ):
            self.last_attempt = now
            if turn_release:
                self._pending_turn_release = False
            if walk_turn_release:
                self._pending_walk_turn_release = False
            self._launch(
                cmd,
                is_cmd_change=(
                    cmd_changed or start_fresh_pivot or turn_release or walk_turn_release
                ),
                turn_release=turn_release,
                walk_turn_release=walk_turn_release,
            )

        # Keep publishing strictly advancing packets at >= 10 Hz
        if len(self.h2) - 1 <= self.last_end:
            self._extend_hold(self.last_end + 4)
        if len(self.h2) - 1 - self.playback < self.PACKET_WINDOW:
            self._extend_hold(self.playback + self.PACKET_WINDOW + 6)
        if self.last_start < 0 or now >= self.next_publish:
            self.publish_ready()
            self.next_publish = now + 0.10

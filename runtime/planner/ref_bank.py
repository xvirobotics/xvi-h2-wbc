"""Pre-curated Full-Cycle Phase-Matched H2 Reference Clip Bank (zero PyTorch)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from kinematics import mirror_qpos_xyzw, quat_xyzw_to_yaw


def _inv_transform_xy_yaw(qpos: np.ndarray, tx: float, ty: float, yaw: float) -> np.ndarray:
    out = qpos.copy()
    dx = out[..., 0] - tx
    dy = out[..., 1] - ty
    c, s = math.cos(-yaw), math.sin(-yaw)
    out[..., 0] = c * dx - s * dy
    out[..., 1] = s * dx + c * dy
    sz, cz = math.sin(-0.5 * yaw), math.cos(-0.5 * yaw)
    qx = out[..., 3].copy()
    qy = out[..., 4].copy()
    qz = out[..., 5].copy()
    qw = out[..., 6].copy()
    out[..., 3] = cz * qx - sz * qy
    out[..., 4] = cz * qy + sz * qx
    out[..., 5] = cz * qz + sz * qw
    out[..., 6] = cz * qw - sz * qz
    return out


def _phase_features(clip: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """24D leg phase feature per frame: ``[12 leg joints, 12 leg joint velocities * 0.12]``."""
    leg = clip[:, 7:19].astype(np.float64)
    dleg = np.zeros_like(leg)
    if len(leg) > 1:
        dleg[1:] = (leg[1:] - leg[:-1]) * fps * 0.12
        dleg[0] = dleg[1]
    return np.concatenate([leg, dleg], axis=-1)


class H2FullCycleBank:
    """Runtime phase-matched 30 Hz full-cycle H2 target-pose selector (exact mirror symmetry)."""

    def __init__(self, bank_npz_path: Path | str, neutral_stand_qpos: np.ndarray):
        bank_path = Path(bank_npz_path)
        if not bank_path.is_file():
            raise FileNotFoundError(f"missing curated H2 reference bank: {bank_path}")
        with np.load(bank_path, allow_pickle=False) as data:
            raw = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}

        self.idle_4 = np.repeat(
            np.asarray(neutral_stand_qpos, dtype=np.float64)[None, :], 4, axis=0
        )
        self.clips: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for k, q in raw.items():
            if k.startswith("fwd_") or k.startswith("back_"):
                qm = mirror_qpos_xyzw(q)
                self.clips[k] = [(q, _phase_features(q)), (qm, _phase_features(qm))]
            else:
                self.clips[k] = [(q, _phase_features(q))]

    def select_target_window(
        self,
        ctx_canon: np.ndarray,
        mv_canon: np.ndarray,
        v_mag: float,
        lead_seconds: float,
    ) -> np.ndarray:
        """Select a phase-continuous 4-frame target window ahead of ``ctx_canon[3]``."""
        az = math.degrees(math.atan2(float(mv_canon[1]), float(mv_canon[0])))
        if abs(az) <= 22.5:
            key = "fwd_slow" if v_mag < 0.52 else ("fwd_walk" if v_mag < 0.80 else "fwd_fast")
        elif abs(az) >= 157.5:
            key = "back_slow" if v_mag < 0.52 else ("back_walk" if v_mag < 0.80 else "back_fast")
        elif az <= 67.5:
            key = "dfl_walk" if v_mag < 0.80 else "dfl_fast"
        elif az <= 112.5:
            key = "left_slow" if v_mag < 0.52 else ("left_walk" if v_mag < 0.80 else "left_fast")
        else:
            key = "dbl_walk" if v_mag < 0.80 else "dbl_fast"

        leg_cur = ctx_canon[3, 7:19]
        dleg_cur = (ctx_canon[3, 7:19] - ctx_canon[2, 7:19]) * 30.0 * 0.12
        phi_cur = np.concatenate([leg_cur, dleg_cur], axis=-1)

        dt_frames = max(14, min(32, int(round(lead_seconds * 30.0))))
        best_dist = 1e18
        best_win = None
        for q_clip, phi_clip in self.clips[key]:
            max_start = len(q_clip) - dt_frames - 4
            if max_start <= 2:
                continue
            diffs = phi_clip[1:max_start] - phi_cur[None, :]
            dists = np.sum(diffs * diffs, axis=-1)
            t_best = int(np.argmin(dists)) + 1
            d_best = float(dists[t_best - 1])
            if d_best < best_dist:
                best_dist = d_best
                t_tgt = t_best + dt_frames
                w4 = q_clip[t_tgt : t_tgt + 4].copy()
                y3 = float(quat_xyzw_to_yaw(w4[3, 3:7]))
                best_win = _inv_transform_xy_yaw(w4, float(w4[3, 0]), float(w4[3, 1]), y3)

        return best_win if best_win is not None else self.idle_4.copy()

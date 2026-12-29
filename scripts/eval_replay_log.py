#!/usr/bin/env python3
"""Score Unitree H2 reference motion replay sessions logged by h2_deploy_onnx_ref.

Reads a session directory produced by ``./h2wbc replay`` (``logs/<session>/``),
splits active playback segments by clip name and frame resets, and computes:
  - completion ratio and pass/fail status (>= 95% frames reached without fall)
  - pelvis upright tilt (max / p99 deg) and stumble fraction
  - lower-body (12 leg joints) and upper-body (3 waist + 14 arm joints) MAE/RMSE (rad)
  - peak / p99 ankle roll torque (Nm) and peak motor/MOS temperature (C)

Usage:
  python3 scripts/eval_replay_log.py logs/<session-dir>
  python3 scripts/eval_replay_log.py logs/<session-dir> --json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

# Hardware / MuJoCo 31-DOF motor indices logged in q.csv, ref_q.csv, motor_torque.csv:
#   0..5   Left leg  (hip_pitch, hip_roll, hip_yaw, knee, ankle_roll, ankle_pitch)
#   6..11  Right leg (hip_pitch, hip_roll, hip_yaw, knee, ankle_roll, ankle_pitch)
#   12..14 Waist     (yaw, roll, pitch)
#   15..16 Head/neck (pitch, yaw; excluded from 29-DOF body policy tracking score)
#   17..23 Left arm  (shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)
#   24..30 Right arm (shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)
LOWER_BODY_IDX = list(range(0, 12))
UPPER_BODY_IDX = list(range(12, 15)) + list(range(17, 31))
ANKLE_ROLL_IDX = (4, 10)
FALL_TILT_DEG = 55.0
STUMBLE_TILT_DEG = 15.0
STUMBLE_OMEGA_RAD_S = 3.0
STUMBLE_LOWER_ERR_RAD = 0.35
COMPLETION_THRESHOLD = 0.95


def _load_numeric_csv(path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            rows.append([float(x) for x in row[5:]])
    if not rows:
        return np.zeros((0, 0), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _load_motion_names(path: Path) -> list[str]:
    names: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 6:
                names.append(row[5].strip().strip('"'))
    return names


def _quat_tilt_deg(q_wxyz: np.ndarray) -> np.ndarray:
    """Compute angle (deg) between pelvis local +Z axis and world +Z axis."""
    w = q_wxyz[:, 0]
    x = q_wxyz[:, 1]
    y = q_wxyz[:, 2]
    z = q_wxyz[:, 3]
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    norm = np.where(norm > 1e-8, norm, 1.0)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    # R[2, 2] = 1 - 2*(x^2 + y^2)
    cos_tilt = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return np.degrees(np.arccos(cos_tilt))


def score_session(session_dir: Path) -> dict:
    req = [
        "motion_name.csv",
        "motion_playing.csv",
        "reference_frame.csv",
        "reference_timesteps.csv",
        "q.csv",
        "ref_q.csv",
        "base_quat.csv",
    ]
    missing = [f for f in req if not (session_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required CSV files in {session_dir}: {missing}")

    names = _load_motion_names(session_dir / "motion_name.csv")
    playing = _load_numeric_csv(session_dir / "motion_playing.csv").reshape(-1) > 0.5
    ref_frame = _load_numeric_csv(session_dir / "reference_frame.csv").reshape(-1)
    ref_total = _load_numeric_csv(session_dir / "reference_timesteps.csv").reshape(-1)
    q = _load_numeric_csv(session_dir / "q.csv")
    ref_q = _load_numeric_csv(session_dir / "ref_q.csv")
    base_quat = _load_numeric_csv(session_dir / "base_quat.csv")

    has_omega = (session_dir / "base_ang_vel.csv").is_file()
    omega = _load_numeric_csv(session_dir / "base_ang_vel.csv") if has_omega else None
    has_tau = (session_dir / "motor_torque.csv").is_file()
    tau = _load_numeric_csv(session_dir / "motor_torque.csv") if has_tau else None
    has_temp = (session_dir / "motor_temperature.csv").is_file()
    temp = _load_numeric_csv(session_dir / "motor_temperature.csv") if has_temp else None

    n = min(
        len(names), len(playing), len(ref_frame), len(ref_total), len(q), len(ref_q), len(base_quat)
    )
    if omega is not None:
        n = min(n, len(omega))
    if tau is not None:
        n = min(n, len(tau))
    if temp is not None:
        n = min(n, len(temp))

    names = names[:n]
    playing = playing[:n]
    ref_frame = ref_frame[:n]
    ref_total = ref_total[:n]
    q = q[:n]
    ref_q = ref_q[:n]
    base_quat = base_quat[:n]
    if omega is not None:
        omega = omega[:n]
    if tau is not None:
        tau = tau[:n]
    if temp is not None:
        temp = temp[:n]

    # Segment contiguous playback windows (play == True, same clip, monotonic frame)
    segments: list[tuple[str, int, int]] = []
    seg_start: int | None = None
    seg_name = ""
    for i in range(n):
        non_clips = {"", "stand", "streamed", "planner", "planner_motion", "temporary_motion"}
        if playing[i] and names[i] not in non_clips:
            if seg_start is None:
                seg_start = i
                seg_name = names[i]
            elif names[i] != seg_name or ref_frame[i] + 2.0 < ref_frame[i - 1]:
                segments.append((seg_name, seg_start, i))
                seg_start = i
                seg_name = names[i]
        else:
            if seg_start is not None:
                segments.append((seg_name, seg_start, i))
                seg_start = None
                seg_name = ""
    if seg_start is not None:
        segments.append((seg_name, seg_start, n))

    tilt_all = _quat_tilt_deg(base_quat) if n > 0 else np.zeros(0)
    results = []
    for seg_idx, (clip, s, e) in enumerate(segments, start=1):
        if e - s < 5:
            continue
        frames = ref_frame[s:e]
        totals = ref_total[s:e]
        denom = max(float(np.max(totals)) - 1.0, 1.0)
        completion = float(np.clip(float(np.max(frames)) / denom, 0.0, 1.0))

        tilt = tilt_all[s:e]
        max_tilt = float(np.max(tilt))
        p99_tilt = float(np.percentile(tilt, 99))
        fell = bool(max_tilt > FALL_TILT_DEG)
        completed = bool((completion >= COMPLETION_THRESHOLD) and (not fell))

        err = np.abs(q[s:e] - ref_q[s:e])
        lower_err = err[:, LOWER_BODY_IDX]
        upper_err = err[:, UPPER_BODY_IDX]
        lower_mae = float(np.mean(lower_err))
        lower_rmse = float(math.sqrt(float(np.mean(lower_err * lower_err))))
        upper_mae = float(np.mean(upper_err))
        upper_rmse = float(math.sqrt(float(np.mean(upper_err * upper_err))))

        stumble_mask = (tilt > STUMBLE_TILT_DEG) | (
            np.mean(lower_err, axis=1) > STUMBLE_LOWER_ERR_RAD
        )
        if omega is not None and omega.shape[1] >= 3:
            omega_norm = np.linalg.norm(omega[s:e, :3], axis=1)
            stumble_mask = stumble_mask | (omega_norm > STUMBLE_OMEGA_RAD_S)
        stumble_pct = float(100.0 * np.mean(stumble_mask))

        row: dict = {
            "segment": seg_idx,
            "clip": clip,
            "samples": int(e - s),
            "duration_s": round((e - s) / 50.0, 2),
            "completion_ratio": round(completion, 4),
            "completed": completed,
            "fell": fell,
            "stumble_pct": round(stumble_pct, 2),
            "lower_mae_rad": round(lower_mae, 4),
            "lower_rmse_rad": round(lower_rmse, 4),
            "upper_mae_rad": round(upper_mae, 4),
            "upper_rmse_rad": round(upper_rmse, 4),
            "tilt_p99_deg": round(p99_tilt, 2),
            "tilt_max_deg": round(max_tilt, 2),
        }
        if tau is not None and tau.shape[1] > max(ANKLE_ROLL_IDX):
            ank_tau = np.abs(tau[s:e, ANKLE_ROLL_IDX])
            row["ankle_roll_tau_p99_nm"] = round(float(np.percentile(ank_tau, 99)), 2)
            row["ankle_roll_tau_max_nm"] = round(float(np.max(ank_tau)), 2)
        if temp is not None and temp.shape[1] > 0:
            row["motor_temp_max_c"] = round(float(np.max(temp[s:e])), 1)
            if temp.shape[1] >= 22:
                ank_temp = temp[s:e, [8, 9, 20, 21]]
                row["ankle_roll_temp_max_c"] = round(float(np.max(ank_temp)), 1)
        results.append(row)

    passed = sum(1 for r in results if r["completed"])
    return {
        "session_dir": str(session_dir),
        "total_ticks": int(n),
        "segment_count": len(results),
        "completed_count": passed,
        "segments": results,
    }


def _print_markdown(summary: dict) -> None:
    print(
        f"Session: {summary['session_dir']} ({summary['completed_count']}/{summary['segment_count']} completed)"
    )
    if not summary["segments"]:
        print("No active playback segments found (check motion_playing.csv).")
        return
    print(
        "| # | Clip | Dur(s) | Comp | Pass | Stumble% | Low MAE | Up MAE | Tilt Max° | Ank τ Max (Nm) | Max °C |"
    )
    print("|---:|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|")
    for r in summary["segments"]:
        tau_s = f"{r['ankle_roll_tau_max_nm']:.1f}" if "ankle_roll_tau_max_nm" in r else "-"
        tmp_s = f"{r['motor_temp_max_c']:.1f}" if "motor_temp_max_c" in r else "-"
        print(
            f"| {r['segment']} | {r['clip']} | {r['duration_s']:.2f} | "
            f"{r['completion_ratio'] * 100:.1f}% | {'YES' if r['completed'] else 'NO'} | "
            f"{r['stumble_pct']:.1f}% | {r['lower_mae_rad']:.3f} | {r['upper_mae_rad']:.3f} | "
            f"{r['tilt_max_deg']:.1f} | {tau_s} | {tmp_s} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session_dir", type=Path, help="Path to a logs/<session>/ directory")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = ap.parse_args()
    summary = score_session(args.session_dir)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_markdown(summary)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

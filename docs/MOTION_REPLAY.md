# Reference Motion Replay

Offline whole-body reference motion replay for the **Unitree H2** (31 DoF), with custom clip conversion (`scripts/convert_motion_npy.py`) and replay log scoring via [`./h2wbc eval`](../scripts/eval_replay_log.py).

## 1. Included Clips (`reference/`)

| Clip | Frames (50 Hz) | Duration | Focus |
|---|---:|---:|---|
| `squat` | 437 | 8.74 s | Deep knee/ankle flexion & recovery |
| `lunge` | 412 | 8.24 s | Asymmetric lower-body load transfer |
| `dance` | 514 | 10.28 s | High-cadence dynamic footwork |
| **Total** | **1,363** | **27.26 s** | — |

> `reference/stand/` is an internal 50-frame zero-velocity standing pose used by teleoperation and planner fallback; it is excluded from `--list` and replay scoring.

## 2. Reference Trajectory CSV Schema

Each clip directory (`reference/<clip>/`) contains 50 Hz CSV files with one header row:

| File | Shape | Columns | Units / Convention |
|---|---|---|---|
| `body_pos.csv` | `(T, 3)` | `body_0_x,body_0_y,body_0_z` | `m`, world-frame pelvis position |
| `body_quat.csv` | `(T, 4)` | `body_0_w,body_0_x,body_0_y,body_0_z` | Unit quaternion (`WXYZ`) |
| `body_lin_vel.csv` | `(T, 3)` | `body_0_x,body_0_y,body_0_z` | `m/s`, world-frame pelvis linear velocity |
| `body_ang_vel.csv` | `(T, 3)` | `body_0_x,body_0_y,body_0_z` | `rad/s`, world-frame pelvis angular velocity |
| `joint_pos.csv` | `(T, 31)` | `joint_0..joint_30` | `rad`, IsaacLab 31-DoF joint order |
| `joint_vel.csv` | `(T, 31)` | `joint_0..joint_30` | `rad/s`, IsaacLab 31-DoF joint order |

### 31-Joint Mapping (`configs/h2_joint_order.json` ↔ Hardware/MuJoCo ↔ Unitree SDK2)

| Hardware / MuJoCo Index | Joint Name | IsaacLab CSV Column (`joint_pos.csv` / `joint_vel.csv`) | Unitree SDK2 Motor Index |
|---:|---|---:|---:|
| 0 | `left_hip_pitch_joint` | `joint_0` | 0 |
| 1 | `left_hip_roll_joint` | `joint_3` | 1 |
| 2 | `left_hip_yaw_joint` | `joint_6` | 2 |
| 3 | `left_knee_joint` | `joint_9` | 3 |
| 4 | `left_ankle_roll_joint` | `joint_14` | 4 |
| 5 | `left_ankle_pitch_joint` | `joint_19` | 5 |
| 6 | `right_hip_pitch_joint` | `joint_1` | 6 |
| 7 | `right_hip_roll_joint` | `joint_4` | 7 |
| 8 | `right_hip_yaw_joint` | `joint_7` | 8 |
| 9 | `right_knee_joint` | `joint_10` | 9 |
| 10 | `right_ankle_roll_joint` | `joint_15` | 10 |
| 11 | `right_ankle_pitch_joint` | `joint_20` | 11 |
| 12 | `waist_yaw_joint` | `joint_2` | 12 |
| 13 | `waist_roll_joint` | `joint_5` | 13 |
| 14 | `waist_pitch_joint` | `joint_8` | 14 |
| 15 | `head_pitch_joint` (Neck Pitch) | `joint_11` | 29 |
| 16 | `head_yaw_joint` (Neck Yaw) | `joint_16` | 30 |
| 17 | `left_shoulder_pitch_joint` | `joint_12` | 15 |
| 18 | `left_shoulder_roll_joint` | `joint_17` | 16 |
| 19 | `left_shoulder_yaw_joint` | `joint_21` | 17 |
| 20 | `left_elbow_joint` | `joint_23` | 18 |
| 21 | `left_wrist_roll_joint` | `joint_25` | 19 |
| 22 | `left_wrist_pitch_joint` | `joint_27` | 20 |
| 23 | `left_wrist_yaw_joint` | `joint_29` | 21 |
| 24 | `right_shoulder_pitch_joint` | `joint_13` | 22 |
| 25 | `right_shoulder_roll_joint` | `joint_18` | 23 |
| 26 | `right_shoulder_yaw_joint` | `joint_22` | 24 |
| 27 | `right_elbow_joint` | `joint_24` | 25 |
| 28 | `right_wrist_roll_joint` | `joint_26` | 26 |
| 29 | `right_wrist_pitch_joint` | `joint_28` | 27 |
| 30 | `right_wrist_yaw_joint` | `joint_30` | 28 |

## 3. Replaying Custom Clips or Evaluating External Policies

To load these reference trajectories in Python or evaluate another Unitree H2 policy against the same clips:

1. **Control Rate & Joint Order**: Run at 50 Hz policy frequency (500 Hz low-level PD) targeting the 31 Unitree H2 joints in hardware/MuJoCo order (`0..5` left leg, `6..11` right leg, `12..14` waist, `15..16` neck, `17..23` left arm, `24..30` right arm).
2. **Minimal Python Reader (Load Clip & Permute IsaacLab → Hardware Order)**:

```python
from pathlib import Path
import numpy as np

# Hardware/MuJoCo index -> IsaacLab CSV column (matches scripts/convert_motion_npy.py)
ISAACLAB_TO_HW = [
    0, 3, 6, 9, 14, 19,
    1, 4, 7, 10, 15, 20,
    2, 5, 8,
    11, 16,
    12, 17, 21, 23, 25, 27, 29,
    13, 18, 22, 24, 26, 28, 30,
]

clip = Path("reference/lunge")
q_ref_hw = np.loadtxt(clip / "joint_pos.csv", delimiter=",", skiprows=1)[:, ISAACLAB_TO_HW]
dq_ref_hw = np.loadtxt(clip / "joint_vel.csv", delimiter=",", skiprows=1)[:, ISAACLAB_TO_HW]
pelvis_pos = np.loadtxt(clip / "body_pos.csv", delimiter=",", skiprows=1)      # (T, 3) m
pelvis_quat = np.loadtxt(clip / "body_quat.csv", delimiter=",", skiprows=1)    # (T, 4) wxyz
pelvis_lin_vel = np.loadtxt(clip / "body_lin_vel.csv", delimiter=",", skiprows=1)  # (T, 3) m/s
pelvis_ang_vel = np.loadtxt(clip / "body_ang_vel.csv", delimiter=",", skiprows=1)  # (T, 3) rad/s
```

3. **Log Format (`h2wbc_log_v1`) Consumed by `./h2wbc eval`**:
   - Either replace `models/h2_wbc/` (matching the multi-encoder ONNX contract), or write a session directory under `logs/<session>/` with the CSVs read by `scripts/eval_replay_log.py`:
     - **Required**: `motion_name.csv`, `motion_playing.csv`, `reference_frame.csv`, `reference_timesteps.csv`, `q.csv`, `ref_q.csv`, `base_quat.csv`.
     - **Optional** (enables angular-velocity stumble, torque, and thermal metrics): `base_ang_vel.csv`, `motor_torque.csv`, `motor_temperature.csv`.
     - **Row layout**: Every CSV has 1 header row followed by 5 metadata columns (`index`, `time_ms`, `ros_time`, `clock_ms`, `step`) plus payload columns starting at column index 5 (`1` column for `motion_name`/`motion_playing`/`reference_frame`/`reference_timesteps`, `4` for `base_quat` `wxyz`, `3` for `base_ang_vel`, `31` for `q`/`ref_q`/`motor_torque` in hardware order, and `62` for `motor_temperature` as `[winding, driver]` per joint).
4. **Score Logs**: Run `./h2wbc eval logs/<session_dir>` (or `--json`).

## 4. Metrics & Thresholds Reported by `./h2wbc eval`

| Metric | Exact Formula / Threshold (`scripts/eval_replay_log.py`) |
|---|---|
| **Completion (`%`) & Pass** | Max `reference_frame / (reference_timesteps - 1)` reached while `motion_playing == 1`. Passes iff completion `>= 95%` and no fall (`max pelvis tilt <= 55°`). |
| **Fall** | Pelvis tilt angle `> 55°` from world `+Z`. |
| **Stumble Fraction** | Share of active frames where pelvis tilt `> 15°`, `‖base_ang_vel‖ > 3.0 rad/s`, or lower-body mean joint error `> 0.35 rad`. |
| **Lower-Body MAE / RMSE (`rad`)** | Joint tracking error across legs: 12 DoF (hardware indices `0..11`). |
| **Upper-Body MAE / RMSE (`rad`)** | Joint tracking error across waist + arms: 17 DoF (hardware indices `12..14` and `17..30`; excludes neck `15..16`). |
| **Pelvis Tilt p99 / Max (`deg`)** | 99th-percentile and peak pelvis upright tilt angle. |
| **Ankle Roll Peak / p99 Torque (`Nm`) & Max Temp (`°C`)** | Peak/p99 `|tau_est|` on hardware indices `(4, 10)` and peak winding/driver temperature across all 31 motors. |

## 5. Real-Robot Replay Verification (`./h2wbc replay`)

The unified C++ runtime (`./h2wbc replay`) passed 24-case golden numerical parity (`action_max_abs_diff = 9.89e-6` on Jetson AGX Thor TensorRT 10.13, `0.0` on x86_64 ORT CPU), logger bit-exactness checks, and continuous real-robot verification on Unitree H2 across all three included clips with default `0.08 rad` ankle roll error clamp and interleaved GPU `PLANNER` walking (118/118 TensorRT replans, 0 rejected, 0 falls):

| Clip | Completion | Lower MAE (rad) | Upper MAE (rad) | Pelvis Tilt Max (deg) | Peak Ankle Torque (Nm) | Max Motor Temp (°C) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `squat` | 100.0% | 0.287 | 0.134 | 15.6° | 6.7 | 48.0 | PASS |
| `lunge` | 100.0% | 0.210 | 0.128 | 11.3° | 7.1 | 46.0 | PASS |
| `dance` | 100.0% | 0.265 | 0.140 | 12.0° | 17.8 | 48.0 | PASS |

Run after each live session:

```bash
./h2wbc eval logs/<session_dir>
./h2wbc eval logs/<session_dir> --json
```

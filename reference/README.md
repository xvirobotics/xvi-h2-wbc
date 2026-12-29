# Reference Motions (Motion Replay + Internal Standing Pose)

## Attribution & License Notice

The motions listed below are Unitree H2 joint trajectories retargeted by XVI Robotics from Motion Data by Bones Studio (https://bones.studio/). They are provided for reference motion replay and are not covered by the MITNC-1.1 or Apache-2.0 licenses of the source code. The original BONES-SEED data is not included; its use is subject to the BONES Motion Capture Dataset License Agreement.

## Included Replay Clips (50 Hz)

| Clip | Source Motion | Frames | Duration | Character / Suggested Test Order |
| --- | --- | ---: | ---: | --- |
| `squat` | `squat_001__A359` | 437 | 8.74 s | Controlled knee/hip flexion and recovery (1st) |
| `lunge` | `forward_lunge_R_001__A359` | 412 | 8.24 s | Asymmetric stance and weight transfer (2nd) |
| `dance` | `dance_in_da_party_001__A464` | 514 | 10.28 s | Dynamic rhythm, higher ankle torque peaks (3rd) |

Total reference clip duration: **1,363 frames (27.26 s)** at 50 Hz.

> `stand/` is an internal 50-frame static standing pose (zero velocity) used for teleop initialization and planner error fallback. It is excluded from `./h2wbc replay --list` and the gamepad/keyboard Prev/Next cycle.

## Motion CSV Directory Format

Each clip directory under `reference/<clip>/` contains 50 Hz CSV files with one header row:

| File | Header Columns | Units & Convention |
| --- | --- | --- |
| `joint_pos.csv` | `joint_0..joint_30` (31 floats) | `rad`, IsaacLab joint order (`configs/h2_joint_order.json`) |
| `joint_vel.csv` | `joint_0..joint_30` (31 floats) | `rad/s`, IsaacLab joint order |
| `body_pos.csv` | `body_0_x,body_0_y,body_0_z` | `m`, world-frame pelvis position |
| `body_quat.csv` | `body_0_w,body_0_x,body_0_y,body_0_z` | Unit quaternion in **WXYZ** order |
| `body_lin_vel.csv` | `body_0_x,body_0_y,body_0_z` | `m/s`, world-frame pelvis linear velocity |
| `body_ang_vel.csv` | `body_0_x,body_0_y,body_0_z` | `rad/s`, world-frame pelvis angular velocity |

## 31-Joint Order Mapping (IsaacLab ↔ Hardware/MuJoCo ↔ Unitree SDK2)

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

Convert additional `(T, 75)` MuJoCo-order `.npy` clips into this format:

```bash
python3 scripts/convert_motion_npy.py path/to/clip.npy --out reference
```

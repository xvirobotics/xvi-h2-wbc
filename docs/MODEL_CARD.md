# Model Card — XVI H2 Whole-Body Control (`v1.0`)

## Overview

This release bundles two real-time neural models for the **Unitree H2** humanoid robot (31 actuated DoF: 12 legs, 3 waist, 2 neck, 14 arms):

| Model | Files | Precision / Runtime | Control Rate | License |
|---|---|---|---|---|
| **H2 WBC Multi-Encoder Policy** | `models/h2_wbc/{encoder_motion,encoder_pose,decoder}.onnx` | TensorRT FP16 (Thor) / ORT FP32 (x86) | 50 Hz | [`MITNC-1.1`](../LICENSE) (XVI original code & weights); upstream NVIDIA C++ runtime Apache-2.0; see [`NOTICE`](../NOTICE) |
| **H2 Locomotion Planner** | `models/planner/h2_locomotion_planner.onnx` | TensorRT FP16 (Thor) / ORT CPU fallback | ~50 Hz replan | [NVIDIA Open Model License](../licenses/NVIDIA-Open-Model-License.txt) |

## Architecture & Interfaces

![XVI H2 WBC System Architecture](assets/architecture.svg)

- **WBC Policy (`models/h2_wbc/`)**:
  - `encoder_motion.onnx` (reference motion / locomotion planner) and `encoder_pose.onnx` (PICO full-body teleoperation) map target commands into a 220-D latent motion token.
  - `decoder.onnx` maps proprioception (`q`, `dq`, base angular velocity, projected gravity, previous action) plus the latent token to 31-DoF joint position targets (PD control in C++20 `h2_deploy_onnx_ref`).
  - Verified numerically by a 24-case golden fixture gate (`./h2wbc prepare`: `< 2e-4` max absolute action difference on TensorRT FP16; `0.0` exact on ORT FP32; bit-exact with logging on/off).
- **Locomotion Planner (`models/planner/`)**:
  - Generates omnidirectional walking, turning, and idle-standing reference kinematics directly in H2 joint space from joystick velocity/yaw commands, smoothly blending into full-body PICO `POSE` over 2.0 s (`A+X`).

## Training Data & Provenance

- Retargeted human motion trajectories derived from the **BONES-SEED** dataset (Motion Data by Bones Studio, <https://bones.studio/>). Raw BONES-SEED files are not redistributed.
- The locomotion planner adapts the [NVIDIA MotionBricks](https://github.com/NVlabs/motionbricks) / NVIDIA GR00T-WholeBodyControl planner foundation and was fine-tuned for Unitree H2 on retargeted BONES-SEED trajectories; see [`NOTICE`](../NOTICE) and [`docs/PROVENANCE.md`](PROVENANCE.md).

## Real-Robot Validation Summary

- **Reference Motion Replay (`reference/`)**: 3 bundled trajectories totaling 27.26 s @ 50 Hz (`squat`, `lunge`, `dance`), all completed at 100.0% on Unitree H2 via unified `./h2wbc replay` with interleaved GPU `PLANNER` walking (118/118 TensorRT replans, 0 rejected, 0 falls, max motor temp `48.0 °C`). See [`docs/MOTION_REPLAY.md`](MOTION_REPLAY.md) for per-clip metrics.
- **Full-Stack Teleoperation**: `teleop body`, `teleop holo`, and `teleop wuji-holo live` passed on **Unitree H2-Plus (Jetson AGX Thor, TensorRT FP16)** with zero falls and max motor temp `43.0–45.0 °C`.
- **ONNX Runtime CPU Fallback (`x86_64` H2 PC2 / No TensorRT)**: Verified numerically at `0.0` exact max diff across all 24 golden fixtures (`./h2wbc prepare --backend ort`) and in live ZMQ planner replay (`CPUExecutionProvider`). Earlier H2 real-robot runs validated ONNX CPU inference; v1.0 unified hardware runs were executed on H2-Plus (Thor TensorRT).

## Known Limitations & Safety Guardrails

1. **Ankle Roll Stance Bias (Mandatory Clamp)**: Across two physical H2 units, this policy exhibits a persistent stance bias on the left ankle roll joint (index 4). Without clamping, sustained stall torque heated the motor up to **127 °C**; keeping the default `H2WBC_ANKLE_ROLL_ERR_CLAMP_RAD=0.08` (`configs/control_env.json`, applied symmetrically to both ankle roll joints, indices 4 and 10) kept motor temperatures at **≤ 43 °C** across four clamped real-robot teleoperation sessions (3–30 min, zero falls) and **≤ 48 °C** across a full unified motion replay pass (zero falls). **Do not disable this clamp when running the released weights.**
2. **NaN / Inf Protection**: Compiled with `-fno-finite-math-only` so every `std::isfinite` / `std::isnan` guard on policy outputs, PICO streams, and joint telemetry remains active under `-O3 -ffast-math`.
3. **35 rad/s Velocity Cutoff**: Transient joint-velocity spikes above 35 rad/s trigger immediate passive damping (`kp=0, kd=8`).
4. **Spoken Thermal & Fault Monitoring**: Onboard `audio_thread` monitors all 31 H2 joints (90 °C trigger / < 85 °C clear, ~5 s cadence) and supports on-demand top-3 temperature readout (`H` in keyboard replay, `F` in teleop).
5. **Out of Scope in v1.0**: Hybrid (joystick legs + tracked upper body) and 6-point sparse whole-body teleoperation are tracked in [`docs/CHANGELOG.md`](CHANGELOG.md) `## Roadmap` and are not enabled in this release.

# Changelog

## v1.0 (2026-12)

Initial release for **Unitree H2-Plus** (full v1.0 hardware-verified on Jetson AGX Thor, JetPack 7.1, TensorRT 10.13) and **Unitree H2** (`x86_64` PC2 / non-TensorRT hosts via automatic ONNX Runtime 1.22.0 CPU fallback).

### Control & Teleoperation

- **Unified C++20 Runtime & CLI (`./h2wbc`)** — TensorRT FP16 (Thor) and ORT CPU (`x86_64`) WBC controller with 24-case golden numerical parity.
- **Motion Replay + Gamepad Planner (`./h2wbc replay`)** — Reference clips (`squat`, `lunge`, `dance`), log scorer (`./h2wbc eval`), and Unitree gamepad `PLANNER ↔ REPLAY` switching.
- **GPU Locomotion Planner** — TensorRT FP16 omnidirectional walking & turning (`0.25–0.70 m/s`, `±0.55 rad/s`) with automatic ORT CPU fallback and neutral head hold.
- **PICO Whole-Body Teleoperation (`./h2wbc teleop body`)** — Smooth 2.0 s `PLANNER ↔ POSE` switching with stale-body controller fallback and frozen-pose guard.
- **Wuji Hand 2 Control (`./h2wbc teleop hands` / `wuji`)** — Controller 0–1 grasp and bare-hand 20-DoF gesture switching with automatic 2.0 s hand-loss release.
- **Holographic Stereo FPV (`./h2wbc holo up` / `teleop holo`)** — Dual-camera HEVC stereo streaming (`2560×1984/eye @ 30 fps`, `MechaPico` ≥ 0.4.4), EEPROM calibration, and IPC head-follow.

### Hardware Safety & Agent Tooling

- **Safety Interlocks** — Universal Unitree `Select` e-stop in all modes, POSIX signal damping exit, `0.08 rad` ankle roll thermal clamp, 35 rad/s velocity cutoff, NaN/Inf guards, 31-joint speaker thermal/fault alerts, and single-owner Wuji hand lock with SIGTERM-only teardown.
- **Agent-Ready Setup** — `AGENTS.md`, 6 modular `skills/`, and motor-free host diagnostics (`./h2wbc check`).

## Roadmap

Planned for **v1.1**:

- [ ] **Sparse 6-Point Teleoperation**
- [ ] **Agentic Simulation**
- [ ] **Hybrid Teleoperation**

# `xvi_teleop` — Holographic Teleoperation Stack for Unitree H2

`runtime/xvi_teleop` implements binocular stereo/mono FPV streaming, loopback
head-tracking IPC, dual Wuji Hand 2 supervision, and an optional Unity telemetry
bridge for Unitree H2.

## Design Principles

1. **Single Physical `rt/lowcmd` Writer — Zero DDS Contention**
   - No `LD_PRELOAD` DDS topic hijacking and no Python process inside the 500 Hz
     `rt/lowcmd` control loop.
   - A standalone, zero-dependency C++20 header (`runtime/xvi_teleop/cpp/head_target_channel.hpp`)
     receives CRC-32-validated 44-byte loopback UDP neck targets directly inside
     `h2_deploy_onnx_ref` (opt-in via `H2WBC_HEAD_CONTROL_MODE=external_ipc`).
   - Enforces Unitree H2 URDF hard bounds (`pitch [-0.5236, 0.83775]` rad,
     `yaw [-1.7453, 1.7453]` rad), bumpless engagement, time-optimal velocity and
     acceleration braking envelopes, and a `150 ms` monotonic watchdog that brakes
     and holds **only** the neck without dropping whole-body WBC control.
2. **Binocular Holographic Stereo (`RPS2` Wire-Compatible)**
   - Wire-compatible with the PICO `MechaPico` (≥ 0.4.4) headset client
     (`MECHA_VIDEO_CAPABILITIES`, `AUDIO_SESSION`, `OPEN_CAMERA`, `RPS2` frames
     under `realpilot.stereo/3` and `realpilot.raw-stereo/1`).
   - Enforces RFC1918 CIDR subnet allowlists, anti-SSRF peer verification
     (`request["ip"] == peer`), bounded eye-skew pairing, and honest
     `calibration_verified` / `exposure_sync_verified` flags.
3. **Independent Dual-Hand Wuji Hand 2 Control**
   - SHA-256-verified `70% -> 100%` general grasp synergy profile with
     configurable per-joint slew-rate limiting (default `3.0 rad/s` in H2 presets,
     `0.5 rad/s` conservative fallback in `HandConfig`).
   - Left and right hands are supervised independently: if one hand is offline,
     the other continues operating cleanly.
4. **Optional PICO Unity Telemetry Bridge + Drop-In C# SDK**
   - Streams versioned `xvi.teleop-state/1` snapshots (`body`, `head`, `hands`,
     `holographic`, `xr`, `safety`) at 25 Hz over WebSocket (`/ws/teleop`,
     bound to `127.0.0.1:26800` by default) and accepts allowlisted safe RPCs
     (`neck_recenter`, `neck_hold`, `neck_resume`, `set_hand_profile`).
   - Reference C# client: `runtime/xvi_teleop/unity_sdk/XviTeleopClient.cs`.
5. **Dynamic Policy Discovery**
   - `H2WbcAdapter` discovers active policy metadata dynamically from
     `configs/manifest.json` with no hardcoded checkpoint filenames.

## Quickstart

```bash
# 1. Inspect host readiness and validate configuration
./h2wbc holo doctor
./h2wbc holo config validate runtime/xvi_teleop/configs/teleop.example.json

# 2. Preview the Operator Workbench & Unity WebSocket bridge locally (no robot needed)
./h2wbc holo workbench --demo
# Open http://127.0.0.1:26880/  |  Unity WS: ws://127.0.0.1:26800/ws/teleop

# 3. Full Holographic Teleop on Jetson AGX Thor (trusted robot LAN)
./h2wbc holo up full --hands-controller
./h2wbc teleop holo live

# Inspect live status / recenter neck / shut down cleanly
./h2wbc holo status --config configs/xvi-teleop/teleop.h2-full.json
./h2wbc holo neck recenter --port 5588
./h2wbc holo down
```

## Running Tests & Lint

```bash
# C++20 HeadTargetChannel tests (-O3 -ffast-math -fno-finite-math-only)
g++ -std=c++20 -O3 -ffast-math -fno-finite-math-only -Wall -Wextra -Werror \
    -Iruntime/xvi_teleop/cpp runtime/xvi_teleop/cpp/head_target_channel_test.cpp \
    -o /tmp/head_test && /tmp/head_test

# Python offline unit & integration tests
pytest runtime/xvi_teleop/tests -v

# Repository lint & formatting check
./h2wbc lint
```

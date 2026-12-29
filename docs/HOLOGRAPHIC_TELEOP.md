# Holographic Stereo FPV & Head Follow

Dual-camera stereo FPV streaming (`2560×1984/eye @ 30 fps`, HEVC) and 2-DoF neck head-following for **Unitree H2-Plus** with a PICO headset running [`MechaPico` ≥ 0.4.4](PICO_APP.md).

> **Hardware Requirement:** Stereo FPV requires **Unitree H2-Plus** (Jetson AGX Thor + SENSING Astra S56C GMSL2 dual stereo cameras). Standard H2 without Thor stereo cameras does not support stereo FPV. Controller 0–1 grasp (`./h2wbc holo up hands-only`) runs without cameras when **Wuji Hand 2** is fitted.

## Quick Start

After a cold boot, the GMSL2 kernel modules are not loaded by default; prefix the first `holo up` with `XVI_ENABLE_GMSL_LOAD=1` (uses `sudo` to load the factory driver and restart `nvargus-daemon`):

```bash
# 1. Start the holographic stereo + head-follow service (add XVI_ENABLE_GMSL_LOAD=1 after cold boot)
XVI_ENABLE_GMSL_LOAD=1 ./h2wbc holo up full

# 2. Launch the matching teleop controller (pick one)
./h2wbc teleop holo                                             # stereo FPV + head follow + body
./h2wbc holo up full --hands-controller && ./h2wbc teleop holo  # + Wuji Hand 2 controller 0–1 grasp
./h2wbc holo up full && ./h2wbc teleop wuji-holo live           # + Wuji Hand 2 bare-hand gestures

# Hands-only without stereo FPV (Wuji Hand 2 controller 0–1 grasp)
./h2wbc holo up hands-only && ./h2wbc teleop hands

# 3. Stop the holographic / hand daemon cleanly after exiting the controller
./h2wbc holo down
```

### Presets

| Preset | Video Stream | Neck Range | Use Case |
| :--- | :--- | :--- | :--- |
| `safe` | `2560×1984`/eye @ 30 fps, 32 Mbps | `±10°` | First bring-up test |
| `full` | `2560×1984`/eye @ 30 fps, 32 Mbps | pitch `-22°/+38°`, yaw `±70°` | Best image detail (default) |
| `full-fpv` | `1280×992`/eye @ 30 fps, 16 Mbps | same as `full` | Lower bandwidth / congested Wi-Fi |
| `mono-fpv` | `2560×1984` left eye only, 32 Mbps | same as `full` | High detail without stereo depth |
| `hands-only` | None | None | Wuji Hand 2 controller 0–1 grasp only |

Configs live in `configs/xvi-teleop/teleop.h2-<preset>.json`. To record an FPV session or open the local status workbench:

```bash
./h2wbc holo rec start && ./h2wbc holo rec stop   # clips saved to ~/holo_recordings
# Local status UI: http://127.0.0.1:26880 (remote via ssh -L 26880:127.0.0.1:26880)
```

## One-Time Per-Robot Calibration

Factory optical calibration is stored in the camera EEPROM and is **unit-specific** (never copy another robot's calibration file):

```bash
./h2wbc read-eeprom ~/.config/xvi-teleop/stereo-eeprom.bin
PYTHONNOUSERSITE=1 /usr/bin/python3 scripts/stereo_optics_from_eeprom.py \
  ~/.config/xvi-teleop/stereo-eeprom.bin my-h2 106 ~/.config/xvi-teleop/optics-h2-stereo.json
```

See [`skills/stereo-camera/SKILL.md`](../skills/stereo-camera/SKILL.md) for `nvargus-daemon` tuning, relative pitch trim, and troubleshooting, and [`docs/PICO_APP.md`](PICO_APP.md) for `MechaPico` APK installation and headset pairing.

## Safety Invariants

| Invariant | Enforcement Mechanism |
| :--- | :--- |
| **Single `rt/lowcmd` writer** | Python never writes DDS `rt/lowcmd`; `h2_deploy_onnx_ref` is the sole physical motor writer (`HardwareWriterLock` `flock` guards standalone benches) |
| **Body WBC isolation** | `HeadTargetChannel::Step()` is allocation-free, drains `≤ 64` packets, and never faults body control |
| **Stale head watchdog** | `150 ms` monotonic timeout transitions neck to `HOLD_STALE`, braking smoothly to zero velocity inside URDF bounds |
| **Neck joint & speed bounds** | Pitch `[-0.5236, 0.83775]` rad (`+pitch` down), yaw `[-1.7453, 1.7453]` rad (`+yaw` left), `≤ 4 rad/s`, `≤ 16 rad/s²`, `-fno-finite-math-only` finiteness guards |
| **Unified E-stop** | `operator_state.stop` (Unitree gamepad **Select**, `O`, or `Ctrl+C`) commands `kp=0, kd=8` across all 31 motors atomically in `LowCommandWriter()` |
| **Optical & timing honesty** | `calibration_verified` and `exposure_sync_verified` default to `false` and are never inferred or faked |
| **Network isolation** | Control/telemetry sockets (`5556` ZMQ pose, `5557` ZMQ telemetry, `5588` UDP neck IPC, `26800` Unity WS, `26880` web UI) bind to `127.0.0.1` by default. Stereo video (`26706`) binds `0.0.0.0` in FPV presets with RFC1918 CIDR allowlist and anti-SSRF (`request["ip"] == peer`) — **deploy only on a trusted robot LAN**, and set `unity.auth_token` before exposing `26800` beyond loopback |
| **Safe Unity RPC boundary** | WebSocket RPC allowlists only `ping`, `neck_recenter`, `neck_hold`, `neck_resume`, `set_hand_profile` |

## Architecture Overview

The C++ controller only enables external neck targets when launched with `H2WBC_HEAD_CONTROL_MODE=external_ipc`, keeping stereo streaming, hand control, and head tracking decoupled from WBC inference.

```mermaid
flowchart LR
    PICO["PICO Headset (MechaPico)"]
    VID["StereoVideoServer (Argus/NVENC :26706)"]
    HUB["SharedXrSdkHub (ZMQ IPC)"]
    HEAD["HeadTrackingService (50 Hz)"]
    HAND["DualHandSupervisor (Wuji Hand 2)"]
    BODY["Body Teleop Manager (ZMQ :5556)"]
    CTRL["h2_deploy_onnx_ref (Single rt/lowcmd writer, 500 Hz)"]

    VID -->|"HEVC Stereo TCP :26706"| PICO
    PICO -->|"XR Tracking"| HUB
    HUB --> HEAD
    HUB --> HAND
    HUB --> BODY
    HEAD -->|"44B UDP XH2H + CRC32 (127.0.0.1:5588)"| CTRL
    BODY -->|"ZMQ Pose / Planner"| CTRL
```

<details>
<summary><strong>Wire Protocols (Developer Reference)</strong></summary>

### 1. Loopback Head Target IPC (`XH2H` / `XH2T`)

- **Command (`XH2H`, 44 bytes, little-endian, `127.0.0.1:5588`)**:
  `magic(u32="XH2H") | version(u16=1) | mode(u16) | sequence(u64) | session_id(u32) | flags(u32) | pitch(f32) | yaw(f32) | max_speed(f32) | max_accel(f32) | crc32(u32)`
- **Telemetry reply (`XH2T`, 60 bytes, little-endian)**:
  `magic(u32="XH2T") | version(u16=1) | state(u16) | active_seq(u64) | rx_valid(u32) | rx_rejected(u32) | watchdog_trips(u32) | age_ms(u32) | meas_pitch(f32) | meas_yaw(f32) | cmd_pitch(f32) | cmd_yaw(f32) | vel_pitch(f32) | vel_yaw(f32) | crc32(u32)`

### 2. Binocular Stereo Video (`MechaPico` / `RPS2`)

- TCP control (`26706`): `>I` body length + `<I` name length + ASCII name + `<I` payload length + payload.
- Commands: `PING`/`PONG`, `MECHA_VIDEO_CAPABILITIES`, `AUDIO_SESSION`, `OPEN_CAMERA`, `CLOSE_CAMERA`.
- Video stream: `>I4sI` (`8 + len(meta) + len(au)`, `b"RPS2"`, `len(meta)`) + compact JSON + Annex-B all-IDR H.264/HEVC access unit.

### 3. PICO Unity Bridge (`xvi.teleop-state/1` & `xvi.teleop-rpc/1`)

- WebSocket `GET /ws/teleop` (port `26800`): 25 Hz JSON push of `TeleopStateSnapshot` (`body`, `head`, `hands`, `holographic`, `xr`, `safety`) + bidirectional `xvi.teleop-rpc/1` command/ack messages.
- Reference Unity client: `runtime/xvi_teleop/unity_sdk/XviTeleopClient.cs` (loopback `127.0.0.1` by default in H2 presets; set `unity.bind_host` and `unity.auth_token` before binding on LAN).

</details>

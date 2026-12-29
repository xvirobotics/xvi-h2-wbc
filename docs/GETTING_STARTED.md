# Getting Started & Host Setup

## Tested Environment & Prerequisites

| Component | Tested Version / Requirement |
|---|---|
| Robot | Unitree H2-Plus & Unitree H2 (`192.168.123.x` control Ethernet interface) |
| Onboard Compute — **H2-Plus** (v1.0 full hardware-verified) | NVIDIA Jetson AGX Thor, JetPack 7.1, Ubuntu 24.04 (`aarch64`), CUDA 13.0, TensorRT 10.13 FP16 |
| Onboard Compute — **H2 / No TensorRT** (automatic CPU fallback) | `x86_64` Linux PC2 or non-TRT host — ONNX Runtime 1.22.0 CPU FP32 (WBC policy + planner `CPUExecutionProvider`; GMSL2 stereo FPV requires Thor) |
| Git | `git` (no Git LFS required; large ONNX/SO assets download from GitHub Releases via `./h2wbc download`) |
| Python | System Python 3.12 + Miniforge3 (`h2_teleop` env for PICO/SMPL/Wuji Hand 2) |
| Headset & PC Service (teleop) | PICO (tested on PICO 4 Ultra) + XRoboToolkit PC Service v1.0.0 (`libicu70` bundled via `scripts/install_xrt_service.sh`) + `MechaPico` ≥ 0.4.4 |
| Head Stereo Camera (holo FPV) | SENSING Astra S56C (2560×1984/eye) + Unitree factory driver (`~/.Unitree/YUSHU_4A_AGTH_G2Y_7.1`) |
| Dexterous Hands (optional) | Wuji Hand 2 (`192.168.124.x` Ethernet, firmware 3.0.0–3.3.0; `wuji-sdk==2026.11.9` installed from PyPI into `.deps/wuji_sdk`) |

## Step-by-Step Installation (Jetson AGX Thor)

```bash
git clone --recursive https://github.com/xvirobotics/xvi-h2-wbc.git && cd xvi-h2-wbc

# 1. Install apt packages, v1.0 release models, Python envs, nvargus config, and host.env
#    (or download models standalone: ./h2wbc download [--from-dir <offline-dir>])
bash scripts/install_thor.sh

# 2. Edit host.env for THIS robot (never copy serials or calibration from another machine)
#    XVI_WUJI_LEFT_SN / XVI_WUJI_RIGHT_SN / XVI_WUJI_LEFT_IP / XVI_WUJI_RIGHT_IP
#    XVI_XRT_SERVICE_DIR / XVI_HOLO_CALIB_PROFILE

# 3. Build C++ controller, TensorRT FP16 engines, and verify 24-case numerical parity
./h2wbc prepare

# 4. Run read-only host diagnostics
./h2wbc check
```

For `x86_64` hosts (ONNX Runtime CPU):

```bash
bash scripts/install_pc2_x86.sh
./h2wbc prepare --backend ort --skip-dry-run
./h2wbc check
```

If running live PICO teleoperation from an `x86_64` host, obtain the `x86_64` `libPXREARobotSDK.so` and `xrobotoolkit_sdk` wheel from the official [XRoboToolkit PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) v1.0.0 release and pass `XR_X86_DIR=<dir> bash scripts/install_pc2_x86.sh`.

## Offline Release Bundles

Release assets distributed alongside tagged releases allow air-gapped setup on Jetson AGX Thor without external downloads:

- `unitree_sdk2` source snapshot (`74e915b6`, for environments without git submodule access / ZIP downloads)
- `wuji-sdk==2026.11.9` wheel (`cp312` `aarch64` / `x86_64`, pass via `WUJI_SDK_WHEEL=<path>`)
- Release `v1.0` model & runtime bundle (`decoder.onnx`, `encoder_motion.onnx`, `encoder_pose.onnx`, `h2_locomotion_planner.onnx`, `libPXREARobotSDK.so`, plus `SHA256SUMS.txt`; pass via `H2WBC_ASSETS_DIR=<dir>` or `./h2wbc download --from-dir <dir>`)
- ONNX Runtime 1.22.0 (`aarch64` / `x86_64`)
- Planner Python wheel bundle (`.deps/planner`)
- XRoboToolkit PC Service v1.0.0 headless `aarch64` archive + Ubuntu 22.04 `libicu70`
- Official `wuji` CLI binary (MIT)
- `MechaPico` ≥ 0.4.4 headset APK (with SHA-256 checksum)

JetPack 7.1 and Unitree's factory camera driver (`~/.Unitree/YUSHU_4A_AGTH_G2Y_7.1`) remain provided by the robot OS image.

## Known Limitations

- **35 rad/s Safety Cutoff**: Transient encoder spikes above 35 rad/s trigger immediate passive damping by design.
- **H2-Plus (TensorRT) vs. H2 (ONNX Runtime CPU Fallback) Validation**:
  - **Unitree H2-Plus (Jetson AGX Thor, TensorRT FP16)**: Full v1.0 end-to-end real-robot verification passed across `./h2wbc replay` (`squat`, `lunge`, `dance`: 100.0% completion, 0 falls, max 48.0 °C, 118/118 TensorRT replans), `teleop body`, `teleop holo`, and `teleop wuji-holo live` (see [`docs/MOTION_REPLAY.md`](MOTION_REPLAY.md)).
  - **Unitree H2 (`x86_64` PC2 / CPU-only hosts without TensorRT)**: `./h2wbc prepare` automatically falls back to ONNX Runtime CPU (`--backend ort`, `0.0` exact 24-case golden parity) and the locomotion planner automatically falls back to `CPUExecutionProvider` (live ZMQ stress test passed). ONNX CPU inference was hardware-tested on earlier H2 builds, while v1.0 unified real-robot runs were executed on H2-Plus (Thor TensorRT); run `--dry-run` and a harness-protected bring-up first on CPU-only H2 PC2 hosts. GMSL2 stereo camera / NVENC FPV (`holo up full`) requires Jetson AGX Thor.

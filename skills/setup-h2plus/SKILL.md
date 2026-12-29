---
name: setup-h2plus
description: Install and build XVI-H2-WBC on Unitree H2-Plus (Jetson AGX Thor TensorRT) or standard Unitree H2 / non-TensorRT hosts (automatic ONNX Runtime CPU fallback). Use for first-time setup, missing packages, a failed build or preflight, CPU fallback when TensorRT is absent, or when scripts/check_host.py reports a missing base or pico item.
---

# Set up the robot computer (H2-Plus Thor TRT & H2 CPU Fallback)

Run in the repository root. Nothing here moves the robot.

## 0. Choose backend: TensorRT (H2-Plus) vs ONNX Runtime CPU fallback (H2 / no TensorRT)

Run `./h2wbc check` first. `./h2wbc prepare` (`--backend auto`, default) selects the backend automatically:

| Host | Detection | WBC Policy & Planner Backend | Setup Path |
|---|---|---|---|
| **Unitree H2-Plus (Jetson AGX Thor)** | `aarch64` + `NvInfer.h` present | **TensorRT FP16** (GPU) — full v1.0 real-robot verified | Path A below (`scripts/install_thor.sh`) |
| **Standard Unitree H2 (`x86_64` PC2) or any host without TensorRT** | `x86_64` or `NvInfer.h` absent | **ONNX Runtime CPU FP32** (`--backend ort`, automatic fallback; planner uses `CPUExecutionProvider`) | Path B below (`scripts/install_pc2_x86.sh`) |

When degrading to **ONNX Runtime CPU fallback**, always tell the user:
- Both the C++ WBC policy (`0.0` exact 24-case parity) and the locomotion planner (`CPUExecutionProvider`) fall back automatically with no code changes.
- Holographic GMSL2 stereo camera / NVENC FPV (`./h2wbc holo up full`) requires Jetson AGX Thor and is unavailable on CPU-only `x86_64` hosts.
- v1.0 unified hardware validation was run on H2-Plus (Thor TensorRT); ONNX CPU inference was verified on earlier H2 real-robot runs and offline parity/ZMQ replay tests, so treat the first live run on a CPU-only H2 PC2 as a harness-protected bring-up (`--dry-run` first).

## Already on an H2-Plus Thor robot, do not install or change

- JetPack 7.1 with CUDA and TensorRT
- the robot network interface, `192.168.123.x` (exactly one must be up on the robot)
- the head camera driver in `~/.Unitree`

If `scripts/check_host.py` reports the robot NIC or camera driver missing on H2-Plus, stop and tell the user.

## Path A — Unitree H2-Plus (Jetson AGX Thor, TensorRT)

```bash
./h2wbc check                      # 1. what is missing

sudo apt-get install -y zlib1g-dev               # 2. ask first (no git-lfs needed)
sudo apt-get install -y gstreamer1.0-tools gstreamer1.0-plugins-bad python3-gi v4l-utils i2c-tools   # camera only

# 3. Miniforge, only if ~/miniforge3 does not exist
curl -fLo /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash /tmp/miniforge.sh -b -p ~/miniforge3
export PATH="$HOME/miniforge3/bin:$PATH"         # the installer below needs conda on PATH

git submodule update --init --recursive          # 3b. required if cloned without --recursive
scripts/install_thor.sh                          # 4. dependencies, wuji-sdk, model files, Python env, host.env (uses sudo for apt)
scripts/install_xrt_service.sh                   # 5. PICO tracking service, no sudo; skip for replay only
./h2wbc prepare --jobs 4                # 6. build, TensorRT engines, preflight
./h2wbc check                      # 7. every "base" row must be OK
```

`install_xrt_service.sh` exists because the public service package needs ICU 70 libraries that Ubuntu 24.04 lacks.

## Path B — Standard Unitree H2 (`x86_64` PC2) or No-TensorRT CPU Fallback

Use this path whenever TensorRT (`NvInfer.h` / `trtexec`) is not installed or the host is `x86_64`:

```bash
./h2wbc check                                    # confirms "ort_cpu (automatic fallback; no TensorRT)"
git submodule update --init --recursive          # required if cloned without --recursive
bash scripts/install_pc2_x86.sh                  # x86_64 apt deps, ONNX Runtime 1.22.0, planner/wuji deps, host.env
./h2wbc prepare --backend ort --jobs "$(nproc)"  # on offline dev hosts without 192.168.123.x NIC, add --skip-dry-run
./h2wbc check
```

- On an `aarch64` host without TensorRT, run `scripts/install_thor.sh` then `./h2wbc prepare --backend ort --jobs 4` (auto-selected by `./h2wbc prepare`).
- For live PICO teleoperation on `x86_64`, obtain `libPXREARobotSDK.so` and the `xrobotoolkit_sdk` wheel from the official XRoboToolkit PC Service v1.0.0 release and pass `XR_X86_DIR=<dir> bash scripts/install_pc2_x86.sh`.

## No internet on the robot

Get the files elsewhere, copy them over, then:

```bash
ORT_DIR=<dir> DEPS_PREFIX=<dir> PLANNER_DEPS=<dir> WUJI_SDK_WHEEL=<path.whl> H2WBC_ASSETS_DIR=<dir> scripts/install_thor.sh --no-apt
PKG_DIR=<dir> scripts/install_xrt_service.sh
```

The comments at the top of `install_thor.sh` say what each directory must contain.

## `host.env`

Created by the installer; one `KEY=VALUE` per line. `python3 runtime/cli/host.py KEY` prints the value in use.

| Key | When to set |
|---|---|
| `XVI_TELEOP_PYTHON` | conda is not in `~/miniforge3` |
| `XVI_XRT_SERVICE_DIR` | the service is not in `~/apps/roboticsservice` (the plain `.deb` installs to `/opt/apps/roboticsservice`) |
| `XVI_HOLO_CALIB_PROFILE` | see `stereo-camera` |
| `XVI_WUJI_{LEFT,RIGHT}_{SN,IP}` | see `wuji-hand2` |

## Checks without motors

```bash
python3 runtime/cli/launch.py --verify-only      # files match configs/manifest.json
./h2wbc replay --dry-run lunge      # release, preflight and network interface
./h2wbc teleop body check                  # PICO input path (needs the service)
```

## Common failures

| Message | Do |
|---|---|
| `changed release file` | a tracked file was edited: restore it, or `python3 scripts/update_manifest.py` if intended |
| `preflight is stale` | `./h2wbc prepare --keep-engines` |
| `expected one up 192.168.123.x interface` | robot cable or static address; do not invent an address |
| `another deployment controller is already running` | ask the user who started it; do not stop it yourself |
| missing or mismatched release models/assets | `./h2wbc download` (or `./h2wbc download --from-dir <dir>` offline) |
| Python import errors about numpy | a newer numpy in `~/.local` is picked up: set `PYTHONNOUSERSITE=1` |

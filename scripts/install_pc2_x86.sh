#!/usr/bin/env bash
# One-time motor-free host setup on H2 PC2 / x86_64 Linux (Ubuntu 22.04/24.04, CPU ONNX Runtime).
# Idempotent and strictly motor-free. After this completes, run:
#   ./h2wbc prepare --backend ort --skip-dry-run
#
#   scripts/install_pc2_x86.sh            # install apt packages, ORT x64, planner deps, wuji-sdk, conda env
#   scripts/install_pc2_x86.sh --no-apt   # skip apt packages (no sudo or offline)
#
# Offline / local copy overrides:
#   ORT_DIR=<dir>               ONNX Runtime C++ package for x86_64 (include/, lib/libonnxruntime.so*)
#   DEPS_PREFIX=<dir>           prefix with include/{zmq.h,zmq.hpp,msgpack.hpp,nlohmann/json.hpp,boost} and lib/libzmq.so*
#   XR_X86_DIR=<dir>            directory with x86_64 libPXREARobotSDK.so and xrobotoolkit_sdk*.so
#   PLANNER_DEPS=<dir>          packages from scripts/requirements/planner.txt (pip --target layout)
#   WUJI_SDK_WHEEL=<path.whl>   offline wuji_sdk-2026.11.9 x86_64 wheel (SHA-256 verified)
#   H2WBC_ASSETS_DIR=<dir>      offline directory containing v1.0 release ONNX/SO assets
#   H2WBC_RELEASE_URL=<url>     custom base URL for release assets (default: GitHub Release v1.0)
#   PLANNER_ONNX_FILE=<path>    legacy single-file override for h2_locomotion_planner.onnx
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
APT=1
[ "${1:-}" = "--no-apt" ] && APT=0
[ "$(uname -m)" = x86_64 ] || { echo "run on x86_64 Linux host"; exit 1; }

step() { printf '\n== %s\n' "$*"; }

if [ "$APT" = 1 ]; then
  step "apt build dependencies"
  sudo apt-get update
  sudo apt-get install -y build-essential cmake git libeigen3-dev libzmq3-dev cppzmq-dev \
       libmsgpack-dev libboost-dev nlohmann-json3-dev zlib1g-dev python3-pip
fi

step "git submodules (cpp/thirdparty/unitree_sdk2)"
if [ ! -f cpp/thirdparty/unitree_sdk2/CMakeLists.txt ]; then
  if [ -d .git ] || [ -f .git ]; then
    git submodule update --init --recursive cpp/thirdparty/unitree_sdk2 \
      || { echo "submodule init failed; clone with 'git clone --recursive' or populate cpp/thirdparty/unitree_sdk2 from an offline release bundle"; exit 1; }
  else
    echo "missing cpp/thirdparty/unitree_sdk2/CMakeLists.txt (GitHub 'Download ZIP' omits git submodules)."
    echo "Re-clone with 'git clone --recursive https://github.com/xvirobotics/xvi-h2-wbc.git' or use the offline release bundle."
    exit 1
  fi
fi

if [ -n "${DEPS_PREFIX:-}" ]; then
  step "headers/libs from $DEPS_PREFIX -> third_party/deps"
  rm -rf third_party/deps && mkdir -p third_party/deps
  cp -a "$DEPS_PREFIX/include" third_party/deps/
  [ -d "$DEPS_PREFIX/lib" ] && cp -a "$DEPS_PREFIX/lib" third_party/deps/
fi

step "ONNX Runtime (C++, x86_64) -> third_party/onnxruntime"
ORT_VER="${ORT_VER:-1.22.0}"
if [ ! -f third_party/onnxruntime/include/onnxruntime_cxx_api.h ]; then
  mkdir -p third_party
  rm -rf third_party/onnxruntime
  if [ -n "${ORT_DIR:-}" ]; then
    cp -a "$ORT_DIR" third_party/onnxruntime
  elif [ -f /opt/onnxruntime/include/onnxruntime_cxx_api.h ]; then
    cp -a /opt/onnxruntime third_party/onnxruntime
  else
    tmp="$(mktemp -d)"
    curl -fL --retry 3 -o "$tmp/ort.tgz" \
      "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz" \
      || { echo "ONNX Runtime download failed; rerun with ORT_DIR=<onnxruntime-linux-x64-dir>"; exit 1; }
    tar -xzf "$tmp/ort.tgz" -C "$tmp"
    mv "$tmp/onnxruntime-linux-x64-${ORT_VER}" third_party/onnxruntime
    rm -rf "$tmp"
  fi
fi

if [ -n "${XR_X86_DIR:-}" ]; then
  step "x86_64 XRoboToolkit SDK from $XR_X86_DIR -> third_party/xr_x86_64"
  mkdir -p third_party/xr_x86_64
  cp -a "$XR_X86_DIR"/. third_party/xr_x86_64/
fi

step "planner Python deps (system python3, pip --target .deps/planner)"
if [ ! -f .deps/planner/.complete ]; then
  rm -rf .deps/planner
  mkdir -p .deps
  if [ -n "${PLANNER_DEPS:-}" ]; then
    cp -a "$PLANNER_DEPS" .deps/planner
  else
    PIP_BREAK_SYSTEM_PACKAGES=1 /usr/bin/python3 -m pip install --no-deps --target .deps/planner -r scripts/requirements/planner.txt
  fi
  touch .deps/planner/.complete
fi

step "Wuji Hand 2 Python SDK (wuji-sdk==2026.11.9 -> .deps/wuji_sdk)"
if [ ! -f .deps/wuji_sdk/.complete ]; then
  rm -rf .deps/wuji_sdk
  mkdir -p .deps
  if [ -n "${WUJI_SDK_WHEEL:-}" ]; then
    [ -f "$WUJI_SDK_WHEEL" ] || { echo "missing WUJI_SDK_WHEEL=$WUJI_SDK_WHEEL"; exit 1; }
    got="$(sha256sum "$WUJI_SDK_WHEEL" | cut -d' ' -f1)"
    grep -q "sha256:${got}" scripts/requirements/wuji-sdk.txt \
      || { echo "SHA-256 mismatch for $WUJI_SDK_WHEEL ($got not in scripts/requirements/wuji-sdk.txt)"; exit 1; }
    PIP_BREAK_SYSTEM_PACKAGES=1 /usr/bin/python3 -m pip install --no-deps --target .deps/wuji_sdk "$WUJI_SDK_WHEEL"
  else
    PIP_BREAK_SYSTEM_PACKAGES=1 /usr/bin/python3 -m pip install --require-hashes --no-deps --target .deps/wuji_sdk -r scripts/requirements/wuji-sdk.txt
  fi
  touch .deps/wuji_sdk/.complete
fi

step "Release models & runtime assets (SHA-256 verified)"
if [ -n "${PLANNER_ONNX_FILE:-}" ]; then
  [ -f "$PLANNER_ONNX_FILE" ] || { echo "missing PLANNER_ONNX_FILE=$PLANNER_ONNX_FILE"; exit 1; }
  mkdir -p models/planner && cp -f "$PLANNER_ONNX_FILE" models/planner/h2_locomotion_planner.onnx
fi
/usr/bin/python3 scripts/download_models.py

step "teleop Python (conda env h2_teleop)"
TELEOP_PY="$(/usr/bin/python3 runtime/cli/host.py XVI_TELEOP_PYTHON)"
if [ ! -x "$TELEOP_PY" ]; then
  for cand in "$HOME/anaconda3/envs/h2_teleop/bin/python" "$HOME/miniforge3/envs/h2_teleop/bin/python" "$HOME/miniconda3/envs/h2_teleop/bin/python"; do
    if [ -x "$cand" ]; then
      TELEOP_PY="$cand"
      break
    fi
  done
fi
if [ -x "$TELEOP_PY" ]; then
  echo "using $TELEOP_PY"
else
  CONDA_BIN="$(command -v conda || echo "$HOME/anaconda3/bin/conda")"
  [ -x "$CONDA_BIN" ] || { echo "conda not found; install Anaconda/Miniforge or set XVI_TELEOP_PYTHON in host.env"; exit 1; }
  "$CONDA_BIN" env create -f scripts/requirements/teleop-conda-pc2-x86.yml
fi

step "host.env"
if [ ! -f host.env ]; then
  /usr/bin/python3 - <<'PYEOF'
from runtime.cli import host as X
from pathlib import Path
cfg = dict(X.CFG)
for cand in (
    Path.home() / "anaconda3/envs/h2_teleop/bin/python",
    Path.home() / "miniforge3/envs/h2_teleop/bin/python",
    Path.home() / "miniconda3/envs/h2_teleop/bin/python",
):
    if cand.is_file():
        cfg["XVI_TELEOP_PYTHON"] = str(cand)
        break
for xrt in (Path("/opt/apps/roboticsservice"), Path.home() / "apps/roboticsservice"):
    if (xrt / "RoboticsServiceProcess").is_file():
        cfg["XVI_XRT_SERVICE_DIR"] = str(xrt)
        break
lines = ["# Host paths for x86_64 Linux host. Edit as needed."]
lines += [f"{k}={v}" for k, v in cfg.items()]
Path("host.env").write_text("\n".join(lines) + "\n")
print(Path("host.env").read_text())
PYEOF
fi

step "release files"
/usr/bin/python3 -c "from runtime.cli import host as X; X.verify_release(); print('configs/manifest.json: all files, submodules, and models verified')"

step "done. Next: ./h2wbc prepare --backend ort --skip-dry-run"

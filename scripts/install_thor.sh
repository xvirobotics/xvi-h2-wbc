#!/usr/bin/env bash
# One-time host setup on a Jetson AGX Thor (JetPack 7.1 / Ubuntu 24.04 / CUDA 13.0 / TensorRT 10.13).
# Idempotent and motor-free. After this completes, run: ./h2wbc prepare
#
#   scripts/install_thor.sh            # install apt packages, deps, planner model, wuji-sdk, conda env
#   scripts/install_thor.sh --no-apt   # skip apt packages (already installed or no sudo)
#
# Offline / no-sudo local copy overrides:
#   ORT_DIR=<dir>               ONNX Runtime 1.22.0 C++ package for aarch64 (include/, lib/)
#   DEPS_PREFIX=<dir>           prefix with include/{zmq.h,zmq.hpp,msgpack.hpp,nlohmann/json.hpp} and lib/libzmq.so*
#   PLANNER_DEPS=<dir>          packages from scripts/requirements/planner.txt (pip --target layout)
#   WUJI_SDK_WHEEL=<path.whl>   offline wuji_sdk-2026.11.9 cp312 aarch64 wheel (SHA-256 verified)
#   H2WBC_ASSETS_DIR=<dir>      offline directory containing v1.0 release ONNX/SO assets
#   H2WBC_RELEASE_URL=<url>     custom base URL for release assets (default: GitHub Release v1.0)
#   PLANNER_ONNX_FILE=<path>    legacy single-file override for h2_locomotion_planner.onnx
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
APT=1
[ "${1:-}" = "--no-apt" ] && APT=0
[ "$(uname -m)" = aarch64 ] || { echo "run on Jetson AGX Thor (aarch64)"; exit 1; }

step() { printf '\n== %s\n' "$*"; }

if [ "$APT" = 1 ]; then
  step "apt build dependencies"
  sudo apt-get update
  sudo apt-get install -y build-essential cmake git libeigen3-dev libzmq3-dev cppzmq-dev \
       libmsgpack-cxx-dev nlohmann-json3-dev zlib1g-dev python3-pip python3-zmq python3-aiohttp \
       gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
       gstreamer1.0-plugins-bad python3-gi v4l-utils i2c-tools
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
  step "zmq / cppzmq / msgpack / nlohmann-json from $DEPS_PREFIX -> third_party/deps"
  for f in include/zmq.h include/zmq.hpp include/msgpack.hpp include/nlohmann/json.hpp; do
    [ -f "$DEPS_PREFIX/$f" ] || { echo "missing $DEPS_PREFIX/$f"; exit 1; }
  done
  ls "$DEPS_PREFIX"/lib/libzmq.so* >/dev/null
  rm -rf third_party/deps && mkdir -p third_party/deps
  cp -a "$DEPS_PREFIX/include" "$DEPS_PREFIX/lib" third_party/deps/
fi

step "ONNX Runtime 1.22.0 (C++, aarch64) -> third_party/onnxruntime"
ORT_VER=1.22.0
ORT_REF_SHA=0afd69a0ae38c5099fd0e8604dda398ac43dee67cd9c6394b5142b19e82528de
if [ ! -f third_party/onnxruntime/include/onnxruntime_cxx_api.h ]; then
  mkdir -p third_party
  rm -rf third_party/onnxruntime
  if [ -n "${ORT_DIR:-}" ]; then
    cp -a "$ORT_DIR" third_party/onnxruntime
  else
    tmp="$(mktemp -d)"
    curl -fL --retry 3 -o "$tmp/ort.tgz" \
      "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-aarch64-${ORT_VER}.tgz" \
      || { echo "ONNX Runtime download failed; rerun with ORT_DIR=<onnxruntime-linux-aarch64-${ORT_VER}>"; exit 1; }
    tar -xzf "$tmp/ort.tgz" -C "$tmp"
    mv "$tmp/onnxruntime-linux-aarch64-${ORT_VER}" third_party/onnxruntime
    rm -rf "$tmp"
  fi
fi
got="$(sha256sum third_party/onnxruntime/lib/libonnxruntime.so.${ORT_VER} | cut -d' ' -f1)"
[ "$got" = "$ORT_REF_SHA" ] && echo "libonnxruntime matches reference Thor build" || echo "note: libonnxruntime SHA $got differs from reference build"

step "planner Python deps (system python3, pip --target .deps/planner)"
if [ ! -f .deps/planner/.complete ]; then
  rm -rf .deps/planner
  mkdir -p .deps
  if [ -n "${PLANNER_DEPS:-}" ]; then
    /usr/bin/python3 - "$PLANNER_DEPS" <<'PYEOF'
import pathlib, re, sys
have = {re.sub(r"[-_.]+", "_", d.name[: -len(".dist-info")]).lower() for d in pathlib.Path(sys.argv[1]).glob("*.dist-info")}
need = [line.split("#")[0].strip() for line in open("scripts/requirements/planner.txt")]
miss = [r for r in need if r and re.sub(r"[-_.]+", "_", r.replace("==", "-")).lower() not in have]
sys.exit("PLANNER_DEPS lacks: " + ", ".join(miss) if miss else 0)
PYEOF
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

if [ "$APT" = 1 ]; then
  step "nvargus-daemon override.conf (head camera ISP & timeout)"
  if [ ! -f /etc/systemd/system/nvargus-daemon.service.d/override.conf ]; then
    sudo mkdir -p /etc/systemd/system/nvargus-daemon.service.d
    sudo tee /etc/systemd/system/nvargus-daemon.service.d/override.conf >/dev/null <<'NVCONF'
[Service]
Environment="NVCAMERA_NITO_PATH=CONFIG"
Environment="enableCamInfiniteTimeout=1"
NVCONF
    sudo systemctl daemon-reload
    sudo systemctl restart nvargus-daemon || true
  fi
fi

step "stereo camera user systemd unit"
mkdir -p "$HOME/.config/systemd/user"
sed "s|__REPO_ROOT__|$ROOT|g" "$ROOT/scripts/holo/h2-stereo-cams.service.in" > "$HOME/.config/systemd/user/h2-stereo-cams.service"
systemctl --user daemon-reload >/dev/null 2>&1 || true

step "teleop Python (conda env h2_teleop)"
TELEOP_PY="$(/usr/bin/python3 runtime/cli/host.py XVI_TELEOP_PYTHON)"
if [ -x "$TELEOP_PY" ]; then
  echo "using $TELEOP_PY"
else
  command -v conda >/dev/null || { echo "install Miniforge first (https://github.com/conda-forge/miniforge), then rerun"; exit 1; }
  conda env create -f scripts/requirements/teleop-conda.yml
fi

step "host.env"
if [ ! -f host.env ]; then
  /usr/bin/python3 - <<'PYEOF'
from runtime.cli import host as X
lines = ['# Host paths for this machine (see runtime/cli/host.py). Edit as needed.']
lines += [f'{k}={v}' for k, v in X.CFG.items()]
open('host.env', 'w').write('\n'.join(lines) + '\n')
print(open('host.env').read())
PYEOF
fi

XRT_DIR="$(/usr/bin/python3 runtime/cli/host.py XVI_XRT_SERVICE_DIR)"
if [ ! -x "$XRT_DIR/RoboticsServiceProcess" ] || ! ls "$XRT_DIR"/lib/libicuuc.so.70* >/dev/null 2>&1; then
  step "XRoboToolkit PC service + ICU 70 runtime (scripts/install_xrt_service.sh)"
  bash "$ROOT/scripts/install_xrt_service.sh" || echo "WARNING: XRoboToolkit service install skipped/failed; rerun scripts/install_xrt_service.sh"
fi

step "release files"
/usr/bin/python3 -c "from runtime.cli import host as X; X.verify_release(); print('configs/manifest.json: all files, submodules, and models verified')"

step "done. Next: ./h2wbc prepare"

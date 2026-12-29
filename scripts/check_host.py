#!/usr/bin/env python3
"""Read-only readiness report. Changes nothing, needs no sudo, never touches motors or hands.

  python3 scripts/check_host.py            # table
  python3 scripts/check_host.py --json     # for scripts and agents

Each item belongs to a level: base (replay), pico (teleop), camera (holographic view), hands (Wuji Hand2).
Exit code 0 if every item of level "base" is OK. Fix the others only if you use that feature.
"""

import argparse
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys

HOME = pathlib.Path.home()
APT_AARCH64 = {
    "base": "build-essential cmake libeigen3-dev libzmq3-dev cppzmq-dev libmsgpack-cxx-dev "
    "nlohmann-json3-dev zlib1g-dev python3-pip python3-zmq python3-aiohttp",
    "camera": "gstreamer1.0-tools gstreamer1.0-plugins-bad python3-gi v4l-utils i2c-tools",
}
APT_X86_64 = {
    "base": "build-essential cmake libeigen3-dev libzmq3-dev cppzmq-dev "
    "nlohmann-json3-dev zlib1g-dev python3-pip",
}
rows = []


def add(level, item, ok, detail, fix=""):
    rows.append(
        {
            "level": level,
            "item": item,
            "ok": bool(ok),
            "detail": str(detail),
            "fix": "" if ok else fix,
        }
    )


def out(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def pkg(name):
    text = out("dpkg-query", "-W", "-f", "${db:Status-Abbrev} ${Version}", name)
    return text[2:].strip() if text.startswith("ii") else ""


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", default=None, help="repository root (default: parent of scripts/)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    root = pathlib.Path(a.root or pathlib.Path(__file__).resolve().parents[1]).expanduser()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    from runtime.cli import host as X

    arch = platform.machine()
    is_thor = arch == "aarch64"
    has_trt = (
        pathlib.Path("/usr/include/aarch64-linux-gnu/NvInfer.h").is_file()
        or pathlib.Path("/usr/include/x86_64-linux-gnu/NvInfer.h").is_file()
    )
    use_trt = is_thor and has_trt
    setup = "skill setup-h2plus"
    nics = [
        line.split()[1]
        for line in out("ip", "-o", "-4", "addr", "show", "up").splitlines()
        if " 192.168.123." in line
    ]
    if use_trt:
        prepare_cmd = "./h2wbc prepare --jobs 4"
    elif len(nics) == 1:
        prepare_cmd = "./h2wbc prepare --backend ort"
    else:
        prepare_cmd = "./h2wbc prepare --backend ort --skip-dry-run"
    cam, hand = "skill stereo-camera", "skill wuji-hand2"

    # base
    add(
        "base",
        "supported host arch",
        arch in ("aarch64", "x86_64"),
        f"{arch} ({'H2-Plus Thor TensorRT' if use_trt else 'ORT CPU fallback'})",
        "run on Jetson AGX Thor (aarch64) or x86_64 Linux",
    )
    add(
        "base",
        "inference backend",
        True,
        "tensorrt_fp16" if use_trt else "ort_cpu (automatic fallback; no TensorRT)",
        setup,
    )
    if use_trt:
        jp = pkg("nvidia-jetpack")
        add(
            "base",
            "JetPack 7.1",
            jp.startswith("7.1"),
            jp or "not found",
            "other versions are untested",
        )
        add(
            "base",
            "TensorRT trtexec",
            pathlib.Path("/usr/src/tensorrt/bin/trtexec").is_file(),
            "/usr/src/tensorrt/bin",
            setup,
        )
    if is_thor or len(nics) > 0:
        add(
            "base",
            "one 192.168.123.x interface",
            len(nics) == 1,
            nics,
            "robot network cable / static IP",
        )
    apt_map = APT_AARCH64 if is_thor else APT_X86_64
    for level, names in apt_map.items():
        miss = [p for p in names.split() if not pkg(p)]
        add(
            level,
            f"apt packages ({level})",
            not miss,
            "missing: " + " ".join(miss) if miss else "all present",
            "sudo apt-get install -y " + " ".join(miss),
        )
    add(
        "base",
        "unitree_sdk2 submodule",
        (root / "cpp/thirdparty/unitree_sdk2/CMakeLists.txt").is_file(),
        "cpp/thirdparty/unitree_sdk2",
        "git submodule update --init --recursive",
    )
    manifest_dl = json.loads(X.MANIFEST.read_text()).get("downloaded", {})
    miss_dl = [rel for rel in manifest_dl if not (root / rel).is_file()]
    add(
        "base",
        "release models & assets",
        not miss_dl,
        f"{len(manifest_dl)} present" if not miss_dl else f"missing {len(miss_dl)}: {miss_dl[0]}",
        "./h2wbc download",
    )
    add(
        "base",
        "ONNX Runtime",
        (root / "third_party/onnxruntime/lib").is_dir(),
        "third_party/onnxruntime",
        setup,
    )
    add(
        "base",
        "controller built",
        (root / "cpp/target/release/h2_deploy_onnx_ref").is_file(),
        "cpp/target/release",
        prepare_cmd,
    )
    add(
        "base",
        "preflight file",
        X.PREFLIGHT.is_file(),
        X.PREFLIGHT.name,
        prepare_cmd,
    )
    free = shutil.disk_usage(root).free / 1e9
    add("base", "free disk >= 10 GB", free >= 10, f"{free:.0f} GB", "free some space")

    # pico
    add("pico", "teleop Python", os.access(X.TELEOP_PYTHON, os.X_OK), X.TELEOP_PYTHON, setup)
    svc = pathlib.Path(X.XRT_DIR)
    add(
        "pico",
        "XRoboToolkit service",
        (svc / "RoboticsServiceProcess").is_file(),
        svc,
        (
            "scripts/install_xrt_service.sh"
            if is_thor
            else "see docs/GETTING_STARTED.md (x86_64 XRoboToolkit)"
        ),
    )
    if is_thor:
        add(
            "pico",
            "service ICU 70 libraries",
            any((svc / "lib").glob("libicuuc.so.70*")),
            svc / "lib",
            "scripts/install_xrt_service.sh",
        )
    else:
        xr_x86 = root / "third_party/xr_x86_64/libPXREARobotSDK.so"
        add(
            "pico",
            "x86_64 XRoboToolkit SDK",
            xr_x86.is_file(),
            xr_x86,
            "XR_X86_DIR=<dir> bash scripts/install_pc2_x86.sh",
        )

    # camera (Thor onboard GMSL2 only)
    if is_thor:
        drv = pathlib.Path(
            os.environ.get("XVI_GMSL_DRIVER_DIR") or HOME / ".Unitree/YUSHU_4A_AGTH_G2Y_7.1"
        )
        add("camera", "factory camera driver", (drv / "ko/sgcam-gmsl2.ko").is_file(), drv, cam)
        env = out("systemctl", "show", "nvargus-daemon", "-p", "Environment")
        add(
            "camera",
            "nvargus settings",
            "NVCAMERA_NITO_PATH=CONFIG" in env and "enableCamInfiniteTimeout=1" in env,
            env or "unknown",
            cam,
        )
        video = [p for p in ("/dev/video0", "/dev/video1") if pathlib.Path(p).exists()]
        add(
            "camera",
            "/dev/video0 and 1",
            len(video) == 2,
            video,
            "normal after a reboot; run XVI_ENABLE_GMSL_LOAD=1 ./h2wbc holo up",
        )
        calib = pathlib.Path(
            X.CFG.get("XVI_HOLO_CALIB_PROFILE") or HOME / ".config/xvi-teleop/optics-h2-stereo.json"
        ).expanduser()
        add("camera", "this robot's calibration", calib.is_file(), calib, cam)

    # hands
    add(
        "hands",
        "wuji-sdk (2026.11.9)",
        (X.wuji_pkg_dir() / "wuji_sdk").is_dir(),
        X.wuji_pkg_dir(),
        "scripts/install_thor.sh" if is_thor else "scripts/install_pc2_x86.sh",
    )
    for side, sn in (("left", X.WUJI_LEFT_SN), ("right", X.WUJI_RIGHT_SN)):
        add("hands", f"{side} hand serial set", bool(sn), "set" if sn else "empty", hand)
        ip = X.CFG.get(f"XVI_WUJI_{side.upper()}_IP") or os.environ.get(
            f"XVI_WUJI_{side.upper()}_IP", ""
        )
        if ip:
            up = subprocess.run(["ping", "-c1", "-W1", ip], capture_output=True).returncode == 0
            add("hands", f"{side} hand answers", up, ip, hand)

    if a.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(
                f"{'OK  ' if r['ok'] else 'MISS'} {r['level']:7} {r['item']:30} {r['detail']}"
                + (f"  -> {r['fix']}" if r["fix"] else "")
            )
    sys.exit(0 if all(r["ok"] for r in rows if r["level"] == "base") else 1)


if __name__ == "__main__":
    main()

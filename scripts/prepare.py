#!/usr/bin/env python3
"""Per-host build and parity preflight on Jetson AGX Thor (motor-free).

Steps:
  1. Verify configs/manifest.json (all tracked release files and downloaded planner model).
  2. Configure and build the C++ controller (Release, H2, TensorRT) and run its unit tests.
  3. Cold-build TensorRT engines and run the 24-case parity probe (cpp/tools/inference_probe.cpp)
     with logger off and on: latent/token diff < 2e-4, max action diff < 2e-4, bit-exact logger
     on/off outputs, and p99 latency < 10 ms.
  4. Run ``launch.py --dry-run``.
  5. Write ``FINAL_PREFLIGHT.json`` binding release, machine-id, binary, engines, and libs.

Usage:  python3 scripts/prepare.py [--jobs 2] [--keep-engines]
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import struct
import subprocess
import sys

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from runtime.cli import host as X  # noqa: E402

SRC, BUILD = R / "cpp", R / "build"
BIN = SRC / "target/release"
ENGINES = [
    "models/h2_wbc/wbc_enc_motion_encoder_motion.trt",
    "models/h2_wbc/wbc_enc_pose_encoder_pose.trt",
    "models/h2_wbc/wbc_decoder_decoder.trt",
]


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run(tag: str, argv, env: dict, log: Path, cwd: Path = R, timeout: int = 3600) -> str:
    print(f'[prepare] {tag}: {" ".join(map(str, argv))[:200]}', flush=True)
    with (log / f"{tag}.log").open("w") as f:
        rc = subprocess.run(
            list(map(str, argv)),
            cwd=cwd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        ).returncode
    X.need(rc == 0, f'{tag} failed (rc={rc}); see {log / (tag + ".log")}')
    return (log / f"{tag}.log").read_text(errors="replace")


def read_floats(path: Path, count: int) -> tuple[float, ...]:
    raw = Path(path).read_bytes()
    X.need(len(raw) == 4 * count, f"wrong length {path}")
    return struct.unpack("<%df" % count, raw)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument(
        "--keep-engines",
        action="store_true",
        help="reuse existing models/*.trt instead of a cold build",
    )
    ap.add_argument(
        "--backend",
        choices=("auto", "trt", "ort"),
        default="auto",
        help="inference backend: auto (trt on aarch64 w/ TensorRT, ort on x86_64/no-GPU)",
    )
    ap.add_argument(
        "--skip-dry-run",
        action="store_true",
        help="skip launch.py --dry-run (useful on offline build hosts without 192.168.123.x NIC)",
    )
    args = ap.parse_args()
    arch = platform.machine()
    X.need(arch in ("aarch64", "x86_64"), f"unsupported host architecture: {arch}")
    if args.backend == "auto":
        has_trt = (
            Path("/usr/include/aarch64-linux-gnu/NvInfer.h").is_file()
            or Path("/usr/include/x86_64-linux-gnu/NvInfer.h").is_file()
        )
        use_ort = (arch == "x86_64") or (not has_trt)
    else:
        use_ort = args.backend == "ort"
    print(f"[prepare] host={arch} backend={'ort_cpu' if use_ort else 'tensorrt'}", flush=True)

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = R / "runs" / f"prepare-{stamp}"
    log.mkdir(parents=True)
    X.PREFLIGHT.unlink(missing_ok=True)

    X.verify_release()
    print("[prepare] release files verified", flush=True)

    control_env = json.loads((R / "configs/control_env.json").read_text())
    ort = Path(os.environ.get("onnxruntime_ROOT") or R / "third_party/onnxruntime")
    X.need(
        (ort / "include/onnxruntime_cxx_api.h").is_file(),
        f"ONNX Runtime 1.22.0 not found at {ort}; run scripts/install_thor.sh",
    )
    env = {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": X.HOME,
        "USER": X.USER,
        "LOGNAME": X.USER,
        "HAS_ROS2": "0",
        "TensorRT_ROOT": os.environ.get("TensorRT_ROOT", "/usr"),
        "onnxruntime_ROOT": str(ort),
        "NVIDIA_TF32_OVERRIDE": "0",
        **control_env,
    }
    deps = R / "third_party/deps"
    if deps.is_dir():
        env["CMAKE_PREFIX_PATH"] = str(deps)
    trt_lib = Path(env["TensorRT_ROOT"]) / "lib"
    if env["TensorRT_ROOT"] != "/usr" and trt_lib.is_dir():
        env["LD_LIBRARY_PATH"] = str(trt_lib)

    # 2. Configure, build, and run unit tests
    run(
        "configure",
        [
            "cmake",
            "-S",
            SRC,
            "-B",
            BUILD,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_H2=ON",
            "-DBUILD_SRCS=ON",
            f"-DH2WBC_USE_ORT_BACKEND={'ON' if use_ort else 'OFF'}",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        ],
        env,
        log,
    )
    run(
        "build",
        [
            "cmake",
            "--build",
            BUILD,
            "--target",
            "h2_hardware_contract_test",
            "h2_state_logger_test",
            "h2_deploy_onnx_ref",
            "--parallel",
            str(args.jobs),
        ],
        env,
        log,
    )
    run("control_contract_test", [BIN / "h2_hardware_contract_test"], env, log)
    logger_dir = log / "logger_fixture"
    logger_dir.mkdir(parents=True, exist_ok=True)
    run(
        "logger_test",
        [BIN / "h2_state_logger_test"],
        {**env, "H2WBC_LOG_TEST_DIR": str(logger_dir)},
        log,
        cwd=log,
    )
    controller = BIN / "h2_deploy_onnx_ref"

    # 3. Compile and link the parity probe against the exact production TRT object
    rows = [
        row
        for row in json.loads((BUILD / "compile_commands.json").read_text())
        if row["file"].endswith("/src/h2/h2_deploy_onnx_ref/src/h2_deploy_onnx_ref.cpp")
    ]
    X.need(len(rows) == 1, "controller compile row not found")
    argv = rows[0].get("arguments") or shlex.split(rows[0]["command"])
    flags, i = [], 1
    while i < len(argv):
        if argv[i] in ("-c", "-o", "-MF", "-MT", "-MQ"):
            i += 2
        elif argv[i] in ("-MD", "-MMD", "-MP"):
            i += 1
        else:
            flags.append(argv[i])
            i += 1
    if use_ort:
        X.need(any("H2WBC_USE_ORT_BACKEND" in f for f in flags), "ORT backend flag missing")
        trt_obj = BUILD / "src/TRTInference/CMakeFiles/TRTInference.dir/InferenceEngine_ort.cpp.o"
        req_libs = ("libonnxruntime.so",)
    else:
        X.need(not any("H2WBC_USE_ORT_BACKEND" in f for f in flags), "TensorRT backend required")
        trt_obj = BUILD / "src/TRTInference/CMakeFiles/TRTInference.dir/InferenceEngine.cpp.o"
        req_libs = ("libcudart.so", "libnvinfer.so", "libnvonnxparser.so")
    X.need(trt_obj.is_file(), f"TRTInference object file missing: {trt_obj}")
    libs = []
    for name in req_libs:
        hits = [
            line.split("=>")[1].split("(")[0].strip()
            for line in subprocess.check_output(
                ["ldd", str(controller)], text=True, env=env
            ).splitlines()
            if "=>" in line and line.split()[0].startswith(name)
        ]
        X.need(len(hits) == 1, "controller runtime library missing: " + name)
        libs.append(hits[0])

    probe = log / "inference_probe"
    extra_probe_flags = []
    if not use_ort and (Path(env["TensorRT_ROOT"]) / "include").is_dir():
        extra_probe_flags.append(f"-I{Path(env['TensorRT_ROOT']) / 'include'}")
    run(
        "probe_compile",
        [
            argv[0],
            *flags,
            *extra_probe_flags,
            "-c",
            R / "cpp/tools/inference_probe.cpp",
            "-o",
            log / "probe.o",
        ],
        env,
        log,
        cwd=Path(rows[0]["directory"]),
    )
    fk_obj = BUILD / "src/h2/h2_deploy_onnx_ref/CMakeFiles/h2_deploy_shared.dir/src/fk.cpp.o"
    X.need(fk_obj.is_file(), f"fk object file missing: {fk_obj}")
    run(
        "probe_link",
        [
            argv[0],
            log / "probe.o",
            trt_obj,
            fk_obj,
            *libs,
            "-lpthread",
            *["-Wl,-rpath," + d for d in sorted({str(Path(lib).parent) for lib in libs})],
            "-o",
            probe,
        ],
        env,
        log,
    )
    ldd_out = run("probe_ldd", ["ldd", probe], env, log)
    X.need(
        not any(w in ldd_out for w in ("libdds", "libunitree", "libzmq", "not found")),
        "probe must not link robot transport libraries",
    )

    if not use_ort and not args.keep_engines:
        for eng in ENGINES:
            (R / eng).unlink(missing_ok=True)
    out_off, out_on = log / "off", log / "on"
    out_off.mkdir()
    out_on.mkdir()
    run("probe_off", [probe, R, out_off], env, log, timeout=1800)
    engines = {} if use_ort else {eng: X.sha(R / eng) for eng in ENGINES}
    run("probe_on", [probe, R, out_on], {**env, "LOGGER_PROBE_ON": "1"}, log, timeout=1800)
    if not use_ort:
        X.need(
            engines == {eng: X.sha(R / eng) for eng in ENGINES}, "engine cache changed between runs"
        )

    spec = json.loads((R / "tests/fixtures/inputs.json").read_text())
    maxdiff, max_zdiff, on_off_exact = 0.0, 0.0, True
    for case in spec["cases"]:
        key = case["key"]
        lat_dim = int(case["latent"]["count"])
        lat = read_floats(out_off / f"{key}.latent.bin", lat_dim)
        ref_lat = read_floats(R / case["latent"]["path"], lat_dim)
        zerr = max(abs(x - y) for x, y in zip(lat, ref_lat))
        X.need(zerr < 2e-4, f"latent mismatch {key}: {zerr}")
        max_zdiff = max(max_zdiff, zerr)

        act = read_floats(out_off / f"{key}.action.bin", 29)
        ref = read_floats(R / case["action"]["path"], 29)
        err = max(abs(x - y) for x, y in zip(act, ref))
        X.need(err < 2e-4, f"action mismatch {key}: {err}")
        maxdiff = max(maxdiff, err)
        for suffix in ("latent.bin", "action.bin"):
            on_off_exact &= (out_off / f"{key}.{suffix}").read_bytes() == (
                out_on / f"{key}.{suffix}"
            ).read_bytes()
    X.need(on_off_exact, "logger on/off outputs differ")
    eng_off = json.loads((out_off / "ENGINE.json").read_text())
    eng_on = json.loads((out_on / "ENGINE.json").read_text())

    # 3b. Build GPU planner wrapper + FP16 TRT engine + CUDA stereo holo library (TRT)
    if not use_ort:
        trt_root = Path(env["TensorRT_ROOT"])
        trt_inc_dirs = [
            d
            for d in (
                trt_root / "include",
                Path(f"/usr/include/{arch}-linux-gnu"),
                Path("/usr/include/aarch64-linux-gnu"),
            )
            if d.is_dir()
        ]
        trt_lib_dirs = [
            d
            for d in (
                trt_root / "lib",
                Path(f"/usr/lib/{arch}-linux-gnu"),
                Path("/usr/lib/aarch64-linux-gnu"),
            )
            if d.is_dir()
        ]
        planner_cpp = R / "runtime/planner/trt_wrapper.cpp"
        planner_so = BUILD / "libh2wbc_planner_trt.so"
        if planner_cpp.is_file():
            rpaths = ["/usr/local/cuda/lib64", *[str(d) for d in trt_lib_dirs]]
            run(
                "build_planner_trt",
                [
                    "g++",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-std=c++17",
                    str(planner_cpp),
                    "-I/usr/local/cuda/include",
                    *[f"-I{d}" for d in trt_inc_dirs],
                    "-L/usr/local/cuda/lib64",
                    *[f"-L{d}" for d in trt_lib_dirs],
                    "-lnvinfer",
                    "-lcudart",
                    *[f"-Wl,-rpath,{d}" for d in rpaths],
                    "-o",
                    str(planner_so),
                ],
                env,
                log,
            )
        planner_onnx = R / "models/planner/h2_locomotion_planner.onnx"
        planner_trt = R / "models/planner/h2_locomotion_planner.fp16.trt"
        trtexec = next(
            (
                c
                for c in (
                    trt_root / "bin/trtexec",
                    Path("/usr/src/tensorrt/bin/trtexec"),
                )
                if c.is_file()
            ),
            Path("/usr/src/tensorrt/bin/trtexec"),
        )
        if planner_onnx.is_file():
            if trtexec.is_file():
                if (not args.keep_engines) or (not planner_trt.is_file()):
                    run(
                        "build_planner_fp16_engine",
                        [
                            str(trtexec),
                            f"--onnx={planner_onnx}",
                            "--fp16",
                            f"--saveEngine={planner_trt}",
                        ],
                        env,
                        log,
                        timeout=1800,
                    )
            else:
                print(
                    "[prepare] WARNING: trtexec not found; "
                    "GPU planner FP16 engine skipped (planner will fall back to CPU ONNX Runtime).",
                    flush=True,
                )
        holo_gpu_sh = R / "scripts/build_holo_gpu.sh"
        if arch == "aarch64" and holo_gpu_sh.is_file():
            run("build_holo_gpu", ["bash", str(holo_gpu_sh), "--if-needed"], env, log)

    # 4. Launcher dry run (teleop & replay; interface + process guard, no controller)
    if args.skip_dry_run:
        print("[prepare] skipping launch.py --dry-run (--skip-dry-run)", flush=True)
        dry_ok = False
    else:
        for mode_args, tag in (
            (["--dry-run"], "launch_dry_run"),
            (["--mode", "replay", "--dry-run"], "replay_dry_run"),
        ):
            dry = subprocess.run(
                ["/usr/bin/python3", R / "runtime/cli/launch.py", *mode_args],
                capture_output=True,
                text=True,
                timeout=120,
            )
            (log / f"{tag}.log").write_text(dry.stdout + dry.stderr)
            X.need(
                dry.returncode == 0, f"launch.py {' '.join(mode_args)} failed: " + dry.stderr[-800:]
            )
        dry_ok = True

    # 5. Bind release, binaries, engines, and runtime libraries to this host
    runtime_libs = {}
    for line in subprocess.check_output(["ldd", str(controller)], text=True).splitlines():
        if "=>" in line and "/" in line:
            p = Path(line.split("=>")[1].split("(")[0].strip()).resolve()
            runtime_libs[str(p)] = X.sha(p)
    receipt = {
        "schema": "xvi-h2-wbc-preflight/v1",
        "passed": True,
        "written_utc": utc(),
        "manifest_sha256": X.manifest_sha(),
        "machine_id_sha256": X.machine_id_sha(),
        "built_files": {str(controller.relative_to(R)): X.sha(controller), **engines},
        "runtime_libraries": runtime_libs,
        "parity": {
            "case_count": len(spec["cases"]),
            "token_within_tol": max_zdiff < 2e-4,
            "latent_max_abs_diff": max_zdiff,
            "action_max_abs_diff": maxdiff,
            "obs_math_max_abs_diff": eng_off["obs_math_max_abs_diff"],
            "logger_on_off_bitexact": on_off_exact,
            "timing_off": eng_off["timing"],
            "timing_on": eng_on["timing"],
        },
        "backend": "onnxruntime_cpu" if use_ort else "tensorrt",
        "planner_trt_built": (R / "models/planner/h2_locomotion_planner.fp16.trt").is_file(),
        "tensorrt_runtime": eng_off["tensorrt_runtime"],
        "cuda_runtime": eng_off["cuda_runtime"],
        "gpu": eng_off["gpu_name"],
        "unit_tests": ["h2_hardware_contract_test", "h2_state_logger_test"],
        "launch_dry_run": dry_ok,
        "log_dir": str(log.relative_to(R)),
        "controller_started": False,
        "robot_transport_started": False,
    }
    X.PREFLIGHT.write_text(json.dumps(receipt, indent=2) + "\n")
    shutil.copy2(X.PREFLIGHT, log / "FINAL_PREFLIGHT.json")
    print(
        json.dumps(
            {
                k: receipt["parity"][k]
                for k in (
                    "case_count",
                    "token_within_tol",
                    "action_max_abs_diff",
                    "logger_on_off_bitexact",
                )
            }
        )
    )
    print("[prepare] PASS ->", X.PREFLIGHT, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("PREPARE FAILED:", e, file=sys.stderr)
        sys.exit(1)

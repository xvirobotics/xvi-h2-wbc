"""Full-body teleop launcher (PLANNER / POSE) without Wuji2 hands.

Starts the planner bridge and PICO body input first, waits for live body
tracking, then launches the C++ controller inside the same interactive terminal.
"""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import signal
import socket
import subprocess
import sys
import termios
import threading
import time
import tty

R = Path(__file__).resolve().parents[2]
S = R / "runtime/sidecar"
sys.path.insert(0, str(R))
from runtime.cli import host as X

CONTROLLER_BINARIES = {"h2_deploy_onnx_ref", "h2_deploy"}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def input_env() -> dict[str, str]:
    """Environment for the PICO body-tracking teleop process."""
    xr_lib_dir, xr_py_dirs = X.xr_runtime_paths()
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": X.HOME,
        "USER": X.USER,
        "LANG": "C.UTF-8",
        "PYTHONPATH": os.pathsep.join(map(str, (*xr_py_dirs, R / "runtime"))),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONFAULTHANDLER": "1",
        "XRT_SKIP_AUTOSTART": "1",
        "XRT_SERVICE_SCRIPT": X.XRT_DIR + "/runService.sh",
        "LD_LIBRARY_PATH": str(xr_lib_dir) + ":" + X.XRT_DIR + ":" + X.XRT_DIR + "/lib",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    wrist_mode = os.environ.get("H2WBC_WRIST_RETARGET_MODE")
    if wrist_mode:
        env["H2WBC_WRIST_RETARGET_MODE"] = wrist_mode
    xr_bus = os.environ.get("XVI_TELEOP_XR_BUS_ENDPOINT", "").strip()
    if xr_bus:
        env["XVI_TELEOP_XR_BUS_ENDPOINT"] = xr_bus
        env["PYTHONPATH"] = os.pathsep.join(map(str, (*xr_py_dirs, R, R / "runtime")))
    return env


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="run motor-free XR, SMPL FK, and launcher preflight checks",
    )
    a = ap.parse_args()
    X.verify_release()

    def stop_requested(_sig, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop_requested)

    lock = (S / "session.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    processes = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, timeout=5)
    for line in processes.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        name = Path(parts[1].split()[0]).name
        require(name not in CONTROLLER_BINARIES, "controller already running: " + line)
    if not a.check:
        conflicts = X.find_conflicting_daemons(processes)
        require(
            not conflicts,
            (
                "resident service conflicts with live H2 WBC control ("
                + conflicts[0].strip()
                + "); stop it before starting live H2 WBC control"
                if conflicts
                else ""
            ),
        )

    subprocess.run(
        ["/usr/bin/python3", str(R / "runtime/cli/launch.py"), "--dry-run"],
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=40,
    )

    service = any(
        len(p := line.split(None, 1)) == 2
        and Path(p[1].split()[0]).name == "RoboticsServiceProcess"
        for line in processes.splitlines()
    )
    if not service:
        with (S / "xrt_service.log").open("ab") as log:
            subprocess.Popen(
                ["bash", str(R / "scripts/run_xrt_service.sh")],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    deadline = time.monotonic() + 15
    while True:
        try:
            with socket.create_connection(("127.0.0.1", 60061), timeout=0.5):
                break
        except OSError:
            require(time.monotonic() < deadline, "XR service did not become ready")
            time.sleep(0.2)

    for port in (5556, 15586):
        with socket.socket() as check_socket:
            check_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check_socket.bind(("127.0.0.1", port))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as feedback_socket:
        feedback_socket.bind(("127.0.0.1", 15587))

    xr_lib_dir, _ = X.xr_runtime_paths()
    xr_so = xr_lib_dir / "libPXREARobotSDK.so"
    require(xr_so.is_file(), f"missing libPXREARobotSDK.so at {xr_so}")
    probe = (
        'import xrobotoolkit_sdk as x;from pathlib import Path;expected="'
        + str(xr_so.resolve())
        + '";loaded={line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()'
        ' if "libPXREARobotSDK.so" in line};'
        "assert loaded=={expected},loaded;"
        'print("PINNED_XR_IMPORT_PASS")'
    )
    subprocess.run([X.TELEOP_PYTHON, "-c", probe], env=input_env(), check=True, timeout=30)

    if a.check:
        q = subprocess.run(
            [X.TELEOP_PYTHON, str(S / "input_entry.py"), "--help"],
            env=input_env(),
            cwd=R / "runtime",
            capture_output=True,
            text=True,
            timeout=40,
        )
        require(q.returncode == 0, "Pico import/human asset failed: " + q.stderr[-3000:])
        require("[SMPL] Human asset and FK preflight passed" in q.stdout, "human asset not checked")
        print("H2WBC_CHECK_PASS; service ready; human FK passed; no controller started")
        return

    require(sys.stdin.isatty(), "real control requires an onsite interactive terminal")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = S / "receipts" / stamp
    folder.mkdir(parents=True)
    result = {
        "manifest_sha256": X.manifest_sha(),
        "controller_started": False,
        "motor_free": False,
        "passed": False,
        "service_reused": service,
        "logger": "h2wbc_log_v1 + bounded encoder/reference v1",
        "capture_session": stamp,
        "wrist_retarget_mode": os.environ.get("H2WBC_WRIST_RETARGET_MODE", "measured_arm")
        .strip()
        .lower(),
    }
    print(
        "[LOGGER] Basic CSV + bounded 4 GiB encoder/VR capture; asynchronous, no raw 500 Hz DDS dump.",
        flush=True,
    )

    children = []
    threads = []
    fds = []
    master = None
    runtime = None
    terminal_state = None
    ready = threading.Event()
    live = threading.Event()
    body_live = threading.Event()
    planner_ready = threading.Event()

    def start(name, cmd, env, stdin=subprocess.DEVNULL):
        p = subprocess.Popen(
            cmd,
            env=env,
            cwd=R,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        children.append((name, p))

        def tee():
            with (folder / (name + ".log")).open("x") as log:
                for line in p.stdout:
                    log.write(line)
                    log.flush()
                    print("[" + name + "] " + line, end="", flush=True)
                    if name == "planner" and "PLANNER_READY" in line:
                        planner_ready.set()
                    if name == "pico" and "Manager controls:" in line:
                        ready.set()
                    if name == "pico" and "[PicoReader] dt_ts:" in line:
                        body_live.set()
                        live.set()
                    if name == "pico" and "[PicoController] live" in line:
                        live.set()

        t = threading.Thread(target=tee, daemon=True)
        t.start()
        threads.append(t)
        return p

    def alive():
        require(
            all(p.poll() is None for _, p in children),
            "input process ended: " + str([(n, p.poll()) for n, p in children]),
        )

    try:
        planner_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": X.HOME,
            "LANG": "C.UTF-8",
            "PYTHONPATH": X.PLANNER_PYTHONPATH,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TQDM_DISABLE": "1",
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE", "0"),
            "H2WBC_REFERENCE_CAPTURE_DIR": str(folder / "reference_capture"),
        }
        for k in (
            "H2WBC_STRAFE_PROFILE",
            "H2WBC_PLANNER_BACKEND",
            "H2WBC_PLANNER_STRAFE_MODE",
            "H2WBC_PLANNER_ORT_THREADS",
            "H2WBC_PLANNER_ORT_PROVIDER",
            "H2WBC_PLANNER_PROFILE",
            "H2WBC_PLANNER_STRAFE_MODE",
            "H2WBC_PLANNER_HOLD_MODE",
        ):
            if os.environ.get(k):
                planner_env[k] = os.environ[k]
        start(
            "planner",
            [
                X.PLANNER_PYTHON,
                "-u",
                str(R / "runtime/planner/bridge.py"),
                "--report",
                str(folder / "PLANNER.json"),
            ],
            planner_env,
        )
        deadline = time.monotonic() + 45
        while not planner_ready.is_set():
            alive()
            require(time.monotonic() < deadline, "planner warm-up timed out")
            time.sleep(0.1)

        cmd = [
            X.TELEOP_PYTHON,
            "-u",
            str(S / "input_entry.py"),
            "--manager",
            "--robot-type",
            "h2",
            "--no-pose-only",
            "--port",
            "15586",
            "--num_frames_to_send",
            "10",
            "--target_fps",
            "50",
            "--input-source",
            "xrt",
        ]
        pico_env = input_env()
        pico_env["H2WBC_REFERENCE_CAPTURE_DIR"] = str(folder / "human_capture")
        print(
            "[INPUT_WAIT] Waiting for PICO controller (or full-body tracking) input; controller not started.",
            flush=True,
        )
        start("pico", cmd, pico_env)
        deadline = time.monotonic() + 60
        while not (ready.is_set() and live.is_set()):
            alive()
            require(time.monotonic() < deadline, "PICO full-body input not ready within 60 seconds")
            time.sleep(0.1)
        alive()
        result["live_input_ready"] = True
        result["body_tracking_ready"] = body_live.is_set()
        if body_live.is_set():
            print(
                "[INPUT_READY] Planner and SMPL full-body inputs ready (PLANNER / POSE available).",
                flush=True,
            )
        else:
            print(
                "[INPUT_READY] PICO controller ready (no full-body tracking; PLANNER only, A+X POSE locked).",
                flush=True,
            )
        print(
            "[DIRECT_START] Input ready; starting standing PD init. "
            "Wait for Init Done before pressing PICO A+B+X+Y.",
            flush=True,
        )
        alive()
        result["operator_start"] = {
            "source": "onsite_interactive_launcher_command",
            "harness": "unstated",
            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        (folder / "SESSION.json").write_text(json.dumps(result, indent=2))
        master, slave = pty.openpty()
        fds = [master, slave]
        env = os.environ.copy()
        env["H2WBC_HARNESS"] = "unstated"
        env["H2WBC_HARDWARE_ACK"] = "H2WBC_TELEOP"
        env["H2WBC_CAPTURE_SESSION"] = stamp
        runtime = start(
            "controller", ["/usr/bin/python3", str(R / "runtime/cli/launch.py")], env, slave
        )
        result["controller_started"] = True
        terminal_state = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())
        print(
            "Controller started. After Init Done, press PICO A+B+X+Y to calibrate and enter PLANNER. "
            "A+X toggles PLANNER/POSE; A+B enables walking (0.25-0.70 m/s); X+Y returns to stand; "
            "L-stick moves, R-stick turns. A+B+X+Y, Unitree Select, terminal 'O', or Ctrl-C triggers "
            "damping exit (single X does not exit). Hold left menu in POSE to pause. "
            "Release sticks and stand still before switching modes.",
            flush=True,
        )
        while runtime.poll() is None:
            if any(p.poll() is not None for n, p in children if n != "controller"):
                result["input_process_ended"] = True
                ended = [
                    (n, p.returncode)
                    for n, p in children
                    if n != "controller" and p.returncode is not None
                ]
                require(
                    all(code == 0 for _, code in ended),
                    "input process failed: " + str(ended),
                )
                break
            if select.select([sys.stdin], [], [], 0.1)[0]:
                data = os.read(sys.stdin.fileno(), 128)
                if not data:
                    break
                os.write(master, data)
        require(runtime.poll() in (None, 0), "controller failed: " + str(runtime.poll()))
        result["passed"] = True
    except KeyboardInterrupt:
        result["operator_interrupted"] = True
    finally:
        if terminal_state is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, terminal_state)
        if runtime is not None and runtime.poll() is None:
            os.write(master, b"O")
            try:
                runtime.wait(timeout=8)
            except subprocess.TimeoutExpired:
                runtime.terminate()
                runtime.wait(timeout=5)
        for _, p in reversed(children):
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait(timeout=5)
        for t in threads:
            t.join(timeout=1)
        for fd in fds:
            os.close(fd)
        result["exit_codes"] = {n: p.poll() for n, p in children}
        result["input_shutdown_clean"] = all(p.returncode == 0 for n, p in children if n == "pico")
        if not result["input_shutdown_clean"]:
            result["passed"] = False
        (folder / "RESULT.json").write_text(json.dumps(result, indent=2))
        print("Session receipt dir:", folder, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("BLOCKED:", e, file=sys.stderr)
        raise SystemExit(1)

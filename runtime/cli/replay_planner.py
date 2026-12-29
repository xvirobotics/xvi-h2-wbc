#!/usr/bin/env python3
"""Unified Unitree Gamepad PLANNER <-> REPLAY launcher (GPU planner + reference motion replay, no PICO).

Warms the GPU TensorRT locomotion planner bridge before touching robot motors, then launches
``h2_deploy_onnx_ref --input-type replay_planner`` inside the same interactive terminal.
"""

from __future__ import annotations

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
sys.path.insert(0, str(R))
from runtime.cli import host as X  # noqa: E402

CONTROLLER_BINARIES = {"h2_deploy_onnx_ref", "h2_deploy"}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--motion", default="", help="Initial motion clip name in reference/")
    ap.add_argument("--dry-run", action="store_true", help="Motor-free validation without starting")
    args = ap.parse_args()

    X.verify_release()

    def stop_requested(_sig, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop_requested)

    processes = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, timeout=5)
    for line in processes.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        name = Path(parts[1].split()[0]).name
        require(name not in CONTROLLER_BINARIES, "controller already running: " + line)
    if not args.dry_run:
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

    launch_dry = [
        "/usr/bin/python3",
        str(R / "runtime/cli/launch.py"),
        "--mode",
        "replay-planner",
        "--dry-run",
    ]
    if args.motion:
        launch_dry += ["--motion", args.motion]
    dry_out = subprocess.check_output(launch_dry, text=True, timeout=40)

    planner_onnx = R / "models/planner/h2_locomotion_planner.onnx"
    require(planner_onnx.is_file(), f"missing planner model: {planner_onnx}")
    require(Path(X.PLANNER_PYTHON).is_file(), f"missing planner python: {X.PLANNER_PYTHON}")

    if args.dry_run:
        payload = json.loads(dry_out)
        payload["planner_bridge"] = str(R / "runtime/planner/bridge.py")
        payload["planner_model"] = str(planner_onnx)
        payload["planner_python"] = X.PLANNER_PYTHON
        print(json.dumps(payload, indent=2))
        return

    require(sys.stdin.isatty(), "real control requires an onsite interactive terminal")

    lock_path = Path("/tmp") / f"xvi-h2-wbc-replay-planner-{os.geteuid()}.lock"
    lock = lock_path.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    with socket.socket() as check_socket:
        check_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check_socket.bind(("127.0.0.1", 5556))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as feedback_socket:
        feedback_socket.bind(("127.0.0.1", 15587))

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = R / "runtime/sidecar/receipts" / f"replay-planner-{stamp}"
    folder.mkdir(parents=True)
    result: dict = {
        "manifest_sha256": X.manifest_sha(),
        "mode": "replay-planner",
        "initial_motion": args.motion or "default",
        "controller_started": False,
        "passed": False,
        "capture_session": stamp,
    }

    children: list[tuple[str, subprocess.Popen]] = []
    threads: list[threading.Thread] = []
    fds: list[int] = []
    master: int | None = None
    runtime: subprocess.Popen | None = None
    terminal_state = None
    planner_ready = threading.Event()
    controller_session_dir: list[str] = []

    def start(name: str, cmd: list[str], env: dict[str, str], stdin=subprocess.DEVNULL):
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

        def tee() -> None:
            with (folder / (name + ".log")).open("x") as log:
                assert p.stdout is not None
                for line in p.stdout:
                    log.write(line)
                    log.flush()
                    print(f"[{name}] {line}", end="", flush=True)
                    if name == "planner" and "PLANNER_READY" in line:
                        planner_ready.set()
                    if name == "controller" and "session:" in line and "logs/" in line:
                        controller_session_dir.append(line.strip().split("session:", 1)[-1].strip())

        t = threading.Thread(target=tee, daemon=True)
        t.start()
        threads.append(t)
        return p

    def alive() -> None:
        require(
            all(p.poll() is None for _, p in children),
            "process ended early: " + str([(n, p.poll()) for n, p in children]),
        )

    try:
        planner_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": X.HOME,
            "LANG": "C.UTF-8",
            "PYTHONPATH": X.PLANNER_PYTHONPATH,
            "PYTHONNOUSERSITE": "1",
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
            "H2WBC_PLANNER_HOLD_MODE",
        ):
            if os.environ.get(k):
                planner_env[k] = os.environ[k]

        print(
            "[PLANNER_WARMUP] Warming GPU locomotion planner (motors not started yet, ~3-5 s)...",
            flush=True,
        )
        start(
            "planner",
            [
                X.PLANNER_PYTHON,
                "-u",
                str(R / "runtime/planner/bridge.py"),
                "--gamepad-replay",
                "--report",
                str(folder / "PLANNER.json"),
            ],
            planner_env,
        )
        deadline = time.monotonic() + 45.0
        while not planner_ready.is_set():
            alive()
            require(time.monotonic() < deadline, "planner warm-up timed out")
            time.sleep(0.1)

        master, slave = pty.openpty()
        fds = [master, slave]
        env = os.environ.copy()
        env["H2WBC_HARNESS"] = os.environ.get("H2WBC_HARNESS", "unstated")
        env["H2WBC_HARDWARE_ACK"] = "H2WBC_TELEOP"
        env["H2WBC_CAPTURE_SESSION"] = stamp
        launch_cmd = [
            "/usr/bin/python3",
            str(R / "runtime/cli/launch.py"),
            "--mode",
            "replay-planner",
        ]
        if args.motion:
            launch_cmd += ["--motion", args.motion]
        runtime = start("controller", launch_cmd, env, slave)
        result["controller_started"] = True

        terminal_state = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())
        print(
            "[READY] Controller started. Wait for Init Done, then press Unitree Start (or ']'):\n"
            "  REPLAY:  A=Play | B=Reset | L1/R1=Clip | D-pad L/R=Heading | Y=Align | X/F1=PLANNER\n"
            "  PLANNER: L-Stick=Walk/Strafe | R-Stick=Turn | B=Stand | L1/R1=Clip | X/F1=REPLAY\n"
            "  STOP:    Unitree Select | terminal 'O' | Ctrl-C (immediate passive damping)",
            flush=True,
        )

        while runtime.poll() is None:
            if any(p.poll() is not None for n, p in children if n != "controller"):
                result["planner_exited_early"] = True
                require(
                    all(p.returncode == 0 for n, p in children if n != "controller"),
                    "planner bridge failed: "
                    + str([(n, p.poll()) for n, p in children if n != "controller"]),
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
        if runtime is not None and runtime.poll() is None and master is not None:
            try:
                os.write(master, b"O")
            except OSError:
                pass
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
        if controller_session_dir:
            result["controller_session"] = controller_session_dir[-1]
        (folder / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Session receipt dir:", folder, flush=True)
        if controller_session_dir:
            print(f"Score clips with: ./h2wbc eval {controller_session_dir[-1]}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("BLOCKED:", exc, file=sys.stderr)
        raise SystemExit(1)

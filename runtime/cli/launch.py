#!/usr/bin/env python3
"""XVI H2 Whole-Body Control launcher (teleop & motion replay). Dry run never starts motors."""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import uuid

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from runtime.cli import host as X

POLICY_CHECKPOINT_SHA256 = "262859403b0d36162dd668e3de3651ccab7f17cdff07a6985aada46726e32322"
POLICY_RELEASE = "h2-wbc-v1"
MODEL_DIR = R / "models" / "h2_wbc"
HARDWARE_ACK = "H2WBC_TELEOP"


def need(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def validate() -> dict:
    """Verify release file integrity, policy identity, and host architecture."""
    manifest = X.verify_release()
    need(manifest["policy"]["checkpoint_sha256"] == POLICY_CHECKPOINT_SHA256, "wrong policy")
    need(
        os.uname().machine in ("aarch64", "x86_64"),
        f"unsupported target host architecture: {os.uname().machine} (expected aarch64 or x86_64)",
    )
    return manifest


def list_motions() -> list[str]:
    ref = R / "reference"
    if not ref.is_dir():
        return []
    return sorted(
        d.name
        for d in ref.iterdir()
        if d.is_dir() and d.name != "stand" and (d / "joint_pos.csv").is_file()
    )


def conflicting_motor_daemons(process_text: str) -> list[str]:
    """Detect standalone motor tools publishing competing LowCmd traffic on the H2 interface."""
    return X.find_conflicting_daemons(process_text)


def parse_cpu_affinity(spec: str) -> set[int]:
    """Parse a CPU list string like ``'0-3'`` or ``'0,2,4-5'`` into a set of CPU IDs."""
    cpus: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        need(bool(part), f"invalid H2WBC_CPU_AFFINITY: {spec!r}")
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            need(lo_s.isdigit() and hi_s.isdigit(), f"invalid CPU range: {part!r}")
            lo, hi = int(lo_s), int(hi_s)
            need(0 <= lo <= hi, f"invalid CPU range: {part!r}")
            cpus.update(range(lo, hi + 1))
        else:
            need(part.isdigit(), f"invalid CPU id: {part!r}")
            cpus.add(int(part))
    need(bool(cpus), f"empty H2WBC_CPU_AFFINITY: {spec!r}")
    return cpus


def running_controllers(process_text: str) -> list[str]:
    """Return any currently running H2 deployment controller processes."""
    names = {"h2_deploy_onnx_ref", "h2_deploy"}
    matches = []
    for line in process_text.splitlines():
        parts = line.split(None, 2)
        need(len(parts) >= 2 and parts[0].isdigit(), "cannot parse process inventory")
        _, comm = parts[:2]
        first = parts[2].split()[0] if len(parts) == 3 and parts[2].split() else ""
        if Path(first).name in names or comm in {n[:15] for n in names}:
            matches.append(line)
    return matches


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("teleop", "replay", "replay-planner"), default="teleop")
    ap.add_argument(
        "--motion", default="", help="Initial motion clip name in reference/ (replay mode)"
    )
    ap.add_argument(
        "--keyboard",
        action="store_true",
        help="Use keyboard instead of Unitree gamepad (replay mode)",
    )
    ap.add_argument(
        "--list-motions", action="store_true", help="List available reference motions and exit"
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.list_motions:
        for name in list_motions():
            print(name)
        return

    manifest = validate()
    if args.verify_only:
        print(
            json.dumps(
                {
                    "status": "RELEASE_VERIFIED",
                    "release": POLICY_RELEASE,
                    "checkpoint_sha256": manifest["policy"]["checkpoint_sha256"],
                    "release_sha256": X.manifest_sha(),
                },
                indent=2,
            )
        )
        return

    ip_out = subprocess.check_output(["ip", "-o", "-4", "addr", "show", "up"], text=True)
    ifaces = [
        line.split()[1]
        for line in ip_out.splitlines()
        if " 192.168.123." in line and line.split()[1] != "lo"
    ]
    need(len(ifaces) == 1, f"expected one up 192.168.123.x interface, got {ifaces}")
    interface = ifaces[0]

    ps_out = subprocess.check_output(["ps", "-eo", "pid=,comm=,args="], text=True)
    need(not running_controllers(ps_out), "another deployment controller is already running")
    conflicts = conflicting_motor_daemons(ps_out)
    if conflicts:
        msg = "conflicting LowCmd daemon running: " + "; ".join(conflicts)
        if args.dry_run:
            print("WARNING:", msg, file=sys.stderr)
        else:
            need(False, msg)

    env = {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": X.HOME,
        "USER": X.USER,
        "LOGNAME": X.USER,
        "NVIDIA_TF32_OVERRIDE": "0",
    }
    env.update(json.loads((R / "configs/control_env.json").read_text()))
    head_mode = os.environ.get("H2WBC_HEAD_CONTROL_MODE", "").strip()
    if head_mode:
        need(
            head_mode in ("policy", "reference_pd", "external_ipc"),
            f"invalid H2WBC_HEAD_CONTROL_MODE={head_mode!r}",
        )
        env["H2WBC_HEAD_CONTROL_MODE"] = head_mode
    for _hk in (
        "H2WBC_HEAD_IPC_HOST",
        "H2WBC_HEAD_IPC_PORT",
        "H2WBC_HEAD_IPC_WATCHDOG_MS",
        "H2WBC_HEAD_IPC_MAX_SPEED_RAD_S",
        "H2WBC_HEAD_IPC_MAX_ACCEL_RAD_S2",
        "H2WBC_ANKLE_ROLL_ERR_CLAMP_RAD",
    ):
        _hv = os.environ.get(_hk, "").strip()
        if _hv:
            env[_hk] = _hv
    env["H2WBC_CAPTURE_ENCODER"] = "1"
    harness = os.environ.get("H2WBC_HARNESS", "unstated")
    env["H2WBC_HARNESS"] = harness
    affinity_spec = os.environ.get("H2WBC_CPU_AFFINITY", "").strip()
    affinity_cpus = parse_cpu_affinity(affinity_spec) if affinity_spec else None

    motions = list_motions()
    if args.mode in ("replay", "replay-planner"):
        init_motion = args.motion.strip() or (
            "lunge" if "lunge" in motions else (motions[0] if motions else "")
        )
        need(
            init_motion in motions,
            f"motion {init_motion!r} not found in reference/; available: {motions}",
        )
        env["H2WBC_INITIAL_MOTION_NAME"] = init_motion
        env["H2WBC_MODE_TRANSITION_BLEND_SECONDS"] = "0"
        if args.mode == "replay-planner":
            input_type = "replay_planner"
            mode_tag = f"replay-planner-{init_motion}"
        else:
            input_type = "keyboard" if args.keyboard else "gamepad"
            mode_tag = f"replay-{input_type}-{init_motion}"
    else:
        env["H2WBC_INITIAL_MOTION_NAME"] = "stand"
        input_type = "planner_pose"
        mode_tag = "planner-pose"

    logs = (
        R
        / "logs"
        / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + f"-{POLICY_RELEASE}-{mode_tag}-"
            + uuid.uuid4().hex[:12]
        )
    )
    argv = [
        str(R / "cpp/target/release/h2_deploy_onnx_ref"),
        interface,
        str(MODEL_DIR / "decoder.onnx"),
        str(R / "reference"),
        "--model-dir",
        str(MODEL_DIR),
        "--input-type",
        input_type,
        "--zmq-host",
        "127.0.0.1",
        "--zmq-port",
        "5556",
        "--zmq-topic",
        "pose",
        "--output-type",
        "zmq",
        "--enable-csv-logs",
        "--logs-dir",
        str(logs),
    ]
    result = {
        "status": "TARGET_COMMAND_VALIDATED",
        "release": POLICY_RELEASE,
        "mode": args.mode,
        "input_type": input_type,
        "initial_motion": env["H2WBC_INITIAL_MOTION_NAME"],
        "host_arch": os.uname().machine,
        "cpu_affinity": sorted(affinity_cpus) if affinity_cpus is not None else None,
        "checkpoint_sha256": manifest["policy"]["checkpoint_sha256"],
        "release_sha256": X.manifest_sha(),
        "command": argv,
        "runtime_environment": env,
        "interface_checked": True,
        "process_guard_checked": True,
        "controller_started": False,
        "session_created": False,
    }
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return

    need(harness in ("on", "off", "unstated"), "invalid H2WBC_HARNESS")
    need(
        os.environ.get("H2WBC_HARDWARE_ACK") == HARDWARE_ACK,
        f"operator ACK {HARDWARE_ACK} required",
    )
    X.verify_preflight()

    lock = Path("/tmp") / f"xvi-h2-wbc-controller-{os.geteuid()}.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    info = os.fstat(fd)
    need(
        stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1,
        "invalid controller lock",
    )
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(fd, True)

    logs.mkdir(parents=True, exist_ok=False)
    for rel in (
        "configs/manifest.json",
        "FINAL_PREFLIGHT.json",
        "configs/observation_config.yaml",
        "configs/control_env.json",
    ):
        src = R / rel
        shutil.copy2(src, logs / src.name)

    record = {
        **result,
        "schema": "xvi-h2-wbc-session/v1",
        "logger_schema": "h2wbc_log_v1",
        "logger_mode": "basic+bounded_encoder_reference",
        "enhanced_logging": True,
        "raw_dds_capture": False,
        "full_decoder_capture": False,
        "capture_session": os.environ.get("H2WBC_CAPTURE_SESSION"),
        "encoder_cap_bytes": int(
            os.environ.get("H2WBC_ENCODER_CAP_BYTES", str(4 * 1024 * 1024 * 1024))
        ),
        "harness": harness,
        "reference_root": str(R / "reference"),
        "controller_started": None,
    }
    (logs / "hw_contract.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"XVI-H2-WBC ({POLICY_RELEASE}, {mode_tag}) session:", logs, flush=True)
    if affinity_cpus is not None:
        os.sched_setaffinity(0, affinity_cpus)
    os.execve(argv[0], argv, env)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("BLOCKED:", str(e), file=sys.stderr)
        sys.exit(1)

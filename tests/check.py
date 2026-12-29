"""Offline replay test: PICO manager -> planner bridge + dual Wuji2 IK workers on isolated ports."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from runtime.cli import host as X

sys.path.insert(0, str(R / "runtime/integration"))
from one_command import input_env
import zmq

V = R / "tests"
I = R / "runtime/integration"
H = R / "runtime/hands"
S = R / "runtime/sidecar"
runs = R / "runs"
runs.mkdir(exist_ok=True)
folder = Path(tempfile.mkdtemp(prefix="replay-", dir=runs))
env = {
    **input_env(),
    "WUJI_RUN": str(folder),
    "WUJI_STREAM": f"ipc:///tmp/h2wbc-test-{os.getpid()}.sock",
    "WUJI_SIDES": "left,right",
    "WUJI_PARENT_PID": str(os.getpid()),
    "WUJI_OPERATOR_MODE": "shadow",
}
workers = {}
files = []


def start(name, args, settings):
    log = (folder / (name + ".log")).open("w")
    files.append(log)
    workers[name] = subprocess.Popen(
        args, env=settings, stdout=log, stderr=subprocess.STDOUT, cwd=R, stdin=subprocess.DEVNULL
    )


def output(name):
    return (folder / (name + ".log")).read_text(errors="replace")


from shadow_feedback import shadow_ports

pin, pout, pfeed, pdebug = shadow_ports()
ctx = zmq.Context()
sub = ctx.socket(zmq.SUB)
sub.setsockopt(zmq.SUBSCRIBE, b"")
sub.connect("tcp://127.0.0.1:" + pout)
report = None
try:
    pe = {
        "PATH": "/usr/bin:/bin",
        "HOME": os.environ["HOME"],
        "PYTHONPATH": X.PLANNER_PYTHONPATH,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    start(
        "bridge",
        [
            X.PLANNER_PYTHON,
            "-Bu",
            str(I / "planner_entry.py"),
            "--input-port",
            pin,
            "--output-port",
            pout,
            "--feedback-port",
            pfeed,
            "--report",
            str(folder / "planner.json"),
        ],
        pe,
    )
    deadline = time.monotonic() + 35
    while "PLANNER_READY" not in output("bridge"):
        assert workers["bridge"].poll() is None and time.monotonic() < deadline, output("bridge")[
            -1500:
        ]
        time.sleep(0.1)
    start(
        "feedback",
        [X.TELEOP_PYTHON, "-Bu", str(I / "shadow_feedback.py"), pout, pfeed, pdebug],
        env,
    )
    for side in ("left", "right"):
        he = {
            **env,
            "PYTHONPATH": os.pathsep.join(map(str, (I, H, X.wuji_pkg_dir(), H / "src"))),
            "WUJI_TELEMETRY_DISABLE": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        start(side, [X.TELEOP_PYTHON, "-Bu", str(I / "worker.py"), side], he)
    start(
        "manager",
        [
            X.TELEOP_PYTHON,
            "-Bu",
            str(V / "replay_manager.py"),
            "--manager",
            "--robot-type",
            "h2",
            "--no-pose-only",
            "--port",
            pin,
            "--zmq_feedback_port",
            pdebug,
            "--num_frames_to_send",
            "10",
            "--target_fps",
            "50",
            "--input-source",
            "xrt",
        ],
        env,
    )
    counts = {}
    deadline = time.monotonic() + 65
    while workers["manager"].poll() is None and time.monotonic() < deadline:
        if sub.poll(70):
            wire = sub.recv()
            topic = wire.partition(b"{")[0].decode("ascii")
            counts[topic] = counts.get(topic, 0) + 1
    log = output("manager")
    assert workers["manager"].poll() == 0, log[-3000:]
    for key in [
        "OFF -> PLANNER",
        "PLANNER -> POSE",
        "POSE -> PLANNER",
        "ABXY stop",
        "REPLAY_SINGLE_XR 1",
    ]:
        assert key in log, key + " " + log[-3000:]
    assert workers["bridge"].wait(timeout=5) == 0, output("bridge")
    assert counts.get("pose", 0) > 10, counts
    modes = json.loads((folder / "planner.json").read_text())
    assert [e["mode"] for e in modes["events"] if e["event"] == "mode"] == [
        0,
        2,
        0,
        2,
        0,
        2,
    ] and modes["operator_stop"], modes
    side_counts = {}
    import re

    for side in ("left", "right"):
        m = re.search(r"SHADOW_END .*targets=(\d+)", output(side))
        assert m and int(m.group(1)) > 10, output(side)
        side_counts[side] = int(m.group(1))
    report = {
        "passed": True,
        "shadow": True,
        "recording": "synthetic-fixture-v1",
        "operator_buttons_and_stationary_feedback": "simulated",
        "bridge_output_messages": counts,
        "distinct_ik_targets": side_counts,
        "controller_started": False,
        "hand_devices_opened": False,
    }
finally:
    (folder / "STOP").touch()
    for p in reversed(workers.values()):
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    for p in workers.values():
        try:
            p.wait(8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    for f in files:
        f.close()
    sub.close(0)
    ctx.term()
    Path(env["WUJI_STREAM"][6:]).unlink(missing_ok=True)
    print(folder, flush=True)
if report:
    (folder / "RESULT.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))

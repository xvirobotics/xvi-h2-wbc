"""Reference-only ZMQ router for Planner, Hybrid VR3PT, and SMPL POSE streams.

Never imports any robot SDK, LowCmd publisher, or motor transport.
"""

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import zmq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime/planner"))
sys.path.insert(0, str(ROOT / "runtime/sidecar"))
from bounded_capture import capture, close_capture
from reference_packet import ReferencePacket

DTYPES = {"f32": "<f4", "f64": "<f8", "i64": "<i8", "i32": "<i4", "u8": "u1", "bool": "?"}


def unpack(raw: bytes):
    """Unpack a packed ZMQ message into ``(topic, header, fields)``."""
    cut = raw.index(b"{")
    topic = raw[:cut]
    header = json.loads(raw[cut : cut + 1280].rstrip(b"\0"))
    if header.get("endian", "le") != "le":
        raise ValueError("wire endian")
    offset = cut + 1280
    fields = {}
    for field in header["fields"]:
        dtype = np.dtype(DTYPES[field["dtype"]])
        size = int(np.prod(field["shape"])) * dtype.itemsize
        arr = np.frombuffer(raw[offset : offset + size], dtype).reshape(field["shape"])
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise ValueError("nonfinite wire data")
        fields[field["name"]] = (field["dtype"], arr)
        offset += size
    if offset != len(raw):
        raise ValueError("wire size")
    return topic, header, fields


def pack(topic: bytes, version: int, count: int, fields: dict) -> bytes:
    """Serialize ``fields`` into the 1280-byte JSON header + binary payload wire format."""
    header = {
        "v": version,
        "endian": "le",
        "count": count,
        "fields": [
            {"name": name, "dtype": dtype, "shape": list(arr.shape)}
            for name, (dtype, arr) in fields.items()
        ],
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    if len(header_bytes) > 1280:
        raise ValueError("header overflow")
    return (
        topic
        + header_bytes.ljust(1280, b"\0")
        + b"".join(arr.tobytes() for _, arr in fields.values())
    )


def tag_with_epoch(raw: bytes, epoch: int, version: int | None = None) -> bytes:
    """Attach ``stream_epoch`` to an encoded ZMQ message."""
    topic, header, fields = unpack(raw)
    fields["stream_epoch"] = ("i64", np.array([epoch], dtype="<i8"))
    return pack(topic, header["v"] if version is None else version, header["count"], fields)


def command_wire(epoch: int, mode: int, stop: bool = False, paused: bool = False) -> bytes:
    """Build a ``command`` topic heartbeat / mode-switch message."""
    return pack(
        b"command",
        1,
        1,
        {
            "stop": ("u8", np.array([stop], dtype="u1")),
            "stream_pause": ("u8", np.array([paused], dtype="u1")),
            "stream_epoch": ("i64", np.array([epoch], dtype="<i8")),
            "stream_mode": ("i32", np.array([mode], dtype="<i4")),
        },
    )


def vr3pt_wire(epoch: int, active: bool, vr_pos=None, vr_orn=None) -> bytes:
    """Build a ``vr3pt`` topic payload for Hybrid VR3PT mode."""
    fields = {
        "stream_epoch": ("i64", np.array([epoch], dtype="<i8")),
        "vr_active": ("u8", np.array([1 if active else 0], dtype="u1")),
    }
    if active and vr_pos is not None and vr_orn is not None:
        fields["vr_position"] = ("f32", np.asarray(vr_pos, dtype="<f4").reshape(9))
        fields["vr_orientation"] = ("f32", np.asarray(vr_orn, dtype="<f4").reshape(12))
    return pack(b"vr3pt", 1, 1, fields)


def scalar(fields: dict, name: str):
    """Extract a scalar Python value from a decoded wire field."""
    return fields[name][1].reshape(-1)[0].item()


def parse_planner_command(fields: dict) -> dict:
    """Validate and normalize an incoming ZMQ ``planner`` command."""
    mode = int(scalar(fields, "mode"))
    if mode not in (0, 1, 2, 3):
        raise ValueError("only stand/slow/walk/run modes are enabled")
    speed = float(scalar(fields, "speed"))
    if mode and not 0 <= speed <= 1.8:
        raise ValueError(f"speed outside valid range: {speed}")
    result = {"mode": mode, "target_vel_mps": speed}
    for src, dst in [("movement", "movement_direction"), ("facing", "facing_direction")]:
        arr = fields[src][1].reshape(-1).astype(float)
        if len(arr) != 3:
            raise ValueError("planner direction must be 3-D")
        norm = np.linalg.norm(arr)
        result[dst] = (arr / norm if norm > 1e-9 else arr).tolist()
    if mode == 0:
        result["target_vel_mps"] = -1.0
        result["movement_direction"] = [0.0, 0.0, 0.0]
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-port", type=int, default=15586)
    ap.add_argument("--output-port", type=int, default=5556)
    ap.add_argument("--feedback-port", type=int, default=15587)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument(
        "--gamepad-replay",
        action="store_true",
        help="Drive PLANNER <-> REPLAY (mode 3) from Unitree gamepad UDP feedback without PICO",
    )
    raw_backend = os.environ.get("H2WBC_PLANNER_BACKEND", "h2-locomotion").strip().lower()
    backend_aliases = {
        "h2-locomotion": "h2-locomotion",
    }
    default_backend = backend_aliases.get(raw_backend, raw_backend or "h2-locomotion")
    ap.add_argument(
        "--planner-backend",
        choices=("h2-locomotion",),
        default=default_backend,
    )
    args = ap.parse_args()

    model_dir = ROOT / "models/planner"
    hold = np.loadtxt(ROOT / "runtime/planner/initial_hold_h2.csv", delimiter=",", max_rows=1)
    h2_xml = ROOT / "runtime/planner/assets/h2_description/H2.xml"
    packet = ReferencePacket(h2_xml, ROOT / "configs/h2_joint_order.json")

    if args.planner_backend == "h2-locomotion":
        # Reserve P-core 0 (CPUs 0-1) exclusively for the SCHED_FIFO C++ WBC controller.
        if hasattr(os, "sched_setaffinity") and (os.cpu_count() or 0) >= 6:
            try:
                allowed_cpus = sorted(os.sched_getaffinity(0))
                non_rt_cpus = {c for c in allowed_cpus if c >= 2}
                if len(non_rt_cpus) >= 4:
                    os.sched_setaffinity(0, non_rt_cpus)
            except OSError:
                pass

        from engine import LocomotionPlannerEngine
        from onnx_planner import H2LocomotionOnnxPlanner

        mb_planner = H2LocomotionOnnxPlanner(
            asset_dir=model_dir,
            h2_xml_path=h2_xml,
        )
        lead = mb_planner.warmup(hold_h2=hold)
        bridge_version = "h2-locomotion-planner-v1.0"
        strafe_mode = f"{mb_planner.cfg.strafe_mode}-{mb_planner.mb_profile}"
        ort_provider = mb_planner.ort_provider

        def make_engine(send):
            return LocomotionPlannerEngine(mb_planner, packet, hold, lead, send)

    ctx = zmq.Context.instance()
    sub = None
    if not args.gamepad_replay:
        sub = ctx.socket(zmq.SUB)
        for topic in (b"command", b"planner", b"pose"):
            sub.setsockopt(zmq.SUBSCRIBE, topic)
        sub.setsockopt(zmq.RCVHWM, 32)
        sub.connect(f"tcp://127.0.0.1:{args.input_port}")
    gp_driver = None
    if args.gamepad_replay:
        from gamepad_driver import GamepadReplayDriver

        gp_driver = GamepadReplayDriver()

    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(f"tcp://127.0.0.1:{args.output_port}")

    feedback = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    feedback.bind(("127.0.0.1", args.feedback_port))
    feedback.setblocking(False)

    epoch = 0
    mode = None
    engine = None
    total_replans = 0
    total_rejected = 0
    min_lookahead = None
    last_input = time.monotonic()
    last_feedback = 0.0
    fb = {}

    def bank_engine() -> None:
        nonlocal total_replans, total_rejected, min_lookahead
        if engine is None:
            return
        total_replans += engine.replans
        total_rejected += engine.rejected
        if engine.min_lookahead is not None:
            min_lookahead = (
                engine.min_lookahead
                if min_lookahead is None
                else min(min_lookahead, engine.min_lookahead)
            )

    def publish(raw: bytes) -> None:
        pub.send(raw)
        capture("wire_out", epoch=epoch, mode=mode, raw=raw)

    last_control = 0.0
    pending_planner = None
    paused = False
    pico_stale = False
    vr3_active = False
    status = {
        "ready": True,
        "planner_bridge_version": bridge_version,
        "planner_backend": args.planner_backend,
        "ort_provider": ort_provider,
        "strafe_mode": strafe_mode,
        "warm_ik_ms": lead,
        "controller_started_by_bridge": False,
        "events": [],
    }
    print(
        json.dumps(
            {
                "event": "PLANNER_READY",
                "planner_bridge_version": bridge_version,
                "planner_backend": args.planner_backend,
                "ort_provider": ort_provider,
                "strafe_mode": strafe_mode,
                "warm_ik_ms": round(lead, 1),
            }
        ),
        flush=True,
    )

    try:
        while True:
            now = time.monotonic()
            while True:
                try:
                    msg = json.loads(feedback.recv(1024))
                    capture("consumer_feedback", feedback=msg)
                    if abs(time.monotonic_ns() - msg["stamp_ns"]) < 250_000_000:
                        fb = msg
                        last_feedback = now
                except BlockingIOError:
                    break
            if fb.get("stop"):
                status["stopped_by_controller"] = True
                break

            if args.gamepad_replay:
                fb_fresh = bool(fb) and (now - last_feedback <= 1.0)
                if mode in (None, 3):
                    if mode == 3 and fb.get("epoch") != epoch and now - last_control >= 0.05:
                        publish(command_wire(epoch, 3))
                        last_control = now
                    if (
                        fb_fresh
                        and fb.get("armed")
                        and fb.get("epoch") == epoch
                        and fb.get("want_planner")
                    ):
                        bank_engine()
                        mode = 0
                        epoch += 1
                        gp_driver.reset(cur_yaw=0.0, b_seq=int(fb.get("b_seq", 0)), now=now)
                        pending_planner = gp_driver.idle_command(0.0)
                        engine = make_engine(
                            lambda payload: publish(tag_with_epoch(payload, epoch, 1))
                        )
                        publish(command_wire(epoch, 0))
                        last_control = now
                        ev = {
                            "event": "mode",
                            "epoch": epoch,
                            "mode": 0,
                            "mode_name": "PLANNER",
                        }
                        status["events"].append(ev)
                        print(json.dumps(ev), flush=True)
                elif mode == 0:
                    if now - last_feedback > 1.0:
                        raise RuntimeError("controller feedback stale")
                    if now - last_control >= 0.1:
                        publish(command_wire(epoch, 0))
                        last_control = now
                    if fb.get("epoch") == epoch:
                        pending_planner, exit_ready, gp_ev = gp_driver.step(
                            now=now,
                            lx=float(fb.get("pad_lx", 0.0)),
                            ly=float(fb.get("pad_ly", 0.0)),
                            rx=float(fb.get("pad_rx", 0.0)),
                            b_seq=int(fb.get("b_seq", 0)),
                            want_planner=bool(fb.get("want_planner", 1)),
                            cur_yaw=engine.current_yaw(),
                            is_settled=engine.is_settled(),
                        )
                        if gp_ev is not None:
                            ev_g = {"event": gp_ev, "epoch": epoch}
                            status["events"].append(ev_g)
                            print(json.dumps(ev_g), flush=True)
                        if exit_ready:
                            if engine.job.running():
                                t_join = time.monotonic() + 2.0
                                while engine.job.running() and time.monotonic() < t_join:
                                    now_j = time.monotonic()
                                    while True:
                                        try:
                                            msg_j = json.loads(feedback.recv(1024))
                                            capture("consumer_feedback", feedback=msg_j)
                                            if (
                                                abs(time.monotonic_ns() - msg_j["stamp_ns"])
                                                < 250_000_000
                                            ):
                                                fb = msg_j
                                                last_feedback = now_j
                                        except BlockingIOError:
                                            break
                                    if now_j - last_control >= 0.1:
                                        publish(command_wire(epoch, 0))
                                        last_control = now_j
                                    engine.job._thread.join(timeout=0.01)
                            bank_engine()
                            engine = None
                            mode = 3
                            epoch += 1
                            publish(command_wire(epoch, 3))
                            last_control = time.monotonic()
                            ev = {
                                "event": "mode",
                                "epoch": epoch,
                                "mode": 3,
                                "mode_name": "REPLAY",
                            }
                            status["events"].append(ev)
                            print(json.dumps(ev), flush=True)
                        elif engine.last_start < 0:
                            engine.tick(0, pending_planner)
                        elif fb.get("play"):
                            engine.tick(fb["frame"], pending_planner)
                time.sleep(0.005)
                continue

            for _ in range(64):
                try:
                    raw = sub.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                capture("wire_in", epoch=epoch, mode=mode, raw=raw)
                topic, header, fields = unpack(raw)
                if topic == b"pose_pause":
                    if mode != 2:
                        raise RuntimeError("POSE pause outside POSE mode")
                    if not paused:
                        paused = True
                        status["events"].append({"event": "pause", "epoch": epoch, "mode": mode})
                    last_input = now
                    publish(command_wire(epoch, mode, paused=True))
                    last_control = now
                elif topic == b"pose":
                    if header["v"] != 3:
                        raise ValueError("SMPL input must be protocol v3")
                    if mode == 2:
                        if pico_stale:
                            pico_stale = False
                            ev_r = {
                                "event": "pico_input_recovered_paused",
                                "epoch": epoch,
                                "mode": mode,
                            }
                            status["events"].append(ev_r)
                            print(json.dumps(ev_r), flush=True)
                        if not paused:
                            publish(tag_with_epoch(raw, epoch))
                        last_input = now
                elif topic == b"planner":
                    pending_planner = parse_planner_command(fields)
                    if mode == 0:
                        if pico_stale:
                            pico_stale = False
                            ev_r = {
                                "event": "pico_input_recovered",
                                "epoch": epoch,
                                "mode": mode,
                            }
                            status["events"].append(ev_r)
                            print(json.dumps(ev_r), flush=True)
                        has_vr3 = ("vr_position" in fields) and ("vr_orientation" in fields)
                        if has_vr3:
                            vp = fields["vr_position"][1].reshape(-1).astype(np.float32)
                            vo = fields["vr_orientation"][1].reshape(-1).astype(np.float32)
                            if (
                                vp.size == 9
                                and vo.size == 12
                                and np.all(np.isfinite(vp))
                                and np.all(np.isfinite(vo))
                            ):
                                publish(vr3pt_wire(epoch, True, vp, vo))
                                if not vr3_active:
                                    vr3_active = True
                                    ev_h = {"event": "hybrid_vr3pt_enabled", "epoch": epoch}
                                    status["events"].append(ev_h)
                                    print(json.dumps(ev_h), flush=True)
                        elif vr3_active:
                            vr3_active = False
                            publish(vr3pt_wire(epoch, False))
                            ev_h = {"event": "hybrid_vr3pt_disabled", "epoch": epoch}
                            status["events"].append(ev_h)
                            print(json.dumps(ev_h), flush=True)
                        last_input = now
                elif topic == b"command":
                    if scalar(fields, "stop"):
                        status["operator_stop"] = True
                        return
                    if not scalar(fields, "start"):
                        continue
                    desired = 0 if scalar(fields, "planner") else 2
                    if desired == mode and not paused:
                        continue
                    if not (fb.get("ready") or fb.get("armed")) or now - last_feedback > 0.25:
                        raise RuntimeError("wait for Init Done before ABXY; controller not ready")
                    paused = False
                    pico_stale = False
                    if vr3_active:
                        vr3_active = False
                        publish(vr3pt_wire(epoch, False))
                    if engine and engine.job.running():
                        # Drain controller UDP feedback and maintain heartbeat while waiting for
                        # an in-flight ONNX/IK replan so A+X mode switches never trigger a false
                        # "controller feedback stale" or premature 0.6s timeout crash.
                        t_join_deadline = time.monotonic() + 2.0
                        while engine.job.running() and time.monotonic() < t_join_deadline:
                            now_j = time.monotonic()
                            while True:
                                try:
                                    msg_j = json.loads(feedback.recv(1024))
                                    capture("consumer_feedback", feedback=msg_j)
                                    if abs(time.monotonic_ns() - msg_j["stamp_ns"]) < 250_000_000:
                                        fb = msg_j
                                        last_feedback = now_j
                                except BlockingIOError:
                                    break
                            if now_j - last_control >= 0.1 and mode is not None:
                                publish(command_wire(epoch, mode, paused=paused))
                                last_control = now_j
                            engine.job._thread.join(timeout=0.01)
                        if engine.job.running():
                            raise RuntimeError("old replan did not finish at mode switch")
                        now = time.monotonic()
                    bank_engine()
                    mode = desired
                    epoch += 1
                    if mode == 0:
                        pending_planner = {
                            "mode": 0,
                            "target_vel_mps": -1.0,
                            "movement_direction": [0.0, 0.0, 0.0],
                            "facing_direction": [1.0, 0.0, 0.0],
                        }
                        engine = make_engine(
                            lambda payload: publish(tag_with_epoch(payload, epoch, 1))
                        )
                    else:
                        engine = None
                    last_input = now
                    publish(command_wire(epoch, mode))
                    last_control = now
                    event = {
                        "event": "mode",
                        "epoch": epoch,
                        "mode": mode,
                        "mode_name": "PLANNER" if mode == 0 else "POSE",
                    }
                    status["events"].append(event)
                    print(json.dumps(event), flush=True)

            if mode is not None:
                if now - last_feedback > 1.0:
                    raise RuntimeError("controller feedback stale")
                if now - last_input > 1.5:
                    # Fail-safe hold on PICO Wi-Fi drop rather than dropping into passive damping.
                    if not pico_stale:
                        pico_stale = True
                        if mode == 2:
                            paused = True
                            publish(command_wire(epoch, mode, paused=True))
                            last_control = now
                            ev_s = {
                                "event": "pico_input_stale_hold_pose",
                                "epoch": epoch,
                                "mode": mode,
                            }
                        else:
                            fc = (
                                pending_planner["facing_direction"]
                                if pending_planner
                                else [1.0, 0.0, 0.0]
                            )
                            pending_planner = {
                                "mode": 0,
                                "target_vel_mps": -1.0,
                                "movement_direction": [0.0, 0.0, 0.0],
                                "facing_direction": fc,
                            }
                            if vr3_active:
                                vr3_active = False
                                publish(vr3pt_wire(epoch, False))
                            ev_s = {
                                "event": "pico_input_stale_safe_idle",
                                "epoch": epoch,
                                "mode": mode,
                            }
                        status["events"].append(ev_s)
                        print(json.dumps(ev_s), flush=True)
                else:
                    if pico_stale:
                        pico_stale = False
                if now - last_control >= 0.1:
                    publish(command_wire(epoch, mode, paused=paused))
                    last_control = now
                if mode == 0 and fb.get("epoch") == epoch:
                    if engine.last_start < 0:
                        engine.tick(0, pending_planner)
                    elif fb.get("play"):
                        engine.tick(fb["frame"], pending_planner)
            time.sleep(0.005)
    except KeyboardInterrupt:
        if args.gamepad_replay:
            status["stopped_by_signal"] = True
        else:
            status["failed"] = "KeyboardInterrupt()"
            raise
    except BaseException as exc:
        status["failed"] = repr(exc)
        raise
    finally:
        for _ in range(5):
            publish(command_wire(epoch, mode or 0, True))
            time.sleep(0.01)
        bank_engine()
        if total_replans or total_rejected or min_lookahead is not None:
            status.update(
                replans=total_replans,
                rejected=total_rejected,
                min_lookahead=min_lookahead,
            )
        args.report.write_text(json.dumps(status, indent=2))
        if sub is not None:
            sub.close(0)
        pub.close(0)
        feedback.close()
        close_capture()


if __name__ == "__main__":
    main()

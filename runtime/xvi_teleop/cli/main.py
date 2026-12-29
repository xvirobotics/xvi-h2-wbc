"""``h2ctl`` — unified production CLI for the XVI H2 LAN holographic teleoperation stack.

Subcommands:
- ``h2ctl up --config <path>``: starts the full ``TeleopRuntime`` stack.
- ``h2ctl down [--config <path>]``: gracefully terminates the running ``TeleopRuntime``.
- ``h2ctl status [--config <path>]``: queries live runtime ``/api/state`` or local snapshot.
- ``h2ctl doctor [--config <path>]``: inspects host, C++ header, lock, Argus SHM, and policy.
- ``h2ctl config validate <path>``: validates a ``TeleopConfig`` JSON file.
- ``h2ctl neck recenter|hold|release``: sends a CRC-32 UDP command to ``HeadTargetChannel``.
- ``h2ctl head-bench --config <path>``: lock-guarded standalone neck test (body WBC OFF).
- ``h2ctl video check [--config <path>]``: validates stereo geometry and NVENC pipeline.
- ``h2ctl camera argus-bridge|pc2-wrist``: runs read-only Thor/PC2 preview camera servers.
- ``h2ctl workbench [--demo]``: runs standalone VIS Workbench & Unity WS bridge.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Sequence
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from xvi_teleop.adapters.h2_wbc import H2WbcAdapter, ReleaseManifest
from xvi_teleop.core.config import TeleopConfig, UnityConfig, WorkbenchConfig
from xvi_teleop.core.locks import HardwareWriterLock
from xvi_teleop.core.telemetry import (
    BodyTelemetry,
    HandsTelemetry,
    HeadTelemetry,
    HolographicTelemetry,
    SafetyTelemetry,
    SingleHandTelemetry,
    TeleopStateSnapshot,
    XrTelemetry,
)
from xvi_teleop.head.bench import StandaloneNeckBench
from xvi_teleop.head.protocol import HeadTargetUdpClient
from xvi_teleop.runtime import TeleopRuntime, runtime_state_file
from xvi_teleop.unity.bridge import UnityTelemetryBridge
from xvi_teleop.unity.protocol import RpcReply, RpcRequest
from xvi_teleop.video.encoders import NvencGStreamerEncoder
from xvi_teleop.video.sources import ArgusShmStereoSource
from xvi_teleop.workbench.media import Pc2WristCameraServer, ThorArgusJpegServer
from xvi_teleop.workbench.server import WorkbenchServer


def _load_config(path: str | None) -> TeleopConfig:
    if path:
        return TeleopConfig.from_json_file(path)
    return TeleopConfig()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _query_live_state(config: TeleopConfig) -> dict[str, Any] | None:
    state_file = runtime_state_file(config)
    if not state_file.is_file():
        return None
    try:
        info = json.loads(state_file.read_text(encoding="utf-8"))
        wb_url = str(info.get("workbench_url", "")).rstrip("/")
        if not wb_url:
            return None
        opener = build_opener(ProxyHandler({}))
        with opener.open(f"{wb_url}/api/state", timeout=1.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else None
    except (OSError, URLError, ValueError):
        return None
    return None


def run_doctor(config: TeleopConfig) -> dict[str, Any]:
    """Collects non-destructive diagnostic checks across all teleop subsystems."""
    root = _repo_root()
    manifest = ReleaseManifest.discover(root)
    lock = HardwareWriterLock("doctor-probe", state_dir=config.resolved_state_dir())
    lock_holder = lock.inspect_holder()
    argus = ArgusShmStereoSource(
        left_shm_path=config.video.left_shm_path,
        right_shm_path=config.video.right_shm_path,
        eye_width=config.video.eye_width,
        eye_height=config.video.eye_height,
        fps=config.video.fps,
    )
    cpp_header = root / "xvi_teleop" / "cpp" / "head_target_channel.hpp"
    unity_sdk = root / "xvi_teleop" / "unity_sdk" / "XviTeleopClient.cs"
    left_bounds = root / "runtime/hands" / "bounds_left.json"
    right_bounds = root / "runtime/hands" / "bounds_right.json"

    return {
        "schema": "xvi.teleop-doctor/1",
        "repo_root": str(root),
        "robot_profile": config.robot_profile,
        "policy": {
            "name": manifest.policy_name,
            "backend": manifest.policy_backend,
            "release_tag": manifest.release_tag,
            "manifest_found": bool(manifest.manifest_path),
        },
        "head_channel": {
            "cpp_header_present": cpp_header.is_file(),
            "env_mode": os.environ.get("H2WBC_HEAD_CONTROL_MODE", "policy"),
            "udp_target": f"{config.head.udp_host}:{config.head.udp_port}",
            "enabled": config.head.enabled,
        },
        "hands": {
            "enabled": config.hands.enabled,
            "profile": config.hands.profile,
            "bounds_left_present": left_bounds.is_file(),
            "bounds_right_present": right_bounds.is_file(),
        },
        "single_writer_lock": {
            "lock_path": str(lock.path),
            "holder": lock_holder,
        },
        "stereo_video": {
            "enabled": config.video.enabled,
            "codec": config.video.codec,
            "geometry": f"{2 * config.video.eye_width}x{config.video.eye_height}@{config.video.fps}",
            "argus_shm_available": argus.is_available(),
            "calibration_verified": config.video.calibration_verified,
            "exposure_sync_verified": config.video.exposure_sync_verified,
        },
        "unity_bridge": {
            "enabled": config.unity.enabled,
            "bind": f"{config.unity.bind_host}:{config.unity.port}",
            "csharp_sdk_present": unity_sdk.is_file(),
        },
        "workbench": {
            "enabled": config.workbench.enabled,
            "bind": f"{config.workbench.bind_host}:{config.workbench.port}",
            "head_preview_url": config.workbench.head_preview_url,
            "wrist_pair_url": config.workbench.wrist_pair_url,
        },
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    report = run_doctor(config)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"XVI H2 Holographic Teleop Doctor ({report['robot_profile']})")
        print(f"  Policy      : {report['policy']['name']} ({report['policy']['backend']})")
        print(
            f"  Head IPC    : mode={report['head_channel']['env_mode']} "
            f"target={report['head_channel']['udp_target']} "
            f"header={'OK' if report['head_channel']['cpp_header_present'] else 'MISSING'}"
        )
        print(
            f"  Hands       : profile={report['hands']['profile']} "
            f"bounds_L={'OK' if report['hands']['bounds_left_present'] else 'MISSING'} "
            f"bounds_R={'OK' if report['hands']['bounds_right_present'] else 'MISSING'}"
        )
        print(
            f"  Stereo      : {report['stereo_video']['codec']} "
            f"{report['stereo_video']['geometry']} "
            f"argus_shm={report['stereo_video']['argus_shm_available']}"
        )
        print(
            f"  Unity SDK   : {report['unity_bridge']['bind']} "
            f"cs_sdk={'OK' if report['unity_bridge']['csharp_sdk_present'] else 'MISSING'}"
        )
        print(f"  Workbench   : {report['workbench']['bind']}")
        print(f"  Writer Lock : {report['single_writer_lock']['lock_path']}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    live = _query_live_state(config)
    if live is not None:
        if args.json:
            print(json.dumps(live, separators=(",", ":")))
        else:
            print(json.dumps(live, indent=2))
        return 0

    adapter = H2WbcAdapter(repo_root=_repo_root())
    lock = HardwareWriterLock("status-probe", state_dir=config.resolved_state_dir())
    holder = lock.inspect_holder()
    snap = TeleopStateSnapshot(
        sequence=1,
        timestamp_monotonic_ns=time.monotonic_ns(),
        timestamp_wall_s=time.time(),
        robot_profile=config.robot_profile,
        body=adapter.read_body_telemetry(),
        head=HeadTelemetry(enabled=config.head.enabled),
        hands=HandsTelemetry(enabled=config.hands.enabled, profile=config.hands.profile),
        holographic=HolographicTelemetry(
            enabled=config.video.enabled,
            codec=config.video.codec,
            eye_width=config.video.eye_width,
            eye_height=config.video.eye_height,
            fps=config.video.fps,
            calibration_verified=config.video.calibration_verified,
            exposure_sync_verified=config.video.exposure_sync_verified,
        ),
        xr=XrTelemetry(),
        safety=SafetyTelemetry(
            single_writer_locked=bool(holder),
            hardware_writer_owner=str(holder.get("owner", "")),
        ),
    )
    if args.json:
        print(snap.to_json())
    else:
        print(json.dumps(snap.to_dict(), indent=2))
    return 0


def _cmd_up(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    runtime = TeleopRuntime(config, repo_root=_repo_root())

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        stop_ev = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_ev.set)
            except NotImplementedError:
                pass
        await runtime.start()
        print(f"XVI H2 TeleopRuntime started (profile={config.robot_profile})", flush=True)
        if runtime.workbench_port is not None:
            print(
                f"  Workbench : http://{config.workbench.bind_host}:{runtime.workbench_port}/",
                flush=True,
            )
        if runtime.unity_port is not None:
            print(
                f"  Unity WS  : ws://{config.unity.bind_host}:{runtime.unity_port}/ws/teleop",
                flush=True,
            )
        if runtime.stereo_port is not None:
            print(f"  Stereo    : tcp://{config.video.bind_host}:{runtime.stereo_port}", flush=True)
        try:
            await stop_ev.wait()
        finally:
            await runtime.stop()
            print("XVI H2 TeleopRuntime stopped cleanly.", flush=True)

    asyncio.run(_run())
    return 0


def _cmd_down(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    path = runtime_state_file(config)
    if not path.is_file():
        print("TeleopRuntime is not running (no runtime.json).")
        return 0
    info = json.loads(path.read_text(encoding="utf-8"))
    pid = int(info.get("pid", 0))
    if pid <= 0:
        path.unlink(missing_ok=True)
        return 0
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        path.unlink(missing_ok=True)
        print(f"Cleaned stale runtime state (pid={pid}).")
        return 0

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            path.unlink(missing_ok=True)
            print(f"Stopped TeleopRuntime (pid={pid}).")
            return 0
        time.sleep(0.1)
    print(f"Timed out waiting for TeleopRuntime pid={pid} to exit.", file=sys.stderr)
    return 1


def _cmd_config_validate(args: argparse.Namespace) -> int:
    cfg = TeleopConfig.from_json_file(args.path)
    print(f"OK: valid {cfg.schema} (profile={cfg.robot_profile})")
    return 0


def _cmd_neck(args: argparse.Namespace) -> int:
    client = HeadTargetUdpClient(host="127.0.0.1", port=args.port)
    try:
        if args.action == "recenter":
            seq = client.send_recenter()
        elif args.action == "hold":
            seq = client.send_hold()
        elif args.action == "release":
            seq = client.send_release()
        else:
            raise ValueError(f"Unsupported neck action: {args.action!r}")

        time.sleep(0.05)
        tel = client.poll_telemetry()
        result: dict[str, Any] = {"ok": True, "action": args.action, "sequence": seq}
        if tel is not None:
            result["telemetry"] = {
                "state": tel.state.name,
                "measured_pitch_rad": round(tel.measured_pitch_rad, 4),
                "measured_yaw_rad": round(tel.measured_yaw_rad, 4),
                "command_pitch_rad": round(tel.command_pitch_rad, 4),
                "command_yaw_rad": round(tel.command_yaw_rad, 4),
                "watchdog_trips": tel.watchdog_trips,
            }
        print(json.dumps(result, indent=2))
    finally:
        client.close()
    return 0


def _cmd_head_bench(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    bench = StandaloneNeckBench(
        config,
        dry_run=not args.live,
        network_interface=args.network or "",
    )
    bench.run(duration_s=args.duration)
    return 0


def _cmd_video_check(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    encoder = NvencGStreamerEncoder(
        width=2 * config.video.eye_width,
        height=config.video.eye_height,
        fps=config.video.fps,
        bitrate=config.video.bitrate,
        codec=config.video.codec,
        pixel_format=config.video.pixel_format,
    )
    argus = ArgusShmStereoSource(
        left_shm_path=config.video.left_shm_path,
        right_shm_path=config.video.right_shm_path,
        eye_width=config.video.eye_width,
        eye_height=config.video.eye_height,
        fps=config.video.fps,
    )
    summary = {
        "ok": True,
        "codec": config.video.codec,
        "side_by_side": f"{2 * config.video.eye_width}x{config.video.eye_height}@{config.video.fps}",
        "bitrate": config.video.bitrate,
        "argus_shm_available": argus.is_available(),
        "nvenc_pipeline": encoder.pipeline_description(),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_camera(args: argparse.Namespace) -> int:
    allow = tuple(args.allow_subnet) if args.allow_subnet else ("127.0.0.0/8",)
    if args.camera_cmd == "argus-bridge":
        srv = ThorArgusJpegServer(
            bind_host=args.bind,
            port=args.port,
            allow_subnets=allow,
            left_shm_path=args.left_shm,
            right_shm_path=args.right_shm,
            width=args.width,
            height=args.height,
        )
        srv.start()
        print(f"Thor Argus JPEG bridge listening on http://{args.bind}:{srv.port}", flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            srv.close()
        return 0

    if args.camera_cmd == "pc2-wrist":
        srv = Pc2WristCameraServer(
            bind_host=args.bind,
            port=args.port,
            allow_subnets=allow,
            left_device=args.left,
            right_device=args.right,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
        srv.start()
        print(f"PC2 Wrist camera /pair listening on http://{args.bind}:{srv.port}", flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            srv.close()
        return 0

    raise ValueError(f"Unsupported camera subcommand: {args.camera_cmd!r}")


async def _serve_workbench_and_unity(
    config: TeleopConfig,
    *,
    demo: bool,
    workbench_port: int | None,
    unity_port: int | None,
) -> None:
    manifest = ReleaseManifest.discover(_repo_root())
    state_holder: dict[str, Any] = {
        "seq": 0,
        "profile": config.hands.profile,
        "neck_mode": "TRACKING" if demo else "IDLE",
        "start_s": time.monotonic(),
    }

    def snapshot_provider() -> TeleopStateSnapshot:
        state_holder["seq"] += 1
        t = time.monotonic() - state_holder["start_s"]
        if demo:
            pitch = 0.25 * math.sin(t * 0.9) if state_holder["neck_mode"] == "TRACKING" else 0.0
            yaw = 0.70 * math.sin(t * 0.5) if state_holder["neck_mode"] == "TRACKING" else 0.0
            grip = 0.5 + 0.4 * math.sin(t * 1.1)
            trig = 0.5 + 0.4 * math.cos(t * 0.8)
            return TeleopStateSnapshot(
                sequence=state_holder["seq"],
                timestamp_monotonic_ns=time.monotonic_ns(),
                timestamp_wall_s=time.time(),
                robot_profile=config.robot_profile,
                body=BodyTelemetry(
                    connected=True,
                    mode="CONTROL",
                    armed=True,
                    play=True,
                    policy_name=manifest.policy_name or "xvi-h2-wbc",
                    policy_backend="demo-sim",
                    loop_hz=50.0,
                    state_age_ms=1.2,
                ),
                head=HeadTelemetry(
                    enabled=True,
                    state=state_holder["neck_mode"],
                    source_mode="headset",
                    measured_pitch_rad=round(pitch * 0.96, 4),
                    measured_yaw_rad=round(yaw * 0.96, 4),
                    command_pitch_rad=round(pitch, 4),
                    command_yaw_rad=round(yaw, 4),
                    rx_valid_count=state_holder["seq"],
                    packet_age_ms=8,
                ),
                hands=HandsTelemetry(
                    enabled=True,
                    profile=state_holder["profile"],
                    left=SingleHandTelemetry(
                        side="left",
                        enabled=True,
                        connected=True,
                        online=True,
                        stale=False,
                        profile=state_holder["profile"],
                        trigger=round(trig, 3),
                        grip=round(grip, 3),
                        mean_closure=round(0.5 * (trig + grip), 3),
                    ),
                    right=SingleHandTelemetry(
                        side="right",
                        enabled=True,
                        connected=True,
                        online=True,
                        stale=False,
                        profile=state_holder["profile"],
                        trigger=round(grip, 3),
                        grip=round(trig, 3),
                        mean_closure=round(0.5 * (trig + grip), 3),
                    ),
                ),
                holographic=HolographicTelemetry(
                    enabled=True,
                    protocol="realpilot.stereo/3",
                    codec=config.video.codec,
                    eye_width=config.video.eye_width,
                    eye_height=config.video.eye_height,
                    fps=config.video.fps,
                    client_connected=True,
                    video_active=True,
                    frames_sent=state_holder["seq"] * 2,
                    skew_ms=0.8,
                    calibration_verified=False,
                    exposure_sync_verified=False,
                ),
                xr=XrTelemetry(
                    connected=True,
                    headset_fresh=True,
                    body_fresh=True,
                    controller_fresh=True,
                    headset_age_ms=6.0,
                    body_age_ms=11.0,
                    controller_age_ms=5.0,
                    session_id="demo-session",
                ),
                safety=SafetyTelemetry(
                    estop_active=False,
                    single_writer_locked=True,
                    hardware_writer_owner="h2_deploy_onnx_ref (demo)",
                ),
            )
        return TeleopStateSnapshot(
            sequence=state_holder["seq"],
            timestamp_monotonic_ns=time.monotonic_ns(),
            timestamp_wall_s=time.time(),
            robot_profile=config.robot_profile,
            body=BodyTelemetry(policy_name=manifest.policy_name),
            hands=HandsTelemetry(profile=state_holder["profile"]),
        )

    def rpc_handler(req: RpcRequest) -> RpcReply:
        if req.action == "neck_recenter":
            state_holder["neck_mode"] = "RECENTERING"
            return RpcReply(req.request_id, req.action, True, message="Neck recentering to (0, 0)")
        if req.action == "neck_hold":
            state_holder["neck_mode"] = "HOLDING"
            return RpcReply(req.request_id, req.action, True, message="Neck holding position")
        if req.action == "neck_resume":
            state_holder["neck_mode"] = "TRACKING"
            return RpcReply(req.request_id, req.action, True, message="Neck tracking resumed")
        if req.action == "set_hand_profile":
            state_holder["profile"] = str(req.params["profile"])
            return RpcReply(
                req.request_id,
                req.action,
                True,
                message=f"Hand profile set to {state_holder['profile']}",
            )
        return RpcReply(req.request_id, req.action, False, error="unsupported_action")

    wb_cfg = WorkbenchConfig(
        enabled=True,
        bind_host=config.workbench.bind_host,
        port=workbench_port if workbench_port is not None else config.workbench.port,
        snapshot_dir=config.workbench.snapshot_dir,
    )
    unity_cfg = UnityConfig(
        enabled=True,
        bind_host=config.unity.bind_host,
        port=unity_port if unity_port is not None else config.unity.port,
        publish_hz=config.unity.publish_hz,
        allow_subnets=config.unity.allow_subnets,
        auth_token=config.unity.auth_token,
    )
    wb = WorkbenchServer(wb_cfg, snapshot_provider=snapshot_provider, rpc_handler=rpc_handler)
    unity = UnityTelemetryBridge(
        unity_cfg, snapshot_provider=snapshot_provider, rpc_handler=rpc_handler
    )
    await wb.start()
    await unity.start()
    print(f"VIS Operator Workbench : http://{wb_cfg.bind_host}:{wb.bound_port}/")
    print(f"PICO Unity WebSocket   : ws://{unity_cfg.bind_host}:{unity.bound_port}/ws/teleop")
    try:
        while True:
            await asyncio.sleep(1.0)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await unity.stop()
        await wb.stop()


def _cmd_workbench(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    asyncio.run(
        _serve_workbench_and_unity(
            config,
            demo=bool(args.demo),
            workbench_port=args.port,
            unity_port=args.unity_port,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="h2ctl",
        description="XVI Robotics H2 LAN Holographic Teleoperation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Start unified TeleopRuntime supervisor")
    p_up.add_argument("--config", required=True, help="Path to TeleopConfig JSON file")
    p_up.set_defaults(func=_cmd_up)

    p_down = sub.add_parser("down", help="Stop running TeleopRuntime gracefully")
    p_down.add_argument("--config", help="Path to TeleopConfig JSON file")
    p_down.set_defaults(func=_cmd_down)

    p_doc = sub.add_parser("doctor", help="Inspect host & subsystem readiness")
    p_doc.add_argument("--config", help="Path to TeleopConfig JSON file")
    p_doc.add_argument("--json", action="store_true", help="Output JSON report")
    p_doc.set_defaults(func=_cmd_doctor)

    p_stat = sub.add_parser("status", help="Show live or local xvi.teleop-state/1 snapshot")
    p_stat.add_argument("--config", help="Path to TeleopConfig JSON file")
    p_stat.add_argument("--json", action="store_true", help="Compact single-line JSON")
    p_stat.set_defaults(func=_cmd_status)

    p_cfg = sub.add_parser("config", help="Validate teleop configuration files")
    cfg_sub = p_cfg.add_subparsers(dest="config_cmd", required=True)
    p_cfg_val = cfg_sub.add_parser("validate", help="Validate a TeleopConfig JSON file")
    p_cfg_val.add_argument("path", help="JSON config path")
    p_cfg_val.set_defaults(func=_cmd_config_validate)

    p_neck = sub.add_parser("neck", help="Send safe loopback IPC command to C++ HeadTargetChannel")
    p_neck.add_argument("action", choices=("recenter", "hold", "release"))
    p_neck.add_argument("--port", type=int, default=5588, help="HeadTargetChannel UDP port")
    p_neck.set_defaults(func=_cmd_neck)

    p_hb = sub.add_parser("head-bench", help="Lock-guarded standalone neck bench (body WBC OFF)")
    p_hb.add_argument("--config", help="Path to TeleopConfig JSON file")
    p_hb.add_argument(
        "--live", action="store_true", help="Publish live DDS rt/lowcmd (requires --network)"
    )
    p_hb.add_argument("--network", help="Unitree SDK2 DDS network interface (e.g. eth0)")
    p_hb.add_argument(
        "--duration", type=float, default=0.0, help="Optional run duration in seconds"
    )
    p_hb.set_defaults(func=_cmd_head_bench)

    p_vid = sub.add_parser("video", help="Stereo holographic video diagnostics")
    vid_sub = p_vid.add_subparsers(dest="video_cmd", required=True)
    p_vid_chk = vid_sub.add_parser("check", help="Validate stereo config and NVENC pipeline")
    p_vid_chk.add_argument("--config", help="Path to TeleopConfig JSON file")
    p_vid_chk.set_defaults(func=_cmd_video_check)

    p_cam = sub.add_parser("camera", help="Read-only Thor/PC2 preview camera bridges")
    cam_sub = p_cam.add_subparsers(dest="camera_cmd", required=True)
    p_arg = cam_sub.add_parser("argus-bridge", help="Serve Thor Argus SHM as JPEG HTTP endpoints")
    p_arg.add_argument("--bind", default="127.0.0.1")
    p_arg.add_argument("--port", type=int, default=18088)
    p_arg.add_argument("--allow-subnet", action="append", default=[])
    p_arg.add_argument("--left-shm", default="/tmp/h2camL")
    p_arg.add_argument("--right-shm", default="/tmp/h2camR")
    p_arg.add_argument("--width", type=int, default=1280)
    p_arg.add_argument("--height", type=int, default=960)
    p_arg.set_defaults(func=_cmd_camera)

    p_pc2 = cam_sub.add_parser("pc2-wrist", help="Serve PC2 dual V4L2 wrist cameras on /pair")
    p_pc2.add_argument("--bind", default="127.0.0.1")
    p_pc2.add_argument("--port", type=int, default=5565)
    p_pc2.add_argument("--allow-subnet", action="append", default=[])
    p_pc2.add_argument("--left", required=True, help="Left wrist stable /dev/v4l/by-path device")
    p_pc2.add_argument("--right", required=True, help="Right wrist stable /dev/v4l/by-path device")
    p_pc2.add_argument("--width", type=int, default=640)
    p_pc2.add_argument("--height", type=int, default=480)
    p_pc2.add_argument("--fps", type=int, default=15)
    p_pc2.set_defaults(func=_cmd_camera)

    p_wb = sub.add_parser("workbench", help="Serve VIS Operator Workbench & Unity WS bridge")
    p_wb.add_argument("--config", help="Path to TeleopConfig JSON file")
    p_wb.add_argument("--port", type=int, default=None, help="Override Workbench HTTP port")
    p_wb.add_argument("--unity-port", type=int, default=None, help="Override Unity WS port")
    p_wb.add_argument("--demo", action="store_true", help="Stream synthetic demo telemetry")
    p_wb.set_defaults(func=_cmd_workbench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

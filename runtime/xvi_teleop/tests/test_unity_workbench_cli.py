"""End-to-end async tests for UnityTelemetryBridge, WorkbenchServer, and h2ctl CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from aiohttp import ClientSession

from xvi_teleop.cli.main import main as cli_main
from xvi_teleop.core.config import UnityConfig, WorkbenchConfig
from xvi_teleop.core.telemetry import TeleopStateSnapshot
from xvi_teleop.unity.bridge import UnityTelemetryBridge
from xvi_teleop.unity.protocol import UNITY_RPC_SCHEMA, RpcReply, RpcRequest
from xvi_teleop.workbench.server import WorkbenchServer


def test_unity_ws_bridge_auth_telemetry_and_safe_rpc() -> None:
    async def _run() -> None:
        actions_seen: list[str] = []
        seq = {"n": 0}

        def provider() -> TeleopStateSnapshot:
            seq["n"] += 1
            return TeleopStateSnapshot(sequence=seq["n"], robot_profile="h2-h2_wbc")

        def rpc_handler(req: RpcRequest) -> RpcReply:
            actions_seen.append(req.action)
            return RpcReply(req.request_id, req.action, True, message=f"handled:{req.action}")

        cfg = UnityConfig(
            enabled=True,
            bind_host="127.0.0.1",
            port=0,
            publish_hz=30.0,
            auth_token="secret-teleop-token",
        )
        bridge = UnityTelemetryBridge(cfg, snapshot_provider=provider, rpc_handler=rpc_handler)
        await bridge.start()
        try:
            base = f"http://127.0.0.1:{bridge.bound_port}"
            async with ClientSession() as session:
                # Unauthorized request rejected with 403.
                async with session.get(f"{base}/api/state") as resp:
                    assert resp.status == 403

                headers = {"Authorization": "Bearer secret-teleop-token"}
                async with session.get(f"{base}/api/state", headers=headers) as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    assert body["schema"] == "xvi.teleop-state/1"
                    assert body["robot_profile"] == "h2-h2_wbc"

                async with session.ws_connect(f"{base}/ws/teleop", headers=headers) as ws:
                    first = json.loads((await ws.receive_str()))
                    assert first["schema"] == "xvi.teleop-state/1"

                    # Valid safe RPC.
                    await ws.send_str(
                        json.dumps(
                            {
                                "schema": UNITY_RPC_SCHEMA,
                                "request_id": "r1",
                                "action": "neck_recenter",
                                "params": {},
                            }
                        )
                    )
                    got_reply = None
                    for _ in range(10):
                        msg = json.loads(await ws.receive_str())
                        if msg.get("schema") == UNITY_RPC_SCHEMA:
                            got_reply = msg
                            break
                    assert got_reply is not None and got_reply["ok"] is True
                    assert "neck_recenter" in actions_seen

                    # Unsafe raw motor bypass action MUST be rejected.
                    await ws.send_str(
                        json.dumps(
                            {
                                "schema": UNITY_RPC_SCHEMA,
                                "request_id": "r2",
                                "action": "write_raw_lowcmd",
                                "params": {"motor": 29, "q": 9.9},
                            }
                        )
                    )
                    bad_reply = None
                    for _ in range(10):
                        msg = json.loads(await ws.receive_str())
                        if msg.get("schema") == UNITY_RPC_SCHEMA:
                            bad_reply = msg
                            break
                    assert bad_reply is not None and bad_reply["ok"] is False
                    assert bad_reply["error"] == "invalid_rpc"
        finally:
            await bridge.stop()

    asyncio.run(_run())


def test_workbench_server_http_cameras_snapshot_and_ws(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\xff\xd9"

        def cam_provider(name: str) -> bytes | None:
            return fake_jpeg if name == "head_left" else None

        def rpc_handler(req: RpcRequest) -> RpcReply:
            return RpcReply(req.request_id, req.action, True, message="ok")

        cfg = WorkbenchConfig(
            enabled=True,
            bind_host="127.0.0.1",
            port=0,
            snapshot_dir=str(tmp_path / "snaps"),
        )
        wb = WorkbenchServer(
            cfg,
            snapshot_provider=lambda: TeleopStateSnapshot(sequence=42),
            rpc_handler=rpc_handler,
            camera_provider=cam_provider,
            publish_hz=20.0,
        )
        await wb.start()
        try:
            base = f"http://127.0.0.1:{wb.bound_port}"
            async with ClientSession() as session:
                async with session.get(f"{base}/") as resp:
                    assert resp.status == 200
                    html = await resp.text()
                    assert "#101820" in html and "#00a3e0" in html
                    assert "https://" not in html and "http://" not in html

                async with session.get(f"{base}/api/cameras/head_left.jpg") as resp:
                    assert resp.status == 200
                    assert await resp.read() == fake_jpeg

                async with session.get(f"{base}/api/cameras/wrist_left.jpg") as resp:
                    assert resp.status == 204

                async with session.post(f"{base}/api/snapshot") as resp:
                    assert resp.status == 200
                    res = await resp.json()
                    assert res["ok"] is True
                    assert res["cameras"] == ["head_left"]
                    bundle = Path(res["path"])
                    assert (bundle / "state.json").is_file()
                    assert (bundle / "head_left.jpg").read_bytes() == fake_jpeg

                async with session.ws_connect(f"{base}/ws/state") as ws:
                    snap = json.loads(await ws.receive_str())
                    assert snap["sequence"] == 42
        finally:
            await wb.stop()

    asyncio.run(_run())


def test_h2ctl_cli_commands(capsys: object) -> None:
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    assert cli_main(["doctor", "--json"]) == 0
    assert cli_main(["status", "--json"]) == 0
    assert cli_main(["config", "validate", str(configs_dir / "teleop.example.json")]) == 0
    assert cli_main(["video", "check", "--config", str(configs_dir / "teleop.example.json")]) == 0

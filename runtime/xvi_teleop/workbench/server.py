"""Self-contained ``aiohttp`` VIS Operator Workbench server.

Serves a zero-CDN, offline-first dark-mode console following the XVI Robotics
VIS v1.1 palette (``#101820`` midnight canvas, ``#00A3E0`` azure accents) with
live ``xvi.teleop-state/1`` WebSocket telemetry, 4-camera preview slots, safe
operator RPC controls, and bounded diagnostic snapshot export.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
from pathlib import Path
import time
from typing import Any

from aiohttp import WSMsgType, web

from xvi_teleop.core.config import WorkbenchConfig
from xvi_teleop.core.telemetry import TeleopStateSnapshot
from xvi_teleop.unity.protocol import RpcReply, RpcRequest, parse_rpc_request

STATIC_INDEX = Path(__file__).with_name("static") / "index.html"
CAMERA_NAMES = ("head_left", "head_right", "wrist_left", "wrist_right")

SnapshotProvider = Callable[[], TeleopStateSnapshot]
RpcHandler = Callable[[RpcRequest], RpcReply]
CameraFrameProvider = Callable[[str], bytes | None]


class WorkbenchServer:
    """Local HTTP + WebSocket operator console bound to loopback by default."""

    def __init__(
        self,
        config: WorkbenchConfig,
        *,
        snapshot_provider: SnapshotProvider,
        rpc_handler: RpcHandler | None = None,
        camera_provider: CameraFrameProvider | None = None,
        publish_hz: float = 15.0,
    ) -> None:
        self._config = config
        self._snapshot_provider = snapshot_provider
        self._rpc_handler = rpc_handler
        self._camera_provider = camera_provider or (lambda _name: None)
        self._publish_hz = max(1.0, min(60.0, float(publish_hz)))
        self._clients: set[web.WebSocketResponse] = set()
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._broadcast_task: asyncio.Task[None] | None = None
        self._bound_port = config.port

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/api/state", self._handle_state)
        app.router.add_post("/api/rpc", self._handle_rpc_post)
        app.router.add_post("/api/snapshot", self._handle_snapshot_export)
        app.router.add_get("/api/cameras/{name}.jpg", self._handle_camera_jpeg)
        app.router.add_get("/ws/state", self._handle_ws)
        return app

    async def _handle_index(self, _request: web.Request) -> web.Response:
        html = STATIC_INDEX.read_text(encoding="utf-8")
        return web.Response(text=html, content_type="text/html")

    async def _handle_health(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "clients": len(self._clients)})

    async def _handle_state(self, _request: web.Request) -> web.Response:
        return web.Response(
            text=self._snapshot_provider().to_json(),
            content_type="application/json",
        )

    async def _handle_rpc_post(self, request: web.Request) -> web.Response:
        raw = await request.text()
        try:
            rpc_req = parse_rpc_request(raw)
        except ValueError as exc:
            reply = RpcReply(
                request_id="unknown",
                action="invalid",
                ok=False,
                error="invalid_rpc",
                message=str(exc),
            )
            return web.Response(text=reply.to_json(), status=400, content_type="application/json")
        if self._rpc_handler is None:
            reply = RpcReply(
                request_id=rpc_req.request_id,
                action=rpc_req.action,
                ok=False,
                error="no_handler_bound",
                message="Workbench is running in read-only mode",
            )
            return web.Response(text=reply.to_json(), status=503, content_type="application/json")
        reply = self._rpc_handler(rpc_req)
        return web.Response(
            text=reply.to_json(),
            status=200 if reply.ok else 400,
            content_type="application/json",
        )

    async def _handle_camera_jpeg(self, request: web.Request) -> web.Response:
        name = request.match_info.get("name", "")
        if name not in CAMERA_NAMES:
            return web.json_response({"ok": False, "error": "unknown_camera"}, status=404)
        frame = self._camera_provider(name)
        if not frame:
            return web.Response(status=204)
        return web.Response(
            body=frame,
            content_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_snapshot_export(self, _request: web.Request) -> web.Response:
        snap = self._snapshot_provider()
        if not self._config.snapshot_dir:
            return web.json_response(
                {"ok": False, "error": "snapshot_dir_unconfigured"}, status=400
            )
        out_dir = Path(self._config.snapshot_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bundle_dir = out_dir / f"h2_snapshot_{stamp}_{snap.sequence}"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / "state.json").write_text(
            json.dumps(snap.to_dict(), indent=2), encoding="utf-8"
        )
        saved_cams: list[str] = []
        for cam in CAMERA_NAMES:
            jpeg = self._camera_provider(cam)
            if jpeg:
                (bundle_dir / f"{cam}.jpg").write_bytes(jpeg)
                saved_cams.append(cam)
        return web.json_response({"ok": True, "path": str(bundle_dir), "cameras": saved_cams})

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=10.0)
        await ws.prepare(request)
        self._clients.add(ws)
        try:
            await ws.send_str(self._snapshot_provider().to_json())
            async for msg in ws:
                if msg.type == WSMsgType.ERROR:
                    break
        finally:
            self._clients.discard(ws)
        return ws

    async def _broadcast_loop(self) -> None:
        period = 1.0 / self._publish_hz
        while True:
            await asyncio.sleep(period)
            if not self._clients:
                continue
            payload = self._snapshot_provider().to_json()
            for ws in list(self._clients):
                if ws.closed:
                    self._clients.discard(ws)
                    continue
                try:
                    await ws.send_str(payload)
                except Exception:
                    self._clients.discard(ws)

    async def start(self) -> None:
        app = self.build_app()
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self._config.bind_host, self._config.port)
        await self._site.start()
        sockets: Any = getattr(self._site, "_server", None)
        if sockets is not None and getattr(sockets, "sockets", None):
            self._bound_port = int(sockets.sockets[0].getsockname()[1])
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())

    async def stop(self) -> None:
        if self._broadcast_task is not None:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
            self._broadcast_task = None
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:
                pass
        self._clients.clear()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

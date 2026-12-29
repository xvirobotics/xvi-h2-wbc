"""Async ``aiohttp`` WebSocket bridge streaming ``xvi.teleop-state/1`` to PICO Unity."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import hmac
import ipaddress
from typing import Any

from aiohttp import WSMsgType, web

from xvi_teleop.core.clock import Clock, SystemClock
from xvi_teleop.core.config import UnityConfig
from xvi_teleop.core.telemetry import TeleopStateSnapshot
from xvi_teleop.unity.protocol import RpcReply, RpcRequest, parse_rpc_request

SnapshotProvider = Callable[[], TeleopStateSnapshot]
RpcHandler = Callable[[RpcRequest], RpcReply]


class UnityTelemetryBridge:
    """Streams unified robot/head/hand/stereo telemetry to Unity over WebSocket.

    Endpoints:
    - ``GET /health``: lightweight liveness probe.
    - ``GET /api/state``: latest ``xvi.teleop-state/1`` JSON snapshot.
    - ``GET /ws/teleop``: bidirectional WebSocket (25 Hz state push + safe RPC).
    """

    def __init__(
        self,
        config: UnityConfig,
        *,
        snapshot_provider: SnapshotProvider,
        rpc_handler: RpcHandler | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._config = config
        self._snapshot_provider = snapshot_provider
        self._rpc_handler = rpc_handler or self._default_rpc_handler
        self._clock: Clock = clock or SystemClock()
        self._allow_nets = [ipaddress.ip_network(c, strict=False) for c in config.allow_subnets]
        self._clients: set[web.WebSocketResponse] = set()
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._broadcast_task: asyncio.Task[None] | None = None
        self._bound_port: int = config.port

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def _is_authorized(self, request: web.Request) -> tuple[bool, str]:
        peer = request.remote or "127.0.0.1"
        try:
            addr = ipaddress.ip_address(peer)
        except ValueError:
            return False, "invalid_peer_ip"
        if not any(addr in net for net in self._allow_nets):
            return False, "subnet_denied"
        if self._config.auth_token:
            header = request.headers.get("Authorization", "")
            token = header[7:] if header.startswith("Bearer ") else request.query.get("token", "")
            if not token or not hmac.compare_digest(token, self._config.auth_token):
                return False, "unauthorized"
        return True, ""

    def _default_rpc_handler(self, req: RpcRequest) -> RpcReply:
        if req.action == "ping":
            return RpcReply(
                request_id=req.request_id,
                action=req.action,
                ok=True,
                message="pong",
                data={"monotonic_ns": self._clock.monotonic_ns()},
            )
        return RpcReply(
            request_id=req.request_id,
            action=req.action,
            ok=False,
            error="no_handler_bound",
            message=f"Action {req.action!r} has no runtime handler bound",
        )

    def build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/api/state", self._handle_state)
        app.router.add_get("/ws/teleop", self._handle_ws)
        return app

    async def _handle_health(self, request: web.Request) -> web.Response:
        ok, reason = self._is_authorized(request)
        if not ok:
            return web.json_response({"ok": False, "error": reason}, status=403)
        return web.json_response({"ok": True, "clients": len(self._clients)})

    async def _handle_state(self, request: web.Request) -> web.Response:
        ok, reason = self._is_authorized(request)
        if not ok:
            return web.json_response({"ok": False, "error": reason}, status=403)
        snap = self._snapshot_provider()
        return web.Response(text=snap.to_json(), content_type="application/json")

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        ok, reason = self._is_authorized(request)
        if not ok:
            return web.json_response({"ok": False, "error": reason}, status=403)

        ws = web.WebSocketResponse(heartbeat=10.0, max_msg_size=65_536)
        await ws.prepare(request)
        self._clients.add(ws)
        try:
            # Push an initial snapshot immediately on connect.
            await ws.send_str(self._snapshot_provider().to_json())
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    reply = self._process_text_rpc(msg.data)
                    await ws.send_str(reply.to_json())
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self._clients.discard(ws)
        return ws

    def _process_text_rpc(self, raw_text: str) -> RpcReply:
        try:
            req = parse_rpc_request(raw_text)
        except ValueError as exc:
            return RpcReply(
                request_id="unknown",
                action="invalid",
                ok=False,
                error="invalid_rpc",
                message=str(exc),
            )
        if req.action == "ping":
            return RpcReply(
                request_id=req.request_id,
                action="ping",
                ok=True,
                message="pong",
                data={"monotonic_ns": self._clock.monotonic_ns()},
            )
        try:
            return self._rpc_handler(req)
        except Exception as exc:
            return RpcReply(
                request_id=req.request_id,
                action=req.action,
                ok=False,
                error=type(exc).__name__,
                message=str(exc),
            )

    async def _broadcast_loop(self) -> None:
        period = 1.0 / self._config.publish_hz
        while True:
            await asyncio.sleep(period)
            if not self._clients:
                continue
            payload = self._snapshot_provider().to_json()
            stale_clients: list[web.WebSocketResponse] = []
            for ws in list(self._clients):
                if ws.closed:
                    stale_clients.append(ws)
                    continue
                try:
                    await ws.send_str(payload)
                except Exception:
                    stale_clients.append(ws)
            for ws in stale_clients:
                self._clients.discard(ws)

    async def start(self) -> None:
        """Starts the HTTP/WebSocket server and periodic telemetry broadcaster."""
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
        """Gracefully disconnects Unity clients and shuts down the server."""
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

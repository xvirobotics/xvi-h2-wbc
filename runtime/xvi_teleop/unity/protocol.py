"""Versioned ``xvi.teleop-rpc/1`` safe control protocol for PICO Unity clients.

Only high-level, safety-bounded operator actions are permitted over WebSocket.
Raw joint targets, torque overrides, or ``rt/lowcmd`` bypass payloads are
explicitly rejected at the schema boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

UNITY_RPC_SCHEMA = "xvi.teleop-rpc/1"

ALLOWED_RPC_ACTIONS: frozenset[str] = frozenset(
    {
        "ping",
        "neck_recenter",
        "neck_hold",
        "neck_resume",
        "set_hand_profile",
    }
)


@dataclass(frozen=True)
class RpcRequest:
    """Validated safe RPC command sent by a Unity client or Operator Workbench."""

    request_id: str
    action: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RpcReply:
    """Structured RPC acknowledgement returned to the caller."""

    request_id: str
    action: str
    ok: bool
    message: str = ""
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    schema: str = UNITY_RPC_SCHEMA

    def to_json(self) -> str:
        return json.dumps(asdict(self), allow_nan=False, separators=(",", ":"))


def parse_rpc_request(raw_text: str) -> RpcRequest:
    """Parses and validates a JSON RPC command; raises ``ValueError`` on violation."""
    if len(raw_text) > 16_384:
        raise ValueError("RPC message exceeds 16 KiB limit")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("RPC payload must be a JSON object")
    if data.get("schema") != UNITY_RPC_SCHEMA:
        raise ValueError(f"Expected RPC schema {UNITY_RPC_SCHEMA!r}")

    req_id = data.get("request_id")
    if not isinstance(req_id, str) or not 1 <= len(req_id) <= 128:
        raise ValueError("request_id must be a non-empty string (<=128 chars)")

    action = data.get("action")
    if not isinstance(action, str) or action not in ALLOWED_RPC_ACTIONS:
        raise ValueError(f"Unsupported or unsafe RPC action: {action!r}")

    params = data.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("RPC params must be a JSON object")

    if action == "set_hand_profile":
        profile = params.get("profile")
        if profile not in ("general_70_100", "nominal"):
            raise ValueError(f"Unsupported hand profile: {profile!r}")

    return RpcRequest(request_id=req_id, action=action, params=params)

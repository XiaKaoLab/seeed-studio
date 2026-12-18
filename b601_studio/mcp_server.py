"""Zero-Dependency JSON-RPC 2.0 stdio MCP Server for Seeed Studio reBot Arm B601-RS.

Allows LLM agents (Claude Desktop, Antigravity, etc.) to safely inspect and command
the B601-RS arm over MCP while EVERY motion remains strictly guarded by SafetyGuard,
soft limits, Z-Fence, collision observer, and the 5-second blackbox.

Usage:
    python b601_studio/mcp_server.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any
from urllib.request import Request, urlopen

BASE_URL = os.environ.get("B601_STUDIO_URL", "http://127.0.0.1:8601")

MCP_TOOLS = [
    {
        "name": "b601_get_state",
        "description": "Read current B601-RS mode, TCP XYZ (m), 7-joint angles/torques, and safety status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "b601_move_preset",
        "description": "Smoothly move the arm to a safe preset pose: home, ready, upright, or fold.",
        "inputSchema": {
            "type": "object",
            "properties": {"preset": {"type": "string", "enum": ["home", "ready", "upright", "fold"]}},
            "required": ["preset"],
        },
    },
    {
        "name": "b601_move_cartesian",
        "description": "Move TCP to target [x, y, z] in meters (automatically clamped above Z-Fence).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "gripper": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["xyz_m"],
        },
    },
    {
        "name": "b601_set_mode",
        "description": "Switch control mode: MIT_JOINT, CARTESIAN_IK, GRAVITY_COMP, IMPEDANCE, or IDLE.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["IDLE", "MIT_JOINT", "CARTESIAN_IK", "GRAVITY_COMP", "IMPEDANCE"],
                }
            },
            "required": ["mode"],
        },
    },
    {
        "name": "b601_estop",
        "description": "Immediately trigger full-arm emergency stop and save 5-second flight blackbox.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _http_json(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(
        f"{BASE_URL}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=4.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def handle_mcp_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "b601-rs-studio-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        params = msg.get("params", {})
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "b601_get_state":
                out = _http_json("GET", "/api/state")
            elif name == "b601_move_preset":
                out = _http_json("POST", f"/api/move/preset/{args['preset']}")
            elif name == "b601_move_cartesian":
                out = _http_json(
                    "POST",
                    "/api/move/cartesian",
                    {"xyz": args["xyz_m"], "gripper": args.get("gripper")},
                )
            elif name == "b601_set_mode":
                out = _http_json("POST", "/api/mode", {"mode": args["mode"]})
            elif name == "b601_estop":
                out = _http_json("POST", "/api/estop")
            else:
                raise ValueError(f"Unknown tool: {name}")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            resp = handle_mcp_request(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

# MCP transport for stdio and embedded Studio. Created on 2026-12-25, updated 2026-12-25
"""Zero-Dependency JSON-RPC 2.0 stdio MCP Server for Seeed Studio reBot Arm B601-RS.

Allows LLM agents (Claude Desktop, Antigravity, etc.) to safely inspect and command
the B601-RS arm over MCP while EVERY motion remains strictly guarded by SafetyGuard,
soft limits, Z-Fence, collision observer, and the 5-second blackbox.

Usage:
    python b601_studio/mcp_server.py
"""

from __future__ import annotations

import base64
from contextvars import ContextVar
import json
import os
import struct
import sys
from typing import Any
from urllib.request import Request, urlopen

BASE_URL = os.environ.get("B601_STUDIO_URL", "http://127.0.0.1:8601")

_studio = ContextVar("studio_endpoint", default=BASE_URL)


def handle_embedded(msg: dict[str, Any], port: int):
    token = _studio.set(f"http://127.0.0.1:{port}")
    try:
        return handle_mcp_request(msg)
    finally:
        _studio.reset(token)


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
    {
        "name": "b601_enable",
        "description": "Safely enable all 7 joints in the active safety profile (bumpless sync q_des = q_actual).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "b601_disable_recover",
        "description": "Disable all 7 joints with bounded retry (max 5, stops immediately on fault/overtemp) to confirm RESET.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "clear_fault": {"type": "boolean", "default": False},
                "max_attempts": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
            },
        },
    },
    {
        "name": "b601_move_pose",
        "description": "Smoothly move all 7 joints (rad, J1..J6 + gripper) using a quintic trajectory under soft limits.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "joints": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                "duration": {"type": "number", "minimum": 0.3, "maximum": 10.0, "default": 1.6},
            },
            "required": ["joints"],
        },
    },
    {
        "name": "b601_camera_frame",
        "description": "Capture the latest aligned RealSense D415 RGB+depth frame metadata and optional base64 JPEG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_image": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "b601_camera_point",
        "description": "Deproject a pixel (x, y) from a recent D415 frame tick into camera-frame 3D coordinates (mm).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tick": {"type": "integer"},
                "x": {"type": "integer", "minimum": 0, "maximum": 847},
                "y": {"type": "integer", "minimum": 0, "maximum": 479},
            },
            "required": ["tick", "x", "y"],
        },
    },
    {
        "name": "b601_camera_scene",
        "description": "Run D415 tabletop RANSAC & object tracking analysis and return the JSON scene header.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stride": {"type": "integer", "enum": [1, 2, 4], "default": 2},
            },
        },
    },
    {
        "name": "b601_dynamic_grasp_status",
        "description": "Read current dynamic grasping state, tracked moving target pose/velocity, predicted intercept, and lead time.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "b601_dynamic_grasp_start",
        "description": "Start velocity-lead closed-loop dynamic grasping (requires active MIT_JOINT mode, no auto-enable).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "object_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "velocity_m_s": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "place_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "sim_mode": {"type": "string", "enum": ["linear", "oscillate", "random"]},
            },
        },
    },
    {
        "name": "b601_dynamic_grasp_stop",
        "description": "Stop active dynamic grasping and perform bumpless sync (q_des = q_actual).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _http_json(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(
        f"{_studio.get()}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=4.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_bytes(method: str, path: str) -> tuple[bytes, dict[str, str]]:
    req = Request(f"{_studio.get()}{path}", method=method)
    with urlopen(req, timeout=5.0) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.read(), headers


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
            elif name == "b601_enable":
                out = _http_json("POST", "/api/enable")
            elif name == "b601_disable_recover":
                cf = "true" if args.get("clear_fault", False) else "false"
                ma = int(args.get("max_attempts", 3))
                out = _http_json("POST", f"/api/disable/recover?clear_fault={cf}&max_attempts={ma}")
            elif name == "b601_move_pose":
                out = _http_json(
                    "POST",
                    "/api/move/pose",
                    {"joints": args["joints"], "duration": float(args.get("duration", 1.6))},
                )
            elif name == "b601_camera_frame":
                raw, headers = _http_bytes("POST", "/frame")
                split = int(headers.get("x-split", "0"))
                out = {
                    "tick": int(headers.get("x-tick", "0")),
                    "fps": float(headers.get("x-fps", "0")),
                    "valid_pct": float(headers.get("x-valid", "0")),
                    "rgb_bytes": split,
                    "depth_bytes": max(0, len(raw) - split),
                }
                content: list[dict[str, Any]] = [
                    {"type": "text", "text": json.dumps(out, ensure_ascii=False)}
                ]
                if args.get("include_image") and split > 0:
                    content.append({
                        "type": "image",
                        "mimeType": "image/jpeg",
                        "data": base64.b64encode(raw[:split]).decode("ascii"),
                    })
                return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content}}
            elif name == "b601_camera_point":
                tick = int(args["tick"])
                x = int(args["x"])
                y = int(args["y"])
                out = _http_json("GET", f"/point?tick={tick}&x={x}&y={y}")
            elif name == "b601_camera_scene":
                stride = int(args.get("stride", 2))
                raw, _ = _http_bytes("POST", f"/scene?stride={stride}")
                if len(raw) >= 4:
                    hlen = struct.unpack("<I", raw[:4])[0]
                    out = json.loads(raw[4:4 + hlen].decode("utf-8"))
                else:
                    out = {"detail": "empty scene"}
            elif name == "b601_dynamic_grasp_status":
                out = _http_json("GET", "/api/dynamic-grasp/status")
            elif name == "b601_dynamic_grasp_start":
                out = _http_json("POST", "/api/dynamic-grasp/start", args)
            elif name == "b601_dynamic_grasp_stop":
                out = _http_json("POST", "/api/dynamic-grasp/stop")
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

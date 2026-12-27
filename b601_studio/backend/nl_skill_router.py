"""Natural-Language Embodied Skill Router for B601-RS Studio.

Parses concise Chinese/English operator commands into safe, auditable robot skills
executed through `B601Controller` (all guarded by SafetyGuard & Z-Fence).
"""

from __future__ import annotations

from typing import Any


def parse_nl_command(text: str) -> dict[str, Any]:
    """Parse a natural-language command into a structured skill intent."""
    raw = text.strip()
    low = raw.lower()
    if not raw:
        return {"skill": "noop", "summary": "空指令"}

    if any(k in low for k in ("急停", "停下", "停止", "estop", "stop")):
        return {"skill": "estop", "summary": "触发全臂急停"}

    if any(k in low for k in ("回待机", "待机", "归位", "回家", "home")):
        return {"skill": "move_preset", "preset": "home", "summary": "平滑回到待机姿态"}

    if any(k in low for k in ("直立", "竖起", "zero", "零位")):
        return {"skill": "move_preset", "preset": "zero", "summary": "移动到零位姿态"}

    if any(k in low for k in ("打开夹爪", "松开", "张开", "open gripper")):
        return {"skill": "gripper", "value": 0.0, "summary": "完全打开夹爪"}

    if any(k in low for k in ("关闭夹爪", "合上夹爪", "夹紧", "close gripper")):
        return {"skill": "gripper", "value": 0.85, "summary": "闭合夹爪"}

    if any(k in low for k in ("动态抓", "移动抓", "跟踪抓", "拦截抓", "dynamic grasp", "moving grasp", "intercept")):
        place_xyz = [0.24, 0.18, 0.055]
        if any(k in low for k in ("右", "right")):
            place_xyz = [0.24, -0.20, 0.055]
        elif any(k in low for k in ("中", "前", "center", "front")):
            place_xyz = [0.34, 0.0, 0.055]
        elif any(k in low for k in ("左", "left")):
            place_xyz = [0.24, 0.20, 0.055]
        return {
            "skill": "dynamic_grasp",
            "place_xyz_m": place_xyz,
            "summary": f"启动动态目标拦截抓取并放置到 {place_xyz}",
        }

    if any(k in low for k in ("抓", "搬", "拿", "pick", "grasp")):
        place_xyz = [0.24, 0.18, 0.055]
        if any(k in low for k in ("右", "right")):
            place_xyz = [0.24, -0.20, 0.055]
        elif any(k in low for k in ("中", "前", "center", "front")):
            place_xyz = [0.34, 0.0, 0.055]
        elif any(k in low for k in ("左", "left")):
            place_xyz = [0.24, 0.20, 0.055]
        return {
            "skill": "pbvs_pick_place",
            "place_xyz_m": place_xyz,
            "summary": f"执行 7 阶段 PBVS 视觉抓取并放置到 {place_xyz}",
        }

    if any(k in low for k in ("回放", "重放", "replay")):
        return {"skill": "lerobot_replay", "summary": "回放最近录制的 LeRobot 示范轨迹"}

    return {
        "skill": "unknown",
        "summary": f"暂未识别指令“{raw}”，可尝试：把方块抓到左边 / 回待机 / 打开夹爪 / 回放示范",
    }

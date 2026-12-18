# Position and contact-aware pick/place paths for B601 simulation.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""PBVS (Position-Based Visual Servoing) 7-Stage Pick & Place Planner for B601-RS.

Computes a smooth, Z-fence-protected 7-stage waypoint sequence from a detected
3D target object position to a drop-off zone:
  1. APPROACH_PICK   (standoff above object, gripper open)
  2. DESCEND_PICK    (grasp height, gripper open)
  3. CLOSE_GRIPPER   (hold grasp pose, gripper closed)
  4. LIFT_OBJECT     (standoff above object, gripper closed)
  5. MOVE_TO_PLACE   (standoff above place zone, gripper closed)
  6. RELEASE_OBJECT  (place height, gripper open)
  7. RETREAT_CLEAR   (standoff above place zone, gripper open)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .kinematics import B601Kinematics


@dataclass(frozen=True)
class PbvsStage:
    name: str
    joints: list[float]  # 7 values: J1..J6 rad, gripper 0..1
    duration_s: float
    tcp_xyz_m: list[float]
    ik_error_mm: float


def plan_pbvs_pick_place(
    kin: B601Kinematics,
    q_current_6: Sequence[float],
    object_xyz_m: Sequence[float],
    place_xyz_m: Sequence[float],
    standoff_z_m: float = 0.085,
    z_floor_min_m: float = 0.045,
    gripper_open: float = 0.0,
    gripper_closed: float = 0.80,
    contact: bool = False,
) -> list[PbvsStage]:
    """Solve IK for all 7 Pick & Place stages with continuous seed chaining."""
    obj = [float(object_xyz_m[0]), float(object_xyz_m[1]), max(z_floor_min_m, float(object_xyz_m[2]))]
    plc = [float(place_xyz_m[0]), float(place_xyz_m[1]), max(z_floor_min_m, float(place_xyz_m[2]))]

    approach_pick = [obj[0], obj[1], obj[2] + standoff_z_m]
    grasp_pick = [obj[0], obj[1], obj[2]]
    approach_place = [plc[0], plc[1], plc[2] + standoff_z_m]
    release_place = [plc[0], plc[1], plc[2]]

    stage_specs: list[tuple[str, list[float], float, float]] = [
        ("APPROACH_PICK", approach_pick, gripper_open, 1.4),
        ("DESCEND_PICK", grasp_pick, gripper_open, 0.9),
        ("CLOSE_GRIPPER", grasp_pick, gripper_closed, 0.6),
        ("LIFT_OBJECT", approach_pick, gripper_closed, 0.9),
        ("MOVE_TO_PLACE", approach_place, gripper_closed, 1.5),
        ("RELEASE_OBJECT", release_place, gripper_open, 0.9),
        ("RETREAT_CLEAR", approach_place, gripper_open, 0.9),
    ]

    if contact:
        release_place = [plc[0], plc[1], plc[2] + 0.006]
        # The URDF coordinate increases with opening. Close only after settling.
        stage_specs = [
            ("APPROACH_PICK", approach_pick, 0.96, 1.7),
            ("DESCEND_PICK", grasp_pick, 0.96, 1.0),
            ("CLOSE_GRIPPER", grasp_pick, 0.28, 0.85),
            ("LIFT_OBJECT", approach_pick, 0.28, 0.9),
            ("MOVE_TO_PLACE", approach_place, 0.28, 1.8),
            ("LOWER_PLACE", release_place, 0.28, 0.9),
            ("RELEASE_OBJECT", release_place, 0.96, 0.75),
            ("RETREAT_CLEAR", approach_place, 0.96, 0.95),
        ]
    seed = np.asarray(q_current_6[:6], dtype=np.float64)
    stages: list[PbvsStage] = []
    for name, target_xyz, grip, dur_s in stage_specs:
        ik = kin.inverse_kinematics(
            target_xyz=target_xyz,
            target_rpy=[np.pi, 0., 0.] if contact else None,
            q_init=seed,
            max_iter=90,
            pos_tol=1e-3,
        )
        if contact and not ik.success:
            raise ValueError(f"{name} 无法竖直抓取，请调整目标位置")
        q6 = [float(v) for v in ik.q[:6]]
        seed = np.asarray(q6, dtype=np.float64)
        stages.append(
            PbvsStage(
                name=name,
                joints=q6 + [float(grip)],
                duration_s=float(dur_s),
                tcp_xyz_m=[round(v, 4) for v in target_xyz],
                ik_error_mm=round(float(ik.pos_error_m) * 1000.0, 2),
            )
        )
    return stages


def serialize_pbvs_plan(stages: list[PbvsStage]) -> list[dict[str, Any]]:
    return [
        {
            "name": s.name,
            "duration_s": s.duration_s,
            "tcp_xyz_m": s.tcp_xyz_m,
            "ik_error_mm": s.ik_error_mm,
        }
        for s in stages
    ]

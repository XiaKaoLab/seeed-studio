"""Bridge D415 `SceneTracks` camera-frame detections into B601-RS base-frame dynamic grasp observations.

Never invents or assumes an uncalibrated eye-in-hand matrix: callers must provide
an explicit, validated 4x4 rigid transform `base_from_camera_m` (meters), e.g. from
`base_from_tool @ tool_from_camera` using `hand_eye.py` output.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .dynamic_grasp import (
    WORKSPACE_X_MAX_M,
    WORKSPACE_X_MIN_M,
    WORKSPACE_Y_MAX_M,
    WORKSPACE_Y_MIN_M,
    WORKSPACE_Z_MAX_M,
)


def validate_rigid_transform(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    """Validate a 4x4 homogeneous rigid transform (meters)."""
    t = np.asarray(matrix, dtype=np.float64)
    if t.shape != (4, 4):
        raise ValueError("base_from_camera_m 必须是 4x4 矩阵")
    if not np.isfinite(t).all():
        raise ValueError("base_from_camera_m 包含非有限数值")
    if not np.allclose(t[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6, rtol=0.0):
        raise ValueError("base_from_camera_m 最后一行必须为 [0, 0, 0, 1]")
    rot = t[:3, :3]
    if np.linalg.det(rot) <= 0.0 or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4, rtol=0.0):
        raise ValueError("base_from_camera_m 旋转部分不是有效正交矩阵")
    return t


def camera_to_base_observation(
    obj: dict[str, Any],
    base_from_camera_m: Sequence[Sequence[float]],
    z_floor_min_m: float = 0.045,
) -> dict[str, Any]:
    """Convert one D415 `SceneTracks` object dict (mm / mm/s) into base-frame meters."""
    t_bc = validate_rigid_transform(base_from_camera_m)
    xyz_mm = obj.get("xyz")
    if xyz_mm is None or len(xyz_mm) != 3:
        raise ValueError("D415 目标缺少有效的 xyz (mm)")
    p_cam_m = np.asarray(xyz_mm, dtype=np.float64) * 0.001
    if not np.isfinite(p_cam_m).all():
        raise ValueError("D415 目标 xyz 包含非有限数值")
    p_base_m = t_bc[:3, :3] @ p_cam_m + t_bc[:3, 3]

    vel_mm_s = obj.get("velocity_mm_s")
    if vel_mm_s is not None and len(vel_mm_s) == 3:
        v_cam_m_s = np.asarray(vel_mm_s, dtype=np.float64) * 0.001
        if not np.isfinite(v_cam_m_s).all():
            raise ValueError("D415 目标 velocity_mm_s 包含非有限数值")
        # Velocity transforms by rotation only (no translation)
        v_base_m_s: list[float] | None = (t_bc[:3, :3] @ v_cam_m_s).tolist()
    else:
        v_base_m_s = None

    in_workspace = (
        WORKSPACE_X_MIN_M <= float(p_base_m[0]) <= WORKSPACE_X_MAX_M
        and WORKSPACE_Y_MIN_M <= float(p_base_m[1]) <= WORKSPACE_Y_MAX_M
        and z_floor_min_m <= float(p_base_m[2]) <= WORKSPACE_Z_MAX_M
    )
    track_id = obj.get("track_id")
    return {
        "xyz_m": [float(v) for v in p_base_m],
        "velocity_m_s": [float(v) for v in v_base_m_s] if v_base_m_s is not None else None,
        "track_id": int(track_id) if track_id is not None else None,
        "name": obj.get("name"),
        "in_workspace": in_workspace,
    }


def select_d415_track(
    objects: Sequence[dict[str, Any]],
    base_from_camera_m: Sequence[Sequence[float]],
    preferred_track_id: int | None = None,
    preferred_name: str | None = None,
    z_floor_min_m: float = 0.045,
) -> dict[str, Any] | None:
    """Select the best reachable D415 track in robot base frame."""
    t_bc = validate_rigid_transform(base_from_camera_m)
    candidates: list[dict[str, Any]] = []
    for obj in objects:
        if obj.get("xyz") is None:
            continue
        if preferred_name is not None and obj.get("name") != preferred_name:
            continue
        try:
            obs = camera_to_base_observation(obj, t_bc, z_floor_min_m=z_floor_min_m)
        except ValueError:
            continue
        if preferred_track_id is not None and obs["track_id"] == preferred_track_id:
            return obs
        if obs["in_workspace"]:
            candidates.append(obs)
    if not candidates:
        return None
    # Prefer the candidate closest to the center of the tabletop work zone
    center = (0.31, 0.0, 0.08)
    candidates.sort(key=lambda o: math.dist(o["xyz_m"], center))
    return candidates[0]

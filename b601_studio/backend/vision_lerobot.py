# Record goal context for closed-loop imitation learning.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Eye-in-Hand Calibration, PBVS Visual Servoing & LeRobot-Compatible Episode Recorder.

Uses official B601-RS wrist camera mount geometry (D435i / D405) to project camera-frame
object detections into base world coordinates, compute smooth PBVS approach targets,
and record aligned (observation.state, action, tcp_xyz, tau_ext) demonstration episodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import LOGS_DIR
from .kinematics.solver import make_transform

EPISODES_DIR = LOGS_DIR / "episodes"


@dataclass(frozen=True)
class EyeInHandCalibration:
    camera_model: str = "realsense_d435i"
    # Official wrist camera mount offset relative to link6 flange (m, rad)
    xyz_in_link6_m: tuple[float, float, float] = (0.042, 0.0, 0.068)
    rpy_in_link6_rad: tuple[float, float, float] = (0.0, 0.22, 0.0)

    def transform_matrix(self) -> np.ndarray:
        return make_transform(self.xyz_in_link6_m, self.rpy_in_link6_rad)


def camera_point_to_world(
    T_world_link6: np.ndarray,
    p_obj_cam_m: Sequence[float],
    calib: EyeInHandCalibration | None = None,
) -> list[float]:
    """Transform a 3D point detected in the wrist camera frame into robot base frame."""
    c = calib or EyeInHandCalibration()
    T_world_cam = T_world_link6 @ c.transform_matrix()
    p_h = np.array([float(p_obj_cam_m[0]), float(p_obj_cam_m[1]), float(p_obj_cam_m[2]), 1.0])
    p_w = (T_world_cam @ p_h)[:3]
    return [float(p_w[0]), float(p_w[1]), float(p_w[2])]


def compute_pbvs_grasp_target(
    T_world_link6: np.ndarray,
    p_obj_cam_m: Sequence[float],
    standoff_z_m: float = 0.06,
    z_floor_min_m: float = 0.04,
    calib: EyeInHandCalibration | None = None,
) -> dict[str, Any]:
    """Compute world-frame PBVS pre-grasp & grasp coordinates from a wrist-camera detection."""
    p_obj_w = camera_point_to_world(T_world_link6, p_obj_cam_m, calib=calib)
    grasp_z = max(z_floor_min_m, p_obj_w[2])
    approach_z = max(z_floor_min_m + 0.02, grasp_z + standoff_z_m)
    return {
        "object_world_m": [round(v, 4) for v in p_obj_w],
        "approach_xyz_m": [round(p_obj_w[0], 4), round(p_obj_w[1], 4), round(approach_z, 4)],
        "grasp_xyz_m": [round(p_obj_w[0], 4), round(p_obj_w[1], 4), round(grasp_z, 4)],
    }


class LeRobotEpisodeRecorder:
    """Records synchronized 30 Hz demonstration episodes in LeRobot-compatible JSONL format."""

    def __init__(self, episodes_dir: Path | None = None) -> None:
        self.episodes_dir = episodes_dir or EPISODES_DIR
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.recording: bool = False
        self.task_prompt: str = ""
        self._frames: list[dict[str, Any]] = []
        self._episode_idx: int = len(list(self.episodes_dir.glob("episode_*.jsonl")))

    def start(self, task_prompt: str = "pick_and_place") -> dict[str, Any]:
        self.recording = True
        self.task_prompt = task_prompt
        self._frames.clear()
        return {"recording": True, "task": task_prompt}

    def append_frame(
        self,
        timestamp_s: float,
        q_actual_7: Sequence[float],
        q_action_7: Sequence[float],
        tcp_xyz_m: Sequence[float],
        tau_ext_6_nm: Sequence[float],
        scene: dict[str, Any] | None = None,
    ) -> None:
        if not self.recording:
            return
        self._frames.append(
            {
                "frame_index": len(self._frames),
                "timestamp_s": round(float(timestamp_s), 4),
                "task": self.task_prompt,
                "observation.state": [round(float(v), 5) for v in q_actual_7],
                "action": [round(float(v), 5) for v in q_action_7],
                "observation.tcp_xyz_m": [round(float(v), 4) for v in tcp_xyz_m],
                "observation.tau_ext_nm": [round(float(v), 3) for v in tau_ext_6_nm],
            }
        )

        if scene is not None:
            for key in ("object_xyz_m", "place_xyz_m", "grasped"):
                self._frames[-1]["observation." + key] = scene[key]

    def stop_and_save(self) -> dict[str, Any]:
        self.recording = False
        self._episode_idx += 1
        fname = f"episode_{self._episode_idx:04d}.jsonl"
        out_path = self.episodes_dir / fname
        meta = {
            "schema": "lerobot_b601_rs_v1",
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "task": self.task_prompt,
            "frame_count": len(self._frames),
        }
        with out_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
            for row in self._frames:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        count = len(self._frames)
        self._frames.clear()
        return {"saved": True, "file": fname, "path": str(out_path), "frame_count": count}

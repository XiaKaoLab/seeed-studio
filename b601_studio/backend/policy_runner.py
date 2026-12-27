# Low-latency B601-RS policy execution.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""100 Hz Embodied Policy Runner (Closed-Loop Visual Servo + ACT/VLA Remote Bridge).

Follows the standard LeRobot observation -> action contract:
  obs = {
    "observation.state": [q1..q6, gripper],
    "observation.tcp_xyz_m": [x, y, z],
    "observation.object_xyz_m": [ox, oy, oz],
    "observation.place_xyz_m": [px, py, pz],
    "observation.grasped": bool,
    "observation.tau_ext_nm": [t1..t6],
  }
  action = [q1_cmd..q6_cmd, gripper_cmd]
"""

from __future__ import annotations

import math
import time
from typing import Any, Protocol

import numpy as np

from .kinematics import B601Kinematics
from .rust_bridge import RustKernelBridge


class EmbodiedPolicy(Protocol):
    name: str

    def reset(self) -> None: ...

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]: ...


class ClosedLoopVisualServoPolicy:
    """Reactive 100 Hz closed-loop policy powered by Rust microsecond DLS-IK kernel."""

    name = "visual_servo_rust_100hz"

    def __init__(self, kin: B601Kinematics, z_floor_min_m: float = 0.045) -> None:
        self.kin = kin
        self.z_floor_min_m = z_floor_min_m
        self.phase: str = "APPROACH"
        self.step_count: int = 0
        self.last_inference_us: float = 0.0
        self._rust = RustKernelBridge()
        self.backend: str = "rust_native" if self._rust.available else "python"
        self.binding = self._rust.tracking.binding if self._rust.tracking else (
            "ctypes" if self._rust.available else "python"
        )

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.step_count = 0
        self.last_inference_us = 0.0

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        t0 = time.perf_counter()
        self.step_count += 1
        q_cur = obs["observation.state"][:6]
        tcp = obs["observation.tcp_xyz_m"]
        obj = obs["observation.object_xyz_m"]
        plc = obs["observation.place_xyz_m"]
        grasped = bool(obs.get("observation.grasped", False))
        normal = obs.get("observation.normal_n")
        has_tactile = normal is not None and len(normal) >= 2

        standoff = 0.085
        obj_z = max(self.z_floor_min_m, float(obj[2]))
        plc_z = max(self.z_floor_min_m, float(plc[2]))

        # Tactile-grounded contact handling: when real pad forces are provided,
        # require square Z alignment before closing and command vertical LIFT
        # once bilateral pad force confirms grip on the table (resolving the
        # ContactScene on_table -> grasped deadlock).
        tactile_override = False
        target_xyz: list[float] | None = None
        grip = 0.0
        holding_contact = False
        if has_tactile:
            xy_dist = math.hypot(tcp[0] - obj[0], tcp[1] - obj[1])
            z_dist = abs(tcp[2] - obj_z)
            obj_at_place = math.hypot(obj[0] - plc[0], obj[1] - plc[1]) <= 0.028
            min_n = min(float(normal[0]), float(normal[1]))
            holding_contact = grasped or (min_n >= 1.0 and xy_dist <= 0.045)
            if not grasped:
                if obj_at_place and abs(tcp[2] - plc_z) <= 0.030:
                    # Cube has already touched down at the place target -> open jaws and release.
                    tactile_override = True
                    self.phase = "RELEASE"
                    target_xyz = [plc[0], plc[1], plc_z]
                    grip = 0.0
                elif not obj_at_place and min_n >= 1.0 and xy_dist <= 0.045:
                    tactile_override = True
                    if obj_z > 0.092:
                        # Cube is cleanly airborne between the pads: continue carrying smoothly.
                        plc_xy_dist = math.hypot(tcp[0] - plc[0], tcp[1] - plc[1])
                        if plc_xy_dist > 0.022:
                            self.phase = "CARRY_TO_PLACE"
                            target_xyz = [plc[0], plc[1], plc_z + standoff]
                        else:
                            self.phase = "LOWER_PLACE"
                            target_xyz = [plc[0], plc[1], plc_z]
                    else:
                        self.phase = "LIFT"
                        target_xyz = [obj[0], obj[1], obj_z + standoff]
                    grip = 0.85
                elif not obj_at_place and xy_dist <= 0.035 and 0.016 < z_dist <= 0.025:
                    tactile_override = True
                    self.phase = "DESCEND"
                    target_xyz = [obj[0], obj[1], obj_z]
                    grip = 0.0
            else:
                # While carrying in contact physics, lift cleanly before sweeping sideways and clamp speed.
                tactile_override = True
                plc_xy_dist = math.hypot(tcp[0] - plc[0], tcp[1] - plc[1])
                if float(tcp[2]) < 0.092 and obj_z < 0.092 and plc_xy_dist > 0.045:
                    self.phase = "LIFT"
                    target_xyz = [obj[0], obj[1], obj_z + standoff]
                    grip = 0.85
                elif plc_xy_dist > 0.022:
                    self.phase = "CARRY_TO_PLACE"
                    target_xyz = [plc[0], plc[1], plc_z + standoff]
                    grip = 0.85
                elif abs(tcp[2] - plc_z) > 0.018:
                    self.phase = "LOWER_PLACE"
                    target_xyz = [plc[0], plc[1], plc_z]
                    grip = 0.85
                else:
                    self.phase = "RELEASE"
                    target_xyz = [plc[0], plc[1], plc_z]
                    grip = 0.0

        if not tactile_override and self._rust.tracking is not None:
            action, self.phase = self._rust.tracking.predict(obs, self.z_floor_min_m)
            self.last_inference_us = (time.perf_counter() - t0) * 1e6
            return action, self.phase

        if not tactile_override and self._rust.available:
            action, phase, _err = self._rust.policy_visual_servo_step(
                q_cur, tcp, obj, plc, grasped, self.z_floor_min_m
            )
            self.phase = phase
            self.last_inference_us = (time.perf_counter() - t0) * 1e6
            return action, phase

        if not tactile_override:
            if not grasped:
                xy_dist = math.hypot(tcp[0] - obj[0], tcp[1] - obj[1])
                z_dist = abs(tcp[2] - obj_z)
                z_tol = 0.016 if has_tactile else 0.025
                if xy_dist > 0.035:
                    self.phase = "TRACK_ABOVE"
                    target_xyz = [obj[0], obj[1], obj_z + standoff]
                    grip = 0.0
                elif z_dist > z_tol:
                    self.phase = "DESCEND"
                    target_xyz = [obj[0], obj[1], obj_z]
                    grip = 0.0
                else:
                    self.phase = "GRASP"
                    target_xyz = [obj[0], obj[1], obj_z]
                    grip = 0.82
            else:
                plc_xy_dist = math.hypot(tcp[0] - plc[0], tcp[1] - plc[1])
                if plc_xy_dist > 0.035:
                    self.phase = "CARRY_TO_PLACE"
                    target_xyz = [plc[0], plc[1], plc_z + standoff]
                    grip = 0.82
                elif abs(tcp[2] - plc_z) > 0.025:
                    self.phase = "LOWER_PLACE"
                    target_xyz = [plc[0], plc[1], plc_z]
                    grip = 0.82
                else:
                    self.phase = "RELEASE"
                    target_xyz = [plc[0], plc[1], plc_z]
                    grip = 0.0

        ik = self.kin.inverse_kinematics(
            target_xyz=target_xyz,
            target_rpy=None,
            q_init=np.asarray(q_cur, dtype=np.float64),
            max_iter=35,
            pos_tol=2e-3,
        )
        # Smooth proportional blend toward IK solution for reactive tracking
        alpha = 0.35
        max_dq = 0.14 if holding_contact else 1.0
        q_next = [
            q_cur[i] + max(-max_dq, min(max_dq, alpha * (float(ik.q[i]) - q_cur[i])))
            for i in range(6)
        ]
        self.last_inference_us = (time.perf_counter() - t0) * 1e6
        return q_next + [grip], self.phase

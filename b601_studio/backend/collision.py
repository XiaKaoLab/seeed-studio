"""Self-Collision Capsule Distance, Workspace Obstacle Potential Field & Time-Optimal Scaling."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass
class ObstacleSphere:
    id: str
    name: str
    center_m: tuple[float, float, float]
    radius_m: float
    influence_m: float = 0.09  # Repulsive potential field margin (90 mm)


def _segment_distance(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> float:
    """Exact minimum Euclidean distance between 3D line segments [p1,q1] and [p2,q2] (zero-alloc scalar)."""
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
    p2x, p2y, p2z = float(p2[0]), float(p2[1]), float(p2[2])
    d1x = float(q1[0]) - p1x
    d1y = float(q1[1]) - p1y
    d1z = float(q1[2]) - p1z
    d2x = float(q2[0]) - p2x
    d2y = float(q2[1]) - p2y
    d2z = float(q2[2]) - p2z
    rx = p1x - p2x
    ry = p1y - p2y
    rz = p1z - p2z

    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz

    if a <= 1e-12 and e <= 1e-12:
        return math.sqrt(rx * rx + ry * ry + rz * rz)
    if a <= 1e-12:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = d1x * rx + d1y * ry + d1z * rz
        if e <= 1e-12:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = d1x * d2x + d1y * d2y + d1z * d2z
            denom = a * e - b * b
            if denom > 1e-12:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))

    dx = (p1x + d1x * s) - (p2x + d2x * t)
    dy = (p1y + d1y * s) - (p2y + d2y * t)
    dz = (p1z + d1z * s) - (p2z + d2z * t)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class CollisionAvoidance:
    """Checks non-adjacent link capsule self-collision and computes obstacle repulsion."""

    # Approximate capsule radii (meters) for B601-RS links
    CAPSULE_RADII = {
        "base": 0.055,
        "upper_arm": 0.038,
        "forearm": 0.032,
        "wrist": 0.035,
    }

    def __init__(self) -> None:
        self.obstacles: list[ObstacleSphere] = []
        self.min_clearance_mm: float = 999.0
        self.self_collision_warning: bool = False

    def check_self_collision(
        self,
        joint_origins: Sequence[np.ndarray],
        tcp_xyz_m: Sequence[float],
    ) -> dict[str, Any]:
        """Check clearance between non-adjacent arm capsules (base vs forearm/wrist, upper vs wrist)."""
        p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        p1 = joint_origins[0]
        p2 = joint_origins[1]
        p3 = joint_origins[2]
        p4 = joint_origins[3]
        p_tcp = np.asarray(tcp_xyz_m, dtype=np.float64)

        # Non-adjacent capsule pairs: (base[p0..p1] vs forearm[p3..p4]), (base[p0..p1] vs wrist[p4..tcp]),
        # and (upper_arm[p2..p3] vs wrist[p4..tcp])
        d_base_fore = _segment_distance(p0, p1, p3, p4) - (
            self.CAPSULE_RADII["base"] + self.CAPSULE_RADII["forearm"]
        )
        d_base_wrist = _segment_distance(p0, p1, p4, p_tcp) - (
            self.CAPSULE_RADII["base"] + self.CAPSULE_RADII["wrist"]
        )
        d_upper_wrist = _segment_distance(p2, p3, p4, p_tcp) - (
            self.CAPSULE_RADII["upper_arm"] + self.CAPSULE_RADII["wrist"]
        )

        min_m = min(d_base_fore, d_base_wrist, d_upper_wrist)
        self.min_clearance_mm = round(min_m * 1000.0, 1)
        self.self_collision_warning = self.min_clearance_mm < 25.0
        return {
            "min_clearance_mm": self.min_clearance_mm,
            "warning": self.self_collision_warning,
            "collision": self.min_clearance_mm < 5.0,
        }

    def add_obstacle(
        self,
        obs_id: str,
        name: str,
        center_m: tuple[float, float, float],
        radius_m: float,
        influence_m: float = 0.09,
    ) -> ObstacleSphere:
        obs = ObstacleSphere(obs_id, name, center_m, radius_m, influence_m)
        self.obstacles = [o for o in self.obstacles if o.id != obs_id] + [obs]
        return obs

    def clear_obstacles(self) -> None:
        self.obstacles.clear()

    def compute_obstacle_repulsive_force_n(self, tcp_xyz_m: Sequence[float]) -> np.ndarray:
        """Khatib artificial potential field repulsive force (Newtons) pushing TCP away from obstacles."""
        f_total = np.zeros(3, dtype=np.float64)
        if not self.obstacles:
            return f_total
        p = np.asarray(tcp_xyz_m, dtype=np.float64)
        for obs in self.obstacles:
            c = np.asarray(obs.center_m, dtype=np.float64)
            diff = p - c
            dist = float(np.linalg.norm(diff))
            surface_dist = dist - obs.radius_m
            if surface_dist < obs.influence_m and dist > 1e-6:
                n_hat = diff / dist
                penetration = obs.influence_m - max(0.005, surface_dist)
                mag = min(55.0, 420.0 * penetration)
                f_total += mag * n_hat
        return f_total

    def status_dict(self) -> dict[str, Any]:
        return {
            "min_clearance_mm": self.min_clearance_mm,
            "self_collision_warning": self.self_collision_warning,
            "obstacle_count": len(self.obstacles),
        }


def compute_min_quintic_duration_s(
    q_start: Sequence[float],
    q_end: Sequence[float],
    max_joint_vel_rad_s: float,
    min_duration_s: float = 0.35,
) -> float:
    """Exact minimum duration for quintic s(u)=10u^3-15u^4+6u^5 (peak ds/du = 1.875) to respect v_max."""
    vmax = max(0.2, float(max_joint_vel_rad_s))
    max_dq = max((abs(float(b) - float(a)) for a, b in zip(q_start[:6], q_end[:6])), default=0.0)
    t_vel = (1.875 * max_dq) / vmax
    return max(min_duration_s, round(t_vel, 3))

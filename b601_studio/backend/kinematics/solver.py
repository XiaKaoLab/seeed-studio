# URDF transforms, gravity and inverse kinematics for the B601-RS.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Pure-NumPy Forward/Inverse Kinematics, Jacobian, and Analytical Gravity Compensation.

Built directly on top of the official ReBot_Arm_RS.urdf measured geometry & inertia tables.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..config import GRIPPER_FINGER_MAX_M
from .urdf_model import JointDef, UrdfRobotModel


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis XYZ (= intrinsic ZYX) rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) from a 3x3 rotation matrix matching rpy_to_matrix."""
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) < 1e-6:
        roll = 0.0
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    else:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return (roll, pitch, yaw)


def axis_angle_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    """Rodrigues rotation formula."""
    ax = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(ax)
    if n < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3, dtype=np.float64)
    u = ax / n
    ux, uy, uz = u
    c = math.cos(angle)
    s = math.sin(angle)
    v = 1.0 - c
    return np.array(
        [
            [c + ux * ux * v, ux * uy * v - uz * s, ux * uz * v + uy * s],
            [uy * ux * v + uz * s, c + uy * uy * v, uy * uz * v - ux * s],
            [uz * ux * v - uy * s, uz * uy * v + ux * s, c + uz * uz * v],
        ],
        dtype=np.float64,
    )


def make_transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_matrix(rpy[0], rpy[1], rpy[2])
    T[:3, 3] = xyz
    return T


def rotation_error_vector(R_current: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """Orientation error vector in world frame using skew-symmetric log map."""
    R_err = R_target @ R_current.T
    trace = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
    theta = math.acos(float(trace))
    if theta < 1e-6:
        return 0.5 * np.array(
            [
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ],
            dtype=np.float64,
        )
    s = theta / (2.0 * math.sin(theta))
    return s * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )


def quintic_blend(u: float) -> tuple[float, float, float]:
    """Minimum-jerk 5th-order polynomial s(u), ds/du, d2s/du2 for u in [0, 1]."""
    u = max(0.0, min(1.0, u))
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    s = 10.0 * u3 - 15.0 * u4 + 6.0 * u5
    ds = 30.0 * u2 - 60.0 * u3 + 30.0 * u4
    dds = 60.0 * u - 180.0 * u2 + 120.0 * u3
    return s, ds, dds


@dataclass
class FKResult:
    transforms: dict[str, np.ndarray]
    tcp_transform: np.ndarray
    tcp_xyz: tuple[float, float, float]
    tcp_rpy: tuple[float, float, float]
    joint_origins: list[np.ndarray]
    joint_axes: list[np.ndarray]


@dataclass
class IKResult:
    success: bool
    q: list[float]
    pos_error_m: float
    ori_error_rad: float
    iterations: int


@dataclass
class StateBundle:
    """Combined single-pass FK + Jacobian + manipulability + gravity torques for 200 Hz loop."""

    fk: FKResult
    jacobian: np.ndarray
    manipulability: float
    gravity_torques: list[float]


class B601Kinematics:
    """Kinematic and static gravity solver for ReBot Arm B601-RS."""

    # Tip offset in link6 frame: gripper_end is at z=0.16621m, fingertips extend to ~0.185m
    TCP_IN_LINK6 = np.array([0.0, 0.0, 0.185], dtype=np.float64)

    def __init__(self, model: UrdfRobotModel) -> None:
        self.model = model
        self._origin_tf: dict[str, np.ndarray] = {
            j.name: make_transform(j.origin_xyz, j.origin_rpy) for j in model.joints
        }
        # Pre-normalize joint axes & pre-pack link CoM tuples for zero-alloc hot loops
        self._joint_axis_vec: dict[str, tuple[float, float, float]] = {}
        for j in model.joints:
            ax, ay, az = j.axis
            n = math.sqrt(ax * ax + ay * ay + az * az)
            self._joint_axis_vec[j.name] = (ax / n, ay / n, az / n) if n > 1e-12 else (0.0, 0.0, 1.0)

        self._arm_joints: list[JointDef] = [
            model.joint_by_name[f"joint{i}"] for i in range(1, 7)
        ]
        self.lower = np.array([j.lower for j in self._arm_joints], dtype=np.float64)
        self.upper = np.array([j.upper for j in self._arm_joints], dtype=np.float64)
        self.q_mid = 0.5 * (self.lower + self.upper)

        # Assign each moving link to its nearest arm joint in FK traversal order.
        # A homogeneous [m*c, m] transforms directly into the world first moment.
        arm_index = {joint.name: i for i, joint in enumerate(self._arm_joints)}
        owner = {model.root_link: -1}
        self._moments: list[list[tuple[str, np.ndarray]]] = [[] for _ in self._arm_joints]
        masses = [0.0] * len(self._arm_joints)
        for joint in model.joints:
            parent = owner[joint.parent]
            index = arm_index.get(joint.name, parent)
            if joint.name in arm_index and index != parent + 1:
                raise ValueError("B601 gravity requires a serial chain from joint1 to joint6")
            owner[joint.child] = index
            link = model.links[joint.child]
            if index >= 0 and link.mass > 0.0:
                moment = link.mass * np.array((*link.com_xyz, 1.0), dtype=np.float64)
                self._moments[index].append((joint.child, moment))
                masses[index] += link.mass
        for i in range(len(masses) - 2, -1, -1):
            masses[i] += masses[i + 1]
        self._downstream_mass = tuple(masses)

    def forward_kinematics(self, q6: Sequence[float], gripper_norm: float = 0.5) -> FKResult:
        """Compute 4x4 world transforms for every URDF link plus TCP pose (homogeneous transforms)."""
        q_map = {
            "joint1": float(q6[0]),
            "joint2": float(q6[1]),
            "joint3": float(q6[2]),
            "joint4": float(q6[3]),
            "joint5": float(q6[4]),
            "joint6": float(q6[5]),
        }
        finger_travel = max(0.0, min(1.0, float(gripper_norm))) * GRIPPER_FINGER_MAX_M

        transforms: dict[str, np.ndarray] = {self.model.root_link: np.eye(4, dtype=np.float64)}
        joint_origins: list[np.ndarray] = []
        joint_axes: list[np.ndarray] = []
        # One scratch rotation per FK call. Matrix products own their results.
        z_rotation = np.eye(4, dtype=np.float64)

        for j in self.model.joints:
            origin = transforms[j.parent] @ self._origin_tf[j.name]
            R_orig = origin[:3, :3]
            if j.joint_type == "revolute":
                angle = q_map[j.name]
                ux, uy, uz = self._joint_axis_vec[j.name]
                # Fast axis-aligned Z rotation (all 6 B601-RS revolute joints rotate about +/-Z!)
                c = math.cos(angle)
                s = math.sin(angle)
                if ux == 0.0 and uy == 0.0:
                    sz = s if uz > 0.0 else -s
                    z_rotation[0, 0] = z_rotation[1, 1] = c
                    z_rotation[0, 1] = -sz
                    z_rotation[1, 0] = sz
                    R_mot = z_rotation
                    axis_world = R_orig[:, 2] if uz > 0.0 else -R_orig[:, 2]
                else:
                    v = 1.0 - c
                    R_mot = np.eye(4)
                    R_mot[:3, :3] = np.array(
                        [
                            [c + ux * ux * v, ux * uy * v - uz * s, ux * uz * v + uy * s],
                            [uy * ux * v + uz * s, c + uy * uy * v, uy * uz * v - ux * s],
                            [uz * ux * v - uy * s, uz * uy * v + ux * s, c + uz * uz * v],
                        ],
                        dtype=np.float64,
                    )
                    axis_world = R_orig @ np.array([ux, uy, uz], dtype=np.float64)
                transforms[j.child] = origin @ R_mot
                joint_origins.append(origin[:3, 3])
                joint_axes.append(axis_world)
            else:
                if j.joint_type == "prismatic":
                    uz = self._joint_axis_vec[j.name][2]
                    origin[:3, 3] += origin[:3, 2] * (finger_travel if uz > 0.0 else -finger_travel)
                transforms[j.child] = origin

        T_link6 = transforms["link6"]
        T_tcp = T_link6.copy()
        T_tcp[:3, 3] = T_link6[:3, 3] + T_link6[:3, :3] @ self.TCP_IN_LINK6

        tcp_xyz = (float(T_tcp[0, 3]), float(T_tcp[1, 3]), float(T_tcp[2, 3]))
        tcp_rpy = matrix_to_rpy(T_tcp[:3, :3])

        return FKResult(
            transforms=transforms,
            tcp_transform=T_tcp,
            tcp_xyz=tcp_xyz,
            tcp_rpy=tcp_rpy,
            joint_origins=joint_origins,
            joint_axes=joint_axes,
        )

    def compute_state_bundle(
        self,
        q6: Sequence[float],
        gripper_norm: float = 0.5,
        g_vec: tuple[float, float, float] = (0.0, 0.0, -9.81),
    ) -> StateBundle:
        """Single-pass FK + 6x6 geometric Jacobian + manipulability + gravity torques (< 0.3 ms)."""
        fk = self.forward_kinematics(q6, gripper_norm=gripper_norm)
        px, py, pz = fk.tcp_xyz
        J = np.empty((6, 6), dtype=np.float64)
        gx, gy, gz = -g_vec[0], -g_vec[1], -g_vec[2]
        tau_g = [0.0] * 6
        mx = my = mz = 0.0
        for i in range(5, -1, -1):
            zx, zy, zz = fk.joint_axes[i].tolist()
            x, y, z = fk.joint_origins[i].tolist()
            rx, ry, rz = px - x, py - y, pz - z
            J[0, i] = zy * rz - zz * ry
            J[1, i] = zz * rx - zx * rz
            J[2, i] = zx * ry - zy * rx
            J[3, i] = zx
            J[4, i] = zy
            J[5, i] = zz

            # Sum each link once, including both moving fingers at their actual opening.
            for name, local in self._moments[i]:
                cx, cy, cz, _ = (fk.transforms[name] @ local).tolist()
                mx += cx
                my += cy
                mz += cz
            mass = self._downstream_mass[i]
            dx, dy, dz = mx - mass * x, my - mass * y, mz - mass * z
            tau_g[i] = (
                gx * (zy * dz - zz * dy)
                + gy * (zz * dx - zx * dz)
                + gz * (zx * dy - zy * dx)
            )

        # Square 6x6 Jacobian: sqrt(det(J Jᵀ)) = |det(J)|.
        manipulability = abs(float(np.linalg.det(J)))

        return StateBundle(
            fk=fk,
            jacobian=J,
            manipulability=manipulability,
            gravity_torques=tau_g,
        )

    def geometric_jacobian(self, q6: Sequence[float]) -> tuple[np.ndarray, float]:
        """Return 6x6 geometric Jacobian J(q) at TCP and Yoshikawa manipulability index."""
        bundle = self.compute_state_bundle(q6)
        return bundle.jacobian, bundle.manipulability

    def gravity_torques(
        self,
        q6: Sequence[float],
        gripper_norm: float = 0.5,
        g_vec: tuple[float, float, float] = (0.0, 0.0, -9.81),
    ) -> list[float]:
        """Exact analytical gravity compensation torque tau_g(q) = dU/dq for joints 1..6 (Nm)."""
        return self.compute_state_bundle(q6, gripper_norm=gripper_norm, g_vec=g_vec).gravity_torques

    def potential_energy(
        self,
        q6: Sequence[float],
        gripper_norm: float = 0.5,
        g_vec: tuple[float, float, float] = (0.0, 0.0, -9.81),
    ) -> float:
        """Total gravitational potential energy U(q) = -sum m_k * g . p_com,k (Joules)."""
        fk = self.forward_kinematics(q6, gripper_norm=gripper_norm)
        g = np.asarray(g_vec, dtype=np.float64)
        U = 0.0
        for lname, ldef in self.model.links.items():
            if ldef.mass <= 0.0:
                continue
            T = fk.transforms[lname]
            p_com = (T @ np.array([*ldef.com_xyz, 1.0], dtype=np.float64))[:3]
            U -= ldef.mass * float(np.dot(g, p_com))
        return U

    def inverse_kinematics(
        self,
        target_xyz: Sequence[float],
        target_rpy: Sequence[float] | None = None,
        q_init: Sequence[float] | None = None,
        max_iter: int = 120,
        pos_tol: float = 1e-3,
        ori_tol: float = 2e-2,
        damping: float = 0.04,
    ) -> IKResult:
        """Damped Least Squares IK with joint limit clamping & null-space comfort bias."""
        p_des = np.asarray(target_xyz, dtype=np.float64)
        R_des = rpy_to_matrix(*target_rpy) if target_rpy is not None else None
        q = (
            np.asarray(q_init, dtype=np.float64).copy()
            if q_init is not None
            else self.q_mid.copy()
        )
        q = np.clip(q, self.lower, self.upper)

        pos_err = float("inf")
        ori_err = 0.0
        iters = 0

        for it in range(1, max_iter + 1):
            iters = it
            bundle = self.compute_state_bundle(q)
            fk = bundle.fk
            e_p = p_des - fk.tcp_transform[:3, 3]
            pos_err = float(np.linalg.norm(e_p))

            J = bundle.jacobian
            # Adaptive singularity damping when manipulability drops below 0.003
            sing_boost = 0.08 if bundle.manipulability < 0.003 else 0.0

            if R_des is not None:
                e_o = rotation_error_vector(fk.tcp_transform[:3, :3], R_des)
                ori_err = float(np.linalg.norm(e_o))
                if pos_err < pos_tol and ori_err < ori_tol:
                    return IKResult(True, q.tolist(), pos_err, ori_err, iters)

                err = np.concatenate([e_p, 0.65 * e_o])
                lam = damping + sing_boost + 0.02 * min(pos_err, 0.5)
                JT = J.T
                dq = JT @ np.linalg.solve(J @ JT + (lam * lam) * np.eye(6), err)
            else:
                ori_err = 0.0
                if pos_err < pos_tol:
                    return IKResult(True, q.tolist(), pos_err, 0.0, iters)

                Jv = J[:3, :]
                lam = damping + sing_boost
                JvT = Jv.T
                A = Jv @ JvT + (lam * lam) * np.eye(3)
                J_pinv = JvT @ np.linalg.inv(A)
                dq_primary = J_pinv @ e_p
                # Gentle null-space regularization toward comfortable mid-range
                null_proj = np.eye(6) - J_pinv @ Jv
                dq_null = 0.04 * (self.q_mid - q)
                dq = dq_primary + null_proj @ dq_null

            # Limit step size for smooth convergence
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq = dq * (0.25 / step_norm)

            q = np.clip(q + dq, self.lower, self.upper)

        success = pos_err < max(pos_tol * 3.0, 0.004) and (
            R_des is None or ori_err < max(ori_tol * 3.0, 0.06)
        )
        return IKResult(success, q.tolist(), pos_err, ori_err, iters)

# Six-axis inverse dynamics with opening-dependent gripper inertia.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Recursive Newton-Euler Algorithm (RNEA) Full Inverse Dynamics for ReBot Arm B601-RS.

Computes tau = M(q)*ddq + C(q, dq)*dq + g(q) using the official measured link masses,
centers of mass, and 3x3 inertia tensors parsed directly from `ReBot_Arm_RS.urdf`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from ..config import GRIPPER_FINGER_MAX_M, URDF_PATH
from .solver import axis_angle_matrix, rpy_to_matrix


@dataclass(frozen=True)
class LinkInertia:
    name: str
    mass: float
    com: np.ndarray       # 3-vector in link frame
    inertia: np.ndarray   # 3x3 inertia tensor about CoM in link frame


@dataclass(frozen=True)
class JointChainStep:
    name: str
    child_link: str
    p_origin: np.ndarray  # 3-vector in parent frame
    R_origin: np.ndarray  # 3x3 rotation parent -> joint origin
    axis: np.ndarray      # 3-vector unit axis in joint frame


class B601RNEA:
    """Full rigid-body inverse dynamics solver for the 6-DOF B601-RS arm."""

    def __init__(self, urdf_path: Path | None = None) -> None:
        path = urdf_path or URDF_PATH
        tree = ET.parse(path)
        root = tree.getroot()

        # Parse all link inertial blocks
        raw_inertias: dict[str, LinkInertia] = {}
        for link_el in root.findall("link"):
            lname = link_el.attrib["name"]
            in_el = link_el.find("inertial")
            if in_el is None:
                raw_inertias[lname] = LinkInertia(lname, 0.0, np.zeros(3), np.zeros((3, 3)))
                continue
            mass = float(in_el.find("mass").attrib.get("value", "0.0"))
            orig_el = in_el.find("origin")
            com = np.array(
                [float(x) for x in orig_el.attrib.get("xyz", "0 0 0").split()],
                dtype=np.float64,
            )
            I_el = in_el.find("inertia")
            ixx = float(I_el.attrib.get("ixx", "0"))
            ixy = float(I_el.attrib.get("ixy", "0"))
            ixz = float(I_el.attrib.get("ixz", "0"))
            iyy = float(I_el.attrib.get("iyy", "0"))
            iyz = float(I_el.attrib.get("iyz", "0"))
            izz = float(I_el.attrib.get("izz", "0"))
            I_mat = np.array(
                [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
                dtype=np.float64,
            )
            orientation = rpy_to_matrix(*map(float, orig_el.attrib.get("rpy", "0 0 0").split()))
            raw_inertias[lname] = LinkInertia(lname, mass, com, orientation @ I_mat @ orientation.T)

        # Parse the 6 revolute joints in chain order
        joint_els = {j.attrib["name"]: j for j in root.findall("joint")}
        self.chain: list[JointChainStep] = []
        self.inertias: list[LinkInertia] = []

        for idx in range(1, 7):
            jel = joint_els[f"joint{idx}"]
            o_el = jel.find("origin")
            xyz = np.array([float(x) for x in o_el.attrib.get("xyz", "0 0 0").split()], dtype=np.float64)
            rpy = [float(x) for x in o_el.attrib.get("rpy", "0 0 0").split()]
            a_el = jel.find("axis")
            ax = np.array([float(x) for x in a_el.attrib.get("xyz", "0 0 1").split()], dtype=np.float64)
            ax = ax / np.linalg.norm(ax)
            child = jel.find("child").attrib["link"]
            self.chain.append(
                JointChainStep(
                    name=f"joint{idx}",
                    child_link=child,
                    p_origin=xyz,
                    R_origin=rpy_to_matrix(*rpy),
                    axis=ax,
                )
            )
            self.inertias.append(raw_inertias[child])

        self.links = raw_inertias
        self._tool = [joint_els[name] for name in ("j_gripper_end", "gripper_joint1", "gripper_joint2")]

    def _wrist(self, grip: float) -> LinkInertia:
        """Parallel-axis sum at a fixed finger opening, in the link6 frame."""
        travel = GRIPPER_FINGER_MAX_M * min(1.0, max(0.0, grip))
        parts = [self.inertias[5]]
        poses = {"link6": (np.eye(3), np.zeros(3))}
        for joint in self._tool:
            parent_r, parent_p = poses[joint.find("parent").attrib["link"]]
            origin = joint.find("origin").attrib
            rotation = parent_r @ rpy_to_matrix(*map(float, origin.get("rpy", "0 0 0").split()))
            position = parent_p + parent_r @ np.fromstring(origin["xyz"], sep=" ")
            if joint.attrib["type"] == "prismatic":
                position += rotation @ np.fromstring(joint.find("axis").attrib["xyz"], sep=" ") * travel
            name = joint.find("child").attrib["link"]
            poses[name] = rotation, position
            link = self.links[name]
            parts.append(LinkInertia(name, link.mass, position + rotation @ link.com,
                                     rotation @ link.inertia @ rotation.T))
        mass = sum(part.mass for part in parts)
        com = sum(part.mass * part.com for part in parts) / mass
        inertia = np.zeros((3, 3))
        for part in parts:
            d = part.com - com
            inertia += part.inertia + part.mass * ((d @ d) * np.eye(3) - np.outer(d, d))
        return LinkInertia("link6+gripper", mass, com, inertia)

    def inverse_dynamics(
        self,
        q6: Sequence[float],
        dq6: Sequence[float],
        ddq6: Sequence[float],
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        gripper_norm: float = 0.5,
    ) -> list[float]:
        """Compute full inverse dynamics torque tau = M(q)*ddq + C(q,dq)*dq + g(q) (Nm)."""
        n = 6
        bodies = [*self.inertias[:5], self._wrist(gripper_norm)]
        R_parent_to_i: list[np.ndarray] = [np.eye(3)] * n
        p_parent_to_i: list[np.ndarray] = [np.zeros(3)] * n

        w: list[np.ndarray] = [np.zeros(3)] * n
        dw: list[np.ndarray] = [np.zeros(3)] * n
        a: list[np.ndarray] = [np.zeros(3)] * n
        a_c: list[np.ndarray] = [np.zeros(3)] * n

        # Base frame has w=0, dw=0, and upward fictive acceleration a0 = -g
        w_prev = np.zeros(3, dtype=np.float64)
        dw_prev = np.zeros(3, dtype=np.float64)
        a_prev = -np.asarray(gravity, dtype=np.float64)

        # Forward recursion (base -> tip)
        for i in range(n):
            step = self.chain[i]
            R_mot = axis_angle_matrix(step.axis, float(q6[i]))
            R_p_i = step.R_origin @ R_mot  # frame i expressed in frame i-1
            R_i_p = R_p_i.T                # frame i-1 -> frame i
            R_parent_to_i[i] = R_p_i
            p_parent_to_i[i] = step.p_origin

            z = step.axis
            qd = float(dq6[i])
            qdd = float(ddq6[i])

            w_i = R_i_p @ w_prev + z * qd
            dw_i = R_i_p @ dw_prev + np.cross(R_i_p @ w_prev, z * qd) + z * qdd
            a_i = R_i_p @ (
                a_prev
                + np.cross(dw_prev, step.p_origin)
                + np.cross(w_prev, np.cross(w_prev, step.p_origin))
            )
            c_i = bodies[i].com
            a_ci = a_i + np.cross(dw_i, c_i) + np.cross(w_i, np.cross(w_i, c_i))

            w[i] = w_i
            dw[i] = dw_i
            a[i] = a_i
            a_c[i] = a_ci

            w_prev = w_i
            dw_prev = dw_i
            a_prev = a_i

        # Backward recursion (tip -> base)
        f_next = np.zeros(3, dtype=np.float64)
        n_next = np.zeros(3, dtype=np.float64)
        tau = [0.0] * n

        for i in range(n - 1, -1, -1):
            in_i = bodies[i]
            F_i = in_i.mass * a_c[i]
            N_i = in_i.inertia @ dw[i] + np.cross(w[i], in_i.inertia @ w[i])

            if i < n - 1:
                R_i_next = R_parent_to_i[i + 1]
                p_i_next = p_parent_to_i[i + 1]
                f_child_in_i = R_i_next @ f_next
                f_i = F_i + f_child_in_i
                n_i = (
                    N_i
                    + R_i_next @ n_next
                    + np.cross(in_i.com, F_i)
                    + np.cross(p_i_next, f_child_in_i)
                )
            else:
                f_i = F_i
                n_i = N_i + np.cross(in_i.com, F_i)

            tau[i] = float(np.dot(n_i, self.chain[i].axis))
            f_next = f_i
            n_next = n_i

        return tau

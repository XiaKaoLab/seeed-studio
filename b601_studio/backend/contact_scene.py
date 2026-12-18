# Free rigid cube, table and compliant parallel pads driven by simulated TCP feedback.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import GRIPPER_FINGER_MAX_M


def _load_kernel(mj: Any) -> Any:
    """Use only a kernel built against this exact MuJoCo ABI."""
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("contact_kernel.dll")))
        if lib.contact_version() != mj.mj_version():
            return None
        fn = lib.contact_step
        ptr = ctypes.c_void_p
        fn.argtypes = [ptr, ptr, ptr, ctypes.c_double, ctypes.c_double,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr]
        fn.restype = ctypes.c_int
        return fn
    except (OSError, AttributeError):
        return None


class ContactScene:
    """TCP-driven wrist with a measured pad reaction wrench and a free cube."""

    REST_Z_M = 0.055
    HALF_M = 0.021

    def __init__(self, mass_kg: float, friction: float) -> None:
        import mujoco as mj

        if not 0.01 <= mass_kg <= 0.5 or not 0 <= friction <= 2:
            raise ValueError("方块质量或摩擦系数超出仿真范围")
        self.mj = mj
        self.mass_kg = mass_kg
        self.friction = friction
        pads = "".join(f"""
          <body name="pad{i}" pos="0 {sign * 0.004} 0" gravcomp="1">
            <joint name="jaw{i}" type="slide" axis="0 {sign} 0" damping="4"/>
            <geom name="finger{i}" type="box" size=".016 .004 .015" mass=".035"
                  priority="1" friction="{friction} .0001 .00001" contype="2" conaffinity="1"/>
          </body>""" for i, sign in enumerate((-1, 1)))
        self.model = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep=".001" cone="elliptic" impratio="10" integrator="implicitfast"/>
          <default><geom solref=".004 1" solimp=".95 .99 .001"/></default>
          <worldbody>
            <geom name="table" type="plane" size=".6 .6 .01" pos="0 0 {self.REST_Z_M-self.HALF_M}"
                  contype="4" conaffinity="1"/>
            <body name="cube">
              <freejoint/>
              <geom name="box" type="box" size=".021 .021 .021" mass="{mass_kg}"
                    contype="1" conaffinity="6"/>
            </body>
            <body name="wrist" gravcomp="1">
              <freejoint/>
              <inertial pos="0 0 0" mass="10" diaginertia="1 1 1"/>
              {pads}
            </body>
          </worldbody>
          <actuator>
            <position joint="jaw0" kp="700" forcerange="-6 6"/>
            <position joint="jaw1" kp="700" forcerange="-6 6"/>
          </actuator>
        </mujoco>""")
        self.data = mj.MjData(self.model)
        self.box = self.model.geom("box").id
        self.pad_ids = (self.model.geom("finger0").id, self.model.geom("finger1").id)
        self.table = self.model.geom("table").id
        self.target = self.data.qpos.copy()
        self.velocity = self.data.qvel.copy()
        self.force = np.zeros(6)
        self._kernel = _load_kernel(mj) if hasattr(self.data, "_address") and hasattr(self.model, "_address") else None
        self._output = np.zeros(9)
        self.reset([0.34, -0.1, self.REST_Z_M])

    def reset(self, xyz: Sequence[float]) -> None:
        self.mj.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = xyz
        self.initialized = False
        self.grasped = False
        self.on_table = False
        self.normal_n = [0.0, 0.0]
        self.peak_z_m = float(xyz[2])
        self.wrench = np.zeros(6)
        self.hold_s = 0.0

    def step(self, tcp: np.ndarray, opening: float, dt_s: float) -> None:
        mj, model, d = self.mj, self.model, self.data
        dt_s = min(dt_s, 0.04)
        if dt_s <= 0:
            return
        steps = max(1, math.ceil(dt_s / 0.001))
        self.target[7:10] = tcp[:3, 3]
        mj.mju_mat2Quat(self.target[10:14], tcp[:3, :3].flatten())
        gap = GRIPPER_FINGER_MAX_M * min(1., max(0., opening))
        if not self.initialized:
            d.qpos[7:14] = self.target[7:14]
            d.qpos[14:] = gap
            self.initialized = True
        if self._kernel is None:
            forces, reaction = self._reference_step(gap, dt_s, steps, tcp)
        else:
            out = self._output
            if not self._kernel(model._address, d._address, self.target.ctypes.data,
                                gap, dt_s, steps, self.box, self.table, *self.pad_ids, out.ctypes.data):
                raise ValueError("Invalid native contact state")
            forces = out[6:8].tolist()
            reaction = out[:6]
            self.on_table = bool(out[8])
        self.normal_n = forces
        # Low-pass the sampled pad reaction for the next arm tick (15 ms time constant).
        self.wrench += (1.0 - math.exp(-dt_s / 0.015)) * (reaction - self.wrench)
        supported = min(forces) > 0.01 and not self.on_table
        self.hold_s = self.hold_s + dt_s if supported else 0.0
        self.grasped = self.hold_s >= 0.03
        self.peak_z_m = max(self.peak_z_m, float(d.qpos[2]))

    def _reference_step(self, gap: float, dt_s: float, steps: int,
                        tcp: np.ndarray) -> tuple[list[float], np.ndarray]:
        mj, model, d = self.mj, self.model, self.data
        model.opt.timestep = dt_s / steps
        mj.mj_differentiatePos(model, self.velocity, dt_s, d.qpos, self.target)
        d.qvel[6:12] = self.velocity[6:12]
        d.ctrl[:] = gap
        mj.mj_step(model, d, nstep=steps)
        forces = [0., 0.]
        reaction = np.zeros(6)
        self.on_table = False
        for i in range(d.ncon):
            contact = d.contact[i]
            a, b = contact.geom
            if self.box not in (a, b):
                continue
            other = b if a == self.box else a
            if other == self.table:
                self.on_table = True
            elif other in self.pad_ids:
                mj.mj_contactForce(model, d, i, self.force)
                forces[self.pad_ids.index(other)] += float(self.force[0])
                # MuJoCo reports the wrench on geom2, in contact coordinates.
                f = contact.frame.reshape(3, 3).T @ self.force[:3]
                if other == a:
                    f = -f
                reaction[:3] += f
                x, y, z = contact.pos - tcp[:3, 3]
                fx, fy, fz = f
                reaction[3] += y * fz - z * fy
                reaction[4] += z * fx - x * fz
                reaction[5] += x * fy - y * fx
        if not np.isfinite(reaction).all() or not np.isfinite(d.qpos).all():
            raise ValueError("非有限接触状态")
        return forces, reaction

    def status(self) -> dict[str, Any]:
        return {
            "kernel": "native" if self._kernel is not None else "python",
            "mass_kg": self.mass_kg, "friction": self.friction,
            "normal_n": self.normal_n, "reaction_n": self.wrench[:3].tolist(),
            "pad_travel_m": self.data.qpos[14:].tolist(), "on_table": self.on_table,
            "quaternion_wxyz": self.data.qpos[3:7].tolist(),
            "velocity_m_s": self.data.qvel[:3].tolist(),
            "peak_z_m": self.peak_z_m,
        }


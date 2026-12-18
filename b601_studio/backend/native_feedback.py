# Virtual feedback adapter for the optional Rust URDF state kernel.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    ARM_JOINTS, GRIPPER_FINGER_MAX_M, SIM_STOP_STIFFNESS_NM_RAD,
    SIM_STOP_DAMPING_NM_S_RAD, SIM_MAX_PENETRATION_RAD,
)
from .protocol import MODEL_LIMITS
from .kinematics.rnea import B601RNEA
from .kinematics import B601Kinematics, FKResult, StateBundle
from .kinematics.solver import matrix_to_rpy
from .rust_bridge import _default_lib_path, _tracking_extension


class NativeFeedback:
    """Versioned B601 topology and default vertical gravity for simulation only."""

    def __init__(self, kernel: Any, names: tuple[str, ...], module: Any) -> None:
        self._module = module
        self._kernel = kernel
        self._names = names

    @classmethod
    def create(cls, kin: B601Kinematics, path: Path | None = None) -> NativeFeedback | None:
        model = kin.model
        joints = model.joints
        if len(joints) != 9:
            return None
        names = (model.root_link, *(j.child for j in joints))
        for i, j in enumerate(joints):
            expected = "revolute" if i < 6 else ("fixed" if i == 6 else "prismatic")
            if j.parent != names[min(i, 7)] or j.joint_type != expected:
                return None
            if i < 6 and j.name != f"joint{i + 1}":
                return None
            if i != 6 and tuple(j.axis) not in ((0, 0, 1), (0, 0, -1)):
                return None
        if names[6] != "link6":
            return None
        try:
            module = _tracking_extension(path or _default_lib_path())
        except (OSError, ImportError):
            return None
        if module is None or not hasattr(module, "FeedbackV1"):
            return None
        links = [model.links[j.child] for j in joints]
        kernel = module.FeedbackV1(
            [kin._origin_tf[j.name].ravel().tolist() for j in joints],
            [j.axis[2] for j in joints],
            [[*link.com_xyz, link.mass] for link in links],
            kin.TCP_IN_LINK6.tolist(),
        )
        return cls(kernel, names, module)

    def multibody(self, rnea: B601RNEA) -> Any:
        """Create a simulation-only solver using the same immutable URDF geometry."""
        module = self._module
        if not hasattr(module, "MultibodyV1"):
            return None
        return module.MultibodyV1(
            self._kernel,
            [rnea.links[name].inertia.tolist() for name in self._names[1:]],
            [[j.rotor_inertia, j.viscous_damping, j.lower, j.upper,
              MODEL_LIMITS[j.motor_model].velocity] for j in ARM_JOINTS],
            [SIM_STOP_STIFFNESS_NM_RAD, SIM_STOP_DAMPING_NM_S_RAD, SIM_MAX_PENETRATION_RAD],
        )

    def compute_state_bundle(self, q6: list[float], grip: float) -> StateBundle:
        travel = max(0.0, min(1.0, float(grip))) * GRIPPER_FINGER_MAX_M
        # Each immutable bytes object owns one frame. No views alias a later tick.
        data = np.frombuffer(self._kernel.evaluate(q6, travel), dtype=np.float64)
        transforms = data[:176].reshape(11, 4, 4)
        tcp = transforms[10]
        jac = data[176:212].reshape(6, 6)
        fk = FKResult(
            transforms=dict(zip(self._names, transforms[:10], strict=True)),
            tcp_transform=tcp,
            tcp_xyz=tuple(tcp[:3, 3].tolist()),
            tcp_rpy=matrix_to_rpy(tcp),
            joint_origins=list(transforms[1:7, :3, 3]),
            joint_axes=list(jac[3:].T),
        )
        return StateBundle(fk, jac, float(data[218]), data[212:218].tolist())


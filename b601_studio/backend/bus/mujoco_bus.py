"""MuJoCo Official Grasp Scene Adapter for B601-RS (`rs_grasp_scene.xml`).

Bridges RobStride 29-bit MIT CAN frames directly into MuJoCo's rigid-body contact
physics engine using the official MJCF model shipped in `official_ref/reBot-DevArm`.
Gracefully reports availability when `mujoco` is not yet installed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from ..config import OFFICIAL_RS_DIR

MJCF_ARM_PATH = OFFICIAL_RS_DIR / "mjcf" / "rs_arm.xml"
MJCF_GRASP_SCENE_PATH = OFFICIAL_RS_DIR / "mjcf" / "rs_grasp_scene.xml"


def detect_mujoco_status() -> dict[str, Any]:
    installed = importlib.util.find_spec("mujoco") is not None
    return {
        "mujoco_installed": installed,
        "arm_xml_exists": MJCF_ARM_PATH.exists(),
        "grasp_scene_xml_exists": MJCF_GRASP_SCENE_PATH.exists(),
        "arm_xml_path": str(MJCF_ARM_PATH),
        "grasp_scene_xml_path": str(MJCF_GRASP_SCENE_PATH),
        "install_hint": (
            "已就绪，可直接加载官方 rs_grasp_scene.xml 接触抓取仿真"
            if installed
            else "安装 MuJoCo 后即可一键启用真实接触抓取仿真: pip install mujoco"
        ),
    }


class MujocoGraspBridge:
    """Thin contact-physics runner wrapping official `rs_grasp_scene.xml`."""

    def __init__(self, xml_path: Path | None = None) -> None:
        self.xml_path = xml_path or MJCF_GRASP_SCENE_PATH
        self.model: Any = None
        self.data: Any = None

    def load(self) -> dict[str, Any]:
        try:
            import mujoco  # type: ignore
        except ImportError as exc:
            raise RuntimeError("请先安装 mujoco: pip install mujoco") from exc

        if not self.xml_path.exists():
            raise FileNotFoundError(f"MJCF scene not found: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        return {
            "nq": int(self.model.nq),
            "nv": int(self.model.nv),
            "nu": int(self.model.nu),
            "timestep_s": float(self.model.opt.timestep),
        }

    def step_mit(self, q_des_7: list[float], n_substeps: int = 2) -> dict[str, Any]:
        if self.model is None or self.data is None:
            raise RuntimeError("MuJoCo scene not loaded; call load() first")
        import mujoco  # type: ignore

        nu = min(len(q_des_7), int(self.model.nu))
        for i in range(nu):
            self.data.ctrl[i] = float(q_des_7[i])
        for _ in range(max(1, n_substeps)):
            mujoco.mj_step(self.model, self.data)
        return {
            "qpos": [float(x) for x in self.data.qpos[:7]],
            "qvel": [float(x) for x in self.data.qvel[:7]],
            "ncon": int(self.data.ncon),
        }

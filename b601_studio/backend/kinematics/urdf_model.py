"""Official ReBot_Arm_RS.urdf parser for kinematics, dynamics, and 3D Web rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from ..config import URDF_PATH


def _parse_floats(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not text:
        return default
    parts = [float(x) for x in text.strip().split()]
    return tuple(parts)


@dataclass(frozen=True)
class VisualMeshDef:
    mesh_url: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    material_name: str
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class LinkDef:
    name: str
    mass: float
    com_xyz: tuple[float, float, float]
    visuals: tuple[VisualMeshDef, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class JointDef:
    name: str
    joint_type: str  # "revolute", "prismatic", "fixed"
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float = 0.0
    upper: float = 0.0
    effort: float = 0.0
    velocity: float = 0.0


class UrdfRobotModel:
    """Structured kinematic & visual description parsed directly from ReBot_Arm_RS.urdf."""

    def __init__(
        self,
        name: str,
        materials: dict[str, tuple[float, float, float, float]],
        links: dict[str, LinkDef],
        joints: list[JointDef],
    ) -> None:
        self.name = name
        self.materials = materials
        self.links = links
        self.joints = joints
        self.joint_by_name = {j.name: j for j in joints}
        self.revolute_joints = [j for j in joints if j.joint_type == "revolute"]
        self.prismatic_joints = [j for j in joints if j.joint_type == "prismatic"]

        # Map child link -> parent joint
        self.parent_joint: dict[str, JointDef] = {j.child: j for j in joints}
        all_children = {j.child for j in joints}
        roots = [lname for lname in links if lname not in all_children]
        self.root_link = roots[0] if roots else "base_link"

    def to_scene_dict(self) -> dict[str, Any]:
        """Serialize complete URDF link/joint/mesh hierarchy for Three.js rendering."""
        return {
            "name": self.name,
            "root_link": self.root_link,
            "total_mass_kg": round(sum(l.mass for l in self.links.values()), 4),
            "materials": {k: list(v) for k, v in self.materials.items()},
            "links": {
                lname: {
                    "name": ldef.name,
                    "mass": ldef.mass,
                    "com_xyz": list(ldef.com_xyz),
                    "visuals": [
                        {
                            "mesh_url": v.mesh_url,
                            "origin_xyz": list(v.origin_xyz),
                            "origin_rpy": list(v.origin_rpy),
                            "material": v.material_name,
                            "rgba": list(v.rgba),
                        }
                        for v in ldef.visuals
                    ],
                }
                for lname, ldef in self.links.items()
            },
            "joints": [
                {
                    "name": j.name,
                    "type": j.joint_type,
                    "parent": j.parent,
                    "child": j.child,
                    "origin_xyz": list(j.origin_xyz),
                    "origin_rpy": list(j.origin_rpy),
                    "axis": list(j.axis),
                    "lower": j.lower,
                    "upper": j.upper,
                    "effort": j.effort,
                    "velocity": j.velocity,
                }
                for j in self.joints
            ],
        }


def load_b601_urdf(urdf_path: Path | None = None) -> UrdfRobotModel:
    path = urdf_path or URDF_PATH
    if not path.exists():
        raise FileNotFoundError(f"Official URDF not found: {path}")

    tree = ET.parse(path)
    root = tree.getroot()
    robot_name = root.attrib.get("name", "ReBot_Arm_RS")

    # Parse top-level named materials
    materials: dict[str, tuple[float, float, float, float]] = {}
    for mat_el in root.findall("material"):
        mname = mat_el.attrib.get("name", "")
        color_el = mat_el.find("color")
        if mname and color_el is not None:
            rgba = _parse_floats(color_el.attrib.get("rgba"), (0.7, 0.7, 0.7, 1.0))
            materials[mname] = (rgba[0], rgba[1], rgba[2], rgba[3])

    # Parse links
    links: dict[str, LinkDef] = {}
    for link_el in root.findall("link"):
        lname = link_el.attrib["name"]
        mass = 0.0
        com = (0.0, 0.0, 0.0)
        inertial_el = link_el.find("inertial")
        if inertial_el is not None:
            mass_el = inertial_el.find("mass")
            if mass_el is not None:
                mass = float(mass_el.attrib.get("value", "0.0"))
            orig_el = inertial_el.find("origin")
            if orig_el is not None:
                c = _parse_floats(orig_el.attrib.get("xyz"), (0.0, 0.0, 0.0))
                com = (c[0], c[1], c[2])

        visuals: list[VisualMeshDef] = []
        for vis_el in link_el.findall("visual"):
            geom_el = vis_el.find("geometry")
            if geom_el is None:
                continue
            mesh_el = geom_el.find("mesh")
            if mesh_el is None:
                continue
            raw_fname = mesh_el.attrib.get("filename", "")
            # Convert "../meshes/visual/cnc2.STL" -> "/meshes/visual/cnc2.STL"
            rel_mesh = raw_fname.replace("\\", "/")
            if rel_mesh.startswith("../meshes/"):
                mesh_url = "/meshes/" + rel_mesh[len("../meshes/"):]
            elif rel_mesh.startswith("meshes/"):
                mesh_url = "/" + rel_mesh
            else:
                mesh_url = "/meshes/" + rel_mesh.lstrip("./")

            v_orig = vis_el.find("origin")
            v_xyz = _parse_floats(v_orig.attrib.get("xyz") if v_orig is not None else None, (0.0, 0.0, 0.0))
            v_rpy = _parse_floats(v_orig.attrib.get("rpy") if v_orig is not None else None, (0.0, 0.0, 0.0))

            mat_name = "default"
            rgba = (0.65, 0.68, 0.66, 1.0)
            v_mat = vis_el.find("material")
            if v_mat is not None:
                mat_name = v_mat.attrib.get("name", "default")
                if mat_name in materials:
                    rgba = materials[mat_name]
                else:
                    c_el = v_mat.find("color")
                    if c_el is not None:
                        c = _parse_floats(c_el.attrib.get("rgba"), (0.65, 0.68, 0.66, 1.0))
                        rgba = (c[0], c[1], c[2], c[3])

            visuals.append(
                VisualMeshDef(
                    mesh_url=mesh_url,
                    origin_xyz=(v_xyz[0], v_xyz[1], v_xyz[2]),
                    origin_rpy=(v_rpy[0], v_rpy[1], v_rpy[2]),
                    material_name=mat_name,
                    rgba=rgba,
                )
            )

        links[lname] = LinkDef(
            name=lname,
            mass=mass,
            com_xyz=com,
            visuals=tuple(visuals),
        )

    # Parse joints
    joints: list[JointDef] = []
    for joint_el in root.findall("joint"):
        jname = joint_el.attrib["name"]
        jtype = joint_el.attrib.get("type", "fixed")
        parent = joint_el.find("parent").attrib["link"]
        child = joint_el.find("child").attrib["link"]

        o_el = joint_el.find("origin")
        xyz = _parse_floats(o_el.attrib.get("xyz") if o_el is not None else None, (0.0, 0.0, 0.0))
        rpy = _parse_floats(o_el.attrib.get("rpy") if o_el is not None else None, (0.0, 0.0, 0.0))

        a_el = joint_el.find("axis")
        axis = _parse_floats(a_el.attrib.get("xyz") if a_el is not None else None, (0.0, 0.0, 1.0))

        lim_el = joint_el.find("limit")
        lower = float(lim_el.attrib.get("lower", "0.0")) if lim_el is not None else 0.0
        upper = float(lim_el.attrib.get("upper", "0.0")) if lim_el is not None else 0.0
        effort = float(lim_el.attrib.get("effort", "0.0")) if lim_el is not None else 0.0
        velocity = float(lim_el.attrib.get("velocity", "0.0")) if lim_el is not None else 0.0

        joints.append(
            JointDef(
                name=jname,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_xyz=(xyz[0], xyz[1], xyz[2]),
                origin_rpy=(rpy[0], rpy[1], rpy[2]),
                axis=(axis[0], axis[1], axis[2]),
                lower=lower,
                upper=upper,
                effort=effort,
                velocity=velocity,
            )
        )

    return UrdfRobotModel(name=robot_name, materials=materials, links=links, joints=joints)

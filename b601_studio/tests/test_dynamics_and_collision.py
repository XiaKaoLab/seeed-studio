"""Unit tests for Rust FK/Gravity parity, friction/payload ID, self-collision & obstacle field."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.collision import CollisionAvoidance, compute_min_quintic_duration_s
from b601_studio.backend.config import PRESET_POSES
from b601_studio.backend.dynamics import DynamicsCompensator
from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf
from b601_studio.backend.rust_bridge import RustKernelBridge


def test_rust_fk_and_gravity_match_python_urdf():
    bridge = RustKernelBridge()
    assert bridge.available
    kin = B601Kinematics(load_b601_urdf())

    q = PRESET_POSES["home"]["joints"][:6]
    py_bundle = kin.compute_state_bundle(q, gripper_norm=0.0)
    rs_xyz, rs_tau_g = bridge.compute_fk_and_gravity(q, payload_mass_kg=0.0)

    # TCP XYZ exact match (< 0.1 mm)
    assert np.allclose(rs_xyz, py_bundle.fk.tcp_xyz, atol=1e-4)
    # Analytical gravity torque match (within finger CoM aggregation tolerance < 0.08 Nm)
    assert np.allclose(rs_tau_g, py_bundle.gravity_torques, atol=0.08)


def test_online_payload_mass_estimation_and_friction_feedforward():
    kin = B601Kinematics(load_b601_urdf())
    dyn = DynamicsCompensator()
    q = PRESET_POSES["ready"]["joints"][:6]
    bundle = kin.compute_state_bundle(q)
    Jv = bundle.jacobian[:3, :]

    # Simulate holding a 1.25 kg object at TCP
    true_mass = 1.25
    tau_payload = dyn.payload_gravity_torques(Jv, mass_kg=true_mass)
    tau_measured = [bundle.gravity_torques[i] + tau_payload[i] for i in range(6)]

    res = dyn.estimate_payload_mass_kg(Jv, tau_measured, bundle.gravity_torques, apply_immediately=True)
    assert math.isclose(res["estimated_payload_kg"], true_mass, abs_tol=1e-2)
    assert math.isclose(dyn.cfg.payload_mass_kg, true_mass, abs_tol=1e-2)

    # Smooth friction feedforward is odd-symmetric and strictly positive for +dq
    f_pos = dyn.friction_torques([0.5] * 6)
    f_neg = dyn.friction_torques([-0.5] * 6)
    assert all(p > 0.0 and math.isclose(p, -n, abs_tol=1e-6) for p, n in zip(f_pos, f_neg))


def test_self_collision_capsules_obstacle_field_and_min_duration():
    kin = B601Kinematics(load_b601_urdf())
    col = CollisionAvoidance()

    # Home pose should have healthy clearance (> 50 mm)
    fk_home = kin.forward_kinematics(PRESET_POSES["home"]["joints"][:6])
    chk = col.check_self_collision(fk_home.joint_origins, fk_home.tcp_xyz)
    assert chk["min_clearance_mm"] > 50.0
    assert chk["collision"] is False

    # Obstacle sphere placed 4 cm beside TCP generates repulsive force away from obstacle
    tx, ty, tz = fk_home.tcp_xyz
    col.add_obstacle("obs-1", "测试障碍", (tx, ty + 0.08, tz), radius_m=0.04, influence_m=0.10)
    f_rep = col.compute_obstacle_repulsive_force_n(fk_home.tcp_xyz)
    assert f_rep[1] < -5.0  # Pushes TCP in -Y direction away from obstacle at +Y

    # Minimum quintic duration respects 1.5 rad/s max joint velocity
    dur = compute_min_quintic_duration_s([0.0] * 6, [1.5, 0.0, 0.0, 0.0, 0.0, 0.0], max_joint_vel_rad_s=1.5)
    assert math.isclose(dur, 1.875, abs_tol=1e-3)

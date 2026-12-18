# B601-RS kinematics, gravity gradient and singularity regression checks.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Unit tests verifying URDF parsing, FK, Jacobian, IK, and analytical gravity torques."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.config import PRESET_POSES
from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf


def test_urdf_loads_official_mass_and_joints():
    urdf = load_b601_urdf()
    assert urdf.name == "ReBot_Arm_RS"
    assert len(urdf.revolute_joints) == 6
    assert len(urdf.prismatic_joints) == 2
    total_mass = sum(l.mass for l in urdf.links.values())
    # Official README specifies 6.5503 kg measured total mass
    assert math.isclose(total_mass, 6.5503, abs_tol=1e-3)


def test_geometric_jacobian_matches_finite_difference():
    kin = B601Kinematics(load_b601_urdf())
    q = np.array([0.3, 1.1, 1.4, -0.4, 0.25, -0.6], dtype=np.float64)
    J, manip = kin.geometric_jacobian(q)
    assert manip > 1e-4

    eps = 1e-6
    J_num = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        qp = q.copy()
        qm = q.copy()
        qp[i] += eps
        qm[i] -= eps
        p_plus = np.array(kin.forward_kinematics(qp).tcp_xyz)
        p_minus = np.array(kin.forward_kinematics(qm).tcp_xyz)
        J_num[:, i] = (p_plus - p_minus) / (2.0 * eps)

    assert np.allclose(J[:3, :], J_num, atol=1e-5)


def test_gravity_torque_matches_potential_energy_gradient():
    """Verify tau_g(q) == dU(q)/dq to 1e-5 Nm across multiple arm poses."""
    kin = B601Kinematics(load_b601_urdf())
    poses = [
        [0.0, 1.05, 1.35, -0.35, 0.0, 0.0],
        [0.5, 1.55, 0.85, -0.6, 0.4, -0.8],
        [-0.7, 0.65, 2.0, 0.45, -0.5, 1.2],
    ]
    eps = 1e-6
    for q_list in poses:
        q = np.array(q_list, dtype=np.float64)
        tau_analytic = np.array(kin.gravity_torques(q), dtype=np.float64)
        tau_num = np.zeros(6, dtype=np.float64)
        for i in range(6):
            qp = q.copy()
            qm = q.copy()
            qp[i] += eps
            qm[i] -= eps
            tau_num[i] = (kin.potential_energy(qp) - kin.potential_energy(qm)) / (2.0 * eps)

        assert np.allclose(tau_analytic, tau_num, atol=1e-5), (
            f"Gravity torque mismatch:\nanalytic={tau_analytic}\nnumeric ={tau_num}"
        )


def test_ik_roundtrip_position_and_full_pose():
    kin = B601Kinematics(load_b601_urdf())
    q_true = np.array(PRESET_POSES["ready"]["joints"][:6], dtype=np.float64)
    fk_true = kin.forward_kinematics(q_true)

    # Perturbed initial guess
    q_init = np.array(PRESET_POSES["home"]["joints"][:6], dtype=np.float64)

    # Position-only IK
    res_pos = kin.inverse_kinematics(fk_true.tcp_xyz, target_rpy=None, q_init=q_init)
    assert res_pos.success
    assert res_pos.pos_error_m < 0.002

    # Full 6-DOF pose IK
    res_full = kin.inverse_kinematics(fk_true.tcp_xyz, target_rpy=fk_true.tcp_rpy, q_init=q_init)
    assert res_full.success
    assert res_full.pos_error_m < 0.002
    assert res_full.ori_error_rad < 0.03


def test_reverse_gravity_includes_fingers_and_tilted_gravity() -> None:
    kin = B601Kinematics(load_b601_urdf())
    q = np.array([0.3, 1.2, 1.6, 0.5, -0.4, 0.2])
    gravity = (2.1, -3.7, -8.8)
    eps = 1e-6
    for grip in (0.0, 0.5, 1.0):
        gradient = [
            (kin.potential_energy(q + h, grip, gravity)
             - kin.potential_energy(q - h, grip, gravity)) / (2 * eps)
            for h in np.eye(6) * eps
        ]
        actual = kin.compute_state_bundle(q, grip, gravity).gravity_torques
        np.testing.assert_allclose(actual, gradient, atol=1e-7, rtol=0)


def test_manipulability_matches_svd_near_singularity_and_damping_boundary() -> None:
    kin = B601Kinematics(load_b601_urdf())
    q = kin.q_mid.copy()
    # J2 crosses a singular pose between 0 and pi/2 for this arm.
    for target in (0.0, 0.003 - 1e-8, 0.003 + 1e-8):
        lo, hi = 0.0, float(kin.q_mid[1])
        for _ in range(48):
            q[1] = (lo + hi) / 2
            bundle = kin.compute_state_bundle(q)
            if np.linalg.det(bundle.jacobian) < target:
                lo = q[1]
            else:
                hi = q[1]
        reference = float(np.prod(np.linalg.svd(bundle.jacobian, compute_uv=False)))
        assert abs(reference - target) < 1e-12
        assert abs(bundle.manipulability - reference) < 1e-12
        assert (bundle.manipulability < 0.003) == (target < 0.003)


def test_native_feedback_full_state_and_frame_ownership() -> None:
    from b601_studio.backend.native_feedback import NativeFeedback

    kin = B601Kinematics(load_b601_urdf())
    native = NativeFeedback.create(kin)
    if native is None:
        pytest.skip("Build b601_rs_core with --features python for native feedback")
    rng = np.random.default_rng(601)
    first = native.compute_state_bundle([0.0] * 6, 0.0)
    saved = first.fk.tcp_transform.copy()
    for q in [kin.lower, kin.upper, *rng.uniform(kin.lower, kin.upper, (48, 6))]:
        for grip in (0.0, 0.5, 1.0):
            ref = kin.compute_state_bundle(q, grip)
            result = native.compute_state_bundle(q.tolist(), grip)
            assert result.fk.transforms.keys() == ref.fk.transforms.keys()
            for name, matrix in ref.fk.transforms.items():
                np.testing.assert_allclose(result.fk.transforms[name], matrix, atol=1e-12, rtol=0)
            for field in ("joint_axes", "joint_origins", "tcp_xyz", "tcp_rpy", "tcp_transform"):
                np.testing.assert_allclose(getattr(result.fk, field), getattr(ref.fk, field),
                                           atol=1e-11, rtol=0)
            np.testing.assert_allclose(result.jacobian, ref.jacobian, atol=1e-12, rtol=0)
            np.testing.assert_allclose(result.gravity_torques, ref.gravity_torques,
                                       atol=1e-12, rtol=0)
            assert abs(result.manipulability - ref.manipulability) < 1e-12
    np.testing.assert_array_equal(first.fk.tcp_transform, saved)
    assert not first.jacobian.flags.writeable


def test_feedback_missing_extension_uses_numpy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from b601_studio.backend import native_feedback
    from b601_studio.backend.controller import B601Controller

    monkeypatch.setattr(native_feedback, "_tracking_extension", lambda path: None)
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        assert ctrl.telemetry()["perf"]["feedback_kernel"] == "numpy"
        ctrl.switch_bus("virtual")
        assert ctrl.telemetry()["perf"]["feedback_kernel"] == "numpy"
    finally:
        ctrl.stop()

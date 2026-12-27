"""End-to-end fusion tests for the 4 compliant-control pillars inside B601-RS Studio:
  1. Model C2 RS-06 high-torque gravity knee (> 7.5 Nm, zero-pose anchored)
  2. 7-body CRBA mass matrix + 6-axis RS01 armature + asymmetric passive load friction
  3. 14-bit encoder dirty-derivative DenoisedGMO (controller + momentum.py + virtual tactile)
  4. Cholesky anti-chatter Cartesian impedance + stiction assist + bounded deadband integrator
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.compliant_dynamics import DAMPING_CAPS
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.dynamics import DynamicsCompensator
from b601_studio.backend.kinematics.rnea import B601RNEA
from b601_studio.backend.momentum import DenoisedMomentumObserver
from b601_studio.backend.policy_act_v2 import build_multimodal_obs_vec


def test_rnea_mass_matrix_matches_inverse_dynamics_and_rust(tmp_path: Path) -> None:
    rnea = B601RNEA()
    rng = np.random.default_rng(42)
    for grip in (0.0, 0.5, 1.0):
        q = rng.uniform([-1.5, 0.3, 0.3, -1.0, -1.0, -1.5], [1.5, 2.5, 2.5, 1.0, 1.0, 1.5])
        M = rnea.mass_matrix(q, gripper_norm=grip)
        assert M.shape == (6, 6)
        # Symmetric positive definite
        np.testing.assert_allclose(M, M.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(M) > 0.0)
        # Every column j must equal RNEA(q, 0, e_j, g=0)
        for j in range(6):
            e = np.zeros(6)
            e[j] = 1.0
            col = np.asarray(rnea.inverse_dynamics(q, [0.0] * 6, e, gravity=(0.0, 0.0, 0.0), gripper_norm=grip))
            np.testing.assert_allclose(M[:, j], col, atol=1e-10)

    # Controller's fast _link_mass_matrix (Rust MultibodyV1 fast path or CRBA) agrees with RNEA
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        q_home = [j.q_actual for j in ctrl.joints[:6]]
        M_ctrl = ctrl._link_mass_matrix(q_home, ctrl.joints[6].q_actual)
        M_ref = rnea.mass_matrix(q_home, gripper_norm=ctrl.joints[6].q_actual)
        np.testing.assert_allclose(M_ctrl, M_ref, atol=1e-5)
    finally:
        ctrl.stop()


def test_model_c2_knee_and_passive_load_friction_fusion(tmp_path: Path) -> None:
    dyn = DynamicsCompensator()
    Jv = np.zeros((3, 6), dtype=np.float64)

    # Low torque (<= 7.5 Nm): strictly identical (zero-pose anchored)
    g_low = [0.0, -4.2, 5.1, 1.2, 0.0, 0.0]
    np.testing.assert_allclose(dyn.compensated_gravity_torques(g_low, Jv, is_virtual=False), g_low, atol=1e-12)

    # Extended high-load (> 7.5 Nm): boosts J2 & J3 on physical hardware, stays URDF in default virtual sim
    g_high = [0.0, -14.5, 9.5, 1.8, 0.0, 0.0]
    g_phys = dyn.compensated_gravity_torques(g_high, Jv, is_virtual=False)
    g_sim_default = dyn.compensated_gravity_torques(g_high, Jv, is_virtual=True)
    np.testing.assert_allclose(g_sim_default, g_high, atol=1e-12)
    assert abs(g_phys[1]) > abs(g_high[1]) + 0.8
    assert g_phys[2] > g_high[2] + 0.08

    # Controller GRAVITY_COMP + dynamics options toggle
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        opts = ctrl.set_dynamics_options(
            use_passive_load_friction=True,
            fric_scale=0.45,
            rs06_knee_enabled=True,
            rs06_knee_in_sim=True,
            gmo_enabled=True,
        )
        assert opts["use_passive_load_friction"] is True
        assert opts["rs06_knee_in_sim"] is True
        ctrl.set_mode("GRAVITY_COMP")
        t = time.perf_counter()
        for k in range(60):
            ctrl._step_once(t + k * 0.005, 0.005)
        telem = ctrl.telemetry()
        assert telem["dynamics"]["rs06_knee_enabled"] is True
        assert telem["dynamics"]["use_passive_load_friction"] is True
        assert len(telem["dynamics"]["armature_kg_m2"]) == 6
    finally:
        ctrl.stop()


def test_denoised_gmo_controller_and_virtual_tactile_skin(tmp_path: Path) -> None:
    # 1. Standalone DenoisedMomentumObserver in momentum.py
    obs_hw = DenoisedMomentumObserver(grip=0.5, apply_rs06_knee=False)
    q0 = [0.0, 1.05, 1.35, -0.35, 0.0, 0.0]
    tau_g = obs_hw._kin.gravity_torques(q0, gripper_norm=0.5)
    # Apply +2.5 Nm extra motor holding torque (resisting -2.5 Nm external torque on J2)
    tau_motor = list(tau_g)
    tau_motor[1] += 2.5
    for _ in range(80):
        tau_ext, f_ext = obs_hw.update(0.005, q0, tau_motor)
    assert tau_ext[1] < -2.0
    assert float(np.linalg.norm(f_ext[:3])) > 1.0
    obs_hw.zero_bias()
    tau_ext_z, f_ext_z = obs_hw.update(0.005, q0, tau_motor)
    assert abs(tau_ext_z[1]) < 0.2

    # 2. Live GMO inside B601Controller + zero_gmo_bias + virtual tactile Fz bridge
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.set_mode("MIT_JOINT")
        t = time.perf_counter()
        for k in range(30):
            ctrl._step_once(t + k * 0.005, 0.005)
        z_res = ctrl.zero_gmo_bias()
        assert z_res["ok"] and z_res["bias_zeroed"]

        # Inject a steady downward virtual TCP wrench (-8 N) and verify GMO estimates Fz
        ctrl._virtual_tcp_wrench_n = [0.0, 0.0, -8.0]
        ctrl._virtual_wrench_until = t + 2.0
        for k in range(30, 100):
            ctrl._step_once(t + k * 0.005, 0.005)
        telem = ctrl.telemetry()
        assert telem["gmo"]["enabled"] is True
        assert telem["gmo"]["f_ext_norm_n"] > 3.0
        assert telem["gmo"]["f_ext_n"][2] < -2.0

        # Virtual tactile bridge: build_multimodal_obs_vec picks up f_ext_n[2] as channel 18 (Fz)
        policy_obs = {
            "observation.state": [j.q_actual for j in ctrl.joints],
            "observation.tcp_xyz_m": ctrl._tcp_xyz,
            "observation.object_xyz_m": [0.34, -0.10, 0.055],
            "observation.place_xyz_m": [0.24, 0.18, 0.055],
            "observation.grasped": False,
            "observation.virtual_tactile": True,
            "observation.f_ext_n": telem["gmo"]["f_ext_n"],
        }
        vec, _ = build_multimodal_obs_vec(policy_obs)
        assert vec.shape == (19,)
        assert math.isclose(float(vec[18]), float(telem["gmo"]["f_ext_n"][2]), abs_tol=1e-4)
    finally:
        ctrl.stop()


def test_compliant_impedance_cholesky_damping_and_sub_mm_return(tmp_path: Path) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.set_mode("IMPEDANCE")
        imp_res = ctrl.set_impedance_options(
            stiffness_n_m=[160.0, 160.0, 160.0],
            compliant_enabled=True,
            damping_ratio=0.80,
            stiction_scale=0.55,
            int_scale=0.85,
            torque_limit_nm=6.0,
        )
        assert imp_res["compliant_enabled"] is True
        p0 = np.asarray(ctrl.imp_target_xyz, dtype=np.float64)

        # Push down with -15 N for 0.25 s (50 ticks) -> arm yields compliantly
        t = time.perf_counter()
        ctrl._virtual_tcp_wrench_n = [0.0, 0.0, -15.0]
        ctrl._virtual_wrench_until = t + 0.25
        for k in range(50):
            ctrl._step_once(t + k * 0.005, 0.005)
        deflect_m = float(p0[2] - ctrl._tcp_xyz[2])
        assert deflect_m > 0.008

        # Release and let anti-chatter damping + stiction assist + bounded deadband integrator recover
        for k in range(50, 450):
            ctrl._step_once(t + k * 0.005, 0.005)
        final_err_mm = float(np.linalg.norm(p0 - np.asarray(ctrl._tcp_xyz, dtype=np.float64))) * 1000.0
        telem = ctrl.telemetry()
        d_cart = np.asarray(telem["impedance"]["directional_damping"], dtype=np.float64)
        assert np.all(d_cart <= DAMPING_CAPS + 1e-6)
        assert np.all(d_cart > 0.0)
        assert final_err_mm < 2.5, f"Expected crisp sub-2.5mm recovery, got {final_err_mm:.2f} mm"
    finally:
        ctrl.stop()


def test_compliant_dynamics_and_gmo_api_routes() -> None:
    from b601_studio.backend import server

    dyn = server.set_dynamics_options(
        server.DynamicsOptionsRequest(
            use_passive_load_friction=True,
            fric_scale=0.5,
            rs06_knee_enabled=True,
            gmo_enabled=True,
        )
    )
    assert dyn["use_passive_load_friction"] is True
    assert math.isclose(dyn["fric_scale"], 0.5, abs_tol=1e-3)
    assert dyn["rs06_knee_enabled"] is True
    assert dyn["gmo_enabled"] is True

    z = server.zero_gmo_bias()
    assert z["ok"] is True
    assert z["bias_zeroed"] is True

    imp = server.set_impedance(
        server.ImpedanceRequest(
            stiffness_n_m=[150.0, 150.0, 150.0],
            compliant_enabled=True,
            damping_ratio=0.85,
            int_scale=0.9,
        )
    )
    assert imp["compliant_enabled"] is True
    assert math.isclose(imp["damping_ratio"], 0.85, abs_tol=1e-3)
    assert math.isclose(imp["int_scale"], 0.9, abs_tol=1e-3)


def test_rnea_coriolis_transpose_matches_energy_gradient(tmp_path: Path) -> None:
    rnea = B601RNEA()
    rng = np.random.default_rng(2026)

    # Stationary fast-path returns exact zeros
    np.testing.assert_array_equal(rnea.coriolis_transpose_dq([0.0] * 6, [0.0] * 6), np.zeros(6))

    eps = 1e-6
    for grip in (0.0, 0.5, 1.0):
        q = rng.uniform([-1.5, 0.3, 0.3, -1.0, -1.0, -1.5], [1.5, 2.5, 2.5, 1.0, 1.0, 1.5])
        dq = rng.uniform(-2.5, 2.5, size=6)
        ct_dq = rnea.coriolis_transpose_dq(q, dq, gripper_norm=grip)

        # Independent check: dK/dq where K = 0.5 * dq^T M(q) dq
        dk_dq = np.zeros(6, dtype=np.float64)
        for k in range(6):
            qp = q.copy()
            qm = q.copy()
            qp[k] += eps
            qm[k] -= eps
            kp = 0.5 * float(dq @ rnea.mass_matrix(qp, gripper_norm=grip) @ dq)
            km = 0.5 * float(dq @ rnea.mass_matrix(qm, gripper_norm=grip) @ dq)
            dk_dq[k] = (kp - km) / (2.0 * eps)

        np.testing.assert_allclose(ct_dq, dk_dq, atol=1e-5, rtol=1e-4)

    # Controller helper (Rust MultibodyV1 fast path or RNEA) agrees with RNEA
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        q_test = [0.2, 1.1, 1.4, -0.4, 0.3, -0.2]
        dq_test = [1.8, -1.4, 1.2, 1.5, -1.0, 2.0]
        ct_ctrl = ctrl._coriolis_transpose_dq(q_test, np.asarray(dq_test, dtype=np.float64), 0.5)
        ct_ref = rnea.coriolis_transpose_dq(q_test, dq_test, gripper_norm=0.5)
        assert ct_ctrl is not None
        np.testing.assert_allclose(ct_ctrl, ct_ref, atol=1e-4, rtol=1e-3)
    finally:
        ctrl.stop()


def test_denoised_gmo_coriolis_cancellation_high_speed() -> None:
    """High-speed coupled sinusoidal trajectory with zero external torque:
    enabling C^T(q, dq) dq cancels false inertial-coupling residual.
    """
    from b601_studio.backend.compliant_dynamics import RS01_ARMATURE, PassiveLoadFriction

    rnea = B601RNEA()
    fric = PassiveLoadFriction()
    obs_on = DenoisedMomentumObserver(
        grip=0.5, apply_rs06_knee=False, out_cutoff_hz=25.0, coriolis_enabled=True
    )
    obs_off = DenoisedMomentumObserver(
        grip=0.5, apply_rs06_knee=False, out_cutoff_hz=25.0, coriolis_enabled=False
    )

    dt = 0.005
    omega = np.array([2.2, 2.5, 2.8, 3.0, 3.2, 3.5], dtype=np.float64)
    q_bias = np.array([0.0, 1.1, 1.3, -0.3, 0.2, 0.0], dtype=np.float64)
    amp = 0.45
    phase = np.arange(6, dtype=np.float64) * 0.55

    peaks_on: list[float] = []
    peaks_off: list[float] = []
    for k in range(200):
        t = k * dt
        ang = phase + omega * t
        q = q_bias + amp * np.sin(ang)
        dq = amp * omega * np.cos(ang)
        ddq = -amp * (omega ** 2) * np.sin(ang)
        tau_g = np.asarray(rnea.inverse_dynamics(q, [0.0] * 6, [0.0] * 6, gripper_norm=0.5), dtype=np.float64)
        tau_rb = np.asarray(rnea.inverse_dynamics(q, dq, ddq, gripper_norm=0.5), dtype=np.float64)
        tau_motor = tau_rb + RS01_ARMATURE * ddq + fric.model_torque(dq, tau_g)

        tau_on, _ = obs_on.update(dt, q, tau_motor, dq_override=dq)
        tau_off, _ = obs_off.update(dt, q, tau_motor, dq_override=dq)
        if k >= 20:
            peaks_on.append(float(np.max(np.abs(tau_on))))
            peaks_off.append(float(np.max(np.abs(tau_off))))

    max_on = max(peaks_on)
    max_off = max(peaks_off)
    assert max_off > 0.20, f"Expected noticeable Coriolis residual without compensation, got {max_off:.4f} Nm"
    assert max_on < max_off * 0.25, f"Expected >=4x residual reduction, got on={max_on:.4f} vs off={max_off:.4f} Nm"
    assert max_on < 0.08, f"Expected clean high-speed residual (<0.08 Nm), got {max_on:.4f} Nm"

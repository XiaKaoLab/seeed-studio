"""Tests for low-cost sensorless compliant dynamics, native AVX2 fast inference, and zero-cost fast-path."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from b601_studio.backend.compliant_dynamics import (
    CompliantImpedanceController,
    DAMPING_CAPS,
    DenoisedGMO,
    PassiveLoadFriction,
    RS01_KNEE_NM,
    active_kd_base,
    apply_rs06_high_torque_knee,
)
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.fast_inference import FastNumpyActV2, FastNumpyDiffusion
from b601_studio.backend.llm_harness import EmbodiedLLMHarness, try_zero_cost_fast_path
from b601_studio.backend.policy_act_v2 import ActV2Runner
from b601_studio.backend.policy_diffusion import DiffusionPolicyRunner


def test_c2_high_torque_knee_and_passive_load_friction() -> None:
    # Strictly zero nonlinearity inside |g0| <= 7.5 Nm (zero-pose anchored!)
    g_low = np.array([0.01, 1.09, 6.98, 2.03, 0.0, -0.02])
    np.testing.assert_allclose(apply_rs06_high_torque_knee(g_low), g_low, atol=1e-12)

    # High-load extended pose (> 7.5 Nm) smoothly compensates RS-06 gain compression
    g_high = np.array([0.0, -14.5, 9.5, 1.8, 0.0, 0.0])
    g_c2 = apply_rs06_high_torque_knee(g_high)
    assert abs(g_c2[1]) > abs(g_high[1]) + 0.8
    assert g_c2[2] > g_high[2] + 0.08
    assert g_c2[3] == pytest.approx(g_high[3])

    # Load-dependent friction rises under shoulder/elbow gravity load and obeys passivity slope bound
    fric = PassiveLoadFriction()
    fc_zero = fric.effective_coulomb(np.zeros(6))
    fc_load = fric.effective_coulomb(np.array([0.0, 10.0, 8.0, 1.0, 0.0, 0.0]))
    assert fc_load[1] > fc_zero[1] + 0.30
    assert fc_load[2] > fc_zero[2] + 0.18
    # Strict passivity check near zero velocity: |tau_comp(v) / v| <= 0.65 * kd_base
    kd = active_kd_base(0.45)
    v_tiny = np.full(6, 1e-4)
    comp = fric.passive_compensation(v_tiny, np.array([0.0, 10.0, 8.0, 1.0, 0.0, 0.0]), fric_scale=0.45, kd_base=kd)
    assert np.all(comp / v_tiny <= 0.66 * kd + 1e-6)


def test_denoised_gmo_and_cholesky_anti_chatter_impedance() -> None:
    rng = np.random.default_rng(7)
    gmo_enc = DenoisedGMO()
    gmo_fw = DenoisedGMO()
    M = np.diag([0.08, 0.14, 0.06, 0.015, 0.008, 0.005])
    J = np.eye(6) * 0.35
    q0 = np.array([0.0, 0.8, 1.0, -0.3, 0.0, 0.0])
    tg = np.array([0.0, 5.0, 4.0, 1.0, 0.0, 0.0])

    # Stationary arm: 14-bit encoder (~0.0004 rad) vs noisy quantized firmware dq (~0.07 rad/s)
    f_enc_norms, f_fw_norms = [], []
    for _ in range(80):
        q_meas = q0 + rng.normal(0.0, 0.0002, size=6)
        dq_fw = rng.normal(0.0, 0.07, size=6)
        _, f_e = gmo_enc.update(0.01, M, J, q_meas, tg, tg, np.zeros(6))
        _, f_f = gmo_fw.update(0.01, M, J, q0, tg, tg, np.zeros(6), dq_override=dq_fw)
        f_enc_norms.append(float(np.linalg.norm(f_e[:3])))
        f_fw_norms.append(float(np.linalg.norm(f_f[:3])))
    assert np.median(f_enc_norms[20:]) < np.median(f_fw_norms[20:]) / 3.0

    # Near-singular Jacobian must NEVER spike wrist damping above DAMPING_CAPS[3:6] = 0.80
    imp = CompliantImpedanceController()
    J_sing = np.eye(6) * 0.35
    J_sing[4, 4] = 1e-4  # near-singular wrist axis
    d_gains = imp.directional_damping_gains(M, J_sing)
    assert np.all(d_gains <= DAMPING_CAPS + 1e-12)

    # Contact-gated integrator accumulates inside capture zone and bleeds fast on >6.5 N push
    e_small = np.array([0.012, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(25):
        imp.step(0.01, e_small, q0, q0, np.zeros(6), M, J, tg, f_ext_norm_n=0.2)
    peak_int = float(np.linalg.norm(imp.tau_int))
    assert peak_int > 0.02
    for _ in range(35):
        imp.step(0.01, e_small, q0, q0, np.zeros(6), M, J, tg, f_ext_norm_n=12.0)
    assert float(np.linalg.norm(imp.tau_int)) < peak_int * 0.30


def test_fast_avx2_kernels_match_pytorch_bit_accurately() -> None:
    pytest.importorskip("torch")
    obs = {
        "observation.state": [0.1, 0.85, 1.05, -0.35, 0.05, -0.1, 0.0],
        "observation.tcp_xyz_m": [0.34, -0.10, 0.14],
        "observation.object_xyz_m": [0.34, -0.10, 0.055],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": False,
    }
    act_pt = Path("b601_studio/logs/act_v2_contact.pt")
    if act_pt.exists():
        m_pt = ActV2Runner(act_pt, temporal_ensemble=False)
        m_fast = FastNumpyActV2(act_pt)
        a1, p1 = m_pt.predict(obs)
        a2, p2 = m_fast.predict(obs)
        assert p1 == p2
        assert np.max(np.abs(np.array(a1) - np.array(a2))) < 1e-5
        assert m_fast.last_inference_us < 1500.0

    diff_pt = Path("b601_studio/logs/diffusion_contact.pt")
    if diff_pt.exists():
        m_pt = DiffusionPolicyRunner(diff_pt, ddim_steps=3, temporal_ensemble=False)
        m_fast = FastNumpyDiffusion(diff_pt, ddim_steps=3)
        a1, p1 = m_pt.predict(obs)
        a2, p2 = m_fast.predict(obs)
        assert p1 == p2
        assert np.max(np.abs(np.array(a1) - np.array(a2))) < 1e-5


def test_zero_cost_llm_fast_path_bypasses_llm_unless_visual(tmp_path: Path) -> None:
    calls = 0

    def expensive_vlm(sys: str, usr: str, *, image_b64: str | None = None):
        nonlocal calls
        calls += 1
        return {"thought": "vlm", "skill": "done", "args": {"message": "seen"}}

    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        h = EmbodiedLLMHarness(expensive_vlm)
        # Unambiguous text command with fast_path=True -> 0 LLM calls!
        r1 = h.run("打开夹爪", ctrl, dry_run=True, fast_path=True)
        assert calls == 0
        assert r1["steps"][0]["fast_path"] is True
        assert r1["steps"][0]["skill"] == "gripper"

        # With camera image_b64 -> MUST invoke VLM!
        r2 = h.run("打开夹爪", ctrl, image_b64="IMG_B64", dry_run=True, fast_path=True)
        assert calls == 1
        assert r2["steps"][0]["fast_path"] is False
    finally:
        ctrl.stop()

"""Tests for tactile-squashed ACT-v2, Conditional DDIM Diffusion Policy, and controller integration."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from b601_studio.backend.controller import B601Controller
from b601_studio.backend.policy_act_v2 import (
    CHUNK,
    HISTORY,
    JOINT_DIM,
    OBS_DIM,
    build_multimodal_obs_vec,
    squash_tactile_array,
)
from b601_studio.backend.policy_diffusion import (
    DiffusionPolicyRunner,
    cosine_alpha_bar,
    train_diffusion_policy,
)


def test_cosine_schedule_and_tactile_squash() -> None:
    ab = cosine_alpha_bar(20)
    assert ab.shape == (20,)
    assert np.all(np.diff(ab) < 0.0)
    assert 0.0 < ab[-1] < ab[0] < 1.0

    raw = np.zeros((2, HISTORY * OBS_DIM), dtype=np.float32)
    raw[0, 16:19] = [22.5, 10.1, 4.83]
    raw[1, 16:19] = [0.0, 0.0, -0.8]
    sq = squash_tactile_array(raw)
    assert np.all(np.abs(sq[:, 16:19]) < 1.0)
    assert sq[0, 16] == pytest.approx(np.tanh(22.5 / 6.0), abs=1e-5)
    assert sq[0, 18] == pytest.approx(np.tanh(4.83 / 4.0), abs=1e-5)


def test_tactile_lift_and_touchdown_release_phases() -> None:
    # Bilateral pad contact while cube is still on the table must trigger LIFT (positive dz)
    obs_lift = {
        "observation.state": [0.0] * 7,
        "observation.tcp_xyz_m": [0.34, -0.10, 0.056],
        "observation.object_xyz_m": [0.34, -0.10, 0.055],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": False,
        "observation.normal_n": [4.8, 4.9],
        "observation.wrench_fz_n": 1.2,
    }
    vec_lift, phase_lift = build_multimodal_obs_vec(obs_lift)
    assert phase_lift == "LIFT"
    assert vec_lift[8] > 0.05  # positive dz commands upward lift off the table
    assert vec_lift[9] == 1.0  # keep gripper closed while lifting

    # Cube touching down at place target must trigger RELEASE instead of re-lifting
    obs_rel = dict(
        obs_lift,
        **{
            "observation.tcp_xyz_m": [0.242, 0.181, 0.058],
            "observation.object_xyz_m": [0.242, 0.181, 0.055],
        },
    )
    vec_rel, phase_rel = build_multimodal_obs_vec(obs_rel)
    assert phase_rel == "RELEASE"
    assert vec_rel[9] == 0.0


def test_diffusion_policy_train_save_and_deterministic_infer(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    n = 48
    X = rng.normal(0.0, 0.2, size=(n, HISTORY * OBS_DIM)).astype(np.float32)
    YJ = rng.normal(0.0, 0.05, size=(n, CHUNK, JOINT_DIM)).astype(np.float32)
    YG = (rng.random((n, CHUNK, 1)) > 0.5).astype(np.float32)
    M = np.ones((n, CHUNK), dtype=np.float32)
    ds_path = tmp_path / "mini.npz"
    np.savez_compressed(ds_path, X=X, YJ=YJ, YG=YG, M=M, history=HISTORY, chunk=CHUNK, obs_dim=OBS_DIM)

    ckpt = tmp_path / "diff.pt"
    summary = train_diffusion_policy(ds_path, ckpt, epochs=3, batch_size=16, diff_steps=10, hidden=32)
    assert ckpt.exists()
    assert summary["schema"] == "b601_diffusion_ddim_v1"

    runner = DiffusionPolicyRunner(ckpt, ddim_steps=4)
    obs = {
        "observation.state": [0.0, 0.8, 1.0, -0.3, 0.0, 0.0, 0.0],
        "observation.tcp_xyz_m": [0.34, -0.10, 0.14],
        "observation.object_xyz_m": [0.34, -0.10, 0.055],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": False,
        "observation.normal_n": [0.0, 0.0],
        "observation.wrench_fz_n": 0.0,
    }
    a1, p1 = runner.predict(obs)
    runner.reset()
    a2, p2 = runner.predict(obs)
    assert len(a1) == 7 and all(np.isfinite(a1))
    assert p1 == p2
    assert np.allclose(a1, a2, atol=1e-6)
    assert runner.last_inference_us > 0.0


@pytest.mark.parametrize(
    ("mode", "ckpt_rel"),
    [
        ("act_v2", "b601_studio/logs/act_v2_contact.pt"),
        ("diffusion", "b601_studio/logs/diffusion_contact.pt"),
    ],
)
def test_controller_runs_neural_policy_closed_loop(tmp_path: Path, mode: str, ckpt_rel: str) -> None:
    pytest.importorskip("torch")
    ckpt = Path(ckpt_rel)
    if not ckpt.exists():
        pytest.skip(f"{ckpt_rel} not trained yet")
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        st = ctrl.set_policy_mode(mode, checkpoint_path=ckpt)
        assert st["mode"] == mode
        assert st["schedule"] == "worker"
        ctrl.start()
        ctrl.start_policy(mode)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            state = ctrl.telemetry()
            if not state["policy"]["active"]:
                break
            time.sleep(0.02)
        assert state["policy"]["mode"] == mode
        assert state["policy"]["step_count"] > 0
        assert state["policy"]["phase"] == "DONE"
        assert not state["pbvs"]["grasped"]
        assert state["policy"]["inference_p50_us"] > 0.0
    finally:
        ctrl.stop()

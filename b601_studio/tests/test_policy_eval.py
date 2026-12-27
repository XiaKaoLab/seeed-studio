"""Tests for simulation-side policy evaluation and DAgger RFF training."""

from __future__ import annotations

from pathlib import Path

from b601_studio.backend.kinematics.solver import B601Kinematics
from b601_studio.backend.kinematics.urdf_model import load_b601_urdf
from b601_studio.backend.policy_eval import (
    _sample_tasks,
    eval_mujoco_contact_sweep,
    rollout_kinematic_policy,
    run_benchmark,
    train_dagger_rff_policy,
)
from b601_studio.backend.policy_trainer import UltraFastRffPolicy
import numpy as np
import pytest


def test_dagger_rff_saves_v3_compatible_policy(tmp_path: Path) -> None:
    kin = B601Kinematics(load_b601_urdf())
    save_path = tmp_path / "dagger_rff.json"
    policy, history = train_dagger_rff_policy(
        kin,
        init_demos=8,
        dagger_rounds=2,
        demos_per_round=8,
        save_path=save_path,
    )
    assert save_path.exists()
    assert len(history) == 3
    assert history[-1]["samples"] >= history[0]["samples"]

    reloaded = UltraFastRffPolicy.load(save_path)
    np.testing.assert_allclose(
        reloaded.predict_one([0.1] * 10),
        policy.predict_one([0.1] * 10),
    )

    tasks = _sample_tasks(np.random.default_rng(123), 10, ood=False)
    stats, _, _ = rollout_kinematic_policy(kin, reloaded, tasks)
    assert stats["tasks"] == 10
    assert 0.0 <= stats["success_rate"] <= 1.0


def test_benchmark_compares_expert_and_students() -> None:
    kin = B601Kinematics(load_b601_urdf())
    report = run_benchmark(kin, eval_tasks_n=10, seed=99)
    assert {"expert", "bc_12", "bc_48", "dagger_rff"} <= set(report.keys())
    assert report["expert"]["in_dist"]["success_rate"] >= 0.8


def test_mujoco_contact_sweep() -> None:
    pytest.importorskip("mujoco")
    rows = eval_mujoco_contact_sweep(masses_kg=[0.08], frictions=[0.05, 0.9])
    assert len(rows) == 2
    low_mu, high_mu = rows
    assert not low_mu["lifted"]
    assert high_mu["lifted"]

"""Tests for the hardened simulation stress benchmark and MuJoCo closed-loop policy eval."""

from __future__ import annotations

from b601_studio.backend.kinematics.solver import B601Kinematics
from b601_studio.backend.kinematics.urdf_model import load_b601_urdf
from b601_studio.backend.policy_runner import ClosedLoopVisualServoPolicy
from b601_studio.backend.policy_stress import (
    eval_policy_in_mujoco_contact,
    policy_grip_to_urdf_opening,
    run_stress_comparison,
)
import pytest


def test_grip_mapping_direction() -> None:
    assert policy_grip_to_urdf_opening(0.0) == pytest.approx(0.96)
    assert policy_grip_to_urdf_opening(1.0) == pytest.approx(0.28)
    assert policy_grip_to_urdf_opening(-0.5) == pytest.approx(0.96)
    assert policy_grip_to_urdf_opening(1.5) == pytest.approx(0.28)


def test_stress_comparison_runs_all_policies() -> None:
    kin = B601Kinematics(load_b601_urdf())
    report = run_stress_comparison(kin, eval_tasks_n=10, seed=123)
    assert {"expert", "bc_clean", "bc_noisy", "dagger_hard"} <= set(report["results"].keys())
    assert len(report["dagger_history"]) == 4


def test_policy_in_mujoco_contact_closed_loop() -> None:
    pytest.importorskip("mujoco")
    kin = B601Kinematics(load_b601_urdf())
    expert = ClosedLoopVisualServoPolicy(kin)
    res = eval_policy_in_mujoco_contact(kin, expert)
    assert res["kernel"] in {"native", "python"}
    assert res["peak_z_m"] > 0.085
    assert res["released"]

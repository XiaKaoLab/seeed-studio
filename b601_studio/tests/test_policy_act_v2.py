"""Tests for ACT-v2 multimodal observation packing, zero-error anchor, and tactile reflex."""

from __future__ import annotations

from pathlib import Path

from b601_studio.backend.policy_act_v2 import (
    ActV2Runner,
    OBS_DIM,
    build_multimodal_obs_vec,
)
import pytest


def test_multimodal_obs_vec_shape_and_fields() -> None:
    obs = {
        "observation.state": [0.0] * 7,
        "observation.tcp_xyz_m": [0.30, 0.0, 0.20],
        "observation.object_xyz_m": [0.34, -0.10, 0.055],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": True,
        "observation.object_class": 2,
        "observation.distractor_xyz_m": [0.40, 0.05, 0.05],
        "observation.object_height_m": 0.068,
        "observation.normal_n": [3.2, 3.4],
        "observation.wrench_fz_n": -0.95,
    }
    vec, phase = build_multimodal_obs_vec(obs)
    assert vec.shape == (OBS_DIM,)
    assert phase == "CARRY_TO_PLACE"
    assert vec[10:13].tolist() == [0.0, 0.0, 1.0]
    assert vec[16:19].tolist() == pytest.approx([3.2, 3.4, -0.95], abs=1e-5)


def test_act_v2_runner_hysteresis_and_tactile_reflex() -> None:
    ckpt = Path("b601_studio/logs/act_v2_policy.pt")
    if not ckpt.exists():
        pytest.skip("act_v2_policy.pt not present")
    runner = ActV2Runner(ckpt, temporal_ensemble=False)
    obs = {
        "observation.state": [0.0, 0.8, 1.0, -0.3, 0.0, 0.0, 0.85],
        "observation.tcp_xyz_m": [0.34, -0.10, 0.14],
        "observation.object_xyz_m": [0.34, -0.10, 0.14],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": True,
        "observation.object_class": 0,
        "observation.object_height_m": 0.042,
        "observation.normal_n": [4.0, 4.1],
        "observation.wrench_fz_n": -0.78,
    }
    act_ok, _ = runner.predict(obs)
    assert act_ok[6] == pytest.approx(0.85)
    act_slip, _ = runner.predict(dict(obs, **{"observation.normal_n": [0.8, 0.9]}))
    assert act_slip[6] == pytest.approx(0.96)

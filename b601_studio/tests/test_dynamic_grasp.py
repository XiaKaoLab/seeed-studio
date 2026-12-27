"""Tests for dynamic grasping (tracking, intercept prediction, state machine, controller integration)."""

from __future__ import annotations

import math
import time

import pytest

from b601_studio.backend.controller import B601Controller, ControlMode
from b601_studio.backend.dynamic_grasp import (
    DynamicGraspConfig,
    DynamicGraspPlanner,
    TargetMotionEstimator,
    predict_intercept,
)
from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf
from b601_studio.backend.nl_skill_router import parse_nl_command


def _make_kin() -> B601Kinematics:
    return B601Kinematics(load_b601_urdf())


def test_target_motion_estimator_estimates_velocity_and_rejects_stale() -> None:
    cfg = DynamicGraspConfig(max_obs_age_s=0.20, vel_ema_alpha=1.0)
    est = TargetMotionEstimator(cfg)

    est.update([0.30, -0.10, 0.06], timestamp_s=1.0, track_id=1)
    assert est.is_fresh(1.05) is True
    assert est.is_fresh(1.30) is False

    # Constant +0.10 m/s in Y
    sample = est.update([0.30, -0.09, 0.06], timestamp_s=1.1, track_id=1)
    assert math.isclose(sample.velocity_m_s[0], 0.0, abs_tol=1e-6)
    assert math.isclose(sample.velocity_m_s[1], 0.10, abs_tol=1e-4)
    assert math.isclose(sample.velocity_m_s[2], 0.0, abs_tol=1e-6)

    # Prediction forward 0.10 s
    pred = est.predict(1.2)
    assert pred is not None
    assert math.isclose(pred[1], -0.08, abs_tol=1e-4)

    # Out-of-order observation is ignored
    prev = est.update([0.99, 0.99, 0.99], timestamp_s=1.05, track_id=1)
    assert prev.xyz_m == [0.30, -0.09, 0.06]

    # Non-finite input rejected
    with pytest.raises(ValueError):
        est.update([float("nan"), 0.0, 0.1], timestamp_s=1.2)


def test_predict_intercept_lead_and_safety_checks() -> None:
    cfg = DynamicGraspConfig(
        approach_speed_m_s=0.20,
        max_target_speed_m_s=0.25,
        max_lead_s=0.60,
        z_floor_min_m=0.045,
    )

    # Moving target in +Y leads ahead of instantaneous position
    sol = predict_intercept(
        tcp_xyz_m=[0.30, -0.20, 0.18],
        target_xyz_m=[0.30, 0.0, 0.055],
        target_vel_m_s=[0.0, 0.08, 0.0],
        cfg=cfg,
    )
    assert sol.feasible is True
    assert sol.lead_time_s > 0.0
    assert sol.intercept_xyz_m[1] > 0.0
    assert sol.intercept_xyz_m[2] >= cfg.z_floor_min_m

    # Target exceeding max speed is rejected
    fast = predict_intercept(
        tcp_xyz_m=[0.30, 0.0, 0.18],
        target_xyz_m=[0.30, 0.0, 0.055],
        target_vel_m_s=[0.40, 0.0, 0.0],
        cfg=cfg,
    )
    assert fast.feasible is False
    assert fast.reason.startswith("target_too_fast")

    # Target drifting far out of workspace is rejected
    oob = predict_intercept(
        tcp_xyz_m=[0.30, 0.0, 0.18],
        target_xyz_m=[0.45, 0.30, 0.055],
        target_vel_m_s=[0.20, 0.12, 0.0],
        cfg=cfg,
    )
    assert oob.feasible is False
    assert oob.reason == "intercept_out_of_workspace"


def test_dynamic_grasp_planner_state_machine_moving_target() -> None:
    kin = _make_kin()
    cfg = DynamicGraspConfig(
        grasp_dwell_s=0.05,
        release_dwell_s=0.05,
        z_floor_min_m=0.045,
        standoff_z_m=0.085,
    )
    planner = DynamicGraspPlanner(kin, cfg)
    t = 10.0
    planner.reset(place_xyz_m=[0.24, 0.18, 0.055], now_s=t)

    # 1. No target yet -> SEARCH
    r = planner.step([0.0] * 6, [0.30, 0.0, 0.22], grasped=False, now_s=t)
    assert r.phase == "SEARCH"
    assert r.target_joints_7 is None

    # 2. Moving target observed -> TRACK_INTERCEPT
    obj = [0.30, -0.05, 0.055]
    vel = [0.0, 0.04, 0.0]
    planner.observe_target(obj, velocity_m_s=vel, timestamp_s=t, track_id=1)
    r = planner.step([0.0] * 6, [0.25, -0.15, 0.22], grasped=False, now_s=t + 0.01)
    assert r.phase == "TRACK_INTERCEPT"
    assert r.target_joints_7 is not None and len(r.target_joints_7) == 7
    assert r.target_joints_7[6] == cfg.gripper_open

    # 3. TCP aligned above intercept -> DESCEND
    assert r.intercept is not None
    pred = r.intercept.intercept_xyz_m
    r = planner.step(r.target_joints_7[:6], [pred[0], pred[1], pred[2] + cfg.standoff_z_m], grasped=False, now_s=t + 0.05)
    assert r.phase == "DESCEND"

    # 4. TCP at target height -> GRASP (closing gripper)
    planner.observe_target(obj, velocity_m_s=[0.0, 0.0, 0.0], timestamp_s=t + 0.08, track_id=1)
    r = planner.step(r.target_joints_7[:6], obj, grasped=False, now_s=t + 0.09)
    assert r.phase == "GRASP"
    assert r.target_joints_7 is not None and r.target_joints_7[6] == cfg.gripper_closed

    # 5. Grasped -> LIFT -> CARRY_TO_PLACE -> LOWER_PLACE -> RELEASE -> DONE
    r = planner.step(r.target_joints_7[:6], obj, grasped=True, now_s=t + 0.15)
    assert r.phase == "LIFT"

    r = planner.step(r.target_joints_7[:6], [obj[0], obj[1], 0.15], grasped=True, now_s=t + 0.20)
    assert r.phase == "CARRY_TO_PLACE"

    r = planner.step(r.target_joints_7[:6], [0.24, 0.18, 0.14], grasped=True, now_s=t + 0.25)
    assert r.phase == "LOWER_PLACE"

    r = planner.step(r.target_joints_7[:6], [0.24, 0.18, 0.055], grasped=True, now_s=t + 0.30)
    assert r.phase == "RELEASE"

    r = planner.step(r.target_joints_7[:6], [0.24, 0.18, 0.055], grasped=True, now_s=t + 0.40)
    assert r.phase == "DONE"
    assert r.done is True


def test_dynamic_grasp_planner_target_timeout_aborts() -> None:
    kin = _make_kin()
    cfg = DynamicGraspConfig(max_obs_age_s=0.1, target_timeout_s=0.2)
    planner = DynamicGraspPlanner(kin, cfg)
    planner.reset(now_s=0.0)
    planner.observe_target([0.30, 0.0, 0.06], timestamp_s=0.0, track_id=1)
    r = planner.step([0.0] * 6, [0.30, 0.0, 0.20], now_s=0.5)
    assert r.phase == "ABORT"
    assert r.abort_reason == "target_timeout"
    assert r.done is True


def test_nl_skill_router_recognizes_dynamic_grasp() -> None:
    intent = parse_nl_command("动态抓取方块放到左边")
    assert intent["skill"] == "dynamic_grasp"
    assert intent["place_xyz_m"][1] > 0.0

    intent_en = parse_nl_command("intercept moving cube to the right")
    assert intent_en["skill"] == "dynamic_grasp"
    assert intent_en["place_xyz_m"][1] < 0.0


def test_controller_dynamic_grasp_virtual_can_lifecycle() -> None:
    ctrl = B601Controller(defer_virtual_enable=True)
    ctrl.start()
    try:
        # Must be in MIT_JOINT mode (no auto-enable when IDLE)
        ctrl.emergency_stop("test_estop")
        with pytest.raises(RuntimeError):
            ctrl.start_dynamic_grasp(object_xyz_m=[0.34, -0.10, 0.055], velocity_m_s=[0.0, 0.05, 0.0])

        ctrl.enable_all()
        ctrl.set_mode(ControlMode.MIT_JOINT)

        status = ctrl.start_dynamic_grasp(
            object_xyz_m=[0.34, -0.10, 0.055],
            velocity_m_s=[0.0, 0.05, 0.0],
            place_xyz_m=[0.24, 0.18, 0.055],
            sim_mode="linear",
        )
        assert status["active"] is True
        assert status["sim_enabled"] is True

        # Wait briefly for control loop to advance dynamic grasp
        time.sleep(0.12)
        mid = ctrl.get_dynamic_grasp_status()
        assert mid["phase"] in ("TRACK_INTERCEPT", "DESCEND", "GRASP", "SEARCH", "LIFT")

        # Stop cleanly aligns q_des = q_actual
        stopped = ctrl.stop_dynamic_grasp()
        assert stopped["active"] is False
        assert stopped["sim_enabled"] is False
        for j in ctrl.joints:
            assert math.isclose(j.q_des, j.q_actual, abs_tol=1e-6)
    finally:
        ctrl.stop()


def test_d415_grasp_bridge_transform_and_validation() -> None:
    from b601_studio.backend.d415_grasp_bridge import (
        camera_to_base_observation,
        select_d415_track,
        validate_rigid_transform,
    )

    # 90-degree rotation around Z + translation [0.30, -0.05, 0.055]
    t_bc = [
        [0.0, -1.0, 0.0, 0.30],
        [1.0, 0.0, 0.0, -0.05],
        [0.0, 0.0, 1.0, 0.055],
        [0.0, 0.0, 0.0, 1.0],
    ]
    assert validate_rigid_transform(t_bc).shape == (4, 4)

    obs = camera_to_base_observation(
        {"name": "cube", "track_id": 7, "xyz": [20.0, 10.0, 5.0], "velocity_mm_s": [100.0, 0.0, 0.0]},
        t_bc,
    )
    assert math.isclose(obs["xyz_m"][0], 0.29, abs_tol=1e-6)
    assert math.isclose(obs["xyz_m"][1], -0.03, abs_tol=1e-6)
    assert math.isclose(obs["xyz_m"][2], 0.06, abs_tol=1e-6)
    # Velocity rotates cleanly without translation
    assert obs["velocity_m_s"] is not None
    assert math.isclose(obs["velocity_m_s"][0], 0.0, abs_tol=1e-6)
    assert math.isclose(obs["velocity_m_s"][1], 0.10, abs_tol=1e-6)
    assert obs["in_workspace"] is True

    # Preferred track selection
    sel = select_d415_track(
        [
            {"name": "cube", "track_id": 1, "xyz": [10.0, 0.0, 0.0]},
            {"name": "cube", "track_id": 7, "xyz": [20.0, 10.0, 5.0]},
        ],
        t_bc,
        preferred_track_id=7,
    )
    assert sel is not None and sel["track_id"] == 7

    # Non-orthogonal rotation rejected
    bad = [[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    with pytest.raises(ValueError):
        validate_rigid_transform(bad)


def test_controller_random_sim_and_d415_bridge() -> None:
    ctrl = B601Controller(defer_virtual_enable=True)
    ctrl.start()
    try:
        ctrl.enable_all()
        ctrl.set_mode(ControlMode.MIT_JOINT)

        t_bc = [
            [1.0, 0.0, 0.0, 0.30],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.06],
            [0.0, 0.0, 0.0, 1.0],
        ]
        pushed = ctrl.update_dynamic_target_from_d415(
            objects=[{"name": "block", "track_id": 3, "xyz": [20.0, -30.0, 0.0], "velocity_mm_s": [0.0, 40.0, 0.0]}],
            base_from_camera_m=t_bc,
            preferred_track_id=3,
        )
        assert pushed["d415_matched"] is True
        assert pushed["target_source"] == "d415"
        assert math.isclose(pushed["target_xyz_m"][0], 0.32, abs_tol=1e-4)

        st = ctrl.start_dynamic_grasp(
            object_xyz_m=[0.32, -0.04, 0.055],
            velocity_m_s=[0.02, 0.03, 0.0],
            place_xyz_m=[0.24, 0.18, 0.055],
            sim_mode="random",
        )
        assert st["active"] is True
        assert st["sim_mode"] == "random"
        time.sleep(0.10)
        stopped = ctrl.stop_dynamic_grasp()
        assert stopped["active"] is False
    finally:
        ctrl.stop()


def test_contact_scene_dynamic_grasp_friction_and_slip(tmp_path) -> None:
    pytest.importorskip("mujoco")
    import numpy as np

    for mu, expect_done in ((0.90, True), (0.01, False)):
        arm = B601Controller(logs_dir=tmp_path / f"mu_{mu}", calibration_path=tmp_path / f"cal_{mu}.json")
        try:
            if arm._multibody is None:
                pytest.skip("native multibody extension required")
            arm.set_gravity_options(coupled=True)
            arm.set_contact_scene(True, 0.08, mu)
            arm.enable_all()
            arm.set_mode(ControlMode.MIT_JOINT)
            t0 = time.monotonic()
            arm._step_once(t0, 0.005)
            scene = arm._contact
            assert scene is not None
            arm.start_dynamic_grasp(
                place_xyz_m=[0.24, 0.18, 0.055],
                object_xyz_m=[0.34, -0.10, 0.055],
                velocity_m_s=[0.0, 0.0, 0.0],
            )
            arm._dynamic_grasp.reset(place_xyz_m=[0.24, 0.18, 0.055], now_s=t0)
            fz_samples = []
            for tick in range(1, 900):
                arm._step_once(t0 + tick * 0.005, 0.005)
                assert not arm.estop_active
                if arm._pbvs_grasped:
                    fz_samples.append(float(scene.wrench[2]))
                if not arm._dynamic_grasp_active and tick > 15:
                    break
            if expect_done:
                assert arm._dynamic_grasp.phase == "DONE"
                assert len(fz_samples) > 100
                assert np.median(fz_samples) == pytest.approx(-0.08 * 9.81, abs=0.08)
                assert scene.peak_z_m > 0.09
                assert math.dist(scene.data.qpos[:2].tolist(), [0.24, 0.18]) < 0.02
            else:
                assert arm._dynamic_grasp.phase == "ABORT"
                assert arm._dynamic_grasp.abort_reason == "grasp_slip"
                assert not fz_samples
                assert scene.peak_z_m < 0.058
                assert scene.on_table is True
        finally:
            arm.stop()

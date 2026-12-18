# B601-RS closed-loop simulation policy deployment.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
import subprocess
from unittest.mock import Mock
import time

import pytest
from b601_studio.backend import rust_bridge
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.policy_trainer import UltraFastRffPolicy, tracking_input
from pathlib import Path
from typing import Any
from b601_studio.backend.protocol import CanFrame

import numpy as np

from b601_studio.backend.bus.mujoco_bus import detect_mujoco_status
from b601_studio.backend.kinematics.online_scurve import OnlineSCurvePlanner
from b601_studio.backend.kinematics.rnea import B601RNEA
from b601_studio.backend.kinematics.solver import B601Kinematics
from b601_studio.backend.kinematics.urdf_model import load_b601_urdf
from b601_studio.backend.nl_skill_router import parse_nl_command
from b601_studio.backend.pbvs_pick_place import plan_pbvs_pick_place
from b601_studio.backend.policy_runner import ClosedLoopVisualServoPolicy
from b601_studio.backend.policy_trainer import train_fast_imitation_policy
from b601_studio.backend.vision_lerobot import (
    EyeInHandCalibration,
    LeRobotEpisodeRecorder,
    compute_pbvs_grasp_target,
)
from b601_studio.mcp_server import handle_mcp_request


def test_rnea_matches_static_gravity_and_computes_inertia() -> None:
    model = load_b601_urdf()
    kin = B601Kinematics(model)
    rnea = B601RNEA()

    q = np.array([0.2, 0.5, -0.7, 0.3, -0.4, 0.1], dtype=float)
    zero = np.zeros(6, dtype=float)
    tau_rnea_static = rnea.inverse_dynamics(q, zero, zero)
    tau_grav = kin.gravity_torques(q)
    # RNEA models the 6-DOF arm links (link1-link6); kin.gravity_torques also adds tiny gripper fingers (~0.015 Nm)
    assert np.allclose(tau_rnea_static, tau_grav, atol=0.03)

    ddq = np.array([1.0, -1.5, 2.0, 0.5, -1.0, 1.0], dtype=float)
    tau_dynamic = rnea.inverse_dynamics(q, zero, ddq)
    assert np.linalg.norm(np.array(tau_dynamic) - np.array(tau_rnea_static)) > 0.05


def test_online_scurve_respects_vel_acc_jerk_on_replan() -> None:
    planner = OnlineSCurvePlanner(
        dof=6,
        max_vel=1.2,
        max_acc=3.0,
        max_jerk=25.0,
    )
    dt = 0.005
    target = [0.8, -0.5, 0.4, 0.0, 0.0, 0.0]

    max_v = 0.0
    max_a = 0.0
    q = [0.0] * 6
    for step in range(900):
        if step == 80:
            # Mid-flight target reversal
            target = [-0.3, 0.6, -0.2, 0.0, 0.0, 0.0]
        q, dq, ddq = planner.step(target, dt)
        max_v = max(max_v, float(np.max(np.abs(dq))))
        max_a = max(max_a, float(np.max(np.abs(ddq))))

    assert max_v <= 1.25
    assert max_a <= 3.1
    assert np.allclose(q[:3], [-0.3, 0.6, -0.2], atol=0.05)


def test_rust_rt_daemon_500hz_executes_and_writes_shm(tmp_path: Path) -> None:
    exe = (
        Path(__file__).resolve().parent.parent
        / "rust_core"
        / "target"
        / "release"
        / "b601_rt_daemon.exe"
    )
    assert exe.exists(), f"Missing Rust daemon binary: {exe}"
    shm_file = tmp_path / "rt_shm.bin"
    proc = subprocess.run(
        [str(exe), "--cycles", "250", "--hz", "500", "--shm", str(shm_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["cycles"] == 250
    assert summary["target_hz"] == 500.0
    assert summary["avg_step_us"] < 50.0
    assert shm_file.exists()
    assert shm_file.stat().st_size == 88


def test_mujoco_official_scene_files_detected() -> None:
    status = detect_mujoco_status()
    assert status["arm_xml_exists"] is True
    assert status["grasp_scene_xml_exists"] is True


def test_vision_pbvs_and_lerobot_recorder(tmp_path: Path) -> None:
    calib = EyeInHandCalibration()
    T_world_link6 = np.eye(4, dtype=float)
    T_world_link6[:3, 3] = [0.30, 0.0, 0.35]
    target = compute_pbvs_grasp_target(
        T_world_link6=T_world_link6,
        p_obj_cam_m=[0.0, 0.0, 0.20],
        z_floor_min_m=0.04,
        calib=calib,
    )
    assert target["grasp_xyz_m"][2] >= 0.04
    assert target["approach_xyz_m"][2] > target["grasp_xyz_m"][2]

    rec = LeRobotEpisodeRecorder(tmp_path / "lerobot")
    rec.start(task_prompt="pick_cube")
    rec.append_frame(
        timestamp_s=1.0,
        q_actual_7=[0.0] * 7,
        q_action_7=[0.1] * 7,
        tcp_xyz_m=[0.3, 0.0, 0.3],
        tau_ext_6_nm=[0.0] * 6,
    )
    saved = rec.stop_and_save()
    assert saved is not None
    assert saved["frame_count"] == 1
    ep_path = Path(saved["path"])
    assert ep_path.exists()
    lines = ep_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    meta = json.loads(lines[0])
    assert meta["_meta"]["schema"] == "lerobot_b601_rs_v1"
    row = json.loads(lines[1])
    assert row["task"] == "pick_cube"
    assert len(row["observation.state"]) == 7


def test_mcp_server_initialize_and_tools_list() -> None:
    init_resp = handle_mcp_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "b601-rs-studio-mcp"

    list_resp = handle_mcp_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    )
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"b601_get_state", "b601_set_mode", "b601_estop"} <= names


def test_pbvs_7stage_pick_place_plan() -> None:
    model = load_b601_urdf()
    kin = B601Kinematics(model)
    stages = plan_pbvs_pick_place(
        kin=kin,
        q_current_6=[0.0, 0.3, -0.6, 0.0, 0.3, 0.0],
        object_xyz_m=[0.34, -0.10, 0.055],
        place_xyz_m=[0.24, 0.18, 0.055],
    )
    assert len(stages) == 7
    assert stages[0].name == "APPROACH_PICK"
    assert stages[2].name == "CLOSE_GRIPPER"
    assert stages[2].joints[6] > 0.7
    assert stages[5].name == "RELEASE_OBJECT"
    assert stages[5].joints[6] < 0.1
    assert all(s.ik_error_mm < 5.0 for s in stages)


def test_nl_skill_router_parses_chinese_and_english_commands() -> None:
    assert parse_nl_command("把方块抓到左边")["skill"] == "pbvs_pick_place"
    assert parse_nl_command("回待机")["skill"] == "move_preset"
    assert parse_nl_command("打开夹爪")["value"] == 0.0
    assert parse_nl_command("回放示范")["skill"] == "lerobot_replay"
    assert parse_nl_command("急停")["skill"] == "estop"


def test_closed_loop_visual_servo_policy_outputs_valid_actions() -> None:
    model = load_b601_urdf()
    kin = B601Kinematics(model)
    policy = ClosedLoopVisualServoPolicy(kin)
    obs = {
        "observation.state": [0.0, 0.3, -0.6, 0.0, 0.3, 0.0, 0.0],
        "observation.tcp_xyz_m": [0.25, 0.0, 0.25],
        "observation.object_xyz_m": [0.34, -0.10, 0.055],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": False,
    }
    action, phase = policy.predict(obs)
    assert len(action) == 7
    assert phase == "TRACK_ABOVE"
    assert action[6] == 0.0


def test_ultra_fast_policy_trainer_sub_50ms(tmp_path: Path) -> None:
    model = load_b601_urdf()
    kin = B601Kinematics(model)
    save_path = tmp_path / "trained_policy.json"
    policy, metrics = train_fast_imitation_policy(
        kin=kin,
        episodes_dir=tmp_path / "empty_episodes",
        save_path=save_path,
    )
    assert save_path.exists()
    assert metrics["train_ms"] < 50.0
    assert metrics["samples"] >= 100
    pred = policy.predict_one([0.0] * 10)
    assert len(pred) == 7

    restored = UltraFastRffPolicy.load(save_path)
    np.testing.assert_allclose(restored.predict_one([0.1] * 10), policy.predict_one([0.1] * 10))


@pytest.mark.parametrize("mode", ["rust", "rff"])
def test_virtual_policy_pick_and_release(tmp_path: Path, mode: str) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "calibration.json")
    ctrl.lerobot.episodes_dir = tmp_path
    try:
        with pytest.raises(RuntimeError):
            ctrl.set_policy_mode("rff")
        ctrl.train_embodied_policy()
        ctrl.set_policy_mode(mode)
        ctrl.start()
        ctrl.start_lerobot_recording()
        ctrl.start_policy(mode)
        with pytest.raises(RuntimeError):
            ctrl.set_policy_mode("rust")
        deadline = time.monotonic() + 8
        held = False
        while time.monotonic() < deadline:
            state = ctrl.telemetry()
            held |= state["pbvs"]["grasped"]
            if not state["policy"]["active"]:
                break
            time.sleep(0.02)
        assert held and not state["pbvs"]["grasped"]
        assert state["policy"]["phase"] == "DONE"
        assert state["policy"]["mode"] == mode
        assert state["policy"]["step_count"] > 0
        assert state["policy"]["inference_p99_us"] >= state["policy"]["inference_p50_us"] > 0
        assert state["policy"]["period_jitter_p99_us"] > 0
        expected = "inline" if state["policy"]["binding"] == "pyo3" else "worker"
        assert state["policy"]["schedule"] == expected
        assert state["policy"]["feedback_to_batch_p50_us"] > state["policy"]["feedback_to_command_p50_us"]
        assert state["policy"]["binding"] in {"pyo3", "ctypes"}
        assert state["policy"]["feedback_to_command_p50_us"] >= state["policy"]["wake_p50_us"] > 0
        assert state["policy"]["feedback_to_command_p99_us"] >= state["policy"]["inference_p99_us"]
        ctrl.set_policy_mode(mode)
        assert ctrl.get_policy_status()["feedback_to_command_p99_us"] == 0
        assert ctrl.get_policy_status()["feedback_to_batch_p99_us"] == 0
        assert ctrl.stop_lerobot_recording()["saved"]["frame_count"] >= 20
        assert ctrl.train_embodied_policy()["source"] == "lerobot_episodes"
    finally:
        ctrl.stop()


def test_policy_interlocks(tmp_path: Path) -> None:
    ctrl = B601Controller(logs_dir=tmp_path)
    try:
        ctrl.start_policy()
        ctrl.execute_nl_command("急停")
        assert not ctrl.get_policy_status()["active"]
        with pytest.raises(RuntimeError):
            ctrl.start_policy()
        assert ctrl.estop_active
    finally:
        ctrl.stop()


@pytest.mark.parametrize("width", [128, 32])
def test_rff_single_step_matches_numpy(width: int) -> None:
    rng = np.random.default_rng(2026)
    model = UltraFastRffPolicy(rng.normal(size=(10, width)), rng.normal(size=width),
                               rng.normal(size=(width + 4, 7)), rng.normal(size=10),
                               rng.uniform(0.1, 2, size=10))
    assert model.backend == ("rust_rff" if width == 128 else "numpy_rff")
    inputs = rng.normal(size=(1024, 10))
    outputs = [model.predict_one(row.tolist()) for row in inputs]
    np.testing.assert_allclose(outputs, model.predict_batch(inputs), atol=1e-11, rtol=1e-11)


def test_exact_pose_cache_keeps_can_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = B601Controller(logs_dir=tmp_path)
    try:
        solver = ctrl._native_feedback or ctrl.kin
        solve = Mock(wraps=solver.compute_state_bundle)
        monkeypatch.setattr(solver, "compute_state_bundle", solve)
        pose = [j.q_actual for j in ctrl.joints]
        ctrl._step_once(time.perf_counter(), 0.005)
        solve.reset_mock()
        count = ctrl.bus.tx_count
        for joint, value in zip(ctrl.joints, pose):
            joint.q_actual = value
        ctrl._step_once(time.perf_counter(), 0.005)
        solve.assert_not_called()
        assert ctrl.bus.tx_count == count + 7
        for joint, value in zip(ctrl.joints, pose):
            joint.q_actual = value
        ctrl.joints[6].q_actual += 0.01
        ctrl._step_once(time.perf_counter(), 0.005)
        solve.assert_called_once_with(pose[:6], pose[6] + 0.01)
        assert ctrl.bus.tx_count == count + 14
    finally:
        ctrl.stop()


@pytest.mark.parametrize("legacy", [False, True])
def test_packed_tracking_all_six_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool,
) -> None:
    if legacy:
        monkeypatch.setattr(rust_bridge, "_tracking_extension", lambda path: None)
    kin = B601Kinematics(load_b601_urdf())
    expert = ClosedLoopVisualServoPolicy(kin)
    model, _ = train_fast_imitation_policy(kin, tmp_path, tmp_path / "model.json")
    assert expert._rust.tracking is not None and model.backend == "rust_rff"
    assert model.binding == expert.binding
    if legacy:
        assert expert.binding == "ctypes"
    q = [0.0, 1.05, 1.35, -0.35, 0.0, 0.0]
    goal = [0.34, -0.10, 0.055]
    phases = set()
    for held in (False, True):
        for tcp in ([0.41, 0, 0.47], [0.34, -0.10, 0.14], goal):
            obs = {"observation.state": q, "observation.tcp_xyz_m": tcp,
                   "observation.object_xyz_m": goal, "observation.place_xyz_m": goal,
                   "observation.grasped": held}
            vector, expected_phase = tracking_input(obs)
            expected, phase, _ = expert._rust.policy_visual_servo_step(q, tcp, goal, goal, held)
            servo, packed_phase = expert.predict(obs)
            predicted, rff_phase = model.predict(obs)
            assert phase == expected_phase == packed_phase == rff_phase
            phases.add(phase)
            np.testing.assert_allclose(servo, expected, atol=1e-12)
            np.testing.assert_allclose(predicted, model.predict_batch(np.array([vector]))[0], atol=1e-12)
    assert len(phases) == 6


def test_tracking_extension_rejects_invalid_sizes() -> None:
    ext = rust_bridge._tracking_extension(rust_bridge._default_lib_path())
    if ext is None:
        pytest.skip("Build the Python feature to exercise PyO3")
    with pytest.raises(ValueError, match="model length"):
        ext.Tracking(bytes(8))
    for size in (0, 135, 137):
        with pytest.raises(ValueError, match="17 native-endian doubles"):
            ext.Tracking().predict(bytes(size))


@pytest.mark.parametrize("fallback", [False, True])
def test_policy_silence_timeout(tmp_path: Path, fallback: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if fallback:
        monkeypatch.setattr(rust_bridge, "_tracking_extension", lambda path: None)
    ctrl = B601Controller(logs_dir=tmp_path)
    try:
        ctrl.start_policy()
        monitor = ctrl._policy_thread
        assert monitor is not None
        monitor.join(timeout=1)
        status = ctrl.get_policy_status()
        assert not status["active"] and status["phase"] == "TIMEOUT"
        assert status["step_count"] == 0
    finally:
        ctrl.stop()


def test_policy_requires_complete_feedback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = B601Controller(logs_dir=tmp_path)
    try:
        exchange = ctrl.bus.exchange_batch

        def drop_one(*args: Any, **kwargs: Any) -> dict[int, CanFrame]:
            replies = exchange(*args, **kwargs)
            replies.pop(3, None)
            return replies

        monkeypatch.setattr(ctrl.bus, "exchange_batch", drop_one)
        ctrl.start_policy()
        for _ in range(2):
            ctrl._step_once(time.perf_counter(), 0.005)
        assert ctrl._policy_divider == 0
        assert ctrl.get_policy_status()["step_count"] == 0
        ctrl._step_once(time.perf_counter(), 0.005)
        assert ctrl.estop_active and not ctrl.get_policy_status()["active"]
    finally:
        ctrl.stop()


def test_late_worker_action_is_discarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust_bridge, "_tracking_extension", lambda path: None)
    ctrl = B601Controller(logs_dir=tmp_path)
    try:
        def superseded(obs: dict[str, Any]) -> tuple[list[float], str]:
            ctrl._policy_feedback_s = time.perf_counter() + 0.001
            return [0.9] * 7, "GRASP"

        monkeypatch.setattr(ctrl._policy, "predict", superseded)
        ctrl.start_policy()
        before = [j.q_des for j in ctrl.joints]
        ctrl._policy_step(ctrl._policy_stop_ev)
        assert [j.q_des for j in ctrl.joints] == before
        assert ctrl.get_policy_status()["feedback_to_command_p50_us"] == 0
    finally:
        ctrl.stop()

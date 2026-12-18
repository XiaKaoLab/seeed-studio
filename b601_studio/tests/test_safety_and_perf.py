# Verify guard limits, profile transitions and control-loop budgets.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Automated Safety Interlock & 200 Hz Performance Regression Tests (enforcing AGENTS.md)."""

from __future__ import annotations

from dataclasses import replace
import math
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.config import B601_RS_JOINTS, PRESET_POSES, SOFT_LIMIT_MARGIN_RAD
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf
from b601_studio.backend.safety import SafetyGuard, SafetyProfile


def test_default_safe_debug_profile_and_full_power_unlock():
    guard = SafetyGuard()
    assert guard.profile == SafetyProfile.SAFE_DEBUG
    assert math.isclose(guard.max_torque_for(B601_RS_JOINTS[0]), 18.0)  # RS-06 50%
    assert math.isclose(guard.max_torque_for(B601_RS_JOINTS[3]), 7.0)   # RS-00 50%
    assert math.isclose(guard.max_torque_for(B601_RS_JOINTS[6]), 3.5)   # Gripper force limit
    assert math.isclose(guard.limits.max_joint_vel, 1.5)

    guard.set_profile(SafetyProfile.FULL_POWER)
    assert math.isclose(guard.max_torque_for(B601_RS_JOINTS[0]), 36.0)
    assert math.isclose(guard.max_torque_for(B601_RS_JOINTS[3]), 14.0)
    assert math.isclose(guard.max_torque_for(B601_RS_JOINTS[6]), 3.5)
    assert math.isclose(guard.limits.max_joint_vel, 4.0)


def test_soft_limit_3deg_inset_and_slew_rate_limiter():
    guard = SafetyGuard(SafetyProfile.SAFE_DEBUG)
    j2 = B601_RS_JOINTS[1]  # hard limits [0.0, 3.14]
    lo, hi = guard.soft_limits(j2)
    assert math.isclose(lo, j2.lower + SOFT_LIMIT_MARGIN_RAD, abs_tol=1e-5)
    assert math.isclose(hi, j2.upper - SOFT_LIMIT_MARGIN_RAD, abs_tol=1e-5)

    # Massive step command in 5 ms (200 Hz) must be slew-rate clamped to 1.5 * 0.005 = 0.0075 rad
    res = guard.filter_mit_command(
        spec=j2,
        q_prev=1.0,
        q_des=3.14,  # exceeds soft upper limit AND step jump
        dq_des=10.0,
        kp=500.0,
        kd=4.0,
        tau_ff=35.0,
        dt=0.005,
    )
    assert res.clamped_limit is True
    assert res.clamped_velocity is True
    assert math.isclose(res.q_cmd, 1.0 + 1.5 * 0.005, abs_tol=1e-6)
    assert math.isclose(res.dq_cmd, 1.5, abs_tol=1e-6)
    assert math.isclose(res.tau_ff, 18.0, abs_tol=1e-6)


def test_thermal_and_single_fault_interlocks():
    guard = SafetyGuard()
    now = 100.0
    guard.mark_active(now)

    # 66 C -> warning only, no trip
    assert guard.evaluate_motor_health(1, 66.0, [], True, now=now + 0.005) is None
    warns = guard.refresh_warnings([(1, 66.0), (2, 35.0)])
    assert len(warns) == 1 and "ID 1" in warns[0]

    # 75.5 C -> mandatory thermal trip
    trip = guard.evaluate_motor_health(1, 75.5, [], True, now=now + 0.010)
    assert trip is not None and "过温" in trip

    # Single-motor fault -> immediate full-arm trip
    guard.mark_active(now + 1.0)
    trip_fault = guard.evaluate_motor_health(3, 35.0, ["stall"], True, now=now + 1.005)
    assert trip_fault is not None and "stall" in trip_fault


def test_can_watchdog_missed_frames_and_timeout():
    guard = SafetyGuard()
    t0 = 200.0
    guard.mark_active(t0)

    # 2 consecutive misses -> still tolerated
    assert guard.evaluate_motor_health(2, 32.0, [], False, now=t0 + 0.005) is None
    assert guard.evaluate_motor_health(2, 32.0, [], False, now=t0 + 0.010) is None
    # 3rd consecutive miss -> watchdog trip
    trip = guard.evaluate_motor_health(2, 32.0, [], False, now=t0 + 0.015)
    assert trip is not None and "看门狗" in trip

    # Timeout > 50 ms silence
    guard.mark_active(t0 + 1.0)
    assert guard.evaluate_motor_health(4, 30.0, [], True, now=t0 + 1.010) is None
    trip_to = guard.evaluate_motor_health(4, 30.0, [], False, now=t0 + 1.065)
    assert trip_to is not None and ("超时" in trip_to or "看门狗" in trip_to)


def test_zeroing_blocked_while_enabled_and_fault_trips_estop(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        # Motor 1 is RUN -> set_zero MUST be blocked
        with pytest.raises(PermissionError):
            ctrl.set_zero(1)

        # Disable motor 1 -> set_zero allowed
        ctrl.disable_joint(1)
        res = ctrl.set_zero(1)
        assert res["ok"] is True

        # Fault injection on single motor MUST immediately trip full-arm E-STOP
        ctrl.enable_all()
        assert ctrl.estop_active is False
        ctrl.inject_fault(2, "overtemperature")
        assert ctrl.estop_active is True
        assert ctrl.mode.value == "IDLE"
    finally:
        ctrl.stop()


def test_200hz_step_compute_and_ik_performance_budget(tmp_path):
    kin = B601Kinematics(load_b601_urdf())
    q = PRESET_POSES["home"]["joints"][:6]

    # Warmup
    kin.compute_state_bundle(q)

    # 1. Single-pass FK + Jacobian + Gravity bundle must be < 1.0 ms
    n_runs = 200
    t0 = time.perf_counter()
    for _ in range(n_runs):
        kin.compute_state_bundle(q)
    avg_bundle_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0
    assert avg_bundle_ms < 1.0, f"compute_state_bundle too slow: {avg_bundle_ms:.3f} ms"

    # 2. Full controller _step_once (bundle + safety + blackbox + 7-motor CAN TX/RX + physics) < 1.5 ms
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        now = time.perf_counter()
        ctrl._step_once(now, 0.005)  # warmup
        t1 = time.perf_counter()
        for k in range(100):
            ctrl._step_once(t1 + k * 0.005, 0.005)
        avg_step_ms = ((time.perf_counter() - t1) / 100.0) * 1000.0
        assert avg_step_ms < 1.5, f"controller _step_once exceeds 1.5 ms budget: {avg_step_ms:.3f} ms"
    finally:
        ctrl.stop()

    # 3. Incremental Cartesian IK drag step (3 cm move) < 3.0 ms and < 1.0 mm error
    fk0 = kin.forward_kinematics(q)
    target = [fk0.tcp_xyz[0] + 0.02, fk0.tcp_xyz[1] + 0.02, fk0.tcp_xyz[2] - 0.015]
    t2 = time.perf_counter()
    ik_res = kin.inverse_kinematics(target, target_rpy=None, q_init=q)
    ik_ms = (time.perf_counter() - t2) * 1000.0
    assert ik_res.success
    assert ik_res.pos_error_m < 0.001
    assert ik_ms < 3.0, f"IK solve exceeded 3.0 ms budget: {ik_ms:.3f} ms"


def test_mit_bounds_follow_profile_and_replaced_joint_spec() -> None:
    guard = SafetyGuard()
    for profile in (SafetyProfile.SAFE_DEBUG, SafetyProfile.FULL_POWER, SafetyProfile.SAFE_DEBUG):
        guard.set_profile(profile)
        for joint in B601_RS_JOINTS:
            for sign in (-1, 1):
                cmd = guard.filter_mit_command(
                    joint, 0.5, sign * 10.0, sign * 10.0, 5000.0, 0.0, sign * 100.0, 0.005
                )
                assert cmd.clamped_limit
                assert cmd.kp == guard.max_kp_for(joint)
                assert cmd.tau_ff == sign * guard.max_torque_for(joint)
                assert cmd.dq_cmd == sign * (2.0 if joint.is_gripper else guard.limits.max_joint_vel)
    joint = B601_RS_JOINTS[0]
    reduced = replace(joint, max_effort=2.0, upper=0.4)
    cmd = guard.filter_mit_command(reduced, 0.35, 1.0, 0.0, 20.0, 0.5, 18.0, 0.005)
    assert cmd.tau_ff == 1.0
    assert cmd.q_cmd == pytest.approx(0.4 - SOFT_LIMIT_MARGIN_RAD)

# Virtual motor disturbances, impedance and protective reflex regression tests.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Tests for Cartesian Impedance Control, Table Z-Fence, and External Collision Reflex."""

from __future__ import annotations

import itertools
import math
from unittest.mock import patch

import pytest
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.controller import B601Controller, ControlMode
from b601_studio.backend.bus.virtual_bus import VirtualMotor, VirtualRobstrideBus
from b601_studio.backend.config import (
    GRIPPER_MOTOR_MAX_RAD, SIM_MAX_PENETRATION_RAD, SIM_STOP_STIFFNESS_NM_RAD,
)
from b601_studio.backend.protocol.robstride import MotorMode


def test_table_z_fence_clamps_ik_and_generates_upward_wall_force(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.set_safety_guards(z_fence_enabled=True, table_z_min_mm=60.0)
        # IK target below 60 mm must be clamped to 60 mm
        ctrl.set_cartesian_target([0.40, 0.0, 0.01])
        assert math.isclose(ctrl.ik_target_xyz[2], 0.06, abs_tol=1e-4)

        # Virtual wall force is 0 above fence and strictly positive below fence
        assert ctrl.safety.compute_z_fence_force_n(0.10, 0.0) == 0.0
        f_up = ctrl.safety.compute_z_fence_force_n(0.03, -0.1)
        assert f_up > 25.0
        assert ctrl.safety.z_fence_active is True
    finally:
        ctrl.stop()


def test_cartesian_impedance_yields_under_wrench_and_springs_back(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.set_mode("IMPEDANCE")
        ctrl.set_impedance_options(stiffness_n_m=[180.0, 180.0, 180.0], damping_ns_m=[18.0, 18.0, 18.0])
        z0 = ctrl.imp_target_xyz[2]

        # Apply downward 20 N virtual wrench for 0.25 s and step 50 ticks @ 200 Hz
        t = time.perf_counter()
        ctrl._virtual_tcp_wrench_n = [0.0, 0.0, -20.0]
        ctrl._virtual_wrench_until = t + 0.25
        for k in range(50):
            ctrl._step_once(t + k * 0.005, 0.005)
        z_deflected = ctrl._tcp_xyz[2]
        assert z_deflected < z0 - 0.008, f"Arm did not yield compliantly under -20N: z0={z0}, z={z_deflected}"

        # Release wrench and step 160 ticks (0.8 s) -> spring should pull TCP back up toward z0
        for k in range(50, 210):
            ctrl._step_once(t + k * 0.005, 0.005)
        z_recovered = ctrl._tcp_xyz[2]
        assert z_recovered > z_deflected + 0.005, f"Arm did not spring back: deflected={z_deflected}, rec={z_recovered}"
    finally:
        ctrl.stop()


def test_collision_observer_triggers_compliant_gravity_reflex_and_blackbox(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.set_safety_guards(
            collision_guard_enabled=True,
            collision_sensitivity=1.4,
            collision_reflex="GRAVITY_COMP",
        )
        ctrl.set_mode("MIT_JOINT")
        t = time.perf_counter()

        # Inject strong external impact torque directly on J2 while holding pose
        ctrl.bus.set_external_torque(2, -14.0)
        triggered = False
        for k in range(120):
            ctrl._step_once(t + k * 0.005, 0.005)
            if ctrl.mode == ControlMode.GRAVITY_COMP:
                triggered = True
                break
        ctrl.bus.set_external_torque(2, 0.0)

        assert triggered, "Collision observer failed to trigger compliant GRAVITY_COMP reflex"
        assert ctrl.logger.flush(timeout_s=2.0)
        assert len(ctrl.logger.list_blackbox_files()) >= 1
    finally:
        ctrl.stop()


def test_impedance_200hz_step_stays_under_1_5ms(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.set_mode("IMPEDANCE")
        now = time.perf_counter()
        ctrl._step_once(now, 0.005)
        t0 = time.perf_counter()
        for k in range(100):
            ctrl._step_once(t0 + k * 0.005, 0.005)
        avg_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
        assert avg_ms < 1.5, f"IMPEDANCE 200 Hz step exceeded 1.5 ms budget: {avg_ms:.3f} ms"
    finally:
        ctrl.stop()


def test_repeated_nudge_replaces_expiry_and_preserves_wrench(tmp_path: Path) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        bus = ctrl.bus
        bus.set_external_torque(1, 2.0)
        with patch("b601_studio.backend.bus.virtual_bus.time.perf_counter",
                   side_effect=[10.0, 10.1, 10.3, 10.6]):
            ctrl.virtual_nudge(1, 4.0, 0.2)
            ctrl.virtual_nudge(1, -6.0, 0.5)
            bus.step_physics(0.005, [0.0] * 6)
            assert bus.motors[1].nudge_nm == -6.0
            assert bus.motors[1].velocity < 0.0
            bus.step_physics(0.005, [0.0] * 6)
            assert bus.motors[1].nudge_nm == 0.0
            assert bus.motors[1].external_torque == 2.0
    finally:
        ctrl.stop()


@pytest.mark.parametrize("sign", [-1, 1])
def test_virtual_motor_saturation_and_hard_stop(sign: int) -> None:
    from b601_studio.backend.bus import VirtualRobstrideBus
    from b601_studio.backend.protocol.robstride import MotorMode, MODEL_LIMITS

    bus = VirtualRobstrideBus()
    m = bus.motors[1]
    m.mode = MotorMode.RUN
    m.target_pos = sign * 100.0
    m.position = m.spec.upper + 0.1 if sign > 0 else m.spec.lower - 0.1
    m.velocity = sign * 100.0
    bus.step_physics(0.005, [0.0] * 6)
    assert m.spec.lower - 0.03 <= m.position <= m.spec.upper + 0.03
    assert abs(m.velocity) <= MODEL_LIMITS[m.model].velocity
    assert m.torque == sign * min(m.spec.max_effort, MODEL_LIMITS[m.model].torque)
    assert m.params[0x3016] == m.position
    assert m.params[0x3017] == m.velocity


def test_force_estimate_tracks_pose_and_fresh_residuals() -> None:
    import numpy as np
    from b601_studio.backend.controller import _FeedbackKinematics
    from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf

    kin = B601Kinematics(load_b601_urdf())
    observer = _FeedbackKinematics(kin)
    rng = np.random.default_rng(601)
    for pose in [np.zeros(6), *rng.uniform(kin.lower, kin.upper, (32, 6))]:
        for grip in (0.0, 1.0):
            j = observer.evaluate(pose.tolist(), grip).jacobian[:3]
            for residual in (np.zeros(6), rng.uniform(-60, 60, 6), rng.uniform(-60, 60, 6)):
                expected = np.linalg.solve(j @ j.T + 0.012 * np.eye(3), j @ residual)
                np.testing.assert_allclose(observer.estimate_force_n(residual), expected,
                                           atol=1e-10, rtol=1e-12)


def test_velocity_projection_requires_exact_pose_and_speed() -> None:
    import numpy as np
    from b601_studio.backend.controller import _FeedbackKinematics
    from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf

    kin = B601Kinematics(load_b601_urdf())
    feedback = _FeedbackKinematics(kin)
    pose = [0.0] * 6
    speed = (0.1, 0.2, -0.3, 0.4, 0.1, 0.0)
    for angle, grip in [(0.0, 0.0), (0.5, 0.0), (0.5, 0.8)]:
        pose[0] = angle
        feedback.evaluate(pose, grip)
        j = kin.compute_state_bundle(pose, grip).jacobian[:3]
        for rates in (speed, (0.0,) * 6, speed):
            dq, tcp = feedback.velocities(rates)
            np.testing.assert_array_equal(dq, rates)
            np.testing.assert_array_equal(tcp, j @ np.asarray(rates))
            assert not tcp.flags.writeable and not dq.flags.writeable
            assert feedback.velocities(rates)[1] is tcp


def _upper_rad(motor: VirtualMotor) -> float:
    return GRIPPER_MOTOR_MAX_RAD if motor.spec.is_gripper else motor.spec.upper


def _mechanical_energy_j(motor: VirtualMotor) -> float:
    depth = max(0.0, motor.spec.lower - motor.position, motor.position - _upper_rad(motor))
    return 0.5 * (motor.spec.rotor_inertia * motor.velocity**2 + SIM_STOP_STIFFNESS_NM_RAD * depth**2)


@pytest.mark.parametrize("dt_s", [0.001, 0.005, 0.01, 0.02, 0.04])
def test_stop_energy_never_exceeds_initial_energy_plus_work(dt_s: float) -> None:
    bus = VirtualRobstrideBus()
    bus.gravity_enabled = False
    motors = list(bus.motors.values())
    for motor in motors:
        motor.mode = MotorMode.RESET

    def advance() -> None:
        before = [(_mechanical_energy_j(m), m.position) for m in motors]
        bus.step_physics(dt_s, [0.0] * 6)
        for m, (initial_j, q_rad) in zip(motors, before, strict=True):
            work_j = m.external_torque * (m.position - q_rad)
            assert _mechanical_energy_j(m) <= initial_j + work_j + 1e-12, (m.device_id, q_rad)
            assert m.spec.lower - SIM_MAX_PENETRATION_RAD <= m.position
            assert m.position <= _upper_rad(m) + SIM_MAX_PENETRATION_RAD

    offsets = (-0.03, -0.01, -0.001, 0.0, 0.0001, 0.001, 0.005, 0.015, 0.029)
    speeds = (-15.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 15.0)
    for sign, offset, speed in itertools.product((-1, 1), offsets, speeds):
        for m in motors:
            stop = _upper_rad(m) if sign > 0 else m.spec.lower
            m.position = stop + sign * offset
            m.velocity = sign * speed
        advance()

    for sign, torque in itertools.product((-1, 1), (0.25, 2.0, 8.0, 15.0)):
        for m in motors:
            stop = _upper_rad(m) if sign > 0 else m.spec.lower
            m.position = stop - sign * 0.01
            m.velocity = 0.0
        for load in (sign * torque, 0.0):
            for m in motors:
                bus.set_external_torque(m.device_id, load)
            for _ in range(30):
                advance()


def test_releasing_stop_does_not_pull_motor_back() -> None:
    from b601_studio.backend.bus.virtual_bus import _stop_velocity_rad_s

    # A partially compressed stop may push out but must never resist separation.
    velocity = _stop_velocity_rad_s(0.01, -1.0, 0.012, 0.001)
    assert velocity < -1.0
    # The first crossing already dissipates energy.
    assert 0.0 < _stop_velocity_rad_s(-0.001, 2.0, 0.012, 0.001) < 2.0

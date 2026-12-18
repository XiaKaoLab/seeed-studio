# Validate the Rust coupled virtual arm against Python RNEA and mechanical identities.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from b601_studio.backend.config import ARM_JOINTS, GRIPPER_FINGER_MAX_M
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf
from b601_studio.backend.kinematics.rnea import B601RNEA
from b601_studio.backend.native_feedback import NativeFeedback


@pytest.fixture(scope="module")
def model() -> Any:
    feedback = NativeFeedback.create(B601Kinematics(load_b601_urdf()))
    kernel = feedback.multibody(B601RNEA()) if feedback else None
    if kernel is None:
        pytest.skip("Build the Rust core with --features python for multibody simulation")
    return kernel


def test_mass_bias_and_forward_inverse_roundtrip(model: Any) -> None:
    kin = B601Kinematics(load_b601_urdf())
    inverse = B601RNEA()
    rotor = np.array([j.rotor_inertia for j in ARM_JOINTS])
    rng = np.random.default_rng(601)
    for i in range(36):
        q = rng.uniform(kin.lower, kin.upper)
        v, a = rng.uniform(-2, 2, 6), rng.uniform(-5, 5, 6)
        grip = (i % 3) / 2
        gravity = 9.81 if i % 2 else 0.0
        args = (q.tolist(), v.tolist(), grip * GRIPPER_FINGER_MAX_M, gravity)
        m, b = model.terms(*args)
        np.testing.assert_array_equal(m, np.transpose(m))
        np.linalg.cholesky(m)
        tau = np.array(inverse.inverse_dynamics(q, v, a, (0., 0., -gravity), grip)) + rotor * a
        np.testing.assert_allclose(m @ a + b, tau, atol=1e-11, rtol=0)
        np.testing.assert_allclose(model.acceleration(*args, tau.tolist()), a, atol=1e-10, rtol=0)


def test_coriolis_power_and_gravity(model: Any) -> None:
    kin = B601Kinematics(load_b601_urdf())
    q = kin.q_mid
    v = np.array([0.7, -0.9, 0.6, 0.2, 0.45, -0.3])
    eps = 1e-6
    for grip in (0., 1.):
        travel = grip * GRIPPER_FINGER_MAX_M
        _, g = model.terms(q.tolist(), [0.] * 6, travel, 9.81)
        np.testing.assert_allclose(g, kin.gravity_torques(q, grip), atol=1e-12, rtol=0)
        _, bias = model.terms(q.tolist(), v.tolist(), travel, 0.)
        plus, minus = [np.array(model.terms((q + sign * eps * v).tolist(), v.tolist(), travel, 0.)[0])
                       for sign in (1, -1)]
        # Power identity v^T C v = v^T Mdot v / 2 for an unforced rigid arm.
        assert v @ bias == pytest.approx(v @ (plus - minus) @ v / (4 * eps), abs=1e-9)


def test_joint_two_impulse_couples_other_axes(model: Any) -> None:
    q = B601Kinematics(load_b601_urdf()).q_mid.tolist()
    v = [0.] * 6
    tau = [0., 1., 0., 0., 0., 0.]
    a = model.acceleration(q, v, 0.025, 0., tau)
    assert abs(a[2]) > 0.1 and abs(a[3]) > 0.1
    commands = [(0., 0., 0., 0., 0., 0., t) for t in tau]
    _, speeds, motor = model.step(q, v, 0.025, 0., commands, 0.00001)
    np.testing.assert_allclose(np.array(speeds) / 0.00001, a, atol=0.001)
    assert list(motor) == v


def test_multibody_toggle_and_motor_safety(tmp_path: Path, model: Any) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        assert not ctrl.telemetry()["gravity"]["coupled"]
        assert ctrl.set_gravity_options(coupled=True)["coupled"]
        assert ctrl.telemetry()["gravity"]["coupled"]
        ctrl.virtual_nudge(2, 1.0)
        tx = ctrl.bus.tx_count
        ctrl._step_once(time.perf_counter(), 0.005)
        assert ctrl.bus.tx_count == tx + 7
        assert all(abs(ctrl.bus.motors[j.can_id].torque) <= j.max_effort for j in ARM_JOINTS)
        for direction in (-1, -2):
            with pytest.raises(RuntimeError):
                ctrl.update_joint_calibration(2, direction=direction)
        ctrl.disable_all()
        ctrl.bus.step_physics(0.005, [0.] * 6)
        assert all(m.torque == 0.0 for m in ctrl.bus.motors.values())
        ctrl.switch_bus("virtual")
        assert not ctrl.telemetry()["gravity"]["coupled"]
        ctrl._multibody = None
        with pytest.raises(RuntimeError):
            ctrl.set_gravity_options(coupled=True, feedforward=False)
        assert ctrl.gravity_feedforward
    finally:
        ctrl.stop()


def test_coupled_stop_and_friction_dissipate_energy(model: Any) -> None:
    q = B601Kinematics(load_b601_urdf()).q_mid.tolist()
    q[4] = ARM_JOINTS[4].lower - 0.029
    v = [0., 0., 0., 0., -15., 0.]
    m, _ = model.terms(q, v, 0.025, 0.)
    initial = 0.5 * np.array(v) @ m @ v + 225 * 0.029**2
    q, v, _ = model.step(q, v, 0.025, 0., [[0.] * 7] * 6, 0.04)
    m, _ = model.terms(q, v, 0.025, 0.)
    final = 0.5 * np.array(v) @ m @ v + 225 * sum(
        max(j.lower - x, x - j.upper, 0.)**2 for x, j in zip(q, ARM_JOINTS)
    )
    assert final < initial


# Regression checks for the free cube and coupled virtual arm.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from b601_studio.backend.contact_scene import ContactScene
from b601_studio.backend.controller import B601Controller

pytest.importorskip("mujoco")


def test_free_cube_falls_and_settles() -> None:
    scene = ContactScene(0.08, 0.9)
    scene.reset([0.3, 0.0, 0.17])
    tcp = np.eye(4)
    for _ in range(20):
        scene.step(tcp, 1., 0.005)
    assert scene.data.qpos[2] == pytest.approx(0.17 - 9.81 * 0.1**2 / 2, abs=0.001)
    for _ in range(80):
        scene.step(tcp, 1., 0.005)
    assert scene.on_table and not scene.grasped
    assert scene.data.qpos[2] == pytest.approx(scene.REST_Z_M, abs=0.001)


@pytest.mark.parametrize("mu", [0.9, 0.01])
def test_friction_sensitive_transfer(tmp_path: Path, mu: float) -> None:
    arm = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        if arm._multibody is None:
            pytest.skip("native multibody extension required")
        arm.set_gravity_options(coupled=True)
        arm.set_contact_scene(True, 0.08, mu)
        arm._step_once(time.perf_counter(), 0.005)
        scene = arm._contact
        assert scene is not None
        arm.execute_pbvs_pick_place()
        with pytest.raises(RuntimeError):
            arm.set_contact_scene(False, 0.08, mu)
        start = arm._active_motion.start_time
        vertical_n = []
        for tick in range(1900):
            arm._step_once(start + tick * 0.005, 0.005)
            assert not arm.estop_active
            if arm._pbvs_grasped:
                vertical_n.append(scene.wrench[2])
        assert scene.on_table and not arm._pbvs_grasped
        if mu > 0.5:
            assert len(vertical_n) > 500
            assert np.median(vertical_n) == pytest.approx(-0.08 * 9.81, abs=0.08)
            assert scene.peak_z_m > 0.09
            expected = [0.24, 0.18]
        else:
            assert not vertical_n
            assert scene.peak_z_m < 0.057
            expected = [0.34, -0.1]
        assert np.linalg.norm(scene.data.qpos[:2] - expected) < 0.012
        arm.set_contact_scene(False, 0.08, mu)
        assert arm._contact is None
    finally:
        arm.stop()


def test_native_contact_matches_reference() -> None:
    fast = ContactScene(0.08, 0.9)
    if fast._kernel is None:
        pytest.skip("optional native contact kernel unavailable")
    reference = ContactScene(0.08, 0.9)
    reference._kernel = None
    tcp = np.eye(4)
    tcp[:3, 3] = [0.34, -0.1, 0.055]
    lifted = False
    for i in range(320):
        tcp[2, 3] = 0.055 + min(max(i - 100, 0), 100) * 0.0004
        gap = 0.28 if 20 <= i < 220 else 0.96
        dt_s = (0.0045, 0.005, 0.0055)[i % 3]
        for scene in (fast, reference):
            scene.step(tcp, gap, dt_s)
        lifted |= fast.grasped
        for a, b in ((fast.data.qpos, reference.data.qpos),
                     (fast.data.qvel, reference.data.qvel),
                     (fast.normal_n, reference.normal_n),
                     (fast.wrench, reference.wrench)):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)
        assert (fast.grasped, fast.on_table) == (reference.grasped, reference.on_table)
    assert lifted and fast.on_table and not fast.grasped

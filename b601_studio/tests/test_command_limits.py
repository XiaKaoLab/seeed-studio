# Verify both software profiles against saturated seven-axis MIT requests.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import pytest

from b601_studio.backend.config import B601_RS_JOINTS
from b601_studio.backend.safety import SafetyGuard, SafetyProfile


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("profile,speed,kp_scale,torques", [
    (SafetyProfile.SAFE_DEBUG, 1.5, .6, (18., 18., 18., 7., 7., 7., 3.5)),
    (SafetyProfile.FULL_POWER, 4., 1., (36., 36., 36., 14., 14., 14., 3.5)),
])
def test_command_limits(profile: SafetyProfile, speed: float, kp_scale: float,
                        torques: tuple[float, ...], sign: int) -> None:
    guard = SafetyGuard()
    assert guard.profile == SafetyProfile.SAFE_DEBUG
    guard.set_profile(profile)
    for axis, torque in zip(B601_RS_JOINTS, torques, strict=True):
        lo, hi = guard.soft_limits(axis)
        mid = (lo + hi) / 2
        dt = .005
        cmd = guard.filter_mit_command(axis, mid, sign*100., sign*100.,
                                       1000., 10., sign*100., dt)
        assert cmd.tau_ff == pytest.approx(sign * torque), axis.name
        assert cmd.kp == pytest.approx((180 if axis.can_id <= 3 else 60) * kp_scale)
        if not axis.is_gripper:
            assert cmd.dq_cmd == pytest.approx(sign * speed)
            assert cmd.q_cmd - mid == pytest.approx(sign * speed * dt)

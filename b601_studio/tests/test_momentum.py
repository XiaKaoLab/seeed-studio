# Verify momentum sign, multibody cancellation, timing and stream isolation.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import math

import numpy as np
import pytest

from b601_studio.backend.kinematics.rnea import B601RNEA
from b601_studio.backend.momentum import MomentumObserver
from b601_studio.backend.momentum_replay import experiment


def test_signed_coupled_trajectory() -> None:
    result = experiment()
    np.testing.assert_allclose(result["plateau_nm"],result["load_nm"],atol=2e-6)
    assert result["t90_ms"] == [40]*6
    assert result["baseline_peak_nm"] < 2e-6
    assert result["recovery_peak_nm"] < 2e-6


@pytest.mark.parametrize("native",[True,False])
def test_gmo_constant_torque_and_irregular_intervals(native: bool) -> None:
    q = [.1,-.3,.4,.5,-.2,.1]
    zero = [0.]*6
    gravity = B601RNEA().inverse_dynamics(q,zero,zero)
    observer = MomentumObserver(native=native,axes=(6,2))
    motor = [gravity[5]-.12,gravity[1]+.2]
    assert observer.update(0,q,zero,motor) is None
    for stamp in [6000,15000,22000,33000]:
        r = observer.update(stamp,q,zero,motor)
        assert r is not None
        np.testing.assert_allclose(r,np.array([.12,-.2])*(1-math.exp(-60*stamp*1e-6)),atol=1e-11)
        r[:] = 0
    observer.reset()
    assert observer.update(0,q,zero,motor) is None


def test_gmo_invalid_data_resets_history() -> None:
    zero = [0.]*6
    observer = MomentumObserver(axes=(6,))
    for stamp, torque in [(10000,[0.]),(9999,[0.]),(25000,[0.]),(15000,[math.nan]),(15000,zero)]:
        assert observer.update(10000,zero,zero,[0.]) is None
        with pytest.raises(ValueError):
            observer.update(stamp,zero,zero,torque)
    for axes in [(7,),(),(6,6)]:
        with pytest.raises(ValueError):
            MomentumObserver(axes=axes)


def test_native_and_inverse_dynamics_agree() -> None:
    fast = MomentumObserver(grip=.8)
    slow = MomentumObserver(grip=.8,native=False)
    rng = np.random.default_rng(601)
    for i in range(8):
        args = (i*5000,rng.uniform(-1,1,6),rng.uniform(-.4,.4,6),rng.uniform(-1,1,6))
        left,right = fast.update(*args),slow.update(*args)
        if i:
            np.testing.assert_allclose(left,right,atol=1e-8)

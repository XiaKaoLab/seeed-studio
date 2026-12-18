# Offline covariance, causality and independent baseline regressions.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import numpy as np
import pytest

from b601_studio.backend.coupled_filter import ArmFilter


def test_coupling() -> None:
    model = ArmFilter()
    corr = model.correlation()
    np.testing.assert_allclose(corr.diagonal(), 1.)
    assert np.linalg.eigvalsh(corr).min() > 0
    assert np.max(abs(corr-np.eye(6))) > .01
    model.kernel = None
    np.testing.assert_allclose(corr, model.correlation(), atol=1e-6)
    for coupled in (True, False):
        f = ArmFilter(coupled)
        for tick in range(10000, 210000, 10000):
            x, sd = f.update(tick, [(tick-7000+i*1000, i, .01*i) for i in range(1, 7)])
            assert np.all(sd > 0)
            np.linalg.cholesky(f.p)
        np.testing.assert_allclose(x[:6], np.arange(1, 7)*.01, atol=1e-6)
        assert bool(np.max(abs(np.triu(f.p[12:, 12:], 1))) > 1e-8) == coupled


def test_invalid_snapshot_is_atomic() -> None:
    f = ArmFilter(False)
    events = [(10000, i, 0.) for i in range(1, 7)]
    with pytest.raises(ValueError):
        f.update(10000, events[:-1])
    x, sd = f.update(10000, events)
    for bad in [events, [(20001, 1, 0.)], [(15000, 7, 0.)], [(15000, 1, np.nan)]]:
        with pytest.raises(ValueError):
            f.update(20000, bad)
    with pytest.raises(ValueError):
        f.update(25000, [])
    assert f.us == 10000
    np.testing.assert_array_equal(f.x, x)
    _, predicted = f.update(20000, [])
    assert np.all(predicted[:6] > sd[:6])


def test_native_parity() -> None:
    from b601_studio.backend.coupled_filter import native_filter
    ref = ArmFilter()
    try:
        model = native_filter()
    except RuntimeError:
        pytest.skip("optional native filter not built")
    for tick in range(10000, 1010000, 10000):
        events = [(tick-9000+i*1300, i, .2*np.sin(tick*1e-5+i)) for i in range(1, 7)]
        for f in (model, ref):
            with pytest.raises(ValueError):
                f.update(tick, events+[events[-1]])
        np.testing.assert_allclose(model.update(tick, events), ref.update(tick, events), atol=1e-10)
        np.testing.assert_allclose(model.p, ref.p, atol=1e-10)
        assert list(model.last) == ref.last
    np.testing.assert_allclose(model.update(tick+1000, []), ref.update(tick+1000, []), atol=1e-10)
    with pytest.raises(ValueError):
        model.update(tick+15000, [])

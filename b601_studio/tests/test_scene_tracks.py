# Deterministic D415 tracking checks in camera coordinates.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from typing import Any
from b601_studio.backend.scene_tracks import SceneTracks


def obj(x: float) -> dict[str, Any]:
    return dict(name="apple", xyz=[x, 10, 500])


def test_irregular_velocity_and_order() -> None:
    tracks = SceneTracks()
    tracks.update(0, [obj(0), obj(120)])
    for t in (.025, .077, .12, .185):
        a, b = obj(200*t), obj(120-100*t)
        tracks.update(t, [b,a])
        assert (a['track_id'], b['track_id']) == (1,2)
    assert a['velocity_mm_s'] == [200,0,0]
    assert a['forecast_mm'] == [57,10,500]
    assert b['velocity_mm_s'] == [-100,0,0]


def test_hold_and_expire() -> None:
    tracks = SceneTracks()
    tracks.update(0, [obj(2)])
    missing = tracks.update(.1, [dict(name="apple",xyz=None)])
    assert missing == [dict(track_id=1,name="apple",missing_ms=100)]
    a = obj(4)
    tracks.update(.25,[a])
    assert a['track_id']==1 and a['forecast_mm'] is None
    assert tracks.update(.61,[]) == []
    b = obj(4)
    tracks.update(.70,[b])
    assert b['track_id']==2


def test_jitter_and_teleport() -> None:
    tracks = SceneTracks()
    for i in range(30):
        a = obj(50+i%2)
        tracks.update(i/30,[a])
    assert a['velocity_mm_s']==[0,0,0]
    b = obj(400)
    tracks.update(1,[b])
    assert b['track_id']==2 and b['velocity_mm_s'] is None



def test_prediction_scored_only_after_deadline_and_reset() -> None:
    tracks = SceneTracks()
    for i in range(90):
        a = obj(6*i)
        tracks.update(i/30, [a])
        if i < 5:
            assert a['error_samples'] == 0
    assert a['error_samples'] == 60 and a['error_p90_mm'] == 0
    b = obj(564)
    tracks.update(94/30, [b])
    assert b['track_id'] == a['track_id']
    assert b['forecast_mm'] is None and b['error_samples'] == 0


def test_reversal_and_irregular_scoring() -> None:
    tracks = SceneTracks()
    for i in range(9):
        a = obj(10*min(i,12-i))
        tracks.update(i/30, [a])
    assert a['velocity_mm_s'] == [-300.,0.,0.]
    assert a['forecast_mm'] == [10,10,500]
    assert a['error_samples'] > 0


def test_ellipsoid_coverage_and_gap() -> None:
    tracks = SceneTracks()
    for i in range(90):
        a = obj(5*i)
        tracks.update(i/30, [a])
    k = a['kalman']
    assert k['hits'] == k['total'] == 60
    assert k['center_mm'] == [460,10,500]
    assert 0 < k['radii_mm'][0] < k['radii_mm'][2]
    b = obj(460)
    tracks.update(92/30,[b])
    assert 'kalman' not in b and b['error_samples']==0


def test_motion_covariance_and_gate() -> None:
    from b601_studio.backend.motion_filter import MotionFilter
    model = MotionFilter([0,0,500])
    for i in range(100):
        model.update(.03 if i%2 else .04, [0,0,500])
    estimate = model.forecast(.1)
    assert estimate.contains([0,0,500])
    assert not estimate.contains([100,0,500])
    assert all(a.variance*a.speed_variance > a.cross**2 for a in model.axes)
    model.update(.03, [20,0,500])
    assert model.forecast(.1).radii[0] > estimate.radii[0]


def test_imm_mixing_and_causal_scale() -> None:
    import numpy as np
    from b601_studio.backend.imm import InteractingFilter
    model = InteractingFilter([0,0,500])
    for i in range(60):
        model.update(.033,[i*i*.5,0,500])
        assert np.allclose(model.weights.sum(axis=1), 1)
        assert np.linalg.eigvalsh(model.p).min() >= -1e-8
    assert model.weights[0,1] > model.weights[1,1]
    f = model.forecast(.1)
    for _ in range(19):
        model.score(f,f.center)
    assert model.forecast(.1).scale == 1.
    model.score(f,f.center)
    assert model.forecast(.1).scale == .5
    assert f.scale == 1.


def test_native_imm_matches_reference() -> None:
    import numpy as np
    import pytest
    from b601_studio.backend.imm import InteractingFilter, _NATIVE
    if _NATIVE is None:
        pytest.skip("Build b601_imm.dll for native parity coverage")
    native = InteractingFilter([0,0,500])
    ref = InteractingFilter([0,0,500])
    ref._lib = None
    rng = np.random.default_rng(601)
    for i in range(600):
        dt = float(rng.uniform(.015,.07))
        point = [float(80*np.sin(i*.15)), float(i%50), 500.+float(rng.normal())]
        for model in (native,ref):
            model.update(dt,point)
        a,b = native.forecast(.1),ref.forecast(.1)
        for left,right in ((native.weights,ref.weights),(native.x,ref.x),(native.p,ref.p),
                           (a.center,b.center),(a.radii,b.radii)):
            np.testing.assert_allclose(left,right,atol=1e-7,rtol=1e-9)
        native.score(a,point)
        ref.score(b,point)

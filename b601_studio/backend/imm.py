# D415 axis-wise interacting CV/CA filters and causal forecast calibration.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import ctypes as ct
from pathlib import Path
from collections import deque
from math import ceil, dist, exp
import numpy as np
from .motion_filter import Forecast, MEASUREMENT_STD_MM, CHI2_3_P95

NOISE = np.square(MEASUREMENT_STD_MM)
ACCEL_SD = 180.
JERK_SD = 4500.


def _load_imm() -> ct.CDLL | None:
    try:
        lib = ct.CDLL(str(Path(__file__).resolve().parents[1]/"rust_core/target/release/b601_imm.dll"))
        lib.imm_update_v1.argtypes = [ct.c_void_p]*4+[ct.c_double]*4
        lib.imm_forecast_v1.argtypes = [ct.c_void_p]*4+[ct.c_double]*2+[ct.c_void_p]
        lib.imm_update_v1.restype = lib.imm_forecast_v1.restype = None
        return lib
    except (OSError, AttributeError):
        return None


_NATIVE = _load_imm()
_PARAMS = (ct.c_double*6)(*NOISE, ACCEL_SD, JERK_SD, CHI2_3_P95)


class InteractingFilter:
    """Two modes per axis, each sharing a position/velocity/acceleration state."""

    def __init__(self, xyz: list[float]) -> None:
        self.x = np.zeros((3,2,3))
        self.x[:,:,0] = np.asarray(xyz)[:,None]
        self.p = np.tile(np.diag([1.,400.**2,1500.**2]), (3,2,1,1))
        self.p[:,:,0,0] = NOISE[:,None]
        self.weights = np.tile([.9,.1], (3,1))
        self.scores: deque[float] = deque(maxlen=60)
        self.scale = 1.
        self._lib = _NATIVE
        # Pin the three fixed-shape float64 buffers for this filter's lifetime.
        self._args = tuple(buf.ctypes.data_as(ct.c_void_p) for buf in (self.x,self.p,self.weights))
        self._output = (ct.c_double*6)()

    @property
    def native(self) -> bool:
        return self._lib is not None

    def update(self, dt: float, xyz: list[float]) -> None:
        if self._lib is not None:
            self._lib.imm_update_v1(*self._args, _PARAMS, dt, *xyz)
            return
        # Continuous-time switching rates, independent of camera cadence.
        switch = 1-exp(-3*dt)
        transition = np.array([[1-.2*switch,.2*switch],[.8*switch,1-.8*switch]])
        joint = self.weights[:,:,None]*transition
        prior = joint.sum(axis=1)
        mix = joint/prior[:,None,:]
        mean = mix.transpose(0,2,1) @ self.x
        delta = self.x[:,:,None,:]-mean[:,None,:,:]
        cov = (mix[...,None,None]*(self.p[:,:,None]+delta[...,None]*delta[...,None,:])).sum(axis=1)

        h = dt*dt/2
        f = np.array([[[1,dt,0],[0,1,0],[0,0,0]],[[1,dt,h],[0,1,dt],[0,0,1]]])
        g = np.array([[h,dt,0],[dt*h/3,h,dt]])*np.array([[ACCEL_SD],[JERK_SD]])
        pred = (f @ mean[...,None])[...,0]
        p = f @ cov @ f.transpose(0,2,1) + g[...,None]*g[:,None,:]
        innovation = np.asarray(xyz)[:,None]-pred[:,:,0]
        s = p[:,:,0,0]+NOISE[:,None]
        log_w = np.log(prior)-.5*(np.log(s)+innovation**2/s)
        w = np.exp(log_w-log_w.max(axis=1,keepdims=True))
        self.weights = w/w.sum(axis=1,keepdims=True)
        gain = p[:,:,:,0]/s[...,None]
        self.x = pred+gain*innovation[...,None]
        self.p = p-gain[...,None]*p[:,:,0:1,:]

    def forecast(self, dt: float) -> Forecast:
        # Only past, matured forecasts may influence this prediction.
        n = len(self.scores)
        self.scale = (min(3.,max(.5,sorted(self.scores)[ceil(.95*n)-1])) if n>=20 else 1.)
        if self._lib is not None:
            self._lib.imm_forecast_v1(*self._args, _PARAMS, dt, self.scale, self._output)
            return Forecast(self._output[:3], self._output[3:], self.scale)
        h = dt*dt/2
        f = np.array([[1.,dt,0.],[1.,dt,h]])
        positions = (self.x*f).sum(axis=2)
        center = (positions*self.weights).sum(axis=1)
        variances = (f[:,None,:] @ self.p @ f[:,:,None])[...,0,0]
        variances += [(h*ACCEL_SD)**2,(dt*h*JERK_SD/3)**2]
        variance = NOISE + (self.weights*(variances+(positions-center[:,None])**2)).sum(axis=1)
        return Forecast(center.tolist(), (np.sqrt(CHI2_3_P95*variance)*self.scale).tolist(), self.scale)

    def score(self, forecast: Forecast, observed: list[float]) -> None:
        scale = forecast.scale
        self.scores.append(dist([0.]*3, [(a-b)*scale/r for a,b,r in
                                         zip(observed,forecast.center,forecast.radii)]))


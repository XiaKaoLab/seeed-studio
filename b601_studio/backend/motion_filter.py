# Independent position/velocity Kalman blocks for D415 observation forecasts.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

# Nominal Gaussian model, not a calibrated guarantee of physical accuracy.
CHI2_3_P95 = 7.814728
MEASUREMENT_STD_MM = (.65, .65, 1.)
VELOCITY_STD_MM_S = 400.
ACCEL_STD_MM_S2 = 180.


@dataclass
class Axis:
    position: float
    variance: float
    velocity: float = 0.
    cross: float = 0.
    speed_variance: float = VELOCITY_STD_MM_S**2
    accel: float = ACCEL_STD_MM_S2

    def propagate(self, dt: float) -> tuple[float, float, float]:
        # F P F^T + G Q G^T, G = (dt^2/2, dt).
        q = (self.accel*dt)**2
        return (self.variance+2*dt*self.cross+dt*dt*(self.speed_variance+.25*q),
                self.cross+dt*(self.speed_variance+.5*q), self.speed_variance+q)

    def update(self, dt: float, measured: float, noise: float) -> None:
        prior = self.position+dt*self.velocity
        residual = measured-prior
        a, b, c = self.propagate(dt)
        # Enlarge process noise on an unexpected maneuver, then let it decay.
        self.accel = max(ACCEL_STD_MM_S2, self.accel*.75)
        if residual**2 > 9*(a+noise):
            self.accel = min(4000., max(self.accel, abs(residual)/dt**2))
            a, b, c = self.propagate(dt)
        s = a+noise
        self.position = prior+a/s*residual
        self.velocity += b/s*residual
        self.variance, self.cross, self.speed_variance = a*noise/s, b*noise/s, c-b*b/s


@dataclass
class Forecast:
    center: list[float]
    radii: list[float]
    scale: float = 1.

    def contains(self, observed: list[float]) -> bool:
        return sum(((x-p)/r)**2 for x,p,r in zip(observed,self.center,self.radii)) <= 1.


class MotionFilter:
    def __init__(self, xyz: list[float]) -> None:
        self.axes = [Axis(x, sd**2) for x,sd in zip(xyz, MEASUREMENT_STD_MM)]

    def update(self, dt: float, xyz: list[float]) -> None:
        for axis, x, sd in zip(self.axes, xyz, MEASUREMENT_STD_MM):
            axis.update(dt, x, sd**2)

    def forecast(self, horizon: float) -> Forecast:
        return Forecast(
            [a.position+horizon*a.velocity for a in self.axes],
            [sqrt(CHI2_3_P95*(a.propagate(horizon)[0]+sd**2))
             for a,sd in zip(self.axes,MEASUREMENT_STD_MM)],
        )


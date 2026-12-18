# Session-local 3D association and short horizon velocity estimation for D415.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import ceil, dist, hypot
from typing import Any
from .motion_filter import Forecast
from .imm import InteractingFilter

HOLD_S = .35
WINDOW_S = .20
FORECAST_S = .10
MAX_GAP_S = .075
SWITCH_MM_S = 60.
Point = list[float]


def slope(samples: list[tuple[float, Point]]) -> Point:
    t0, p0 = samples[-1]
    mean = sum(t-t0 for t, _ in samples)/len(samples)
    weights = [(t-t0)-mean for t, _ in samples]
    denom = sum(w*w for w in weights)
    return [sum(w*(p[i]-p0[i]) for w, (_, p) in zip(weights, samples))/denom for i in range(3)]


@dataclass
class Track:
    name: str
    samples: deque[tuple[float, Point]] = field(default_factory=lambda: deque(maxlen=32))
    velocity: Point | None = None

    model: InteractingFilter | None = None
    coverage: deque[bool] = field(default_factory=lambda: deque(maxlen=60))
    pending: deque[tuple[float, Point, Forecast]] = field(default_factory=lambda: deque(maxlen=32))
    errors: deque[float] = field(default_factory=lambda: deque(maxlen=60))

    def score(self, ts: float, xyz: Point) -> None:
        # Compare once at the forecast deadline, never interpolate across a dropout.
        if not self.samples:
            return
        prev, point = self.samples[-1]
        if ts-prev > MAX_GAP_S:
            self.samples.clear()
            self.pending.clear()
            self.errors.clear()
            self.coverage.clear()
            self.model = None
            return
        while self.pending and self.pending[0][0] <= ts:
            due, prediction, forecast = self.pending.popleft()
            fraction = (due-prev)/(ts-prev)
            observed = [a+(b-a)*fraction for a,b in zip(point, xyz)]
            self.errors.append(dist(observed, prediction))
            assert self.model is not None
            self.model.score(forecast, observed)
            self.coverage.append(forecast.contains(observed))

    def predict(self, ts: float) -> Point:
        t, p = self.samples[-1]
        return [x + (ts-t)*v for x, v in zip(p, self.velocity or [0]*3)]

    def observe(self, ts: float, xyz: Point) -> None:
        if self.samples and ts <= self.samples[-1][0]:
            return
        self.score(ts, xyz)
        if self.model is None:
            self.model = InteractingFilter(xyz)
        else:
            self.model.update(ts-self.samples[-1][0], xyz)
        self.samples.append((ts, xyz))
        while ts-self.samples[0][0] > WINDOW_S:
            self.samples.popleft()
        self.velocity = None
        if len(self.samples) < 3 or ts-self.samples[0][0] < .065:
            return
        samples = list(self.samples)
        slopes = slope(samples)
        if len(samples) >= 5 and ts-samples[-3][0] >= .05:
            recent = slope(samples[-3:])
            if dist(recent, slopes) > SWITCH_MM_S:
                slopes = recent
        self.velocity = slopes if hypot(*slopes) >= 15 else [0., 0., 0.]
        self.pending.append((ts+FORECAST_S, self.predict(ts+FORECAST_S), self.model.forecast(FORECAST_S)))


class SceneTracks:
    def __init__(self) -> None:
        self.live: dict[int, Track] = {}
        self.serial = 0

    def update(self, ts: float, objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.live = {k: t for k, t in self.live.items() if 0 <= ts-t.samples[-1][0] <= HOLD_S}
        measured = {i: o for i, o in enumerate(objects) if o['xyz'] is not None}
        pairs = []
        for k, track in self.live.items():
            dt = ts-track.samples[-1][0]
            for i, obj in measured.items():
                if obj['name'] == track.name:
                    error = dist(track.predict(ts), obj['xyz'])
                    if error <= min(120., 25.+750.*dt):
                        pairs.append((error, k, i))
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for _, k, i in sorted(pairs):
            if k not in used and i not in assigned:
                used.add(k)
                assigned[i] = k
        for i, obj in measured.items():
            if i not in assigned:
                self.serial += 1
                assigned[i] = self.serial
                self.live[self.serial] = Track(obj['name'])
            k = assigned[i]
            track = self.live[k]
            track.observe(ts, obj['xyz'])
            v = track.velocity
            n = len(track.errors)
            p90 = sorted(track.errors)[ceil(.9*n)-1] if n >= 10 else None
            obj.update(error_samples=n, error_p90_mm=None if p90 is None else round(p90, 1),
                       track_id=k, velocity_mm_s=None if v is None else [round(x,1) for x in v],
                       forecast_mm=None if v is None else [round(x,1) for x in track.predict(ts+FORECAST_S)])
            if v is not None:
                forecast = track.pending[-1][2]
                assert track.model is not None
                obj['kalman'] = dict(engine='rust' if track.model.native else 'numpy',
                                     ca_pct=[round(w*100) for w in track.model.weights[:,1]],
                                     scale=round(track.model.scale,2), center_mm=[round(x,2) for x in forecast.center],
                                     radii_mm=[round(x,2) for x in forecast.radii],
                                     hits=sum(track.coverage), total=len(track.coverage))
            used.add(k)
        return [dict(track_id=k, name=t.name, missing_ms=round((ts-t.samples[-1][0])*1000))
                for k,t in self.live.items() if k not in used]

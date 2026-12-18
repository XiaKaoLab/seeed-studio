# Align display poses on the ESP32 receive clock without extrapolation.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from .config import GRIPPER_MOTOR_MAX_RAD

MASK = 0xFFFFFFFF
MAX_GAP_US = 15_000  # Reject a missed cycle on a nominal 10 ms stream.
PERIOD_US = 10_000


@dataclass(frozen=True)
class Sample:
    us: int
    rad: float


class MirrorClock:
    """Schedule one preview per nominal cycle using the latest shared time."""

    def __init__(self) -> None:
        self.history: list[deque[Sample]] = [deque(maxlen=4) for _ in range(7)]
        self.now_us = 0
        self.previous: int | None = None
        self.next_us = 0
        self.resets = 0
        self.cycles = 0
        self.pose: list[float] | None = None
        self.target_us = 0
        self.span_us = 0

    def reset(self) -> None:
        for h in self.history:
            h.clear()
        self.next_us = 0
        self.pose = None
        self.resets += 1

    def push(self, axis: int, tick: int, rad: float) -> None:
        if not 1 <= axis <= 7 or not math.isfinite(rad):
            raise ValueError("Invalid encoder sample")
        delta = 0 if self.previous is None else (tick - self.previous) & MASK
        self.previous = tick
        if delta >= 1 << 31:
            self.reset()
            return
        self.now_us += delta
        h = self.history[axis-1]
        if h and (not 0 < self.now_us - h[-1].us <= MAX_GAP_US
                  or abs(rad - h[-1].rad) > math.pi):
            self.reset()
        h.append(Sample(self.now_us, rad))
        if self.now_us < self.next_us:
            return
        if self.refresh():
            self.cycles += 1
            if not self.next_us:
                self.next_us = self.now_us
            self.next_us += ((self.now_us-self.next_us)//PERIOD_US + 1)*PERIOD_US

    def refresh(self) -> bool:
        """Align at publication time without advancing the periodic scheduler."""
        if any(len(x) < 2 for x in self.history):
            return False
        target = min(x[-1].us for x in self.history)
        if self.now_us - target > MAX_GAP_US:
            self.reset()
            return False
        if self.pose is not None and target <= self.target_us:
            self.span_us = self.now_us - target
            return False
        values = []
        for samples in self.history:
            for right, left in pairwise(reversed(samples)):
                if left.us <= target <= right.us:
                    fraction = (target-left.us)/(right.us-left.us)
                    values.append(left.rad + fraction*(right.rad-left.rad))
                    break
            else:
                self.reset()
                return False
        values[-1] = min(1., max(0., values[-1]/GRIPPER_MOTOR_MAX_RAD))
        self.pose = values
        self.target_us = target
        self.span_us = self.now_us - target
        return True


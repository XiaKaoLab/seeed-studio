# Offline six-axis asynchronous Kalman observer with inertia-shaped jerk noise.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import ARM_JOINTS, GRIPPER_FINGER_MAX_M
from .kinematics import B601Kinematics, load_b601_urdf
from .kinematics.rnea import B601RNEA
from .native_feedback import NativeFeedback
from .rust_bridge import _default_lib_path

Array = NDArray[np.float64]
Event = tuple[int, int, float]  # RX us, CAN ID, position rad
I6 = np.eye(6)
I18 = np.eye(18)
POSITION_VAR = (8*np.pi/65535)**2 / 12  # uniform encoder code approximation
JERK_PSD = 1.0  # assumed rad^2/s^5, not fitted to hardware


class ArmFilter:
    """Independent or inertia-correlated process noise, identical marginal power."""

    def __init__(self, coupled: bool = True) -> None:
        self.coupled = coupled
        self.model = B601RNEA()
        native = NativeFeedback.create(B601Kinematics(load_b601_urdf())) if coupled else None
        self.kernel = native.multibody(self.model) if native else None
        self.rotor = np.diag([j.rotor_inertia for j in ARM_JOINTS])
        self.x = np.zeros(18)
        self.p = np.diag(np.repeat([16., .25, 4.], 6))
        self.us = 0
        self.last = [0]*6

    def correlation(self) -> Array:
        if not self.coupled:
            return I6
        q = self.x[:6].tolist()
        if self.kernel is not None:
            mass, _ = self.kernel.terms(q, [0.]*6, .5*GRIPPER_FINGER_MAX_M, 0.)
            m = np.asarray(mass) - self.rotor
        else:
            m = np.column_stack([self.model.inverse_dynamics(
                q, [0.]*6, col, (0., 0., 0.), .5) for col in I6])
        # Normalized inverse inertia plus independent disturbances.
        inv = np.linalg.inv((m+m.T)*.5)
        scale = np.sqrt(np.diag(inv))
        return .5*I6 + .5*inv/np.outer(scale, scale)

    def update(self, target_us: int, events: list[Event]) -> tuple[Array, Array]:
        """Consume only new events. Return q,v,a and marginal standard deviations."""
        last = self.last.copy()
        cursor = self.us
        for stamp, axis, q in events:
            if (not 1 <= axis <= 6 or not 0 < stamp <= target_us or stamp < cursor
                    or stamp <= last[axis-1] or not np.isfinite(q) or abs(q) > 4*np.pi
                    or (last[axis-1] and stamp-last[axis-1] >= 15000)):
                raise ValueError("invalid or stale event")
            last[axis-1] = cursor = stamp
        if target_us <= self.us or not min(last) or target_us-min(last) >= 15000:
            raise ValueError("missing, stale or unordered snapshot")
        x, p = self.x, self.p
        cursor = self.us or events[0][0]
        noise = self.correlation()*JERK_PSD
        for stamp, axis, q in [*events, (target_us, 0, 0.)]:
            t = (stamp-cursor)*1e-6
            cursor = stamp
            if t:
                f = I18.copy()
                f[:12, 6:] += t*np.eye(12)
                f[:6, 12:] = .5*t*t*I6
                w = np.array([[t**5/20, t**4/8, t**3/6],
                              [t**4/8, t**3/3, t*t/2], [t**3/6, t*t/2, t]])
                x = f@x
                p = f@p@f.T + np.kron(w, noise)
            if axis:
                i = axis-1
                gain = p[:, i]/(p[i, i]+POSITION_VAR)
                x = x + gain*(q-x[i])
                # Joseph form preserves small variances at first observation.
                a = I18.copy()
                a[:, i] -= gain
                p = a@p@a.T + POSITION_VAR*np.outer(gain, gain)
        p = .5*(p+p.T)
        if not np.isfinite(x).all() or not np.isfinite(p).all():
            raise ValueError("nonfinite estimate")
        np.linalg.cholesky(p)
        self.us, self.last, self.x, self.p = target_us, last, x, p
        return x.copy(), np.sqrt(p.diagonal())


def observer_library() -> Path:
    path = _default_lib_path()
    # Windows may still have the previous DLL mapped in the live server.
    alternate = path.with_name("b601_arm18.dll")
    if path.suffix == ".dll" and alternate.exists() and (
            not path.exists() or alternate.stat().st_mtime_ns > path.stat().st_mtime_ns):
        path = alternate
    return path


def native_filter() -> Any:
    """Require the compiled observer for explicit native benchmarks."""
    feedback = NativeFeedback.create(B601Kinematics(load_b601_urdf()), observer_library())
    kernel = feedback.multibody(B601RNEA()) if feedback else None
    if kernel is None or not hasattr(kernel, "arm_filter"):
        raise RuntimeError("Build rust_core with cargo build --release --features python")
    return kernel.arm_filter(.5*GRIPPER_FINGER_MAX_M, POSITION_VAR, JERK_PSD)

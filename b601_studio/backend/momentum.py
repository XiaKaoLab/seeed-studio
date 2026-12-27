# Generalized momentum observer for six revolute joints, diagnostic use only.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .config import ARM_JOINTS, GRIPPER_FINGER_MAX_M
from .dynamics import DynamicsCompensator
from .kinematics import B601Kinematics, load_b601_urdf
from .kinematics.rnea import B601RNEA
from .native_feedback import NativeFeedback

Vector = NDArray[np.float64]


class MomentumObserver:
    """Estimate unmodelled joint torque. Fixed grip, no control or device access.

    M a + b + friction = tau_motor + tau_unknown. For p=M v, the known
    momentum rate is tau_motor - b - friction + Mdot v. Integrate over
    each sample interval; no acceleration measurements are required.
    """

    def __init__(self, *, grip: float = .5, gain_per_s: float = 60.,
                 axes: tuple[int, ...] = (1, 2, 3, 4, 5, 6), native: bool = True) -> None:
        if not 0 <= grip <= 1 or not math.isfinite(gain_per_s) or gain_per_s <= 0:
            raise ValueError("Invalid observer settings")
        if not axes or len(set(axes)) != len(axes) or any(type(i) is not int or not 1 <= i <= 6 for i in axes):
            raise ValueError("Expected distinct CAN IDs 1 through 6")
        self._idx = np.array(axes)-1
        self._grip = grip
        self._gain = gain_per_s
        self._inverse = B601RNEA()
        self._friction = DynamicsCompensator()
        feedback = NativeFeedback.create(B601Kinematics(load_b601_urdf())) if native else None
        self._kernel = feedback.multibody(self._inverse) if feedback else None
        self._rotor = np.array([j.rotor_inertia for j in ARM_JOINTS])
        self.reset()

    @property
    def backend(self) -> str:
        return "rust" if self._kernel is not None else "python"

    def reset(self) -> None:
        self._previous: tuple[int, Vector, Vector] | None = None
        self._estimate = np.zeros(len(self._idx))

    def _momentum(self, q: Vector, v: Vector) -> Vector:
        if self._kernel is not None:
            mass, _ = self._kernel.terms(q.tolist(), [0.]*6, self._grip*GRIPPER_FINGER_MAX_M, 0.)
            # The virtual plant includes simulated reflected inertia; exclude
            # it to match the URDF-only RNEA used by physical_replay.
            return np.asarray(mass) @ v - self._rotor*v
        return np.asarray(self._inverse.inverse_dynamics(q, [0.]*6, v, (0.,0.,0.), self._grip))

    def _terms(self, q: Vector, v: Vector) -> tuple[Vector, Vector]:
        if self._kernel is not None:
            mass, bias = self._kernel.terms(q.tolist(), v.tolist(), self._grip*GRIPPER_FINGER_MAX_M, 9.81)
            p = np.asarray(mass) @ v - self._rotor*v
        else:
            p = self._momentum(q,v)
            bias = self._inverse.inverse_dynamics(q,v,[0.]*6,gripper_norm=self._grip)
        # Differentiate along the current velocity, holding v constant.
        eps_s = 1e-5
        delta = eps_s*v
        mdot_v = (self._momentum(q+delta,v)-self._momentum(q-delta,v))/(2*eps_s)
        return p, mdot_v-np.asarray(bias)-self._friction.friction_torques(v)

    def update(self, stamp_us: int, q_rad: Sequence[float], dq_rad_s: Sequence[float],
               motor_nm: Sequence[float]) -> Vector | None:
        """Full kinematics; motor input and result follow configured axes order."""
        try:
            q,v,tau = (np.asarray(x,dtype=float) for x in (q_rad,dq_rad_s,motor_nm))
            if (type(stamp_us) is not int or stamp_us < 0 or q.shape!=(6,) or v.shape!=(6,)
                    or tau.shape!=self._idx.shape or not all(np.isfinite(x).all() for x in (q,v,tau))):
                raise ValueError("Invalid momentum sample")
            prev = self._previous
            if prev is not None and not 0 < stamp_us-prev[0] < 15000:
                raise ValueError("Stale or unordered momentum sample")
            p,rate = self._terms(q,v)
            p,rate = p[self._idx],rate[self._idx]+tau
            if not np.isfinite(p).all() or not np.isfinite(rate).all():
                raise ValueError("Invalid dynamics result")
            self._previous = stamp_us,p,rate
            if prev is None:
                return None
            dt_s = (stamp_us-prev[0])*1e-6
            impulse = p-prev[1]-.5*dt_s*(rate+prev[2])
            alpha = -math.expm1(-self._gain*dt_s)
            self._estimate += alpha*(impulse/dt_s-self._estimate)
            if not np.isfinite(self._estimate).all():
                raise ValueError("Invalid momentum estimate")
            return self._estimate.copy()
        except (ValueError,TypeError,OverflowError,FloatingPointError):
            self.reset()
            raise


class DenoisedMomentumObserver:
    """Real-hardware denoised GMO combining URDF 7-body M(q) + RS01 armature + 14-bit encoder LPF.

    Uses dirty-derivative velocity (8 Hz LPF) + output LPF (7 Hz) + K_O=[12,12,12,15,15,15]
    and Model C2 gravity knee + asymmetric load-dependent friction for ~0.15 N stationary floor.
    """

    def __init__(
        self,
        *,
        grip: float = 0.5,
        apply_rs06_knee: bool = True,
        vel_cutoff_hz: float = 8.0,
        out_cutoff_hz: float = 7.0,
        coriolis_enabled: bool = True,
    ) -> None:
        from .compliant_dynamics import DenoisedGMO, PassiveLoadFriction, apply_rs06_high_torque_knee

        self._grip = float(grip)
        self._apply_knee = bool(apply_rs06_knee)
        self._coriolis_enabled = bool(coriolis_enabled)
        self._apply_knee_fn = apply_rs06_high_torque_knee
        self._kin = B601Kinematics(load_b601_urdf())
        self._rnea = B601RNEA()
        self._friction = PassiveLoadFriction()
        self._gmo = DenoisedGMO(vel_cutoff_hz=vel_cutoff_hz, out_cutoff_hz=out_cutoff_hz)

    def reset(self) -> None:
        self._gmo.reset()

    def zero_bias(self) -> None:
        self._gmo.zero_bias()

    @property
    def dq_est(self) -> Vector:
        return self._gmo.dq_est.copy()

    def update(
        self,
        dt_s: float,
        q_rad: Sequence[float],
        motor_nm: Sequence[float],
        *,
        grip: float | None = None,
        dq_override: Sequence[float] | None = None,
    ) -> tuple[Vector, Vector]:
        """Step observer and return (tau_ext_6 [Nm], f_ext_6 [N, Nm] world frame)."""
        g = self._grip if grip is None else float(grip)
        bundle = self._kin.compute_state_bundle(q_rad, gripper_norm=g)
        tau_g = (
            self._apply_knee_fn(bundle.gravity_torques)
            if self._apply_knee
            else np.asarray(bundle.gravity_torques, dtype=np.float64)
        )
        dq_est = (
            self._gmo.estimate_velocity(dt_s, q_rad)
            if dq_override is None
            else np.asarray(dq_override, dtype=np.float64)
        )
        tau_f = self._friction.model_torque(dq_est, tau_g)
        M_links = self._rnea.mass_matrix(q_rad, gripper_norm=g)
        ct_dq = (
            self._rnea.coriolis_transpose_dq(q_rad, dq_est, gripper_norm=g)
            if self._coriolis_enabled
            else None
        )
        return self._gmo.update(
            dt_s,
            M_links,
            bundle.jacobian,
            q_rad,
            motor_nm,
            tau_g,
            tau_f,
            coriolis_T_dq=ct_dq,
            dq_override=dq_est,
        )

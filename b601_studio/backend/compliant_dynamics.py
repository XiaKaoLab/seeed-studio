"""Low-Cost Sensorless Force Sensing & Compliant Control for Seeed B601-RS.

Pure-NumPy, zero-Pinocchio (<50 us/tick) implementation incorporating real B601-RS
hardware identification insights (see goatwzz/rebot-rs-compliant-control):
  1. Model C2 RS-06 high-torque gain-compression knee (> 7.5 Nm)
  2. Asymmetric load-dependent strictly-passive friction model (J2/J3 load_coulomb)
  3. 14-bit encoder dirty-derivative Denoised Generalized Momentum Observer (GMO,
     ~0.15 N stationary |F_ext| floor — zero external F/T sensor required!)
  4. Cholesky directional-effective-mass critical damping + per-joint stiction assist
     + contact-gated bounded deadband integrator (zero 14 Hz wrist buzz, sub-mm return)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

Vec6 = NDArray[np.float64]

# Real B601-RS (RS-06 J1-J3, RS-00 J4-J6) hardware-identified parameters
RS01_ARMATURE = np.array(
    [0.00953314, 0.01077679, 0.00997256, 0.00195982, 0.00156266, 0.00165965],
    dtype=np.float64,
)
RS01_LOAD_REF_NM = np.array([10.0, 10.0, 8.0, 2.0, 1.5, 1.0], dtype=np.float64)
# Columns: [coulomb_pos, coulomb_neg, viscous_pos, viscous_neg, stribeck(=0), load_coulomb]
RS01_FRICTION_PARAMS = np.array(
    [
        [0.12364, 0.16103, 0.00759, 0.05503, 0.0, 0.03560],
        [0.00000, 0.23201, 0.00000, 0.02997, 0.0, 0.35626],
        [0.08818, 0.15772, 0.00000, 0.00000, 0.0, 0.21480],
        [0.12280, 0.10465, 0.00000, 0.03506, 0.0, 0.04418],
        [0.11613, 0.10963, 0.00369, 0.00000, 0.0, 0.00000],
        [0.09518, 0.11706, 0.00000, 0.00000, 0.0, 0.00000],
    ],
    dtype=np.float64,
)
RS01_KNEE_NM = 7.5
RS01_C_KNEE = np.array([0.0, 0.12988055, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)
KD_LIGHT = np.array([0.0, 0.0, 1.0, 1.5, 0.0, 0.0], dtype=np.float64)
KD_FRIC_FLOOR = np.array([0.45, 0.65, 1.0, 1.5, 0.35, 0.25], dtype=np.float64)
GMO_KO_DEFAULT = np.array([12.0, 12.0, 12.0, 15.0, 15.0, 15.0], dtype=np.float64)
DAMPING_CAPS = np.array([25.0, 25.0, 25.0, 0.80, 0.80, 0.80], dtype=np.float64)
JOINT_STIFF_WEIGHTS = np.array([2.0, 2.15, 2.15, 2.35, 0.80, 0.55], dtype=np.float64)


_EYE6 = np.eye(6, dtype=np.float64)
_DIAG6_IDX = np.diag_indices(6)


def apply_rs06_high_torque_knee(
    tau_g0: Sequence[float] | Vec6,
    *,
    knee_nm: float = RS01_KNEE_NM,
    c_knee: Vec6 = RS01_C_KNEE,
) -> Vec6:
    """Model C2 zero-anchored RS-06 high-torque gain-compression compensation.

    Strictly zero inside |g0| <= knee_nm (no zero-pose upward drift), and smoothly
    compensates RS-06 high-torque compression in extended high-load poses.
    """
    g0 = np.asarray(tau_g0, dtype=np.float64)
    excess = np.maximum(np.abs(g0) - float(knee_nm), 0.0)
    return g0 + c_knee * np.sign(g0) * excess


def active_kd_base(fric_scale: float) -> Vec6:
    """Select ultra-light pure-gravity damping at fric_scale=0, or passive floor when compensating."""
    s = max(0.0, min(1.0, float(fric_scale)))
    if s <= 0.0:
        return KD_LIGHT.copy()
    return KD_LIGHT + s * (KD_FRIC_FLOOR - KD_LIGHT)


class PassiveLoadFriction:
    """Asymmetric, load-dependent, strictly passive friction model (zero Stribeck peak)."""

    def __init__(
        self,
        params: NDArray[np.float64] = RS01_FRICTION_PARAMS,
        load_ref_nm: Vec6 = RS01_LOAD_REF_NM,
        v_c_model: float = 0.03,
    ) -> None:
        self.params = np.asarray(params, dtype=np.float64).copy()
        self.params[:, 4] = 0.0  # Disable Stribeck online for strict monotonic passivity
        self.load_ref_nm = np.asarray(load_ref_nm, dtype=np.float64)
        self.v_c_model = float(v_c_model)

    def load_proxy(self, tau_g: Sequence[float] | Vec6) -> Vec6:
        tg = np.asarray(tau_g, dtype=np.float64)
        return np.clip(np.abs(tg) / np.maximum(self.load_ref_nm, 1e-3), 0.0, 2.0)

    def effective_coulomb(self, tau_g: Sequence[float] | Vec6) -> Vec6:
        lp = self.load_proxy(tau_g)
        fc_avg = 0.5 * (self.params[:, 0] + self.params[:, 1])
        return np.maximum(fc_avg + self.params[:, 5] * lp, 0.03)

    def model_torque(
        self,
        dq: Sequence[float] | Vec6,
        tau_g: Sequence[float] | Vec6,
        *,
        v_c: float | None = None,
    ) -> Vec6:
        v = np.asarray(dq, dtype=np.float64)
        lp = self.load_proxy(tau_g)
        vc = max(1e-3, self.v_c_model if v_c is None else float(v_c))
        pos = v >= 0.0
        fc = np.where(pos, self.params[:, 0], self.params[:, 1]) + self.params[:, 5] * lp
        fv = np.where(pos, self.params[:, 2], self.params[:, 3])
        return fc * np.tanh(v / vc) + fv * v

    def passive_compensation(
        self,
        dq: Sequence[float] | Vec6,
        tau_g: Sequence[float] | Vec6,
        *,
        fric_scale: float = 0.45,
        kd_base: Vec6 | None = None,
        v_c_online: float = 0.20,
    ) -> Vec6:
        """Strictly passive feedforward: zero-speed positive slope bounded <= 0.65 * kd_base."""
        if fric_scale <= 0.0:
            return np.zeros(6, dtype=np.float64)
        kd = active_kd_base(fric_scale) if kd_base is None else np.asarray(kd_base, dtype=np.float64)
        tau_f = self.model_torque(dq, tau_g, v_c=v_c_online)
        lp = self.load_proxy(tau_g)
        fc_max = np.maximum(self.params[:, 0], self.params[:, 1]) + self.params[:, 5] * lp
        fv_max = np.maximum(self.params[:, 2], self.params[:, 3])
        max_slope = fric_scale * (fc_max / max(v_c_online, 0.12) + fv_max)
        safe_ratio = np.minimum(1.0, (0.65 * kd) / np.maximum(max_slope, 1e-6))
        return fric_scale * safe_ratio * tau_f

    def stiction_deadband_assist(
        self,
        tau_spring: Sequence[float] | Vec6,
        tau_g: Sequence[float] | Vec6,
        *,
        stiction_scale: float = 0.55,
    ) -> Vec6:
        """Passivity-preserving static-friction assist aligned with restoring spring torque."""
        if stiction_scale <= 0.0:
            return np.zeros(6, dtype=np.float64)
        ts = np.asarray(tau_spring, dtype=np.float64)
        fc_eff = self.effective_coulomb(tau_g)
        joint_w = np.array([1.00, 1.05, 1.10, 0.90, 0.55, 0.45], dtype=np.float64)
        band_ratio = np.array([0.45, 0.42, 0.42, 0.48, 0.65, 0.70], dtype=np.float64)
        eff_scale = np.minimum(float(stiction_scale) * joint_w, 0.72)
        tau_band = np.maximum(band_ratio * fc_eff, 0.06)
        return eff_scale * fc_eff * np.tanh(ts / tau_band)


class DenoisedGMO:
    """Sensorless external torque/wrench observer using 14-bit encoder dirty-derivative velocity.

    Replaces noisy RobStride firmware velocity (dq_m ~ +-0.08 rad/s quantized) with filtered
    encoder finite difference (alpha=0.40) + output LPF (alpha=0.35), cutting stationary
    |F_ext| floor ~8x down to ~0.15 N — acting as a zero-cost virtual tactile skin.
    """

    def __init__(
        self,
        ko: Vec6 = GMO_KO_DEFAULT,
        armature: Vec6 = RS01_ARMATURE,
        jac_damping: float = 0.03,
        vel_lpf_alpha: float = 0.40,
        out_lpf_alpha: float = 0.35,
        vel_cutoff_hz: float | None = None,
        out_cutoff_hz: float | None = None,
    ) -> None:
        self.ko = np.asarray(ko, dtype=np.float64).copy()
        self.armature = np.asarray(armature, dtype=np.float64).copy()
        self.jac_damping = float(jac_damping)
        self.vel_lpf_alpha = float(vel_lpf_alpha)
        self.out_lpf_alpha = float(out_lpf_alpha)
        self.vel_cutoff_hz = None if vel_cutoff_hz is None else float(vel_cutoff_hz)
        self.out_cutoff_hz = None if out_cutoff_hz is None else float(out_cutoff_hz)
        self.reset()

    def _alpha(self, fixed_alpha: float, cutoff_hz: float | None, dt: float) -> float:
        if cutoff_hz is None or cutoff_hz <= 0.0 or dt <= 0.0:
            return fixed_alpha
        return max(0.01, min(1.0, -math.expm1(-2.0 * math.pi * cutoff_hz * dt)))

    def reset(self) -> None:
        self._p0: Vec6 | None = None
        self._q_prev: Vec6 | None = None
        self.dq_est = np.zeros(6, dtype=np.float64)
        self._integral = np.zeros(6, dtype=np.float64)
        self.r = np.zeros(6, dtype=np.float64)
        self.r_bias = np.zeros(6, dtype=np.float64)
        self.bias_zeroed: bool = False
        self.tau_ext_filt = np.zeros(6, dtype=np.float64)
        self.f_ext_filt = np.zeros(6, dtype=np.float64)

    def zero_bias(self) -> None:
        self.r_bias = self.r.copy()
        self.bias_zeroed = True
        self.tau_ext_filt.fill(0.0)
        self.f_ext_filt.fill(0.0)

    def estimate_velocity(
        self,
        dt: float,
        q: Sequence[float] | Vec6,
        dq_fallback: Sequence[float] | None = None,
    ) -> Vec6:
        q_cur = np.asarray(q, dtype=np.float64)
        if self._q_prev is None or dt <= 1e-4:
            self._q_prev = q_cur.copy()
            if dq_fallback is not None:
                self.dq_est = np.asarray(dq_fallback, dtype=np.float64).copy()
            return self.dq_est.copy()
        dq_raw = (q_cur - self._q_prev) / float(dt)
        self._q_prev = q_cur.copy()
        a = self._alpha(self.vel_lpf_alpha, self.vel_cutoff_hz, float(dt))
        self.dq_est = a * dq_raw + (1.0 - a) * self.dq_est
        return self.dq_est.copy()

    def update(
        self,
        dt: float,
        M_links: NDArray[np.float64],
        J_6x6: NDArray[np.float64],
        q: Sequence[float] | Vec6,
        tau_act: Sequence[float] | Vec6,
        tau_g: Sequence[float] | Vec6,
        tau_f_model: Sequence[float] | Vec6,
        *,
        coriolis_T_dq: Sequence[float] | Vec6 | None = None,
        dq_override: Sequence[float] | Vec6 | None = None,
        armature_override: Sequence[float] | Vec6 | None = None,
    ) -> tuple[Vec6, Vec6]:
        """Update observer and return (tau_ext_6 [Nm], f_ext_6 [N, Nm] in world frame)."""
        dq = self.estimate_velocity(dt, q) if dq_override is None else np.asarray(dq_override, dtype=np.float64)
        arm = self.armature if armature_override is None else np.asarray(armature_override, dtype=np.float64)
        M_eff = np.asarray(M_links, dtype=np.float64).copy()
        M_eff[_DIAG6_IDX] += arm
        p = M_eff @ dq
        if self._p0 is None:
            self._p0 = p.copy()
            return np.zeros(6, dtype=np.float64), np.zeros(6, dtype=np.float64)

        ct_dq = np.zeros(6, dtype=np.float64) if coriolis_T_dq is None else np.asarray(coriolis_T_dq, dtype=np.float64)
        beta = np.asarray(tau_act, dtype=np.float64) + ct_dq - np.asarray(tau_g, dtype=np.float64) - np.asarray(tau_f_model, dtype=np.float64)
        self._integral += (beta + self.r) * float(dt)
        self.r = self.ko * ((p - self._p0) - self._integral)

        tau_raw = self.r - self.r_bias
        J = np.asarray(J_6x6, dtype=np.float64)
        JJt = J @ J.T
        JJt[_DIAG6_IDX] += self.jac_damping * self.jac_damping
        f_raw = np.linalg.solve(JJt, J @ tau_raw)

        a = self._alpha(self.out_lpf_alpha, self.out_cutoff_hz, float(dt))
        self.tau_ext_filt = a * tau_raw + (1.0 - a) * self.tau_ext_filt
        self.f_ext_filt = a * f_raw + (1.0 - a) * self.f_ext_filt
        return self.tau_ext_filt.copy(), self.f_ext_filt.copy()


@dataclass
class CompliantImpedanceConfig:
    stiffness_6: tuple[float, ...] = (105.0, 95.0, 105.0, 4.5, 4.5, 4.5)
    damping_ratio: float = 0.80
    joint_stiffness_scale: float = 1.50
    torque_limit_nm: float = 3.0
    fric_scale: float = 0.45
    stiction_scale: float = 0.55
    int_scale: float = 0.85


class CompliantImpedanceController:
    """Cholesky directional-effective-mass impedance + contact-gated bounded deadband integrator."""

    MAX_RATIO = np.array([0.95, 1.00, 1.15, 1.05, 0.35, 0.25], dtype=np.float64)
    KI_RATE = np.array([1.50, 1.50, 1.65, 1.80, 0.45, 0.30], dtype=np.float64)
    TAU_DZ = np.array([0.020, 0.035, 0.035, 0.020, 0.015, 0.015], dtype=np.float64)

    def __init__(
        self,
        cfg: CompliantImpedanceConfig | None = None,
        friction: PassiveLoadFriction | None = None,
        armature: Vec6 = RS01_ARMATURE,
    ) -> None:
        self.cfg = cfg or CompliantImpedanceConfig()
        self.friction = friction or PassiveLoadFriction()
        self.armature = np.asarray(armature, dtype=np.float64).copy()
        self.tau_int = np.zeros(6, dtype=np.float64)
        self.last_d_cart = np.zeros(6, dtype=np.float64)
        self.last_tau_task = np.zeros(6, dtype=np.float64)

    def reset(self) -> None:
        self.tau_int.fill(0.0)
        self.last_d_cart.fill(0.0)
        self.last_tau_task.fill(0.0)

    def directional_damping_gains(
        self,
        M_links: NDArray[np.float64],
        J_6x6: NDArray[np.float64],
    ) -> Vec6:
        """Compute Cholesky directional-effective-mass critical damping without inverting J M^-1 J^T.

        Eliminates singularity-induced 5x wrist damping spikes (root cause of 14 Hz J5 chatter).
        """
        K = np.asarray(self.cfg.stiffness_6, dtype=np.float64)
        M_eff = np.asarray(M_links, dtype=np.float64).copy()
        M_eff[_DIAG6_IDX] += self.armature + 1e-6
        # Solve L * X = J^T  => column i norm is ||L^-1 J_i^T||_2 = m_eff_i^(-1/2)
        L = np.linalg.cholesky(M_eff)
        X = np.linalg.solve(L, np.asarray(J_6x6, dtype=np.float64).T)
        inv_sqrt_m = np.maximum(np.linalg.norm(X, axis=0), 1e-3)
        d_raw = (2.0 * self.cfg.damping_ratio * np.sqrt(np.maximum(K, 0.0))) / inv_sqrt_m
        return np.minimum(d_raw, DAMPING_CAPS)

    def step(
        self,
        dt: float,
        err_6: Sequence[float] | Vec6,
        q: Sequence[float] | Vec6,
        q_ref: Sequence[float] | Vec6,
        dq_filt: Sequence[float] | Vec6,
        M_links: NDArray[np.float64],
        J_6x6: NDArray[np.float64],
        tau_g: Sequence[float] | Vec6,
        f_ext_norm_n: float = 0.0,
    ) -> Vec6:
        """Compute compliant task + posture + passive friction + stiction + bounded integrator torque."""
        e6 = np.asarray(err_6, dtype=np.float64)
        dq = np.asarray(dq_filt, dtype=np.float64)
        J = np.asarray(J_6x6, dtype=np.float64)
        K = np.asarray(self.cfg.stiffness_6, dtype=np.float64)
        kq = self.cfg.joint_stiffness_scale * JOINT_STIFF_WEIGHTS

        tau_spring = J.T @ (K * e6) + kq * (np.asarray(q_ref, dtype=np.float64) - np.asarray(q, dtype=np.float64))
        d_cart = self.directional_damping_gains(M_links, J)
        self.last_d_cart = d_cart.copy()
        tau_damp = -J.T @ (d_cart * (J @ dq))
        tau_task = np.clip(tau_spring + tau_damp, -self.cfg.torque_limit_nm, self.cfg.torque_limit_nm)
        self.last_tau_task = tau_task.copy()

        tau_fric = self.friction.passive_compensation(dq, tau_g, fric_scale=self.cfg.fric_scale)
        tau_stic = self.friction.stiction_deadband_assist(tau_spring, tau_g, stiction_scale=self.cfg.stiction_scale)

        # Contact-gated bounded deadband integrator (sub-mm return with instant push bleed)
        pe_m = float(np.linalg.norm(e6[:3]))
        ori_rad = float(np.linalg.norm(e6[3:6]))
        max_dq = float(np.max(np.abs(dq)))
        fc_eff = self.friction.effective_coulomb(tau_g)

        if self.cfg.int_scale <= 0.0:
            self.tau_int.fill(0.0)
        elif f_ext_norm_n > 6.5 or max_dq > 0.14 or pe_m > 0.035:
            # Anti-windup fast bleed under external push
            self.tau_int *= math.exp(-dt / 0.22)
        elif pe_m < 0.0012 and ori_rad < math.radians(0.30):
            # Inside micro-deadzone: freeze cleanly (zero stick-slip hunting)
            pass
        elif pe_m < 0.028 and ori_rad < math.radians(4.5) and max_dq < 0.09:
            # Fast bleed on sign reversal to prevent overshoot
            rev = (self.tau_int * tau_spring) < 0.0
            self.tau_int = np.where(rev, self.tau_int * math.exp(-dt / 0.12), self.tau_int)
            active = np.abs(tau_spring) > self.TAU_DZ
            self.tau_int += np.where(active, self.KI_RATE * tau_spring * dt, 0.0)
            lim = self.cfg.int_scale * self.MAX_RATIO * fc_eff
            self.tau_int = np.clip(self.tau_int, -lim, lim)
        else:
            self.tau_int *= math.exp(-dt / 0.35)

        return tau_task + tau_fric + tau_stic + self.tau_int

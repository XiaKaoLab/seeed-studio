"""Advanced Dynamics: Model C2 Nonlinear Gravity, Passive Load Friction & Payload ID.

Enhances B601-RS zero-gravity free-drive feel, collision rejection, and loaded-grasp accuracy:
  1. Model C2 zero-anchored RS-06 high-torque gain-compression knee (> 7.5 Nm):
     eliminates the zero-pose drift vs extended-reach sag trade-off.
  2. Asymmetric load-dependent strictly-passive gearbox friction (PassiveLoadFriction,
     zero Stribeck peak, zero-speed slope <= 0.65 * kd_base) with legacy odd-symmetric
     fallback when called without gravity torque.
  3. Online TCP payload mass estimation (0.0 .. 3.0 kg, rated 2.5 kg):
     Given measured holding torque tau_actual and unloaded analytical tau_g0,
     solves least-squares m_payload from (tau_actual - tau_g0) ~= m_payload * (Jv_z^T * g).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from .compliant_dynamics import (
    PassiveLoadFriction,
    RS01_ARMATURE,
    RS01_C_KNEE,
    RS01_KNEE_NM,
    active_kd_base,
    apply_rs06_high_torque_knee,
)

GRAVITY_M_S2 = 9.81
MAX_PAYLOAD_KG = 3.0


@dataclass
class DynamicsConfig:
    friction_comp_enabled: bool = True
    # Asymmetric load-dependent strictly-passive friction (rebot-rs-compliant-control)
    use_passive_load_friction: bool = True
    fric_scale: float = 0.45
    # Model C2 RS-06 high-torque knee (> 7.5 Nm): auto-on for physical RS-06, opt-in for virtual sim
    rs06_knee_enabled: bool = True
    rs06_knee_in_sim: bool = False
    rs06_knee_nm: float = RS01_KNEE_NM
    rs06_c_knee: list[float] = field(default_factory=lambda: RS01_C_KNEE.tolist())
    # Identified 6-axis reflected rotor inertia (kg*m^2)
    armature_kg_m2: list[float] = field(default_factory=lambda: RS01_ARMATURE.tolist())
    # Conservative legacy symmetric Coulomb & viscous defaults (Nm, Nm*s/rad)
    coulomb_nm: list[float] = field(default_factory=lambda: [0.07, 0.08, 0.07, 0.04, 0.03, 0.02])
    viscous_nm_s: list[float] = field(default_factory=lambda: [0.05, 0.06, 0.05, 0.02, 0.02, 0.01])
    velocity_smooth_rad_s: float = 0.08
    payload_mass_kg: float = 0.0


class DynamicsCompensator:
    """Computes Model C2 gravity knee, passive load friction, payload gravity, and online payload ID."""

    def __init__(self, cfg: DynamicsConfig | None = None) -> None:
        self.cfg = cfg or DynamicsConfig()
        self.passive_friction = PassiveLoadFriction()

    def apply_gravity_knee(
        self,
        tau_g0_6_nm: Sequence[float],
        *,
        is_virtual: bool = False,
    ) -> list[float]:
        """Apply Model C2 zero-anchored RS-06 > 7.5 Nm knee when enabled for the active bus."""
        if not self.cfg.rs06_knee_enabled or (is_virtual and not self.cfg.rs06_knee_in_sim):
            return [float(v) for v in tau_g0_6_nm]
        c_knee = np.asarray(self.cfg.rs06_c_knee, dtype=np.float64)
        return apply_rs06_high_torque_knee(
            tau_g0_6_nm,
            knee_nm=self.cfg.rs06_knee_nm,
            c_knee=c_knee,
        ).tolist()

    def gravity_comp_kd_base(self) -> np.ndarray:
        """Passive damping floor paired with passive load friction compensation."""
        scale = self.cfg.fric_scale if (self.cfg.friction_comp_enabled and self.cfg.use_passive_load_friction) else 0.0
        return active_kd_base(scale)

    def friction_torques(
        self,
        dq6_rad_s: Sequence[float],
        tau_g_6_nm: Sequence[float] | None = None,
        *,
        kd_base: Sequence[float] | np.ndarray | None = None,
    ) -> list[float]:
        if not self.cfg.friction_comp_enabled:
            return [0.0] * 6
        if tau_g_6_nm is not None and self.cfg.use_passive_load_friction:
            kd = None if kd_base is None else np.asarray(kd_base, dtype=np.float64)
            return self.passive_friction.passive_compensation(
                dq6_rad_s,
                tau_g_6_nm,
                fric_scale=self.cfg.fric_scale,
                kd_base=kd,
            ).tolist()
        v0 = max(1e-3, self.cfg.velocity_smooth_rad_s)
        out = [0.0] * 6
        for i in range(6):
            dq = float(dq6_rad_s[i])
            out[i] = self.cfg.coulomb_nm[i] * math.tanh(dq / v0) + self.cfg.viscous_nm_s[i] * dq
        return out

    def model_friction_torques(
        self,
        dq6_rad_s: Sequence[float],
        tau_g_6_nm: Sequence[float],
    ) -> np.ndarray:
        """Full identified asymmetric load-dependent friction torque for observer subtraction."""
        return self.passive_friction.model_torque(dq6_rad_s, tau_g_6_nm)

    def payload_gravity_torques(self, Jv_3x6: np.ndarray, mass_kg: float | None = None) -> list[float]:
        """Exact joint gravity torque induced by a point payload at TCP: m * g * Jv_z^T."""
        m = self.cfg.payload_mass_kg if mass_kg is None else float(mass_kg)
        if m <= 0.0:
            return [0.0] * 6
        # dU_payload/dq = m * g * dz_tcp/dq = m * g * Jv[2, :]
        tau_p = (m * GRAVITY_M_S2) * Jv_3x6[2, :]
        return [float(v) for v in tau_p]

    def compensated_gravity_torques(
        self,
        tau_g0_6_nm: Sequence[float],
        Jv_3x6: np.ndarray,
        *,
        is_virtual: bool = False,
    ) -> list[float]:
        """Combined Model C2 RS-06 knee gravity + TCP payload gravity compensation."""
        g_base = self.apply_gravity_knee(tau_g0_6_nm, is_virtual=is_virtual)
        tau_p = self.payload_gravity_torques(Jv_3x6)
        return [g_base[i] + tau_p[i] for i in range(6)]

    def estimate_payload_mass_kg(
        self,
        Jv_3x6: np.ndarray,
        tau_actual_6_nm: Sequence[float],
        tau_g_unloaded_6_nm: Sequence[float],
        apply_immediately: bool = True,
    ) -> dict[str, Any]:
        """Least-squares online estimation of TCP payload mass (kg) from static torque residual."""
        phi = GRAVITY_M_S2 * Jv_3x6[2, :]  # Sensitivity of each joint torque to 1 kg at TCP
        residual = np.asarray(tau_actual_6_nm, dtype=np.float64) - np.asarray(
            tau_g_unloaded_6_nm, dtype=np.float64
        )
        den = float(np.dot(phi, phi))
        if den < 1e-4:
            est = 0.0
        else:
            est = float(np.dot(phi, residual) / den)
        est_clamped = round(max(0.0, min(MAX_PAYLOAD_KG, est)), 3)
        if apply_immediately:
            self.cfg.payload_mass_kg = est_clamped
        return {
            "estimated_payload_kg": est_clamped,
            "applied": apply_immediately,
            "sensitivity_norm": round(math.sqrt(den), 3),
        }

    def set_payload_mass_kg(self, mass_kg: float) -> float:
        self.cfg.payload_mass_kg = round(max(0.0, min(MAX_PAYLOAD_KG, float(mass_kg))), 3)
        return self.cfg.payload_mass_kg

    def status_dict(self) -> dict[str, Any]:
        return {
            "friction_comp_enabled": self.cfg.friction_comp_enabled,
            "use_passive_load_friction": self.cfg.use_passive_load_friction,
            "fric_scale": round(self.cfg.fric_scale, 3),
            "rs06_knee_enabled": self.cfg.rs06_knee_enabled,
            "rs06_knee_in_sim": self.cfg.rs06_knee_in_sim,
            "rs06_knee_nm": round(self.cfg.rs06_knee_nm, 2),
            "armature_kg_m2": [round(v, 5) for v in self.cfg.armature_kg_m2],
            "payload_mass_kg": round(self.cfg.payload_mass_kg, 3),
        }

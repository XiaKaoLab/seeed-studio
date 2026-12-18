"""Advanced Dynamics: Smooth Friction Feedforward & Online Payload Mass Estimation.

Enhances B601-RS zero-gravity free-drive feel and loaded-grasp accuracy:
  1. Smooth Coulomb + viscous gearbox friction feedforward:
     tau_fric = f_c * tanh(dq / v0) + f_v * dq
  2. Online TCP payload mass estimation (0.0 .. 3.0 kg, rated 2.5 kg):
     Given measured holding torque tau_actual and unloaded analytical tau_g0,
     solves least-squares m_payload from (tau_actual - tau_g0) ~= m_payload * (Jv_z^T * g).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

GRAVITY_M_S2 = 9.81
MAX_PAYLOAD_KG = 3.0


@dataclass
class DynamicsConfig:
    friction_comp_enabled: bool = True
    # Conservative default Coulomb & viscous feedforward (Nm, Nm*s/rad)
    coulomb_nm: list[float] = field(default_factory=lambda: [0.07, 0.08, 0.07, 0.04, 0.03, 0.02])
    viscous_nm_s: list[float] = field(default_factory=lambda: [0.05, 0.06, 0.05, 0.02, 0.02, 0.01])
    velocity_smooth_rad_s: float = 0.08
    payload_mass_kg: float = 0.0


class DynamicsCompensator:
    """Computes friction feedforward, payload gravity torque, and online payload mass ID."""

    def __init__(self, cfg: DynamicsConfig | None = None) -> None:
        self.cfg = cfg or DynamicsConfig()

    def friction_torques(self, dq6_rad_s: Sequence[float]) -> list[float]:
        if not self.cfg.friction_comp_enabled:
            return [0.0] * 6
        v0 = max(1e-3, self.cfg.velocity_smooth_rad_s)
        out = [0.0] * 6
        for i in range(6):
            dq = float(dq6_rad_s[i])
            out[i] = self.cfg.coulomb_nm[i] * math.tanh(dq / v0) + self.cfg.viscous_nm_s[i] * dq
        return out

    def payload_gravity_torques(self, Jv_3x6: np.ndarray, mass_kg: float | None = None) -> list[float]:
        """Exact joint gravity torque induced by a point payload at TCP: m * g * Jv_z^T."""
        m = self.cfg.payload_mass_kg if mass_kg is None else float(mass_kg)
        if m <= 0.0:
            return [0.0] * 6
        # dU_payload/dq = m * g * dz_tcp/dq = m * g * Jv[2, :]
        tau_p = (m * GRAVITY_M_S2) * Jv_3x6[2, :]
        return [float(v) for v in tau_p]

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
            "payload_mass_kg": round(self.cfg.payload_mass_kg, 3),
        }

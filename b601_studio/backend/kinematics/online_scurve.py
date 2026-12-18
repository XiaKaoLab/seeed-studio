"""Online Jerk-Limited S-Curve Trajectory Replanner (C2-Continuous Mid-Flight Target Changes).

Allows changing target joint positions on any 200 Hz tick while strictly bounding:
  |dq| <= v_max,  |ddq| <= a_max,  |dddq| <= j_max
Eliminates acceleration/jerk spikes when tracking live 3D drags or moving visual targets.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass
class AxisSCurveState:
    q: float = 0.0
    dq: float = 0.0
    ddq: float = 0.0


class OnlineSCurvePlanner:
    """Per-axis real-time jerk-limited (C2) online trajectory filter."""

    def __init__(
        self,
        dof: int = 6,
        max_vel: float = 1.5,
        max_acc: float = 6.0,
        max_jerk: float = 40.0,
    ) -> None:
        self.dof = dof
        self.max_vel = max_vel
        self.max_acc = max_acc
        self.max_jerk = max_jerk
        self.states: list[AxisSCurveState] = [AxisSCurveState() for _ in range(dof)]

    def sync(self, q: Sequence[float], dq: Sequence[float] | None = None) -> None:
        for i in range(self.dof):
            self.states[i].q = float(q[i])
            self.states[i].dq = float(dq[i]) if dq is not None else 0.0
            self.states[i].ddq = 0.0

    def step(
        self,
        q_target: Sequence[float],
        dt: float,
        max_vel: float | None = None,
    ) -> tuple[list[float], list[float], list[float]]:
        """Advance one control tick (e.g. 5 ms @ 200 Hz) with bounded jerk, acc, and vel."""
        v_lim = self.max_vel if max_vel is None else max(0.1, float(max_vel))
        a_lim = self.max_acc
        j_lim = self.max_jerk

        q_out: list[float] = []
        dq_out: list[float] = []
        ddq_out: list[float] = []

        for i in range(self.dof):
            st = self.states[i]
            err = float(q_target[i]) - st.q

            # Smooth critically-damped braking velocity profile (linear near target, sqrt far)
            v_brake = math.sqrt(2.0 * 0.55 * a_lim * abs(err))
            v_lin = 4.5 * abs(err)
            v_des = math.copysign(min(v_lim, v_brake, v_lin), err)
            if abs(err) < 1e-4 and abs(st.dq) < 1e-3:
                v_des = 0.0

            # Desired acceleration to reach v_des smoothly
            a_des = max(-a_lim, min(a_lim, (v_des - st.dq) / max(dt * 6.0, 0.03)))

            # Jerk-limit the acceleration change: |ddq_next - ddq| <= j_lim * dt
            da_max = j_lim * dt
            da = max(-da_max, min(da_max, a_des - st.ddq))
            ddq_next = max(-a_lim, min(a_lim, st.ddq + da))

            dq_next = max(-v_lim, min(v_lim, st.dq + 0.5 * (st.ddq + ddq_next) * dt))
            q_next = st.q + 0.5 * (st.dq + dq_next) * dt

            st.q = q_next
            st.dq = dq_next
            st.ddq = ddq_next

            q_out.append(q_next)
            dq_out.append(dq_next)
            ddq_out.append(ddq_next)

        return q_out, dq_out, ddq_out

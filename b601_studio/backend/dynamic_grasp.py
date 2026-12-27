"""Dynamic Grasping (Moving-Target Tracking, Intercept Prediction & Servoing) for B601-RS.

Bridges real-time 3D target observations (from D415 `SceneTracks` or simulated moving
objects in virtual CAN) into a Z-fence-protected, velocity-lead-compensated grasping
state machine with workspace reachability and speed safety checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import numpy as np

from .kinematics import B601Kinematics

# Safe tabletop workspace box in robot base frame (meters)
WORKSPACE_X_MIN_M = 0.16
WORKSPACE_X_MAX_M = 0.46
WORKSPACE_Y_MIN_M = -0.32
WORKSPACE_Y_MAX_M = 0.32
WORKSPACE_Z_MAX_M = 0.35


@dataclass(frozen=True)
class DynamicGraspConfig:
    standoff_z_m: float = 0.085
    z_floor_min_m: float = 0.045
    approach_speed_m_s: float = 0.22
    max_target_speed_m_s: float = 0.25
    max_obs_age_s: float = 0.25
    max_lead_s: float = 0.65
    xy_track_tol_m: float = 0.032
    z_grasp_tol_m: float = 0.022
    xy_place_tol_m: float = 0.035
    z_place_tol_m: float = 0.025
    gripper_open: float = 0.0
    gripper_closed: float = 0.82
    grasp_dwell_s: float = 0.18
    release_dwell_s: float = 0.18
    vel_ema_alpha: float = 0.45
    max_intercept_iters: int = 8
    ik_max_iter: int = 45
    ik_pos_tol_m: float = 2e-3
    target_timeout_s: float = 1.0
    contact: bool = False
    slip_abort_s: float = 0.85


@dataclass
class TargetEstimate:
    xyz_m: list[float]
    velocity_m_s: list[float]
    timestamp_s: float
    track_id: int | None = None
    source: str = "manual"

    def speed_m_s(self) -> float:
        return math.sqrt(sum(v * v for v in self.velocity_m_s))


@dataclass(frozen=True)
class InterceptSolution:
    feasible: bool
    reason: str
    intercept_xyz_m: list[float]
    lead_time_s: float
    target_speed_m_s: float
    clamped_workspace: bool


def clamp_workspace_xyz(xyz_m: Sequence[float], z_floor_min_m: float = 0.045) -> tuple[list[float], bool]:
    """Clamp a 3D point into the B601-RS safe tabletop workspace."""
    raw = [float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2])]
    cx = max(WORKSPACE_X_MIN_M, min(WORKSPACE_X_MAX_M, raw[0]))
    cy = max(WORKSPACE_Y_MIN_M, min(WORKSPACE_Y_MAX_M, raw[1]))
    cz = max(float(z_floor_min_m), min(WORKSPACE_Z_MAX_M, raw[2]))
    clamped = (cx != raw[0]) or (cy != raw[1]) or (cz != raw[2])
    return [cx, cy, cz], clamped


class TargetMotionEstimator:
    """Timestamped 3D target position and velocity estimator in robot base frame."""

    def __init__(self, cfg: DynamicGraspConfig | None = None) -> None:
        self.cfg = cfg or DynamicGraspConfig()
        self.estimate: TargetEstimate | None = None

    def reset(self) -> None:
        self.estimate = None

    def update(
        self,
        xyz_m: Sequence[float],
        velocity_m_s: Sequence[float] | None = None,
        timestamp_s: float | None = None,
        track_id: int | None = None,
        source: str = "manual",
    ) -> TargetEstimate:
        if len(xyz_m) != 3:
            raise ValueError("目标位置必须是长度为 3 的 [x, y, z] (m)")
        pos = [float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2])]
        if not all(math.isfinite(v) for v in pos):
            raise ValueError("目标位置包含非有限数值")

        ts = float(time.monotonic() if timestamp_s is None else timestamp_s)
        if not math.isfinite(ts):
            raise ValueError("时间戳无效")

        prev = self.estimate
        if prev is not None and ts < prev.timestamp_s:
            return prev

        if velocity_m_s is not None:
            if len(velocity_m_s) != 3:
                raise ValueError("目标速度必须是长度为 3 的 [vx, vy, vz] (m/s)")
            raw_vel = [float(velocity_m_s[0]), float(velocity_m_s[1]), float(velocity_m_s[2])]
            if not all(math.isfinite(v) for v in raw_vel):
                raise ValueError("目标速度包含非有限数值")
        elif prev is not None and (prev.track_id is None or track_id is None or prev.track_id == track_id):
            dt = ts - prev.timestamp_s
            if 1e-3 <= dt <= self.cfg.max_obs_age_s:
                raw_vel = [(pos[i] - prev.xyz_m[i]) / dt for i in range(3)]
            else:
                raw_vel = [0.0, 0.0, 0.0]
        else:
            raw_vel = [0.0, 0.0, 0.0]

        # Smooth velocity estimate when track continues smoothly
        if (
            prev is not None
            and (prev.track_id is None or track_id is None or prev.track_id == track_id)
            and 0.0 <= (ts - prev.timestamp_s) <= self.cfg.max_obs_age_s
        ):
            alpha = self.cfg.vel_ema_alpha
            vel = [alpha * raw_vel[i] + (1.0 - alpha) * prev.velocity_m_s[i] for i in range(3)]
        else:
            vel = raw_vel

        self.estimate = TargetEstimate(
            xyz_m=pos,
            velocity_m_s=vel,
            timestamp_s=ts,
            track_id=track_id,
            source=source,
        )
        return self.estimate

    def is_fresh(self, now_s: float) -> bool:
        if self.estimate is None:
            return False
        age = now_s - self.estimate.timestamp_s
        return 0.0 <= age <= self.cfg.max_obs_age_s

    def predict(self, target_time_s: float) -> list[float] | None:
        if self.estimate is None:
            return None
        dt = max(0.0, min(self.cfg.max_lead_s, target_time_s - self.estimate.timestamp_s))
        p = [self.estimate.xyz_m[i] + self.estimate.velocity_m_s[i] * dt for i in range(3)]
        return p


def predict_intercept(
    tcp_xyz_m: Sequence[float],
    target_xyz_m: Sequence[float],
    target_vel_m_s: Sequence[float],
    cfg: DynamicGraspConfig,
    obs_age_s: float = 0.0,
) -> InterceptSolution:
    """Compute a velocity-lead intercept point inside the safe workspace via fixed-point iteration."""
    speed = math.sqrt(sum(float(v) * float(v) for v in target_vel_m_s))
    if not (math.isfinite(speed) and all(math.isfinite(v) for v in (*tcp_xyz_m, *target_xyz_m))):
        return InterceptSolution(
            feasible=False,
            reason="invalid_input",
            intercept_xyz_m=list(target_xyz_m),
            lead_time_s=0.0,
            target_speed_m_s=0.0,
            clamped_workspace=False,
        )

    if speed > cfg.max_target_speed_m_s:
        clamped_xyz, was_clamped = clamp_workspace_xyz(target_xyz_m, cfg.z_floor_min_m)
        return InterceptSolution(
            feasible=False,
            reason=f"target_too_fast:{speed:.3f}>{cfg.max_target_speed_m_s:.3f}",
            intercept_xyz_m=clamped_xyz,
            lead_time_s=0.0,
            target_speed_m_s=round(speed, 4),
            clamped_workspace=was_clamped,
        )

    # Propagate target to current instant first
    age = max(0.0, min(cfg.max_obs_age_s, float(obs_age_s)))
    p_now = [float(target_xyz_m[i]) + float(target_vel_m_s[i]) * age for i in range(3)]

    lead_s = 0.0
    intercept = list(p_now)
    was_clamped = False
    v_app = max(0.05, cfg.approach_speed_m_s)

    for _ in range(cfg.max_intercept_iters):
        candidate = [p_now[i] + float(target_vel_m_s[i]) * lead_s for i in range(3)]
        intercept, was_clamped = clamp_workspace_xyz(candidate, cfg.z_floor_min_m)
        dist_m = math.sqrt(sum((intercept[i] - float(tcp_xyz_m[i])) ** 2 for i in range(3)))
        new_lead = min(cfg.max_lead_s, dist_m / v_app)
        if abs(new_lead - lead_s) < 5e-3:
            lead_s = new_lead
            break
        lead_s = 0.5 * lead_s + 0.5 * new_lead

    # Final evaluation at converged lead time
    raw_final = [p_now[i] + float(target_vel_m_s[i]) * lead_s for i in range(3)]
    final_xyz, was_clamped = clamp_workspace_xyz(raw_final, cfg.z_floor_min_m)
    if was_clamped:
        # Check if raw target drifted far outside the workspace
        drift = math.dist(raw_final, final_xyz)
        if drift > 0.08:
            return InterceptSolution(
                feasible=False,
                reason="intercept_out_of_workspace",
                intercept_xyz_m=final_xyz,
                lead_time_s=round(lead_s, 4),
                target_speed_m_s=round(speed, 4),
                clamped_workspace=True,
            )

    return InterceptSolution(
        feasible=True,
        reason="ok",
        intercept_xyz_m=final_xyz,
        lead_time_s=round(lead_s, 4),
        target_speed_m_s=round(speed, 4),
        clamped_workspace=was_clamped,
    )


@dataclass
class DynamicGraspStepResult:
    phase: str
    target_joints_7: list[float] | None
    intercept: InterceptSolution | None
    tcp_error_m: float | None = None
    abort_reason: str | None = None
    done: bool = False


class DynamicGraspPlanner:
    """Closed-loop dynamic grasping state machine with lead compensation."""

    def __init__(self, kin: B601Kinematics, cfg: DynamicGraspConfig | None = None) -> None:
        self.kin = kin
        self.cfg = cfg or DynamicGraspConfig()
        self.estimator = TargetMotionEstimator(self.cfg)
        self.phase: str = "IDLE"
        self.last_intercept: InterceptSolution | None = None
        self.last_error_m: float | None = None
        self.abort_reason: str | None = None
        self._grasp_dwell_start: float | None = None
        self._release_dwell_start: float | None = None
        self._last_fresh_s: float | None = None
        self._holding: bool = False
        self._lift_xy: list[float] | None = None
        self.place_xyz_m: list[float] = [0.24, 0.18, 0.055]
        self._last_q6: list[float] | None = None

    def _effective_open(self) -> float:
        return 0.96 if self.cfg.contact else self.cfg.gripper_open

    def _effective_closed(self) -> float:
        return 0.28 if self.cfg.contact else self.cfg.gripper_closed

    def _effective_standoff(self) -> float:
        return 0.047 if self.cfg.contact else self.cfg.standoff_z_m

    def reset(self, place_xyz_m: Sequence[float] | None = None, now_s: float | None = None) -> None:
        self.estimator.reset()
        self.phase = "SEARCH"
        self.last_intercept = None
        self.last_error_m = None
        self.abort_reason = None
        self._grasp_dwell_start = None
        self._release_dwell_start = None
        self._last_fresh_s = time.monotonic() if now_s is None else float(now_s)
        self._holding = False
        self._lift_xy = None
        self._last_q6 = None
        if place_xyz_m is not None:
            self.place_xyz_m, _ = clamp_workspace_xyz(place_xyz_m, self.cfg.z_floor_min_m)

    def observe_target(
        self,
        xyz_m: Sequence[float],
        velocity_m_s: Sequence[float] | None = None,
        timestamp_s: float | None = None,
        track_id: int | None = None,
        source: str = "manual",
    ) -> TargetEstimate:
        return self.estimator.update(
            xyz_m=xyz_m,
            velocity_m_s=velocity_m_s,
            timestamp_s=timestamp_s,
            track_id=track_id,
            source=source,
        )

    def _solve_ik(self, target_xyz_m: Sequence[float], q_cur_6: Sequence[float], grip: float) -> list[float]:
        seed = np.asarray(self._last_q6 if self._last_q6 is not None else q_cur_6[:6], dtype=np.float64)
        ik = self.kin.inverse_kinematics(
            target_xyz=list(target_xyz_m),
            target_rpy=[np.pi, 0.0, 0.0] if self.cfg.contact else None,
            q_init=seed,
            max_iter=max(self.cfg.ik_max_iter, 90) if self.cfg.contact else self.cfg.ik_max_iter,
            pos_tol=min(self.cfg.ik_pos_tol_m, 1e-3) if self.cfg.contact else self.cfg.ik_pos_tol_m,
        )
        q6 = [float(v) for v in ik.q[:6]]
        self._last_q6 = q6
        return q6 + [float(grip)]

    def step(
        self,
        q_cur_6: Sequence[float],
        tcp_xyz_m: Sequence[float],
        grasped: bool = False,
        now_s: float | None = None,
    ) -> DynamicGraspStepResult:
        now = time.monotonic() if now_s is None else float(now_s)
        plc, _ = clamp_workspace_xyz(self.place_xyz_m, self.cfg.z_floor_min_m)
        standoff = self._effective_standoff()
        g_open = self._effective_open()
        g_closed = self._effective_closed()

        if self.phase in ("IDLE", "DONE", "ABORT"):
            return DynamicGraspStepResult(
                phase=self.phase,
                target_joints_7=None,
                intercept=self.last_intercept,
                tcp_error_m=self.last_error_m,
                abort_reason=self.abort_reason,
                done=True,
            )

        if grasped:
            self._holding = True

        # Post-grasp transport phases do not require live moving target updates
        if self._holding or self.phase in ("LIFT", "CARRY_TO_PLACE", "LOWER_PLACE", "RELEASE"):
            plc_above = [plc[0], plc[1], plc[2] + standoff]
            if self.phase in ("SEARCH", "TRACK_INTERCEPT", "DESCEND", "GRASP"):
                self.phase = "LIFT"
                self._lift_xy = [float(tcp_xyz_m[0]), float(tcp_xyz_m[1])]

            if self.phase == "LIFT":
                lx, ly = self._lift_xy if self._lift_xy is not None else (float(tcp_xyz_m[0]), float(tcp_xyz_m[1]))
                target_xyz = [lx, ly, max(self.cfg.z_floor_min_m, plc[2]) + standoff]
                grip = g_closed
                if float(tcp_xyz_m[2]) >= plc[2] + standoff - self.cfg.z_place_tol_m:
                    if self.cfg.contact and not grasped:
                        self.phase = "ABORT"
                        self.abort_reason = "grasp_slip"
                        self._holding = False
                        joints = self._solve_ik(target_xyz, q_cur_6, g_open)
                        err = math.dist(tcp_xyz_m, target_xyz)
                        self.last_error_m = err
                        return DynamicGraspStepResult(
                            phase="ABORT",
                            target_joints_7=joints,
                            intercept=self.last_intercept,
                            tcp_error_m=round(err, 4),
                            abort_reason=self.abort_reason,
                            done=True,
                        )
                    self.phase = "CARRY_TO_PLACE"
            elif self.phase == "CARRY_TO_PLACE":
                target_xyz = plc_above
                grip = g_closed
                xy_err = math.hypot(float(tcp_xyz_m[0]) - plc[0], float(tcp_xyz_m[1]) - plc[1])
                if self.cfg.contact and not grasped:
                    self.phase = "ABORT"
                    self.abort_reason = "grasp_slip"
                    self._holding = False
                    joints = self._solve_ik(target_xyz, q_cur_6, g_open)
                    err = math.dist(tcp_xyz_m, target_xyz)
                    self.last_error_m = err
                    return DynamicGraspStepResult(
                        phase="ABORT",
                        target_joints_7=joints,
                        intercept=self.last_intercept,
                        tcp_error_m=round(err, 4),
                        abort_reason=self.abort_reason,
                        done=True,
                    )
                if xy_err <= self.cfg.xy_place_tol_m:
                    self.phase = "LOWER_PLACE"
            elif self.phase == "LOWER_PLACE":
                target_xyz = plc
                grip = g_closed
                z_err = abs(float(tcp_xyz_m[2]) - plc[2])
                if z_err <= self.cfg.z_place_tol_m:
                    self.phase = "RELEASE"
                    self._release_dwell_start = now
            else:  # RELEASE
                target_xyz = plc
                grip = g_open
                if self._release_dwell_start is None:
                    self._release_dwell_start = now
                if now - self._release_dwell_start >= self.cfg.release_dwell_s:
                    self.phase = "DONE"
                    self._holding = False
                    joints = self._solve_ik(target_xyz, q_cur_6, grip)
                    err = math.dist(tcp_xyz_m, target_xyz)
                    self.last_error_m = err
                    return DynamicGraspStepResult(
                        phase="DONE",
                        target_joints_7=joints,
                        intercept=self.last_intercept,
                        tcp_error_m=round(err, 4),
                        done=True,
                    )

            joints = self._solve_ik(target_xyz, q_cur_6, grip)
            err = math.dist(tcp_xyz_m, target_xyz)
            self.last_error_m = err
            return DynamicGraspStepResult(
                phase=self.phase,
                target_joints_7=joints,
                intercept=self.last_intercept,
                tcp_error_m=round(err, 4),
            )

        # Pre-grasp moving-target tracking & intercept phases
        if not self.estimator.is_fresh(now):
            if self._last_fresh_s is not None and (now - self._last_fresh_s) > self.cfg.target_timeout_s:
                self.phase = "ABORT"
                self.abort_reason = "target_timeout"
                return DynamicGraspStepResult(
                    phase="ABORT",
                    target_joints_7=None,
                    intercept=self.last_intercept,
                    abort_reason=self.abort_reason,
                    done=True,
                )
            self.phase = "SEARCH"
            return DynamicGraspStepResult(
                phase="SEARCH",
                target_joints_7=None,
                intercept=self.last_intercept,
            )

        self._last_fresh_s = now
        est = self.estimator.estimate
        assert est is not None
        obs_age_s = max(0.0, now - est.timestamp_s)

        intercept = predict_intercept(
            tcp_xyz_m=tcp_xyz_m,
            target_xyz_m=est.xyz_m,
            target_vel_m_s=est.velocity_m_s,
            cfg=self.cfg,
            obs_age_s=obs_age_s,
        )
        self.last_intercept = intercept
        if not intercept.feasible:
            self.phase = "ABORT"
            self.abort_reason = intercept.reason
            return DynamicGraspStepResult(
                phase="ABORT",
                target_joints_7=None,
                intercept=intercept,
                abort_reason=intercept.reason,
                done=True,
            )

        pred = intercept.intercept_xyz_m
        xy_err = math.hypot(float(tcp_xyz_m[0]) - pred[0], float(tcp_xyz_m[1]) - pred[1])
        z_err = abs(float(tcp_xyz_m[2]) - pred[2])

        if self.phase == "SEARCH":
            self.phase = "TRACK_INTERCEPT"

        if self.phase == "TRACK_INTERCEPT":
            target_xyz = [pred[0], pred[1], min(WORKSPACE_Z_MAX_M, pred[2] + standoff)]
            grip = g_open
            if xy_err <= self.cfg.xy_track_tol_m:
                self.phase = "DESCEND"
        elif self.phase == "DESCEND":
            if xy_err > self.cfg.xy_track_tol_m * 2.2:
                self.phase = "TRACK_INTERCEPT"
                target_xyz = [pred[0], pred[1], min(WORKSPACE_Z_MAX_M, pred[2] + standoff)]
            else:
                target_xyz = [pred[0], pred[1], pred[2]]
            grip = g_open
            if xy_err <= self.cfg.xy_track_tol_m and z_err <= self.cfg.z_grasp_tol_m:
                self.phase = "GRASP"
                self._grasp_dwell_start = now
                grip = g_closed
        else:  # GRASP
            grip = g_closed
            if self.cfg.contact:
                # In contact physics, dwell while closing jaws, then gently lift to probe force feedback
                dwell = 0.0 if self._grasp_dwell_start is None else (now - self._grasp_dwell_start)
                if dwell >= self.cfg.grasp_dwell_s:
                    target_xyz = [pred[0], pred[1], min(WORKSPACE_Z_MAX_M, pred[2] + standoff)]
                else:
                    target_xyz = [pred[0], pred[1], pred[2]]
                if grasped:
                    self._holding = True
                    self.phase = "LIFT"
                elif dwell >= self.cfg.slip_abort_s:
                    self.phase = "ABORT"
                    self.abort_reason = "grasp_slip"
                    joints = self._solve_ik(target_xyz, q_cur_6, g_open)
                    err = math.dist(tcp_xyz_m, target_xyz)
                    self.last_error_m = err
                    return DynamicGraspStepResult(
                        phase="ABORT",
                        target_joints_7=joints,
                        intercept=intercept,
                        tcp_error_m=round(err, 4),
                        abort_reason=self.abort_reason,
                        done=True,
                    )
            else:
                target_xyz = [pred[0], pred[1], pred[2]]
                if grasped:
                    self._holding = True
                    self.phase = "LIFT"
                elif self._grasp_dwell_start is not None and (now - self._grasp_dwell_start) >= self.cfg.grasp_dwell_s:
                    self._holding = True
                    self.phase = "LIFT"

        joints = self._solve_ik(target_xyz, q_cur_6, grip)
        err = math.dist(tcp_xyz_m, target_xyz)
        self.last_error_m = err
        return DynamicGraspStepResult(
            phase=self.phase,
            target_joints_7=joints,
            intercept=intercept,
            tcp_error_m=round(err, 4),
        )

    def status(self, active: bool = False) -> dict[str, Any]:
        est = self.estimator.estimate
        inc = self.last_intercept
        return {
            "active": active,
            "phase": self.phase,
            "abort_reason": self.abort_reason,
            "place_xyz_m": [round(v, 4) for v in self.place_xyz_m],
            "target_xyz_m": [round(v, 4) for v in est.xyz_m] if est is not None else None,
            "target_vel_m_s": [round(v, 4) for v in est.velocity_m_s] if est is not None else None,
            "target_speed_m_s": round(est.speed_m_s(), 4) if est is not None else 0.0,
            "target_track_id": est.track_id if est is not None else None,
            "target_source": est.source if est is not None else None,
            "intercept_xyz_m": [round(v, 4) for v in inc.intercept_xyz_m] if inc is not None else None,
            "lead_time_s": inc.lead_time_s if inc is not None else 0.0,
            "intercept_feasible": inc.feasible if inc is not None else None,
            "tcp_error_m": self.last_error_m,
        }

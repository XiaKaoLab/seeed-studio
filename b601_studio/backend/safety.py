# Per-axis MIT safety filtering and runtime interlocks.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Runtime Safety Interlocks, Soft Limits, Slew-Rate Limiting, and CAN Watchdog.

Enforces the B601-RS Balanced-Strict safety specification defined in AGENTS.md:
  - SAFE_DEBUG (default): 50% torque limit (RS-06 <= 18 Nm, RS-00 <= 7 Nm), 1.5 rad/s max speed, 60% Kp
  - FULL_POWER (explicit unlock): 100% rated torque (36/14 Nm), 4.0 rad/s max speed, 100% Kp
  - 3-degree soft-limit inset on every revolute joint
  - Thermal warning >= 65 C, automatic E-STOP trip >= 75 C
  - Any single-motor fault immediately trips full-arm E-STOP
  - CAN Watchdog: >= 3 consecutive missed replies or > 50 ms silence trips E-STOP
  - SET_ZERO_POSITION blocked unless motor is in RESET (disabled) state
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Any

from .config import (
    B601_RS_JOINTS,
    COLLISION_THRESH_RS00_NM,
    COLLISION_THRESH_RS06_NM,
    DEFAULT_TABLE_Z_MIN_M,
    JointSpec,
    SOFT_LIMIT_MARGIN_RAD,
    TEMP_TRIP_C,
    TEMP_WARN_C,
    WATCHDOG_MAX_MISSED,
    WATCHDOG_TIMEOUT_S,
)
from .protocol import MODEL_LIMITS
from .protocol.robstride import CanFrame, decode_mit_frame


class SafetyProfile(str, Enum):
    SAFE_DEBUG = "SAFE_DEBUG"
    FULL_POWER = "FULL_POWER"


@dataclass(frozen=True)
class ProfileLimits:
    profile: SafetyProfile
    label: str
    torque_scale: float
    max_joint_vel: float   # rad/s
    kp_scale: float


PROFILE_TABLE: dict[SafetyProfile, ProfileLimits] = {
    SafetyProfile.SAFE_DEBUG: ProfileLimits(
        profile=SafetyProfile.SAFE_DEBUG,
        label="安全限幅 50%",
        torque_scale=0.50,
        max_joint_vel=1.50,
        kp_scale=0.60,
    ),
    SafetyProfile.FULL_POWER: ProfileLimits(
        profile=SafetyProfile.FULL_POWER,
        label="全功率模式",
        torque_scale=1.00,
        max_joint_vel=4.00,
        kp_scale=1.00,
    ),
}


@dataclass(slots=True)
class FilteredMitCommand:
    q_cmd: float
    dq_cmd: float
    kp: float
    kd: float
    tau_ff: float
    clamped_limit: bool = False
    clamped_velocity: bool = False


def _bounded(value: float, low: float, high: float) -> float:
    """Fast path for in-range commands, preserving the original saturation rules."""
    if low <= value <= high:
        return value
    return max(low, min(high, value))


class SafetyGuard:
    """Stateful safety monitor & command filter for the B601-RS arm."""

    def __init__(self, profile: SafetyProfile = SafetyProfile.SAFE_DEBUG) -> None:
        self.profile: SafetyProfile = profile
        # JointSpec is frozen. Keep one entry per axis and refresh on profile changes.
        self._bounds: dict[int, tuple[JointSpec, ProfileLimits, float, float, float, float, float]] = {}
        self.last_trip_reason: str | None = None
        self.warnings: list[str] = []
        self._missed_frames: dict[int, int] = {j.can_id: 0 for j in B601_RS_JOINTS}
        self._last_rx_ts: dict[int, float] = {j.can_id: time.monotonic() for j in B601_RS_JOINTS}
        self._active_since: float | None = None

        # Workspace floor Z-fence & external-torque collision observer
        self.z_fence_enabled: bool = True
        self.table_z_min_m: float = DEFAULT_TABLE_Z_MIN_M
        self.z_fence_active: bool = False

        self.collision_guard_enabled: bool = True
        self.collision_sensitivity: float = 1.0  # 0.5 (loose) .. 2.0 (sensitive)
        self.collision_reflex: str = "GRAVITY_COMP"  # "GRAVITY_COMP" or "ESTOP"
        self.last_collision_info: str | None = None
        self._collision_streak: int = 0

    @property
    def limits(self) -> ProfileLimits:
        return PROFILE_TABLE[self.profile]

    def set_profile(self, profile: SafetyProfile) -> ProfileLimits:
        self.profile = profile
        return self.limits

    def mark_active(self, now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        self._active_since = ts
        self.last_trip_reason = None
        for cid in self._missed_frames:
            self._missed_frames[cid] = 0
            self._last_rx_ts[cid] = ts

    def mark_idle(self) -> None:
        self._active_since = None
        for cid in self._missed_frames:
            self._missed_frames[cid] = 0

    def soft_limits(self, spec: JointSpec) -> tuple[float, float]:
        if spec.is_gripper:
            return (spec.lower, spec.upper)
        lo = spec.lower + SOFT_LIMIT_MARGIN_RAD
        hi = spec.upper - SOFT_LIMIT_MARGIN_RAD
        if lo >= hi:
            return (spec.lower, spec.upper)
        return (lo, hi)

    def max_torque_for(self, spec: JointSpec) -> float:
        if spec.is_gripper:
            return spec.max_effort  # Gripper always force-limited to 3.5 Nm
        return spec.max_effort * self.limits.torque_scale

    def jog_effort_allowed(self, spec: JointSpec, frame: CanFrame,
                           position_rad: float, velocity_rad_s: float) -> bool:
        """Check the quantized MIT reference at the last measured motor state only."""
        cmd = decode_mit_frame(frame, spec.motor_model)
        effort_nm = (cmd.kp * (cmd.position - position_rad)
                     + cmd.kd * (cmd.velocity - velocity_rad_s) + cmd.torque)
        return (self.profile == SafetyProfile.SAFE_DEBUG and cmd.device_id == spec.can_id
                and math.isfinite(effort_nm) and abs(effort_nm) <= self.max_torque_for(spec))

    def max_kp_for(self, spec: JointSpec) -> float:
        base_kp = 180.0 if spec.motor_model == "rs-06" else 60.0
        return min(MODEL_LIMITS[spec.motor_model].kp, base_kp * self.limits.kp_scale)

    def filter_mit_command(
        self,
        spec: JointSpec,
        q_prev: float,
        q_des: float,
        dq_des: float,
        kp: float,
        kd: float,
        tau_ff: float,
        dt: float,
    ) -> FilteredMitCommand:
        lim = self.limits
        bounds = self._bounds.get(spec.can_id)
        if bounds is None or bounds[0] is not spec or bounds[1] is not lim:
            lo, hi = self.soft_limits(spec)
            bounds = (spec, lim, lo, hi, self.max_kp_for(spec),
                      MODEL_LIMITS[spec.motor_model].kd, self.max_torque_for(spec))
            self._bounds[spec.can_id] = bounds
        _, _, lo, hi, max_kp, max_kd, max_tau = bounds

        clamped_limit = (q_des < lo) or (q_des > hi)
        q_target = _bounded(q_des, lo, hi)

        # Slew-rate limiter: prevents sudden position jumps on real hardware
        clamped_velocity = False
        if not spec.is_gripper and dt > 0.0:
            max_step = lim.max_joint_vel * dt
            delta = q_target - q_prev
            if abs(delta) > max_step:
                q_target = q_prev + math.copysign(max_step, delta)
                clamped_velocity = True

        max_v = 2.0 if spec.is_gripper else lim.max_joint_vel
        dq_cmd = _bounded(dq_des, -max_v, max_v)
        kp_cmd = _bounded(kp, 0.0, max_kp)
        kd_cmd = _bounded(kd, 0.0, max_kd)
        tau_cmd = _bounded(tau_ff, -max_tau, max_tau)

        return FilteredMitCommand(
            q_target, dq_cmd, kp_cmd, kd_cmd, tau_cmd, clamped_limit, clamped_velocity
        )

    def check_zeroing_allowed(self, can_id: int, motor_mode: str) -> None:
        if motor_mode != "RESET":
            raise PermissionError(
                f"安全锁拦截：ID {can_id} 当前处于 {motor_mode} 运行态，请先失能电机后再执行设零 (Type 6)"
            )

    def feedback_timeout(self, now: float, can_id: int | None = None) -> str | None:
        """Observe the previous receive deadline without refreshing it."""
        if self._active_since is None:
            return None
        axis = can_id if can_id is not None else min(self._last_rx_ts, key=self._last_rx_ts.__getitem__)
        last = self._last_rx_ts[axis]
        if now > last + WATCHDOG_TIMEOUT_S:
            self.last_trip_reason = (
                f"CAN 通信超时：ID {axis} 静默 {(now-last)*1000:.1f} ms "
                f"(> {WATCHDOG_TIMEOUT_S*1000:g} ms)"
            )
            return self.last_trip_reason
        return None

    def evaluate_motor_health(
        self,
        can_id: int,
        temperature: float,
        faults: list[str],
        received_reply: bool,
        now: float | None = None,
        is_active: bool = True,
    ) -> str | None:
        """Evaluate thermal, fault, and CAN watchdog health. Returns trip reason or None."""
        ts = now if now is not None else time.monotonic()

        if not received_reply and is_active:
            self._missed_frames[can_id] = self._missed_frames.get(can_id, 0) + 1

        if faults:
            reason = f"单轴故障联锁：ID {can_id} 触发 {', '.join(faults)}"
            self.last_trip_reason = reason
            return reason

        if temperature >= TEMP_TRIP_C:
            reason = f"过温保护停机：ID {can_id} 温度达 {temperature:.1f}°C (≥ {TEMP_TRIP_C:.0f}°C)"
            self.last_trip_reason = reason
            return reason

        if is_active:
            if self._missed_frames[can_id] >= WATCHDOG_MAX_MISSED:
                reason = f"CAN 看门狗触发：ID {can_id} 连续丢包 {self._missed_frames[can_id]} 帧"
                self.last_trip_reason = reason
                return reason
            reason = self.feedback_timeout(ts, can_id)
            if reason:
                return reason

        if received_reply:
            self._missed_frames[can_id] = 0
            self._last_rx_ts[can_id] = ts
        return None

    def refresh_warnings(self, joint_temps: list[tuple[int, float]]) -> list[str]:
        warns: list[str] = []
        for can_id, temp in joint_temps:
            if temp >= TEMP_WARN_C:
                warns.append(f"ID {can_id} 温度偏高 ({temp:.1f}°C)")
        if self.z_fence_active:
            warns.append(f"触发桌面电子围栏 (Z ≥ {self.table_z_min_m * 1000.0:.0f} mm)")
        self.warnings = warns
        return warns

    def clamp_cartesian_z(self, z_m: float) -> tuple[float, bool]:
        """Clamp target Cartesian Z above the virtual table fence when enabled."""
        if self.z_fence_enabled and z_m < self.table_z_min_m:
            return self.table_z_min_m, True
        return z_m, False

    def compute_z_fence_force_n(self, z_m: float, vz_m_s: float) -> float:
        """Compute upward repulsive virtual wall force (Newtons) if TCP dips below Z-fence."""
        if not self.z_fence_enabled:
            self.z_fence_active = False
            return 0.0
        penetration = self.table_z_min_m - z_m
        if penetration > 0.0:
            self.z_fence_active = True
            # Stiff upward virtual cushion + damping against downward velocity
            f_up = 900.0 * penetration - 45.0 * min(0.0, vz_m_s)
            return min(80.0, max(0.0, f_up))
        self.z_fence_active = False
        return 0.0

    def evaluate_collision(
        self,
        tau_ext_6_nm: list[float],
        dq_6_rad_s: list[float],
        enabled_now: bool = True,
    ) -> str | None:
        """Detect unexpected external collision from filtered torque residuals.

        Requires 4 consecutive ticks (~20 ms @ 200 Hz) above threshold to reject spikes.
        """
        if not self.collision_guard_enabled or not enabled_now:
            self._collision_streak = 0
            return None

        scale = max(0.4, min(2.5, self.collision_sensitivity))
        hit_detail: str | None = None
        for i in range(6):
            spec = B601_RS_JOINTS[i]
            base_th = COLLISION_THRESH_RS06_NM if spec.motor_model == "rs-06" else COLLISION_THRESH_RS00_NM
            # Allow slightly higher residual during fast intentional motion
            speed_margin = 0.8 * abs(dq_6_rad_s[i])
            thresh = (base_th / scale) + speed_margin
            if abs(tau_ext_6_nm[i]) > thresh:
                hit_detail = (
                    f"碰撞检测触发：J{spec.can_id} 外力残差 {tau_ext_6_nm[i]:+.2f} Nm "
                    f"(阈值 ±{thresh:.1f} Nm)"
                )
                break

        if hit_detail is not None:
            self._collision_streak += 1
            if self._collision_streak >= 4:
                self._collision_streak = 0
                self.last_collision_info = hit_detail
                return hit_detail
        else:
            self._collision_streak = 0
        return None

    def status_dict(self) -> dict[str, Any]:
        lim = self.limits
        max_missed = max(self._missed_frames.values(), default=0)
        return {
            "profile": lim.profile.value,
            "profile_label": lim.label,
            "torque_scale": lim.torque_scale,
            "max_joint_vel": lim.max_joint_vel,
            "kp_scale": lim.kp_scale,
            "soft_limit_margin_deg": round(math.degrees(SOFT_LIMIT_MARGIN_RAD), 1),
            "temp_warn_c": TEMP_WARN_C,
            "temp_trip_c": TEMP_TRIP_C,
            "watchdog_timeout_ms": round(WATCHDOG_TIMEOUT_S * 1000.0, 1),
            "watchdog_ok": max_missed < WATCHDOG_MAX_MISSED and (self.last_trip_reason is None),
            "max_missed_frames": max_missed,
            "warnings": list(self.warnings),
            "last_trip_reason": self.last_trip_reason,
            "z_fence_enabled": self.z_fence_enabled,
            "table_z_min_mm": round(self.table_z_min_m * 1000.0, 1),
            "z_fence_active": self.z_fence_active,
            "collision_guard_enabled": self.collision_guard_enabled,
            "collision_sensitivity": round(self.collision_sensitivity, 2),
            "collision_reflex": self.collision_reflex,
            "last_collision_info": self.last_collision_info,
        }

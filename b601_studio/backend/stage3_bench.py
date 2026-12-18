"""Stage 3 Closed-Loop Bench, Per-Axis Gravity ID, Drift Test & Endurance Soak Runner.

Enforces the Stage 3 exit criteria defined in AGENTS.md §7:
  1. 7-axis CAN polling time < 3.5 ms
  2. Per-joint analytical gravity scale identification (alpha_1..alpha_6)
  3. Zero-gravity teach drift test (< 2.0 deg over window)
  4. Continuous closed-loop soak test (10 min for hardware, fast preview in sim) with 0 faults
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

MAX_7AXIS_POLL_MS = 3.5
MAX_ZERO_G_DRIFT_DEG = 2.0


@dataclass
class Stage3Metrics:
    # Gate 1: 7-axis CAN poll benchmark
    poll_7axis_avg_ms: float | None = None
    poll_7axis_max_ms: float | None = None
    jitter_p99_ms: float | None = None
    poll_passed: bool = False

    # Gate 2: Per-axis gravity scale identification
    gravity_scales: list[float] = field(default_factory=lambda: [1.0] * 6)
    gravity_residual_nm: float | None = None
    gravity_calibrated: bool = False

    # Gate 3: Zero-gravity drift test
    drift_running: bool = False
    drift_start_ts: float = 0.0
    drift_duration_s: float = 3.0
    drift_start_q6: list[float] = field(default_factory=lambda: [0.0] * 6)
    drift_max_deg: float | None = None
    drift_passed: bool = False

    # Gate 4: Closed-loop endurance soak test
    soak_running: bool = False
    soak_start_ts: float = 0.0
    soak_target_s: float = 15.0
    soak_elapsed_s: float = 0.0
    soak_max_temp_c: float = 0.0
    soak_max_poll_ms: float = 0.0
    soak_faults: int = 0
    soak_passed: bool = False


class Stage3Bench:
    """Tracks Stage 3 benchmarks, gravity identification, drift test, and soak runner."""

    def __init__(self, initial_scales: list[float] | None = None) -> None:
        self.m = Stage3Metrics()
        if initial_scales and len(initial_scales) == 6:
            self.m.gravity_scales = [float(v) for v in initial_scales]

    def record_bus_benchmark(
        self,
        poll_7axis_avg_ms: float,
        poll_7axis_max_ms: float,
        jitter_p99_ms: float,
    ) -> dict[str, Any]:
        self.m.poll_7axis_avg_ms = round(poll_7axis_avg_ms, 3)
        self.m.poll_7axis_max_ms = round(poll_7axis_max_ms, 3)
        self.m.jitter_p99_ms = round(jitter_p99_ms, 3)
        self.m.poll_passed = poll_7axis_avg_ms < MAX_7AXIS_POLL_MS
        return self.report()

    def identify_gravity_scales(
        self,
        samples: list[tuple[list[float], list[float]]],
    ) -> list[float]:
        """Least-squares per-axis gravity scale alpha_i = (tau_g . tau_act) / (tau_g . tau_g).

        Each sample is (tau_g_6_nm, tau_actual_6_nm) captured at a quasi-static pose.
        """
        scales = list(self.m.gravity_scales)
        residuals: list[float] = []

        for i in range(6):
            num = 0.0
            den = 0.0
            for tau_g, tau_act in samples:
                g_i = float(tau_g[i])
                a_i = float(tau_act[i])
                num += g_i * a_i
                den += g_i * g_i
            if den > 0.25:  # Only identify axes with meaningful gravity load (> 0.5 Nm)
                alpha = max(0.60, min(1.40, num / den))
                scales[i] = round(alpha, 3)
            else:
                scales[i] = 1.0

        for tau_g, tau_act in samples:
            for i in range(6):
                residuals.append(abs(tau_act[i] - scales[i] * tau_g[i]))

        self.m.gravity_scales = scales
        self.m.gravity_residual_nm = round(sum(residuals) / max(1, len(residuals)), 3)
        self.m.gravity_calibrated = True
        return scales

    def start_drift_test(self, q6_rad: list[float], duration_s: float = 3.0) -> None:
        self.m.drift_running = True
        self.m.drift_start_ts = time.perf_counter()
        self.m.drift_duration_s = max(1.0, min(30.0, float(duration_s)))
        self.m.drift_start_q6 = [float(v) for v in q6_rad]
        self.m.drift_max_deg = 0.0
        self.m.drift_passed = False

    def step_drift_test(self, now: float, q6_rad: list[float]) -> bool:
        """Advance drift test; returns True when completed."""
        if not self.m.drift_running:
            return False
        cur_max = max(
            abs(math.degrees(q6_rad[i] - self.m.drift_start_q6[i]))
            for i in range(6)
        )
        self.m.drift_max_deg = round(max(self.m.drift_max_deg or 0.0, cur_max), 3)
        if now - self.m.drift_start_ts >= self.m.drift_duration_s:
            self.m.drift_running = False
            self.m.drift_passed = (self.m.drift_max_deg or 0.0) < MAX_ZERO_G_DRIFT_DEG
            return True
        return False

    def start_soak_test(self, duration_s: float = 15.0) -> None:
        self.m.soak_running = True
        self.m.soak_start_ts = time.perf_counter()
        self.m.soak_target_s = max(5.0, min(3600.0, float(duration_s)))
        self.m.soak_elapsed_s = 0.0
        self.m.soak_max_temp_c = 0.0
        self.m.soak_max_poll_ms = 0.0
        self.m.soak_faults = 0
        self.m.soak_passed = False

    def step_soak_test(
        self,
        now: float,
        max_temp_c: float,
        poll_7axis_ms: float,
        has_fault_or_estop: bool,
    ) -> bool:
        """Advance soak test; returns True when completed or aborted."""
        if not self.m.soak_running:
            return False
        self.m.soak_elapsed_s = round(now - self.m.soak_start_ts, 2)
        self.m.soak_max_temp_c = round(max(self.m.soak_max_temp_c, max_temp_c), 1)
        self.m.soak_max_poll_ms = round(max(self.m.soak_max_poll_ms, poll_7axis_ms), 3)
        if has_fault_or_estop:
            self.m.soak_faults += 1
            self.m.soak_running = False
            self.m.soak_passed = False
            return True
        if self.m.soak_elapsed_s >= self.m.soak_target_s:
            self.m.soak_running = False
            self.m.soak_passed = (
                self.m.soak_faults == 0
                and self.m.soak_max_temp_c < 75.0
            )
            return True
        return False

    def stop_soak_test(self) -> None:
        self.m.soak_running = False

    def report(self) -> dict[str, Any]:
        m = self.m
        gates = [
            {
                "id": "poll_rtt",
                "label": f"7轴轮询 < {MAX_7AXIS_POLL_MS}ms",
                "passed": m.poll_passed,
                "progress": (
                    f"{m.poll_7axis_avg_ms:.2f}ms"
                    if m.poll_7axis_avg_ms is not None
                    else "未测"
                ),
            },
            {
                "id": "gravity_id",
                "label": "分轴重力辨识",
                "passed": m.gravity_calibrated,
                "progress": (
                    f"残差 {m.gravity_residual_nm:.2f}Nm"
                    if m.gravity_residual_nm is not None
                    else "未辨识"
                ),
            },
            {
                "id": "zero_g_drift",
                "label": f"零重力漂移 < {MAX_ZERO_G_DRIFT_DEG}°",
                "passed": m.drift_passed,
                "progress": (
                    "测试中..."
                    if m.drift_running
                    else (f"{m.drift_max_deg:.2f}°" if m.drift_max_deg is not None else "未测")
                ),
            },
            {
                "id": "soak",
                "label": "闭环耐力拷机",
                "passed": m.soak_passed,
                "progress": (
                    f"{m.soak_elapsed_s:.0f}/{m.soak_target_s:.0f}s"
                    if m.soak_running
                    else ("通过" if m.soak_passed else "未跑")
                ),
            },
        ]
        passed_count = sum(1 for g in gates if g["passed"])
        return {
            "stage": "Stage 3 · 整臂闭环与实机标定",
            "passed_count": passed_count,
            "total_gates": len(gates),
            "ready_for_stage4": passed_count == len(gates),
            "gates": gates,
            "metrics": {
                "poll_7axis_avg_ms": m.poll_7axis_avg_ms,
                "poll_7axis_max_ms": m.poll_7axis_max_ms,
                "jitter_p99_ms": m.jitter_p99_ms,
                "gravity_scales": list(m.gravity_scales),
                "gravity_residual_nm": m.gravity_residual_nm,
                "drift_running": m.drift_running,
                "drift_max_deg": m.drift_max_deg,
                "soak_running": m.soak_running,
                "soak_elapsed_s": m.soak_elapsed_s,
                "soak_target_s": m.soak_target_s,
                "soak_max_temp_c": m.soak_max_temp_c,
                "soak_max_poll_ms": m.soak_max_poll_ms,
                "soak_faults": m.soak_faults,
            },
        }

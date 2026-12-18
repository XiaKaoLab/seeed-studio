"""Unit tests for Stage 3 bus benchmark, gravity scale ID, zero-G drift, and soak runner."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.calibration import CalibrationStore
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.stage3_bench import Stage3Bench


def test_stage3_gravity_least_squares_identification():
    bench = Stage3Bench()
    # True scales [1.0, 1.15, 0.92, 1.08, 1.0, 1.0]
    tau_g = [0.0, -5.0, 6.0, 2.0, 0.1, 0.0]
    tau_act = [0.0, -5.0 * 1.15, 6.0 * 0.92, 2.0 * 1.08, 0.1, 0.0]
    scales = bench.identify_gravity_scales([(tau_g, tau_act)])
    assert math.isclose(scales[1], 1.15, abs_tol=1e-2)
    assert math.isclose(scales[2], 0.92, abs_tol=1e-2)
    assert math.isclose(scales[3], 1.08, abs_tol=1e-2)
    assert bench.m.gravity_calibrated is True


def test_stage3_full_gate_workflow_and_persistence(tmp_path):
    cal_path = tmp_path / "cal.json"
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=cal_path)
    try:
        # Warm up a few 200 Hz steps so CAN RTT & tau_actual settle
        now = time.perf_counter()
        for k in range(30):
            ctrl._step_once(now + k * 0.005, 0.005)

        # Gate 1: 7-axis CAN poll benchmark < 3.5 ms
        r1 = ctrl.run_stage3_benchmark()
        assert r1["gates"][0]["passed"] is True

        # Gate 2: Per-axis gravity ID & persistence
        r2 = ctrl.run_stage3_gravity_id()
        assert r2["gates"][1]["passed"] is True
        reloaded = CalibrationStore(path=cal_path)
        assert len(reloaded.gravity_scales) == 6

        # Gate 3: Zero-gravity drift test (fast simulated 1.0 s window)
        ctrl.start_stage3_drift_test(duration_s=1.0)
        t_start = ctrl.stage3.m.drift_start_ts
        for k in range(210):
            ctrl._step_once(t_start + k * 0.005, 0.005)
        assert ctrl.stage3.m.drift_running is False
        assert ctrl.stage3.m.drift_passed is True

        # Gate 4: Soak test (fast simulated 5.0 s window)
        ctrl.start_stage3_soak(duration_s=5.0)
        t_soak = ctrl.stage3.m.soak_start_ts
        ctrl.stage3.step_soak_test(t_soak + 5.1, max_temp_c=42.0, poll_7axis_ms=0.8, has_fault_or_estop=False)

        final = ctrl.get_stage3_status()
        assert final["passed_count"] == 4
        assert final["ready_for_stage4"] is True
    finally:
        ctrl.stop()

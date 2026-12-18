# Regression checks for bounded cycle profiling and stage attribution.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from b601_studio.backend.controller import B601Controller
from b601_studio.backend.cycle_profile import STAGES, WINDOW, summarize_cycles


def test_nearest_rank_and_actual_slowest_cycle() -> None:
    samples = [(0.0, 0.0001, *([0.0004] * 11))] * 98
    samples += [(0.0, 0.002, *([0.0025] * 11)), (0.0, 0.0002, *([0.006] * 11))]
    report = summarize_cycles(samples)
    assert report["total"]["p99_us"] == 2500
    assert report["worst_index"] == 99
    assert report["stages"]["lock"]["max_us"] == 2000
    assert report["stages"]["lock"]["worst_cycle_us"] == 200
    assert report["over_budget"] == 2
    assert report["over_period"] == 1
    assert max(report["peaks_us"]) == 6000
    assert summarize_cycles([])["count"] == 0


def test_bounded_profile_and_bus_reset(tmp_path: Path) -> None:
    ctrl = B601Controller(logs_dir=tmp_path)
    try:
        for _ in range(WINDOW + 5):
            ctrl._step_once(time.perf_counter(), 0.005)
        report = ctrl.cycle_profile()
        json.dumps(report, allow_nan=False)
        assert report["count"] == WINDOW
        assert len(report["peaks_us"]) == 100
        assert tuple(report["stages"]) == STAGES
        assert report["stages"]["can"]["mean_us"] > 0
        for key in ("mean_us", "worst_cycle_us"):
            assert sum(row[key] for row in report["stages"].values()) == pytest.approx(
                report["total"][key], abs=0.07
            )
        ctrl.switch_bus("virtual")
        assert ctrl.cycle_profile()["count"] == 0
        ctrl.disable_all()
        ctrl._step_once(time.perf_counter(), 0.005)
        assert ctrl.cycle_profile()["stages"]["can"]["max_us"] == 0
    finally:
        ctrl.stop()

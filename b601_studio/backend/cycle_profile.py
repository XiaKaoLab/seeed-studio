# 200 Hz cycle timing: aggregate immutable timestamp snapshots off the control thread.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .config import CONTROL_LOOP_HZ

WINDOW = int(5 * CONTROL_LOOP_HZ)
STEP_BUDGET_US = 1500
P99_BUDGET_US = 2000
STAGES = (
    "lock", "kinematics", "observer", "dynamics", "trajectory", "mit",
    "can", "decode", "physics", "record", "interlocks", "policy",
)


def summarize_cycles(samples: Sequence[tuple[float, ...]]) -> dict[str, Any]:
    """Nearest-rank percentiles and the actual slowest cycle, all in microseconds."""
    result: dict[str, Any] = {
        "count": len(samples),
        "capacity": WINDOW,
        "step_budget_us": STEP_BUDGET_US,
        "p99_budget_us": P99_BUDGET_US,
        "period_us": 1e6 / CONTROL_LOOP_HZ,
    }
    if not samples:
        return result
    stamps = np.asarray(samples, dtype=np.float64)
    parts = np.diff(stamps, axis=1) * 1e6
    total = (stamps[:, -1] - stamps[:, 0]) * 1e6
    worst = int(total.argmax())
    values = np.column_stack((total, parts))
    ranks = np.ceil(len(total) * np.array([0.5, 0.95, 0.99])).astype(int) - 1
    quantiles = np.sort(values, axis=0)[ranks]
    stats = np.vstack((values.mean(axis=0), quantiles, values.max(axis=0), values[worst]))
    fields = ("mean_us", "p50_us", "p95_us", "p99_us", "max_us", "worst_cycle_us")
    rows = [dict(zip(fields, col)) for col in stats.round(2).T.tolist()]
    # Retain spikes when compressing the chart to a maximum of 100 bins.
    stride = (len(total) + 99) // 100
    peaks = np.maximum.reduceat(total, np.arange(0, len(total), stride))
    result.update(
        duration_s=round(float(stamps[-1, -1] - stamps[0, 0]), 3),
        total=rows[0],
        stages=dict(zip(STAGES, rows[1:], strict=True)),
        over_budget=int(np.count_nonzero(total >= STEP_BUDGET_US)),
        over_period=int(np.count_nonzero(total >= result["period_us"])),
        worst_index=worst,
        peaks_us=peaks.round(1).tolist(),
        stride=stride,
    )
    return result

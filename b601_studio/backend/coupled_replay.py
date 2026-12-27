# Compare independent and inertia-shaped filters on SYNC7 and synthetic truth.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import csv
import json
from time import perf_counter_ns
from typing import Any

import numpy as np

from .axis_replay import OUT
from .coupled_filter import ArmFilter, Array, native_filter
from .t2can_sync import decode


def truth(t: float) -> Array:
    omega = np.arange(2., 8.)
    phase = t*omega + np.arange(6)
    q = .02*np.sin(phase)
    return np.concatenate((q, .02*omega*np.cos(phase), -q*omega**2))


def compare(coupled: bool, native: bool = False) -> dict[str, Any]:
    model = native_filter() if native else ArmFilter(coupled)
    step = 8*np.pi/65535
    errors, within, costs = [], [], []
    for i in range(1, 2101):
        tick = i*10000
        events = [(s, j+1, float(np.round(truth(s*1e-6)[j]/step)*step))
                  for j in range(6) for s in [tick-9000+j*1700]]
        start = perf_counter_ns()
        x, sd = model.update(tick, events)
        elapsed = (perf_counter_ns()-start)/1000
        if i > 100:
            costs.append(elapsed)
            error = (x-truth(tick*1e-6)).reshape(3, 6)
            errors.append(error)
            within.append(abs(error) <= 1.96*np.asarray(sd).reshape(3, 6))
    return dict(rms_q_v_a=np.sqrt(np.mean(np.square(errors), axis=(0, 2))).tolist(),
                coverage95_q_v_a=np.mean(within, axis=(0, 2)).tolist(),
                p50_p99_us=np.percentile(costs, [50, 99]).tolist())


def run(native: bool = True) -> dict[str, Any]:
    records = []
    peak = np.zeros(3)
    files = sorted(OUT.glob("sync7-[0-9]*.json"))
    if not files:
        raise ValueError("missing SYNC7 windows")
    for window, path in enumerate(files, 1):
        streams = decode(json.loads(path.read_text(encoding="utf8")))[:6]
        events = sorted((int(r["us"]), axis, r["q_rad"])
                        for axis, stream in enumerate(streams, 1) for r in stream)
        ref = ArmFilter()
        model = native_filter() if native else ref
        first = int(max(s[0]["us"] for s in streams))
        end = int(min(s[-1]["us"] for s in streams))
        cursor = 0
        for tick in range((first+9999)//10000*10000, end+1, 10000):
            begin = cursor
            while cursor < len(events) and events[cursor][0] <= tick:
                cursor += 1
            x, sd = model.update(tick, events[begin:cursor])
            if native:
                xr, sr = ref.update(tick, events[begin:cursor])
                peak = np.maximum(peak, [np.max(abs(x-xr)), np.max(abs(sd-sr)),
                                         np.max(abs(model.p-ref.p))])
                if not np.all(peak < 1e-9):
                    raise ValueError(f"native mismatch {peak}")
            for j in range(6):
                records.append(dict(window=window, target_us=tick, axis=j+1,
                                    age_us=tick-model.last[j], q_rad=x[j], v_rad_s=x[j+6],
                                    a_rad_s2=x[j+12], sigma_q_rad=sd[j],
                                    sigma_v_rad_s=sd[j+6], sigma_a_rad_s2=sd[j+12]))
    with (OUT/"coupled18.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return dict(windows=len(files), snapshots=len(records)//6,
                inertia="rust" if ref.kernel is not None else "python",
                max_abs_state_sd_cov=peak.tolist() if native else None,
                synthetic_native=compare(True, True) if native else None,
                synthetic_independent=compare(False), synthetic_coupled=compare(True))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--numpy", action="store_true", help="Use reference filter only")
    report = json.dumps(run(not parser.parse_args().numpy), indent=2)
    (OUT/"coupled18.json").write_text(report, encoding="utf8")
    print(report)


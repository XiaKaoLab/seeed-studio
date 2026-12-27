# Replay causal 100 Hz snapshots against board RX time and six-axis momentum.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import csv
import ctypes as ct
import json
from statistics import mean
from time import perf_counter_ns
from typing import Any

from .axis_replay import Sample, OUT, compile_bank
from .momentum import MomentumObserver
from .t2can_sync import decode


def run() -> dict[str, Any]:
    lib = compile_bank(OUT)
    observer = MomentumObserver()
    records = []
    ages = []
    waits = []
    costs = []
    for window, path in enumerate(sorted(OUT.glob("sync7-[0-9]*.json")), 1):
        streams = decode(json.loads(path.read_text(encoding="utf8")))
        bank = ct.create_string_buffer(lib.bank_bytes())
        observer.reset()
        latest, predicted = (Sample * 7)(), (Sample * 7)()
        indices = [0]*7
        torque = [0.]*7
        start = max(int(s[0]["us"]) for s in streams)
        end = min(int(s[-1]["us"]) for s in streams)
        for tick in range((start+9999)//10000*10000, end+1, 10000):
            wait = 0
            for i, stream in enumerate(streams):
                while indices[i] < len(stream) and stream[indices[i]]["us"] <= tick:
                    r = stream[indices[i]]
                    sample = Sample(i+1, int(r["us"]), r["q_rad"])
                    if not lib.observe(bank, ct.byref(sample), 1):
                        raise ValueError(path)
                    latest[i] = sample
                    torque[i] = r["tau_nm"]
                    indices[i] += 1
                if latest[i].us < tick:
                    # Only the retrospective interpolation baseline reads ahead.
                    wait = max(wait, int(stream[indices[i]]["us"])-tick)
            waits.append(wait)
            before = perf_counter_ns()
            valid = lib.predict7(latest, tick, predicted)
            costs.append((perf_counter_ns()-before)/1000)
            if not valid:
                raise ValueError("invalid snapshot")
            residual = observer.update(tick, [r.q_rad for r in predicted[:6]],
                                       [r.v_rad_s for r in predicted[:6]], torque[:6])
            for i, row in enumerate(predicted):
                ages.append(tick-row.us)
                records.append(dict(window=window, axis=i+1, target_us=tick, source_us=row.us,
                                    age_us=tick-row.us, q_rad=row.q_rad, v_rad_s=row.v_rad_s,
                                    a_rad_s2=row.a_rad_s2, held_tau_nm=torque[i],
                                    residual_nm=None if i==6 or residual is None else residual[i]))
    if not records:
        raise ValueError("missing SYNC7 windows")
    with (OUT/"causal7.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return dict(snapshots=len(costs), backend=observer.backend, mean_age_us=mean(ages),
                max_age_us=max(ages), mean_interpolation_wait_us=mean(waits),
                max_interpolation_wait_us=max(waits), prediction_p50_us=sorted(costs)[len(costs)//2],
                prediction_p99_us=sorted(costs)[(99*len(costs)-1)//100])


if __name__ == "__main__":
    report = json.dumps(run(), indent=2)
    (OUT/"causal7.json").write_text(report, encoding="utf8")
    print(report)

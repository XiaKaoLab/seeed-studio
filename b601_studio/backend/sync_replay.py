# Offline SYNC7 quality metrics and six-joint generalized momentum replay.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import csv
import json
from itertools import pairwise
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .config import LOGS_DIR
from .momentum import MomentumObserver
from .t2can_sync import align, decode


def summarize(files: list[Path], output: Path) -> dict[str, Any]:
    if not files:
        raise ValueError("Missing SYNC7 input")
    observer = MomentumObserver(grip=.5)
    samples = []
    aligned = []
    intervals: list[list[int]] = [[] for _ in range(7)]
    raw = []
    for window,path in enumerate(files,1):
        streams = decode(json.loads(path.read_text(encoding="utf8")))
        for axis,stream in enumerate(streams,1):
            intervals[axis-1].extend(int(b["us"]-a["us"]) for a,b in pairwise(stream))
            raw.extend(dict(window=window,axis=axis,**r) for r in stream)
        observer.reset()
        rows = align(streams)
        for i,row in enumerate(rows):
            aligned.append(dict(window=window,**row))
            q,v,tau = ([row[f"j{k}_{field}"] for k in range(1,7)]
                       for field in ("q_rad","v_rad_s","tau_nm"))
            residual = observer.update(int(row["us"]),q,v,tau)
            if residual is not None:
                samples.append(dict(window=window,index=i,us=row["us"],
                    **{f"j{k}_nm":float(r) for k,r in enumerate(residual,1)}))
    raw.sort(key=lambda r:(r["window"],r["us"]))
    for name,table in (("raw",raw),("aligned",aligned),("gmo",samples)):
        with (output/f"sync7-{name}.csv").open("w",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    stats = []
    for axis,gaps in enumerate(intervals,1):
        obs = [r for r in raw if r["axis"]==axis]
        item = dict(axis=axis,frames=len(obs),rate_hz=1e6/mean(gaps),max_gap_us=max(gaps),
                    peak_speed_rad_s=max(abs(r["v_rad_s"]) for r in obs),
                    max_temp_c=max(r["temp_c"] for r in obs),
                    torque_levels=len({r["tau_nm"] for r in obs}))
        if axis<=6:
            settled = [r[f"j{axis}_nm"] for r in samples if r["index"]>=10]
            item.update(gmo_mean_nm=mean(settled),gmo_sd_nm=stdev(settled))
        stats.append(item)
    return dict(files=[f.name for f in files],axes=stats,raw=len(raw),aligned=len(aligned),
                gmo_updates=len(samples),gmo_backend=observer.backend,
                mean_spread_us=mean(r["spread_us"] for r in aligned),
                peak_spread_us=max(r["spread_us"] for r in aligned),
                peak_abs_nearest_offset_us=max(abs(r[f"j{i}_offset_us"]) for r in aligned for i in range(1,8)),
                assumptions="Per-window board RX clock. Interpolation only. Raw angles assumed aligned. Fixed half grip, default friction. Residual is not contact force.")


if __name__=="__main__":
    root = LOGS_DIR/"t2can"
    report = summarize(sorted(root.glob("sync7-[0-9]*.json")),root)
    text = json.dumps(report,indent=2)
    (root/"sync7-report.json").write_text(text,encoding="utf8")
    print(text)

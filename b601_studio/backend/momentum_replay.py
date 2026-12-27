# Reproducible GMO validation and J6-only replay of archived PHY6 captures.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import csv
import json
import math
import time
from typing import Any

import numpy as np

from .config import LOGS_DIR
from .dynamics import DynamicsCompensator
from .kinematics.rnea import B601RNEA
from .momentum import MomentumObserver
from .t2can_speed import decode_imm_packets


def experiment() -> dict[str, Any]:
    """Compute motor torque independently from RNEA for a prescribed trajectory."""
    model = B601RNEA()
    obs = MomentumObserver()
    friction = DynamicsCompensator()
    omega = np.array([1.,1.3,1.6,2.,2.3,2.7])
    phase = np.arange(6)*.41
    load = np.array([.3,-.25,.2,-.15,.1,-.05])
    timings, outputs = [], []
    for i in range(301):
        angle = phase + i*.005*omega
        q = .22*np.sin(angle)
        v = .22*omega*np.cos(angle)
        a = -omega**2*q
        external = load if 100<=i<200 else np.zeros(6)
        motor = (np.array(model.inverse_dynamics(q,v,a))+friction.friction_torques(v)-external)
        start = time.perf_counter_ns()
        estimate = obs.update(i*5000,q,v,motor)
        timings.append((time.perf_counter_ns()-start)/1000)
        outputs.append(estimate)
    series = np.asarray(outputs[1:])
    ratio = series[99:199]/load
    return dict(backend=obs.backend,dt_ms=5,gain_per_s=60,load_nm=load.tolist(),
                plateau_nm=series[149:199].mean(axis=0).tolist(),
                t90_ms=[int(np.flatnonzero(column>=.90)[0])*5 for column in ratio.T],
                baseline_peak_nm=float(np.abs(series[:99]).max()),
                recovery_peak_nm=float(np.abs(series[249:]).max()),
                mean_us=float(np.mean(timings[1:])),p99_us=float(np.percentile(timings[1:],99)))


def main() -> None:
    root = LOGS_DIR/"t2can"
    observer = MomentumObserver(axes=(6,))
    records = []
    for path in sorted(root.glob("spd6-*.json")):
        cap = json.loads(path.read_text(encoding="utf8"))
        if cap.get("version")!="PHY6":
            continue
        rows = decode_imm_packets([bytes.fromhex(x) for x in cap["packets"]])
        if len(rows)!=40:
            raise ValueError("Incomplete PHY6 window")
        observer.reset()
        for i,r in enumerate(rows):
            q = cap["preflight_rad"][:5]+[r["q_rad"]]
            v = [0.]*5+[r["board_physical_rad_s"]]
            estimate = observer.update(int(r["q_us"]),q,v,[r["torque_nm"]])
            if estimate is not None:
                records.append(dict(file=path.name,index=i,q_us=r["q_us"],
                                    offset_us=r["q_us"]-r["report_us"],motor_nm=r["torque_nm"],
                                    gmo_nm=float(estimate[0])))
    report = dict(simulation=experiment(),phy6=None)
    if records:
        with (root/"gmo-j6.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        settled = [r["gmo_nm"] for r in records if r["index"]>=10]
        report["phy6"] = dict(windows=len(records)//39,valid=len(records),after_warmup=len(settled),
            mean_nm=float(np.mean(settled)),sd_nm=float(np.std(settled,ddof=1)),
            max_offset_us=max(r["offset_us"] for r in records),
            assumptions="J1-J5 fixed, aligned raw angles, half-open gripper, default friction, no payload. Unmodelled torque only.")
    text = json.dumps(report,indent=2)
    (root/"gmo-report.json").write_text(text)
    print(text)


if __name__=="__main__":
    main()

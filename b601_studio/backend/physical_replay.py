# Offline joint6 inverse-dynamics consistency check. No actuator interface.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import csv
import json
import math
from statistics import mean, stdev

from .config import LOGS_DIR
from .dynamics import DynamicsCompensator
from .kinematics.rnea import B601RNEA
from .t2can_speed import decode_imm_packets


def assess(model: B601RNEA, pose: list[float], rows: list[dict[str, float]],
           gripper_norm: float = .5) -> list[dict[str, float]]:
    """Screen a stationary wrist window assuming J1-J5 fixed and raw angles aligned."""
    if len(pose)!=7 or not all(map(math.isfinite,pose)) or not 0<=gripper_norm<=1:
        raise ValueError("Invalid reference pose")
    zero = [0.0]*6
    friction = DynamicsCompensator()
    output: list[dict[str,float]] = []
    for prev,row in zip(rows,rows[1:]):
        dt = (row["q_us"]-prev["q_us"])*1e-6
        if not 0<dt<.015:
            raise ValueError("Stale position")
        q = pose[:5]+[row["q_rad"]]
        v = row["board_physical_rad_s"]
        a = (v-prev["board_physical_rad_s"])/dt
        dq = [0.]*5+[v]
        ddq = [0.]*5+[a]
        gravity = model.inverse_dynamics(q,zero,zero,gripper_norm=gripper_norm)[5]
        rigid = model.inverse_dynamics(q,dq,ddq,gripper_norm=gripper_norm)[5]
        friction_nm = friction.friction_torques(dq)[5]
        predicted = rigid+friction_nm
        output.append(dict(**row,accel_rad_s2=a,gravity_nm=gravity,friction_nm=friction_nm,
                           inertia_and_coriolis_nm=rigid-gravity,predicted_nm=predicted,
                           residual_nm=row["torque_nm"]-predicted,
                           offset_us=row["q_us"]-row["report_us"]))
    return output


def main() -> None:
    root = LOGS_DIR/"t2can"
    model = B601RNEA()
    data = []
    files = []
    for path in sorted(root.glob("spd6-*.json")):
        cap = json.loads(path.read_text())
        if cap.get("version")!="PHY6":
            continue
        rows = decode_imm_packets([bytes.fromhex(s) for s in cap["packets"]])
        if len(rows)!=40:
            raise ValueError("Incomplete capture")
        files.append(path.name)
        data.extend(dict(window=len(files),**r) for r in assess(model,cap["preflight_rad"],rows))
    if not data:
        raise ValueError("No PHY6 windows")
    with (root/"phy6.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    result = {k:dict(avg=mean(r[k] for r in data),sd=stdev(r[k] for r in data),
                     peak_abs=max(abs(r[k]) for r in data)) for k in
              ("torque_nm","predicted_nm","gravity_nm","residual_nm","board_physical_rad_s",
               "board_imm_rad_s","temp_c","offset_us")}
    result.update(files=files,projected=sum(r["board_physical_rad_s"]!=r["board_imm_rad_s"] for r in data))
    text = json.dumps(result,indent=2)
    (root/"phy6.json").write_text(text)
    print(text)


if __name__=="__main__":
    main()

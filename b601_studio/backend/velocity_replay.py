# Compare compiled J6 observers against captured SPD6 frames and deterministic synthetic motion.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
import cmath
import random
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
from tempfile import TemporaryDirectory

from .t2can_speed import attach_estimates, attach_imm, decode, decode_imm_packets

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/t2can"
Row = dict[str, float]
METHODS = ("diff_rad_s", "ab_rad_s", "kf_rad_s", "adaptive_rad_s", "imm_rad_s", "physical_rad_s")


def replay(windows: list[list[Row]]) -> None:
    data = "".join("0 0\n" + "".join(f"{int(r['q_us'])} {r['q_rad']}\n" for r in w) for w in windows)
    with TemporaryDirectory() as tmp:
        exe = Path(tmp)/"velocity.exe"
        subprocess.run(["gcc","-std=c99","-O2","-Wall","-Werror","-I",str(ROOT/"firmware/t2can/src"),
                        str(ROOT/"tests/j6_velocity.c"),"-lm","-o",str(exe)],check=True)
        output = subprocess.run([str(exe)],input=data,text=True,capture_output=True,check=True).stdout
    for row, line in zip((r for w in windows for r in w),output.splitlines(),strict=True):
        fields = (*METHODS[1:4], "nis", "isolated", "imm_rad_s", "p_static", "p_cv", "p_ca", "physical_rad_s")
        row.update(zip(fields, map(float,line.split()), strict=True))


def motion(hz: float) -> list[Row]:
    # Clean 100 Hz input, step begins at t=1 s. Ignore first second for sine metrics.
    rows: list[Row] = []
    for i in range(501):
        t = i/100
        if hz:
            omega = 2*math.pi*hz
            q, v = .08*math.sin(omega*t)/omega, .08*math.cos(omega*t)
        else:
            q, v = .08*max(t-1,0), .08 if i>=100 else 0.
        rows.append(dict(q_us=(i+1)*10000, q_rad=q, truth=v,
                         diff_rad_s=(q-rows[-1]["q_rad"])*100 if rows else 0.))
    return rows


def benchmark(files: list[Path]) -> dict[str, object]:
    if not files:
        raise ValueError("No SPD6 captures")
    captures = [json.loads(p.read_text(encoding="utf8")) for p in files]
    windows = [decode_imm_packets([bytes.fromhex(s) for s in cap["packets"]]) if "packets" in cap else decode([s.encode() for s in cap["raw"]]) for cap in captures]
    for cap, window in zip(captures, windows, strict=True):
        if "estimates" in cap:
            attach_estimates(window, [s.encode() for s in cap["estimates"]])
        if cap.get("models"):
            attach_imm(window,[s.encode() for s in cap["models"]])
    if any(len(w)!=40 for w in windows):
        raise ValueError("Incomplete window")
    step, sine = motion(0), motion(2)
    replay(windows+[step,sine])
    paired = [r for w in windows for r in w[1:]]
    result: dict[str, object] = {"files":[p.name for p in files],"paired":len(paired)}
    for key in METHODS:
        vals = [r[key] for r in paired]
        phasor = sum(r[key]*cmath.exp(-2j*math.pi*2*i/100) for i,r in enumerate(sine[100:-1]))
        result[key] = dict(sine2hz_lag_ms=-cmath.phase(phasor)*1000/(4*math.pi),sd_rad_s=stdev(vals),peak_rad_s=max(map(abs,vals)),
            step90_ms=next((i-100)*10 for i in range(100,len(step)) if step[i][key]>=.072),
            sine2hz_rmse_rad_s=math.sqrt(mean((r[key]-r["truth"])**2 for r in sine[100:-1])))
    result["raw_trips"] = {k:sum(abs(r[k])>=.1 for w in windows for r in w)
                           for k in ("report_rad_s","mech_rad_s")}
    measured = [r for w in windows for r in w if "filter_cycles" in r]
    if measured:
        cycles = sorted(r["filter_cycles"] for r in measured if "diff_rad_s" in r)
        result["board"] = dict(samples=len(measured), mean_cycles=mean(cycles),
            p99_cycles=cycles[math.ceil(.99*len(cycles))-1], max_cycles=max(cycles),
            max_abs_error_rad_s={k:max(abs(r[k]-r["board_"+k]) for r in measured)
                                 for k in METHODS[1:] if "board_"+k in measured[0]})
    if measured and "imm_cycles" in measured[0]:
        for name,keys in (("imm_projection" if "board_physical_rad_s" in measured[0] else "imm",["imm_cycles"]),("all",["filter_cycles","imm_cycles"])):
            ticks = sorted(sum(r[k] for k in keys) for r in measured if "diff_rad_s" in r)
            result[name+"_timing"] = dict(mean_cycles=mean(ticks),p99_cycles=ticks[math.ceil(.99*len(ticks))-1],
                max_cycles=max(ticks))
        result["mean_stationary_probability"] = mean(r["board_p_static"] for r in measured)
    return result


def challenge() -> dict[str, object]:
    """Seeded 100 Hz motion and one-sample position spikes, confirmed one frame later."""
    rng = random.Random(601)
    windows = []
    for n in range(100):
        w = motion(2 if n%2 else 0)
        for i, row in enumerate(w):
            row["q_rad"] += rng.gauss(0, 7e-5)
            if i:
                row["diff_rad_s"] = 100*(row["q_rad"]-w[i-1]["q_rad"])
        windows.append(w)
    noisy = [[dict(r) for r in w] for w in windows]
    for n, w in enumerate(noisy):
        w[250]["q_rad"] += .002 if n%4<2 else -.002
    slow = [motion(0) for _ in range(4)]
    for n,w in enumerate(slow):
        for row in w:
            row["q_rad"] /= 2**(n+1)
    amplitudes = (.0002, .0004, .0008, .002)
    injected = []
    for amplitude in amplitudes:
        for n,w in enumerate(windows):
            clone = [dict(r) for r in w]
            clone[160+n*3]["q_rad"] += amplitude if n%4<2 else -amplitude
            injected.append(clone)
    motion_ref = motion(0)
    replay(windows+noisy+slow+injected+[motion_ref])
    latencies = [next((i-100)*10 for i in range(100,151) if w[i]["adaptive_rad_s"]>=.072)
                 for w in windows[::2]]
    response = {}
    for key in ("adaptive_rad_s","imm_rad_s","physical_rad_s"):
        response[key] = {}
        for n,w in enumerate([motion_ref]+slow):
            speed = .08/2**n
            response[key][str(speed)] = dict(t90_ms=next(((i-100)*10 for i in range(100,501)
                if w[i][key]>=.9*speed),None),peak_ratio=max(r[key] for r in w[100:])/speed,
                settling10_ms=10*(1+max(i-100 for i in range(100,len(w)) if abs(w[i][key]-speed)>.1*speed)))
    return dict(response=response,step90_ms_by_speed={str(.08/2**(n+1)):next((i-100)*10 for i in range(100,501)
                    if w[i]["adaptive_rad_s"]>=.072/2**(n+1)) for n,w in enumerate(slow)},
                isolated_hits_per_100={str(a):sum(int(injected[100*j+n][161+n*3]["isolated"])
                    for n in range(100)) for j,a in enumerate(amplitudes)},
                clean_input_frames=sum(map(len,windows)), injected=len(noisy),
                missed=sum(not w[251]["isolated"] for w in noisy),
                false_flags=sum(int(r["isolated"]) for w in windows for r in w),
                step_false_flags=sum(int(w[102]["isolated"]) for w in windows[::2]),
                step_median_ms=sorted(latencies)[len(latencies)//2], step_max_ms=max(latencies),
                noisy_sine_rmse_rad_s={key: math.sqrt(mean((r[key]-r["truth"])**2
                    for w in windows[1::2] for r in w[100:-1])) for key in METHODS})


if __name__=="__main__":
    files = sorted(LOG.glob("spd6-*.json"))
    groups: dict[str,list[Path]] = {}
    for path in files:
        cap = json.loads(path.read_text())
        first = cap.get("version","I6B") if "packets" in cap else (cap.get("models") or cap.get("estimates") or ["replay"])[0]
        groups.setdefault(first.split()[0], []).append(path)
    report = json.dumps({"challenge":challenge(), **{name:benchmark(paths) for name, paths in groups.items() if paths}},indent=2)
    (LOG/"velocity-replay.json").write_text(report,encoding="utf8")
    print(report)

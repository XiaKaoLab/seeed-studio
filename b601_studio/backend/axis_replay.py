# Host replay and per-call timings for causal seven-axis estimation.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import csv
import ctypes as ct
import json
import math
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from .config import LOGS_DIR
from .t2can_sync import decode

ROOT = Path(__file__).resolve().parents[1]
OUT = LOGS_DIR / "t2can"
FIELDS = ("q_rad", "v_rad_s", "a_rad_s2", "adaptive_rad_s", "p_static")


class Sample(ct.Structure):
    _fields_ = [("axis", ct.c_uint32), ("us", ct.c_uint32)] + [
        (name, ct.c_float) for name in FIELDS
    ]


def compile_bank(directory: Path) -> ct.CDLL:
    path = directory / "axis_bank.dll"
    subprocess.run(["gcc", "-O3", "-std=c99", "-Wall", "-Werror", "-shared", *([] if os.name == "nt" else ["-fPIC"]),
                    "-I", str(ROOT / "firmware/t2can/src"), str(ROOT / "backend/axis_bank.c"),
                    "-lm", "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    lib.bank_bytes.restype = ct.c_size_t
    lib.observe.argtypes = (ct.c_void_p, ct.POINTER(Sample), ct.c_uint)
    lib.predict7.argtypes = (ct.POINTER(Sample), ct.c_uint32, ct.POINTER(Sample))
    return lib


def benchmark(lib: ct.CDLL, batch: bool) -> dict[str, float]:
    bank = ct.create_string_buffer(lib.bank_bytes())
    rows = (Sample * 7)()
    pointers = [ct.pointer(row) for row in rows]
    times = []
    for tick in range(1, 10201):
        for i, row in enumerate(rows):
            row.axis, row.us = i + 1, tick * 10000
            row.q_rad = .02 * math.sin(.06 * tick + i)
        start = perf_counter_ns()
        if batch:
            ok = lib.observe(bank, rows, 7)
        else:
            ok = 1
            for ptr in pointers:
                ok &= lib.observe(bank, ptr, 1)
        elapsed = perf_counter_ns() - start
        if not ok:
            raise ValueError("invalid benchmark")
        if tick > 200:
            times.append(elapsed / 1000)
    times.sort()
    return dict(p50_us=times[4999], p99_us=times[9899])


def run() -> dict[str, Any]:
    lib = compile_bank(OUT)
    files = sorted(OUT.glob("sync7-[0-9]*.json"))
    result = []
    for window, path in enumerate(files, 1):
        streams = decode(json.loads(path.read_text(encoding="utf8")))
        raw = sorted(((r["us"], axis, r) for axis, stream in enumerate(streams, 1)
                      for r in stream), key=lambda x: x[0])
        rows = (Sample * len(raw))(*(Sample(us=int(us), axis=a, q_rad=r["q_rad"])
                                     for us, a, r in raw))
        bank = ct.create_string_buffer(lib.bank_bytes())
        if not lib.observe(bank, rows, len(rows)):
            raise ValueError(path)
        for row, (_, axis, r) in zip(rows, raw, strict=True):
            result.append(dict(window=window, axis=axis, us=row.us, raw_q_rad=r["q_rad"],
                               raw_v_rad_s=r["v_rad_s"],
                               **{key: getattr(row, key) for key in FIELDS}))
    if not result:
        raise ValueError("missing SYNC7 captures")
    with (OUT / "axis-bank.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    return dict(windows=len(files), samples=len(result), state_bytes=lib.bank_bytes(),
                separate=benchmark(lib, False), batch=benchmark(lib, True),
                rms={k: math.sqrt(sum(r[k]**2 for r in result)/len(result))
                     for k in ("raw_v_rad_s", "adaptive_rad_s", "v_rad_s")})


if __name__ == "__main__":
    report = json.dumps(run(), indent=2)
    (OUT / "axis-bank.json").write_text(report, encoding="utf8")
    print(report)


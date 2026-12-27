"""Full-Stack Low-Cost / Low-Latency Benchmark for B601-RS Studio.

Measures real microsecond latencies across every layer of the stack:
  1. Sensorless compliant dynamics (C2 gravity + passive friction + Denoised GMO + Cholesky impedance)
  2. Neural policy inference (PyTorch CPU vs Zero-Torch Native C11 AVX2 ACT-v2 & DDIM-3)
  3. Full-duplex 20 ms Streaming VAD & Zero-Cost LLM Fast-Path
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .compliant_dynamics import (
    CompliantImpedanceController,
    DenoisedGMO,
    PassiveLoadFriction,
    apply_rs06_high_torque_knee,
)
from .fast_inference import FastNumpyActV2, FastNumpyDiffusion
from .llm_harness import try_zero_cost_fast_path
from .voice_duplex import FRAME_SAMPLES, StreamingVAD


def _bench_us(fn, iters: int = 400, warmup: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    return {
        "p50_us": round(float(np.percentile(ts, 50)), 2),
        "p99_us": round(float(np.percentile(ts, 99)), 2),
    }


def run_full_bench() -> dict[str, Any]:
    report: dict[str, Any] = {}

    # 1. Sensorless compliant dynamics + Denoised GMO + Cholesky impedance
    fric = PassiveLoadFriction()
    gmo = DenoisedGMO()
    imp = CompliantImpedanceController(friction=fric)
    M = np.diag([0.08, 0.14, 0.06, 0.015, 0.008, 0.005])
    J = np.eye(6) * 0.35
    q = np.array([0.0, 0.9, 1.1, -0.3, 0.0, 0.0])
    dq = np.array([0.1, -0.2, 0.15, 0.05, -0.05, 0.02])
    tau_g0 = np.array([0.0, 9.2, 6.8, 1.9, 0.0, 0.0])
    err6 = np.array([0.01, -0.005, 0.008, 0.02, -0.01, 0.0])

    def _dyn_tick() -> None:
        tg = apply_rs06_high_torque_knee(tau_g0)
        tf = fric.model_torque(dq, tg)
        _, f_ext = gmo.update(0.01, M, J, q, tg + tf, tg, tf)
        imp.step(0.01, err6, q, q, dq, M, J, tg, float(np.linalg.norm(f_ext[:3])))

    report["compliant_dynamics_gmo_impedance"] = _bench_us(_dyn_tick, iters=500)

    # 2. Policy inference (Zero-Torch AVX2 C vs PyTorch)
    obs = {
        "observation.state": [0.1, 0.85, 1.05, -0.35, 0.05, -0.1, 0.0],
        "observation.tcp_xyz_m": [0.34, -0.10, 0.14],
        "observation.object_xyz_m": [0.34, -0.10, 0.055],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": False,
    }
    act_npz = Path("b601_studio/logs/act_v2_contact.fast.npz")
    if act_npz.exists():
        m_act = FastNumpyActV2(act_npz)
        report["act_v2_fast"] = {"backend": m_act.backend, **_bench_us(lambda: m_act.predict(obs), iters=500)}
    diff_npz = Path("b601_studio/logs/diffusion_contact.fast.npz")
    if diff_npz.exists():
        m_diff = FastNumpyDiffusion(diff_npz, ddim_steps=3)
        report["diffusion_ddim3_fast"] = {"backend": m_diff.backend, **_bench_us(lambda: m_diff.predict(obs), iters=400)}

    # 3. Voice 20 ms Streaming VAD & Zero-Cost LLM Fast-Path
    vad = StreamingVAD()
    pcm_20ms = (np.sin(np.linspace(0, 12, FRAME_SAMPLES)) * 4000).astype(np.int16).tobytes()
    report["voice_vad_20ms_frame"] = _bench_us(lambda: vad.feed_pcm16(pcm_20ms), iters=500)
    report["llm_zero_cost_fast_path"] = _bench_us(
        lambda: try_zero_cost_fast_path("用 diffusion 策略把方块抓过去", {"estop": False}),
        iters=500,
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_full_bench(), ensure_ascii=False, indent=2))

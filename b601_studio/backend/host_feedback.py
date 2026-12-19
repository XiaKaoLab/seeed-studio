# PC-driven read-only arm state estimation. BIN2 timestamps describe a batch, not simultaneous axes.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
import secrets
import time
from math import isfinite
from typing import Any

import numpy as np
import serial

from .bus.t2can_feedback import Feedback, FeedbackLink
from .config import LOGS_DIR
from .coupled_filter import native_filter, observer_library
from .mirror_clock import MAX_GAP_US
from .rust_bridge import _tracking_extension
from .t2can_verify import REPAIR_RAW


class RustLink:
    def __init__(self, port: str, count: int, prefetch: bool) -> None:
        module = _tracking_extension(observer_library())
        self.device = module.Bin2(port, secrets.randbits(32), count, prefetch, REPAIR_RAW)
        self.modes = list(self.device.modes)
        self.timeout_raw = list(self.device.timeout_raw)

    def sample(self) -> Feedback:
        end, duration, rtt, q = self.device.sample()
        return Feedback(end, duration, rtt, tuple(q))


def run(link: FeedbackLink | RustLink, count: int, observer: Any) -> dict[str, Any]:
    if not 2 <= count <= 200 or link.modes != [0]*7 or link.timeout_raw != [REPAIR_RAW]*7:
        raise ValueError("Invalid sample count or configuration")
    rows = []
    batch = getattr(observer, "update_batch", None)
    for _ in range(count):
        requested_ns = time.perf_counter_ns()
        sample = link.sample()
        received_ns = time.perf_counter_ns()
        t = sample.completed_us
        if len(sample.q_rad) != 7 or not all(map(isfinite, sample.q_rad)):
            raise ValueError("Invalid joint positions")
        # Keep host and board deltas separate. A delayed host can receive an
        # already queued reply whose board timestamp still looks on time.
        if (not 0 < sample.duration_us < MAX_GAP_US or sample.duration_us > t
                or not 0 < sample.rtt_us < MAX_GAP_US
                or not 0 <= received_ns - requested_ns < MAX_GAP_US * 1000
                or (rows and (not 0 < t-rows[-1]["completed_us"] < MAX_GAP_US
                              or not 0 < received_ns-rows[-1]["received_ns"] < MAX_GAP_US * 1000))):
            raise ValueError("Stale feedback")
        start = time.perf_counter_ns()
        if batch is not None:
            state, sd = batch(t, sample.q_rad[:6])
        else:
            events = [(t, i+1, q) for i, q in enumerate(sample.q_rad[:6])]
            state, sd = observer.update(t, events)
        finished_ns = time.perf_counter_ns()
        compute_us = (finished_ns-start)/1000
        # Prefetch may have issued the request before this Python call.
        result_us = max((received_ns-requested_ns)/1000, sample.rtt_us) + (finished_ns-received_ns)/1000
        if result_us >= MAX_GAP_US:
            raise ValueError("Stale observer result")
        rows.append(dict(**vars(sample), received_ns=received_ns, compute_us=compute_us,
                         result_us=result_us, state=state, sd=sd))
    return _summarize(rows)


def run_window(link: RustLink, count: int, observer: Any) -> dict[str, Any]:
    """Keep serial reads, validation and estimation in Rust until the window closes."""
    if not 2 <= count <= 200 or link.modes != [0]*7 or link.timeout_raw != [REPAIR_RAW]*7:
        raise ValueError("Invalid sample count or configuration")
    if not hasattr(link.device, "observe_window"):
        raise RuntimeError("Rebuild the Rust BIN2 library for native window capture")
    records = link.device.observe_window(observer, count)
    if len(records) != count:
        raise ValueError("Incomplete native window")
    rows = [dict(completed_us=t, duration_us=dt, rtt_us=rtt, q_rad=q, received_ns=received,
                 compute_us=compute, result_us=result, state=state, sd=sd)
            for t, dt, rtt, q, received, compute, result, state, sd in records]
    return dict(_summarize(rows), host_clock="ns since native window start")


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = {k: [r[k] for r in rows] for k in ("duration_us", "rtt_us", "compute_us", "result_us")}
    fields["gap_us"] = np.diff([r["completed_us"] for r in rows]).tolist()
    fields["host_gap_us"] = np.diff([r["received_ns"] for r in rows])/1000
    return dict(samples=len(rows), motion_tx=0, clock="batch completion, raw encoder coordinates",
                host_hz=1e6/np.mean(fields["host_gap_us"]), board_hz=1e6/np.mean(fields["gap_us"]),
                maxima={k: float(max(v)) for k, v in fields.items()},
                p50_p99={k: np.percentile(v, [50, 99]).tolist() for k, v in fields.items()}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Host Rust observer on locked BIN2 position queries")
    parser.add_argument("--port", required=True)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--transport", choices=("rust", "window", "prefetch", "python"), default="rust")
    args = parser.parse_args()
    engine = native_filter()
    if args.transport == "python":
        with serial.Serial(args.port, 115200, timeout=.03, write_timeout=.05) as device:
            result = run(FeedbackLink(device), args.count, engine)
    elif args.transport == "window":
        result = run_window(RustLink(args.port, args.count, False), args.count, engine)
    else:
        result = run(RustLink(args.port, args.count, args.transport == "prefetch"), args.count, engine)
    result["transport"] = args.transport
    path = LOGS_DIR/"t2can"/f"host-feedback-{time.time_ns()}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    print(path.name, args.transport, result["host_hz"], result["p50_p99"])

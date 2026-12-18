# Measure USB-only HELLO round trips on an explicitly selected discovery board.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import serial
from serial.tools.list_ports import comports

from backend.bus.dji_c_bridge import HELLO, packet, request


def measure(device: str, count: int, output: Path, native: bool = False) -> None:
    if count < 1 or count > 65000:
        raise ValueError("Expected 1..65000 samples")
    if not any(p.device == device and (p.vid, p.pid) == (0x0483, 0x5740) for p in comports()):
        raise ValueError("Expected STM32 CDC device")
    samples = []
    with serial.Serial(device, 115200, timeout=0.005, write_timeout=0.1) as port:
        port.reset_input_buffer()
        request(port, HELLO, 65535, 0)
        frame = packet(HELLO, 65534, 0)
        port.write(frame[:-1] + bytes([frame[-1] ^ 1]))
        if port.read(1):
            raise ValueError("Response to corrupted HELLO")
        port.write(frame[:7])
        time.sleep(0.002)
        port.write(frame[7:])
        expected = packet(HELLO | 0x80, 65534, 0)
        port.timeout = 0.1
        if port.read(len(expected)) != expected:
            raise ValueError("Fragmented HELLO failed")
        port.timeout = 0.005
        if native:
            from .compare_usb import native_samples
            samples = [ns / 1000 for ns in native_samples(port, 0, count + 50)]
        else:
            for seq in range(count + 50):
                start = time.perf_counter_ns()
                request(port, HELLO, seq, 0)
                samples.append((time.perf_counter_ns() - start) / 1000)
    rtt = np.array(samples[50:])
    summary = dict(mode="overlap" if native else "python", count=count, mean_us=float(rtt.mean()), over_1ms=int((rtt > 1000).sum()))
    for label, q in zip(("min", "p50", "p95", "p99", "p999", "max"), (0, 50, 95, 99, 99.9, 100)):
        summary[label + "_us"] = float(np.percentile(rtt, q))
    print(summary)
    output.write_text(json.dumps(dict(summary=summary, warmup_us=samples[:50], rtt_us=samples[50:])),
                      encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true", help="Windows Rust overlapped HELLO")
    args = parser.parse_args()
    measure(args.port, args.count, args.output, args.native)

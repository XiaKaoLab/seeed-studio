# Interleave Python and Rust HELLO measurements on the same Windows USB handle.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np
import serial
from serial.tools.list_ports import comports

from backend.bus.dji_c_bridge import HELLO, packet, request


def native_samples(port: serial.Serial, seq: int, n: int, mode: int = 2) -> list[int]:
    """Borrow a dedicated open pySerial handle for bounded synchronous HELLO tests."""
    if (not port.is_open or not port.timeout or not port.write_timeout
            or not 1 <= n <= 65535 or not 0 <= seq <= 65535 or mode not in range(7)):
        raise ValueError("Invalid serial timeouts or batch parameters")
    dll = Path(__file__).resolve().parents[2] / "logs/cboard/hello.dll"
    call = ct.CDLL(str(dll)).hello_series
    call.argtypes = [ct.c_void_p] * 3 + [ct.c_uint16, ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_uint64)]
    call.restype = ct.c_uint32
    buf = (ct.c_uint64 * n)()
    done = call(port._port_handle, port._overlapped_read.hEvent,
                port._overlapped_write.hEvent, seq, n, mode, buf)
    if done != n:
        raise IOError(f"Native HELLO failed at sequence {(seq + done) & 0xffff}")
    return list(buf)


def compare(device: str, output: Path, block: int, *, t2can: bool = False, batches: bool = False) -> None:
    if not 1 <= block <= 3000:
        raise ValueError("Use 1..3000 samples per block")
    expected = (0x303A, 0x1001) if t2can else (0x0483, 0x5740)
    if not any(p.device == device and (p.vid, p.pid) == expected for p in comports()):
        raise ValueError("Unexpected USB identity")
    modes = ("python", "rust", "prepost", "overlap")
    raw: dict[str, list[int]] = {mode: [] for mode in modes}
    orders = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    if batches:
        if not t2can:
            raise ValueError("Batches require the T2CAN USB firmware")
        modes = ("single", "pair", "triple", "short8", "short5")
        widths = (1, 2, 3, 1, 1)
        orders = [tuple((i + k) % 5 for k in (0, 1, 4, 2, 3)) for i in range(5)]
        orders += [row[::-1] for row in orders]
        raw = {mode: [] for mode in modes}
    seq = 0
    with serial.Serial(device, 115200, timeout=0.005, write_timeout=0.1) as port:
        port.reset_input_buffer()
        if t2can:
            # Require passive firmware telemetry before sending anything to a generic Espressif VID.
            port.timeout = 0.2
            until = time.monotonic() + 5
            while time.monotonic() < until:
                if b"B601 T2CAN-FD LISTEN" in port.read_until():
                    break
            else:
                raise TimeoutError("Missing T2CAN monitor banner")
            port.timeout = 0.02
            frame = packet(HELLO, 65535, 0)
            port.write(frame[:7])
            time.sleep(0.002)
            port.write(frame[7:])
            if port.read(20) != packet(HELLO | 0x80, 65535, 0):
                raise ValueError("Fragmented HELLO failed")
            port.write(frame[:-1] + bytes([frame[-1] ^ 1]))
            if port.read(1):
                raise ValueError("Corrupt HELLO accepted")
            port.timeout = 0.005
        request(port, HELLO, 65535, 0)
        for order in orders:
            for index in order:
                mode = modes[index]
                n = block + 20
                if batches:
                    samples = native_samples(port, seq, n, (0, 3, 4, 5, 6)[index])
                elif index == 0:
                    samples = []
                    for i in range(n):
                        start = time.perf_counter_ns()
                        request(port, HELLO, seq + i, 0)
                        samples.append(time.perf_counter_ns() - start)
                else:
                    samples = native_samples(port, seq, n, index - 1)
                seq = (seq + n * (widths[index] if batches else 1)) & 0xffff
                raw[mode].extend(samples[20:])
    output.write_text(json.dumps(dict(block=block, orders=orders, warmup_per_block=20,
                                      samples_ns=raw)), encoding="utf8")
    for mode, times in raw.items():
        a = np.array(times) / 1000
        if batches:
            width = widths[modes.index(mode)]
            print("Validated HELLO/s", round(width * 1e6 / a.mean()), "frames per transfer", width)
        print(mode, len(a), "mean/min/p50/p95/p99/p99.9/max us",
              np.round([a.mean(), *np.percentile(a, [0, 50, 95, 99, 99.9, 100])], 2),
              "over 1 ms", int((a > 1000).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--block", type=int, default=3000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--t2can", action="store_true", help="ESP32-S3 passive monitor")
    parser.add_argument("--batches", action="store_true", help="Compare Rust single, pair, triple and compact RTT")
    args = parser.parse_args()
    compare(args.port, args.output, args.block, t2can=args.t2can, batches=args.batches)

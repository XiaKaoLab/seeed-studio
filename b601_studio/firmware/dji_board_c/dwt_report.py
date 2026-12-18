# Decode a stable SWD snapshot of usb_cycles after the HELLO benchmark.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def report(path: Path) -> dict[str, object]:
    words = np.frombuffer(path.read_bytes(), dtype="<u4")
    if len(words) != 1 + 1024 * 4:
        raise ValueError("Expected a 16388-byte usb_cycles snapshot")
    count = int(words[0])
    if not count:
        raise ValueError("No HELLO timings")
    rows = words[1:].reshape(-1, 4)[:count]
    names = ["irq_to_callback", "callback_to_parser", "parser_and_reply", "submit", "total"]
    us = np.column_stack((rows, rows.sum(axis=1))) / 168.0
    return {"received": count, "samples": len(rows), "clock_mhz": 168,
            "stages_us": {key: dict(zip(names, values.round(4).tolist()))
                          for key, values in [("mean", us.mean(axis=0)),
                                              ("p99", np.percentile(us, 99, axis=0)),
                                              ("max", us.max(axis=0))]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.snapshot), indent=2))

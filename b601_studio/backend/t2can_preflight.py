# One bounded PCFB inspection with native timing and optional RESET-only stop checks.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
import math
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import serial

from .config import B601_RS_JOINTS, LOGS_DIR
from .coupled_filter import native_filter
from .host_feedback import RustLink, run_window
from .safety import SafetyGuard
from .telemetry_log import StudioTelemetryLogger
from .t2can_shadow import reset_ack_on_port
from .t2can_sync import capture_on_port, decode
from .t2can_verify import REPAIR_RAW, check_feedback_banner, verify, wait_line


def reset_window(port: serial.Serial, report: dict[str, Any], name: str) -> None:
    """Keep the raw evidence even if an individual sample violates the envelope."""
    raw = capture_on_port(port)
    report[name] = {"capture": raw}
    streams = decode(raw)  # Enforces RESET, zero faults, temperature, gaps and report shutdown.
    joint = streams[5]
    q = [sample["q_rad"] for sample in joint]
    peak_speed = max(abs(sample["v_rad_s"]) for sample in joint)
    peak_torque = max(abs(sample["tau_nm"]) for sample in joint)
    report[name].update(
        counts=[len(stream) for stream in streams],
        max_gap_us=max(b["us"]-a["us"] for stream in streams for a, b in pairwise(stream)),
        peak_temp_c=max(sample["temp_c"] for stream in streams for sample in stream),
        j6_span_deg=math.degrees(max(q)-min(q)),
        j6_peak_speed_rad_s=peak_speed,
        j6_peak_torque_nm=peak_torque,
    )
    lo, hi = SafetyGuard().soft_limits(B601_RS_JOINTS[5])
    if (not lo < min(q) <= max(q) < hi or peak_speed >= 0.1 or peak_torque >= 0.5
            or max(q)-min(q) >= math.radians(0.5)):
        raise RuntimeError("Raw J6 observation outside the stationary diagnostic envelope")


def inspect(report: dict[str, Any], *, reset_tests: bool, count: int = 200) -> None:
    """No movement authority, automatic retry, parameter repair or calibration writes."""
    if not 2 <= count <= 200:
        raise ValueError("Expected 2 to 200 position batches")
    report.update(completed=False, scope="RESET diagnostics" if reset_tests else "read only",
                  run_stop_verified=False, stop_checks={})
    info = verify(binary=True, inspect_j6=True)
    report["board"] = info
    if (info["motion_supported"] is not False or info["firmware"] not in ("PCFB7", "PCFB8")
            or info["run_mode"] != [0]*7 or info["timeout_raw"] != [REPAIR_RAW]*7):
        raise RuntimeError("Unexpected board, control mode or motor timeout")
    engine = native_filter()
    feedback = run_window(RustLink(info["port"], count, False), count, engine)
    report["feedback"] = feedback
    report["j6_debug_limit_nm"] = SafetyGuard().max_torque_for(B601_RS_JOINTS[5])
    limits = []
    if "j6_info" in info:
        limits.append(info["j6_info"]["limit_nm"])
    if reset_tests:
        with serial.Serial(info["port"], 115200, timeout=.02, write_timeout=.05) as port:
            banner = wait_line(port, b"PCFB")
            if check_feedback_banner(banner) != info["firmware"]:
                raise RuntimeError("Board changed during inspection")
            ack_banner = banner[banner.index("ACK6 "):]
            reset_window(port, report, "before")
            for case in ("reset-ack", "lease-ack", "stall-ack"):
                check = reset_ack_on_port(port, case, ack_banner)
                report["stop_checks"][case] = check
                limits.append(check["limit_mnm"]/1000)
                if max(limits)-min(limits) > 0.001:
                    raise RuntimeError("J6 limit changed between checks")
            reset_window(port, report, "after")
    report["j6_register_limit_nm"] = max(limits, default=None)
    report["j6_register_within_debug_limit"] = (
        max(limits) <= report["j6_debug_limit_nm"] if limits else None
    )
    report["completed"] = True


def save_diagnostics(report: dict[str, Any], path: Path) -> None:
    """Save after the window closes. Keep RESET events separate from RUN trips."""
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
    logger = StudioTelemetryLogger(logs_dir=path.parent.parent)
    try:
        for case, check in report["stop_checks"].items():
            logger.log_event("INFO", "t2can_reset_ack", {
                "can_id": 6, "case": case, "report": path.name, **check,
            })
        logger.log_event("INFO" if report["completed"] else "ERROR", "t2can_preflight", {
            "scope": report["scope"], "completed": report["completed"], "report": path.name,
            "firmware": report.get("board", {}).get("firmware"),
            "run_stop_verified": report["run_stop_verified"], "error": report.get("error"),
            "j6_register_limit_nm": report.get("j6_register_limit_nm"),
            "j6_debug_limit_nm": report.get("j6_debug_limit_nm"),
        })
    finally:
        logger.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="PCFB7/8 diagnostics only, no enable or movement")
    parser.add_argument("--reset-tests", action="store_true",
                        help="Supported, disabled arm only. Toggle Type 24 and test J6 Type 4 acknowledgement.")
    args = parser.parse_args()
    root = LOGS_DIR/"t2can"
    root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"started_ns": time.time_ns()}
    path = root/f"preflight-{report['started_ns']}.json"
    begin_ns = time.perf_counter_ns()
    try:
        inspect(report, reset_tests=args.reset_tests)
    except (RuntimeError, ValueError, OSError) as exc:
        report["error"] = str(exc)
    finally:
        report["elapsed_ms"] = (time.perf_counter_ns()-begin_ns)/1e6
        report["finished_ns"] = time.time_ns()
        save_diagnostics(report, path)
    summary = {key: value for key, value in report.items() if key not in ("before", "after", "feedback")}
    for key in ("before", "after", "feedback"):
        if key in report:
            summary[key] = {k: v for k, v in report[key].items() if k not in ("rows", "capture")}
    print(path.name, json.dumps(summary, allow_nan=False))
    return 0 if report.get("completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())

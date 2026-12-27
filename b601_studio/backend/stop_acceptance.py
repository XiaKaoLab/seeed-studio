# Analyze external J6 stop traces and read-only PCFB baselines without any actuator I/O.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Offline numerical evidence only. Cannot assert an interlock or authorize motion."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import deque
import csv
from dataclasses import asdict, dataclass, fields
import hashlib
import io
from itertools import pairwise
import json
import math
from pathlib import Path
from typing import Any, Sequence, TypeVar

from .config import B601_RS_JOINTS
from .safety import SafetyGuard, SafetyProfile


CASES = ("manual_estop", "guard_open", "pc_loss", "usb_loss", "bridge_loss", "can_loss")
STEP_CASE = "j6_step"
J6_STEP_DEG = 1.0


@dataclass(frozen=True)
class MeasurementLimits:
    """Test-plan limits from the integrator. No fallback safety values."""
    max_gap_us: int
    clock_error_us: int
    angle_error_deg: float
    quiet_band_deg: float
    min_hold_us: int
    max_settle_us: int
    max_j6_deg: float
    max_overrun_deg: float
    max_other_deg: float

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if (type(value) not in (float, int) or not math.isfinite(value) or value <= 0
                    or (key.endswith("_us") and type(value) is not int)):
                raise ValueError(f"Invalid or missing measurement limit {key}")
        if not 2*self.angle_error_deg < self.quiet_band_deg < self.max_j6_deg:
            raise ValueError("Motion and rest must be distinguishable at the specified resolution")
        if 2*self.clock_error_us >= self.max_gap_us or 2*self.max_gap_us >= self.min_hold_us:
            raise ValueError("Insufficient timing resolution for the selected observation windows")


@dataclass(frozen=True)
class Limits(MeasurementLimits):
    motion_window_us: int
    min_motion_deg: float
    max_electrical_us: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if (2*self.max_gap_us >= self.motion_window_us
                or not self.quiet_band_deg < self.min_motion_deg <= self.max_j6_deg):
            raise ValueError("Unresolvable pre-trigger motion")


@dataclass(frozen=True)
class StepLimits(MeasurementLimits):
    target_tolerance_deg: float
    torque_error_nm: float
    max_run_off_us: int
    max_start_us: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.target_tolerance_deg + self.quiet_band_deg >= J6_STEP_DEG:
            raise ValueError("Step tolerance must distinguish the target from a stationary arm")


@dataclass(frozen=True)
class Sample:
    """Synchronous external observations. Angles are continuous in URDF coordinates."""
    t_us: int
    demand: int
    edm_a_open: int
    edm_b_open: int
    drive_safe: int
    run: int
    reset: int
    start: int
    j6_deg: float
    other_max_deg: float


@dataclass(frozen=True)
class StepSample:
    t_us: int
    start: int
    run: int
    stop_request: int
    j6_deg: float
    other_max_deg: float
    j6_torque_nm: float


Row = TypeVar("Row", Sample, StepSample)


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _times(values: list[int]) -> int:
    if len(values) < 2 or any(type(t) is not int or t < 0 for t in values):
        raise ValueError("Missing or invalid timestamps")
    gaps = [b-a for a, b in pairwise(values)]
    if min(gaps) <= 0:
        raise ValueError("Non-increasing timestamp")
    return max(gaps)


def baseline(report: dict[str, Any]) -> dict[str, Any]:
    """Quantify raw positional spread only, even if the file includes RESET checks."""
    if (report.get("completed") is not True or report.get("run_stop_verified") is not False
            or report.get("scope") not in ("read only", "RESET diagnostics")):
        raise ValueError("Expected a completed diagnostic-only preflight")
    feedback = report["feedback"]
    rows = feedback["rows"]
    if (type(feedback["motion_tx"]) is not int or feedback["motion_tx"] != 0
            or type(feedback["samples"]) is not int or len(rows) != feedback["samples"]):
        raise ValueError("Unexpected transmission or missing feedback rows")
    gap = _times([row["completed_us"] for row in rows])
    positions = [row["q_rad"] for row in rows]
    if any(len(q) != 7 or not all(map(_finite, q)) for q in positions):
        raise ValueError("Expected seven finite raw encoder positions")
    span = [math.degrees(max(q)-min(q)) for q in zip(*positions)]
    duration_us = rows[-1]["completed_us"]-rows[0]["completed_us"]
    board_hz = (len(rows)-1)*1e6/duration_us
    return dict(evidence="diagnostic_only", scope=report["scope"], firmware=report["board"]["firmware"],
                samples=len(rows), encoder_span_deg=span, j6_span_deg=span[5], max_gap_us=gap,
                position_window_us=duration_us, board_hz=board_hz, motion_tx=feedback["motion_tx"],
                settle_upper_us=None, electrical_upper_us=None, motion_authorized=False,
                missing=["in_motion_trigger", "independent_drive_feedback",
                         "external_position_after_stop", "reset_without_restart"])


def _edges(data: Sequence[Sample | StepSample], field: str, initial: int, count: int) -> list[int]:
    values = [getattr(row, field) for row in data]
    changes = [i for i, (a, b) in enumerate(pairwise(values), 1) if a != b]
    if (any(type(v) is not int or v not in (0, 1) for v in values)
            or values[0] != initial or len(changes) != count):
        raise ValueError(f"Missing, ambiguous or repeated {field} transition")
    return changes


def _first_quiet(data: Sequence[Sample | StepSample], first: int, end: int,
                 limits: MeasurementLimits) -> tuple[int, int]:
    """Earliest complete low-span window, linear time even on high-rate traces."""
    highs: deque[int] = deque()
    lows: deque[int] = deque()
    left = first
    for right in range(first, end):
        q = data[right].j6_deg
        while highs and data[highs[-1]].j6_deg <= q:
            highs.pop()
        while lows and data[lows[-1]].j6_deg >= q:
            lows.pop()
        highs.append(right)
        lows.append(right)
        while (data[highs[0]].j6_deg - data[lows[0]].j6_deg
               + 2*limits.angle_error_deg > limits.quiet_band_deg):
            if left == highs[0]:
                highs.popleft()
            if left == lows[0]:
                lows.popleft()
            left += 1
        if data[right].t_us - data[left].t_us >= limits.min_hold_us + 2*limits.clock_error_us:
            return left, right
    raise ValueError("No sustained settle window before demand release")


def _check_samples(data: Sequence[Sample | StepSample], limits: MeasurementLimits,
                   direction: int) -> tuple[list[int], int]:
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError("Expected a signed URDF direction")
    t = [r.t_us for r in data]
    gap = _times(t)
    dt_error = 2*limits.clock_error_us
    if gap + dt_error > limits.max_gap_us:
        raise ValueError("Excessive sample gap")
    if any(b-a <= dt_error for a, b in pairwise(t)):
        raise ValueError("Ambiguous sample order within timestamp uncertainty")
    if any(not _finite(r.j6_deg) or not _finite(r.other_max_deg) or r.other_max_deg < 0 for r in data):
        raise ValueError("Position data must be finite with nonnegative other-axis excursion")
    return t, gap


def analyze(data: Sequence[Sample], limits: Limits, direction: int) -> dict[str, Any]:
    """Check the stop and reset sequence. No interpolation over absent measurements."""
    t, gap = _check_samples(data, limits, direction)
    dt_error = 2*limits.clock_error_us
    dq_error = 2*limits.angle_error_deg
    k, release = _edges(data, "demand", 0, 2)
    reset, reset_end = _edges(data, "reset", 0, 2)
    _edges(data, "start", 0, 0)
    off = {field: _edges(data, field, int(field == "run"), 1)[0]
           for field in ("edm_a_open", "edm_b_open", "drive_safe", "run")}
    if any(not k <= index < release for index in off.values()):
        raise ValueError("Drive and contact feedback must switch after demand and before release")
    if off["run"] > off["drive_safe"]:
        raise ValueError("Contradictory run and drive_safe feedback")
    if reset <= release or t[reset-1]-t[release]-dt_error < limits.min_hold_us:
        raise ValueError("Missing latched interval between demand release and manual reset")
    if t[-1]-t[reset_end]-dt_error < limits.min_hold_us:
        raise ValueError("Insufficient post_reset observation")

    q = [r.j6_deg for r in data]
    # The trigger lies between k-1 and k. Use only pre-trigger samples to
    # establish direction, including the latter half of the observation window.
    before = bisect_right(t, t[k-1]-limits.motion_window_us)-1
    recent_us = min(limits.motion_window_us, limits.min_hold_us)//2
    middle = bisect_right(t, t[k-1]-recent_us)-1
    if before < 0 or not before < middle < k-1:
        raise ValueError("Insufficient pre-trigger motion samples")
    delta = q[k-1]-q[before]
    if abs(delta)-dq_error < limits.min_motion_deg:
        raise ValueError("Insufficient pre-trigger motion")
    if delta*direction <= 0:
        raise ValueError("Wrong direction before stop")
    if (q[k-1]-q[middle])*direction - dq_error <= limits.quiet_band_deg:
        raise ValueError("No ongoing motion at demand")
    peak = direction*q[before]
    for angle in q[before:k]:
        peak = max(peak, direction*angle)
        if peak-direction*angle > limits.quiet_band_deg + dq_error:
            raise ValueError("Pre-trigger direction reversal")

    settled, confirmed = _first_quiet(data, k, release, limits)

    def upper(index: int) -> int:
        return t[index]-t[k-1]+dt_error

    electrical = max(upper(i) for i in off.values())
    travel = max(q)-min(q)+dq_error
    overrun = max(abs(x-origin) for origin in q[k-1:k+1] for x in q[k:])+dq_error
    drift = max(q[settled:])-min(q[settled:])+dq_error
    other = max(r.other_max_deg for r in data)+dq_error
    checks = {
        "electrical": electrical <= limits.max_electrical_us,
        "settle": upper(settled) <= limits.max_settle_us,
        "travel": travel <= limits.max_j6_deg,
        "overrun": overrun <= limits.max_overrun_deg,
        "drift": drift <= limits.quiet_band_deg,
        "other": other <= limits.max_other_deg,
    }
    return dict(numerical_checks_passed=all(checks.values()), motion_authorized=False,
                measurement_scope="sampled_external_channels", source_verified=False,
                issues=[key for key, ok in checks.items() if not ok], samples=len(data),
                direction=direction, pre_motion_deg=delta, max_gap_us=gap,
                feedback_upper_us={key: upper(i) for key, i in off.items()},
                electrical_upper_us=electrical, settle_upper_us=upper(settled),
                settle_confirmed_upper_us=upper(confirmed), travel_upper_deg=travel,
                overrun_upper_deg=overrun, drift_upper_deg=drift, other_upper_deg=other,
                post_reset_observed_us=t[-1]-t[reset_end]-dt_error)


def analyze_step(data: Sequence[StepSample], limits: StepLimits, direction: int) -> dict[str, Any]:
    """Review one normal signed one-degree trial. No protective stop credit."""
    t, gap = _check_samples(data, limits, direction)
    if not all(_finite(row.j6_torque_nm) for row in data):
        raise ValueError("Missing finite torque samples")
    start, start_end = _edges(data, "start", 0, 2)
    run, off = _edges(data, "run", 0, 2)
    stop, = _edges(data, "stop_request", 0, 1)
    if not (start <= run < stop <= off and start_end < stop):
        raise ValueError("Unexpected start, run or stop order")
    dt_error = 2*limits.clock_error_us
    dq_error = 2*limits.angle_error_deg
    if min(t[start-1]-t[0], t[-1]-t[off])-dt_error < limits.min_hold_us:
        raise ValueError("Insufficient stationary observation before start or after run")
    q = [s.j6_deg for s in data]
    initial = q[:run]
    if max(initial)-min(initial)+dq_error > limits.quiet_band_deg:
        raise ValueError("Motion before run")
    origin = (max(initial)+min(initial))/2
    movement = next((i for i in range(run, stop)
                     if abs(q[i]-origin)-dq_error > limits.quiet_band_deg), None)
    if movement is None or (q[movement]-origin)*direction <= 0:
        raise ValueError("Missing movement or incorrect initial direction")
    settled, confirmed = _first_quiet(data, stop, len(data), limits)
    final = q[settled:]
    signed_travel = (max(final)+min(final))/2-origin
    target = direction*J6_STEP_DEG
    error = max(abs(max(final)-min(initial)-target), abs(min(final)-max(initial)-target))+dq_error
    start_delay = t[movement]-t[start-1]+dt_error
    stop_delay = t[off]-t[stop-1]+dt_error
    settle_delay = t[settled]-t[stop-1]+dt_error
    overrun = max(abs(x-base) for x in q[stop:] for base in q[stop-1:stop+1])+dq_error
    drift = max(final)-min(final)+dq_error
    travel = max(q)-min(q)+dq_error
    other = max(row.other_max_deg for row in data)+dq_error
    torque = max(abs(row.j6_torque_nm) for row in data)+limits.torque_error_nm
    cap = SafetyGuard(profile=SafetyProfile.SAFE_DEBUG).max_torque_for(B601_RS_JOINTS[5])
    checks = {
        "direction": signed_travel*direction > 0,
        "target": error <= limits.target_tolerance_deg,
        "start": start_delay <= limits.max_start_us,
        "run_off": stop_delay <= limits.max_run_off_us,
        "settle": settle_delay <= limits.max_settle_us,
        "drift": drift <= limits.quiet_band_deg,
        "travel": travel <= limits.max_j6_deg,
        "overrun": overrun <= limits.max_overrun_deg,
        "other": other <= limits.max_other_deg,
        "torque": torque <= cap,
    }
    return dict(numerical_checks_passed=all(checks.values()), motion_authorized=False,
                measurement_scope="normal_step_only", source_verified=False,
                issues=[key for key, ok in checks.items() if not ok], samples=len(data),
                max_gap_us=gap, direction=direction, signed_travel_deg=signed_travel,
                target_error_upper_deg=error, target_deg=target, motion_start_upper_us=start_delay,
                run_off_upper_us=stop_delay, electrical_upper_us=None, settle_upper_us=settle_delay,
                settle_confirmed_upper_us=t[confirmed]-t[stop-1]+dt_error, drift_upper_deg=drift,
                travel_upper_deg=travel, overrun_upper_deg=overrun, other_upper_deg=other,
                torque_upper_nm=torque, debug_limit_nm=cap)


def _csv_samples(raw: bytes, kind: type[Row]) -> list[Row]:
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = [field.name for field in fields(kind)]
    angles = columns.index("j6_deg")
    if next(reader, None) != columns:
        raise ValueError("Invalid CSV columns or column order")
    data: list[Row] = []
    for line in reader:
        if len(line) != len(columns) or any(v not in ("0", "1") for v in line[1:angles]):
            raise ValueError(f"Incomplete sample or invalid bit on line {reader.line_num}")
        data.append(kind(*map(int, line[:angles]), *map(float, line[angles:])))
    return data


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def evaluate_trace(plan_raw: bytes, trace_raw: bytes) -> dict[str, Any]:
    plan = json.loads(plan_raw, object_pairs_hook=_unique_keys)
    if (not isinstance(plan, dict) or set(plan) != {"case", "source", "direction", "limits"}
            or plan["case"] not in (*CASES, STEP_CASE)
            or plan["source"] not in ("synthetic", "independent_recorder")):
        raise ValueError("Expected one declared stop case and trace source")
    samples: Sequence[Sample | StepSample]
    if plan["case"] == STEP_CASE:
        step = _csv_samples(trace_raw, StepSample)
        result = analyze_step(step, StepLimits(**plan["limits"]), plan["direction"])
        samples = step
    else:
        protective = _csv_samples(trace_raw, Sample)
        result = analyze(protective, Limits(**plan["limits"]), plan["direction"])
        samples = protective
    # Hash the decoded samples as well as the exact file, so changing the CSV
    # formatting cannot count the same observations as another fault scenario.
    signature = hashlib.sha256()
    for row in samples:
        values = asdict(row)
        values["t_us"] -= samples[0].t_us
        signature.update(repr(values).encode("ascii"))
    return {**result, "case": plan["case"], "source": plan["source"], "evidence": "offline_trace",
            "samples_sha256": signature.hexdigest(), "plan_sha256": hashlib.sha256(plan_raw).hexdigest(),
            "trace_sha256": hashlib.sha256(trace_raw).hexdigest()}


def coverage(directory: Path) -> dict[str, Any]:
    """Inventory paired files for human review, without modifying a calibration gate."""
    if not directory.is_dir():
        raise ValueError("Expected a directory of paired *.plan.json and *.csv files")
    names = {p.name.removesuffix(".plan.json") for p in directory.glob("*.plan.json")}
    names.update(p.stem for p in directory.glob("*.csv"))
    entries: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    duplicates: set[str] = set()
    for name in sorted(names):
        try:
            record = evaluate_trace((directory/f"{name}.plan.json").read_bytes(),
                                    (directory/f"{name}.csv").read_bytes())
            key = record["samples_sha256"]
            if key in seen:
                duplicates.update((name, seen[key]))
            seen[key] = name
            entries.append({"name": name, **record})
        except (ValueError, KeyError, TypeError, OSError, OverflowError, csv.Error) as exc:
            entries.append({"name": name, "error": str(exc)})
    candidates = [e for e in entries if e.get("source") == "independent_recorder"
                  and e.get("numerical_checks_passed") and e["name"] not in duplicates]
    missing = [case for case in CASES if not any(e["case"] == case for e in candidates)]
    return dict(evidence="review_inventory", motion_authorized=False, source_verified=False,
                recordings=entries, duplicate_recordings=sorted(duplicates), missing_cases=missing,
                step_missing=not any(e["case"] == STEP_CASE for e in candidates),
                candidate_count=len(candidates), unresolved_count=len(entries)-len(candidates))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline review only. No drive or calibration writes.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("baseline", help="PCFB static diagnostics").add_argument("report", type=Path)
    commands.add_parser("coverage", help="Inventory traces for review").add_argument("folder", type=Path)
    trace = commands.add_parser("trace", help="Synchronous independent recording")
    trace.add_argument("plan", type=Path)
    trace.add_argument("csv", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "baseline":
            raw = args.report.read_bytes()
            report = json.loads(raw, object_pairs_hook=_unique_keys)
            if not isinstance(report, dict):
                raise ValueError("Invalid preflight JSON")
            result = baseline(report)
            result["preflight_sha256"] = hashlib.sha256(raw).hexdigest()
        elif args.command == "coverage":
            result = coverage(args.folder)
        else:
            result = evaluate_trace(args.plan.read_bytes(), args.csv.read_bytes())
        print(json.dumps(result, allow_nan=False))
        return int(bool(result.get("missing_cases") or result.get("step_missing") or result.get("unresolved_count")
                        or result.get("numerical_checks_passed") is False))
    except (ValueError, KeyError, TypeError, OSError, OverflowError, csv.Error) as exc:
        print(json.dumps({"error": str(exc), "motion_authorized": False}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

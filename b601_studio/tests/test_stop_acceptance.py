# Exercise independent J6 stop measurements with synthetic traces only.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import csv
from dataclasses import asdict, fields, replace
import json
from pathlib import Path
from typing import Any

import pytest

from b601_studio.backend.stop_acceptance import (
    CASES, Limits, Sample, StepLimits, StepSample, analyze, analyze_step, baseline, coverage, main,
)


# Values only define the synthetic signal. No commissioning thresholds are shipped.
LIMITS = Limits(max_gap_us=1100, clock_error_us=10, angle_error_deg=.001,
                motion_window_us=5000, min_motion_deg=.08, quiet_band_deg=.01,
                min_hold_us=5000, max_electrical_us=9000, max_settle_us=10000,
                max_j6_deg=1.0, max_overrun_deg=.2, max_other_deg=.05)


def recording(sign: int = 1) -> list[Sample]:
    # Independent clock. Trigger at 20 ms, drive safe at 26 ms, rest from 28 ms.
    return [
        Sample(t_us=i*1000, demand=int(20 <= i < 40), edm_a_open=int(i >= 23),
               edm_b_open=int(i >= 24), drive_safe=int(i >= 26), run=int(i < 25),
               reset=int(50 <= i < 53), start=0,
               j6_deg=sign*min(.36, max(0., (i-10)*.02)), other_max_deg=.003)
        for i in range(64)
    ]


@pytest.mark.parametrize("direction", [-1, 1])
def test_distinguish_electrical_and_motion_delays(direction: int) -> None:
    result = analyze(recording(direction), LIMITS, direction)
    assert result["numerical_checks_passed"] and result["issues"] == []
    assert result["electrical_upper_us"] == 7020
    assert result["settle_upper_us"] == 9020
    assert result["settle_confirmed_upper_us"] == 15020
    assert result["overrun_upper_deg"] == pytest.approx(.182)
    # The first observed low reset input is at 53 ms. The record ends at 63 ms.
    assert result["post_reset_observed_us"] == (63-53)*1000 - 2*LIMITS.clock_error_us
    assert result["direction"] == direction
    assert result["motion_authorized"] is False


@pytest.mark.parametrize(("fault", "reason"), [
    ("welded", "edm_a_open"), ("bounce", "edm_b_open"), ("late", "electrical"),
    ("rearm", "drive_safe"), ("restart", "run"), ("no_motion", "motion"),
    ("already_stopped", "motion"), ("reverse", "direction"), ("overtravel", "travel"),
    ("creep", "drift"), ("other", "other"), ("missing_reset", "reset"),
    ("held_reset", "reset"), ("short", "post_reset"), ("premature_release", "release"),
    ("start", "start"), ("gap", "gap"), ("duplicate", "timestamp"), ("nan", "finite"),
    ("no_run", "run"), ("late_stop", "settle"), ("overrun", "overrun"),
])
def test_faults_never_pass(fault: str, reason: str) -> None:
    data = recording()
    limits = LIMITS
    if fault == "welded":
        data = [replace(r, edm_a_open=0) for r in data]
    elif fault == "bounce":
        data[31] = replace(data[31], edm_b_open=0)
    elif fault == "late":
        limits = replace(limits, max_electrical_us=7019)
    elif fault == "rearm":
        data[54] = replace(data[54], drive_safe=0)
    elif fault == "restart":
        data[50] = replace(data[50], run=1)
    elif fault == "no_motion":
        data = [replace(r, j6_deg=.1) for r in data]
    elif fault == "already_stopped":
        data = [replace(r, j6_deg=min(.10, r.j6_deg)) for r in data]
    elif fault == "reverse":
        data = recording(-1)
    elif fault == "overtravel":
        data[2] = replace(data[2], j6_deg=-1.1)
    elif fault == "creep":
        data = [replace(r, j6_deg=r.j6_deg+max(0, i-36)*.001) for i, r in enumerate(data)]
    elif fault == "other":
        data[36] = replace(data[36], other_max_deg=.1)
    elif fault == "missing_reset":
        data = [replace(r, reset=0) for r in data]
    elif fault == "held_reset":
        data = [replace(r, reset=int(i >= 32)) for i,r in enumerate(data)]
    elif fault == "short":
        data = data[:57]
    elif fault == "premature_release":
        data = [replace(r, demand=int(20 <= i < 30)) for i,r in enumerate(data)]
    elif fault == "start":
        data[40] = replace(data[40], start=1)
    elif fault == "gap":
        del data[20]
    elif fault == "duplicate":
        data[30] = data[29]
    elif fault == "nan":
        data[22] = replace(data[22], j6_deg=float("nan"))
    elif fault == "no_run":
        data = [replace(r, run=0) for r in data]
    elif fault == "late_stop":
        limits = replace(limits, max_settle_us=9019)
    elif fault == "overrun":
        limits = replace(limits, max_overrun_deg=.181)
    try:
        result = analyze(data, limits, 1)
    except ValueError as exc:
        assert reason in str(exc)
    else:
        assert not result["numerical_checks_passed"] and not result["motion_authorized"]
        assert reason in " ".join(result["issues"])


def test_read_only_pcfb_report_cannot_claim_a_stop() -> None:
    info: dict[str, Any] = {
        "scope": "RESET diagnostics", "completed": True,
        "run_stop_verified": False, "board": {"firmware": "PCFB7"},
        "feedback": {"samples": 3, "motion_tx": 0, "rows": [
            {"completed_us": t, "q_rad": [0.] * 5 + [i*.001, 0.]}
            for i,t in enumerate((5, 10, 16))]},
        "stop_checks": {"reset-ack": {"elapsed_us": 480}},
    }
    result = baseline(info)
    assert result["evidence"] == "diagnostic_only" and result["motion_authorized"] is False
    assert result["max_gap_us"] == 6
    assert result["j6_span_deg"] == pytest.approx(.114591559)
    assert result["settle_upper_us"] is None
    for override in ({"completed": False}, {"run_stop_verified": True}, {"scope": "unknown"}):
        with pytest.raises(ValueError):
            baseline({**info, **override})
    info["feedback"]["motion_tx"] = 1
    with pytest.raises(ValueError):
        baseline(info)


def test_cli_requires_profile_and_keeps_simulation_distinct(tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    path, profile = tmp_path/"trial.csv", tmp_path/"plan.json"
    rows = [asdict(row) for row in recording()]
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plan = dict(case="pc_loss", direction=1, source="synthetic", limits=asdict(LIMITS))
    profile.write_text(json.dumps(plan), encoding="utf8")
    assert main(["trace", str(profile), str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["source"] == "synthetic" and output["motion_authorized"] is False
    assert output["case"] == "pc_loss" and len(output["trace_sha256"]) == 64
    for bad in ({"limits": {}}, {"direction": True}, {"case": "unknown"},
                {"source": "CAN"}, {"limits": {**asdict(LIMITS), "min_hold_us": 0}}):
        profile.write_text(json.dumps({**plan, **bad}), encoding="utf8")
        assert main(["trace", str(profile), str(path)]) == 2
        assert "error" in json.loads(capsys.readouterr().out)


def test_reversing_with_net_positive_travel_is_not_a_direction_check() -> None:
    data = recording()
    data[15] = replace(data[15], j6_deg=.17)
    with pytest.raises(ValueError, match="reversal"):
        analyze(data, LIMITS, 1)


def test_long_motion_window_does_not_cover_an_already_stopped_axis() -> None:
    data = [replace(s, j6_deg=min(.12, s.j6_deg)) for s in recording()]
    with pytest.raises(ValueError, match="ongoing motion"):
        analyze(data, replace(LIMITS, motion_window_us=18000), 1)


def test_coverage_excludes_synthetic_missing_malformed_and_relabelled_records(tmp_path: Path) -> None:
    def save(name: str, case: str, source: str, *, shift: int = 0) -> None:
        values = [asdict(replace(s, j6_deg=s.j6_deg+shift)) for s in recording()]
        with (tmp_path/f"{name}.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
        plan = {"case": case, "source": source, "direction": 1, "limits": asdict(LIMITS)}
        (tmp_path/f"{name}.plan.json").write_text(json.dumps(plan), encoding="utf8")

    assert coverage(tmp_path)["missing_cases"] == list(CASES)
    save("test", "usb_loss", "synthetic", shift=3)
    save("a", "pc_loss", "independent_recorder")
    save("b", "can_loss", "independent_recorder")
    path = tmp_path/"b.csv"
    path.write_text(path.read_text(encoding="utf8").replace("0.003", "0.003000"), encoding="utf8")
    save("single", "guard_open", "independent_recorder", shift=5)
    (tmp_path/"orphan.csv").write_text("bad", encoding="utf8")
    (tmp_path/"incomplete.plan.json").write_text("{}", encoding="utf8")
    result = coverage(tmp_path)
    assert result["duplicate_recordings"] == ["a", "b"]
    assert result["candidate_count"] == 1 and result["unresolved_count"] == 5
    assert set(result["missing_cases"]) == set(CASES)-{"guard_open"}
    assert not result["source_verified"] and not result["motion_authorized"]
    assert main(["coverage", str(tmp_path)]) == 1


@pytest.mark.parametrize("bad_csv", ["", "t_us,x\n1,4\n", "t_us,t_us\n1,2\n"])
def test_incomplete_sensor_files_are_rejected(tmp_path: Path, bad_csv: str) -> None:
    path = tmp_path/"incomplete.csv"
    path.write_text(bad_csv, encoding="utf8")
    plan = dict(case="guard_open", direction=1, source="independent_recorder", limits=asdict(LIMITS))
    profile = tmp_path/"incomplete.plan.json"
    profile.write_text(json.dumps(plan), encoding="utf8")
    assert main(["trace", str(profile), str(path)]) == 2
    assert coverage(tmp_path)["candidate_count"] == 0


STEP_LIMITS = StepLimits(max_gap_us=1100, clock_error_us=10, angle_error_deg=.001,
                         quiet_band_deg=.01, min_hold_us=5000, max_settle_us=5000,
                         max_j6_deg=1.1, max_overrun_deg=.05, max_other_deg=.05,
                         target_tolerance_deg=.05, torque_error_nm=.02, max_run_off_us=5000,
                         max_start_us=7000)


def nominal(direction: int) -> list[StepSample]:
    return [StepSample(t_us=i*1000, start=int(10 <= i < 12), run=int(12 <= i < 37),
                       stop_request=int(i >= 35), j6_deg=8.+direction*min(1., max(0, i-13)*.05),
                       other_max_deg=.004, j6_torque_nm=direction*.25)
            for i in range(55)]


@pytest.mark.parametrize("direction", (-1, 1))
def test_normal_step_separate_from_protective_stop(direction: int) -> None:
    result = analyze_step(nominal(direction), STEP_LIMITS, direction)
    assert not result["motion_authorized"] and result["numerical_checks_passed"]
    assert result["signed_travel_deg"] == pytest.approx(direction)
    assert result["target_error_upper_deg"] == pytest.approx(.002)
    assert result["motion_start_upper_us"] == 5020
    assert result["run_off_upper_us"] == 3020
    assert result["electrical_upper_us"] is None
    assert result["torque_upper_nm"] == pytest.approx(.27)
    assert result["debug_limit_nm"] == 7


@pytest.mark.parametrize("step", [False, True])
def test_plan_and_sample_templates_work_with_cli(tmp_path: Path, step: bool,
        capsys: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).resolve().parents[1]/"firmware"/"stop_validation"
    prefix = "step-" if step else ""
    plan = json.loads((root/f"{prefix}plan.example.json").read_text(encoding="utf8"))
    limits = STEP_LIMITS if step else LIMITS
    assert set(plan["limits"]) == set(asdict(limits))
    assert all(value is None for value in plan["limits"].values())
    samples = nominal(1) if step else recording()
    header = (root/f"{prefix}trace.example.csv").read_text(encoding="utf8").strip().split(",")
    assert header == [field.name for field in fields(samples[0])]
    profile, trace = tmp_path/"check.plan.json", tmp_path/"check.csv"
    plan.update(case="j6_step" if step else "bridge_loss", direction=1, source="synthetic",
                limits=asdict(limits))
    profile.write_text(json.dumps(plan), encoding="utf8")
    with trace.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=header)
        writer.writeheader()
        writer.writerows(asdict(s) for s in samples)
    assert main(["trace", str(profile), str(trace)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["numerical_checks_passed"] and not result["motion_authorized"]
    assert coverage(tmp_path)["step_missing"]
    assert coverage(tmp_path)["candidate_count"] == 0


@pytest.mark.parametrize(("case", "reason"), [
    ("incomplete", "target"), ("reverse", "direction"), ("torque", "torque"),
    ("early", "before"), ("restart", "run"), ("drift", "drift"), ("late", "start"),
    ("missed_stop", "stop_request"), ("overshoot", "travel"), ("other", "other"),
])
def test_step_rejects_bad_measurements(case: str, reason: str) -> None:
    data = nominal(1)
    limits = STEP_LIMITS
    if case == "incomplete":
        data = [replace(s, j6_deg=min(8.6, s.j6_deg)) for s in data]
    elif case == "reverse":
        data = nominal(-1)
    elif case == "torque":
        data[16] = replace(data[16], j6_torque_nm=-6.99)
    elif case == "early":
        data[6] = replace(data[6], j6_deg=8.3)
    elif case == "restart":
        data[-1] = replace(data[-1], run=1)
    elif case == "drift":
        data[-1] = replace(data[-1], j6_deg=9.03)
    elif case == "late":
        limits = replace(limits, max_start_us=5019)
    elif case == "missed_stop":
        data = [replace(s, stop_request=0) for s in data]
    elif case == "overshoot":
        data[30] = replace(data[30], j6_deg=9.25)
    elif case == "other":
        data[42] = replace(data[42], other_max_deg=.06)
    try:
        result = analyze_step(data, limits, 1)
    except ValueError as exc:
        assert reason in str(exc)
    else:
        assert not result["numerical_checks_passed"] and reason in result["issues"]

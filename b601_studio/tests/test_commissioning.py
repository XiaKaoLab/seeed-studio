# Verify commissioning gates and fail-closed jog rollback.
# Created on 2026-12-19, updated 2026-12-25
# @author: https://github.com/Linmoqian
"""Unit tests for Stage 2 cold-start commissioning, calibration persistence, and exit gates."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.calibration import CalibrationStore
from b601_studio.backend.controller import B601Controller


def test_stage2_full_commissioning_workflow_and_persistence(tmp_path):
    cal_path = tmp_path / "calibration.json"
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=cal_path)
    try:
        # Initially 0/5 gates passed
        r0 = ctrl.get_commissioning_status()
        assert r0["passed_count"] == 0
        assert r0["ready_for_stage3"] is False

        # Gate 1: Scan ID 1..7
        devs = ctrl.scan_bus()
        assert sum(1 for d in devs if d["online"]) == 7

        # Gate 2: Apply & verify firmware canTimeout <= 500 ms
        tmo = ctrl.audit_can_timeouts(apply_safe_default=True, timeout_ms=300)
        assert all(r["ok"] and r["timeout_ms"] == 300 and r["timeout_raw"] == 6000 for r in tmo["results"])

        # Gate 3: Safe single-axis jog & direction verification
        res_jog = ctrl.safe_single_axis_jog(1, 5.0)
        assert res_jog["ok"] is True
        for cid in range(1, 8):
            ctrl.update_joint_calibration(cid, direction=1, direction_verified=True)

        # Gate 4: Disable + set zero on all 7 axes
        for cid in range(1, 8):
            ctrl.disable_joint(cid)
            ctrl.set_zero(cid)

        # Gate 5: Rehearse E-STOP interlock
        ctrl.emergency_stop()  # Explicit manual rehearsal, not an automatic trip.

        final = ctrl.get_commissioning_status()
        assert final["passed_count"] == 5
        assert final["ready_for_stage3"] is True

        # Reload from disk and verify full persistence
        reloaded = CalibrationStore(path=cal_path)
        rep = reloaded.stage2_gate_report()
        assert rep["ready_for_stage3"] is True
        assert rep["joints"][0]["can_timeout_ms"] == 300
    finally:
        ctrl.stop()


def test_safe_jog_blocks_excessive_step_and_full_power(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        # > 10 deg rejected
        with pytest.raises(ValueError):
            ctrl.safe_single_axis_jog(2, 15.0)

        # FULL_POWER rejected for Stage 2 commissioning jog
        ctrl.set_safety_profile("FULL_POWER")
        with pytest.raises(PermissionError):
            ctrl.safe_single_axis_jog(2, 5.0)
    finally:
        ctrl.stop()


def test_isolated_jog_and_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from b601_studio.backend.protocol.robstride import CanFrame
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.disable_all()
        sent: list[tuple[int,int]] = []
        send = ctrl.bus.send

        def record(frame: CanFrame, periodic: bool = False) -> None:
            sent.append(((frame.arbitration_id >> 24) & 31, frame.arbitration_id & 255))
            send(frame, periodic=periodic)

        monkeypatch.setattr(ctrl.bus, "send", record)
        ctrl.safe_single_axis_jog(6, .5)
        for _ in range(10):
            ctrl._step_once(time.perf_counter(), .005)
        assert [axis for kind,axis in sent if kind == 3] == [6]
        assert [axis for kind,axis in sent if kind == 1] == [6]*10
        assert all(j.motor_mode=="RESET" for j in ctrl.joints if j.can_id!=6)
        ctrl._jog_until_s = 0
        ctrl._step_once(time.perf_counter(), .005)
        assert ctrl.mode.value=="IDLE" and all(j.motor_mode=="RESET" for j in ctrl.joints)
        for bad in (float("nan"),0,float("inf")):
            with pytest.raises(ValueError):
                ctrl.safe_single_axis_jog(6,bad)
    finally:
        ctrl.stop()


@pytest.mark.parametrize("scenario", ["estop", "other_fault", "missed", "enable_timeout"])
def test_jog_interlocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    import time
    from b601_studio.backend.bus.base import BatchReplies
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.disable_all()
        if scenario == "enable_timeout":
            monkeypatch.setattr(ctrl, "_send_and_read_status", lambda *args, **kw: False)
            with pytest.raises(RuntimeError):
                ctrl.safe_single_axis_jog(6,.5)
        else:
            ctrl.safe_single_axis_jog(6,.5)
            with pytest.raises(PermissionError):
                ctrl.enable_all()
            if scenario == "estop":
                ctrl.emergency_stop("jog test")
            elif scenario == "other_fault":
                ctrl.bus.inject_fault(2,"undervoltage")
            else:
                monkeypatch.setattr(ctrl.bus,"exchange_batch",lambda *args,**kw: BatchReplies())
            base = time.perf_counter()
            for k in range(22 if scenario == "missed" else 3):  # 105 ms of silence
                ctrl._step_once(base + k * .005, .005)
        assert ctrl.estop_active and ctrl.mode.value=="IDLE"
        assert all(vm.mode.name == "RESET" for vm in ctrl.bus.motors.values())
        if scenario == "enable_timeout":
            # All acknowledgements were suppressed, including the rollback.
            assert all(j.motor_mode == "UNKNOWN" for j in ctrl.joints)
            assert not ctrl.calibration.interlocks_verified
        else:
            assert all(j.motor_mode == "RESET" for j in ctrl.joints)
    finally:
        ctrl.stop()


def test_jog_rejects_unverified_transport_before_tx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.disable_all()
        with monkeypatch.context() as patch:
            patch.setattr(ctrl, "bus", object())
            with pytest.raises(PermissionError):
                ctrl.safe_single_axis_jog(6, .5)
    finally:
        ctrl.stop()


@pytest.mark.parametrize("sign", [-1, 1])
def test_j6_quantized_effort_budget(sign: int) -> None:
    from b601_studio.backend.config import B601_RS_JOINTS
    from b601_studio.backend.protocol.robstride import encode_mit_frame
    from b601_studio.backend.safety import SafetyGuard

    guard = SafetyGuard()
    spec = B601_RS_JOINTS[5]
    assert guard.max_torque_for(spec) == 7.
    frame = encode_mit_frame(6, spec.motor_model, 0., kp=10., kd=1., torque=sign*6.)
    assert guard.jog_effort_allowed(spec, frame, 0., 0.)
    assert not guard.jog_effort_allowed(spec, frame, -sign*.08, -sign*.4)
    assert not guard.jog_effort_allowed(spec, frame, float("nan"), 0.)


def test_j6_disconnect_latches_stop(tmp_path: Path) -> None:
    import time
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.disable_all()
        ctrl.safe_single_axis_jog(6, .5)
        ctrl._step_once(time.perf_counter(), .005)
        ctrl.bus.disconnect()
        ctrl._step_once(time.perf_counter(), .005)
        assert ctrl.estop_active and ctrl.mode.value == "IDLE" and ctrl._jog_axis is None
        assert "unconfirmed" in ctrl.safety.last_trip_reason
    finally:
        ctrl.stop()

@pytest.mark.parametrize("delta_deg", [1, -1, 5, -5, 10, -10])
def test_j6_virtual_presets(tmp_path: Path, delta_deg: int) -> None:
    import time
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.disable_all()
        motor = ctrl.bus.motors[6]
        motor.position = 0.016452
        ctrl.disable_all()
        initial_rad = motor.position
        ctrl.safe_single_axis_jog(6, delta_deg)
        for _ in range(100):
            ctrl._step_once(time.perf_counter(), .005)
            assert all(j.motor_mode == "RESET" for j in ctrl.joints if j.can_id != 6)
        assert (motor.position - initial_rad) * delta_deg > 0
        ctrl._jog_until_s = 0
        ctrl._step_once(time.perf_counter(), .005)
        assert not ctrl.estop_active and ctrl.mode.value == "IDLE"
        assert all(j.motor_mode == "RESET" for j in ctrl.joints)
    finally:
        ctrl.stop()

# Regression tests for enable rollback, latched stops and J6 diagnostics.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from pathlib import Path
from typing import Any
import pytest

from b601_studio.backend.controller import B601Controller
from b601_studio.backend.t2can_shadow import describe_fault


def test_partial_enable_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path/"cal.json")
    try:
        c.disable_all()
        calls = []
        original = c._send_and_read_status

        def send(frame: Any, j: Any, periodic: bool = False) -> bool:
            calls.append(j.can_id)
            if len(calls) == 2:
                return False
            if len(calls) == 3:
                raise OSError("lost first stop")
            return original(frame, j, periodic)

        with monkeypatch.context() as patch:
            patch.setattr(c, "_send_and_read_status", send)
            with pytest.raises(RuntimeError, match="J2"):
                c.enable_all()
        assert calls == [1, 2, 1, 2, 3, 4, 5, 6, 7]
        assert c.estop_active and c.mode.value == "IDLE"
        assert not c.calibration.interlocks_verified
    finally:
        c.stop()


def test_physical_enable_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path/"cal.json")
    try:
        c.disable_all()
        with monkeypatch.context() as patch:
            patch.setattr(type(c.bus), "is_virtual", property(lambda self: False))
            patch.setattr(c.bus, "send", lambda *a, **kw: pytest.fail("unexpected transmit"))
            with pytest.raises(PermissionError):
                c.enable_joint(6)
            c.mode = c.mode.MIT_JOINT
            with pytest.raises(PermissionError):
                c.enable_all()
            c.mode = c.mode.IDLE
            c.safety.set_profile(c.safety.profile.FULL_POWER)
            with pytest.raises(PermissionError):
                c.enable_all()
    finally:
        c.stop()


def test_j6_rejected_sample() -> None:
    raw = "J6OBS FAULT code=2 id=180006ff gap_us=0 data=802c80847fff010e off=1 elapsed_us=11902"
    assert "dq_rad_s=0.133" in describe_fault(raw)
    assert describe_fault(raw).startswith(raw)
    assert describe_fault("J6OBS FAULT code=3") == "J6OBS FAULT code=3"


def test_session_evidence_isolated(tmp_path: Path) -> None:
    c = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path/"cal.json")
    try:
        sim = c.calibration
        sim.interlocks_verified = True
        sim.get(1).direction_verified = True
        c._select_calibration(False)
        assert c.calibration.path != sim.path
        assert not c.calibration.interlocks_verified
        assert not c.calibration.get(1).direction_verified
        c.calibration.get(1).zero_verified = True
        c.calibration.save()
        c._select_calibration(False)
        assert not c.calibration.get(1).zero_verified
        c._select_calibration(True)
        assert c.calibration is sim and sim.interlocks_verified
    finally:
        c.stop()

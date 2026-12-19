# Verify STOP attribution, fail-closed partial shutdown and isolated fault injection.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any

import pytest

from b601_studio.backend.controller import B601Controller, ControlMode
from b601_studio.backend.bus.hardware_bus import HardwareCanBus
from b601_studio.backend.protocol.robstride import CanFrame, CommunicationType


@pytest.fixture
def arm(tmp_path: Path) -> Iterator[B601Controller]:
    c = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path/"cal.json")
    try:
        yield c
    finally:
        c.stop()


@pytest.mark.parametrize("failure", [
    "no_reply", "io", "wrong_host", "wrong_axis", "old_frame", "short", "standard",
    "echo", "run", "reserved", "fault", "hot", "type21",
])
def test_disable_never_claims_partial_success(arm: B601Controller, monkeypatch: pytest.MonkeyPatch,
                                               tmp_path: Path, failure: str) -> None:
    original = arm.bus.recv
    attempts: list[int] = []

    def reply(*args: Any, **kwargs: Any) -> CanFrame | None:
        frame = original(*args, **kwargs)
        assert frame is not None
        axis = (frame.arbitration_id >> 8) & 255
        attempts.append(axis)
        if axis != 2:
            return frame
        if failure == "no_reply":
            return None
        if failure == "io":
            raise OSError("lost transport")
        if failure == "wrong_host":
            frame.arbitration_id ^= 1
        if failure == "wrong_axis":
            frame.arbitration_id ^= 1 << 8
        if failure == "old_frame":
            frame.timestamp -= 1.
        if failure == "short":
            frame.data = frame.data[:4]
        if failure == "standard":
            frame.is_extended_id = False
        if failure == "echo":
            frame.direction = "TX"
        if failure == "run":
            frame.arbitration_id |= 2 << 22
        if failure == "reserved":
            frame.arbitration_id |= 3 << 22
        if failure == "fault":
            frame.arbitration_id |= 1 << 17
        if failure == "hot":
            frame.data = frame.data[:6] + (750).to_bytes(2, "big")
        if failure == "type21":
            frame.arbitration_id = (21 << 24) | (axis << 8) | arm.host_id
        return frame

    arm.calibration.interlocks_verified = True
    monkeypatch.setattr(arm.bus, "recv", reply)
    result = arm.disable_all()
    assert attempts == list(range(1, 8))
    assert result["ok"] is False and result["estop"] is True
    assert arm.estop_active and arm.mode is ControlMode.IDLE
    assert not arm.calibration.interlocks_verified
    assert result["unconfirmed_ids"] == ([] if failure in ("fault", "hot") else [2])
    assert result["unsafe_ids"] == ([2] if failure in ("fault", "hot") else [])
    assert result["mechanical_stop_verified"] is False
    assert arm.logger.flush()
    assert (tmp_path/result["blackbox_file"]).exists()
    assert arm.logger.status_dict()["last_saved_file"] == result["blackbox_file"]
    events = [json.loads(row) for row in (tmp_path/"events.jsonl").read_text(encoding="utf8").splitlines()]
    stop = next(row for row in events if row["event"] == "emergency_stop")
    assert stop["detail"]["unconfirmed_ids"] == result["unconfirmed_ids"]
    assert stop["detail"]["unsafe_ids"] == result["unsafe_ids"]


def test_missing_single_ack_escalates(arm: B601Controller, monkeypatch: pytest.MonkeyPatch) -> None:
    original = arm.bus.recv
    def drop(*args: Any, **kwargs: Any) -> CanFrame | None:
        frame = original(*args, **kwargs)
        return None if frame and (frame.arbitration_id >> 8) & 255 == 6 else frame
    monkeypatch.setattr(arm.bus, "recv", drop)
    result = arm.disable_joint(6)
    assert not result["ok"] and result["unconfirmed_ids"] == [6]
    assert arm.estop_active and arm.mode is ControlMode.IDLE
    assert arm.joints[5].motor_mode == "UNKNOWN"
    with pytest.raises(PermissionError):
        arm.set_zero(6)


def test_ack_is_not_mechanical_stop(arm: B601Controller) -> None:
    result = arm.emergency_stop()
    assert result["ok"] and result["unconfirmed_ids"] == [] and result["unsafe_ids"] == []
    assert result["mechanical_stop_verified"] is False
    assert arm.calibration.interlocks_verified


def test_physical_raw_motion_cannot_bypass_gate(arm: B601Controller, monkeypatch: pytest.MonkeyPatch) -> None:
    arm.disable_all()
    monkeypatch.setattr(type(arm.bus), "is_virtual", property(lambda _: False))
    def reject(*args: Any, **kwargs: Any) -> None:
        pytest.fail("raw physical transmit bypassed the controller")
    monkeypatch.setattr(arm.bus, "send", reject)
    for op in (CommunicationType.ENABLE, CommunicationType.OPERATION_CONTROL,
               CommunicationType.WRITE_PARAMETER, CommunicationType.SET_ZERO_POSITION):
        with pytest.raises(PermissionError):
            arm.send_raw_frame(op, 0, 6, "")
    for parameter in ("iq_ref", "spd_ref", "loc_ref", "run_mode", "limit_torque", "canTimeout"):
        with pytest.raises(PermissionError):
            arm.write_parameter(6, parameter, 0)
    with pytest.raises(PermissionError):
        arm.safe_single_axis_jog(6, 1.)


def test_disconnect_active_whole_arm_latches_once(arm: B601Controller) -> None:
    arm.bus.disconnect()
    arm._step_once(1., .005)
    assert arm.estop_active and arm.mode is ControlMode.IDLE
    assert arm.logger.total_dumps == 1
    arm._step_once(1.005, .005)
    assert arm.logger.total_dumps == 1


def test_unknown_survives_next_idle_tick(arm: B601Controller, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arm.bus, "recv", lambda **kw: None)
    arm.disable_all()
    arm._step_once(time.perf_counter(), .005)
    assert all(j.motor_mode == "UNKNOWN" for j in arm.joints)


def test_late_good_reply_must_not_erase_silence(arm: B601Controller) -> None:
    arm.safety.mark_active(100.)
    assert arm.safety.evaluate_motor_health(6, 30., [], True, now=100.05) is None
    trip = arm.safety.evaluate_motor_health(6, 30., [], True, now=100.101)
    assert trip and "超时" in trip


def test_stalled_loop_dispatches_only_stop_on_resume(arm: B601Controller,
        monkeypatch: pytest.MonkeyPatch) -> None:
    arm.safety.mark_active(100.)
    sent: list[int] = []
    send = arm.bus.send
    def observe(frame: CanFrame, **kwargs: Any) -> None:
        sent.append(frame.arbitration_id >> 24)
        send(frame, **kwargs)
    monkeypatch.setattr(arm.bus, "send", observe)
    arm._step_once(100.051, .005)
    assert sent == [4]*7
    assert arm.estop_active and "超时" in str(arm.safety.last_trip_reason)


@pytest.mark.parametrize("case", ["stale", "future", "foreign", "reserved"])
def test_active_loop_rejects_invalid_feedback(arm: B601Controller,
        monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    exchange = arm.bus.exchange_batch
    def invalid(*args: Any, **kwargs: Any) -> Any:
        frames = exchange(*args, **kwargs)
        if case == "foreign":
            frames[6].arbitration_id ^= 1
        elif case == "reserved":
            frames[6].arbitration_id |= 3 << 22
        else:
            frames[6].timestamp += -2 if case == "stale" else 2
        return frames
    monkeypatch.setattr(arm.bus, "exchange_batch", invalid)
    arm.safety.mark_active(100.)
    for i in range(1 if case == "reserved" else 3):
        assert not arm.estop_active
        arm._step_once(100.+i*.005, .005)
    assert arm.estop_active and arm.mode is ControlMode.IDLE
    assert not arm.calibration.interlocks_verified


@pytest.mark.parametrize(("field", "bad"), [
    ("timestamp", 0), ("timestamp", float("nan")), ("timestamp", None),
    ("is_rx", False), ("is_extended_id", False), ("is_fd", True), ("is_error_frame", True),
    ("is_remote_frame", True), ("dlc", 7), ("arbitration_id", 1 << 29),
])
def test_adapter_rejects_ambiguous_rx(field: str, bad: Any) -> None:
    msg = SimpleNamespace(arbitration_id=0x020006ff, is_rx=True, is_extended_id=True,
                          is_fd=False, is_error_frame=False, is_remote_frame=False,
                          dlc=8, data=bytes(8), timestamp=time.time())
    bus = HardwareCanBus()
    bus._bus = SimpleNamespace(recv=lambda timeout: msg)
    assert bus.recv() is not None
    setattr(msg, field, bad)
    assert bus.recv() is None and bus.error_count == 1


@pytest.mark.parametrize("case", ["lost", "write", "reordered", "fault", "future", "foreign"])
def test_physical_dispatch_sends_all_before_receiving(arm: B601Controller,
        monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    send, recv = arm.bus.send, arm.bus.recv
    tx: list[int] = []
    replies: list[CanFrame] = []

    def transmit(frame: CanFrame, **kwargs: Any) -> None:
        axis = frame.arbitration_id & 255
        assert frame.arbitration_id >> 24 == 4
        tx.append(axis)
        if case == "write" and axis == 1:
            raise OSError("inject adapter write error")
        send(frame)
        reply = recv()
        assert reply is not None
        if axis == 1:
            if case == "lost":
                return
            if case == "future":
                reply.timestamp += 5
            if case == "foreign":
                reply.arbitration_id ^= 1
        replies.append(reply)
        if axis == 7 and case == "fault":
            replies.append(CanFrame((21 << 24) | (3 << 8) | arm.host_id, bytes(8)))

    def receive(timeout: float) -> CanFrame | None:
        assert tx == list(range(1, 8)) and timeout > 0
        if replies:
            return replies.pop()
        time.sleep(timeout)
        return None

    monkeypatch.setattr(type(arm.bus), "is_virtual", property(lambda _: False))
    monkeypatch.setattr(arm.bus, "send", transmit)
    monkeypatch.setattr(arm.bus, "recv", receive)
    result = arm.emergency_stop()
    assert tx == list(range(1, 8))
    assert result["ok"] is (case == "reordered")
    assert result["unsafe_ids"] == ([3] if case == "fault" else [])
    assert result["unconfirmed_ids"] == ([] if case in ("reordered", "fault") else [1])
    assert not arm.calibration.interlocks_verified
    assert not result["mechanical_stop_verified"]
    if result["unconfirmed_ids"]:
        assert arm.joints[0].motor_mode == "UNKNOWN"


def test_auto_trip_cannot_award_rehearsal(arm: B601Controller) -> None:
    assert arm.emergency_stop("watchdog")["ok"]
    assert not arm.calibration.interlocks_verified
    assert arm.get_commissioning_status()["evidence_scope"] == "simulation"
    arm._select_calibration(False)
    assert all(j.motor_mode == "UNKNOWN" for j in arm.joints)


def test_zero_needs_fresh_status(arm: B601Controller, monkeypatch: pytest.MonkeyPatch) -> None:
    assert arm.disable_all()["ok"]
    arm.calibration.get(6).zero_verified = True
    monkeypatch.setattr(arm.bus, "recv", lambda **kw: None)
    with pytest.raises(PermissionError, match="未确认"):
        arm.set_zero(6)
    assert not arm.calibration.get(6).zero_verified
    assert arm.estop_active


def test_incomplete_blackbox_is_not_listed(arm: B601Controller, tmp_path: Path) -> None:
    name = arm.logger.trigger_blackbox_dump("invalid", safety_status={"bad": float("nan")})
    assert arm.logger.flush()
    status = arm.logger.status_dict()
    assert status["last_saved_file"] is None and status["last_failed_file"] == name
    assert not arm.logger.list_blackbox_files() and not list(tmp_path.glob("*.part"))
    assert "blackbox_write_failed" in [ev["event"] for ev in arm.logger.recent_events()]
    valid = arm.emergency_stop()
    assert arm.logger.flush()
    assert arm.logger.last_saved_file == valid["blackbox_file"]


def test_stop_api_reports_partial_failure(arm: B601Controller, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from b601_studio.backend import server
    monkeypatch.setattr(server, "controller", arm)
    client = TestClient(server.app)  # No lifespan or background control threads.
    assert client.post("/api/disable").json()["mechanical_stop_verified"] is False
    monkeypatch.setattr(arm.bus, "recv", lambda **kw: None)
    for path in ("/api/estop", "/api/disable", "/api/joints/6/disable", "/api/mode"):
        response = client.post(path, json={"mode": "IDLE"} if path == "/api/mode" else None)
        assert response.status_code == 409
        body = response.json()
        assert not body["ok"] and body["estop"]
        assert body["unconfirmed_ids"] == list(range(1, 8))
        assert "机械停稳未验证" in body["detail"]

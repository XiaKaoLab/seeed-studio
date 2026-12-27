# Verify STOP attribution, fail-closed partial shutdown and isolated fault injection.
# Created on 2026-12-19, updated 2026-12-25
# @author: https://github.com/Linmoqian
from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import time
from typing import Any

import pytest

from b601_studio.backend.controller import B601Controller, ControlMode
from b601_studio.backend.bus.hardware_bus import HardwareCanBus
from b601_studio.backend.bus.dual_bus import DualCanBus
from b601_studio.backend.config import CAN_TX_TIMEOUT_S
from b601_studio.backend.protocol.robstride import (
    CanFrame, CommunicationType, MotorMode, encode_status_frame,
)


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
    assert result["reset_ids"] == [j for j in range(1, 8) if j not in result["unconfirmed_ids"]]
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
    trip = arm.safety.evaluate_motor_health(6, 30., [], True, now=100.151)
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
    arm._step_once(100.101, .005)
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
    for i in range(1 if case == "reserved" else 22):  # 0 through 105 ms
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


@pytest.mark.parametrize("case", ["ok", "wrong_channel", "undated_fault"])
def test_adapter_pair_preserves_channel_and_fault_evidence(arm: B601Controller,
        monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    # Route through both HardwareCanBus instances with a python-can API double.
    rx: dict[str, list[SimpleNamespace]] = {"A": [], "B": []}
    tx: list[tuple[str, int, int, float]] = []
    waited_with_pending_data: list[str] = []

    def adapter(channel: str, **_kwargs: Any) -> SimpleNamespace:
        def send(msg: SimpleNamespace, timeout: float) -> None:
            axis = msg.arbitration_id & 255
            tx.append((channel, axis, msg.arbitration_id >> 24, timeout))
            status = encode_status_frame(arm.host_id, axis, arm.joints[axis-1].model, 0, 0, 0, 25,
                                         MotorMode.RESET)
            packet = SimpleNamespace(arbitration_id=status.arbitration_id, data=status.data,
                                     is_extended_id=True, is_rx=True, is_remote_frame=False,
                                     is_error_frame=False, is_fd=False, dlc=8, timestamp=time.time())
            dest = "A" if axis == 6 and case == "wrong_channel" else channel
            if axis == 6 and case == "undated_fault":
                fault = SimpleNamespace(**vars(packet))
                fault.arbitration_id = (21 << 24) | (axis << 8) | arm.host_id
                fault.timestamp = 0.
                rx[dest].append(fault)
            rx[dest].append(packet)

        def recv(timeout: float) -> SimpleNamespace | None:
            if rx[channel]:
                return rx[channel].pop(0)
            if timeout > 0 and any(rx.values()):
                waited_with_pending_data.append(channel)
            return None
        return SimpleNamespace(send=send, recv=recv, shutdown=lambda: None)

    monkeypatch.setitem(sys.modules, "can", SimpleNamespace(
        interface=SimpleNamespace(Bus=adapter), Message=SimpleNamespace))
    dual = DualCanBus(HardwareCanBus(channel="A"), HardwareCanBus(channel="B"))
    dual.connect()
    monkeypatch.setattr(arm, "bus", dual)
    try:
        result = arm.emergency_stop()
        assert tx == [("A" if i < 4 else "B", i, 4, CAN_TX_TIMEOUT_S) for i in range(1, 8)]
        assert result["unconfirmed_ids"] == ([6] if case == "wrong_channel" else [])
        assert result["unsafe_ids"] == ([6] if case == "undated_fault" else [])
        assert result["ok"] is (case == "ok")
        assert dual.stats()["error_count"] == int(case != "ok")
        assert not waited_with_pending_data
    finally:
        dual.disconnect()


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("case", [
    "clean", "fault", "run", "active_run", "broadcast_run", "hot", "other_hot",
    "reserved", "drain_io", "active_only", "flood",
])
def test_queue_after_stop_cannot_hide_conflicting_evidence(
        arm: B601Controller, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        case: str, single: bool) -> None:
    replies: list[CanFrame] = []
    tx: list[int] = []
    last_axis = 6 if single else 7
    if case == "flood":
        # The receive queue never runs dry. Advance only this module's clock.
        times = iter(i * .00005 for i in range(1500))
        monkeypatch.setattr("b601_studio.backend.controller.time", SimpleNamespace(
            time=time.time, perf_counter=lambda: next(times)))

    def status(axis: int, mode: MotorMode = MotorMode.RESET, temp: float = 25.) -> CanFrame:
        return encode_status_frame(arm.host_id, axis, arm.joints[axis-1].model, 0, 0, 0, temp, mode)

    def send(frame: CanFrame, periodic: bool = False) -> None:
        assert not periodic
        assert frame.arbitration_id >> 24 == CommunicationType.DISABLE
        axis = frame.arbitration_id & 255
        tx.append(axis)
        reply = status(axis)
        first_batch = len(tx) <= (1 if single else 7)
        if first_batch and case == "active_only" and axis == 6:
            reply.arbitration_id += (24 - 2) << 24
        replies.append(reply)
        if not first_batch or axis != last_axis:
            return
        if case == "fault":
            replies.append(CanFrame((21 << 24) | (6 << 8) | arm.host_id, bytes(8)))
        elif case == "other_hot":
            replies.append(status(2, temp=75.))
        elif case in ("run", "active_run", "broadcast_run", "hot", "reserved"):
            tail = status(6, MotorMode.RUN if case.endswith("run") else MotorMode.RESET,
                          75. if case == "hot" else 25.)
            if case in ("active_run", "broadcast_run"):
                tail.arbitration_id += (24 - 2) << 24
                if case == "broadcast_run":
                    tail.arbitration_id |= 255
            if case == "reserved":
                tail.arbitration_id |= 3 << 22
            replies.extend([tail, status(6)])  # A later RESET cannot erase the conflict.

    def recv(timeout: float) -> CanFrame | None:
        if replies:
            return replies.pop(0)
        if timeout == 0 and case == "drain_io":
            raise OSError("reader failed after last acknowledgement")
        if timeout == 0 and case == "flood":
            return status(6)
        if timeout:
            time.sleep(timeout)
        return None

    monkeypatch.setattr(type(arm.bus), "is_virtual", property(lambda _: False))
    monkeypatch.setattr(arm.bus, "send", send)
    monkeypatch.setattr(arm.bus, "recv", recv)
    result = arm.disable_joint(6) if single else arm.disable_all()
    assert result["ok"] is (case == "clean")
    assert result["mechanical_stop_verified"] is False
    assert arm.estop_active is (case != "clean")
    if single:
        assert tx == ([6] if case == "clean" else [6, 1, 2, 3, 4, 5, 6, 7])
        if case != "clean":
            assert arm.logger.flush()
            saved = json.loads((tmp_path/result["blackbox_file"]).read_text(encoding="utf8"))["safety"]
            assert saved["ok"] is False
            assert saved["single_failure"] == result["single_failure"]
            assert saved["single_failure"]["can_id"] == 6
            if case in ("fault", "hot", "other_hot"):
                assert saved["single_failure"]["unsafe_ids"] == ([2] if case == "other_hot" else [6])
    elif case in ("fault", "hot"):
        assert result["unsafe_ids"] == [6]
    elif case == "other_hot":
        assert result["unsafe_ids"] == [2]
    elif case in ("run", "active_run", "broadcast_run", "reserved", "active_only"):
        assert result["unconfirmed_ids"] == [6] and 6 not in result["reset_ids"]
        assert arm.joints[5].motor_mode != "RESET"
    elif case in ("drain_io", "flood"):
        assert result["reset_ids"] == []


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
        assert tx == list(range(1, 8))
        if timeout == 0:
            assert not replies  # Non-blocking check after the last awaited reply.
            return None
        assert timeout > 0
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
    success = client.post("/api/disable").json()
    assert success["mechanical_stop_verified"] is False
    assert success["reset_ids"] == list(range(1, 8))
    monkeypatch.setattr(arm.bus, "recv", lambda **kw: None)
    for path in ("/api/estop", "/api/disable", "/api/joints/6/disable", "/api/mode"):
        response = client.post(path, json={"mode": "IDLE"} if path == "/api/mode" else None)
        assert response.status_code == 409
        body = response.json()
        assert not body["ok"] and body["estop"]
        assert body["unconfirmed_ids"] == list(range(1, 8))
        assert body["reset_ids"] == []
        assert "机械停稳未验证" in body["detail"]


@pytest.mark.parametrize("before_start", ["initial", "disable", "trip", "physical"])
def test_explicit_stop_cancels_one_off_sim_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        before_start: str) -> None:
    arm = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path/"cal.json", defer_virtual_enable=True)
    try:
        assert arm.mode == ControlMode.IDLE and arm.bus.tx_count == 0
        if before_start == "disable":
            arm.disable_all()
        elif before_start == "trip":
            arm.emergency_stop()
        elif before_start == "physical":
            monkeypatch.setattr(type(arm.bus), "is_virtual", property(lambda _: False))
        tx_before = arm.bus.tx_count
        arm.start()
        if before_start == "initial":
            assert arm.mode == ControlMode.MIT_JOINT and not arm.estop_active
            assert arm.bus.tx_count >= tx_before+7
        else:
            assert arm.mode == ControlMode.IDLE and arm.bus.tx_count == tx_before
            assert arm.estop_active is (before_start == "trip")
    finally:
        arm.stop()

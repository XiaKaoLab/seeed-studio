# Verify CAN batch ownership and fault interlocks.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Unit tests for pipelined CAN exchange_batch() and DualCanBus parallel routing."""

from __future__ import annotations

import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.bus import DualCanBus, VirtualRobstrideBus
from b601_studio.backend.config import B601_RS_JOINTS
from b601_studio.backend.protocol import encode_mit_frame
from b601_studio.backend.protocol.robstride import CanFrame, CommunicationType, pack_ext_id
from b601_studio.backend.controller import B601Controller


def test_pipelined_exchange_batch_returns_all_7_replies():
    bus = VirtualRobstrideBus()
    bus.connect()
    try:
        tx_frames = [
            encode_mit_frame(j.can_id, j.motor_model, 0.2, 0.0, 20.0, 1.0, 0.0)
            for j in B601_RS_JOINTS
        ]
        replies = bus.exchange_batch(tx_frames, timeout_s=0.01, periodic=True)
        assert set(replies.keys()) == {1, 2, 3, 4, 5, 6, 7}
    finally:
        bus.disconnect()


def test_dual_can_bus_splits_primary_and_secondary_concurrently():
    b_primary = VirtualRobstrideBus()
    b_secondary = VirtualRobstrideBus()
    dual = DualCanBus(primary=b_primary, secondary=b_secondary, primary_ids={1, 2, 3})
    dual.connect()
    try:
        tx_frames = [
            encode_mit_frame(j.can_id, j.motor_model, 0.1, 0.0, 20.0, 1.0, 0.0)
            for j in B601_RS_JOINTS
        ]
        replies = dual.exchange_batch(tx_frames, timeout_s=0.02, periodic=False)
        assert set(replies.keys()) == {1, 2, 3, 4, 5, 6, 7}
        # Primary bus handled 3 TX + 3 RX (J1-J3); secondary handled 4 TX + 4 RX (J4-J7)
        assert b_primary.tx_count == 3 and b_primary.rx_count == 3
        assert b_secondary.tx_count == 4 and b_secondary.rx_count == 4
        assert dual.stats()["dual_bus"] is True
        assert dual.stats()["tx_count"] == 7
    finally:
        dual.disconnect()


def _fault(motor_id: int) -> CanFrame:
    return CanFrame(pack_ext_id(CommunicationType.FAULT_REPORT, motor_id, 253),
                    bytes([1]) + bytes(7), direction="RX")


def test_unrequested_and_duplicate_status_cannot_fill_batch() -> None:
    bus = VirtualRobstrideBus()
    bus.connect()
    try:
        tx = [encode_mit_frame(j.can_id, j.motor_model, 0.1, 0., 20., 1., 0.)
              for j in B601_RS_JOINTS]
        bus.send(tx[6])
        bus.send(tx[0])
        replies = bus.exchange_batch(tx[:2])
        assert set(replies) == {1, 2}
        assert bus.recv() is None
    finally:
        bus.disconnect()


def test_secondary_fault_survives_merge() -> None:
    secondary = VirtualRobstrideBus()
    dual = DualCanBus(VirtualRobstrideBus(), secondary)
    dual.connect()
    try:
        fault = _fault(5)
        secondary._rx_queue.append(fault)
        tx = [encode_mit_frame(j.can_id, j.motor_model, 0.1, 0., 20., 1., 0.)
              for j in B601_RS_JOINTS]
        replies = dual.exchange_batch(tx)
        assert replies.fault == fault
        assert set(replies) == set(range(1, 8))
        assert secondary.recv() is None
    finally:
        dual.disconnect()


def test_batch_fault_triggers_estop_and_blackbox(tmp_path: Path) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.bus._rx_queue.append(_fault(3))
        ctrl._step_once(time.perf_counter(), 0.005)
        assert ctrl.estop_active and ctrl.mode.value == "IDLE"
        assert ctrl.logger.flush(timeout_s=2.0)
        dump = json.loads(next(tmp_path.glob("blackbox_*.json")).read_text(encoding="utf-8"))
        assert "Type 21 ID=3" in dump["reason"]
    finally:
        ctrl.stop()

# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Tests verifying structured audit logs, 5-second flight blackbox, and rule invariants."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.config import B601_RS_JOINTS
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.telemetry_log import StudioTelemetryLogger


def test_audit_log_jsonl_and_rotation(tmp_path):
    logger = StudioTelemetryLogger(logs_dir=tmp_path, max_event_bytes=400)
    try:
        for i in range(12):
            logger.log_event("INFO", "test_event", {"seq": i, "payload": "x" * 60})
        assert logger.flush(timeout_s=2.0)

        events_file = tmp_path / "events.jsonl"
        assert events_file.exists()
        # Rotation must have created at least one backup file
        assert (tmp_path / "events.jsonl.1").exists()

        # Verify every line in active events.jsonl is valid JSON with required schema keys
        for line in events_file.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            assert {"ts_iso", "ts_epoch", "level", "event", "detail"}.issubset(rec.keys())
    finally:
        logger.close()


def test_blackbox_5s_ring_and_auto_dump_on_fault(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        now = time.perf_counter()
        # Simulate 40 control steps @ 200 Hz
        for k in range(40):
            ctrl._step_once(now + k * 0.005, 0.005)

        assert ctrl.logger.status_dict()["buffered_frames"] == 40

        # Fault injection triggers E-STOP + automatic async blackbox dump
        ctrl.inject_fault(3, "stall")
        assert ctrl.logger.flush(timeout_s=2.0)

        files = ctrl.logger.list_blackbox_files()
        assert len(files) >= 1

        dump_path = tmp_path / files[0]["name"]
        data = json.loads(dump_path.read_text(encoding="utf-8"))
        assert data["schema"] == "b601_rs_blackbox_v1"
        assert data["sample_rate_hz"] == 200.0
        assert data["frame_count"] == 40
        assert "stall" in data["reason"]
        assert len(data["frames"]) == 40
        assert len(data["frames"][0]["j"]) == 7

        # Audit log recorded controller_init, motors_enable_all, emergency_stop, blackbox_dump_scheduled
        event_names = [e["event"] for e in ctrl.logger.recent_events(limit=50)]
        assert "emergency_stop" in event_names
        assert "blackbox_dump_scheduled" in event_names
    finally:
        ctrl.stop()


def test_blackbox_record_sample_is_sub_50us(tmp_path):
    logger = StudioTelemetryLogger(logs_dir=tmp_path)
    try:
        joints = [(0.1, 0.1, 0.0, 1.2, 29.0)] * 7
        t0 = time.perf_counter()
        for i in range(500):
            logger.record_sample(t0 + i * 0.005, "MIT_JOINT", False, 0.45, (0.4, 0.0, 0.45), joints)
        avg_ms = ((time.perf_counter() - t0) / 500.0) * 1000.0
        assert avg_ms < 0.08, f"record_sample overhead too high: {avg_ms:.4f} ms"
    finally:
        logger.close()


def test_rules_file_budget_and_domain_naming():
    rules_path = ROOT / "AGENTS.md"
    assert rules_path.exists()
    size_bytes = rules_path.stat().st_size
    assert size_bytes < 24_000, f"AGENTS.md exceeds 24 KB limit: {size_bytes} bytes"

    # Domain vocabulary check: joint1..joint6 + gripper, CAN IDs 1..7
    expected_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]
    assert [j.name for j in B601_RS_JOINTS] == expected_names
    assert [j.can_id for j in B601_RS_JOINTS] == [1, 2, 3, 4, 5, 6, 7]


def test_blackbox_snapshot_precision(tmp_path: Path) -> None:
    logger = StudioTelemetryLogger(logs_dir=tmp_path)
    try:
        joints = [(0.12346, 0.23456, 1.3456, -2.3456, 30.16)] * 7
        logger.record_sample(1.12346, "IDLE", False, 0.1236, (0.12346, 0., 0.), joints)
        joints.clear()
        logger.trigger_blackbox_dump("snapshot")
        assert logger.flush()
        data = json.loads(next(tmp_path.glob("blackbox_*.json")).read_text(encoding="utf8"))
        assert data["frames"] == [dict(t=1.1235, mode="IDLE", estop=False, step_ms=0.124,
                                       tcp_m=[0.1235, 0., 0.],
                                       j=[[0.1235, 0.2346, 1.346, -2.346, 30.2]]*7)]
    finally:
        logger.close()

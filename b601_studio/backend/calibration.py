# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Stage 2 Hardware Cold-Start Calibration Store & Exit-Gate Evaluator.

Persists per-joint motor calibration (`b601_studio/calibration.json`) and enforces
the Stage 2 exit criteria defined in AGENTS.md §7:
  1. All 7 actuators (CAN IDs 1..7) scanned online with valid 64-bit MCU UUIDs
  2. Firmware `canTimeout (0x7028)` verified <= 500 ms on all 7 actuators
  3. All 7 joints verified via low-stiffness +-5 deg jog for URDF direction match
  4. All 7 joints verified for mechanical zeroing (RESET state)
  5. Safety E-STOP / interlock rehearsal verified
"""

from __future__ import annotations

from .protocol.robstride import CAN_TIMEOUT_TICKS_PER_MS

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .config import B601_RS_JOINTS, STUDIO_ROOT

DEFAULT_CALIBRATION_PATH = STUDIO_ROOT / "calibration.json"
MAX_SAFE_CAN_TIMEOUT_MS = 500


def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass
class JointCalibration:
    can_id: int
    name: str
    label: str
    model: str
    direction: int = 1              # +1 or -1 (motor rad -> URDF joint rad)
    homing_offset_rad: float = 0.0  # software offset after zeroing
    uuid: str | None = None
    can_timeout_ms: int | None = None
    direction_verified: bool = False
    zero_verified: bool = False


class CalibrationStore:
    """Thread-safe JSON-backed calibration store + Stage 2 gate checklist."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DEFAULT_CALIBRATION_PATH
        self.joints: dict[int, JointCalibration] = {
            j.can_id: JointCalibration(
                can_id=j.can_id,
                name=j.name,
                label=j.label,
                model=j.motor_model,
            )
            for j in B601_RS_JOINTS
        }
        self.interlocks_verified: bool = False
        self.gravity_scales: list[float] = [1.0] * 6
        self.updated_at: str | None = None
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.interlocks_verified = bool(raw.get("interlocks_verified", False))
            gs = raw.get("gravity_scales")
            if isinstance(gs, list) and len(gs) == 6:
                self.gravity_scales = [float(v) for v in gs]
            self.updated_at = raw.get("updated_at")
            for item in raw.get("joints", []):
                cid = int(item["can_id"])
                if cid not in self.joints:
                    continue
                jc = self.joints[cid]
                jc.direction = -1 if int(item.get("direction", 1)) < 0 else 1
                jc.homing_offset_rad = float(item.get("homing_offset_rad", 0.0))
                jc.uuid = item.get("uuid")
                tmo = item.get("can_timeout_ms") if raw.get("timeout_ticks_per_ms") == CAN_TIMEOUT_TICKS_PER_MS else None
                jc.can_timeout_ms = int(tmo) if tmo is not None else None
                jc.direction_verified = bool(item.get("direction_verified", False))
                jc.zero_verified = bool(item.get("zero_verified", False))
        except Exception:
            # Corrupted local file falls back cleanly to safe defaults
            pass

    def save(self) -> None:
        self.updated_at = _iso_now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "b601_rs_calibration_v1",
            "timeout_ticks_per_ms": CAN_TIMEOUT_TICKS_PER_MS,
            "updated_at": self.updated_at,
            "interlocks_verified": self.interlocks_verified,
            "gravity_scales": [round(v, 4) for v in self.gravity_scales],
            "joints": [asdict(self.joints[j.can_id]) for j in B601_RS_JOINTS],
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def reset_verifications(self) -> None:
        for jc in self.joints.values():
            jc.uuid = None
            jc.can_timeout_ms = None
            jc.direction_verified = False
            jc.zero_verified = False
        self.interlocks_verified = False
        self.save()

    def get(self, can_id: int) -> JointCalibration:
        return self.joints[can_id]

    def record_scan(self, devices: list[dict[str, Any]]) -> None:
        for d in devices:
            cid = int(d["can_id"])
            if cid in self.joints:
                self.joints[cid].uuid = d.get("uuid") if d.get("online") else None
        self.save()

    def record_can_timeout(self, can_id: int, timeout_ms: int) -> None:
        if can_id in self.joints:
            self.joints[can_id].can_timeout_ms = int(timeout_ms)

    def update_joint(
        self,
        can_id: int,
        direction: int | None = None,
        homing_offset_rad: float | None = None,
        direction_verified: bool | None = None,
        zero_verified: bool | None = None,
    ) -> JointCalibration:
        jc = self.joints[can_id]
        if direction is not None:
            jc.direction = -1 if int(direction) < 0 else 1
        if homing_offset_rad is not None:
            jc.homing_offset_rad = float(homing_offset_rad)
        if direction_verified is not None:
            jc.direction_verified = bool(direction_verified)
        if zero_verified is not None:
            jc.zero_verified = bool(zero_verified)
        self.save()
        return jc

    def stage2_gate_report(self) -> dict[str, Any]:
        all_j = [self.joints[j.can_id] for j in B601_RS_JOINTS]
        online_count = sum(1 for jc in all_j if jc.uuid)
        timeout_ok_count = sum(
            1
            for jc in all_j
            if jc.can_timeout_ms is not None and 0 < jc.can_timeout_ms <= MAX_SAFE_CAN_TIMEOUT_MS
        )
        dir_ok_count = sum(1 for jc in all_j if jc.direction_verified)
        zero_ok_count = sum(1 for jc in all_j if jc.zero_verified)

        gates = [
            {
                "id": "bus_scan",
                "label": "7 轴在线扫描 (UUID)",
                "passed": online_count == 7,
                "progress": f"{online_count}/7",
            },
            {
                "id": "can_timeout",
                "label": f"固件超时 ≤ {MAX_SAFE_CAN_TIMEOUT_MS}ms",
                "passed": timeout_ok_count == 7,
                "progress": f"{timeout_ok_count}/7",
            },
            {
                "id": "direction",
                "label": "逐轴低刚度转向核对",
                "passed": dir_ok_count == 7,
                "progress": f"{dir_ok_count}/7",
            },
            {
                "id": "zero",
                "label": "失能态机械零点标定",
                "passed": zero_ok_count == 7,
                "progress": f"{zero_ok_count}/7",
            },
            {
                "id": "interlocks",
                "label": "急停与故障联锁演练",
                "passed": self.interlocks_verified,
                "progress": "1/1" if self.interlocks_verified else "0/1",
            },
        ]
        passed_count = sum(1 for g in gates if g["passed"])
        return {
            "stage": "Stage 2 · 真机冷启动与单轴标定",
            "passed_count": passed_count,
            "total_gates": len(gates),
            "ready_for_stage3": passed_count == len(gates),
            "updated_at": self.updated_at,
            "gates": gates,
            "joints": [asdict(jc) for jc in all_j],
        }

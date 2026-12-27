# Audit event and blackbox writer with separate queued and persisted snapshots.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Non-blocking Structured Audit Logger & 5-Second 200 Hz Flight Blackbox Recorder.

Implements Section 9 of AGENTS.md:
  - Structured JSONL audit events (`events.jsonl`) with 5 MB x 5 file rotation.
  - 1000-frame (5.0 s @ 200 Hz) in-memory telemetry ring buffer with zero disk I/O
    in the real-time loop.
  - Async background worker thread flushes both audit events and pre-fault blackbox
    snapshots (`blackbox_<timestamp>.json`, capped at 20 files) so the 200 Hz control
    loop is never stalled by filesystem latency.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any

from .config import CONTROL_LOOP_HZ, LOGS_DIR

MAX_EVENT_LOG_BYTES = 5 * 1024 * 1024  # 5 MB per file
MAX_EVENT_LOG_BACKUPS = 5
BLACKBOX_SECONDS = 5.0
BLACKBOX_CAPACITY = int(CONTROL_LOOP_HZ * BLACKBOX_SECONDS)  # 1000 frames @ 200 Hz
MAX_BLACKBOX_FILES = 20


def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def _safe_tag(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return (cleaned[:32] or "snapshot").lower()


@dataclass(frozen=True)
class _WriteJob:
    kind: str  # "event" | "blackbox" | "flush"
    payload: Any = None
    ack: threading.Event | None = None


_Sample = tuple[float, str, bool, float, tuple[float, ...], tuple[tuple[float, ...], ...]]


class StudioTelemetryLogger:
    """Unified non-blocking audit event logger + 5-second pre-fault blackbox recorder."""

    def __init__(
        self,
        logs_dir: Path | None = None,
        capacity: int = BLACKBOX_CAPACITY,
        max_event_bytes: int = MAX_EVENT_LOG_BYTES,
    ) -> None:
        self.logs_dir = logs_dir or LOGS_DIR
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.logs_dir / "events.jsonl"
        self.max_event_bytes = max_event_bytes

        self._ring: deque[_Sample] = deque(maxlen=capacity)
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=120)
        self._lock = threading.Lock()
        self._queue: queue.Queue[_WriteJob] = queue.Queue(maxsize=2048)

        self.last_blackbox_file: str | None = None
        self.last_saved_file: str | None = None
        self.last_failed_file: str | None = None
        self.last_blackbox_reason: str | None = None
        self.total_dumps: int = 0

        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._writer_loop,
            name="b601-log-writer",
            daemon=True,
        )
        self._worker.start()

    # ── Fast Real-Time Path (Zero Blocking I/O) ───────────────────────────

    def record_sample(
        self,
        ts_perf: float,
        mode: str,
        estop: bool,
        step_ms: float,
        tcp_xyz_m: tuple[float, float, float],
        joints_snapshot: list[tuple[float, float, float, float, float]],
    ) -> None:
        """Append one 200 Hz control frame into the 5-second memory ring buffer.

        `joints_snapshot` contains 7 tuples of (q_des, q_actual, dq_actual, tau_actual, temp_c).
        """
        # Freeze the caller's buffers now. Only the writer rounds for JSON.
        sample = (ts_perf, mode, estop, step_ms, tuple(tcp_xyz_m),
                  tuple(tuple(row) for row in joints_snapshot))
        with self._lock:
            self._ring.append(sample)

    @staticmethod
    def _format_frame(sample: _Sample) -> dict[str, Any]:
        ts_perf, mode, estop, step_ms, tcp_xyz_m, joints_snapshot = sample
        return {
            "t": round(ts_perf, 4),
            "mode": mode,
            "estop": estop,
            "step_ms": round(step_ms, 3),
            "tcp_m": [round(tcp_xyz_m[0], 4), round(tcp_xyz_m[1], 4), round(tcp_xyz_m[2], 4)],
            "j": [
                [round(a, 4), round(b, 4), round(c, 3), round(d, 3), round(e, 1)]
                for (a, b, c, d, e) in joints_snapshot
            ],
        }

    def log_event(self, level: str, event: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
        """Enqueue a structured audit event for async JSONL persistence."""
        record = {
            "ts_iso": _iso_now(),
            "ts_epoch": round(time.time(), 3),
            "level": level.upper(),
            "event": event,
            "detail": detail or {},
        }
        with self._lock:
            self._recent_events.append(record)
        try:
            self._queue.put_nowait(_WriteJob(kind="event", payload=record))
        except queue.Full:
            pass
        return record

    def trigger_blackbox_dump(
        self,
        reason: str,
        tag: str = "fault",
        can_frames: list[dict[str, Any]] | None = None,
        safety_status: dict[str, Any] | None = None,
    ) -> str:
        """Snapshot the last 5 seconds of 200 Hz telemetry and persist asynchronously."""
        with self._lock:
            frames = list(self._ring)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"blackbox_{stamp}_{_safe_tag(tag)}.json"
        target_path = self.logs_dir / filename

        payload = {
            "schema": "b601_rs_blackbox_v1",
            "created_at": _iso_now(),
            "reason": reason,
            "sample_rate_hz": CONTROL_LOOP_HZ,
            "frame_count": len(frames),
            "duration_s": round(len(frames) / CONTROL_LOOP_HZ, 3),
            "safety": safety_status or {},
            "recent_can_frames": can_frames or [],
            "fields_legend": "j[0..6] = [q_des, q_actual, dq_actual, tau_actual_nm, temp_c]",
            "frames": frames,
        }
        self.last_blackbox_file = filename
        self.last_blackbox_reason = reason
        self.total_dumps += 1

        try:
            self._queue.put_nowait(_WriteJob(kind="blackbox", payload=(target_path, payload)))
        except queue.Full:
            self.last_failed_file = filename
            self.log_event("CRITICAL", "blackbox_enqueue_failed", {"file": filename})
            return filename

        self.log_event(
            "CRITICAL" if tag != "manual" else "INFO",
            "blackbox_dump_scheduled",
            {"file": filename, "reason": reason, "frame_count": len(frames)},
        )
        return filename

    # ── Query & Lifecycle Helpers ─────────────────────────────────────────

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent_events)
        return items[-limit:]

    def list_blackbox_files(self) -> list[dict[str, Any]]:
        files = sorted(
            self.logs_dir.glob("blackbox_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "mtime": round(p.stat().st_mtime, 2),
            }
            for p in files[:MAX_BLACKBOX_FILES]
        ]

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            buffered = len(self._ring)
        return {
            "buffered_frames": buffered,
            "capacity_frames": self._ring.maxlen,
            "buffer_seconds": round(buffered / CONTROL_LOOP_HZ, 2),
            "total_dumps": self.total_dumps,
            "last_dump_file": self.last_blackbox_file,
            "last_saved_file": self.last_saved_file,
            "last_failed_file": self.last_failed_file,
            "last_dump_reason": self.last_blackbox_reason,
        }

    def flush(self, timeout_s: float = 2.0) -> bool:
        ack = threading.Event()
        try:
            self._queue.put(_WriteJob(kind="flush", ack=ack), timeout=timeout_s)
        except queue.Full:
            return False
        return ack.wait(timeout=timeout_s)

    def close(self) -> None:
        self.flush(timeout_s=1.0)
        self._stop_event.set()
        try:
            self._queue.put_nowait(_WriteJob(kind="flush"))
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=1.5)

    # ── Background File Writer Thread ─────────────────────────────────────

    def _rotate_events_if_needed(self) -> None:
        if not self.events_path.exists():
            return
        if self.events_path.stat().st_size < self.max_event_bytes:
            return
        for idx in range(MAX_EVENT_LOG_BACKUPS, 0, -1):
            src = self.logs_dir / (
                f"events.jsonl.{idx - 1}" if idx > 1 else "events.jsonl"
            )
            dst = self.logs_dir / f"events.jsonl.{idx}"
            if src.exists():
                if dst.exists():
                    dst.unlink()
                src.replace(dst)

    def _prune_blackbox_files(self) -> None:
        files = sorted(
            self.logs_dir.glob("blackbox_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in files[MAX_BLACKBOX_FILES:]:
            try:
                old.unlink()
            except OSError:
                pass

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                if job.kind == "event":
                    self._rotate_events_if_needed()
                    line = json.dumps(job.payload, ensure_ascii=False)
                    with self.events_path.open("a", encoding="utf-8") as fh:
                        fh.write(line + "\n")
                elif job.kind == "blackbox":
                    target_path, payload = job.payload
                    payload["frames"] = [self._format_frame(row) for row in payload["frames"]]
                    staging = target_path.with_suffix(".part")
                    try:
                        with staging.open("w", encoding="utf-8") as fh:
                            json.dump(payload, fh, ensure_ascii=False, allow_nan=False)
                        staging.replace(target_path)
                    except Exception as exc:
                        self.last_failed_file = target_path.name
                        self.log_event("CRITICAL", "blackbox_write_failed",
                                       {"file": target_path.name, "error": type(exc).__name__})
                        staging.unlink(missing_ok=True)
                        continue
                    self.last_saved_file = target_path.name
                    self._prune_blackbox_files()
                elif job.kind == "flush" and job.ack is not None:
                    job.ack.set()
            except Exception:
                if job.ack is not None:
                    job.ack.set()

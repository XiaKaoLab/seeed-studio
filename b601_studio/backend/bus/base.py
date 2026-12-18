# Match CAN feedback and preserve fault reports.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Abstract CAN 2.0B transport interface and live frame ring-buffer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any

from ..protocol.robstride import CanFrame, CommunicationType, inspect_frame, unpack_ext_id


@dataclass
class FrameRecord:
    seq: int
    frame: CanFrame


class BatchReplies(dict[int, CanFrame]):
    """Requested status frames plus the first latched fault, independent of status."""

    fault: CanFrame | None = None


class CanTransport(ABC):
    """Unified CAN bus interface shared by VirtualRobstrideBus and HardwareCanBus."""

    def __init__(self, model_by_id: dict[int, str], history_size: int = 400) -> None:
        self.model_by_id = dict(model_by_id)
        self._history: deque[FrameRecord] = deque(maxlen=history_size)
        self._seq = 0
        self._lock = threading.Lock()
        self.tx_count = 0
        self.rx_count = 0
        self.error_count = 0
        self._capture_periodic_mit = True
        self._periodic_decim_counter = 0

    @property
    @abstractmethod
    def backend_name(self) -> str:
        ...

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        ...

    @property
    def is_virtual(self) -> bool:
        return False

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def send(self, frame: CanFrame, periodic: bool = False) -> None:
        ...

    @abstractmethod
    def recv(self, timeout: float = 0.05) -> CanFrame | None:
        ...

    def exchange_batch(
        self,
        tx_frames: list[CanFrame],
        timeout_s: float = 0.004,
        periodic: bool = True,
    ) -> BatchReplies:
        """Pipelined TX/RX: blast all TX frames back-to-back, then drain all RX replies.

        Eliminates N-1 serial USB turnaround waits on physical USB-CAN adapters.
        Returns a mapping of responding motor `device_id -> CanFrame`.
        """
        pending: set[int] = set()
        for frame in tx_frames:
            pending.add(frame.arbitration_id & 0xFF)
            self.send(frame, periodic=periodic)

        replies = BatchReplies()
        deadline = time.perf_counter() + timeout_s

        while pending:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                break
            # Drain already queued replies after a fault without waiting for missing axes.
            rx = self.recv(timeout=0.0 if replies.fault is not None else min(rem, 0.001))
            if rx is None:
                if self.is_virtual or replies.fault is not None:
                    break
                continue
            comm_type, extra_data, _ = unpack_ext_id(rx.arbitration_id)
            if comm_type == CommunicationType.OPERATION_STATUS:
                dev_id = extra_data & 0xFF
                if dev_id in pending:
                    pending.remove(dev_id)
                    replies[dev_id] = rx
            elif comm_type == CommunicationType.FAULT_REPORT:
                if replies.fault is None:
                    replies.fault = rx
        return replies

    def record_frame(self, frame: CanFrame, periodic: bool = False) -> None:
        with self._lock:
            if frame.direction == "TX":
                self.tx_count += 1
            else:
                self.rx_count += 1
            if periodic:
                if not self._capture_periodic_mit:
                    return
                # Sample periodic 100 Hz MIT frames (~4 TX+RX pairs/sec across all 7 motors)
                # so the live sniffer stays human-readable and never floods out event frames.
                self._periodic_decim_counter += 1
                if (self._periodic_decim_counter % 364) >= 2:
                    return
            self._seq += 1
            self._history.append(FrameRecord(seq=self._seq, frame=frame))

    def get_recent_frames(self, limit: int = 60, after_seq: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            items = [r for r in self._history if r.seq > after_seq]
            if len(items) > limit:
                items = items[-limit:]
        result = []
        for rec in items:
            info = inspect_frame(rec.frame, self.model_by_id)
            info["seq"] = rec.seq
            result.append(info)
        return result

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "connected": self.is_connected,
            "virtual": self.is_virtual,
            "tx_count": self.tx_count,
            "rx_count": self.rx_count,
            "error_count": self.error_count,
            "last_seq": self._seq,
        }

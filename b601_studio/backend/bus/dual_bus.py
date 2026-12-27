# Route CAN status and fault feedback across two channels.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Dual-Bus Parallel CAN Router for B601-RS (Primary: J1-J3 RS-06, Secondary: J4-J7 RS-00).

Splits the 7 actuators across two independent 1 Mbps CAN 2.0B channels and executes
pipelined `exchange_batch()` concurrently on both buses, cutting physical 7-axis
polling latency roughly in half (~1.0-1.2 ms -> 500-800 Hz capable).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..config import B601_RS_JOINTS
from ..protocol.robstride import CanFrame, CommunicationType, unpack_ext_id
from .base import BatchReplies, CanTransport


class DualCanBus(CanTransport):
    """Routes CAN IDs 1..3 to primary bus and CAN IDs 4..7 to secondary bus concurrently."""

    def __init__(
        self,
        primary: CanTransport,
        secondary: CanTransport,
        primary_ids: set[int] | None = None,
    ) -> None:
        model_by_id = {j.can_id: j.motor_model for j in B601_RS_JOINTS}
        super().__init__(model_by_id=model_by_id, history_size=500)
        self.primary = primary
        self.secondary = secondary
        self.primary_ids = primary_ids or {1, 2, 3}
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="b601-dualcan")

    @property
    def backend_name(self) -> str:
        return f"dual[{self.primary.backend_name} | {self.secondary.backend_name}]"

    @property
    def is_connected(self) -> bool:
        return self.primary.is_connected and self.secondary.is_connected

    @property
    def is_virtual(self) -> bool:
        return self.primary.is_virtual and self.secondary.is_virtual

    def connect(self) -> None:
        self.primary.connect()
        self.secondary.connect()

    def disconnect(self) -> None:
        try:
            self.primary.disconnect()
        finally:
            self.secondary.disconnect()
            self._pool.shutdown(wait=False)

    def _route_for(self, frame: CanFrame) -> CanTransport:
        _, _, dev_id = unpack_ext_id(frame.arbitration_id)
        return self.primary if dev_id in self.primary_ids else self.secondary

    def send(self, frame: CanFrame, periodic: bool = False) -> None:
        self._route_for(frame).send(frame, periodic=periodic)  # type: ignore[call-arg]

    def recv(self, timeout: float = 0.05) -> CanFrame | None:
        # Drain available traffic on either adapter before spending the
        # remaining time budget waiting on an empty channel.
        for wait in ((0.0, timeout * 0.5) if timeout > 0 else (0.0,)):
            for source in (self.primary, self.secondary):
                rx = source.recv(timeout=wait)
                if rx is None:
                    continue
                kind, extra, _ = unpack_ext_id(rx.arbitration_id)
                if kind in (CommunicationType.OPERATION_STATUS, CommunicationType.ACTIVE_REPORT):
                    belongs_to_primary = (extra & 255) in self.primary_ids
                    if belongs_to_primary != (source is self.primary):
                        self.error_count += 1
                        continue
                return rx
        return None

    def exchange_batch(
        self,
        tx_frames: list[CanFrame],
        timeout_s: float = 0.004,
        periodic: bool = True,
    ) -> BatchReplies:
        tx_p: list[CanFrame] = []
        tx_s: list[CanFrame] = []
        for f in tx_frames:
            _, _, dev_id = unpack_ext_id(f.arbitration_id)
            if dev_id in self.primary_ids:
                tx_p.append(f)
            else:
                tx_s.append(f)

        fut_p = (
            self._pool.submit(self.primary.exchange_batch, tx_p, timeout_s, periodic)
            if tx_p
            else None
        )
        fut_s = (
            self._pool.submit(self.secondary.exchange_batch, tx_s, timeout_s, periodic)
            if tx_s
            else None
        )

        merged = BatchReplies()
        for future in (fut_p, fut_s):
            if future is not None:
                channel = future.result()
                merged.update(channel)
                if merged.fault is None:
                    merged.fault = channel.fault
        return merged

    def get_recent_frames(self, limit: int = 60, after_seq: int = 0) -> list[dict[str, Any]]:
        a = self.primary.get_recent_frames(limit=limit, after_seq=after_seq)
        b = self.secondary.get_recent_frames(limit=limit, after_seq=after_seq)
        combined = sorted(a + b, key=lambda x: x["ts"])
        return combined[-limit:]

    def clear_history(self) -> None:
        self.primary.clear_history()
        self.secondary.clear_history()

    def stats(self) -> dict[str, Any]:
        sp = self.primary.stats()
        ss = self.secondary.stats()
        return {
            "backend": self.backend_name,
            "connected": self.is_connected,
            "virtual": self.is_virtual,
            "dual_bus": True,
            "tx_count": sp["tx_count"] + ss["tx_count"],
            "rx_count": sp["rx_count"] + ss["rx_count"],
            "error_count": self.error_count + sp["error_count"] + ss["error_count"],
            "last_seq": max(sp["last_seq"], ss["last_seq"]),
        }

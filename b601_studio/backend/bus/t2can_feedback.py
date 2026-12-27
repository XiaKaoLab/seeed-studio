# USB BIN2 request-response adapter. No enable, target or motor write interface.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import serial

from ..t2can_binary import BatchReader
from ..t2can_verify import packet, wait_line


@dataclass(frozen=True)
class Feedback:
    completed_us: int
    duration_us: int
    rtt_us: float
    q_rad: tuple[float, ...]


class FeedbackLink:
    def __init__(self, port: serial.Serial) -> None:
        wait_line(port, b"BIN2 B601 VERIFY1 LOCKED 1000000 A=OK")
        probe = packet(0)
        if port.write(probe) != len(probe) or "internal=1 issued=1 match=1" not in wait_line(port, b"PROBE "):
            raise RuntimeError("CAN loopback failed")
        self.reader = BatchReader(port)
        self.reader.read(0)
        self.modes = self.reader.read(2)
        self.timeout_raw = self.reader.read(3)

    def sample(self) -> Feedback:
        start = perf_counter_ns()
        values = self.reader.read(1)
        return Feedback(self.reader.completed_us, self.reader.duration_us,
                        (perf_counter_ns()-start)/1000, tuple(map(float, values)))

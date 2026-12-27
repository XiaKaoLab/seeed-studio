# BIN2 read-only batch transport for the locked ESP32-S3 verifier.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

from binascii import crc_hqx
from dataclasses import dataclass
import math
import secrets
import struct
import time
import serial

from .mirror_clock import MAX_GAP_US

FRAME = struct.Struct("<4s4BIQI28sH")
J6_INFO_KIND = 13  # BRQ2 command 14, one J6 result after a fresh seven-UUID check.
J6_INFO_PAYLOAD = struct.Struct("<fffI8sI")


@dataclass(frozen=True)
class J6Info:
    limit_nm: float
    position_rad: float
    velocity_rad_s: float
    version: str
    version_raw: str
    version_rtt_us: int


def checksum(data: bytes) -> int:
    return crc_hqx(data, 0xffff)


class BatchReader:
    def __init__(self, port: serial.Serial) -> None:
        self.port = port
        self.sequence = secrets.randbits(32)
        self.completed_us = 0
        self.duration_us = 0

    def read(self, index: int) -> list[int | float]:
        if index not in range(4):
            raise ValueError("Unsupported read")
        return self.decode(self._exchange(index), index)

    def read_j6_info(self) -> J6Info:
        data = self._exchange(J6_INFO_KIND)
        payload, end, duration = self._validate(data, J6_INFO_KIND, 1)
        limit, position, velocity, can_id, raw, rtt_us = J6_INFO_PAYLOAD.unpack(payload)
        if (can_id != 0x020006ff or raw[:3] != b"\x00\xc4V" or not any(raw[3:7])
                or not all(map(math.isfinite, (limit, position, velocity))) or limit <= 0
                or not 0 < rtt_us < 2500 or not rtt_us < duration < MAX_GAP_US):
            raise ValueError("Invalid J6 register or version response")
        self.completed_us, self.duration_us = end, duration
        return J6Info(limit, position, velocity, ".".join(map(str, raw[3:7])), raw.hex(), rtt_us)

    def _exchange(self, index: int) -> bytes:
        if index not in (*range(4), J6_INFO_KIND):
            raise ValueError("Unsupported read")
        self.sequence = self.sequence % 0xffffffff + 1
        command = index + 1
        head = struct.pack("<4sBBI", b"BRQ2", command, command ^ 255, self.sequence)
        start = time.monotonic()
        if self.port.write(head + struct.pack("<H", checksum(head))) != 12:
            raise IOError("Incomplete request")
        buf = bytearray()
        while time.monotonic() - start < .05:
            buf.extend(self.port.read(min(512, self.port.in_waiting or 1)))
            offset = buf.find(b"BRS2")
            if offset >= 0 and len(buf) >= offset + FRAME.size:
                if time.monotonic() - start >= .05:
                    break
                return bytes(buf[offset:offset+FRAME.size])
            if len(buf) > 2048:
                break
        raise TimeoutError("Missing or late BIN2 reply")

    def _validate(self, data: bytes, index: int, expected: int) -> tuple[bytes, int, int]:
        if len(data) != FRAME.size:
            raise ValueError("Truncated frame")
        magic, kind, count, status, loss, seq, end, duration, payload, crc = FRAME.unpack(data)
        if checksum(data[:-2]) != crc or (magic, kind, count, status, loss, seq) != (
                b"BRS2", index, expected, 7, 0, self.sequence):
            raise ValueError("Invalid BIN2 reply")
        if not 0 < duration <= end or end-duration < self.completed_us:
            raise ValueError("Stale board timestamp")
        return payload, end, duration

    def decode(self, data: bytes, index: int) -> list[int | float]:
        if index not in range(4):
            raise ValueError("Unsupported read")
        payload, end, duration = self._validate(data, index, 7)
        values = list(struct.unpack("<7f" if index == 1 else "<7I", payload))
        if not all(map(math.isfinite, values)):
            raise ValueError("Invalid feedback")
        self.completed_us, self.duration_us = end, duration
        if index == 0:
            return [duration]
        if index == 2:
            return [v & 255 for v in values]
        return values

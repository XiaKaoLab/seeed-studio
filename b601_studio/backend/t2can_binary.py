# BIN2 read-only batch transport for the locked ESP32-S3 verifier.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from binascii import crc_hqx
import math
import secrets
import struct
import time
import serial

FRAME = struct.Struct("<4s4BIQI28sH")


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
                return self.decode(bytes(buf[offset:offset+FRAME.size]), index)
            if len(buf) > 2048:
                break
        raise TimeoutError("Missing or late BIN2 reply")

    def decode(self, data: bytes, index: int) -> list[int | float]:
        if len(data) != FRAME.size:
            raise ValueError("Truncated frame")
        magic, kind, count, status, loss, seq, end, duration, payload, crc = FRAME.unpack(data)
        if checksum(data[:-2]) != crc or (magic, kind, count, status, loss, seq) != (
                b"BRS2", index, 7, 7, 0, self.sequence):
            raise ValueError("Invalid BIN2 reply")
        if not 0 < duration <= end or end-duration < self.completed_us:
            raise ValueError("Stale board timestamp")
        values = list(struct.unpack("<7f" if index == 1 else "<7I", payload))
        if not all(map(math.isfinite, values)):
            raise ValueError("Invalid feedback")
        self.completed_us, self.duration_us = end, duration
        if index == 0:
            return [duration]
        if index == 2:
            return [v & 255 for v in values]
        return values

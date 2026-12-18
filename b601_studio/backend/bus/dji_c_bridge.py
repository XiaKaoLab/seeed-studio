# Explicit-port USB CDC diagnostics for the DJI C board. No motor commands.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import binascii
import secrets
import struct
import time
from typing import Protocol

_BODY = struct.Struct("<2sBBHB3s8s")
SIZE = _BODY.size + 2
HELLO, QUERY, SCAN = 1, 2, 4
SCAN_SIZE = 63
ZERO = bytes(8)


class Port(Protocol):
    def write(self, data: bytes) -> int: ...
    def read(self, size: int) -> bytes: ...
    def reset_input_buffer(self) -> None: ...


def packet(kind: int, seq: int, axis: int, data: bytes = ZERO) -> bytes:
    if len(data) != 8:
        raise ValueError("Expected 8 bytes")
    body = _BODY.pack(b"BC", 1, kind, seq, axis, bytes(3), data)
    return body + struct.pack("<H", binascii.crc_hqx(body, 0xffff))


def request(port: Port, kind: int, seq: int, axis: int, timeout_s: float = 0.1) -> bytes:
    if not ((kind == HELLO and axis == 0) or (kind == QUERY and 1 <= axis <= 7)):
        raise ValueError("Discovery only")
    if port.write(packet(kind, seq, axis)) != SIZE:
        raise OSError("Incomplete CDC write")
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    while time.monotonic() < deadline:
        buf.extend(port.read(SIZE - len(buf)))
        if len(buf) == SIZE:
            data = bytes(buf[10:18])
            if buf == packet(kind | 0x80, seq, axis, data) and (kind != HELLO or data == ZERO):
                return data
            del buf[0]
    raise TimeoutError(f"No valid CDC reply for axis {axis}")


def scan_batch(port: Port, seq: int, timeout_s: float = 0.1) -> dict[int, str | None]:
    """After HELLO, request IDs 1..7 in one CDC transaction."""
    if port.write(packet(SCAN, seq, 0)) != SIZE:
        raise OSError("Incomplete CDC write")
    prefix = struct.pack("<BBH", ord("B"), SCAN | 0x80, seq)
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    while time.monotonic() < deadline:
        buf.extend(port.read(SCAN_SIZE - len(buf)))
        if len(buf) < SCAN_SIZE:
            continue
        if (buf.startswith(prefix) and buf[4] < 128
                and binascii.crc_hqx(buf[:-2], 0xffff) == int.from_bytes(buf[-2:], "little")):
            return {i + 1: buf[5 + 8*i:13 + 8*i].hex().upper() if buf[4] & (1 << i) else None
                    for i in range(7)}
        del buf[0]
    raise TimeoutError("No valid batch scan reply")


def probe(port: Port, scan: bool = False, *, batch: bool = False) -> dict[int, str | None]:
    port.reset_input_buffer()
    seq = secrets.randbits(16)
    request(port, HELLO, seq, 0)
    if batch:
        return scan_batch(port, (seq + 1) & 0xffff)
    results: dict[int, str | None] = {}
    if scan:
        for axis in range(1, 8):
            seq = (seq + 1) & 0xffff
            try:
                results[axis] = request(port, QUERY, seq, axis).hex().upper()
            except TimeoutError:
                # A lost request can leave the board one sequence number behind.
                results[axis] = None
                seq = secrets.randbits(16)
                request(port, HELLO, seq, 0)
    return results


if __name__ == "__main__":
    import serial

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--batch", action="store_true", help="One CDC query for CAN IDs 1-7")
    mode.add_argument("--scan", action="store_true", help="Send Type 0 requests to CAN IDs 1-7")
    args = parser.parse_args()
    with serial.Serial(args.port, 115200, timeout=0.005, write_timeout=0.1) as stream:
        result = probe(stream, args.scan, batch=args.batch)
        print("CDC handshake OK", result)

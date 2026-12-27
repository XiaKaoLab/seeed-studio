# Serial bridge transport for the LILYGO T-2CAN-FD BRIDGE1 firmware.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import struct
import threading
import time
from typing import Any

PACKET = 24
MAGIC = 0xA5
MAGIC_TX = 0x5A
MAGIC_RX = 0x5B
MAGIC_PING = 0x5C
MAGIC_PONG = 0x5D
FIRMWARE = b"BRIDGE1"


def _crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _pack(kind: int, seq: int, payload: bytes = b"") -> bytes:
    packet = bytearray(PACKET)
    packet[0] = MAGIC
    packet[1] = kind
    struct.pack_into("<H", packet, 2, seq & 0xFFFF)
    packet[4:4 + len(payload)] = payload
    struct.pack_into("<H", packet, 22, _crc16(bytes(packet[:22])))
    return bytes(packet)


def t2can_ports() -> list[str]:
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return [
        p.device for p in list_ports.comports()
        if (p.vid, p.pid) == (0x303A, 0x1001)
    ]


def _extract(buffer: bytearray, kinds: tuple[int, ...]) -> bytes | None:
    i = 0
    while i + PACKET <= len(buffer):
        if (buffer[i] == MAGIC and buffer[i + 1] in kinds
                and _crc16(bytes(buffer[i:i + 22])) == int.from_bytes(buffer[i + 22:i + 24], "little")):
            packet = bytes(buffer[i:i + PACKET])
            del buffer[:i + PACKET]
            return packet
        i += 1
    if i:
        del buffer[:i]
    return None


class T2CanBridge:
    """python-can Message-compatible adapter over a T-2CAN BRIDGE1 COM port."""

    def __init__(self, channel: str, bitrate: int = 1_000_000, timeout: float = 0.1) -> None:
        if int(bitrate) != 1_000_000:
            raise ValueError("T-2CAN BRIDGE1 固定 1 Mbps")
        import serial  # type: ignore

        self.channel = channel
        self._ser = serial.Serial(channel, 115200, timeout=timeout, write_timeout=0.05)
        self._buffer = bytearray()
        self._seq = 0
        self._lock = threading.Lock()
        try:
            self._handshake()
        except Exception:
            self._ser.close()
            raise

    def _handshake(self) -> None:
        self._ser.reset_input_buffer()
        packet = _pack(MAGIC_PING, 0)
        self._ser.write(packet)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            available = self._ser.in_waiting
            chunk = self._ser.read(available or 1)
            if chunk:
                self._buffer.extend(chunk)
            while packet := _extract(self._buffer, (MAGIC_PONG,)):
                if packet[4:11] == FIRMWARE and packet[11] == 1:
                    self._buffer.clear()
                    return
        raise RuntimeError(
            f"{self.channel} 未响应 T-2CAN BRIDGE1 握手，请确认端口与桥接固件"
        )

    def send(self, msg: Any, timeout: float | None = None) -> None:
        is_extended = bool(msg.is_extended_id)
        flags = (1 if is_extended else 0) | (2 if msg.is_remote_frame else 0)
        data = bytes(msg.data)
        if len(data) > 8:
            raise ValueError("CAN 2.0 数据长度超过 8")
        payload = bytearray(18)
        struct.pack_into("<I", payload, 0, int(msg.arbitration_id))
        payload[4] = flags
        payload[5] = len(data)
        payload[6:6 + len(data)] = data
        with self._lock:
            self._seq = (self._seq + 1) & 0xFFFF
            packet = bytearray(_pack(MAGIC_TX, self._seq, bytes(payload)))
            # BRIDGE1 TX keeps flags at byte 8, dlc at 9, data at 10..17.
            packet[8] = flags
            packet[9] = len(data)
            packet[10:18] = data[:8].ljust(8, b"\x00")
            struct.pack_into("<H", packet, 22, _crc16(bytes(packet[:22])))
            self._ser.write(bytes(packet))

    def recv(self, timeout: float | None = None) -> Any:
        import can  # type: ignore

        deadline = time.monotonic() + (0.1 if timeout is None else max(0.0, timeout))
        with self._lock:
            while True:
                packet = _extract(self._buffer, (MAGIC_RX,))
                if packet is not None:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._ser.timeout = min(remaining, 0.002)
                available = self._ser.in_waiting
                chunk = self._ser.read(available or 1)
                if chunk:
                    self._buffer.extend(chunk)
        arbitration_id = int.from_bytes(packet[4:8], "little")
        flags = packet[12]
        dlc = packet[13]
        return can.Message(
            timestamp=time.time(),
            arbitration_id=arbitration_id,
            is_extended_id=bool(flags & 1),
            is_remote_frame=bool(flags & 2),
            data=bytes(packet[14:14 + min(dlc, 8)]),
            is_rx=True,
        )

    def shutdown(self) -> None:
        try:
            self._ser.close()
        finally:
            pass

# Regression tests for the T-2CAN BRIDGE1 serial framing.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import struct

import pytest

from b601_studio.backend.bus.t2can_bridge import (
    MAGIC_PONG,
    MAGIC_RX,
    MAGIC_TX,
    PACKET,
    T2CanBridge,
    _crc16,
    _extract,
    _pack,
)


def _pong() -> bytes:
    payload = b"BRIDGE1" + bytes([1])
    return _pack(MAGIC_PONG, 7, payload)


def test_pack_roundtrip_skips_text_prefix():
    packet = _pack(MAGIC_RX, 9, bytes(range(18)))
    buffer = bytearray(b"T2CAN BRIDGE1 1000000 A=OK\r\n" + packet)
    assert _extract(buffer, (MAGIC_RX,)) == packet
    assert bytes(buffer) == b""


def test_extract_rejects_bad_crc_and_wrong_kind():
    broken = bytearray(_pack(MAGIC_RX, 1, b"\x00" * 18))
    broken[5] ^= 0xFF
    assert _extract(broken, (MAGIC_RX,)) is None
    assert _extract(bytearray(_pong()), (MAGIC_RX,)) is None


def test_bridge_rejects_non_default_bitrate_without_opening_port():
    with pytest.raises(ValueError):
        T2CanBridge("COM_DOES_NOT_EXIST", bitrate=500_000)


def test_tx_and_rx_packet_layouts_match_firmware():
    tx = _pack(MAGIC_TX, 0x1234)
    assert len(tx) == PACKET
    assert tx[:2] == b"\xa5\x5a"
    assert struct.unpack_from("<H", tx, 2)[0] == 0x1234
    assert _crc16(tx[:22]) == int.from_bytes(tx[22:24], "little")
    pong = _pong()
    assert pong[:2] == b"\xa5\x5d"
    assert pong[4:11] == b"BRIDGE1" and pong[11] == 1

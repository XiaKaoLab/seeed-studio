# Check passive CAN capture parsing and protocol hints without a physical bus.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import struct

import pytest

from pathlib import Path
import runpy

_module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "firmware/dji_board_c/decode_sweep.py"))
candidates, decode = _module["candidates"], _module["decode"]


def test_protocol_hints() -> None:
    assert candidates(0x1fe, True, bytes(8)) == ["RobStride"]
    assert candidates(0x701, False, bytes([5])) == ["CANopen heartbeat/boot"]
    assert candidates(0x581, False, bytes([0x43])+bytes(7)) == ["CANopen SDO"]
    assert candidates(0xfd, False, bytes([1])+bytes(7)) == ["MIT feedback (weak)"]
    assert not candidates(0x701, True, bytes([5]))


def test_silent_snapshot() -> None:
    raw = bytearray(4+5152*4)
    raw[0] = 4
    for i in range(4):
        struct.pack_into("<8I", raw, 4+i*5152, 1000000 >> i, 0x801a0000+(3 << i)-1,
                         5000, 0, 1, 0, 0, 0)
    struct.pack_into("<III8s", raw, 36, 168, 0x701 << 21, 1, bytes([5]))
    assert decode(raw)[0]["frames"] == [dict(t_us=1, can_id="0x701", extended=False,
        remote=False, dlc=1, data="05", candidates=["CANopen heartbeat/boot"])]
    with pytest.raises(ValueError):
        decode(raw[:-1])
    raw[11] = 0
    with pytest.raises(ValueError):
        decode(raw)


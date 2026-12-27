# SYNC7 transport integrity, validity barriers and interpolation tests.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import struct
from typing import Any

import pytest

from b601_studio.backend.t2can_sync import (
    PAGE, ROW, FIRST_PAGE, START, align, checksum, decode, request, unpack,
)


def example(status: int = 3, fault: int = 0, gap: int = 10000) -> dict[str, Any]:
    frames = []
    for cycle in range(40):
        for axis in range(1,8):
            tick = 10000 + cycle*gap + axis*300
            payload = struct.pack(">4H",32768+cycle,32768,32768,270)
            frames.append(ROW.pack(tick,0x180000ff+(axis<<8)+fault,payload))
    def page(index: int, data: bytes) -> str:
        body = PAGE.pack(b"S7R",index,42,len(frames),status,data,0)[:-2]
        return (body+checksum(body).to_bytes(2,"little")).hex()
    pages = [page(0,struct.pack("<I",406000))]
    pages.extend(page(FIRST_PAGE+i//3,b"".join(frames[i:i+3])) for i in range(0,len(frames),3))
    return {"token":42,"pages":pages}


def test_sync7_alignment() -> None:
    streams = decode(example())
    records = align(streams)
    assert len(records)==39 and records[0]["us"]==12100
    assert records[-1]["us"]<=min(s[-1]["us"] for s in streams)
    assert records[0]["spread_us"]==1800
    assert records[0]["j1_q_rad"] == pytest.approx(
        .82*streams[0][0]["q_rad"]+.18*streams[0][1]["q_rad"])
    assert records[0]["j7_temp_c"]==27
    assert records[0]["j6_tau_nm"]==pytest.approx(14/65535)
    assert records[0]["j1_tau_nm"]==pytest.approx(36/65535)


def test_sync7_rejects_invalid_windows() -> None:
    for status in range(3):
        with pytest.raises(RuntimeError):
            decode(example(status=status))
    for data in (example(fault=1<<16),example(gap=15000)):
        with pytest.raises(ValueError):
            decode(data)
    data = example()
    pages = data["pages"]
    for invalid in (pages[:-1],pages[:1]+pages[2:3]+pages[1:2]+pages[3:]):
        with pytest.raises(ValueError):
            decode(dict(token=42,pages=invalid))
    header = bytes.fromhex(pages[0])
    with pytest.raises(ValueError):
        unpack(header,0,43)
    for i in range(PAGE.size):
        damaged = bytearray(header)
        damaged[i]^=1
        with pytest.raises(ValueError):
            unpack(bytes(damaged),0,42)


def test_sync7_commands() -> None:
    for code in (START,FIRST_PAGE,FIRST_PAGE+119):
        data = request(code,42)
        assert len(data)==12 and data[4]^data[5]==255
        assert checksum(data[:10])==int.from_bytes(data[10:],"little")
    for code in (0,8,9,10,12,31,152):
        with pytest.raises(ValueError):
            request(code,42)

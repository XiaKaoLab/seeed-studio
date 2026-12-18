# Decode silent CAN1 SWD snapshots and label candidate protocols only.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path


def candidates(can_id: int, extended: bool, data: bytes) -> list[str]:
    if extended:
        if len(data) == 8 and 1 <= (can_id >> 8 & 255) <= 7 and (
            can_id >> 24 in (2, 17, 21) or (can_id >> 24 == 0 and can_id & 255 == 254)
        ):
            return ["RobStride"]
        return []
    matches = []
    if 0x701 <= can_id <= 0x77f and data in (b"\x00", b"\x04", b"\x05", b"\x7f"):
        matches.append("CANopen heartbeat/boot")
    if 0x581 <= can_id <= 0x5ff and len(data) == 8 and data[0] in (0x43, 0x47, 0x4b, 0x4f, 0x60, 0x80):
        matches.append("CANopen SDO")
    if len(data) == 8 and 1 <= data[0] <= 7:
        matches.append("MIT feedback (weak)")
    return matches


def decode(raw: bytes) -> list[dict[str, object]]:
    if len(raw) != 4 + 4 * 5152 or int.from_bytes(raw[:4], "little") != 4:
        raise ValueError("Incomplete capture")
    windows = []
    for i in range(4):
        offset = 4 + 5152 * i
        rate, btr, ms, edges, count, overflow, esr, flags = struct.unpack_from("<8I", raw, offset)
        if rate != 1000000 >> i or btr != 0x801a0000 + (3 << i) - 1 or ms < 5000:
            raise ValueError("Invalid silent timing")
        frames = []
        for j in range(min(count, 256)):
            cycles, rir, dlc, buf = struct.unpack_from("<III8s", raw, offset + 32 + 20*j)
            ext, remote = bool(rir & 4), bool(rir & 2)
            cid = rir >> (3 if ext else 21)
            data = b"" if remote else buf[:dlc]
            frames.append(dict(t_us=cycles/168, can_id=hex(cid), extended=ext, remote=remote,
                               dlc=dlc, data=data.hex(), candidates=candidates(cid, ext, data) if dlc <= 8 else []))
        windows.append(dict(bitrate=rate, btr=hex(btr), elapsed_ms=ms, sampled_edges=edges,
                            count=count, overflow_events=overflow, esr=hex(esr),
                            error_bits_or=flags, frames=frames))
    return windows


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.with_suffix(".json").write_text(json.dumps(decode(path.read_bytes()), indent=2), encoding="utf8")

# Verify fixed J6 Type 1 frames on the controller internal loopback only.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
import struct

import serial

from .t2can_binary import checksum
from .t2can_verify import REPAIR_RAW, check_feedback_banner, packet, verify, wait_line

VECTORS = (1, -1, 5, -5, 10, -10)


def request_vector(degrees: int) -> bytes:
    index = VECTORS.index(degrees) + 1
    head = b"J6LP" + bytes((index, index ^ 255))
    return head + struct.pack("<H", checksum(head))


def check_vector(line: str, degrees: int) -> dict[str, int | str]:
    fields = dict(field.split("=") for field in line.split()[1:])
    expected = struct.pack(">4H", int((degrees / 720 + 1) * 32767.5), 32767, 0, 0)
    if (degrees not in VECTORS or not line.startswith("PROBE axis=6 internal=1 issued=1 match=1 ")
            or int(fields["con"], 16) >> 21 & 7 != 2 or fields["dlc"] != "8"
            or int(fields["rx"], 16) != 0x017fff06 or bytes.fromhex(fields["data"]) != expected):
        raise ValueError(line)
    return dict(vector_deg=degrees, payload=fields["data"], elapsed_us=int(fields["elapsed_us"]))


def loopback() -> list[dict[str, int | str]]:
    info = verify(binary=True)
    if info["run_mode"] != [0]*7 or info["timeout_raw"] != [REPAIR_RAW]*7:
        raise RuntimeError("Unexpected configuration")
    results = []
    with serial.Serial(info["port"], 115200, timeout=.03, write_timeout=.05) as port:
        check_feedback_banner(wait_line(port, b"PCFB"))
        port.write(packet(0))
        if "internal=1 issued=1 match=1" not in wait_line(port, b"PROBE "):
            raise RuntimeError("Internal probe failed")
        for degrees in VECTORS:
            if port.write(request_vector(degrees)) != 8:
                raise IOError("Short loopback request")
            results.append(check_vector(wait_line(port, b"PROBE "), degrees))
    return results


if __name__ == "__main__":
    print(json.dumps(loopback()))

# ESP32-S3 VERIFY1 host bridge. No motion. Optional separate fixed timeout repair.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import struct
import time
from typing import Any

import serial
from .t2can_binary import BatchReader
from .protocol.robstride import CAN_TIMEOUT_TICKS_PER_MS
from serial.tools.list_ports import comports


def packet(command: int) -> bytes:
    if not 0 <= command <= 7:
        raise ValueError("Invalid VERIFY1 command")
    return b"B601V1" + bytes((command, command ^ 255))


def wait_line(port: serial.Serial, marker: bytes) -> str:
    end = time.monotonic()+3
    buf = bytearray()
    while time.monotonic()<end:
        buf.extend(port.read_until())
        if buf.endswith(b"\n"):
            if marker in buf:
                return buf[buf.index(marker):].decode("ascii").strip()
            buf.clear()
        if len(buf)>2048:
            raise RuntimeError("Invalid board response")
    raise TimeoutError(marker)


def parse_batch(line: str, index: int) -> list[float | int]:
    parts = line.split()
    if len(parts)!=23 or parts[:5]!=["BATCH",str(index),"7","7","0"]:
        raise ValueError("Incomplete or unexpected CAN reply")
    if (len(parts[20]) != 24 or any(c not in "0123456789abcdefABCDEF" for c in parts[20])
            or any(not x.isascii() or not x.isdecimal() for x in parts[5:13]+parts[21:])
            or any(len(x)!=8 or any(c not in "0123456789abcdefABCDEF" for c in x)
                   for x in parts[13:20])):
        raise ValueError("Malformed CAN batch")
    if index==0:
        return [int(parts[5])]
    raw = [int(x,16) for x in parts[13:20]]
    if index==1:
        values = list(struct.unpack("<7f",struct.pack("<7I",*raw)))
        if not all(map(math.isfinite,values)):
            raise ValueError("Invalid position")
        return values
    if index==2:
        return [word & 255 for word in raw]
    if index==3:
        return raw
    raise ValueError("Unknown parameter")


REPAIR_RAW = 300 * CAN_TIMEOUT_TICKS_PER_MS


def repair_missing(port: serial.Serial, before: list[int]) -> list[int]:
    if len(before)!=7 or any(v not in (0,REPAIR_RAW) for v in before):
        raise ValueError("Refusing to overwrite an existing timeout")
    expected = before.copy()
    for i, raw in enumerate(before):
        if raw:
            continue
        port.write(packet(1))
        parse_batch(wait_line(port,b"BATCH "),0)
        axis = i+1
        port.write(b"TMO-7028-6000:"+bytes((axis,axis^255)))
        expected[i] = REPAIR_RAW
        actual = parse_batch(wait_line(port,b"BATCH "),3)
        if actual != expected:
            raise RuntimeError(f"Unexpected timeout readback on axis {axis}")
        print(f"J{axis} verified {actual[i]} ticks",flush=True)
    return expected


def check_repair_banner(banner: str) -> None:
    suffix = "B601 VERIFY1 LOCKED 1000000 A=OK"
    if not banner.startswith(("TMO6000 " + suffix, "TMO6000 SYNC7 BIN2 " + suffix)):
        raise RuntimeError("Timeout repair unavailable on this firmware")


def check_feedback_banner(line: str) -> str:
    """Recognize only the locked board builds with a known diagnostic set."""
    suffix = "J6LP ACK6 TMO6000 SYNC7 BIN2 B601 VERIFY1 LOCKED 1000000 A=OK"
    for prefix in ("PCFB7 ", "PCFB8 J6INFO "):
        if line == prefix+suffix or line.startswith(prefix+suffix+" "):
            return prefix.split()[0]
    raise RuntimeError("Unrecognized or unavailable locked PC feedback board")


def checked_positions(port: serial.Serial) -> list[float]:
    """Revalidate the live peer before each independent diagnostic on an open port."""
    if (port.write(packet(0)) != 8 or
            not wait_line(port, b"PROBE ").startswith("PROBE axis=1 internal=1 issued=1 match=1 ")):
        raise RuntimeError("Internal loopback failed")
    reader = BatchReader(port)
    reader.read(0)
    if reader.read(2) != [0]*7 or reader.read(3) != [REPAIR_RAW]*7:
        raise RuntimeError("Unexpected diagnostic mode or timeout")
    return list(map(float, reader.read(1)))


def verify(read_arm: bool = False, *, repair: bool = False, binary: bool = False,
           inspect_j6: bool = False) -> dict[str, Any]:
    if inspect_j6 and (not binary or repair):
        raise ValueError("J6 inspection requires read-only BIN2")
    ports = [p.device for p in comports() if (p.vid,p.pid)==(0x303A,0x1001)]
    if len(ports)!=1:
        raise RuntimeError("Expected one ESP32-S3 USB port")
    result: dict[str, Any] = {"port":ports[0],"motion_supported":False}
    with serial.Serial(ports[0],115200,timeout=.03,write_timeout=.15) as port:
        if binary and repair:
            raise ValueError("BIN2 is read-only")
        if inspect_j6:
            result["firmware"] = check_feedback_banner(wait_line(port, b"PCFB"))
        elif repair:
            check_repair_banner(wait_line(port,b"TMO6000 "))
        else:
            wait_line(port,(b"BIN2 " if binary else b"")+b"B601 VERIFY1 LOCKED 1000000 A=OK")
        port.write(packet(0))
        probe = wait_line(port,b"PROBE ")
        if "internal=1 issued=1 match=1" not in probe:
            raise RuntimeError("Internal loopback failed")
        result["loopback"]=True
        for reason in (1,2,3):
            port.write(packet(5))
            if reason==1:
                time.sleep(.012)
                port.write(packet(7))
            elif reason==3:
                for _ in range(53):
                    time.sleep(.010)
                    port.write(packet(6))
            line = wait_line(port,b"DRY J6 ")
            fields = dict(x.split("=") for x in line.split()[2:])
            elapsed = int(fields["elapsed_us"])
            low,high = [(0,50000),(50000,60000),(500000,510000)][reason-1]
            if int(fields["reason"])!=reason or not low<=elapsed<high or fields["motion_tx"]!="0":
                raise RuntimeError(line)
            result[("stop_us","lease_us","deadline_us")[reason-1]]=elapsed
        if read_arm or repair or binary:
            reader = BatchReader(port) if binary else None
            for index,name in enumerate(("uuid_batch_us","position_rad","run_mode","timeout_raw")):
                if reader:
                    result[name] = reader.read(index)
                    continue
                port.write(packet(index+1))
                result[name]=parse_batch(wait_line(port,b"BATCH "),index)
            if repair:
                if result["run_mode"] != [0]*7:
                    raise RuntimeError("Unexpected control mode")
                result["before_raw"] = result["timeout_raw"]
                result["timeout_raw"] = repair_missing(port,result["before_raw"])
            result["timeout_ms"] = [v/CAN_TIMEOUT_TICKS_PER_MS for v in result["timeout_raw"]]
            result["zero_timeout_ids"] = [i for i, value in enumerate(result["timeout_raw"],1) if value == 0]
            if inspect_j6 and result["firmware"] == "PCFB8" and reader is not None:
                if result["run_mode"] != [0]*7 or result["timeout_raw"] != [REPAIR_RAW]*7:
                    raise RuntimeError("Unexpected mode or timeout before J6 inspection")
                result["j6_info"] = asdict(reader.read_j6_info())
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--read-arm",action="store_true",help="Query seven UUIDs and read-only parameters")
    parser.add_argument("--repair-zero-300ms", action="store_true", help="Explicit volatile timeout repair only")
    parser.add_argument("--binary", action="store_true", help="Read seven axes with BIN2 CRC and sequence checks")
    parser.add_argument("--inspect-j6", action="store_true", help="Read J6 registers and version on locked PCFB8")
    args = parser.parse_args()
    print(json.dumps(verify(args.read_arm, repair=args.repair_zero_300ms,
                            binary=args.binary or args.inspect_j6, inspect_j6=args.inspect_j6)))


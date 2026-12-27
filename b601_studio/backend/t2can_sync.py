# SYNC7 finite Type 24 observation, board-clock alignment and offline replay.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

from bisect import bisect_left
import csv
import json
import math
from pathlib import Path
import secrets
import struct
import time
from typing import Any

import serial

from .config import B601_RS_JOINTS, LOGS_DIR
from .mirror_clock import MAX_GAP_US, PERIOD_US
from .protocol.robstride import CanFrame, decode_active_report
from .t2can_binary import checksum
from .t2can_verify import REPAIR_RAW, checked_positions, packet, verify, wait_line

PAGE = struct.Struct("<3sBIIB48sH")
ROW = struct.Struct("<II8s")
CAPACITY = 360
START = 11
FIRST_PAGE = 32
Sample = dict[str, float]


def request(code: int, token: int) -> bytes:
    if not token or not (code==START or FIRST_PAGE<=code<FIRST_PAGE+CAPACITY//3):
        raise ValueError("Invalid SYNC7 request")
    head = struct.pack("<4sBBI",b"S7RQ",code,code^255,token)
    return head+struct.pack("<H",checksum(head))


def unpack(data: bytes, code: int, token: int) -> tuple[int,bytes]:
    if len(data)!=PAGE.size or checksum(data[:-2])!=int.from_bytes(data[-2:],"little"):
        raise ValueError("Invalid SYNC7 length or CRC")
    magic,index,nonce,count,status,payload,_ = PAGE.unpack(data)
    if (magic,index,nonce)!=(b"S7R",code,token):
        raise ValueError("Unexpected SYNC7 session or page")
    if status!=3 or not 14<=count<=CAPACITY:
        raise RuntimeError(f"SYNC7 complete={status&1} off={(status>>1)&1} frames={count}")
    return count,payload


def receive(port: serial.Serial) -> bytes:
    end = time.monotonic()+1.5
    buf = bytearray()
    while time.monotonic()<end and len(buf)<4096:
        buf.extend(port.read(port.in_waiting or 1))
        i = buf.find(b"S7R")
        if i>=0 and len(buf)>=i+PAGE.size:
            return bytes(buf[i:i+PAGE.size])
    raise TimeoutError("Missing SYNC7 response")


def capture() -> dict[str, Any]:
    info = verify(binary=True)
    if info["timeout_raw"]!=[REPAIR_RAW]*7 or info["run_mode"]!=[0]*7:
        raise RuntimeError("Unexpected timeout or control mode")
    with serial.Serial(info["port"],115200,timeout=.02,write_timeout=.05) as port:
        banner = wait_line(port, b"SYNC7 ")
        if not banner.startswith(("SYNC7 BIN2 B601 VERIFY1 LOCKED 1000000 A=OK",
                                  "SYNC7 PHY6 IMM2 IMB6 AKF6 FILT6 SPD6 ACK4 J6OBS BIN2 B601 VERIFY1 LOCKED 1000000 A=OK")):
            raise RuntimeError("Unexpected SYNC7 firmware")
        return capture_on_port(port)


def capture_on_port(port: serial.Serial) -> dict[str, Any]:
    positions = checked_positions(port)
    token = secrets.randbelow(0xffffffff)+1
    try:
        if port.write(request(START,token)) != 12:
            raise OSError("Incomplete SYNC7 request")
        until = time.monotonic()+.41
        while time.monotonic()<until:
            time.sleep(.01)
            if port.write(packet(6)) != 8:
                raise OSError("Incomplete SYNC7 heartbeat")
        header = receive(port)
        count,_ = unpack(header,0,token)
    finally:
        if port.write(packet(7)) != 8:
            raise OSError("Incomplete SYNC7 stop")
    pages = [header.hex()]
    for code in range(FIRST_PAGE,FIRST_PAGE+(count+2)//3):
        if port.write(request(code,token)) != 12:
            raise OSError("Incomplete SYNC7 page request")
        data = receive(port)
        if unpack(data,code,token)[0]!=count:
            raise ValueError("Count changed")
        pages.append(data.hex())
    return dict(token=token,pages=pages,preflight_rad=positions)


def decode(data: dict[str,Any]) -> list[list[Sample]]:
    token = data["token"]
    header,*pages = map(bytes.fromhex,data["pages"])
    count,meta = unpack(header,0,token)
    duration = int.from_bytes(meta[:4],"little")
    if len(pages)!=(count+2)//3 or not 400000<=duration<450000:
        raise ValueError("Incomplete window")
    streams: list[list[Sample]] = [[] for _ in range(7)]
    previous = 0
    for i,page in enumerate(pages):
        size,payload = unpack(page,FIRST_PAGE+i,token)
        if size!=count:
            raise ValueError("Inconsistent page")
        for j,(us,can_id,raw) in enumerate(ROW.iter_unpack(payload)):
            if i*3+j>=count:
                break
            axis = (can_id>>8)&255
            if not (previous<us<=duration and 1<=axis<=7 and can_id==0x180000ff+(axis<<8)):
                raise ValueError("Invalid time, axis, fault or mode")
            previous = us
            stream = streams[axis-1]
            m = decode_active_report(CanFrame(can_id,raw,direction="RX"),B601_RS_JOINTS[axis-1].motor_model)
            if m.temperature>=65 or (stream and (us-stream[-1]["us"]>=MAX_GAP_US or
                                                abs(m.position-stream[-1]["q_rad"])>math.pi)):
                raise ValueError("Temperature, gap or angle discontinuity")
            stream.append(dict(us=us,q_rad=m.position,v_rad_s=m.velocity,tau_nm=m.torque,temp_c=m.temperature))
    if any(len(s)<2 or duration-s[-1]["us"]>=MAX_GAP_US for s in streams):
        raise ValueError("Missing axis or late feedback")
    return streams


def align(streams: list[list[Sample]]) -> list[Sample]:
    """Interpolate only bracketed measurements. Never use aligned values for safety."""
    times = [[int(r["us"]) for r in s] for s in streams]
    start,end = max(t[0] for t in times),min(t[-1] for t in times)
    output = []
    for tick in range(start,end+1,PERIOD_US):
        row: Sample = {"us":tick}
        nearest = []
        for axis,(t,s) in enumerate(zip(times,streams,strict=True),1):
            hi = max(1,bisect_left(t,tick))
            lo = hi-1
            dt = t[hi]-t[lo]
            if not 0<dt<MAX_GAP_US or not t[lo]<=tick<=t[hi]:
                raise ValueError("Cannot interpolate this interval")
            weight = (tick-t[lo])/dt
            near = lo if weight<=.5 else hi
            nearest.append(t[near])
            row[f"j{axis}_offset_us"] = t[near]-tick
            for key in ("q_rad","v_rad_s","tau_nm","temp_c"):
                row[f"j{axis}_{key}"] = s[lo][key]+weight*(s[hi][key]-s[lo][key])
        row["spread_us"] = max(nearest)-min(nearest)
        output.append(row)
    if not output:
        raise ValueError("No common interval")
    return output


def save(data: dict[str, Any]) -> Path:
    path = LOGS_DIR/"t2can"/f"sync7-{time.time_ns()}.json"
    path.write_text(json.dumps(data),encoding="utf8")
    streams = decode(data)
    rows = align(streams)
    with path.with_suffix(".csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path.name,[len(s) for s in streams],len(rows))
    return path


if __name__=="__main__":
    save(capture())

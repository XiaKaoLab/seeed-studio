# J6 stationary velocity cross-check. Type 24, mechVel and mechPos on one board clock.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import time
import serial

from .t2can_binary import BatchReader, checksum
from .t2can_verify import REPAIR_RAW, packet, verify, wait_line


def decode(lines: list[bytes]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for i, line in enumerate(lines):
        body, crc = line.rsplit(b" ", 1)
        if len(crc) != 4 or checksum(body) != int(crc, 16):
            raise ValueError("J6 CRC")
        label, seq, t, tv, tq, raw, v, q = body.split()
        a, b, c = int(t), int(tv), int(tq)
        if (label != b"V6" or int(seq) != i or len(raw) != 8 or not 0 < a < b < c < 500000
                or (rows and not rows[-1]["q_us"] < a < rows[-1]["report_us"] + 15000)):
            raise ValueError("J6 sequence or time")
        vel, pos = struct.unpack(">ff", bytes.fromhex((v+q).decode()))
        if not math.isfinite(vel) or not math.isfinite(pos):
            raise ValueError("Nonfinite J6 register")
        row = dict(report_us=a, vel_us=b, q_us=c, q_rad=pos, mech_rad_s=vel,
                   report_rad_s=(2*int(raw[4:],16)/65535-1)*33,
                   report_rad=(2*int(raw[:4],16)/65535-1)*4*math.pi)
        if rows:
            prev = rows[-1]
            row["diff_rad_s"] = (pos-prev["q_rad"])*1e6/(c-prev["q_us"])
        rows.append(row)
    return rows


def attach_estimates(rows: list[dict[str, float]], frames: list[bytes]) -> None:
    for i, (row, frame) in enumerate(zip(rows, frames, strict=True)):
        body, crc = frame.rsplit(b" ", 1)
        if len(crc)!=4 or checksum(body)!=int(crc,16):
            raise ValueError("Invalid estimate CRC")
        tag, seq, ab, kf, *extra, cycles = body.split()
        if tag == b"A6":
            adaptive, nis, isolated = extra
            speed, score = struct.unpack(">ff",bytes.fromhex((adaptive+nis).decode()))
            if not math.isfinite(speed) or not math.isfinite(score) or score<0 or isolated not in (b"0",b"1"):
                raise ValueError("Invalid adaptive estimate")
            row.update(board_adaptive_rad_s=speed,board_nis=score,board_isolated=int(isolated))
        elif tag != b"F6" or extra:
            raise ValueError("Unknown estimator frame")
        v1, v2 = struct.unpack(">ff", bytes.fromhex((ab+kf).decode()))
        if (int(seq)!=i or not all(map(math.isfinite,(v1,v2)))
                or not 0 < int(cycles) <= 0xffffffff):
            raise ValueError("Invalid estimate")
        row.update(board_ab_rad_s=v1, board_kf_rad_s=v2, filter_cycles=int(cycles))


def attach_imm(rows: list[dict[str, float]], frames: list[bytes]) -> None:
    for i,(row,frame) in enumerate(zip(rows,frames,strict=True)):
        body,crc = frame.rsplit(b" ",1)
        if len(crc)!=4 or checksum(body)!=int(crc,16):
            raise ValueError("Invalid IMM CRC")
        tag,seq,*words,cycles = body.split()
        if (tag!=b"I6" or int(seq)!=i or len(words)!=4 or any(len(x)!=8 for x in words)
                or not 0<int(cycles)<=0xffffffff):
            raise ValueError("Invalid IMM frame")
        speed,rest,cv,ca = struct.unpack(">4f",bytes.fromhex(b"".join(words).decode()))
        if (not math.isfinite(speed) or not all(0<=p<=1 for p in (rest,cv,ca))
                or abs(rest+cv+ca-1)>1e-5):
            raise ValueError("Invalid IMM probabilities")
        row.update(board_imm_rad_s=speed,board_p_static=rest,board_p_cv=cv,
                   board_p_ca=ca,imm_cycles=int(cycles))


IMM_PACKET = struct.Struct("<3sBBIHH4s9fIIH")


def decode_imm_packets(packets: list[bytes]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for i,data in enumerate(packets):
        if len(data)!=IMM_PACKET.size or checksum(data[:-2])!=int.from_bytes(data[-2:],"little"):
            raise ValueError("Bad IMM packet CRC or length")
        physical = data[:3]==b"P6B"
        torque_temp = data[29:33]
        unpacked = data[:29]+bytes(4)+data[33:] if physical else data
        magic,seq,flag,t,dv,dq,raw,*values,cycles,cost,_ = IMM_PACKET.unpack(unpacked)
        if (magic not in (b"I6B",b"P6B") or (i and magic!=packets[0][:3]) or seq!=i or flag>1 or not cycles or not cost or
                not 0<dv<dq<5000 or not 0<t<t+dq<500000 or
                (rows and not rows[-1]["q_us"]<t<rows[-1]["report_us"]+15000)):
            raise ValueError("Invalid IMM sequence or time")
        vel,q,ab,kf,adaptive,nis,imm,rest,cv = values
        if (not all(map(math.isfinite,values)) or nis<0 or min(rest,cv)<0 or
                max(rest,cv)>1 or rest+cv>1.000001):
            raise ValueError("Invalid IMM values")
        pos,speed = struct.unpack(">HH",raw)
        row = dict(report_us=t,vel_us=t+dv,q_us=t+dq,q_rad=q,mech_rad_s=vel,
                   report_rad_s=(2*speed/65535-1)*33,report_rad=(2*pos/65535-1)*4*math.pi,
                   board_ab_rad_s=ab,board_kf_rad_s=kf,board_adaptive_rad_s=adaptive,
                   board_nis=nis,board_isolated=flag,board_imm_rad_s=imm,
                   board_p_static=rest,board_p_cv=cv,board_p_ca=max(0.,1-rest-cv),
                   filter_cycles=cycles,imm_cycles=cost)
        if physical:
            torque,temp = struct.unpack(">HH",torque_temp)
            if abs(ab)>33 or temp>=650:
                raise ValueError("Invalid PHY6 measurement")
            row["board_physical_rad_s"] = row.pop("board_ab_rad_s")
            del row["board_kf_rad_s"]
            row.update(torque_nm=(2*torque/65535-1)*14,temp_c=temp*.1)
        if rows:
            row["diff_rad_s"]=(q-rows[-1]["q_rad"])*1e6/(t+dq-rows[-1]["q_us"])
        rows.append(row)
    return rows


def check_window(line: bytes, packets: list[bytes]) -> None:
    """Report transport gaps without filling or accepting incomplete windows."""
    fields = line.split()
    if fields[:3] != [b"VEND", b"40", b"1"]:
        raise RuntimeError(f"Invalid count or unverified shutdown: {line!r}")
    seq = [p[3] for p in packets if len(p) == IMM_PACKET.size and p[:3] == b"P6B"]
    if len(packets) != 40 or seq != list(range(40)):
        missing = sorted(set(range(40)).difference(seq))
        raise RuntimeError(f"PHY6 incomplete or out of order: received={len(packets)} missing={missing}")


def capture() -> Path:
    info = verify(binary=True)
    if info["timeout_raw"] != [REPAIR_RAW]*7 or info["run_mode"] != [0]*7:
        raise RuntimeError("Preflight failed")
    packets: list[bytes] = []
    with serial.Serial(info["port"],115200,timeout=.03,write_timeout=.05) as port:
        wait_line(port,b"PHY6 IMM2 IMB6 AKF6 FILT6 SPD6 ACK4 J6OBS BIN2 B601 VERIFY1 LOCKED 1000000 A=OK")
        port.write(packet(0))
        if "internal=1 issued=1 match=1" not in wait_line(port,b"PROBE "):
            raise RuntimeError("Probe failed")
        BatchReader(port).read(0)
        try:
            port.write(b"J6-SPEED-001")
            deadline = time.monotonic()+2
            buf = bytearray()
            while time.monotonic()<deadline:
                buf.extend(port.read(port.in_waiting or 1))
                while buf.startswith(b"P6B") and len(buf)>=IMM_PACKET.size:
                    packets.append(bytes(buf[:IMM_PACKET.size]))
                    del buf[:IMM_PACKET.size]
                if buf.startswith(b"VEND ") and b"\n" in buf:
                    break
                if len(buf)>4096:
                    raise ValueError("Unexpected data during capture")
            else:
                raise TimeoutError("Missing telemetry shutdown confirmation")
        finally:
            port.write(packet(7))
    line = bytes(buf.splitlines()[0])
    print(line.decode(),len(packets))
    check_window(line, packets)
    rows = decode_imm_packets(packets)
    path = Path(__file__).resolve().parents[1]/"logs"/"t2can"/f"spd6-{time.time_ns()}.json"
    path.write_text(json.dumps(dict(version="PHY6",preflight_rad=info["position_rad"],rows=rows,packets=[x.hex() for x in packets])),encoding="utf8")
    return path


if __name__ == "__main__":
    print(capture())

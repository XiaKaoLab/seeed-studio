# Explicit single-window J6 shadow observation, optional J6 RESET acknowledgement test.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
import time
import serial
from .protocol.robstride import CanFrame, decode_active_report
from .t2can_verify import REPAIR_RAW, checked_positions, packet, verify, wait_line


def describe_fault(line: str) -> str:
    """Keep raw firmware evidence, including failures on the first sample."""
    if not line.startswith("J6OBS FAULT "):
        return line
    try:
        fields = dict(token.split("=", 1) for token in line.split()[2:])
        if fields["code"] != "2" or int(fields["id"], 16) != 0x180006ff:
            return line
        frame = CanFrame(0x180006ff, bytes.fromhex(fields["data"]), direction="RX")
        st = decode_active_report(frame, "rs-00")
        return (f"{line} J6 q_rad={st.position:.6f} dq_rad_s={st.velocity:.6f} "
                f"tau_nm={st.torque:.6f} temp_c={st.temperature:.1f}")
    except (KeyError, ValueError):
        return line


def parse_ack(line: str, *, lease: bool = False, stall: bool = False) -> dict[str, int]:
    fields = ("state", "ticks", "frames", "elapsed_us", "max_gap_us", "reports_off",
              "reset_ack", "ack_us", "limit_mnm", "peak_estimate_unm")
    supervised = line.startswith("J6ACK6 ")
    if stall and (lease or not supervised):
        raise ValueError("Stall requires an independent task")
    fast = supervised or line.startswith("J6ACK5 ")
    if fast:
        fields += ("dispatch_us", "lease_trip", "heartbeat_age_us")
        if supervised:
            fields += ("pause_us",)
    elif lease or not line.startswith("J6ACK "):
        raise ValueError("Wrong response")
    result = dict(zip(fields, map(int, line.split()[1:]), strict=True))
    if fast:
        total = result["dispatch_us"] + result["ack_us"]
        age = result["heartbeat_age_us"]
        if stall:
            valid = (result["lease_trip"] == 2 and age == 15000 and result["ticks"] == 4
                     and age + total < result["pause_us"] <= result["elapsed_us"])
        else:
            valid = (result["lease_trip"] == int(lease) and not result.get("pause_us")
                     and (age == 50000 if lease else 0 <= age < 50000))
        if not valid or result["dispatch_us"] < 0 or total >= 5000:
            raise RuntimeError(result)
        result["trigger_to_ack_us"] = total
        if stall:
            result["last_tick_to_ack_us"] = result.pop("heartbeat_age_us") + total
            result["stall_trip"] = result.pop("lease_trip") == 2
    if (result["state"] != (5 if lease or stall else 2) or result["ticks"] < 1 or result["frames"] < 7
            or result["reports_off"] != 1 or result["reset_ack"] != 1
            or not 0 < result["ack_us"] < 5000
            or not 0 < result["limit_mnm"] <= 17000
            or not 0 <= result["peak_estimate_unm"] <= min(500000, result["limit_mnm"]*1000)):
        raise RuntimeError(result)
    return result


def check_ack_banner(line: str) -> None:
    suffix = "BIN2 B601 VERIFY1 LOCKED 1000000 A=OK"
    if not line.startswith(("ACK4 J6OBS " + suffix, "ACK4 TMO6000 SYNC7 " + suffix,
                            "ACK5 TMO6000 SYNC7 " + suffix, "ACK6 TMO6000 SYNC7 " + suffix)):
        raise RuntimeError("Unexpected RESET diagnostic firmware")


def reset_ack_on_port(port: serial.Serial, case: str, banner: str) -> dict[str, int]:
    check_ack_banner(banner)
    stall, lease = case == "stall-ack", case == "lease-ack"
    if (case not in ("reset-ack", "lease-ack", "stall-ack")
            or (stall and not banner.startswith("ACK6 ")) or (lease and banner.startswith("ACK4 "))):
        raise ValueError("Unsupported RESET diagnostic")
    checked_positions(port)
    marker = b"J6ACK " if banner.startswith("ACK4 ") else b"J6"+banner[:5].encode()
    try:
        if port.write(b"J6-STALL-CHK" if stall else b"J6-STOP-TEST") != 12:
            raise OSError("Incomplete RESET diagnostic request")
        for _ in range(2 if stall else 6):
            time.sleep(.01)
            if port.write(packet(6)) != 8:
                raise OSError("Incomplete diagnostic heartbeat")
        if not (stall or lease) and port.write(packet(7)) != 8:
            raise OSError("Incomplete host stop")
        return parse_ack(wait_line(port, marker), lease=lease, stall=stall)
    finally:
        if port.write(packet(7)) != 8:
            raise OSError("Incomplete diagnostic stop")


def observe(case: str) -> dict[str, int]:
    expected = {"reset-ack": 2, "lease-ack": 5, "stall-ack": 5, "stop": 2, "lease": 5, "deadline": 6}[case]
    info = verify(binary=True)
    if info["timeout_raw"] != [REPAIR_RAW]*7 or info["run_mode"] != [0]*7:
        raise RuntimeError("Unexpected timeout or control mode")
    with serial.Serial(info["port"],115200,timeout=.03,write_timeout=.05) as port:
        stall = case == "stall-ack"
        if stall or case in ("reset-ack", "lease-ack"):
            banner = wait_line(port, b"ACK6 " if stall else b"ACK")
            return reset_ack_on_port(port, case, banner)
        wait_line(port, b"J6OBS BIN2 B601 VERIFY1 LOCKED 1000000 A=OK")
        checked_positions(port)
        try:
            port.write(b"J6-SHADOW-V1")
            if case == "stop":
                time.sleep(.025)
                port.write(packet(7))
            elif case == "deadline":
                end = time.monotonic()+.51
                while time.monotonic()<end:
                    time.sleep(.01)
                    port.write(packet(6))
            line = wait_line(port,b"J6OBS ")
            if line.startswith("J6OBS BIN2 "):
                line = wait_line(port,b"J6OBS ")
        finally:
            port.write(packet(7))
    if line.startswith("J6OBS FAULT"):
        raise RuntimeError(describe_fault(line))
    fields = ("state","ticks","frames","elapsed_us","max_gap_us","reports_off","motion_tx")
    result = dict(zip(fields,map(int,line.split()[1:]),strict=True))
    if result["reports_off"] != 1 or result["motion_tx"] or result["state"] != expected or not result["ticks"]:
        raise RuntimeError(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("reset-ack","lease-ack","stall-ack","stop","lease","deadline"))
    print(json.dumps(observe(parser.parse_args().case)))

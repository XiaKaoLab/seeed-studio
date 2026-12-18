# Explicit single-window J6 shadow observation, optional J6 RESET acknowledgement test.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
import time
import serial
from .protocol.robstride import CanFrame, decode_active_report
from .t2can_verify import BatchReader, REPAIR_RAW, packet, verify, wait_line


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


def parse_ack(line: str) -> dict[str, int]:
    fields = ("state", "ticks", "frames", "elapsed_us", "max_gap_us", "reports_off",
              "reset_ack", "ack_us", "limit_mnm", "peak_estimate_unm")
    if not line.startswith("J6ACK "):
        raise ValueError("Wrong response")
    result = dict(zip(fields, map(int, line.split()[1:]), strict=True))
    if (result["state"] != 2 or result["ticks"] < 1 or result["frames"] < 7
            or result["reports_off"] != 1 or result["reset_ack"] != 1
            or not 0 < result["ack_us"] < 5000
            or not 0 < result["limit_mnm"] <= 17000
            or not 0 <= result["peak_estimate_unm"] <= min(500000, result["limit_mnm"]*1000)):
        raise RuntimeError(result)
    return result


def observe(case: str) -> dict[str, int]:
    expected = {"reset-ack": 2, "stop": 2, "lease": 5, "deadline": 6}[case]
    info = verify(binary=True)
    if info["timeout_raw"] != [REPAIR_RAW]*7 or info["run_mode"] != [0]*7:
        raise RuntimeError("Unexpected timeout or control mode")
    with serial.Serial(info["port"],115200,timeout=.03,write_timeout=.05) as port:
        ack = case == "reset-ack"
        wait_line(port,(b"ACK4 " if ack else b"")+b"J6OBS BIN2 B601 VERIFY1 LOCKED 1000000 A=OK")
        port.write(packet(0))
        if "internal=1 issued=1 match=1" not in wait_line(port,b"PROBE "):
            raise RuntimeError("Probe failed")
        BatchReader(port).read(0)
        try:
            port.write(b"J6-STOP-TEST" if ack else b"J6-SHADOW-V1")
            if ack:
                for _ in range(6):
                    time.sleep(.01)
                    port.write(packet(6))
                port.write(packet(7))
                return parse_ack(wait_line(port,b"J6ACK "))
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
    parser.add_argument("case", choices=("reset-ack","stop","lease","deadline"))
    print(json.dumps(observe(parser.parse_args().case)))

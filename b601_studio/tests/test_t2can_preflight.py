# PCFB8 read-only wire format and unattended RESET diagnostic failure tests.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, call

import pytest

from b601_studio.backend import t2can_preflight as pf
from b601_studio.backend.t2can_binary import BatchReader, FRAME, checksum
from b601_studio.backend.t2can_verify import check_feedback_banner

ACK_BANNER = "ACK6 TMO6000 SYNC7 BIN2 B601 VERIFY1 LOCKED 1000000 A=OK rxA=0"


def test_j6_fixed_can_query(tmp_path: Path) -> None:
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("host C compiler unavailable")
    src = Path(__file__).resolve().parents[1]/"firmware/t2can/src"
    test = tmp_path/"version.c"
    test.write_text(r"""
#include <assert.h>
#include "j6_info.h"
int main(void) {
    uint8_t out[16];
    memset(out, 255, 16);
    j6_version_object(out);
    uint32_t packed;
    memcpy(&packed, out, 4);
    assert(((packed & 2047) << 18 | (packed >> 11)) == 0x1a00ff06);
    const uint8_t expected[12]={0x18,0,0,0,0,0xc4};
    assert(memcmp(out+4,expected,12)==0 && J6_INFO_COMMAND==14);
    uint8_t reply[8]={0,0xc4,0x56,0,0,3,7,0};
    assert(j6_version_reply(0x020006ffu,reply));
    for(unsigned i=0;i<29;i++) assert(!j6_version_reply(0x020006ffu^(1u<<i),reply));
    for(unsigned i=0;i<3;i++){
        reply[i]^=1;
        assert(!j6_version_reply(0x020006ffu,reply));
        reply[i]^=1;
    }
    memset(reply+3,0,4);
    assert(!j6_version_reply(0x020006ffu,reply));
    return 0;
}""", encoding="ascii")
    exe = tmp_path/"version.exe"
    subprocess.run([cc, "-Wall", "-Werror", "-O2", "-I", str(src), str(test), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_locked_firmware_versions() -> None:
    suffix = "J6LP ACK6 TMO6000 SYNC7 BIN2 B601 VERIFY1 LOCKED 1000000 A=OK rxA=0"
    assert check_feedback_banner("PCFB8 J6INFO "+suffix) == "PCFB8"
    assert check_feedback_banner("PCFB7 "+suffix) == "PCFB7"
    for bad in ["PCFB8 "+suffix, "PCFB7 J6INFO "+suffix, "PCFB8 J6INFO "+suffix.replace("LOCKED", "RUN"),
                "PCFB7 "+suffix.replace("OK", "OKAY"), "PCFB7 "+suffix.replace("OK", "FAIL")]:
        with pytest.raises(RuntimeError):
            check_feedback_banner(bad)


def version_frame(*, seq: int = 42, count: int = 1, can_id: int = 0x020006ff, rtt: int = 481,
                  raw: bytes = bytes.fromhex("00c4560000030700"), limit: float = 14.,
                  position: float = 0.01, velocity: float = 0.) -> bytes:
    payload = struct.pack("<fffI8sI", limit, position, velocity, can_id, raw, rtt)
    head = FRAME.pack(b"BRS2", 13, count, 7, 0, seq, 13000, 5500, payload, 0)[:-2]
    return head+struct.pack("<H", checksum(head))


def test_j6_info_strict_read() -> None:
    port = Mock(in_waiting=54)
    port.write.return_value = 12
    port.read.return_value = version_frame()
    reader = BatchReader(port)
    reader.sequence = 41
    info = reader.read_j6_info()
    request = struct.pack("<4sBBI", b"BRQ2", 14, 241, 42)
    port.write.assert_called_once_with(request+struct.pack("<H", checksum(request)))
    assert (info.limit_nm, info.version, info.version_rtt_us) == (14., "0.0.3.7", 481)
    with pytest.raises(ValueError):
        reader.read(13)
    reader.sequence = 41
    with pytest.raises(ValueError, match="Stale"):
        reader.read_j6_info()
    assert reader.completed_us == 13000


def test_version_rejects_corrupt_or_unrelated_data() -> None:
    frame = version_frame()
    invalid = [version_frame(seq=41), version_frame(count=7), version_frame(can_id=0x028006ff),
               version_frame(can_id=0x020106ff), version_frame(can_id=0x020005ff),
               version_frame(raw=bytes(8)), version_frame(raw=bytes.fromhex("00c4560000000000")),
               version_frame(limit=0), version_frame(limit=float("nan")), version_frame(rtt=0),
               version_frame(rtt=2500), version_frame(position=float("inf")), version_frame(velocity=float("nan"))]
    for i in range(len(frame)):
        corrupt = bytearray(frame)
        corrupt[i] ^= 1
        invalid.append(bytes(corrupt))
    for data in invalid:
        reader = BatchReader(Mock())
        reader.sequence = 42
        reader._exchange = Mock(return_value=data)  # type: ignore[method-assign]
        with pytest.raises(ValueError):
            reader.read_j6_info()
        assert reader.completed_us == 0


@pytest.fixture()
def setup_link(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    info = dict(port="COM_TEST", firmware="PCFB7", motion_supported=False,
                run_mode=[0]*7, timeout_raw=[6000]*7)
    monkeypatch.setattr(pf, "verify", Mock(return_value=info))
    monkeypatch.setattr(pf, "native_filter", Mock())
    monkeypatch.setattr(pf, "RustLink", Mock())
    monkeypatch.setattr(pf, "run_window", Mock(return_value={"motion_tx": 0}))
    monkeypatch.setattr(pf.serial, "Serial", MagicMock())
    monkeypatch.setattr(pf, "wait_line", Mock(return_value="PCFB7 J6LP "+ACK_BANNER))
    monkeypatch.setattr(pf, "capture_on_port", Mock(return_value={}))
    stream = [dict(us=t, q_rad=0., v_rad_s=0., tau_nm=0., temp_c=29.) for t in (1000, 11000)]
    monkeypatch.setattr(pf, "decode", Mock(return_value=[stream]*7))
    monkeypatch.setattr(pf, "reset_ack_on_port", Mock(return_value={"limit_mnm": 14000}))
    return info


def test_default_preflight_never_toggles_or_disables(setup_link: dict[str, Any]) -> None:
    result: dict[str, Any] = {}
    pf.inspect(result, reset_tests=False)
    pf.verify.assert_called_once_with(binary=True, inspect_j6=True)
    pf.RustLink.assert_called_once_with("COM_TEST", 200, False)
    pf.capture_on_port.assert_not_called()
    pf.reset_ack_on_port.assert_not_called()
    pf.serial.Serial.assert_not_called()
    assert result["completed"] and not result["run_stop_verified"]
    assert result["j6_register_within_debug_limit"] is None


def test_reset_results_do_not_authorize_run(setup_link: dict[str, Any]) -> None:
    result: dict[str, Any] = {}
    pf.inspect(result, reset_tests=True)
    pf.serial.Serial.assert_called_once()
    port = pf.serial.Serial.return_value.__enter__.return_value
    assert pf.reset_ack_on_port.call_args_list == [
        call(port, c, ACK_BANNER) for c in ("reset-ack", "lease-ack", "stall-ack")]
    assert pf.capture_on_port.call_args_list == [call(port), call(port)] and result["completed"]
    assert not result["run_stop_verified"] and result["j6_debug_limit_nm"] == 7.
    assert result["j6_register_limit_nm"] == 14. and result["j6_register_within_debug_limit"] is False


def test_reset_stops_on_first_fault(setup_link: dict[str, Any]) -> None:
    result: dict[str, Any] = {}
    pf.reset_ack_on_port.side_effect = [{"limit_mnm": 14000}, RuntimeError("no ACK")]
    with pytest.raises(RuntimeError, match="no ACK"):
        pf.inspect(result, reset_tests=True)
    assert pf.reset_ack_on_port.call_count == 2 and pf.capture_on_port.call_count == 1
    assert not result["completed"] and list(result["stop_checks"]) == ["reset-ack"]


def test_reset_rejects_stale_or_fast_observations(setup_link: dict[str, Any]) -> None:
    pf.decode.return_value[5][0]["v_rad_s"] = -0.1
    with pytest.raises(RuntimeError, match="stationary"):
        pf.inspect({}, reset_tests=True)
    pf.reset_ack_on_port.assert_not_called()
    setup_link["timeout_raw"][2] = 0
    with pytest.raises(RuntimeError, match="timeout"):
        pf.inspect({}, reset_tests=True)
    assert pf.capture_on_port.call_count == 1


def test_reconnected_board_change_aborts_checks(setup_link: dict[str, Any]) -> None:
    pf.wait_line.return_value = "PCFB8 J6INFO J6LP "+ACK_BANNER
    with pytest.raises(RuntimeError, match="Board changed"):
        pf.inspect({}, reset_tests=True)
    pf.capture_on_port.assert_not_called()
    pf.reset_ack_on_port.assert_not_called()


def test_each_check_requires_live_identity_and_registers(monkeypatch: pytest.MonkeyPatch) -> None:
    from b601_studio.backend import t2can_verify as bridge
    port = Mock()
    port.write.return_value = 8
    reader = Mock()
    reader.read.side_effect = [[3000], [0]*7, [6000]*7, [0.]*7, [3000], [0]*7, [0]*7]
    monkeypatch.setattr(bridge, "BatchReader", Mock(return_value=reader))
    monkeypatch.setattr(bridge, "wait_line", Mock(return_value="PROBE axis=1 internal=1 issued=1 match=1 con=0"))
    assert bridge.checked_positions(port) == [0.]*7
    with pytest.raises(RuntimeError, match="timeout"):
        pf.reset_ack_on_port(port, "lease-ack", ACK_BANNER)
    assert reader.read.call_args_list == [call(i) for i in (0, 2, 3, 1, 0, 2, 3)]
    assert port.write.call_args_list == [call(bridge.packet(0))]*2


def test_short_heartbeat_still_sends_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    from b601_studio.backend import t2can_shadow as shadow
    port = Mock()
    port.write.side_effect = [12, 7, 8]
    monkeypatch.setattr(shadow, "checked_positions", Mock(return_value=[0.]*7))
    with pytest.raises(OSError, match="heartbeat"):
        pf.reset_ack_on_port(port, "lease-ack", ACK_BANNER)
    assert port.write.call_args_list == [call(b"J6-STOP-TEST"), call(shadow.packet(6)), call(shadow.packet(7))]


def test_failed_preflight_audit_is_separate_from_motion(tmp_path: Path, setup_link: dict[str, Any]) -> None:
    root = tmp_path/"t2can"
    root.mkdir()
    result: dict[str, Any] = {}
    pf.reset_ack_on_port.side_effect = [{"limit_mnm": 14000}, RuntimeError("no ACK")]
    with pytest.raises(RuntimeError, match="no ACK"):
        pf.inspect(result, reset_tests=True)
    result["error"] = "no ACK"
    path = root/"preflight-test.json"
    pf.save_diagnostics(result, path)
    events = [json.loads(row) for row in (tmp_path/"events.jsonl").read_text(encoding="utf8").splitlines()]
    assert [row["event"] for row in events] == ["t2can_reset_ack", "t2can_preflight"]
    assert events[0]["detail"]["case"] == "reset-ack"
    assert events[1]["level"] == "ERROR" and events[1]["detail"]["error"] == "no ACK"
    assert not events[1]["detail"]["run_stop_verified"]
    assert not json.loads(path.read_text(encoding="utf8"))["completed"]

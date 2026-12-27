# Verify host feedback timing, isolation and allowed USB opcodes.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import struct
from typing import cast

import pytest
import serial

from b601_studio.backend.bus.t2can_feedback import FeedbackLink
from b601_studio.backend.coupled_filter import ArmFilter
from b601_studio.backend.host_feedback import run
from b601_studio.backend.t2can_binary import FRAME, checksum
from b601_studio.backend.t2can_verify import packet


class Port:
    def __init__(self) -> None:
        self.commands: list[int] = []
        self.reply = b""
        self.step = 4300

    def read_until(self) -> bytes:
        if not self.commands:
            return b"BIN2 B601 VERIFY1 LOCKED 1000000 A=OK\n"
        return b"PROBE internal=1 issued=1 match=1\n"

    @property
    def in_waiting(self) -> int:
        return len(self.reply)

    def read(self, n: int) -> bytes:
        data, self.reply = self.reply[:n], self.reply[n:]
        return data

    def write(self, data: bytes) -> int:
        if data == packet(0):
            self.commands.append(0)
            return len(data)
        magic, op, comp, seq, crc = struct.unpack("<4sBBIH", data)
        assert magic == b"BRQ2" and comp == op ^ 255 and crc == checksum(data[:-2])
        assert op in range(1, 5)
        self.commands.append(op)
        payload = struct.pack("<7I", *([6000 if op == 4 else 0]*7))
        body = FRAME.pack(b"BRS2", op-1, 7, 7, 0, seq, len(self.commands)*self.step, 3300, payload, 0)[:-2]
        self.reply = body + struct.pack("<H", checksum(body))
        return len(data)


def test_query_only() -> None:
    port = Port()
    link = FeedbackLink(cast(serial.Serial, port))
    result = run(link, 4, ArmFilter(False))
    assert port.commands == [0, 1, 3, 4, 2, 2, 2, 2]
    assert result["p50_p99"]["gap_us"] == [4300, 4300]
    assert result["board_hz"] == pytest.approx(1e6 / 4300)
    assert result["host_hz"] > 0
    assert len(result["rows"][0]["state"]) == 18
    link.timeout_raw[0] = 0
    with pytest.raises(ValueError, match="configuration"):
        run(link, 4, ArmFilter(False))
    assert len(port.commands) == 8


def test_stale_window() -> None:
    port = Port()
    port.step = 15000
    with pytest.raises(ValueError, match="Stale"):
        run(FeedbackLink(cast(serial.Serial, port)), 4, ArmFilter(False))


def test_native_link_preserves_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock
    from b601_studio.backend import host_feedback as host

    module = Mock()
    device = module.Bin2.return_value
    device.modes = [0] * 7
    device.timeout_raw = [6000] * 7
    device.sample.side_effect = [(stamp, 2200, 3000., [0.] * 7) for stamp in (5000, 8000)]
    monkeypatch.setattr(host, "_tracking_extension", lambda path: module)
    link = host.RustLink("COM10", 2, False)
    assert run(link, 2, ArmFilter(False))["p50_p99"]["gap_us"] == [3000, 3000]
    device.timeout_raw[2] = 0
    with pytest.raises(ValueError, match="configuration"):
        run(host.RustLink("COM10", 2, True), 2, ArmFilter(False))
    assert device.sample.call_count == 2


@pytest.mark.parametrize("pause_at", [1, 3, 4])
def test_host_stall_rejects_timely_board_data(monkeypatch: pytest.MonkeyPatch, pause_at: int) -> None:
    from unittest.mock import Mock
    from b601_studio.backend import host_feedback as host

    # Host stalls in the read, during estimation, or between two reads.
    ticks = [0, 3_000, 3_010, 3_022, 3_030, 6_000, 6_010, 6_022]
    clock = iter((us + (15_000 if i >= pause_at else 0))*1000 for i, us in enumerate(ticks))
    monkeypatch.setattr(host, "time", Mock(perf_counter_ns=lambda: next(clock)))
    link = Mock(modes=[0]*7, timeout_raw=[6000]*7)
    link.sample.side_effect = [host.Feedback(t, 2600, 3000, (0.,)*7) for t in (4000, 7000)]
    observer = Mock()
    observer.update_batch.return_value = ([0.]*18, [0.]*18)
    with pytest.raises(ValueError, match="Stale"):
        host.run(link, 2, observer)
    assert observer.update_batch.call_count == (0 if pause_at == 1 else 1)


def test_prefetch_result_includes_request_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock
    from b601_studio.backend import host_feedback as host

    clock = iter([0, 1_000_000, 1_010_000, 1_100_000])
    monkeypatch.setattr(host, "time", Mock(perf_counter_ns=lambda: next(clock)))
    link = Mock(modes=[0]*7, timeout_raw=[6000]*7)
    link.sample.return_value = host.Feedback(5000, 2600, 14900, (0.,)*7)
    observer = Mock()
    observer.update_batch.return_value = ([], [])
    with pytest.raises(ValueError, match="Stale observer"):
        host.run(link, 2, observer)
    assert link.sample.call_count == 1


def test_native_window_one_call_and_no_partial_results() -> None:
    from unittest.mock import Mock
    from b601_studio.backend.host_feedback import run_window

    link = Mock(modes=[0]*7, timeout_raw=[6000]*7)
    observer = Mock()
    data = [(t, 2300, 3000., [0.]*7, ns, 8., 3009., [0.]*18, [0.]*18)
            for t, ns in ((10000, 3_000_000), (13100, 6_100_000))]
    link.device.observe_window.return_value = data
    summary = run_window(link, 2, observer)
    link.device.observe_window.assert_called_once_with(observer, 2)
    link.sample.assert_not_called()
    assert summary["motion_tx"] == 0 and summary["samples"] == 2
    assert summary["host_hz"] == pytest.approx(1e6/3100)
    assert summary["p50_p99"]["gap_us"] == [3100., 3100.]
    assert summary["maxima"]["result_us"] == 3009.
    link.device.observe_window.return_value = data[:1]
    with pytest.raises(ValueError, match="Incomplete"):
        run_window(link, 2, observer)
    link.modes[5] = 1
    with pytest.raises(ValueError, match="configuration"):
        run_window(link, 2, observer)
    assert link.device.observe_window.call_count == 2

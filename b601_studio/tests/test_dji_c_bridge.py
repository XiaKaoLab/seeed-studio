# Exercise actual board C code through fragmented CDC and the project virtual CAN.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from b601_studio.backend.bus.dji_c_bridge import HELLO, QUERY, SCAN, SIZE, packet, probe, scan_batch
from b601_studio.backend.bus.virtual_bus import VirtualRobstrideBus
from b601_studio.backend.config import DEFAULT_HOST_ID
from b601_studio.backend.protocol.robstride import CanFrame, encode_get_device_id_frame


class Link:
    def __init__(self, lib: ct.CDLL) -> None:
        self.lib = lib
        self.state = ct.create_string_buffer(128)
        self.out = ct.create_string_buffer(SIZE)
        self.buf = bytearray()
        self.bus = VirtualRobstrideBus()
        self.bus.connect()
        self.ids: list[int] = []
        self.now_ms = 0
        self.lib.bridge_reset(self.state)

    def reset_input_buffer(self) -> None:
        self.buf.clear()

    def read(self, size: int) -> bytes:
        n = min(size, 3)
        chunk = self.buf[:n]
        del self.buf[:n]
        return bytes(chunk)

    def write(self, data: bytes) -> int:
        ext = ct.c_uint32()
        for byte in data:
            action = self.lib.bridge_byte(self.state, byte, self.now_ms, ct.byref(ext), self.out)
            if action == 1:
                self.ids.append(ext.value)
                self.bus.send(CanFrame(ext.value, bytes(8)))
                rx = self.bus.recv()
                assert rx is not None
                action = self.lib.bridge_reply(self.state, self.now_ms, rx.arbitration_id,
                                               rx.data, self.out)
            if action == 2:
                self.buf.extend(b"noise" + self.out.raw)
        return len(data)


@pytest.fixture(scope="module")
def kernel(tmp_path_factory: pytest.TempPathFactory) -> ct.CDLL:
    if not shutil.which("gcc"):
        pytest.skip("Host GCC required for board C parity tests")
    source = Path(__file__).resolve().parents[1] / "firmware/dji_board_c/bridge.c"
    dll = tmp_path_factory.mktemp("bridge") / ("test.dll" if os.name == "nt" else "test.so")
    pic = [] if os.name == "nt" else ["-fPIC"]
    adapter = dll.with_suffix(".c")
    adapter.write_text('#include "bridge.h"\n_Static_assert(sizeof(Bridge)<=128,"state");\n'
                       'const uint8_t *scan_data(Bridge *b){ return b->scan; }\n')
    subprocess.run(["gcc", "-Wall", "-Werror", "-shared", *pic, str(source), "-I", str(source.parent), str(adapter), "-o", str(dll)],
                   check=True)
    lib = ct.CDLL(str(dll))
    lib.scan_data.restype = ct.c_void_p
    lib.bridge_reset.restype = None
    return lib


def test_scan(kernel: ct.CDLL) -> None:
    link = Link(kernel)
    assert probe(link) == {} and not link.ids
    assert probe(link, scan=True) == {
        i: link.bus.motors[i].uuid.hex().upper() for i in range(1, 8)
    }
    assert link.ids == [encode_get_device_id_frame(DEFAULT_HOST_ID, i).arbitration_id
                        for i in range(1, 8)]


def test_guards(kernel: ct.CDLL) -> None:
    link = Link(kernel)
    cmd = packet(QUERY, 0, 1)
    link.write(cmd + packet(HELLO, 65535, 0))
    link.write(cmd[:-1] + bytes([cmd[-1] ^ 1]))
    link.write(packet(3, 0, 1) + packet(QUERY, 0, 8) + packet(QUERY, 0, 1, b"x" * 8))
    assert not link.ids
    link.write(cmd + cmd)
    assert len(link.ids) == 1
    kernel.bridge_reset(link.state)
    link.write(packet(QUERY, 1, 2))
    assert len(link.ids) == 1


def test_drop_late_and_foreign_replies(kernel: ct.CDLL) -> None:
    link = Link(kernel)
    link.write(packet(HELLO, 1, 0))
    ext = ct.c_uint32()
    for byte in packet(QUERY, 2, 1):
        action = kernel.bridge_byte(link.state, byte, 0, ct.byref(ext), link.out)
    assert action == 1
    assert kernel.bridge_reply(link.state, 1, 0x2fe, bytes(8), link.out) == 0
    assert kernel.bridge_reply(link.state, 40, 0x1fe, bytes(8), link.out) == 0


class BatchLink(Link):
    missing: int = 0

    def write(self, data: bytes) -> int:
        if data[3] != SCAN:
            return super().write(data)
        ext = ct.c_uint32()
        for byte in data:
            action = self.lib.bridge_byte(self.state, byte, self.now_ms, ct.byref(ext), self.out)
        assert action == 3
        replies = []

        @ct.CFUNCTYPE(ct.c_int, ct.c_uint32)
        def submit(can_id: int) -> int:
            self.ids.append(can_id)
            return 1

        busy = ct.CFUNCTYPE(ct.c_int, ct.c_uint32)(lambda _: 0)
        self.lib.bridge_fill(self.state, 0, busy)
        for expected in (3, 6, 7):
            self.lib.bridge_fill(self.state, 0, submit)
            assert len(self.ids) == expected
        for can_id in self.ids:
            self.bus.send(CanFrame(can_id, bytes(8)))
            rx = self.bus.recv()
            assert rx is not None
            if can_id & 255 != self.missing:
                replies.append(rx)
        assert self.lib.bridge_reply(self.state, 1, 0x8fe, bytes(8), self.out) == 0
        for i, rx in enumerate(reversed(replies)):
            action = self.lib.bridge_reply(self.state, 2, rx.arbitration_id, rx.data, self.out)
            if i == 0:
                assert self.lib.bridge_reply(self.state, 2, rx.arbitration_id, bytes(8), self.out) == 0
        if self.missing:
            assert action == self.lib.bridge_poll(self.state, 39) == 0
            action = self.lib.bridge_poll(self.state, 40)
        assert action == 4
        assert self.lib.bridge_poll(self.state, 41) == 0
        out = ct.string_at(self.lib.scan_data(self.state), 63)
        self.buf.extend(out[:-1] + bytes([out[-1] ^ 1]) + out)
        return len(data)


@pytest.mark.parametrize("missing", [0, 4])
def test_batch_reordered_and_partial(kernel: ct.CDLL, missing: int) -> None:
    link = BatchLink(kernel)
    link.missing = missing
    assert probe(link, batch=True) == {
        i: None if i == missing else link.bus.motors[i].uuid.hex().upper() for i in range(1, 8)
    }
    assert link.ids == [encode_get_device_id_frame(DEFAULT_HOST_ID, i).arbitration_id
                        for i in range(1, 8)]


def test_batch_before_handshake(kernel: ct.CDLL) -> None:
    link = Link(kernel)
    with pytest.raises(TimeoutError):
        scan_batch(link, 1, timeout_s=0.001)
    assert not link.ids


def test_batch_deadline_wrap_and_reset(kernel: ct.CDLL) -> None:
    link = Link(kernel)
    link.now_ms = 0xfffffff0
    link.write(packet(HELLO, 7, 0) + packet(SCAN, 8, 0))
    assert kernel.bridge_poll(link.state, 23) == 0
    assert kernel.bridge_poll(link.state, 24) == 4
    assert ct.string_at(kernel.scan_data(link.state), 63)[4] == 0
    link.write(packet(SCAN, 9, 0))
    kernel.bridge_reset(link.state)
    assert kernel.bridge_poll(link.state, 24) == 0


def test_complete_frame_crc_and_fragment_resync(kernel: ct.CDLL) -> None:
    link = Link(kernel)
    ext = ct.c_uint32()

    def feed(data: bytes) -> int:
        return kernel.bridge_feed(link.state, data, len(data), 0, ct.byref(ext), link.out)

    for seq in range(65536):
        assert feed(packet(HELLO, seq, 0)) == 2
        assert link.out.raw == packet(HELLO | 0x80, seq, 0)
    msg = packet(QUERY, 0, 7)
    for bit in range(160):
        damaged = bytearray(msg)
        damaged[bit // 8] ^= 1 << (bit % 8)
        assert feed(bytes(damaged)) == 0
    assert feed(msg[:7]) == 0
    assert feed(msg[7:]) == 1
    assert ext.value == encode_get_device_id_frame(DEFAULT_HOST_ID, 7).arbitration_id


def test_irq_hello_exact_wire_and_rejections(kernel: ct.CDLL) -> None:
    out = ct.create_string_buffer(SIZE)
    for seq in range(65536):
        msg = packet(HELLO, seq, 0)
        assert kernel.bridge_hello(msg, SIZE, out) == 1
        assert out.raw == packet(HELLO | 0x80, seq, 0)
    for n in range(SIZE):
        assert not kernel.bridge_hello(msg, n, out)
    for bit in range(8 * SIZE):
        damaged = bytearray(msg)
        damaged[bit // 8] ^= 1 << (bit % 8)
        assert not kernel.bridge_hello(bytes(damaged), SIZE, out)
    for invalid in (packet(QUERY, 1, 1), packet(SCAN, 1, 0), packet(HELLO, 1, 1),
                    packet(HELLO, 1, 0, b"x" * 8)):
        assert not kernel.bridge_hello(invalid, SIZE, out)

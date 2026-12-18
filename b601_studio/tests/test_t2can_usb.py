# Host checks for the ESP32 USB-only HELLO parser.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from b601_studio.backend.bus.dji_c_bridge import HELLO, QUERY, packet


def test_t2can_hello_stream(tmp_path: Path) -> None:
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("host C compiler unavailable")
    src = Path(__file__).resolve().parents[1] / "firmware/t2can/src"
    source = tmp_path / "parser.c"
    source.write_text(r"""
#include <stdio.h>
#include "hello.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main(void) {
#ifdef _WIN32
    _setmode(0, _O_BINARY);
    _setmode(1, _O_BINARY);
#endif
    hello_parser_t parser={0};
    uint8_t d[8];
    for (unsigned n=5; n<=8; n+=3) {
        if (fread(d,1,n,stdin)!=n || short_reply(d,n)) return 1;
        for (unsigned i=0;i<65536;i++) {
            if (fread(d,1,n,stdin)!=n || !short_reply(d,n)) return 2;
            fwrite(d,1,n,stdout);
        }
    }
    int c;
    while ((c=getchar())!=EOF)
        if (hello_push(&parser,c)) fwrite(parser.data,1,HELLO_SIZE,stdout);
    return 0;
}
""", encoding="ascii")
    exe = tmp_path / "parser.exe"
    subprocess.run([cc, "-O2", "-Wall", "-Werror", "-I", str(src), str(source), "-o", str(exe)], check=True)
    msg = packet(HELLO, 1, 0)
    noise = b"BBC" + packet(QUERY, 2, 1) + msg[:-1] + bytes([msg[-1] ^ 1]) + msg[:8]
    stream = b"".join(packet(HELLO, seq, 0) for seq in range(65536))
    expected = b"".join(packet(HELLO | 0x80, seq, 0) for seq in range(65536))
    import binascii

    def compact(prefix: bytes, seq: int) -> bytes:
        body = prefix + seq.to_bytes(2, "little")
        return body + binascii.crc_hqx(body, 0xffff).to_bytes(2, "little")

    inputs = bytearray()
    outputs = bytearray()
    for prefix in (b"1", b"BC\x02\x01"):
        bad = compact(prefix, 0)
        inputs.extend(bad[:-1] + bytes([bad[-1] ^ 1]))
        reply = prefix[:-1] + bytes([prefix[-1] | 0x80])
        for seq in range(65536):
            inputs.extend(compact(prefix, seq))
            outputs.extend(compact(reply, seq))
    result = subprocess.run([str(exe)], input=bytes(inputs) + noise + stream, capture_output=True, check=True)
    assert result.stdout == bytes(outputs) + expected

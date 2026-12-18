# Verify bounded D415 pipeline and frame acknowledgements without camera access.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import time
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

pytest.importorskip("pyrealsense2")
from b601_studio.backend import d415

ORIGIN = {"origin": "http://127.0.0.1:8618"}


def test_stream_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    def packet(stride: int, after: int, ack_ms: float | None, compact: bool, tracks: d415.SceneTracks) -> tuple[int, float, bytes]:
        assert stride == 2 and not compact
        key = after + 1
        return key, time.monotonic(), str(key).encode()

    monkeypatch.setattr(d415, "scene_packet", packet)
    with TestClient(d415.app).websocket_connect("/stream", headers=ORIGIN) as ws:
        assert ws.receive_bytes() == b"1"
        ws.send_text("1")
        assert ws.receive_bytes() == b"2"
        ws.send_text("1")
        with pytest.raises(WebSocketDisconnect) as err:
            ws.receive_bytes()
        assert err.value.code == 1008


def test_invalid_stream() -> None:
    for query, headers in [("?stride=3", ORIGIN), ("", {})]:
        with pytest.raises(WebSocketDisconnect):
            with TestClient(d415.app).websocket_connect("/stream"+query, headers=headers):
                pytest.fail("invalid stream accepted")

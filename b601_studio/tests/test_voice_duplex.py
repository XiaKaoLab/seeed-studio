"""Comprehensive tests for Full-Duplex Multimodal Voice Engine (/ws/voice, VAD, Barge-In, Live/Realtime)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from b601_studio.backend.controller import B601Controller
from b601_studio.backend.voice_duplex import (
    FRAME_SAMPLES,
    SAMPLE_RATE_IN,
    GeminiLiveSession,
    LocalFullDuplexSession,
    OpenAIRealtimeSession,
    StreamingVAD,
    VoiceConfig,
)


def _tone_pcm16(duration_s: float, amp: float = 0.25, freq_hz: float = 340.0) -> bytes:
    n = int(SAMPLE_RATE_IN * duration_s)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE_IN)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    return (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def _silence_pcm16(duration_s: float) -> bytes:
    return bytes(int(SAMPLE_RATE_IN * duration_s) * 2)


def test_streaming_vad_onset_endpoint_and_silence() -> None:
    vad = StreamingVAD(VoiceConfig(vad_start_frames=2, vad_end_frames=5))
    chunk_bytes = FRAME_SAMPLES * 2

    # 1. Pure silence never triggers speech
    sil = _silence_pcm16(0.20)
    events_sil = [vad.feed_pcm16(sil[i : i + chunk_bytes])["event"] for i in range(0, len(sil), chunk_bytes)]
    assert "speech_start" not in events_sil
    assert "speech_end" not in events_sil

    # 2. Speech burst followed by silence produces speech_start -> speech_end with audio payload
    stream = _tone_pcm16(0.20, amp=0.30) + _silence_pcm16(0.20)
    events = [vad.feed_pcm16(stream[i : i + chunk_bytes]) for i in range(0, len(stream), chunk_bytes)]
    names = [e["event"] for e in events]
    assert "speech_start" in names
    assert "speech_end" in names
    end_ev = next(e for e in events if e["event"] == "speech_end")
    assert len(end_ev["audio_pcm16"]) > 0
    assert end_ev["duration_ms"] >= 180.0


def test_true_full_duplex_barge_in_cancels_active_tts(tmp_path: Path) -> None:
    async def _run() -> None:
        events: list[dict[str, Any]] = []
        tts_chunks_sent = 0
        tts_started = asyncio.Event()

        async def emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        async def slow_tts(text: str, emit_pcm: Any) -> None:
            nonlocal tts_chunks_sent
            chunk = _tone_pcm16(0.04, amp=0.1)
            for _ in range(25):  # 1.0 s long speech
                await emit_pcm(chunk)
                tts_chunks_sent += 1
                if tts_chunks_sent >= 2:
                    tts_started.set()
                await asyncio.sleep(0.04)

        ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
        try:
            sess = LocalFullDuplexSession(
                ctrl,
                emit,
                llm_spec="rule",
                cfg=VoiceConfig(vad_start_frames=2, vad_end_frames=4, dry_run=True),
                asr_fn=lambda pcm, sr: "打开夹爪",
                tts_fn=slow_tts,
            )
            await sess.start()
            # Trigger assistant speaking on Turn 1
            await sess.push_text("回待机")
            await asyncio.wait_for(tts_started.wait(), timeout=2.0)
            assert sess.state == "SPEAKING"

            # User speaks OVER the assistant -> full-duplex barge-in!
            barge_audio = _tone_pcm16(0.08, amp=0.35)
            step = FRAME_SAMPLES * 2
            for i in range(0, len(barge_audio), step):
                await sess.push_audio(barge_audio[i : i + step])

            # Assistant TTS must be interrupted immediately (well before 25 chunks)
            assert sess.barge_in_count >= 1
            assert tts_chunks_sent < 10
            assert any(e["type"] == "barge_in" for e in events)
            assert any(e["type"] == "audio_clear" for e in events)
            await sess.stop()
        finally:
            ctrl.stop()

    asyncio.run(_run())


def test_voice_estop_fast_path_and_multimodal_vision_input(tmp_path: Path) -> None:
    async def _run() -> None:
        seen_images: list[str | None] = []
        events: list[dict[str, Any]] = []

        def mock_vlm(system: str, user: str, *, image_b64: str | None = None) -> dict[str, Any]:
            seen_images.append(image_b64)
            return {"thought": "看到目标，张开夹爪准备抓取", "skill": "gripper", "args": {"value": 0.0}}

        ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
        try:
            sess = LocalFullDuplexSession(
                ctrl,
                lambda ev: asyncio.sleep(0, result=events.append(ev)),
                llm_spec=mock_vlm,
                cfg=VoiceConfig(dry_run=False),
            )
            await sess.start()
            await sess.push_video_jpeg("FAKE_JPEG_FRAME_BASE64")
            await sess.push_text("看图准备抓取")
            await asyncio.sleep(0.15)
            assert seen_images == ["FAKE_JPEG_FRAME_BASE64"]
            assert any(e.get("type") == "plan" and e.get("vision") is True for e in events)

            # Voice E-STOP fast-path preempts everything and trips SafetyGuard immediately
            await sess.push_text("急停")
            assert ctrl.estop_active
            assert any(e.get("type") == "tool_result" and e.get("skill") == "estop" and e.get("fast_path") for e in events)
            await sess.stop()
        finally:
            ctrl.stop()

    asyncio.run(_run())


def test_gemini_live_and_openai_realtime_native_ws_protocols(tmp_path: Path) -> None:
    websockets = pytest.importorskip("websockets")

    async def _run() -> None:
        ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
        try:
            # 1. Mock Gemini Live BidiGenerateContent server
            gem_rx: list[dict[str, Any]] = []
            gem_tool_resp_ev = asyncio.Event()

            async def gem_handler(ws: Any) -> None:
                async for raw in ws:
                    msg = json.loads(raw)
                    gem_rx.append(msg)
                    if "setup" in msg:
                        await ws.send(json.dumps({"setupComplete": {}}))
                    elif "realtimeInput" in msg and len(gem_rx) == 2:
                        await ws.send(json.dumps({
                            "serverContent": {
                                "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(b"\x00\x01" * 16).decode()}}]},
                                "interrupted": True,
                            }
                        }))
                        await ws.send(json.dumps({
                            "toolCall": {
                                "functionCalls": [{"id": "c1", "name": "robot_skill", "args": {"skill": "gripper", "args_json": "{\"value\": 0.25}"}}]
                            }
                        }))
                    elif "toolResponse" in msg:
                        gem_tool_resp_ev.set()

            gem_events: list[dict[str, Any]] = []
            async with websockets.serve(gem_handler, "127.0.0.1", 0) as srv:
                port = srv.sockets[0].getsockname()[1]
                gs = GeminiLiveSession(
                    ctrl,
                    lambda ev: asyncio.sleep(0, result=gem_events.append(ev)),
                    model="gemini-2.5-flash-native-audio",
                    cfg=VoiceConfig(base_url=f"ws://127.0.0.1:{port}"),
                )
                await gs.start()
                await gs.push_audio(_tone_pcm16(0.02))
                await gs.push_video_jpeg("JPG_B64")
                await asyncio.wait_for(gem_tool_resp_ev.wait(), timeout=2.0)
                await gs.stop()

            assert any(e["type"] == "barge_in" for e in gem_events)
            assert any(e["type"] == "audio_chunk" and e["sample_rate"] == 24000 for e in gem_events)
            assert any(e["type"] == "tool_result" and e["skill"] == "gripper" and e["executed"] for e in gem_events)

            # 2. Mock OpenAI / Qwen-Omni Realtime server
            oai_tool_ev = asyncio.Event()

            async def oai_handler(ws: Any) -> None:
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg.get("type") == "input_audio_buffer.append":
                        await ws.send(json.dumps({"type": "input_audio_buffer.speech_started"}))
                        await ws.send(json.dumps({"type": "response.audio.delta", "delta": base64.b64encode(b"\x00\x02" * 16).decode()}))
                        # Regression: unrelated event with a "text" field must NOT emit assistant transcript
                        await ws.send(json.dumps({"type": "error", "text": "IGNORE_ME"}))
                        await ws.send(json.dumps({"type": "response.audio_transcript.done", "transcript": "已调整夹爪"}))
                        await ws.send(json.dumps({
                            "type": "response.function_call_arguments.done",
                            "call_id": "call_1",
                            "arguments": json.dumps({"skill": "gripper", "args": {"value": 0.5}}),
                        }))
                    elif msg.get("type") == "conversation.item.create" and msg.get("item", {}).get("type") == "function_call_output":
                        oai_tool_ev.set()

            oai_events: list[dict[str, Any]] = []
            async with websockets.serve(oai_handler, "127.0.0.1", 0) as srv:
                port = srv.sockets[0].getsockname()[1]
                osess = OpenAIRealtimeSession(
                    ctrl,
                    lambda ev: asyncio.sleep(0, result=oai_events.append(ev)),
                    model="gpt-4o-realtime-preview",
                    cfg=VoiceConfig(base_url=f"ws://127.0.0.1:{port}"),
                )
                await osess.start()
                await osess.push_audio(_tone_pcm16(0.02))
                await asyncio.wait_for(oai_tool_ev.wait(), timeout=2.0)
                await osess.stop()

            assert any(e["type"] == "barge_in" for e in oai_events)
            assert any(e["type"] == "audio_chunk" for e in oai_events)
            assert any(e["type"] == "tool_result" and e["skill"] == "gripper" and e["executed"] for e in oai_events)
            transcripts = [e["text"] for e in oai_events if e["type"] == "transcript"]
            assert transcripts == ["已调整夹爪"]
        finally:
            ctrl.stop()

    asyncio.run(_run())


def test_fastapi_ws_voice_full_duplex_endpoint() -> None:
    from fastapi.testclient import TestClient
    from b601_studio.backend.server import app

    client = TestClient(app)
    r = client.get("/api/voice/status")
    assert r.status_code == 200
    assert r.json()["ws_path"] == "/ws/voice"

    with client.websocket_connect("/ws/voice?spec=local:rule&dry_run=true") as ws:
        ev0 = ws.receive_json()
        # First event may be state LISTENING followed by ready
        seen = [ev0]
        while not any(e.get("type") == "ready" for e in seen):
            seen.append(ws.receive_json())
        ready = next(e for e in seen if e.get("type") == "ready")
        assert ready["backend"] == "local_duplex"

        ws.send_bytes(_silence_pcm16(0.04))
        ws.send_json({"type": "video", "jpeg_b64": "AAAA"})
        ws.send_json({"type": "text", "text": "用 diffusion 策略把方块抓过去"})

        got_plan = False
        got_audio = False
        for _ in range(40):
            ev = ws.receive_json()
            if ev.get("type") == "plan" and ev["step"]["skill"] == "run_policy":
                got_plan = True
            if ev.get("type") == "audio_chunk":
                got_audio = True
            if ev.get("type") == "turn_complete":
                break
        assert got_plan and got_audio


def test_openai_stream_tts_chunks_and_alignment() -> None:
    import httpx
    from b601_studio.backend.voice_duplex import openai_stream_tts

    # Odd total byte count (2501 bytes) ensures trailing partial sample byte is safely dropped
    raw_audio = bytes(range(256)) * 9 + bytes(range(197))
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://192.168.5.213:18080/v1/audio/speech"
        seen_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=raw_audio, headers={"content-type": "audio/pcm"})

    async def _run() -> list[bytes]:
        chunks: list[bytes] = []

        async def emit_pcm(chunk: bytes) -> None:
            chunks.append(chunk)

        await openai_stream_tts(
            "你好，B601 已就绪。",
            emit_pcm,
            base_url="http://192.168.5.213:18080/v1",
            model="kokoro-zh",
            voice="zf_xiaoxiao",
            chunk_bytes=1024,
            transport=httpx.MockTransport(handler),
        )
        return chunks

    chunks = asyncio.run(_run())
    assert seen_body["model"] == "kokoro-zh"
    assert seen_body["voice"] == "zf_xiaoxiao"
    assert seen_body["response_format"] == "pcm"
    assert all(len(c) % 2 == 0 for c in chunks)
    assert b"".join(chunks) == raw_audio[:-1]

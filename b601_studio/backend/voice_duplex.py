"""Full-Duplex Multimodal Voice Engine & Harness for B601-RS Studio.

Supports simultaneous bidirectional audio + video + robot-control streaming with <30 ms barge-in:
  - `local:<llm_spec>`          Local/hybrid full-duplex pipeline (20 ms adaptive VAD + instant
                                barge-in + pluggable ASR + EmbodiedLLMHarness + cancellable TTS)
  - `gemini_live:<model>`       Native Google Gemini Multimodal Live API WebSocket
  - `openai_realtime:<model>`   Native OpenAI / Qwen-Omni / vLLM Realtime API WebSocket
  - Custom full-duplex models   via `register_voice_backend(scheme, factory)` (Moshi, MiniCPM-o, etc.)

All tool/skill calls execute strictly through `_validate_plan` + `_dispatch_skill` from
`llm_harness.py`, preserving SafetyGuard, Z-Fence, workspace bounds, and instant voice E-STOP.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import json
import math
import os
import struct
import time
from typing import Any, Awaitable, Callable

import numpy as np

from .llm_harness import (
    ALLOWED_SKILLS,
    EmbodiedLLMHarness,
    LLMConfig,
    _dispatch_skill,
    _snapshot_state,
    _validate_plan,
)

SAMPLE_RATE_IN = 16000
SAMPLE_RATE_OUT = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE_IN * FRAME_MS // 1000  # 320 samples = 640 bytes PCM16LE

_VOICE_BACKENDS: dict[str, Callable[..., "FullDuplexSession"]] = {}
_ESTOP_KEYWORDS = ("急停", "紧急停止", "停下", "别动", "马上停", "estop", "e-stop", "emergency stop")


def register_voice_backend(scheme: str, factory: Callable[..., "FullDuplexSession"]) -> None:
    """Register a custom `<scheme>:<model>` full-duplex voice backend."""
    _VOICE_BACKENDS[scheme.strip().lower().rstrip(":")] = factory


@dataclass
class VoiceConfig:
    sample_rate_in: int = SAMPLE_RATE_IN
    sample_rate_out: int = SAMPLE_RATE_OUT
    vad_energy_ratio: float = 2.8       # Speech RMS above adaptive noise floor
    vad_min_rms: float = 0.015          # Minimum absolute RMS (PCM16 normalized -1..1)
    vad_start_frames: int = 2           # 40 ms speech onset confirmation (fast barge-in!)
    vad_end_frames: int = 18            # 360 ms silence -> end of utterance
    max_utterance_s: float = 12.0
    dry_run: bool = False
    api_key: str | None = None
    base_url: str | None = None
    voice_name: str = "Aoede"
    asr_url: str | None = None
    asr_model: str = "whisper-1"
    tts_url: str | None = None
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"
    tts_sample_rate: int = 24000


# ── Real-Time 20 ms Streaming VAD (Zero Heavy Dependencies) ──────────────────


class StreamingVAD:
    """Adaptive RMS + zero-crossing rate streaming VAD for 20 ms PCM16 frames."""

    def __init__(self, cfg: VoiceConfig | None = None) -> None:
        self.cfg = cfg or VoiceConfig()
        self.noise_floor: float = 0.004
        self.in_speech: bool = False
        self._speech_streak: int = 0
        self._silence_streak: int = 0
        self._buf = bytearray()

    def reset(self) -> None:
        self.in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._buf.clear()

    def feed_pcm16(self, pcm_bytes: bytes) -> dict[str, Any]:
        """Process one PCM16LE chunk (~20 ms). Returns onset, speech_active, and completed utterance."""
        if not pcm_bytes:
            return {"event": "idle", "rms": 0.0, "in_speech": self.in_speech}
        n = len(pcm_bytes) // 2
        if n == 0:
            return {"event": "idle", "rms": 0.0, "in_speech": self.in_speech}
        samples = np.frombuffer(pcm_bytes[: n * 2], dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        # Zero-crossing rate helps separate speech from DC/low-freq motor hum
        zcr = float(np.mean(samples[:-1] * samples[1:] < 0.0)) if n > 1 else 0.0
        thresh = max(self.cfg.vad_min_rms, self.noise_floor * self.cfg.vad_energy_ratio)
        voiced = rms >= thresh and zcr <= 0.45

        if not self.in_speech:
            if voiced:
                self._speech_streak += 1
                self._buf.extend(pcm_bytes[: n * 2])
                if self._speech_streak >= self.cfg.vad_start_frames:
                    self.in_speech = True
                    self._silence_streak = 0
                    return {"event": "speech_start", "rms": round(rms, 4), "in_speech": True}
                return {"event": "candidate", "rms": round(rms, 4), "in_speech": False}
            # Slowly adapt noise floor on non-speech frames
            self.noise_floor = 0.96 * self.noise_floor + 0.04 * min(rms, 0.03)
            self._speech_streak = 0
            self._buf.clear()
            return {"event": "silence", "rms": round(rms, 4), "in_speech": False}

        # Currently inside an active speech utterance
        self._buf.extend(pcm_bytes[: n * 2])
        max_bytes = int(self.cfg.max_utterance_s * self.cfg.sample_rate_in * 2)
        if voiced:
            self._silence_streak = 0
        else:
            self._silence_streak += 1

        if self._silence_streak >= self.cfg.vad_end_frames or len(self._buf) >= max_bytes:
            utterance = bytes(self._buf)
            self.reset()
            return {
                "event": "speech_end",
                "rms": round(rms, 4),
                "in_speech": False,
                "audio_pcm16": utterance,
                "duration_ms": round(len(utterance) / (2 * self.cfg.sample_rate_in) * 1000.0, 1),
            }
        return {"event": "speech", "rms": round(rms, 4), "in_speech": True}


# ── Pluggable ASR & Streaming Cancellable TTS Helpers ────────────────────────


def _pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = SAMPLE_RATE_IN) -> bytes:
    num_channels = 1
    bits = 16
    byte_rate = sample_rate * num_channels * bits // 8
    block_align = num_channels * bits // 8
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm16),
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
        b"data",
        len(pcm16),
    )
    return header + pcm16


def _synthesize_confirmation_tone(text: str, sample_rate: int = SAMPLE_RATE_OUT) -> bytes:
    """Zero-dependency smooth harmonic speech-cadence PCM16 fallback when no neural TTS is configured."""
    dur_s = min(1.8, max(0.28, len(text) * 0.045))
    n = int(sample_rate * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    # Pleasant soft dual-formant chime modulated by text length (distinct from silence, immediately cancellable)
    env = np.minimum(1.0, t / 0.025) * np.minimum(1.0, (dur_s - t) / 0.04)
    mod = 0.65 + 0.35 * np.sin(2.0 * math.pi * 6.0 * t)
    sig = 0.16 * env * mod * (
        0.65 * np.sin(2.0 * math.pi * 440.0 * t) + 0.35 * np.sin(2.0 * math.pi * 660.0 * t)
    )
    return (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


async def default_stream_tts(
    text: str,
    emit_pcm: Callable[[bytes], Awaitable[None]],
    *,
    sample_rate: int = SAMPLE_RATE_OUT,
    chunk_ms: int = 40,
) -> None:
    """Stream PCM16 audio chunks with cooperative cancellation points for <30 ms barge-in."""
    pcm = _synthesize_confirmation_tone(text, sample_rate=sample_rate)
    chunk_bytes = (sample_rate * chunk_ms // 1000) * 2
    for offset in range(0, len(pcm), chunk_bytes):
        await emit_pcm(pcm[offset : offset + chunk_bytes])
        await asyncio.sleep(chunk_ms / 1000.0)


async def openai_stream_tts(
    text: str,
    emit_pcm: Callable[[bytes], Awaitable[None]],
    *,
    base_url: str,
    model: str = "tts-1",
    voice: str = "alloy",
    api_key: str | None = None,
    chunk_bytes: int = 1920,
    transport: Any | None = None,
) -> None:
    """Stream raw PCM16LE from any OpenAI-compatible `/audio/speech` server with instant cancellation."""
    import httpx

    url = base_url.rstrip("/")
    if not url.endswith("/audio/speech"):
        url = f"{url}/audio/speech"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {
        "model": model,
        "voice": voice,
        "input": text,
        "response_format": "pcm",
    }
    pending = bytearray()
    client_kwargs: dict[str, Any] = {"trust_env": False, "timeout": httpx.Timeout(20.0, connect=4.0)}
    if transport is not None:
        client_kwargs["transport"] = transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for raw in resp.aiter_bytes():
                if not raw:
                    continue
                pending.extend(raw)
                # Ensure sample-aligned even-length PCM16 frames
                while len(pending) >= chunk_bytes:
                    await emit_pcm(bytes(pending[:chunk_bytes]))
                    del pending[:chunk_bytes]
            if len(pending) >= 2:
                even = len(pending) & ~1
                await emit_pcm(bytes(pending[:even]))


def _is_voice_estop(text: str) -> bool:
    low = text.strip().lower()
    return any(k in low for k in _ESTOP_KEYWORDS)


# ── Base Full-Duplex Session Protocol ────────────────────────────────────────


EmitFn = Callable[[dict[str, Any]], Awaitable[None]]


class FullDuplexSession:
    """Abstract full-duplex session receiving concurrent audio, video, and text events."""

    backend: str = "base"

    def __init__(self, controller: Any, emit: EmitFn, cfg: VoiceConfig | None = None) -> None:
        self.controller = controller
        self.emit = emit
        self.cfg = cfg or VoiceConfig()
        self.state: str = "IDLE"
        self.latest_image_b64: str | None = None
        self.latest_image_ts: float = 0.0
        self.barge_in_count: int = 0
        self.turns_completed: int = 0

    async def start(self) -> None:
        await self._set_state("LISTENING")

    async def stop(self) -> None:
        await self._set_state("IDLE")

    async def push_audio(self, pcm16: bytes) -> None:
        raise NotImplementedError

    async def push_video_jpeg(self, jpeg_b64: str) -> None:
        self.latest_image_b64 = jpeg_b64
        self.latest_image_ts = time.time()

    async def push_text(self, text: str) -> None:
        raise NotImplementedError

    async def trigger_barge_in(self, reason: str = "user_speech") -> None:
        self.barge_in_count += 1
        await self.emit({"type": "barge_in", "reason": reason, "ts": time.time()})
        await self.emit({"type": "audio_clear"})

    async def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            await self.emit({"type": "state", "state": state, "ts": time.time()})

    async def _execute_safe_tool(self, skill: str, args: dict[str, Any]) -> dict[str, Any]:
        state = _snapshot_state(self.controller)
        validated_skill, validated_args = _validate_plan({"skill": skill, "args": args}, state)
        if self.cfg.dry_run or validated_skill in ("done", "ask_user"):
            out = {"skill": validated_skill, "args": validated_args, "executed": False, "dry_run": self.cfg.dry_run}
        else:
            res = await asyncio.to_thread(_dispatch_skill, self.controller, validated_skill, validated_args)
            out = {"skill": validated_skill, "args": validated_args, "executed": True, "result": res}
        await self.emit({"type": "tool_result", **out})
        return out


# ── Backend 1: Local / Hybrid Full-Duplex Pipeline (Works Offline + Any LLM) ─


class LocalFullDuplexSession(FullDuplexSession):
    """True full-duplex streaming session: continuous VAD + instant barge-in + VLM/LLM + streaming TTS."""

    backend = "local_duplex"

    def __init__(
        self,
        controller: Any,
        emit: EmitFn,
        *,
        llm_spec: Any = "rule",
        cfg: VoiceConfig | None = None,
        asr_fn: Callable[[bytes, int], Awaitable[str] | str] | None = None,
        tts_fn: Callable[[str, Callable[[bytes], Awaitable[None]]], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(controller, emit, cfg)
        self.llm_spec = llm_spec
        self.brain = EmbodiedLLMHarness(
            llm_spec,
            config=LLMConfig(api_key=self.cfg.api_key, base_url=self.cfg.base_url),
        )
        self.vad = StreamingVAD(self.cfg)
        self._asr_fn = asr_fn
        self._tts_fn = tts_fn
        self._response_task: asyncio.Task[Any] | None = None
        self._turn_seq: int = 0

    async def stop(self) -> None:
        await self._cancel_active_response(emit_barge_in=False)
        self.vad.reset()
        await super().stop()

    async def _cancel_active_response(self, *, emit_barge_in: bool = True, reason: str = "user_speech") -> bool:
        task = self._response_task
        was_running = task is not None and not task.done()
        if was_running and task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            self._response_task = None
            if emit_barge_in:
                await self.trigger_barge_in(reason=reason)
                await self._set_state("INTERRUPTED")
        return was_running

    async def push_audio(self, pcm16: bytes) -> None:
        res = self.vad.feed_pcm16(pcm16)
        ev = res["event"]
        if ev == "speech_start":
            # Full-duplex barge-in: immediately interrupt active assistant speech/thinking!
            interrupted = await self._cancel_active_response(emit_barge_in=True, reason="vad_barge_in")
            await self.emit({"type": "vad", "event": "speech_start", "rms": res["rms"], "interrupted": interrupted})
            await self._set_state("LISTENING")
        elif ev == "speech_end":
            await self.emit({"type": "vad", "event": "speech_end", "duration_ms": res["duration_ms"]})
            audio = res["audio_pcm16"]
            text = await self._transcribe(audio)
            if text:
                await self.push_text(text)

    async def _transcribe(self, pcm16: bytes) -> str:
        if self._asr_fn is not None:
            out = self._asr_fn(pcm16, self.cfg.sample_rate_in)
            return str(await out if asyncio.iscoroutine(out) else out).strip()
        # Optional OpenAI-compatible /audio/transcriptions (supports self-hosted LAN servers)
        asr_base = self.cfg.asr_url or self.cfg.base_url
        api_key = self.cfg.api_key or os.environ.get("OPENAI_API_KEY")
        if api_key or asr_base:
            try:
                import httpx

                base = (asr_base or "https://api.openai.com/v1").rstrip("/")
                if base.endswith("/audio/transcriptions"):
                    url = base
                else:
                    url = f"{base}/audio/transcriptions"
                wav = _pcm16_to_wav_bytes(pcm16, self.cfg.sample_rate_in)
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(10.0, connect=4.0)) as client:
                    r = await client.post(
                        url,
                        headers=headers,
                        data={"model": self.cfg.asr_model or "whisper-1"},
                        files={"file": ("utterance.wav", wav, "audio/wav")},
                    )
                    if r.status_code == 200:
                        return str(r.json().get("text", "")).strip()
            except Exception as exc:
                await self.emit({"type": "warning", "detail": f"ASR 不可用: {exc}"})
        return ""

    async def push_text(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        await self.emit({"type": "transcript", "role": "user", "text": cleaned, "ts": time.time()})

        # Hard safety fast-path: voice E-STOP preempts EVERYTHING immediately!
        if _is_voice_estop(cleaned):
            await self._cancel_active_response(emit_barge_in=True, reason="voice_estop")
            if not self.cfg.dry_run:
                self.controller.emergency_stop(reason=f"语音全双工急停: {cleaned}")
            await self.emit({"type": "tool_result", "skill": "estop", "executed": not self.cfg.dry_run, "fast_path": True})
            await self.emit({"type": "transcript", "role": "assistant", "text": "已立即执行全臂急停。"})
            await self._set_state("LISTENING")
            return

        # Cancel any prior response before launching new turn (true barge-in on text/browser-ASR too)
        await self._cancel_active_response(emit_barge_in=True, reason="new_utterance")
        self._turn_seq += 1
        seq = self._turn_seq
        self._response_task = asyncio.create_task(self._run_turn(seq, cleaned))

    async def _run_turn(self, seq: int, text: str) -> None:
        try:
            await self._set_state("THINKING")
            img = self.latest_image_b64 if (time.time() - self.latest_image_ts) < 15.0 else None
            plan_res = await asyncio.to_thread(
                self.brain.run,
                text,
                self.controller,
                image_b64=img,
                dry_run=self.cfg.dry_run,
                max_steps=1,
                fast_path=True,
            )
            step = plan_res["steps"][-1] if plan_res.get("steps") else {}
            skill = step.get("skill", "done")
            thought = step.get("thought") or step.get("args", {}).get("message") or f"已执行 {skill}"
            await self.emit({"type": "plan", "turn": seq, "model": plan_res["model"], "step": step, "vision": img is not None})

            reply_text = str(thought)
            await self.emit({"type": "transcript", "role": "assistant", "text": reply_text, "turn": seq})
            await self._set_state("SPEAKING")

            out_rate = self.cfg.tts_sample_rate if (self._tts_fn is None and self.cfg.tts_url) else self.cfg.sample_rate_out

            async def _emit_chunk(chunk: bytes) -> None:
                await self.emit({
                    "type": "audio_chunk",
                    "turn": seq,
                    "sample_rate": out_rate,
                    "pcm16_b64": base64.b64encode(chunk).decode("ascii"),
                })

            if self._tts_fn is not None:
                await self._tts_fn(reply_text, _emit_chunk)
            elif self.cfg.tts_url:
                try:
                    await openai_stream_tts(
                        reply_text,
                        _emit_chunk,
                        base_url=self.cfg.tts_url,
                        model=self.cfg.tts_model,
                        voice=self.cfg.tts_voice,
                        api_key=self.cfg.api_key or os.environ.get("OPENAI_API_KEY"),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self.emit({"type": "warning", "detail": f"TTS 不可用，已回退提示音: {exc}"})
                    out_rate = self.cfg.sample_rate_out
                    await default_stream_tts(reply_text, _emit_chunk, sample_rate=self.cfg.sample_rate_out)
            else:
                await default_stream_tts(reply_text, _emit_chunk, sample_rate=self.cfg.sample_rate_out)
            self.turns_completed += 1
            await self.emit({"type": "turn_complete", "turn": seq})
            await self._set_state("LISTENING")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.emit({"type": "error", "detail": str(exc), "turn": seq})
            await self._set_state("LISTENING")


# ── Backend 2: Native Google Gemini Multimodal Live WebSocket ────────────────


def _gemini_tool_declarations() -> list[dict[str, Any]]:
    return [{
        "functionDeclarations": [
            {
                "name": "robot_skill",
                "description": (
                    "Execute one safe B601-RS robot arm skill. Allowed skills: "
                    + ", ".join(ALLOWED_SKILLS.keys())
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "skill": {"type": "STRING", "enum": list(ALLOWED_SKILLS.keys())},
                        "args_json": {"type": "STRING", "description": "JSON object of skill arguments"},
                    },
                    "required": ["skill"],
                },
            }
        ]
    }]


class GeminiLiveSession(FullDuplexSession):
    """Native bidirectional WebSocket client for Google Gemini Multimodal Live API."""

    backend = "gemini_live"

    def __init__(self, controller: Any, emit: EmitFn, *, model: str, cfg: VoiceConfig | None = None) -> None:
        super().__init__(controller, emit, cfg)
        self.model = model
        self._ws: Any | None = None
        self._rx_task: asyncio.Task[Any] | None = None

    def _ws_url(self) -> str:
        if self.cfg.base_url:
            return self.cfg.base_url
        key = self.cfg.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("gemini_live 需要 GEMINI_API_KEY（或在 base_url 指向代理地址）")
        return (
            "wss://generativelanguage.googleapis.com/ws/"
            f"google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={key}"
        )

    async def start(self) -> None:
        import websockets

        self._ws = await websockets.connect(self._ws_url(), max_size=8 * 1024 * 1024)
        setup = {
            "setup": {
                "model": self.model if self.model.startswith("models/") else f"models/{self.model}",
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.cfg.voice_name}}},
                },
                "systemInstruction": {
                    "parts": [{
                        "text": (
                            "You are the real-time full-duplex multimodal voice brain of a Seeed Studio B601-RS 7-DOF arm. "
                            "Reply concisely in the user's language and call robot_skill for robot actions."
                        )
                    }]
                },
                "tools": _gemini_tool_declarations(),
            }
        }
        await self._ws.send(json.dumps(setup))
        self._rx_task = asyncio.create_task(self._recv_loop())
        await super().start()

    async def stop(self) -> None:
        if self._rx_task is not None:
            self._rx_task.cancel()
            try:
                await self._rx_task
            except asyncio.CancelledError:
                pass
            self._rx_task = None
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        await super().stop()

    async def push_audio(self, pcm16: bytes) -> None:
        if self._ws is None or not pcm16:
            return
        msg = {
            "realtimeInput": {
                "mediaChunks": [{
                    "mimeType": f"audio/pcm;rate={self.cfg.sample_rate_in}",
                    "data": base64.b64encode(pcm16).decode("ascii"),
                }]
            }
        }
        await self._ws.send(json.dumps(msg))

    async def push_video_jpeg(self, jpeg_b64: str) -> None:
        await super().push_video_jpeg(jpeg_b64)
        if self._ws is None or not jpeg_b64:
            return
        msg = {"realtimeInput": {"mediaChunks": [{"mimeType": "image/jpeg", "data": jpeg_b64}]}}
        await self._ws.send(json.dumps(msg))

    async def push_text(self, text: str) -> None:
        if _is_voice_estop(text) and not self.cfg.dry_run:
            self.controller.emergency_stop(reason=f"Gemini Live 急停: {text}")
            await self.emit({"type": "tool_result", "skill": "estop", "executed": True, "fast_path": True})
            return
        if self._ws is None:
            return
        msg = {
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": text}]}],
                "turnComplete": True,
            }
        }
        await self._ws.send(json.dumps(msg))

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        async for raw in self._ws:
            data = json.loads(raw)
            sc = data.get("serverContent") or {}
            if sc.get("interrupted"):
                await self.trigger_barge_in(reason="gemini_native_barge_in")
                await self._set_state("LISTENING")
            turn = sc.get("modelTurn") or {}
            for part in turn.get("parts") or []:
                if "text" in part:
                    await self.emit({"type": "transcript", "role": "assistant", "text": part["text"]})
                inline = part.get("inlineData") or {}
                if str(inline.get("mimeType", "")).startswith("audio/pcm") and inline.get("data"):
                    await self._set_state("SPEAKING")
                    await self.emit({"type": "audio_chunk", "sample_rate": 24000, "pcm16_b64": inline["data"]})
            if sc.get("turnComplete"):
                self.turns_completed += 1
                await self.emit({"type": "turn_complete"})
                await self._set_state("LISTENING")

            tc = data.get("toolCall") or {}
            if tc.get("functionCalls"):
                responses = []
                for fc in tc["functionCalls"]:
                    args = fc.get("args") or {}
                    skill = str(args.get("skill", "done"))
                    skill_args = json.loads(args["args_json"]) if isinstance(args.get("args_json"), str) and args["args_json"] else {}
                    try:
                        res = await self._execute_safe_tool(skill, skill_args)
                    except Exception as exc:
                        res = {"error": str(exc)}
                    responses.append({"id": fc.get("id", ""), "name": fc.get("name", "robot_skill"), "response": res})
                await self._ws.send(json.dumps({"toolResponse": {"functionResponses": responses}}))


# ── Backend 3: Native OpenAI / Qwen-Omni Realtime WebSocket ──────────────────


class OpenAIRealtimeSession(FullDuplexSession):
    """Native bidirectional WebSocket client for OpenAI Realtime & compatible (Qwen-Omni/vLLM) servers."""

    backend = "openai_realtime"

    def __init__(self, controller: Any, emit: EmitFn, *, model: str, cfg: VoiceConfig | None = None) -> None:
        super().__init__(controller, emit, cfg)
        self.model = model
        self._ws: Any | None = None
        self._rx_task: asyncio.Task[Any] | None = None

    async def start(self) -> None:
        import websockets

        url = self.cfg.base_url or f"wss://api.openai.com/v1/realtime?model={self.model}"
        key = self.cfg.api_key or os.environ.get("OPENAI_API_KEY")
        headers: dict[str, str] = {"OpenAI-Beta": "realtime=v1"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        elif not self.cfg.base_url:
            raise ValueError("openai_realtime 需要 OPENAI_API_KEY（或在 base_url 指向本地 Realtime 服务）")

        self._ws = await websockets.connect(url, additional_headers=headers, max_size=8 * 1024 * 1024)
        session_cfg = {
            "type": "session.update",
            "session": {
                "modalities": ["audio", "text"],
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": {"type": "server_vad", "interrupt_response": True},
                "tools": [{
                    "type": "function",
                    "name": "robot_skill",
                    "description": "Execute one safe B601-RS robot skill: " + ", ".join(ALLOWED_SKILLS.keys()),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "skill": {"type": "string", "enum": list(ALLOWED_SKILLS.keys())},
                            "args": {"type": "object"},
                        },
                        "required": ["skill"],
                    },
                }],
            },
        }
        await self._ws.send(json.dumps(session_cfg))
        self._rx_task = asyncio.create_task(self._recv_loop())
        await super().start()

    async def stop(self) -> None:
        if self._rx_task is not None:
            self._rx_task.cancel()
            try:
                await self._rx_task
            except asyncio.CancelledError:
                pass
            self._rx_task = None
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        await super().stop()

    async def push_audio(self, pcm16: bytes) -> None:
        if self._ws is None or not pcm16:
            return
        await self._ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm16).decode("ascii"),
        }))

    async def push_text(self, text: str) -> None:
        if _is_voice_estop(text) and not self.cfg.dry_run:
            self.controller.emergency_stop(reason=f"Realtime 急停: {text}")
            await self.emit({"type": "tool_result", "skill": "estop", "executed": True, "fast_path": True})
            return
        if self._ws is None:
            return
        await self._ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
        }))
        await self._ws.send(json.dumps({"type": "response.create"}))

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        async for raw in self._ws:
            ev = json.loads(raw)
            et = ev.get("type", "")
            if et == "input_audio_buffer.speech_started":
                await self.trigger_barge_in(reason="realtime_server_vad")
                await self._set_state("LISTENING")
            elif et == "response.audio.delta" and ev.get("delta"):
                await self._set_state("SPEAKING")
                await self.emit({"type": "audio_chunk", "sample_rate": 24000, "pcm16_b64": ev["delta"]})
            elif et in ("response.audio_transcript.done", "response.text.done") and (ev.get("transcript") or ev.get("text")):
                await self.emit({"type": "transcript", "role": "assistant", "text": ev.get("transcript") or ev.get("text")})
            elif et == "response.function_call_arguments.done":
                args_obj = json.loads(ev.get("arguments") or "{}")
                try:
                    res = await self._execute_safe_tool(str(args_obj.get("skill", "done")), args_obj.get("args") or {})
                except Exception as exc:
                    res = {"error": str(exc)}
                await self._ws.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "function_call_output", "call_id": ev.get("call_id", ""), "output": json.dumps(res, ensure_ascii=False)},
                }))
                await self._ws.send(json.dumps({"type": "response.create"}))
            elif et == "response.done":
                self.turns_completed += 1
                await self.emit({"type": "turn_complete"})
                await self._set_state("LISTENING")


# ── Universal Factory ────────────────────────────────────────────────────────


def create_voice_session(
    spec: str,
    controller: Any,
    emit: EmitFn,
    *,
    cfg: VoiceConfig | None = None,
    asr_fn: Any = None,
    tts_fn: Any = None,
) -> FullDuplexSession:
    """Create ANY full-duplex voice session from a single compact spec string."""
    raw = (spec or "local:rule").strip()
    if ":" in raw:
        scheme, target = raw.split(":", 1)
    else:
        scheme, target = raw, "rule"
    s_low = scheme.lower()
    if s_low in _VOICE_BACKENDS:
        return _VOICE_BACKENDS[s_low](target, controller, emit, cfg=cfg)
    if s_low in ("local", "hybrid"):
        return LocalFullDuplexSession(controller, emit, llm_spec=target or "rule", cfg=cfg, asr_fn=asr_fn, tts_fn=tts_fn)
    if s_low in ("gemini_live", "gemini"):
        return GeminiLiveSession(controller, emit, model=target or "gemini-2.5-flash-native-audio-preview-12-2025", cfg=cfg)
    if s_low in ("openai_realtime", "realtime", "qwen_omni"):
        return OpenAIRealtimeSession(controller, emit, model=target or "gpt-4o-realtime-preview", cfg=cfg)
    raise ValueError(f"未知全双工语音后端: {raw}（可选 local:<llm> / gemini_live:<model> / openai_realtime:<model>）")

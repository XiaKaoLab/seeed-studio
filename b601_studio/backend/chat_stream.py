# Relay public summaries and answers while Harness validates complete commands.
# Created on 2026-12-25, updated 2026-12-25.
import asyncio
import json
import re
import threading
import uuid

import httpx
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .taichu import BASE, MODEL, media_block
from .taichu_control import ControlRequest, run_control


class StreamRequest(ControlRequest):
    jpeg: str | None = Field(default=None, max_length=11200000)
    embodied: bool = False
    guidance: str = Field(default="", max_length=600)


class Guidance(BaseModel):
    text: str = Field(min_length=1, max_length=600)


class Redirect(Exception):
    pass


class Steering:
    def __init__(self, initial=""):
        self.lock = threading.Lock()
        self.notes = [initial] if initial else []
        self.closed = False

    def add(self, text):
        with self.lock:
            if self.closed:
                raise HTTPException(409, "本轮已结束，引导未生效")
            if not text.strip() or sum(map(len, self.notes)) + len(text) > 1200:
                raise HTTPException(400, "引导不能为空，本轮累计最多 1200 字")
            self.notes.append(text.strip())


_streams = {}


def steer_stream(stream_id: str, req: Guidance):
    steering = _streams.get(stream_id)
    if not steering:
        raise HTTPException(409, "本轮已结束，引导未生效")
    steering.add(req.text)
    return {"accepted": True}


def jack_chunks(system, content, control):
    messages = [dict(role="system", content=system), dict(role="user", content=content)]
    payload = dict(model=MODEL, messages=messages, stream=True, max_tokens=256 if control else 512)
    reason = None
    with httpx.stream("POST", BASE + "/chat/completions", json=payload,
                      timeout=httpx.Timeout(120, connect=4), trust_env=False) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                if reason == "stop":
                    return
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError("太初推理失败，请检查输入长度或图像")
            choice = event["choices"][0]
            reason = choice.get("finish_reason") or reason
            if chunk := choice["delta"].get("content"):
                yield chunk
    raise RuntimeError("模型输出中断或超长，请缩短请求")


def public_field(raw, key):
    match = re.search(r'"' + key + r'"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
    if not match:
        return ""
    try:
        return json.loads('"' + match[1] + '"')
    except ValueError:
        return ""


class LiveModel:
    def __init__(self, model, req, emit, cancelled, steering=None):
        self.model, self.req = model, req
        self.name, self.backend = model.name, model.backend
        self.emit, self.cancelled = emit, cancelled
        self.steering = steering or Steering(req.guidance)

    def complete(self, system, user_text, *, image_b64=None):
        # Keep the original Harness target snapshot across revisions. Seal the
        # stream before handing any complete plan back for validation.
        while not self.cancelled.is_set():
            with self.steering.lock:
                notes = self.steering.notes.copy()
            self.version = len(notes)
            if notes:
                self.emit(dict(type="guided", notes=notes))
            prompt = user_text
            if notes:
                prompt += "\n本轮用户补充引导（按时间顺序，冲突时以最新要求为准）：\n" + "\n".join(notes)
            try:
                result = self.generate(system, prompt, image_b64=image_b64)
            except Redirect:
                continue
            with self.steering.lock:
                if self.version != len(self.steering.notes):
                    continue
                self.steering.closed = True
                return result
        raise RuntimeError("已停止生成")

    def generate(self, system, user_text, *, image_b64=None):
        image = self.req.jpeg or image_b64
        if self.req.model != "jack":
            answer = self.model.complete(system, user_text, image_b64=image)
            if self.cancelled.is_set():
                raise RuntimeError("已停止生成")
            return answer
        control = not self.req.chat_only
        if not control:
            system += "必须分两行作答。第一行写「依据：」加一句简短公开依据，第二行写「回答：」加直接答案。"
        content = [media_block("data:image/jpeg;base64," + image)] if image else []
        content.append(dict(type="text", text=user_text))
        raw = ""
        sent = {"summary": "", "delta": ""}
        for chunk in jack_chunks(system, content, control):
            if self.version != len(self.steering.notes):
                raise Redirect
            if self.cancelled.is_set():
                raise RuntimeError("已停止生成")
            raw += chunk
            if control:
                summary, answer = public_field(raw, "summary"), public_field(raw, "message")
            else:
                first, _, answer = raw.partition("\n")
                summary = first[3:] if first.startswith(("依据：", "依据:")) else ""
                if not summary and len(first) >= 4:
                    answer = raw
            for key, value in (("summary", summary), ("delta", answer)):
                if len(value) > len(sent[key]) and value.startswith(sent[key]):
                    self.emit(dict(type=key, text=value[len(sent[key]):]))
                    sent[key] = value
        if not raw.strip() or self.cancelled.is_set():
            raise RuntimeError("生成已中断")
        if control:
            fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", raw.strip(), re.S | re.I)
            if fenced:
                raw = fenced[1]
            try:
                plan = json.loads(raw)
            except ValueError:
                raise RuntimeError("模型未返回完整动作，请重新描述") from None
            if not isinstance(plan, dict):
                raise RuntimeError("无效动作")
            return raw
        return sent["delta"].strip() or sent["summary"].strip() or raw.strip()


def stream_response(controller, req):
    if req.jpeg is not None and not (req.chat_only or req.embodied):
        raise HTTPException(400, "图片问答仅支持只读模式")

    async def events():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        cancelled = threading.Event()
        stream_id = uuid.uuid4().hex
        steering = Steering(req.guidance.strip())
        _streams[stream_id] = steering

        def emit(event):
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, event)

        def work():
            try:
                def wrap(model):
                    return LiveModel(model, req, emit, cancelled, steering)
                result = run_control(controller, req, wrap, cancelled)
                emit(dict(type="result", data=result))
            except HTTPException as exc:
                emit(dict(type="error", text=str(exc.detail)))
            except (ValueError, RuntimeError, PermissionError) as exc:
                emit(dict(type="error", text=str(exc)))
            except Exception:
                emit(dict(type="error", text="模型连接或响应异常，请检查服务"))
            finally:
                with steering.lock:
                    steering.closed = True
                emit(None)

        threading.Thread(target=work, daemon=True).start()
        try:
            yield json.dumps(dict(type="start", stream_id=stream_id)) + "\n"
            while (event := await queue.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            cancelled.set()
            _streams.pop(stream_id, None)

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


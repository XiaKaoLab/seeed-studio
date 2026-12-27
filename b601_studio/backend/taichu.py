# Studio visual Q&A and Harness model adapter. Created on 2026-12-25, updated 2026-12-25.
import base64
import os

import httpx
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

MODEL = "TaichuAI/ZDTaichu5.1-4B"
BASE = os.getenv("B601_TAICHU_URL", "http://192.168.5.213:18051/v1").rstrip("/")
router = APIRouter(prefix="/api/taichu")


class Question(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    media: str | None = None

    @field_validator("prompt")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("请输入问题")
        return value.strip()


def media_block(data: str) -> dict:
    prefix, _, encoded = data.partition(",")
    video = prefix == "data:video/mp4;base64"
    if not video and prefix not in ("data:image/jpeg;base64", "data:image/png;base64"):
        raise HTTPException(400, "仅支持内嵌的 JPEG、PNG 或 MP4")
    limit = (32 if video else 8) * 1024**2
    if len(encoded) > 4 * ((limit + 2) // 3):
        raise HTTPException(413, "图片上限 8 MiB，视频上限 32 MiB")
    try:
        size = len(base64.b64decode(encoded, validate=True))
    except ValueError:
        size = 0
    if not 0 < size <= limit:
        raise HTTPException(400, "媒体内容无效或超过大小限制")
    kind = "video_url" if video else "image_url"
    return {"type": kind, kind: {"url": data}}


def complete(system: str, content: list, tokens: int) -> dict:
    payload = {
        "model": MODEL, "max_tokens": tokens, "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
    }
    try:
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(120, connect=4)) as client:
            response = client.post(f"{BASE}/chat/completions", json=payload)
        if response.status_code in (400, 413, 422):
            raise HTTPException(400, "模型拒绝输入，请缩短问题或检查媒体格式、时长和分辨率")
        response.raise_for_status()
        choice = response.json()["choices"][0]
        answer = choice["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError
        return {"answer": answer.strip(), "model": MODEL, "truncated": choice.get("finish_reason") == "length"}
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "太初响应超时，请稍后重试") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, "无法连接 JACK，请检查局域网和模型服务") from exc
    except (httpx.HTTPStatusError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(502, "太初推理失败或返回内容为空") from exc


@router.post("/ask")
def ask(question: Question) -> dict:
    content = [media_block(question.media)] if question.media is not None else []
    content.append({"type": "text", "text": question.prompt})
    return complete("你是机械臂工作台的只读助手。用简体中文简短回答，区分观察与推测。不要声称已控制设备。", content, 384)


class TaichuModel:
    name = MODEL
    backend = "taichu"

    def complete(self, system, user_text, *, image_b64=None):
        content = [media_block("data:image/jpeg;base64," + image_b64)] if image_b64 else []
        content.append({"type": "text", "text": user_text})
        result = complete(system, content, 160)
        if result["truncated"]:
            raise ValueError("模型指令不完整")
        return result["answer"]


# Optional loopback bridge for a running hardware session that cannot be restarted.
bridge = FastAPI()
bridge.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:8601", "http://localhost:8601"],
                      allow_methods=["POST"], allow_headers=["Content-Type"])
bridge.include_router(router)

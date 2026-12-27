# Studio model profiles, OS credential storage and Pi AI adapter.
# Created on 2026-12-25, updated 2026-12-25.
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr

from .taichu import MODEL, TaichuModel, media_block

PROFILES = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".config") / "B601Studio" / "models.json"
SERVICE = "B601Studio"
LOCK = threading.Lock()


def local_request(request: Request):
    origin = request.headers.get("origin")
    if (request.client.host not in ("127.0.0.1", "::1", "testclient") or
            origin and origin != str(request.base_url).rstrip("/")):
        raise HTTPException(403, "请从本机 Studio 打开模型管理")


router = APIRouter(prefix="/api/studio/models", dependencies=[Depends(local_request)])


class Registration(BaseModel):
    base: str = Field(max_length=512)
    model: str = Field(min_length=1, max_length=160)
    key: SecretStr = SecretStr("")
    pi: bool = False


def profiles():
    if not PROFILES.exists():
        return {}
    return json.loads(PROFILES.read_text(encoding="utf-8"))


@router.get("")
def list_models():
    return [{"id":"jack", "model":MODEL, "host":"JACK", "pi":False}, *profiles().values()]


def credential(uid, value=None):
    try:
        import keyring
        if value is not None:
            keyring.set_password(SERVICE, uid, value)
        else:
            key = keyring.get_password(SERVICE, uid)
            if not key:
                raise ValueError
            return key
    except Exception as exc:
        raise HTTPException(503, "无法使用系统凭据库，请检查 keyring 并重新注册") from exc


class RegisteredModel:
    def __init__(self, profile, key):
        self.profile = profile
        self.name = profile["model"]
        self.backend = "pi-ai" if profile["pi"] else "openai_compat"
        self.key = key

    def complete(self, system, user_text, *, image_b64=None):
        content = user_text
        if image_b64:
            content = [media_block("data:image/jpeg;base64," + image_b64), dict(type="text", text=user_text)]
        base = self.profile["base"]
        try:
            if self.profile["pi"]:
                data = dict(base=base, id=self.name, key=self.key, system=system, text=user_text, tokens=384, image=image_b64)
                run = subprocess.run(
                    ["node", str(Path(__file__).with_name("pi_completion.mjs"))],
                    input=json.dumps(data), capture_output=True, encoding="utf-8", timeout=120,
                    check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                result = json.loads(run.stdout)
                answer = result["answer"] if not result["truncated"] else ""
            else:
                headers = {"Authorization": "Bearer " + self.key} if self.key else {}
                payload = dict(model=self.name, stream=False, max_tokens=384,
                               messages=[dict(role="system", content=system),dict(role="user", content=content)])
                with httpx.Client(trust_env=False, timeout=httpx.Timeout(120,connect=5)) as client:
                    res = client.post(base + "/chat/completions", headers=headers, json=payload)
                res.raise_for_status()
                choice = res.json()["choices"][0]
                answer = choice["message"]["content"] if choice.get("finish_reason") != "length" else ""
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError
            return answer.strip()
        except (httpx.HTTPError, subprocess.SubprocessError, OSError, KeyError, IndexError, ValueError, TypeError) as exc:
            raise HTTPException(502, f"{self.backend} 调用失败，请检查地址、模型 ID、密钥与流式支持") from exc


def select_model(uid):
    if uid == "jack":
        return TaichuModel()
    profile = profiles().get(uid)
    if not profile:
        raise HTTPException(404, "请用 /model 重新选择模型")
    return RegisteredModel(profile, credential(uid) if profile["secured"] else "")


class CameraQuestion(BaseModel):
    model: str = "jack"
    prompt: str = Field(min_length=1, max_length=2000)
    jpeg: str = Field(min_length=4, max_length=11200000)


@router.post("/camera")
def camera(question: CameraQuestion):
    answer = select_model(question.model).complete(
        "仅根据当前画面用中文简短回答，看不到的细节请说明，不执行动作。",
        question.prompt, image_b64=question.jpeg)
    return {"tool":"tool:camera", "answer":answer}


@router.post("")
def register(req: Registration):
    base, model = req.base.strip().rstrip("/"), req.model.strip()
    url = urlsplit(base)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or not model):
        raise HTTPException(400, "请填写模型 ID 和不含密钥的 HTTP(S) 服务地址")
    key = req.key.get_secret_value().strip()
    uid = hashlib.sha256(json.dumps([base, model, req.pi]).encode()).hexdigest()[:24]
    profile = dict(id=uid, base=base, host=url.netloc, model=model, pi=req.pi, secured=bool(key))
    RegisteredModel(profile, key).complete("Respond briefly.", "Reply OK")
    with LOCK:
        current = profiles()
        if key:
            credential(uid, key)
        current[uid] = profile
        PROFILES.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROFILES.with_suffix(".tmp")
        tmp.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
        tmp.replace(PROFILES)
    return profile

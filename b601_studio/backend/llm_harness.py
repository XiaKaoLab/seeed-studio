# Robot skill planning and dispatch. Created on 2026-12-25, updated 2026-12-25.
"""Ultra-minimal Universal LLM / VLM Harness for B601-RS Studio.

Plug in ANY LLM or VLM (text or RGB-D image+text) with zero extra SDK dependencies:
  - OpenAI-compatible:  "openai:gpt-4o-mini", "deepseek:deepseek-chat", "qwen:qwen-vl-max",
                        "ollama:qwen2.5:7b", "http://127.0.0.1:8000/v1::my-model"
  - Google Gemini:      "gemini:gemini-2.5-flash"
  - Anthropic Claude:   "anthropic:claude-sonnet-4-20250514"
  - Offline rule brain: "rule" (wraps `nl_skill_router` with zero network required)
  - Any Python callable / custom `scheme:model` via `register_llm_loader(...)`

Bridges high-level reasoning directly to safe, auditable B601-RS robot skills AND the
low-level `policy_harness` (`run_policy`), with strict whitelist validation & dry-run support.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import json
import os
import re
import time
from typing import Any, Callable
from urllib.request import Request, urlopen

from .nl_skill_router import parse_nl_command

_LLM_LOADERS: dict[str, Callable[..., Any]] = {}

_OPENAI_COMPAT_PRESETS: dict[str, tuple[str, str | None]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://127.0.0.1:11434/v1", None),
    "vllm": ("http://127.0.0.1:8000/v1", None),
}

ALLOWED_SKILLS: dict[str, str] = {
    "estop": "立即触发全臂急停 {}",
    "move_preset": "平滑移动到预设位姿 {\"preset\": \"home|ready|upright|fold|zero\"}",
    "move_cartesian": "末端笛卡尔移动（受 Z-Fence 保护）{\"xyz_m\": [x, y, z], \"gripper\": 0..1}",
    "gripper": "控制夹爪开合 {\"value\": 0.0(开)..1.0(合)}",
    "pbvs_pick_place": "执行 PBVS 抓取搬运 {\"object_xyz_m\": [x,y,z]?, \"place_xyz_m\": [x,y,z]?}",
    "dynamic_grasp": "启动动态目标拦截抓取 {\"place_xyz_m\": [x,y,z]?}",
    "run_policy": "通过 PolicyHarness 启动底层闭环策略 {\"spec\": \"rust|act_v2|diffusion|path|url\"}",
    "done": "任务已完成或无需继续动作 {\"message\": \"...\"}",
    "ask_user": "信息不足或存在风险，向操作员确认 {\"message\": \"...\"}",
}

_SYSTEM_PROMPT = (
    "You are the high-level Embodied Brain for a 7-DOF Seeed Studio B601-RS robot arm.\n"
    "Given the operator instruction and live robot telemetry JSON, reply with STRICT JSON ONLY:\n"
    "{\"thought\": \"brief reasoning\", \"skill\": \"<one allowed skill>\", \"args\": {...}}\n"
    "Allowed skills:\n"
    + "\n".join(f"- {k}: {v}" for k, v in ALLOWED_SKILLS.items())
    + "\nSafety rules: never exceed workspace x in [0.16, 0.46], y in [-0.32, 0.32], z in [0.045, 0.48]. "
    "If estop is true, never command motion—use ask_user or done."
)


def register_llm_loader(scheme: str, loader: Callable[..., Any]) -> None:
    """Register a custom `<scheme>:<model>` LLM/VLM backend."""
    _LLM_LOADERS[scheme.strip().lower().rstrip(":")] = loader


@dataclass(frozen=True)
class LLMConfig:
    temperature: float = 0.1
    max_tokens: int = 512
    timeout_s: float = 20.0
    api_key: str | None = None
    base_url: str | None = None


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_json_obj(text: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from an LLM reply (handles ```json fences)."""
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if m:
        raw = m.group(1)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        return json.loads(raw[start : end + 1])
    raise ValueError(f"LLM 输出未包含有效 JSON 对象: {text[:160]}")


# ── Minimal Universal LLM/VLM Provider Adapters ──────────────────────────────


class _OpenAICompatLLM:
    backend = "openai_compat"

    def __init__(self, model: str, base_url: str, api_key: str | None, cfg: LLMConfig) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.cfg = cfg
        self.name = f"{self.backend}:{model}"

    def complete(self, system: str, user_text: str, *, image_b64: str | None = None) -> str:
        user_content: Any = user_text
        if image_b64:
            user_content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            ]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {
            "model": self.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
        }
        resp = _post_json(f"{self.base_url}/chat/completions", body, headers, self.cfg.timeout_s)
        return str(resp["choices"][0]["message"]["content"])


class _GeminiLLM:
    backend = "gemini"

    def __init__(self, model: str, api_key: str, cfg: LLMConfig) -> None:
        self.model = model
        self.api_key = api_key
        self.cfg = cfg
        self.name = f"gemini:{model}"

    def complete(self, system: str, user_text: str, *, image_b64: str | None = None) -> str:
        parts: list[dict[str, Any]] = [{"text": user_text}]
        if image_b64:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_b64}})
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        body = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": self.cfg.temperature, "maxOutputTokens": self.cfg.max_tokens},
        }
        resp = _post_json(url, body, {}, self.cfg.timeout_s)
        return str(resp["candidates"][0]["content"]["parts"][0]["text"])


class _AnthropicLLM:
    backend = "anthropic"

    def __init__(self, model: str, api_key: str, cfg: LLMConfig) -> None:
        self.model = model
        self.api_key = api_key
        self.cfg = cfg
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user_text: str, *, image_b64: str | None = None) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        if image_b64:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64},
            })
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        body = {
            "model": self.model,
            "system": system,
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "messages": [{"role": "user", "content": content}],
        }
        resp = _post_json("https://api.anthropic.com/v1/messages", body, headers, self.cfg.timeout_s)
        return str(resp["content"][0]["text"])


class _RuleFallbackLLM:
    """Zero-network deterministic fallback bridging `nl_skill_router`."""

    backend = "rule_local"
    name = "rule:local"

    def complete(self, system: str, user_text: str, *, image_b64: str | None = None) -> str:
        # Extract operator instruction line when wrapped in harness prompt
        m = re.search(r"Instruction:\s*(.+)", user_text)
        cmd = m.group(1).strip() if m else user_text.strip()
        low = cmd.lower()
        if any(k in low for k in ("diffusion", "ddim", "扩散")):
            return json.dumps({"thought": "调用 DDIM Diffusion 闭环策略", "skill": "run_policy", "args": {"spec": "diffusion"}}, ensure_ascii=False)
        if any(k in low for k in ("act_v2", "act-v2", "act策略")):
            return json.dumps({"thought": "调用 ACT-v2 闭环策略", "skill": "run_policy", "args": {"spec": "act_v2"}}, ensure_ascii=False)
        intent = parse_nl_command(cmd)
        skill = intent.get("skill", "unknown")
        if skill in ALLOWED_SKILLS:
            args = {k: v for k, v in intent.items() if k not in ("skill", "summary")}
            return json.dumps({"thought": intent.get("summary", ""), "skill": skill, "args": args}, ensure_ascii=False)
        return json.dumps({"thought": intent.get("summary", "未识别"), "skill": "ask_user", "args": {"message": intent.get("summary", "请明确指令")}}, ensure_ascii=False)


class _CallableLLM:
    backend = "python_callable"

    def __init__(self, fn: Callable[..., Any], name: str = "callable_llm") -> None:
        self._fn = fn
        self.name = name

    def complete(self, system: str, user_text: str, *, image_b64: str | None = None) -> str:
        out = self._fn(system, user_text, image_b64=image_b64)
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)


def load_llm(spec: Any, *, config: LLMConfig | None = None) -> Any:
    """Load ANY LLM/VLM from one compact spec string or Python callable/object."""
    cfg = config or LLMConfig()
    if callable(spec) and not hasattr(spec, "complete"):
        return _CallableLLM(spec, name=getattr(spec, "__name__", "callable_llm"))
    if not isinstance(spec, str):
        if hasattr(spec, "complete"):
            return spec
        raise TypeError(f"不支持的 LLM 类型: {type(spec).__name__}")

    raw = spec.strip()
    low = raw.lower()
    if low in ("rule", "local", "offline"):
        return _RuleFallbackLLM()

    # Custom OpenAI-compatible URL: "http://host:port/v1::model_name"
    if low.startswith(("http://", "https://")):
        url, model = raw.split("::", 1) if "::" in raw else (raw, "default")
        return _OpenAICompatLLM(model.strip(), url.strip(), cfg.api_key or os.environ.get("OPENAI_API_KEY"), cfg)

    if ":" not in raw:
        raise ValueError(f"LLM spec 需为 '<provider>:<model>' 格式，收到: {raw}")

    scheme, target = raw.split(":", 1)
    s_low = scheme.lower()
    if s_low in _LLM_LOADERS:
        return load_llm(_LLM_LOADERS[s_low](target, cfg), config=cfg)
    if s_low in _OPENAI_COMPAT_PRESETS:
        default_url, env_key = _OPENAI_COMPAT_PRESETS[s_low]
        api_key = cfg.api_key or (os.environ.get(env_key) if env_key else None)
        if env_key and not api_key:
            raise ValueError(f"缺少环境变量 {env_key}（或在 config.api_key 中传入）")
        return _OpenAICompatLLM(target.strip(), cfg.base_url or default_url, api_key, cfg)
    if s_low == "gemini":
        key = cfg.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("缺少 GEMINI_API_KEY")
        return _GeminiLLM(target.strip(), key, cfg)
    if s_low == "anthropic":
        key = cfg.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("缺少 ANTHROPIC_API_KEY")
        return _AnthropicLLM(target.strip(), key, cfg)

    # Python import path `pkg.mod:Symbol`
    mod = importlib.import_module(scheme)
    sym = getattr(mod, target)
    return load_llm(sym() if isinstance(sym, type) else sym, config=cfg)


# ── Safe Embodied Brain Harness ──────────────────────────────────────────────


def _snapshot_state(controller: Any) -> dict[str, Any]:
    t = controller.telemetry()
    return {
        "mode": t["mode"],
        "estop": t["estop"],
        "bus_virtual": t["bus"]["virtual"],
        "tcp_xyz_m": [round(float(v), 4) for v in t["tcp"]["xyz"]],
        "object_xyz_m": t["pbvs"]["object_xyz_m"],
        "place_xyz_m": t["pbvs"]["place_xyz_m"],
        "grasped": t["pbvs"]["grasped"],
        "policy_mode": t["policy"]["mode"],
        "policy_available_modes": t["policy"].get("available_modes", []),
    }


def _validate_plan(plan: dict[str, Any], state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    skill = str(plan.get("skill", "")).strip()
    args = plan.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("args 必须为 JSON 对象")
    if skill not in ALLOWED_SKILLS:
        raise ValueError(f"禁止执行未授权技能: {skill}")
    if state.get("estop") and skill not in ("estop", "done", "ask_user"):
        raise PermissionError("急停状态下拒绝 LLM 运动规划，请先人工解除急停")
    if skill == "move_cartesian":
        xyz = args.get("xyz_m")
        if not isinstance(xyz, list) or len(xyz) != 3:
            raise ValueError("move_cartesian 需要 3 维 xyz_m")
        x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        if not (0.16 <= x <= 0.46 and -0.32 <= y <= 0.32 and 0.045 <= z <= 0.48):
            raise ValueError(f"move_cartesian 超出安全工作空间: {[x, y, z]}")
    return skill, args


def _dispatch_skill(controller: Any, skill: str, args: dict[str, Any]) -> dict[str, Any]:
    if skill == "estop":
        controller.emergency_stop(reason="LLM Harness 触发急停")
        return {"ok": True, "estop": True}
    if skill == "move_preset":
        preset = str(args.get("preset", "home"))
        return {"ok": True, "result": controller.move_to_preset(preset)}
    if skill == "move_cartesian":
        xyz = [float(v) for v in args["xyz_m"]]
        grip = float(args["gripper"]) if "gripper" in args else None
        return {"ok": True, "result": controller.set_cartesian_target(xyz, gripper=grip)}
    if skill == "gripper":
        val = max(0.0, min(1.0, float(args.get("value", 0.0))))
        return {"ok": True, "result": controller.update_joint_mit(7, q_des=val)}
    if skill == "pbvs_pick_place":
        return {"ok": True, "result": controller.execute_pbvs_pick_place(
            object_xyz_m=args.get("object_xyz_m"),
            place_xyz_m=args.get("place_xyz_m"),
        )}
    if skill == "dynamic_grasp":
        return {"ok": True, "result": controller.start_dynamic_grasp(
            place_xyz_m=args.get("place_xyz_m"),
            object_xyz_m=args.get("object_xyz_m", controller._pbvs_object_xyz_m),
            velocity_m_s=args.get("velocity_m_s", [0.0, 0.0, 0.0]),
        )}
    if skill == "run_policy":
        spec = str(args.get("spec", "diffusion"))
        loaded = controller.load_policy_harness(spec)
        started = controller.start_policy("harness")
        return {"ok": True, "loaded": loaded["harness_spec"], "policy": started}
    return {"ok": True, "message": str(args.get("message", ""))}


def try_zero_cost_fast_path(
    instruction: str,
    state: dict[str, Any],
    *,
    image_b64: str | None = None,
) -> dict[str, Any] | None:
    """Zero-token, sub-millisecond deterministic fast-path for unambiguous robot commands.

    Bypasses cloud LLM round-trips when no visual grounding (`image_b64`) is required and
    the intent maps unambiguously to a whitelisted robot skill; falls back to the full LLM/VLM
    for open-ended reasoning, multi-step planning, or visual queries.
    """
    if image_b64 is not None:
        return None
    raw = instruction.strip()
    low = raw.lower()
    if any(k in low for k in ("急停", "紧急停止", "estop", "e-stop")):
        return {"thought": "零延迟快通路：触发全臂急停", "skill": "estop", "args": {}}
    if any(k in low for k in ("diffusion", "ddim", "扩散")):
        return {"thought": "零延迟快通路：启动 DDIM Diffusion 闭环策略", "skill": "run_policy", "args": {"spec": "diffusion"}}
    if any(k in low for k in ("act_v2", "act-v2", "act策略")):
        return {"thought": "零延迟快通路：启动 ACT-v2 闭环策略", "skill": "run_policy", "args": {"spec": "act_v2"}}
    intent = parse_nl_command(raw)
    skill = intent.get("skill", "unknown")
    if skill in ("move_preset", "gripper", "pbvs_pick_place", "dynamic_grasp"):
        args = {k: v for k, v in intent.items() if k not in ("skill", "summary")}
        return {"thought": f"零延迟快通路：{intent.get('summary', skill)}", "skill": skill, "args": args}
    return None


class EmbodiedLLMHarness:
    """Safe, auditable LLM/VLM -> Robot Skill + PolicyHarness orchestrator."""

    def __init__(self, llm_spec: Any, *, config: LLMConfig | None = None) -> None:
        self.spec = str(llm_spec) if isinstance(llm_spec, str) else getattr(llm_spec, "name", type(llm_spec).__name__)
        self.llm = load_llm(llm_spec, config=config)

    system_prompt = _SYSTEM_PROMPT

    def validate_plan(self, plan, state):
        return _validate_plan(plan, state)

    def format_instruction(self, instruction, state, step_idx, trace):
        return (
            f"Step: {step_idx}\n"
            f"Instruction: {instruction}\n"
            f"RobotState: {json.dumps(state, ensure_ascii=False)}\n"
            + (f"PreviousSteps: {json.dumps(trace, ensure_ascii=False)}\n" if trace else "")
            + "Return strict JSON."
        )

    def dispatch(self, controller: Any, skill: str, args: dict[str, Any]) -> dict[str, Any]:
        return _dispatch_skill(controller, skill, args)

    def run(
        self,
        instruction: str,
        controller: Any,
        *,
        image_b64: str | None = None,
        dry_run: bool = False,
        max_steps: int = 1,
        fast_path: bool = False,
    ) -> dict[str, Any]:
        img = image_b64
        trace: list[dict[str, Any]] = []
        for step_idx in range(1, max(1, min(6, int(max_steps))) + 1):
            state = _snapshot_state(controller)
            t0 = time.perf_counter()
            fast_hit = try_zero_cost_fast_path(instruction, state, image_b64=img) if (fast_path and step_idx == 1) else None
            if fast_hit is not None:
                plan = fast_hit
                llm_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            else:
                user_prompt = self.format_instruction(instruction, state, step_idx, trace)
                raw_reply = self.llm.complete(self.system_prompt, user_prompt, image_b64=img)
                llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                plan = _extract_json_obj(raw_reply)
            skill, args = self.validate_plan(plan, state)
            entry: dict[str, Any] = {
                "step": step_idx,
                "llm_ms": llm_ms,
                "fast_path": fast_hit is not None,
                "thought": str(plan.get("thought", "")),
                "skill": skill,
                "args": args,
                "dry_run": dry_run,
            }
            if dry_run or skill in ("done", "ask_user"):
                entry["executed"] = False
                trace.append(entry)
                break
            entry["result"] = self.dispatch(controller, skill, args)
            entry["executed"] = True
            trace.append(entry)
            if skill in ("estop", "run_policy", "pbvs_pick_place", "dynamic_grasp"):
                break
        return {
            "model": self.llm.name,
            "backend": self.llm.backend,
            "instruction": instruction,
            "dry_run": dry_run,
            "steps": trace,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="B601-RS Universal LLM/VLM Harness CLI (dry-run by default)")
    ap.add_argument("--model", default="rule", help="e.g. rule, ollama:qwen2.5:7b, openai:gpt-4o-mini, gemini:gemini-2.5-flash")
    ap.add_argument("--prompt", required=True, help="Operator instruction")
    ap.add_argument("--execute", action="store_true", help="Execute on virtual controller (default is dry-run)")
    args = ap.parse_args()

    from .controller import B601Controller
    ctrl = B601Controller()
    try:
        res = EmbodiedLLMHarness(args.model).run(args.prompt, ctrl, dry_run=not args.execute)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        ctrl.stop()


if __name__ == "__main__":
    main()

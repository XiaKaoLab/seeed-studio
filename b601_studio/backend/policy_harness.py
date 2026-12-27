"""Ultra-minimal Universal Policy Harness for B601-RS Studio.

Plug in ANY embodied model through one uniform safety envelope & evaluation/control interface:
  - Python callable:      `fn(obs) -> [q1..q6, grip]` or `(action, phase)`
  - Any `.predict(obs)` object (zero inheritance required)
  - Built-ins:            `"rust"`, `"act_v2"`, `"diffusion"`
  - PyTorch checkpoints:  `"path/to/model.pt"` (ACT-v2, DDIM Diffusion, or TorchScript)
  - RFF checkpoints:      `"path/to/policy.json"`
  - ONNX models:          `"path/to/model.onnx"` (via onnxruntime, auto-matches 10D/19D/57D)
  - Remote HTTP VLA/API:  `"http://host:port/act"` (POST JSON `obs` -> `{"action": [...]}`)
  - LeRobot policies:     `"lerobot:<repo_or_dir>"`
  - Custom Python spec:   `"pkg.module:factory_or_class"`

CLI:
    python -m b601_studio.backend.policy_harness --compare rust act_v2 diffusion --suite quick
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import importlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable
from urllib.request import Request, urlopen

import numpy as np

from .config import B601_RS_JOINTS, LOGS_DIR
from .kinematics import B601Kinematics, load_b601_urdf
from .policy_act_v2 import HISTORY, OBS_DIM, build_multimodal_obs_vec, squash_tactile_array
from .policy_trainer import tracking_input

_SOFT_LIMITS: tuple[tuple[float, float], ...] = tuple((j.lower, j.upper) for j in B601_RS_JOINTS)
_CUSTOM_LOADERS: dict[str, Callable[..., Any]] = {}


def register_loader(scheme: str, loader: Callable[..., Any]) -> None:
    """Register a custom `<scheme>:<target>` policy loader (e.g. `vla:`, `grpc:`)."""
    _CUSTOM_LOADERS[scheme.strip().lower().rstrip(":")] = loader


@dataclass(frozen=True)
class HarnessConfig:
    """Safety & execution envelope applied uniformly to every plugged-in model."""

    action_space: str = "joint_abs"   # "joint_abs" ([q1..q6, grip]) or "joint_delta" ([dq1..dq6, grip])
    max_step_rad: float = 0.35        # Per-tick joint step clamp (<=0 disables)
    timeout_ms: float = 0.0           # Inference time budget (>0 rejects slow ticks)
    grip_invert: bool = False         # Flip gripper convention (1 - g) if model uses 1=open
    default_phase: str = "POLICY"


# ── Minimal Backend Adapters ─────────────────────────────────────────────────


class _CallableAdapter:
    def __init__(self, fn: Callable[[dict[str, Any]], Any], name: str = "callable") -> None:
        self._fn = fn
        self.name = name
        self.backend = "python_callable"
        self.binding = "python"

    def reset(self) -> None:
        pass

    def predict(self, obs: dict[str, Any]) -> Any:
        return self._fn(obs)


class _OnnxAdapter:
    """Drop-in ONNX Runtime adapter (auto-matches 10D tracking, 19D multimodal, or 57D stacked obs)."""

    backend = "onnxruntime"
    binding = "onnx_cpu"

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        self.name = f"onnx:{path.stem}"
        self._sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        self._in_name = inp.name
        shape = inp.shape
        self._in_dim = int(shape[-1]) if shape and isinstance(shape[-1], int) else 10
        self._out_name = self._sess.get_outputs()[0].name
        self._hist: deque[np.ndarray] = deque(maxlen=HISTORY)

    def reset(self) -> None:
        self._hist.clear()

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        if self._in_dim == 10:
            vec, phase = tracking_input(obs)
            x = np.asarray(vec, dtype=np.float32).reshape(1, 10)
        else:
            vec19, phase = build_multimodal_obs_vec(obs)
            if self._in_dim == OBS_DIM:
                x = squash_tactile_array(vec19, history=1, obs_dim=OBS_DIM).reshape(1, OBS_DIM)
            elif self._in_dim == HISTORY * OBS_DIM:
                self._hist.append(vec19)
                while len(self._hist) < HISTORY:
                    self._hist.appendleft(vec19.copy())
                stacked = np.concatenate(list(self._hist), axis=0)
                x = squash_tactile_array(stacked, history=HISTORY, obs_dim=OBS_DIM).reshape(1, -1)
            else:
                # Generic fallback: pad/trim 19D multimodal observation to expected input width
                flat = np.zeros((1, self._in_dim), dtype=np.float32)
                k = min(self._in_dim, len(vec19))
                flat[0, :k] = vec19[:k]
                x = flat
        y = np.asarray(self._sess.run([self._out_name], {self._in_name: x})[0], dtype=np.float64).reshape(-1)
        return y[:7].tolist(), phase


class _TorchScriptAdapter:
    """Generic TorchScript `.pt`/`.ts` adapter (same auto-shape obs packing as ONNX)."""

    backend = "torchscript"
    binding = "torch_cpu"

    def __init__(self, path: Path) -> None:
        import torch

        if torch.get_num_threads() > 2:
            torch.set_num_threads(1)
        self._torch = torch
        self._mod = torch.jit.load(str(path), map_location="cpu")
        self._mod.eval()
        self.name = f"torchscript:{path.stem}"
        self._hist: deque[np.ndarray] = deque(maxlen=HISTORY)

    def reset(self) -> None:
        self._hist.clear()

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        vec19, phase = build_multimodal_obs_vec(obs)
        self._hist.append(vec19)
        while len(self._hist) < HISTORY:
            self._hist.appendleft(vec19.copy())
        x = self._torch.from_numpy(np.asarray(vec19, dtype=np.float32)).unsqueeze(0)
        with self._torch.no_grad():
            y = self._mod(x).detach().cpu().numpy().reshape(-1)
        return y[:7].tolist(), phase


class _HttpAdapter:
    """Zero-dependency HTTP/JSON adapter for any remote VLA / Policy microservice.

    Contract:
      POST <url>   JSON body = obs dict
      Response     JSON = {"action": [a0..a6], "phase": "..."} or bare [a0..a6]
    """

    backend = "http_remote"
    binding = "http_json"

    def __init__(self, url: str, timeout_s: float = 0.045) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self.name = f"http:{url.split('//', 1)[-1]}"

    def reset(self) -> None:
        pass

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        payload = json.dumps(obs, ensure_ascii=False).encode("utf-8")
        req = Request(self.url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict):
            return list(data["action"]), str(data.get("phase", "REMOTE"))
        return list(data), "REMOTE"


class _LeRobotAdapter:
    """Adapter for HuggingFace LeRobot `PreTrainedPolicy` checkpoints/repos."""

    backend = "lerobot"
    binding = "torch_cpu"

    def __init__(self, pretrained_id: str) -> None:
        import torch
        from lerobot.policies.factory import get_policy_class

        self._torch = torch
        self.name = f"lerobot:{Path(pretrained_id).name}"
        cfg_path = Path(pretrained_id) / "config.json"
        policy_type = json.loads(cfg_path.read_text(encoding="utf-8")).get("type", "act") if cfg_path.exists() else "act"
        cls = get_policy_class(policy_type)
        self._policy = cls.from_pretrained(pretrained_id)
        self._policy.eval()

    def reset(self) -> None:
        if hasattr(self._policy, "reset"):
            self._policy.reset()

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        batch = {
            "observation.state": self._torch.tensor([obs["observation.state"][:7]], dtype=self._torch.float32),
        }
        if "observation.image" in obs:
            batch["observation.image"] = self._torch.as_tensor(obs["observation.image"], dtype=self._torch.float32)
        with self._torch.no_grad():
            act = self._policy.select_action(batch).detach().cpu().numpy().reshape(-1)
        return act[:7].tolist(), "LEROBOT"


# ── Unified Safety Envelope & Telemetry Harness ──────────────────────────────


class PolicyHarness:
    """Uniform safety envelope & telemetry wrapper for ANY embodied model."""

    def __init__(
        self,
        model: Any,
        *,
        spec: str = "",
        config: HarnessConfig | None = None,
    ) -> None:
        self.model = model
        self.spec = spec or getattr(model, "name", type(model).__name__)
        self.config = config or HarnessConfig()
        self.name: str = str(getattr(model, "name", self.spec))
        self.backend: str = str(getattr(model, "backend", "harness_custom"))
        self.binding: str = str(getattr(model, "binding", "python"))
        self.step_count: int = 0
        self.last_inference_us: float = 0.0
        self._lat_us: deque[float] = deque(maxlen=500)
        self.reset()

    def reset(self) -> None:
        if hasattr(self.model, "reset"):
            self.model.reset()
        self.step_count = 0
        self.last_inference_us = 0.0
        self._lat_us.clear()

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        t0 = time.perf_counter()
        raw = self.model.predict(obs)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        self.step_count += 1
        self.last_inference_us = elapsed_us
        self._lat_us.append(elapsed_us)

        if self.config.timeout_ms > 0.0 and (elapsed_us / 1000.0) > self.config.timeout_ms:
            raise TimeoutError(f"策略推理超时: {elapsed_us / 1000.0:.2f} ms > {self.config.timeout_ms:.2f} ms")

        if isinstance(raw, tuple) and len(raw) == 2 and not isinstance(raw[0], (int, float)):
            act_seq, phase = raw[0], str(raw[1])
        elif isinstance(raw, dict) and "action" in raw:
            act_seq, phase = raw["action"], str(raw.get("phase", self.config.default_phase))
        else:
            act_seq, phase = raw, self.config.default_phase

        act = [float(v) for v in act_seq]
        if len(act) != 7 or not all(math.isfinite(v) for v in act):
            raise ValueError(f"模型输出无效（需 7 维有限浮点数），收到: {act}")

        q_cur = [float(v) for v in obs["observation.state"][:6]]
        if self.config.action_space == "joint_delta":
            q_target = [q_cur[i] + act[i] for i in range(6)]
        elif self.config.action_space == "joint_abs":
            q_target = act[:6]
        else:
            raise ValueError(f"未知 action_space: {self.config.action_space}")

        # Uniform per-step delta clamp + URDF joint soft-limit clamp
        max_step = self.config.max_step_rad
        q_safe: list[float] = []
        for i in range(6):
            val = q_target[i]
            if max_step > 0.0:
                val = q_cur[i] + max(-max_step, min(max_step, val - q_cur[i]))
            lo, hi = _SOFT_LIMITS[i]
            q_safe.append(max(lo, min(hi, val)))

        grip = 1.0 - act[6] if self.config.grip_invert else act[6]
        grip = max(0.0, min(1.0, grip))
        return q_safe + [grip], phase

    def stats(self) -> dict[str, Any]:
        arr = list(self._lat_us)
        return {
            "spec": self.spec,
            "name": self.name,
            "backend": self.backend,
            "binding": self.binding,
            "steps": self.step_count,
            "p50_ms": round(float(np.percentile(arr, 50)) / 1000.0, 3) if arr else 0.0,
            "p99_ms": round(float(np.percentile(arr, 99)) / 1000.0, 3) if arr else 0.0,
        }


# ── Universal One-Line Loader ────────────────────────────────────────────────


def _find_default_ckpt(names: tuple[str, ...]) -> Path:
    for name in names:
        p = LOGS_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f"未在 {LOGS_DIR} 找到默认权重: {names}")


def load_policy(
    spec: Any,
    *,
    kin: B601Kinematics | None = None,
    config: HarnessConfig | None = None,
) -> PolicyHarness:
    """Load ANY model (callable, object, builtin, .pt/.onnx/.json, http://, lerobot:, mod:obj)."""
    if isinstance(spec, PolicyHarness):
        return spec if config is None else PolicyHarness(spec.model, spec=spec.spec, config=config)

    if callable(spec) and not hasattr(spec, "predict"):
        return PolicyHarness(_CallableAdapter(spec, name=getattr(spec, "__name__", "callable")), config=config)

    if not isinstance(spec, (str, Path)):
        if hasattr(spec, "predict"):
            return PolicyHarness(spec, config=config)
        raise TypeError(f"不支持的模型类型: {type(spec).__name__}")

    raw = str(spec).strip()
    low = raw.lower()

    # 1. Built-in aliases (prefer zero-torch native C AVX2 / fast NumPy weights when available)
    if low == "rust":
        from .policy_runner import ClosedLoopVisualServoPolicy
        return PolicyHarness(ClosedLoopVisualServoPolicy(kin or B601Kinematics(load_b601_urdf())), spec="rust", config=config)
    if low in ("act_v2", "fast_act_v2"):
        from .fast_inference import FastNumpyActV2
        ckpt = _find_default_ckpt(("act_v2_contact.fast.npz", "act_v2_contact.pt", "act_v2_dagger.pt", "act_v2_policy.pt"))
        return PolicyHarness(FastNumpyActV2(ckpt), spec=low, config=config)
    if low in ("diffusion", "fast_diffusion"):
        from .fast_inference import FastNumpyDiffusion
        ckpt = _find_default_ckpt(("diffusion_contact.fast.npz", "diffusion_contact.pt"))
        return PolicyHarness(FastNumpyDiffusion(ckpt, ddim_steps=3), spec=low, config=config)

    # 2. URL / custom scheme prefixes
    if low.startswith(("http://", "https://")):
        t_s = (config.timeout_ms / 1000.0) if (config and config.timeout_ms > 0) else 0.045
        return PolicyHarness(_HttpAdapter(raw, timeout_s=t_s), spec=raw, config=config)
    if low.startswith("lerobot:"):
        return PolicyHarness(_LeRobotAdapter(raw.split(":", 1)[1].strip()), spec=raw, config=config)
    if ":" in raw and not Path(raw).exists():
        scheme, rest = raw.split(":", 1)
        if scheme.lower() in _CUSTOM_LOADERS:
            obj = _CUSTOM_LOADERS[scheme.lower()](rest)
            return load_policy(obj, kin=kin, config=config)
        # Python import path `package.module:Symbol`
        if not (len(scheme) == 1 and scheme.isalpha()):  # exclude Windows drive letters like D:\...
            mod = importlib.import_module(scheme)
            sym = getattr(mod, rest)
            inst = sym() if isinstance(sym, type) else sym
            return load_policy(inst, kin=kin, config=config)

    # 3. Local file path auto-detection (.pt, .onnx, .json)
    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(f"模型路径不存在: {raw}")
    suf = path.suffix.lower()
    if suf == ".onnx":
        return PolicyHarness(_OnnxAdapter(path), spec=raw, config=config)
    if suf == ".npz":
        d = np.load(path, allow_pickle=False)
        schema = str(d["schema"]) if "schema" in d.files else ""
        if schema == "b601_act_v2":
            from .fast_inference import FastNumpyActV2
            return PolicyHarness(FastNumpyActV2(path), spec=raw, config=config)
        if schema == "b601_diffusion_ddim_v1":
            from .fast_inference import FastNumpyDiffusion
            return PolicyHarness(FastNumpyDiffusion(path, ddim_steps=3), spec=raw, config=config)
        raise ValueError(f"不支持的 .npz 策略 schema: {schema}")
    if suf == ".json":
        from .policy_trainer import UltraFastRffPolicy
        return PolicyHarness(UltraFastRffPolicy.load(path), spec=raw, config=config)
    if suf in (".pt", ".pth", ".ts"):
        fast_sib = path.with_suffix(".fast.npz")
        if fast_sib.exists() and fast_sib.stat().st_mtime >= path.stat().st_mtime:
            d = np.load(fast_sib, allow_pickle=False)
            schema = str(d["schema"]) if "schema" in d.files else ""
            if schema == "b601_act_v2":
                from .fast_inference import FastNumpyActV2
                return PolicyHarness(FastNumpyActV2(fast_sib), spec=raw, config=config)
            if schema == "b601_diffusion_ddim_v1":
                from .fast_inference import FastNumpyDiffusion
                return PolicyHarness(FastNumpyDiffusion(fast_sib, ddim_steps=3), spec=raw, config=config)
        import torch

        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            return PolicyHarness(_TorchScriptAdapter(path), spec=raw, config=config)
        if isinstance(ckpt, dict):
            schema = ckpt.get("schema")
            if schema == "b601_act_v2":
                from .policy_act_v2 import ActV2Runner
                return PolicyHarness(ActV2Runner(path, temporal_ensemble=False), spec=raw, config=config)
            if schema == "b601_diffusion_ddim_v1":
                from .policy_diffusion import DiffusionPolicyRunner
                return PolicyHarness(DiffusionPolicyRunner(path, ddim_steps=3, temporal_ensemble=False), spec=raw, config=config)
        return PolicyHarness(_TorchScriptAdapter(path), spec=raw, config=config)

    raise ValueError(f"无法识别的模型格式: {raw}")


# ── Unified One-Call Benchmark ───────────────────────────────────────────────


def evaluate_policy(
    spec: Any,
    *,
    suite: str = "quick",
    seed: int = 2026,
    kin: B601Kinematics | None = None,
    config: HarnessConfig | None = None,
) -> dict[str, Any]:
    """Run standardized closed-loop benchmarks on ANY model loaded through the harness."""
    from .policy_eval import _sample_tasks
    from .policy_stress import SimDifficulty, eval_policy_mujoco_suite, rollout_hard_sim

    kin_obj = kin or B601Kinematics(load_b601_urdf())
    harness = load_policy(spec, kin=kin_obj, config=config)
    rng = np.random.default_rng(seed)

    n_kin = 12 if suite == "quick" else 40
    n_mj = 6 if suite == "quick" else 20
    tasks = _sample_tasks(rng, n_kin, ood=True)
    hard = SimDifficulty(name="hard")
    extreme = SimDifficulty(
        name="extreme",
        servo_alpha=0.35,
        max_joint_step=0.11,
        obs_pos_noise_m=0.014,
        obs_q_noise_rad=0.020,
        obs_delay_steps=3,
        bump_step=12,
        bump_mag_rad=0.28,
        target_drift_m=0.030,
        max_steps=140,
        success_tol_m=0.045,
    )

    h_res, _, _ = rollout_hard_sim(kin_obj, harness, tasks, hard, seed=seed + 1)
    e_res, _, _ = rollout_hard_sim(kin_obj, harness, tasks, extreme, seed=seed + 2)
    report: dict[str, Any] = {
        "spec": harness.spec,
        "name": harness.name,
        "backend": harness.backend,
        "suite": suite,
        "hard": {"success": h_res["success_rate"], "drops": h_res["drops"], "err_mm": h_res["mean_place_error_mm"]},
        "extreme": {"success": e_res["success_rate"], "drops": e_res["drops"], "err_mm": e_res["mean_place_error_mm"]},
    }
    try:
        mj_c = eval_policy_mujoco_suite(kin_obj, harness, n_tasks=n_mj, seed=seed, stress=False)
        mj_s = eval_policy_mujoco_suite(kin_obj, harness, n_tasks=n_mj, seed=seed, stress=True)
        report["mj_clean"] = {"success": mj_c["success_rate"], "flung": mj_c["flung_count"], "err_mm": mj_c["mean_place_error_mm"]}
        report["mj_stress"] = {"success": mj_s["success_rate"], "flung": mj_s["flung_count"], "err_mm": mj_s["mean_place_error_mm"]}
    except ImportError:
        pass
    report["latency"] = harness.stats()
    return report


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = "| Model | Backend | Hard | Extreme | MuJoCo Clean | MuJoCo Stress | P50 (ms) |"
    sep = "|---|---|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        mj_c = f"{r['mj_clean']['success'] * 100:.0f}% ({r['mj_clean']['flung']}f)" if "mj_clean" in r else "—"
        mj_s = f"{r['mj_stress']['success'] * 100:.0f}% ({r['mj_stress']['flung']}f)" if "mj_stress" in r else "—"
        lines.append(
            f"| `{r['spec']}` | `{r['backend']}` "
            f"| {r['hard']['success'] * 100:.1f}% "
            f"| {r['extreme']['success'] * 100:.1f}% "
            f"| {mj_c} | {mj_s} "
            f"| {r['latency']['p50_ms']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="B601-RS Universal Policy Harness CLI")
    ap.add_argument("--model", help="Evaluate a single model spec")
    ap.add_argument("--compare", nargs="+", help="Compare multiple model specs side by side")
    ap.add_argument("--suite", choices=("quick", "full"), default="quick")
    ap.add_argument("--action-space", choices=("joint_abs", "joint_delta"), default="joint_abs")
    ap.add_argument("--max-step-rad", type=float, default=0.35)
    ap.add_argument("--json", action="store_true", help="Output raw JSON")
    args = ap.parse_args()

    specs = args.compare or ([args.model] if args.model else None)
    if not specs:
        ap.error("Specify --model <spec> or --compare <spec1> <spec2> ...")

    cfg = HarnessConfig(action_space=args.action_space, max_step_rad=args.max_step_rad)
    kin = B601Kinematics(load_b601_urdf())
    results = [evaluate_policy(s, suite=args.suite, kin=kin, config=cfg) for s in specs]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print(_format_markdown_table(results))


if __name__ == "__main__":
    main()

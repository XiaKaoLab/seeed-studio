"""Conditional DDIM Diffusion Action-Chunking Policy for B601-RS Studio.

Implements a real-time FiLM-conditioned Residual Diffusion Policy using x0-prediction
with a cosine noise schedule (T=20) and 5-step deterministic DDIM sampling (~1 ms CPU).
Shares the 19D x HISTORY=3 multimodal observation schema (joints, goal error, multi-object
context, and tanh-squashed tactile contact forces) with ACT-v2 for apples-to-apples
benchmarking and direct drop-in execution inside `B601Controller`.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .policy_act_v2 import (
    CHUNK,
    HISTORY,
    JOINT_DIM,
    OBS_DIM,
    _zero_err_clone,
    build_multimodal_obs_vec,
    squash_tactile_array,
)


def cosine_alpha_bar(num_steps: int = 20, s: float = 0.008) -> np.ndarray:
    """Standard Nichol & Dhariwal cosine cumulative alpha_bar schedule."""
    steps = np.arange(num_steps + 1, dtype=np.float64)
    t = steps / float(num_steps)
    f = np.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
    alpha_bar = f / f[0]
    return np.clip(alpha_bar[1:], 1e-4, 0.9999).astype(np.float32)


def _make_diffusion_model_class(nn_mod: Any, torch_mod: Any):
    class SinusoidalTimeEmb(nn_mod.Module):
        def __init__(self, dim: int = 64) -> None:
            super().__init__()
            self.dim = dim

        def forward(self, t):
            half = self.dim // 2
            freqs = torch_mod.exp(
                -math.log(1000.0) * torch_mod.arange(half, device=t.device, dtype=torch_mod.float32) / max(1, half - 1)
            )
            args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
            return torch_mod.cat([torch_mod.sin(args), torch_mod.cos(args)], dim=-1)

    class FiLMResBlock(nn_mod.Module):
        def __init__(self, dim: int, cond_dim: int, dropout: float = 0.05) -> None:
            super().__init__()
            self.norm1 = nn_mod.LayerNorm(dim)
            self.fc1 = nn_mod.Linear(dim, dim)
            self.norm2 = nn_mod.LayerNorm(dim)
            self.fc2 = nn_mod.Linear(dim, dim)
            self.drop = nn_mod.Dropout(dropout)
            self.film = nn_mod.Linear(cond_dim, dim * 2)
            self.act = nn_mod.SiLU()

        def forward(self, x, cond):
            scale, shift = self.film(cond).chunk(2, dim=-1)
            h = self.fc1(self.act(self.norm1(x)))
            h = h * (1.0 + scale) + shift
            h = self.fc2(self.drop(self.act(self.norm2(h))))
            return x + h

    class ConditionalDiffusionChunkPolicy(nn_mod.Module):
        """FiLM-conditioned x0-prediction DDIM Diffusion Policy with zero-error anchor."""

        def __init__(self, obs_in_dim: int, hidden: int = 256, chunk_len: int = CHUNK) -> None:
            super().__init__()
            self.chunk_len = chunk_len
            self.action_dim = chunk_len * JOINT_DIM
            self.obs_enc = nn_mod.Sequential(
                nn_mod.Linear(obs_in_dim, hidden),
                nn_mod.LayerNorm(hidden),
                nn_mod.SiLU(),
                nn_mod.Linear(hidden, hidden),
                nn_mod.LayerNorm(hidden),
                nn_mod.SiLU(),
            )
            self.time_enc = nn_mod.Sequential(
                SinusoidalTimeEmb(64),
                nn_mod.Linear(64, hidden),
                nn_mod.SiLU(),
                nn_mod.Linear(hidden, hidden),
            )
            self.act_in = nn_mod.Linear(self.action_dim, hidden)
            self.blocks = nn_mod.ModuleList(
                [FiLMResBlock(hidden, hidden), FiLMResBlock(hidden, hidden), FiLMResBlock(hidden, hidden)]
            )
            self.out_head = nn_mod.Sequential(
                nn_mod.LayerNorm(hidden),
                nn_mod.SiLU(),
                nn_mod.Linear(hidden, self.action_dim),
            )
            self.grip_head = nn_mod.Sequential(
                nn_mod.LayerNorm(hidden),
                nn_mod.SiLU(),
                nn_mod.Linear(hidden, chunk_len),
            )

        def encode_obs(self, obs_norm):
            return self.obs_enc(obs_norm)

        def denoise_x0(self, noisy_chunk, t_idx, obs_emb, obs_zero_emb=None):
            B = noisy_chunk.shape[0]
            cond = obs_emb + self.time_enc(t_idx)
            h = self.act_in(noisy_chunk.reshape(B, self.action_dim))
            for blk in self.blocks:
                h = blk(h, cond)
            x0 = self.out_head(h).view(B, self.chunk_len, JOINT_DIM)
            if obs_zero_emb is not None:
                cond_z = obs_zero_emb + self.time_enc(t_idx)
                hz = self.act_in(torch_mod.zeros(B, self.action_dim, device=noisy_chunk.device, dtype=noisy_chunk.dtype))
                for blk in self.blocks:
                    hz = blk(hz, cond_z)
                x0 = x0 - self.out_head(hz).view(B, self.chunk_len, JOINT_DIM)
            return x0

        def predict_grip(self, obs_emb):
            return self.grip_head(obs_emb).unsqueeze(-1)

    return ConditionalDiffusionChunkPolicy


def train_diffusion_policy(
    dataset_path: Path,
    out_pt: Path,
    *,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    diff_steps: int = 20,
    hidden: int = 256,
    tactile_squash: bool = True,
) -> dict[str, Any]:
    """Train Conditional DDIM Diffusion Policy on CUDA (or CPU fallback)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(dataset_path)
    X = data["X"].astype(np.float32)
    YJ = data["YJ"].astype(np.float32)
    YG = data["YG"].astype(np.float32)
    M = data["M"].astype(np.float32)
    history = int(data["history"])
    chunk = int(data["chunk"])
    obs_dim = int(data["obs_dim"])
    if tactile_squash:
        X = squash_tactile_array(X, history=history, obs_dim=obs_dim)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    split = int(len(X) * 0.9)
    tr, va = perm[:split], perm[split:]

    x_mean = X[tr].mean(axis=0)
    x_std = np.maximum(X[tr].std(axis=0), 1e-2)
    Xn = (X - x_mean) / x_std

    # Normalize action chunks to unit-ish scale so diffusion noise has balanced SNR across joints
    act_scale = np.maximum(YJ[tr].std(axis=(0, 1)), 0.05).astype(np.float32)
    YJn = YJ / act_scale[None, None, :]

    x_mean_t = torch.from_numpy(x_mean).to(device)
    x_std_t = torch.from_numpy(x_std).to(device)
    act_scale_t = torch.from_numpy(act_scale).to(device)
    abar = torch.from_numpy(cosine_alpha_bar(diff_steps)).to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(Xn[tr]),
        torch.from_numpy(YJn[tr]),
        torch.from_numpy(YG[tr]),
        torch.from_numpy(M[tr]),
    )
    va_x = torch.from_numpy(Xn[va]).to(device)
    va_yj = torch.from_numpy(YJn[va]).to(device)
    va_yg = torch.from_numpy(YG[va]).to(device)
    va_m = torch.from_numpy(M[va]).to(device)
    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    ModelCls = _make_diffusion_model_class(nn, torch)
    model = ModelCls(X.shape[1], hidden=hidden, chunk_len=chunk).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _ddim_val_sample(vx, vxz, n_ddim: int = 5):
        obs_e = model.encode_obs(vx)
        obs_ze = model.encode_obs(vxz)
        grip_l = model.predict_grip(obs_e)
        step_ids = np.linspace(diff_steps - 1, 0, n_ddim, dtype=int).tolist()
        x_t = torch.zeros(vx.shape[0], chunk, JOINT_DIM, device=device)
        for i, t_val in enumerate(step_ids):
            t_vec = torch.full((vx.shape[0],), t_val, device=device, dtype=torch.long)
            x0_hat = model.denoise_x0(x_t, t_vec, obs_e, obs_ze)
            if i + 1 < len(step_ids):
                t_prev = step_ids[i + 1]
                ab_t = abar[t_val]
                ab_prev = abar[t_prev]
                eps_hat = (x_t - torch.sqrt(ab_t) * x0_hat) / torch.sqrt(1.0 - ab_t + 1e-8)
                x_t = torch.sqrt(ab_prev) * x0_hat + torch.sqrt(1.0 - ab_prev) * eps_hat
            else:
                x_t = x0_hat
        return x_t, grip_l

    t0 = time.perf_counter()
    best_val = float("inf")
    history_log: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        nb = 0
        for bx, byj, byg, bm in loader:
            bx, byj, byg, bm = bx.to(device), byj.to(device), byg.to(device), bm.to(device)
            bxz = _zero_err_clone(bx, x_mean_t, x_std_t, history, obs_dim)
            t_idx = torch.randint(0, diff_steps, (bx.shape[0],), device=device)
            ab = abar[t_idx].view(-1, 1, 1)
            eps = torch.randn_like(byj)
            noisy = torch.sqrt(ab) * byj + torch.sqrt(1.0 - ab) * eps

            opt.zero_grad(set_to_none=True)
            obs_e = model.encode_obs(bx)
            obs_ze = model.encode_obs(bxz)
            x0_pred = model.denoise_x0(noisy, t_idx, obs_e, obs_ze)
            g_logits = model.predict_grip(obs_e)

            w = bm.unsqueeze(-1)
            j_err = nn.functional.smooth_l1_loss(x0_pred, byj, reduction="none", beta=0.25)
            j_loss = (j_err * w).sum() / (w.sum() * JOINT_DIM + 1e-8)
            g_err = nn.functional.binary_cross_entropy_with_logits(g_logits, byg, reduction="none")
            g_loss = (g_err * w).sum() / (w.sum() + 1e-8)
            loss = j_loss + 0.15 * g_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_xz = _zero_err_clone(va_x, x_mean_t, x_std_t, history, obs_dim)
            x0_v, gl_v = _ddim_val_sample(va_x, va_xz, n_ddim=5)
            w = va_m.unsqueeze(-1)
            va_j = (nn.functional.smooth_l1_loss(x0_v, va_yj, reduction="none", beta=0.25) * w).sum() / (
                w.sum() * JOINT_DIM + 1e-8
            )
            va_g = (nn.functional.binary_cross_entropy_with_logits(gl_v, va_yg, reduction="none") * w).sum() / (
                w.sum() + 1e-8
            )
            va_loss_f = float((va_j + 0.15 * va_g).item())
            dq_rad_err = ((x0_v[:, 0, :] - va_yj[:, 0, :]) * act_scale_t).abs()
            mae_deg = float(torch.rad2deg(dq_rad_err).mean().item())
            grip_acc = float(((torch.sigmoid(gl_v[:, 0, 0]) > 0.5) == (va_yg[:, 0, 0] > 0.5)).float().mean().item())

        if va_loss_f < best_val:
            best_val = va_loss_f
            torch.save(
                {
                    "schema": "b601_diffusion_ddim_v1",
                    "state_dict": model.state_dict(),
                    "x_mean": x_mean,
                    "x_std": x_std,
                    "act_scale": act_scale,
                    "in_dim": int(X.shape[1]),
                    "hidden": hidden,
                    "chunk": chunk,
                    "history": history,
                    "obs_dim": obs_dim,
                    "diff_steps": diff_steps,
                    "tactile_squash": tactile_squash,
                    "val_loss": va_loss_f,
                    "joint_mae_deg": mae_deg,
                    "grip_acc": grip_acc,
                },
                out_pt,
            )

        if ep in (1, 10, 30, 60, epochs):
            row = {
                "epoch": ep,
                "train_loss": round(tr_loss / max(1, nb), 6),
                "val_loss": round(va_loss_f, 6),
                "step0_joint_mae_deg": round(mae_deg, 3),
                "step0_grip_acc": round(grip_acc, 4),
            }
            history_log.append(row)
            print(json.dumps(row), flush=True)

    summary = {
        "schema": "b601_diffusion_ddim_v1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "samples": int(len(X)),
        "epochs": epochs,
        "diff_steps": diff_steps,
        "train_s": round(time.perf_counter() - t0, 2),
        "best_val_loss": round(best_val, 6),
        "out_pt": str(out_pt),
        "history": history_log,
    }
    out_pt.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class DiffusionPolicyRunner:
    """Real-time deterministic 5-step DDIM Diffusion Policy runner for B601-RS."""

    name = "diffusion_ddim_multimodal"
    backend = "pytorch_ddim"
    binding = "torch_cpu"

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        ddim_steps: int = 5,
        temporal_ensemble: bool = False,
        decay: float = 0.5,
        close_thresh: float = 0.65,
        open_thresh: float = 0.35,
        max_contact_dq: float = 0.14,
    ) -> None:
        import torch
        import torch.nn as nn

        # Single-sample CPU inference suffers severe OpenMP thread spin overhead on Windows
        if torch.get_num_threads() > 2:
            torch.set_num_threads(1)

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if ckpt.get("schema") != "b601_diffusion_ddim_v1":
            raise ValueError(f"不兼容的 Diffusion 权重格式: {ckpt.get('schema')}")
        self.checkpoint_path = Path(checkpoint_path)
        self.x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
        self.act_scale = np.asarray(ckpt["act_scale"], dtype=np.float32)
        self.history = int(ckpt["history"])
        self.chunk = int(ckpt["chunk"])
        self.obs_dim = int(ckpt["obs_dim"])
        self.diff_steps = int(ckpt["diff_steps"])
        self.ddim_steps = max(1, min(self.diff_steps, int(ddim_steps)))
        self.tactile_squash = bool(ckpt.get("tactile_squash", True))
        self.temporal_ensemble = temporal_ensemble
        self.decay = decay
        self.close_thresh = close_thresh
        self.open_thresh = open_thresh
        self.max_contact_dq = max_contact_dq
        self.step_count: int = 0
        self.last_inference_us: float = 0.0

        self._torch = torch
        self._xm_t = torch.from_numpy(self.x_mean)
        self._xs_t = torch.from_numpy(self.x_std)
        self._abar = torch.from_numpy(cosine_alpha_bar(self.diff_steps))
        self._step_ids = np.linspace(self.diff_steps - 1, 0, self.ddim_steps, dtype=int).tolist()
        self._t_vecs = [torch.tensor([tv], dtype=torch.long) for tv in self._step_ids]

        ModelCls = _make_diffusion_model_class(nn, torch)
        self._model = ModelCls(int(ckpt["in_dim"]), hidden=int(ckpt["hidden"]), chunk_len=self.chunk)
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.eval()
        # Precompute time embeddings for the fixed DDIM schedule to cut per-tick overhead
        with torch.no_grad():
            self._time_embs = [self._model.time_enc(tv) for tv in self._t_vecs]
        self._zeros_act = torch.zeros(1, self.chunk * JOINT_DIM)
        self.reset()

    def reset(self) -> None:
        self._obs_buf: deque[np.ndarray] = deque(maxlen=self.history)
        self._future_dq: deque[np.ndarray] = deque(maxlen=self.chunk)
        self._future_p: deque[np.ndarray] = deque(maxlen=self.chunk)
        self._grip_closed = False
        self.step_count = 0
        self.last_inference_us = 0.0

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        t0 = time.perf_counter()
        self.step_count += 1
        vec_np, phase = build_multimodal_obs_vec(obs)
        self._obs_buf.append(vec_np)
        while len(self._obs_buf) < self.history:
            self._obs_buf.appendleft(vec_np.copy())

        stacked = np.concatenate(list(self._obs_buf), axis=0)
        if self.tactile_squash:
            stacked = squash_tactile_array(stacked, history=self.history, obs_dim=self.obs_dim)
        xn = (stacked - self.x_mean) / self.x_std
        tx = self._torch.from_numpy(xn).unsqueeze(0)
        txz = _zero_err_clone(tx, self._xm_t, self._xs_t, self.history, self.obs_dim)

        with self._torch.no_grad():
            both_obs = self._torch.cat([tx, txz], dim=0)
            both_emb = self._model.encode_obs(both_obs)
            g_logits = self._model.predict_grip(both_emb[:1])
            p_arr = self._torch.sigmoid(g_logits[0, :, 0]).numpy()

            # Deterministic DDIM sampling from zero-mean latent with batched zero-error anchor
            x_t = self._torch.zeros(1, self.chunk, JOINT_DIM)
            for i, t_val in enumerate(self._step_ids):
                cond_pair = both_emb + self._time_embs[i]
                act_pair = self._torch.cat([x_t.reshape(1, -1), self._zeros_act], dim=0)
                h = self._model.act_in(act_pair)
                for blk in self._model.blocks:
                    h = blk(h, cond_pair)
                out_pair = self._model.out_head(h).view(2, self.chunk, JOINT_DIM)
                x0_hat = out_pair[0:1] - out_pair[1:2]
                if i + 1 < len(self._step_ids):
                    t_prev = self._step_ids[i + 1]
                    ab_t = self._abar[t_val]
                    ab_prev = self._abar[t_prev]
                    eps_hat = (x_t - self._torch.sqrt(ab_t) * x0_hat) / self._torch.sqrt(1.0 - ab_t + 1e-8)
                    x_t = self._torch.sqrt(ab_prev) * x0_hat + self._torch.sqrt(1.0 - ab_prev) * eps_hat
                else:
                    x_t = x0_hat
            dq_arr = x_t[0].numpy() * self.act_scale[None, :]

        if self.temporal_ensemble:
            self._future_dq.append(dq_arr)
            self._future_p.append(p_arr)
            num_dq = np.zeros(JOINT_DIM, dtype=np.float32)
            num_p = 0.0
            den = 0.0
            n_h = len(self._future_dq)
            for idx in range(n_h):
                age = (n_h - 1) - idx
                if age < self.chunk:
                    w = self.decay ** age
                    num_dq += w * self._future_dq[idx][age]
                    num_p += w * float(self._future_p[idx][age])
                    den += w
            dq = num_dq / max(den, 1e-8)
            p_close = num_p / max(den, 1e-8)
        else:
            dq = dq_arr[0]
            p_close = float(p_arr[0])

        if not self._grip_closed and p_close >= self.close_thresh:
            self._grip_closed = True
        elif self._grip_closed and p_close <= self.open_thresh:
            self._grip_closed = False

        grip_val = 0.85 if self._grip_closed else 0.0
        normal = obs.get("observation.normal_n")
        if self._grip_closed and normal is not None and min(float(normal[0]), float(normal[1])) < 1.5:
            grip_val = 0.96

        if normal is not None and (self._grip_closed or bool(obs.get("observation.grasped", False))):
            dq = np.clip(dq, -self.max_contact_dq, self.max_contact_dq)

        q_cur = np.asarray(obs["observation.state"][:6], dtype=np.float64)
        q_next = (q_cur + dq.astype(np.float64)).tolist()
        self.last_inference_us = (time.perf_counter() - t0) * 1e6
        return q_next + [grip_val], phase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("b601_studio/logs/diffusion_contact.pt"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--diff-steps", type=int, default=20)
    args = ap.parse_args()
    print(
        json.dumps(
            train_diffusion_policy(
                args.train, args.out, epochs=args.epochs, batch_size=args.batch, diff_steps=args.diff_steps
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

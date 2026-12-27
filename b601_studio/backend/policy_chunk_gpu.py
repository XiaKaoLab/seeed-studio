"""Generate hard B601-RS action-chunking dataset locally and train on remote GPU (PyTorch).

Local usage (build dataset):
    python -m b601_studio.backend.policy_chunk_gpu --build-dataset b601_studio/logs/chunk_dataset_hard.npz

Remote GPU usage (on 食品服务器):
    CUDA_VISIBLE_DEVICES=5 ~/miniconda3/envs/yolo/bin/python policy_chunk_gpu.py \
        --train chunk_dataset_hard.npz --out chunk_policy.pt --epochs 120 --batch 256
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


OBS_DIM = 10      # [q1..q6, dx, dy, dz, close_intent]
ACT_DIM = 7       # [dq1..dq6 (delta), grip]
HISTORY = 3       # lagged observation stack for pipeline-delay robustness
CHUNK = 4         # action-chunking horizon


def build_dataset(out_path: Path, n_episodes: int = 240, seed: int = 2026) -> dict[str, Any]:
    from .config import PRESET_POSES
    from .kinematics.solver import B601Kinematics
    from .kinematics.urdf_model import load_b601_urdf
    from .policy_eval import _sample_tasks
    from .policy_runner import ClosedLoopVisualServoPolicy
    from .policy_trainer import tracking_input

    rng = np.random.default_rng(seed)
    kin = B601Kinematics(load_b601_urdf())
    expert = ClosedLoopVisualServoPolicy(kin)

    tasks_id = _sample_tasks(rng, n_episodes // 2, ood=False)
    tasks_ood = _sample_tasks(rng, n_episodes - n_episodes // 2, ood=True)
    all_tasks = tasks_id + tasks_ood

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    t0 = time.perf_counter()
    for ep_idx, (obj_init, place) in enumerate(all_tasks):
        q = list(PRESET_POSES["home"]["joints"])
        obj = list(obj_init)
        carrying = False
        servo_alpha = float(rng.uniform(0.32, 0.70))
        max_step = float(rng.uniform(0.10, 0.18))
        pos_noise = float(rng.uniform(0.0, 0.012))
        q_noise = float(rng.uniform(0.0, 0.016))
        delay_steps = int(rng.integers(0, 4))
        bump_step = int(rng.integers(8, 22)) if rng.random() < 0.75 else -1
        bump_mag = float(rng.uniform(0.08, 0.28))
        drift_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        drift_mag = float(rng.uniform(0.0, 0.028))

        obs_buf: deque[np.ndarray] = deque(maxlen=HISTORY)
        ep_obs: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []

        for step in range(1, 95):
            if not carrying and step == 5 and drift_mag > 0:
                obj[0] = float(np.clip(obj[0] + drift_mag * math.cos(drift_ang), 0.18, 0.45))
                obj[1] = float(np.clip(obj[1] + drift_mag * math.sin(drift_ang), -0.28, 0.22))
            if step == bump_step:
                q[0] += float(rng.uniform(-bump_mag, bump_mag))
                q[1] += float(rng.uniform(-bump_mag * 0.7, bump_mag * 0.7))
                q[2] += float(rng.uniform(-bump_mag * 0.7, bump_mag * 0.7))

            tcp = kin.forward_kinematics(q[:6]).tcp_xyz
            # Expert oracle on true state
            obs_true = {
                "observation.state": q,
                "observation.tcp_xyz_m": tcp,
                "observation.object_xyz_m": obj,
                "observation.place_xyz_m": place,
                "observation.grasped": carrying,
            }
            act_exp, phase = expert.predict(obs_true)
            # Noisy/delayed student observation
            q_seen = [q[i] + (float(rng.normal(0.0, q_noise)) if i < 6 else 0.0) for i in range(7)]
            obj_seen = [
                obj[0] + float(rng.normal(0.0, pos_noise)),
                obj[1] + float(rng.normal(0.0, pos_noise)),
                obj[2],
            ]
            obs_noisy = {
                "observation.state": q_seen,
                "observation.tcp_xyz_m": tcp,
                "observation.object_xyz_m": obj_seen,
                "observation.place_xyz_m": place,
                "observation.grasped": carrying,
            }
            vec_np = np.asarray(tracking_input(obs_noisy)[0], dtype=np.float32)
            obs_buf.append(vec_np)
            while len(obs_buf) < HISTORY:
                obs_buf.appendleft(vec_np.copy())

            stacked = np.concatenate(list(obs_buf), axis=0)  # (HISTORY * OBS_DIM,)
            delta_act = np.zeros(ACT_DIM, dtype=np.float32)
            delta_act[:6] = np.asarray(act_exp[:6], dtype=np.float32) - np.asarray(q[:6], dtype=np.float32)
            delta_act[6] = float(act_exp[6])
            ep_obs.append(stacked)
            ep_act.append(delta_act)

            # Mix small probability of delay/noise execution jitter to broaden state coverage
            if delay_steps > 0 and step <= delay_steps:
                q_cmd = q
            else:
                q_cmd = act_exp
            for i in range(6):
                d = servo_alpha * (float(q_cmd[i]) - q[i])
                d = max(-max_step, min(max_step, d))
                q[i] += d
            q[6] = float(np.clip(q_cmd[6], 0.0, 1.0))

            if not carrying and phase == "GRASP":
                tcp_a = kin.forward_kinematics(q[:6]).tcp_xyz
                if math.dist(tcp_a[:2], obj[:2]) <= 0.045 and abs(tcp_a[2] - max(0.045, obj[2])) <= 0.045:
                    carrying = True
            elif carrying and phase == "RELEASE":
                break

        T = len(ep_obs)
        for t in range(T):
            chunk = np.zeros((CHUNK, ACT_DIM), dtype=np.float32)
            mask = np.zeros((CHUNK,), dtype=np.float32)
            for k in range(CHUNK):
                idx = min(T - 1, t + k)
                chunk[k] = ep_act[idx]
                mask[k] = 1.0 if (t + k < T) else 0.25
            xs.append(ep_obs[t])
            ys.append(chunk)
            masks.append(mask)

    X = np.stack(xs, axis=0)
    Y = np.stack(ys, axis=0)
    M = np.stack(masks, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, Y=Y, M=M, history=HISTORY, chunk=CHUNK, obs_dim=OBS_DIM, act_dim=ACT_DIM)
    meta = {
        "episodes": len(all_tasks),
        "samples": int(len(X)),
        "x_shape": list(X.shape),
        "y_shape": list(Y.shape),
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "build_s": round(time.perf_counter() - t0, 2),
    }
    return meta


def train_gpu(dataset_path: Path, out_pt: Path, epochs: int = 120, batch_size: int = 256, lr: float = 1e-3) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(dataset_path)
    X = data["X"].astype(np.float32)
    Y = data["Y"].astype(np.float32)
    M = data["M"].astype(np.float32)
    chunk = int(data["chunk"])
    act_dim = int(data["act_dim"])

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    split = int(len(X) * 0.9)
    tr, va = perm[:split], perm[split:]

    x_mean = X[tr].mean(axis=0)
    x_std = np.maximum(X[tr].std(axis=0), 1e-2)
    Xn = (X - x_mean) / x_std

    tr_ds = TensorDataset(torch.from_numpy(Xn[tr]), torch.from_numpy(Y[tr]), torch.from_numpy(M[tr]))
    va_x = torch.from_numpy(Xn[va]).to(device)
    va_y = torch.from_numpy(Y[va]).to(device)
    va_m = torch.from_numpy(M[va]).to(device)
    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    class ResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.05) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
                nn.Dropout(dropout),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)

    class ChunkPolicyNet(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 256, chunk_len: int = 4, out_dim: int = 7) -> None:
            super().__init__()
            self.chunk_len = chunk_len
            self.out_dim = out_dim
            self.stem = nn.Linear(in_dim, hidden)
            self.blocks = nn.Sequential(ResBlock(hidden), ResBlock(hidden), ResBlock(hidden))
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, chunk_len * out_dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.blocks(self.stem(x))
            return self.head(h).view(-1, self.chunk_len, self.out_dim)

    model = ChunkPolicyNet(X.shape[1], hidden=256, chunk_len=chunk, out_dim=act_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def weighted_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Higher weight on step-0 immediate action + joint tracking accuracy
        err = nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=0.05)
        w = mask.unsqueeze(-1)
        return (err * w).sum() / (w.sum() * pred.shape[-1] + 1e-8)

    t0 = time.perf_counter()
    best_val = float("inf")
    history: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_b = 0
        for bx, by, bm in loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            opt.zero_grad(set_to_none=True)
            loss = weighted_loss(model(bx), by, bm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            pred = model(va_x)
            va_loss = float(weighted_loss(pred, va_y, va_m).item())
            joint_mae_deg = float(torch.rad2deg((pred[:, 0, :6] - va_y[:, 0, :6]).abs()).mean().item())
            grip_acc = float(((pred[:, 0, 6] > 0.5) == (va_y[:, 0, 6] > 0.5)).float().mean().item())

        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "x_mean": x_mean,
                    "x_std": x_std,
                    "in_dim": int(X.shape[1]),
                    "hidden": 256,
                    "chunk": chunk,
                    "act_dim": act_dim,
                    "history": int(data["history"]),
                    "val_loss": va_loss,
                    "joint_mae_deg": joint_mae_deg,
                    "grip_acc": grip_acc,
                },
                out_pt,
            )

        if ep in (1, 10, 30, 60, 90, epochs):
            row = {
                "epoch": ep,
                "train_loss": round(tr_loss / max(1, n_b), 6),
                "val_loss": round(va_loss, 6),
                "step0_joint_mae_deg": round(joint_mae_deg, 3),
                "step0_grip_acc": round(grip_acc, 4),
            }
            history.append(row)
            print(json.dumps(row), flush=True)

    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "samples": int(len(X)),
        "epochs": epochs,
        "train_s": round(time.perf_counter() - t0, 2),
        "best_val_loss": round(best_val, 6),
        "out_pt": str(out_pt),
        "history": history,
    }
    out_pt.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class ChunkPolicyRunner:
    """Closed-loop inference wrapper for a trained ChunkPolicyNet with optional temporal ensembling."""

    name = "chunk_policy_gpu"

    def __init__(self, checkpoint_path: Path, *, temporal_ensemble: bool = True, decay: float = 0.5) -> None:
        import torch
        import torch.nn as nn

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
        self.history = int(ckpt["history"])
        self.chunk = int(ckpt["chunk"])
        self.act_dim = int(ckpt["act_dim"])
        self.temporal_ensemble = temporal_ensemble
        self.decay = decay
        hidden = int(ckpt["hidden"])
        in_dim = int(ckpt["in_dim"])

        class ResBlock(nn.Module):
            def __init__(self, dim: int, dropout: float = 0.05) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.SiLU(),
                    nn.Linear(dim, dim),
                    nn.Dropout(dropout),
                    nn.LayerNorm(dim),
                    nn.SiLU(),
                    nn.Linear(dim, dim),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.net(x)

        chunk_len = self.chunk
        out_dim = self.act_dim

        class ChunkPolicyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stem = nn.Linear(in_dim, hidden)
                self.blocks = nn.Sequential(ResBlock(hidden), ResBlock(hidden), ResBlock(hidden))
                self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, chunk_len * out_dim))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.blocks(self.stem(x))
                return self.head(h).view(-1, chunk_len, out_dim)

        self._torch = torch
        self._model = ChunkPolicyNet()
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.eval()
        self.reset()

    def reset(self) -> None:
        self._obs_buf: deque[np.ndarray] = deque(maxlen=self.history)
        self._future: deque[np.ndarray] = deque(maxlen=self.chunk)

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        from .policy_trainer import tracking_input

        vec, phase = tracking_input(obs)
        vec_np = np.asarray(vec, dtype=np.float32)
        self._obs_buf.append(vec_np)
        while len(self._obs_buf) < self.history:
            self._obs_buf.appendleft(vec_np.copy())

        stacked = np.concatenate(list(self._obs_buf), axis=0)
        xn = (stacked - self.x_mean) / self.x_std
        with self._torch.no_grad():
            pred = self._model(self._torch.from_numpy(xn).unsqueeze(0))[0].numpy()

        # Store predicted chunk for temporal ensembling across overlapping horizons
        if self.temporal_ensemble:
            self._future.append(pred)
            num = np.zeros(self.act_dim, dtype=np.float32)
            den = 0.0
            n_hist = len(self._future)
            for idx, ch in enumerate(self._future):
                age = (n_hist - 1) - idx
                if age < self.chunk:
                    w = self.decay ** age
                    num += w * ch[age]
                    den += w
            delta = num / max(den, 1e-8)
        else:
            delta = pred[0]

        q_cur = np.asarray(obs["observation.state"][:6], dtype=np.float64)
        q_next = (q_cur + delta[:6].astype(np.float64)).tolist()
        grip = float(np.clip(delta[6], 0.0, 1.0))
        return q_next + [grip], phase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dataset", type=Path)
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--out", type=Path, default=Path("chunk_policy.pt"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    if args.build_dataset:
        print(json.dumps(build_dataset(args.build_dataset, n_episodes=args.episodes), indent=2))
    elif args.train:
        print(json.dumps(train_gpu(args.train, args.out, epochs=args.epochs, batch_size=args.batch), indent=2))
    else:
        ap.error("Specify --build-dataset or --train")


if __name__ == "__main__":
    main()

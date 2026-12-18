# B601-RS closed-loop simulation policy deployment.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""RFF behavior cloning on six joints, Cartesian tracking error and grip intent."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .rust_bridge import NativeRff128
from .config import PRESET_POSES
from .kinematics import B601Kinematics
from .policy_runner import ClosedLoopVisualServoPolicy


def _features(X: np.ndarray, mean: np.ndarray, scale: np.ndarray,
          projection: np.ndarray, bias: np.ndarray) -> np.ndarray:
    # Subtract the zero-error features so a settled arm holds its pose.
    xn = (X - mean) / scale
    base = xn[:, :6] @ projection[:6] + bias
    delta = xn[:, 6:9] @ projection[6:9]
    rff = (np.cos(base + delta) - np.cos(base)) * np.sqrt(2 / projection.shape[1])
    return np.column_stack((rff, xn[:, 6:10]))

class UltraFastRffPolicy:
    """RFF inference with a native 128-feature path and NumPy fallback."""

    def __init__(
        self,
        W_rff: np.ndarray,
        b_rff: np.ndarray,
        weights: np.ndarray,
        x_mean: np.ndarray,
        x_std: np.ndarray,
    ) -> None:
        self.W_rff = W_rff
        self.b_rff = b_rff
        self.weights = weights
        self.x_mean = x_mean
        self.x_std = x_std
        self._native: NativeRff128 | None = None
        if (W_rff.shape == (10, 128) and b_rff.shape == (128,) and weights.shape == (132, 7)
                and x_mean.shape == x_std.shape == (10,)):
            arrays = (x_mean, x_std, W_rff[:9], b_rff, weights)
            packed = b"".join(np.asarray(a, dtype=np.float64).tobytes() for a in arrays)
            try:
                self._native = NativeRff128(packed)
                self.backend = "rust_rff"
                self.binding = self._native.tracking.binding
            except (OSError, AttributeError):
                pass  # Unbuilt or pre-v3 library.
        self.reset()

    name = "rff_bc"
    backend = "numpy_rff"
    binding = "numpy"

    def reset(self) -> None:
        self.step_count = 0
        self.last_inference_us = 0.0

    def predict(self, obs: dict[str, Any]) -> tuple[list[float], str]:
        started = time.perf_counter()
        if self._native is not None:
            action, phase = self._native.tracking.predict(obs)
        else:
            vector, phase = tracking_input(obs)
            action = self.predict_one(vector)
        self.step_count += 1
        self.last_inference_us = (time.perf_counter() - started) * 1e6
        return action, phase

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        action = _features(X, self.x_mean, self.x_std, self.W_rff, self.b_rff) @ self.weights
        action[:, :6] += X[:, :6]
        return action

    def predict_one(self, obs_vec: list[float]) -> list[float]:
        if self._native is not None:
            return self._native.predict(obs_vec)
        x = np.asarray(obs_vec, dtype=np.float64).reshape(1, -1)
        y = self.predict_batch(x)[0]
        return [float(v) for v in y]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "b601_rff_tracking_v3",
            "W_rff": self.W_rff.tolist(),
            "b_rff": self.b_rff.tolist(),
            "weights": self.weights.tolist(),
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "UltraFastRffPolicy":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "b601_rff_tracking_v3":
            raise ValueError("旧版 RFF 权重需要重新训练")
        return cls(
            W_rff=np.asarray(data["W_rff"], dtype=np.float64),
            b_rff=np.asarray(data["b_rff"], dtype=np.float64),
            weights=np.asarray(data["weights"], dtype=np.float64),
            x_mean=np.asarray(data["x_mean"], dtype=np.float64),
            x_std=np.asarray(data["x_std"], dtype=np.float64),
        )


def tracking_input(obs: dict[str, Any]) -> tuple[list[float], str]:
    carrying = bool(obs["observation.grasped"])
    goal = obs["observation.place_xyz_m" if carrying else "observation.object_xyz_m"]
    x, y, z = obs["observation.tcp_xyz_m"]
    dx, dy, dz = goal[0] - x, goal[1] - y, max(0.045, goal[2]) - z
    if math.hypot(dx, dy) > 0.035:
        phase = "CARRY_TO_PLACE" if carrying else "TRACK_ABOVE"
        dz += 0.085
    elif abs(dz) > 0.025:
        phase = "LOWER_PLACE" if carrying else "DESCEND"
    else:
        phase = "RELEASE" if carrying else "GRASP"
    close = phase in ("GRASP", "CARRY_TO_PLACE", "LOWER_PLACE")
    return list(obs["observation.state"][:6]) + [dx, dy, dz, float(close)], phase


def _samples(kin: B601Kinematics, episodes_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    expert = ClosedLoopVisualServoPolicy(kin)
    rng = np.random.default_rng(42)
    inputs: list[list[float]] = []
    actions: list[list[float]] = []
    for fp in sorted(episodes_dir.glob("episode_*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "_meta" in row:
                continue
            action = row["action"][:7]
            if "observation.object_xyz_m" in row and "observation.place_xyz_m" in row:
                vector, _ = tracking_input(row)
            else:
                # Legacy recordings have no object pose. Recover the commanded TCP displacement.
                target = kin.forward_kinematics(action[:6]).tcp_xyz
                error = [(a-b)/0.35 for a,b in zip(target, row["observation.tcp_xyz_m"])]
                vector = row["observation.state"][:6] + error + [float(action[6] > 0.5)]
            inputs.append(vector)
            actions.append(action)
    recorded = len(inputs)
    if recorded < 20:
        for _ in range(12):
            obj = [rng.uniform(0.25, 0.39), rng.uniform(-0.19, 0.04), 0.055]
            place = [rng.uniform(0.21, 0.30), rng.uniform(0.13, 0.22), 0.055]
            q = list(PRESET_POSES["home"]["joints"])
            carrying = False
            for _ in range(35):
                tcp = kin.forward_kinematics(q[:6]).tcp_xyz
                obs = {"observation.state": q, "observation.tcp_xyz_m": tcp,
                       "observation.object_xyz_m": obj, "observation.place_xyz_m": place,
                       "observation.grasped": carrying}
                q, phase = expert.predict(obs)
                inputs.append(tracking_input(obs)[0])
                actions.append(q)
                if phase == "RELEASE":
                    break
                carrying = carrying or phase == "GRASP"
    return np.asarray(inputs, dtype=float), np.asarray(actions, dtype=float), recorded


def train_fast_imitation_policy(
    kin: B601Kinematics,
    episodes_dir: Path,
    save_path: Path,
    n_features: int = 128,
    ridge_lambda: float = 1e-2,
) -> tuple[UltraFastRffPolicy, dict[str, Any]]:
    """Train a nonlinear 7-DOF imitation policy in milliseconds using RFF + Cholesky Ridge."""
    started = time.perf_counter()
    X, Y, recorded = _samples(kin, episodes_dir)
    if X.shape[1:] != (10,) or Y.shape[1:] != (7,) or not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("无效的示范观测或动作")
    source = "lerobot_episodes" if recorded == len(X) else ("hybrid" if recorded else "pbvs_expert_synthetic")
    t0 = time.perf_counter()
    split = int(len(X) * 0.8)
    mean = X[:split].mean(axis=0)
    mean[6:] = 0
    scale = np.maximum(X[:split].std(axis=0), 0.25)
    scale[6:] = [0.20, 0.20, 0.20, 1.0]
    rng = np.random.default_rng(7)
    projection = rng.normal(0, 0.28, (10, n_features))
    bias = rng.uniform(0, 2*np.pi, n_features)
    phi = _features(X[:split], mean, scale, projection, bias)
    targets = Y[:split].copy()
    targets[:, :6] -= X[:split, :6]
    gram = phi.T @ phi + ridge_lambda * np.eye(phi.shape[1])
    lower = np.linalg.cholesky(gram)
    weights = np.linalg.solve(lower.T, np.linalg.solve(lower, phi.T @ targets))
    train_ms = (time.perf_counter() - t0) * 1000
    policy = UltraFastRffPolicy(projection, bias, weights, mean, scale)
    preds = policy.predict_batch(X[split:])
    val_mae_deg = float(np.degrees(np.mean(np.abs(preds[:, :6] - Y[split:, :6]))))
    if not math.isfinite(val_mae_deg) or not np.isfinite(policy.weights).all():
        raise ValueError("RFF 训练出现非有限值")
    temp = save_path.with_suffix(".tmp")
    policy.save(temp)
    temp.replace(save_path)
    n_samples = len(X)
    metrics = {
        "total_ms": round((time.perf_counter() - started) * 1000, 3),
        "train_ms": round(train_ms, 3),
        "samples": int(n_samples),
        "n_features": int(n_features),
        "source": source,
        "val_mae_deg": round(val_mae_deg, 3),
        "model_path": str(save_path),
    }
    return policy, metrics

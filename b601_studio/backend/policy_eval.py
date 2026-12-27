"""Closed-loop simulation benchmark and DAgger trainer for B601-RS RFF policies.

Evaluates policies purely in simulation (never accesses physical hardware):
- Held-out randomized kinematic pick-and-place rollouts (in-distribution & OOD)
- Multi-round DAgger aggregation keeping the 128-feature b601_rff_tracking_v3 format
  so trained weights remain drop-in compatible with the native Rust PyO3 kernel.
- Optional MuJoCo ContactScene friction/mass robustness sweep.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .config import PRESET_POSES
from .kinematics import B601Kinematics
from .policy_runner import ClosedLoopVisualServoPolicy
from .policy_trainer import UltraFastRffPolicy, _features, tracking_input


def _sample_tasks(
    rng: np.random.Generator,
    n_tasks: int,
    *,
    ood: bool = False,
) -> list[tuple[list[float], list[float]]]:
    tasks: list[tuple[list[float], list[float]]] = []
    for _ in range(n_tasks):
        if ood:
            obj = [float(rng.uniform(0.20, 0.44)), float(rng.uniform(-0.26, 0.10)), 0.055]
            place = [float(rng.uniform(0.18, 0.36)), float(rng.uniform(0.08, 0.28)), 0.055]
        else:
            obj = [float(rng.uniform(0.25, 0.39)), float(rng.uniform(-0.19, 0.04)), 0.055]
            place = [float(rng.uniform(0.21, 0.30)), float(rng.uniform(0.13, 0.22)), 0.055]
        tasks.append((obj, place))
    return tasks


def rollout_kinematic_policy(
    kin: B601Kinematics,
    policy: Any,
    tasks: list[tuple[list[float], list[float]]],
    *,
    max_steps: int = 50,
    success_tol_m: float = 0.045,
    collect_expert: ClosedLoopVisualServoPolicy | None = None,
) -> tuple[dict[str, Any], list[list[float]], list[list[float]]]:
    """Roll out a policy closed-loop on kinematic pick-and-place tasks."""
    picked = 0
    succeeded = 0
    place_errors_mm: list[float] = []
    steps_list: list[int] = []
    latencies_us: list[float] = []
    agg_x: list[list[float]] = []
    agg_y: list[list[float]] = []

    for obj, place in tasks:
        q = list(PRESET_POSES["home"]["joints"])
        carrying = False
        task_picked = False
        task_done = False
        step = 0
        for step in range(1, max_steps + 1):
            tcp = kin.forward_kinematics(q[:6]).tcp_xyz
            obs = {
                "observation.state": q,
                "observation.tcp_xyz_m": tcp,
                "observation.object_xyz_m": obj,
                "observation.place_xyz_m": place,
                "observation.grasped": carrying,
            }
            if collect_expert is not None:
                vec, _ = tracking_input(obs)
                expert_action, _ = collect_expert.predict(obs)
                agg_x.append(vec)
                agg_y.append(expert_action)

            t0 = time.perf_counter()
            q_cmd, phase = policy.predict(obs)
            latencies_us.append((time.perf_counter() - t0) * 1e6)

            if not all(math.isfinite(v) for v in q_cmd):
                break
            q = [float(v) for v in q_cmd[:7]]

            if not carrying and phase == "GRASP":
                tcp_after = kin.forward_kinematics(q[:6]).tcp_xyz
                dist = math.dist(tcp_after[:2], obj[:2])
                if dist <= success_tol_m and abs(tcp_after[2] - max(0.045, obj[2])) <= success_tol_m:
                    carrying = True
                    task_picked = True
            elif carrying and phase == "RELEASE":
                tcp_after = kin.forward_kinematics(q[:6]).tcp_xyz
                err_m = math.dist(tcp_after[:2], place[:2])
                place_errors_mm.append(err_m * 1000.0)
                task_done = err_m <= success_tol_m
                break

        if task_picked:
            picked += 1
        if task_done:
            succeeded += 1
        steps_list.append(step)

    n = max(1, len(tasks))
    lat_arr = np.asarray(latencies_us, dtype=float) if latencies_us else np.zeros(1)
    summary = {
        "tasks": len(tasks),
        "pick_rate": round(picked / n, 4),
        "success_rate": round(succeeded / n, 4),
        "mean_place_error_mm": round(float(np.mean(place_errors_mm)), 2) if place_errors_mm else None,
        "max_place_error_mm": round(float(np.max(place_errors_mm)), 2) if place_errors_mm else None,
        "mean_steps": round(float(np.mean(steps_list)), 2),
        "inference_p50_us": round(float(np.percentile(lat_arr, 50)), 2),
        "inference_p99_us": round(float(np.percentile(lat_arr, 99)), 2),
    }
    return summary, agg_x, agg_y


def _fit_rff(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    n_features: int = 128,
    ridge_lambda: float = 1e-2,
    rff_sigma: float = 0.28,
    seed: int = 7,
) -> tuple[UltraFastRffPolicy, float]:
    t0 = time.perf_counter()
    mean = X.mean(axis=0)
    mean[6:] = 0.0
    scale = np.maximum(X.std(axis=0), 0.25)
    scale[6:] = [0.20, 0.20, 0.20, 1.0]
    rng = np.random.default_rng(seed)
    projection = rng.normal(0.0, rff_sigma, (10, n_features))
    bias = rng.uniform(0.0, 2.0 * np.pi, n_features)
    phi = _features(X, mean, scale, projection, bias)
    targets = Y.copy()
    targets[:, :6] -= X[:, :6]
    gram = phi.T @ phi + ridge_lambda * np.eye(phi.shape[1])
    lower = np.linalg.cholesky(gram)
    weights = np.linalg.solve(lower.T, np.linalg.solve(lower, phi.T @ targets))
    train_ms = (time.perf_counter() - t0) * 1000.0
    return UltraFastRffPolicy(projection, bias, weights, mean, scale), train_ms


def _collect_expert_demos(
    kin: B601Kinematics,
    expert: ClosedLoopVisualServoPolicy,
    tasks: list[tuple[list[float], list[float]]],
    *,
    max_steps: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[list[float]] = []
    ys: list[list[float]] = []
    for obj, place in tasks:
        q = list(PRESET_POSES["home"]["joints"])
        carrying = False
        for _ in range(max_steps):
            tcp = kin.forward_kinematics(q[:6]).tcp_xyz
            obs = {
                "observation.state": q,
                "observation.tcp_xyz_m": tcp,
                "observation.object_xyz_m": obj,
                "observation.place_xyz_m": place,
                "observation.grasped": carrying,
            }
            q, phase = expert.predict(obs)
            xs.append(tracking_input(obs)[0])
            ys.append(q)
            if phase == "RELEASE":
                break
            carrying = carrying or phase == "GRASP"
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def train_dagger_rff_policy(
    kin: B601Kinematics,
    *,
    init_demos: int = 12,
    dagger_rounds: int = 3,
    demos_per_round: int = 12,
    n_features: int = 128,
    ridge_lambda: float = 1e-2,
    rff_sigma: float = 0.28,
    seed: int = 42,
    save_path: Path | None = None,
) -> tuple[UltraFastRffPolicy, list[dict[str, Any]]]:
    """Train a 128-feature RFF policy with iterative on-policy DAgger corrections."""
    rng = np.random.default_rng(seed)
    expert = ClosedLoopVisualServoPolicy(kin)
    init_tasks = _sample_tasks(rng, init_demos, ood=False)
    X, Y = _collect_expert_demos(kin, expert, init_tasks)
    policy, train_ms = _fit_rff(
        X, Y, n_features=n_features, ridge_lambda=ridge_lambda, rff_sigma=rff_sigma
    )
    history: list[dict[str, Any]] = [
        {"round": 0, "samples": int(len(X)), "train_ms": round(train_ms, 3)}
    ]
    for rnd in range(1, dagger_rounds + 1):
        round_tasks = _sample_tasks(rng, demos_per_round, ood=(rnd == dagger_rounds))
        stats, ax, ay = rollout_kinematic_policy(
            kin, policy, round_tasks, max_steps=45, collect_expert=expert
        )
        if ax:
            X = np.vstack([X, np.asarray(ax, dtype=float)])
            Y = np.vstack([Y, np.asarray(ay, dtype=float)])
        policy, train_ms = _fit_rff(
            X, Y, n_features=n_features, ridge_lambda=ridge_lambda, rff_sigma=rff_sigma
        )
        history.append(
            {
                "round": rnd,
                "samples": int(len(X)),
                "train_ms": round(train_ms, 3),
                "rollout_success_rate": stats["success_rate"],
                "rollout_pick_rate": stats["pick_rate"],
            }
        )
    if save_path is not None:
        policy.save(save_path)
    return policy, history


def run_benchmark(
    kin: B601Kinematics,
    *,
    eval_tasks_n: int = 30,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare Expert, BC-12, BC-48, and DAgger-RFF on held-out ID & OOD tasks."""
    eval_rng = np.random.default_rng(seed)
    id_tasks = _sample_tasks(eval_rng, eval_tasks_n, ood=False)
    ood_tasks = _sample_tasks(eval_rng, eval_tasks_n, ood=True)
    expert = ClosedLoopVisualServoPolicy(kin)

    demo_rng = np.random.default_rng(42)
    X12, Y12 = _collect_expert_demos(kin, expert, _sample_tasks(demo_rng, 12))
    bc12, t12 = _fit_rff(X12, Y12, n_features=128, ridge_lambda=1e-2, rff_sigma=0.28)

    demo_rng48 = np.random.default_rng(42)
    X48, Y48 = _collect_expert_demos(kin, expert, _sample_tasks(demo_rng48, 48))
    bc48, t48 = _fit_rff(X48, Y48, n_features=128, ridge_lambda=1e-2, rff_sigma=0.28)

    dagger, dagger_hist = train_dagger_rff_policy(
        kin, init_demos=12, dagger_rounds=3, demos_per_round=12,
        n_features=128, ridge_lambda=5e-3, rff_sigma=0.35, seed=42,
    )

    results: dict[str, Any] = {}
    for label, pol, meta in (
        ("expert", expert, {"backend": expert.backend, "binding": expert.binding}),
        ("bc_12", bc12, {"samples": len(X12), "train_ms": round(t12, 3), "binding": bc12.binding}),
        ("bc_48", bc48, {"samples": len(X48), "train_ms": round(t48, 3), "binding": bc48.binding}),
        ("dagger_rff", dagger, {"history": dagger_hist, "binding": dagger.binding}),
    ):
        id_res, _, _ = rollout_kinematic_policy(kin, pol, id_tasks)
        ood_res, _, _ = rollout_kinematic_policy(kin, pol, ood_tasks)
        results[label] = {"meta": meta, "in_dist": id_res, "ood": ood_res}
    return results


def eval_mujoco_contact_sweep(
    masses_kg: list[float] | None = None,
    frictions: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Domain-randomization sweep on MuJoCo ContactScene vertical lift stability."""
    from .contact_scene import ContactScene

    masses = masses_kg or [0.04, 0.08, 0.16]
    mus = frictions or [0.2, 0.5, 0.9]
    out: list[dict[str, Any]] = []
    for m in masses:
        for mu in mus:
            scene = ContactScene(m, mu)
            tcp = np.eye(4)
            tcp[:3, 3] = [0.34, -0.1, scene.REST_Z_M]
            lifted = False
            dropped = False
            for i in range(280):
                tcp[2, 3] = scene.REST_Z_M + min(max(i - 80, 0), 100) * 0.0005
                gap = 0.28 if 20 <= i < 250 else 0.96
                scene.step(tcp, gap, 0.005)
                if i == 160 and scene.grasped:
                    lifted = True
                if i == 220 and lifted and not scene.grasped:
                    dropped = True
            out.append(
                {
                    "mass_kg": m,
                    "friction": mu,
                    "kernel": scene.status()["kernel"],
                    "peak_z_m": round(scene.peak_z_m, 4),
                    "lifted": lifted,
                    "dropped": dropped,
                    "final_on_table": scene.on_table,
                }
            )
    return out


if __name__ == "__main__":
    import json
    from .kinematics.urdf_model import load_b601_urdf

    model = load_b601_urdf()
    kin = B601Kinematics(model)
    report: dict[str, Any] = {"kinematic_benchmark": run_benchmark(kin, eval_tasks_n=30)}
    try:
        report["mujoco_contact_sweep"] = eval_mujoco_contact_sweep()
    except ImportError:
        report["mujoco_contact_sweep"] = "mujoco_not_installed"
    print(json.dumps(report, ensure_ascii=False, indent=2))

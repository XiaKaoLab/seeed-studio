"""Hardened simulation benchmark with servo lag, noise, delay, bumps, and MuJoCo contact.

Purely simulation-side (never touches physical hardware). All trained RFF policies
keep the 128-feature `b601_rff_tracking_v3` schema so they stay drop-in compatible
with the native Rust PyO3 kernel.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import PRESET_POSES
from .kinematics import B601Kinematics
from .policy_eval import _collect_expert_demos, _fit_rff, _sample_tasks
from .policy_runner import ClosedLoopVisualServoPolicy
from .policy_trainer import UltraFastRffPolicy, tracking_input


@dataclass(frozen=True)
class SimDifficulty:
    """Configurable real-world imperfections for closed-loop policy evaluation."""

    name: str = "hard"
    servo_alpha: float = 0.45       # First-order joint tracking response per step
    max_joint_step: float = 0.14    # Velocity saturation (rad/step)
    obs_pos_noise_m: float = 0.008  # Vision/calibration XY jitter (1-sigma, m)
    obs_q_noise_rad: float = 0.012  # Joint encoder noise (1-sigma, rad)
    obs_delay_steps: int = 2        # Camera/perception pipeline lag (ticks)
    bump_step: int = 10             # External disturbance impulse tick (0 = off)
    bump_mag_rad: float = 0.18      # Joint perturbation magnitude (rad)
    target_drift_m: float = 0.018   # Pre-grasp object slip/shift on table (m)
    max_steps: int = 120
    success_tol_m: float = 0.045


def policy_grip_to_urdf_opening(grip_cmd: float) -> float:
    """Map policy gripper intent (0=open, 1=closed) to URDF opening (0.96=open, 0.28=closed)."""
    g = min(1.0, max(0.0, float(grip_cmd)))
    if g >= 0.70:
        return 0.28
    if g <= 0.10:
        return 0.96
    return 0.96 - 0.68 * g


def rollout_hard_sim(
    kin: B601Kinematics,
    policy: Any,
    tasks: list[tuple[list[float], list[float]]],
    diff: SimDifficulty,
    *,
    seed: int = 777,
    collect_expert: ClosedLoopVisualServoPolicy | None = None,
) -> tuple[dict[str, Any], list[list[float]], list[list[float]]]:
    """Closed-loop rollout with servo lag, vel saturation, vision noise, delay, bumps, and drift."""
    rng = np.random.default_rng(seed)
    picked = 0
    succeeded = 0
    dropped = 0
    place_errors_mm: list[float] = []
    steps_list: list[int] = []
    agg_x: list[list[float]] = []
    agg_y: list[list[float]] = []

    for obj_init, place in tasks:
        if hasattr(policy, "reset"):
            policy.reset()
        q = list(PRESET_POSES["home"]["joints"])
        obj = list(obj_init)
        carrying = False
        task_picked = False
        task_done = False
        # Pre-grasp drift direction
        drift_angle = float(rng.uniform(0.0, 2.0 * math.pi))
        drift_vec = [
            diff.target_drift_m * math.cos(drift_angle),
            diff.target_drift_m * math.sin(drift_angle),
        ]
        # Observation delay queue
        delay_q: deque[tuple[list[float], list[float], list[float]]] = deque()
        step = 0

        for step in range(1, diff.max_steps + 1):
            # Subtle object shift before it is grasped
            if not carrying and step == 5 and diff.target_drift_m > 0:
                obj[0] = float(np.clip(obj[0] + drift_vec[0], 0.18, 0.45))
                obj[1] = float(np.clip(obj[1] + drift_vec[1], -0.28, 0.22))

            # External disturbance bump (e.g., accidental contact / cable snag)
            if diff.bump_step > 0 and step == diff.bump_step:
                q[0] += float(rng.uniform(-diff.bump_mag_rad, diff.bump_mag_rad))
                q[1] += float(rng.uniform(-diff.bump_mag_rad * 0.7, diff.bump_mag_rad * 0.7))
                q[2] += float(rng.uniform(-diff.bump_mag_rad * 0.7, diff.bump_mag_rad * 0.7))

            tcp_true = kin.forward_kinematics(q[:6]).tcp_xyz
            q_obs = [
                q[i] + (float(rng.normal(0.0, diff.obs_q_noise_rad)) if i < 6 else 0.0)
                for i in range(7)
            ]
            obj_obs = [
                obj[0] + float(rng.normal(0.0, diff.obs_pos_noise_m)),
                obj[1] + float(rng.normal(0.0, diff.obs_pos_noise_m)),
                obj[2],
            ]
            delay_q.append((q_obs, tcp_true, obj_obs))
            if len(delay_q) > diff.obs_delay_steps + 1:
                delay_q.popleft()
            q_seen, tcp_seen, obj_seen = delay_q[0]

            obs_noisy = {
                "observation.state": q_seen,
                "observation.tcp_xyz_m": tcp_seen,
                "observation.object_xyz_m": obj_seen,
                "observation.place_xyz_m": place,
                "observation.grasped": carrying,
            }

            if collect_expert is not None:
                # Expert labels the TRUE current state (standard DAgger oracle)
                obs_true = {
                    "observation.state": q,
                    "observation.tcp_xyz_m": tcp_true,
                    "observation.object_xyz_m": obj,
                    "observation.place_xyz_m": place,
                    "observation.grasped": carrying,
                }
                vec, _ = tracking_input(obs_true)
                expert_act, _ = collect_expert.predict(obs_true)
                agg_x.append(vec)
                agg_y.append(expert_act)

            q_cmd, phase = policy.predict(obs_noisy)
            if not all(math.isfinite(v) for v in q_cmd):
                break

            # First-order servo lag + velocity saturation
            for i in range(6):
                delta = diff.servo_alpha * (float(q_cmd[i]) - q[i])
                delta = max(-diff.max_joint_step, min(diff.max_joint_step, delta))
                q[i] += delta
            q[6] = float(np.clip(q_cmd[6], 0.0, 1.0))

            tcp_after = kin.forward_kinematics(q[:6]).tcp_xyz
            if not carrying and phase == "GRASP":
                dist = math.dist(tcp_after[:2], obj[:2])
                if dist <= diff.success_tol_m and abs(tcp_after[2] - max(0.045, obj[2])) <= diff.success_tol_m:
                    carrying = True
                    task_picked = True
            elif carrying:
                # Simulated slip if gripper opens prematurely while carrying
                if q[6] < 0.35 and phase != "RELEASE":
                    carrying = False
                    dropped += 1
                    obj = [tcp_after[0], tcp_after[1], 0.055]
                elif phase == "RELEASE":
                    err_m = math.dist(tcp_after[:2], place[:2])
                    place_errors_mm.append(err_m * 1000.0)
                    task_done = err_m <= diff.success_tol_m
                    break

        if task_picked:
            picked += 1
        if task_done:
            succeeded += 1
        steps_list.append(step)

    n = max(1, len(tasks))
    summary = {
        "difficulty": diff.name,
        "tasks": len(tasks),
        "pick_rate": round(picked / n, 4),
        "success_rate": round(succeeded / n, 4),
        "drops": int(dropped),
        "mean_place_error_mm": round(float(np.mean(place_errors_mm)), 2) if place_errors_mm else None,
        "max_place_error_mm": round(float(np.max(place_errors_mm)), 2) if place_errors_mm else None,
        "mean_steps": round(float(np.mean(steps_list)), 2),
    }
    return summary, agg_x, agg_y


def eval_policy_in_mujoco_contact(
    kin: B601Kinematics,
    policy: Any,
    *,
    object_xyz_m: tuple[float, float, float] = (0.34, -0.10, 0.055),
    place_xyz_m: tuple[float, float, float] = (0.24, 0.18, 0.055),
    mass_kg: float = 0.08,
    friction: float = 0.6,
    max_steps: int = 140,
    substeps_per_policy: int = 6,
    dt_s: float = 0.005,
    obs_pos_noise_m: float = 0.0,
    obs_q_noise_rad: float = 0.0,
    bump_step: int = 0,
    bump_mag_rad: float = 0.0,
    tactile_dropout_prob: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a learned policy closed-loop directly against MuJoCo ContactScene physics."""
    import time
    from .contact_scene import ContactScene

    rng = np.random.default_rng(seed)
    scene = ContactScene(mass_kg, friction)
    scene.reset(list(object_xyz_m))
    if hasattr(policy, "reset"):
        policy.reset()
    q = list(PRESET_POSES["home"]["joints"])
    q[6] = 0.0  # policy convention: 0=open

    # Orient gripper downward (matching contact PBVS vertical grasp)
    tcp_mat = np.eye(4)
    tcp_mat[:3, :3] = np.diag([1.0, -1.0, -1.0])

    reached_place = False
    ever_grasped = False
    infer_ms: list[float] = []
    step = 0
    for step in range(1, max_steps + 1):
        if bump_step > 0 and step == bump_step and bump_mag_rad > 0.0:
            q[0] += float(rng.uniform(-bump_mag_rad, bump_mag_rad))
            q[1] += float(rng.uniform(-bump_mag_rad * 0.6, bump_mag_rad * 0.6))
            q[2] += float(rng.uniform(-bump_mag_rad * 0.6, bump_mag_rad * 0.6))

        fk = kin.forward_kinematics(q[:6])
        cube_xyz = [float(v) for v in scene.data.qpos[:3]]
        q_obs = (
            [q[i] + (float(rng.normal(0.0, obs_q_noise_rad)) if i < 6 else 0.0) for i in range(7)]
            if obs_q_noise_rad > 0.0
            else list(q)
        )
        obj_obs = (
            [
                cube_xyz[0] + float(rng.normal(0.0, obs_pos_noise_m)),
                cube_xyz[1] + float(rng.normal(0.0, obs_pos_noise_m)),
                cube_xyz[2],
            ]
            if obs_pos_noise_m > 0.0
            else cube_xyz
        )
        drop_tactile = tactile_dropout_prob > 0.0 and rng.random() < tactile_dropout_prob
        normal_obs = [0.0, 0.0] if drop_tactile else [float(scene.normal_n[0]), float(scene.normal_n[1])]
        fz_obs = 0.0 if drop_tactile else float(scene.wrench[2])
        ever_grasped = ever_grasped or bool(scene.grasped)
        obs = {
            "observation.state": q_obs,
            "observation.tcp_xyz_m": list(fk.tcp_xyz),
            "observation.object_xyz_m": obj_obs,
            "observation.place_xyz_m": list(place_xyz_m),
            "observation.grasped": bool(scene.grasped),
            "observation.normal_n": normal_obs,
            "observation.wrench_fz_n": fz_obs,
        }
        t0 = time.perf_counter()
        q_cmd, phase = policy.predict(obs)
        infer_ms.append((time.perf_counter() - t0) * 1000.0)
        if not all(math.isfinite(v) for v in q_cmd):
            break
        opening = policy_grip_to_urdf_opening(q_cmd[6])

        for _ in range(substeps_per_policy):
            for i in range(6):
                q[i] += 0.25 * (float(q_cmd[i]) - q[i])
            q[6] = float(np.clip(q_cmd[6], 0.0, 1.0))
            tcp_mat[:3, 3] = kin.forward_kinematics(q[:6]).tcp_xyz
            scene.step(tcp_mat, opening, dt_s)

        if phase == "RELEASE" and not scene.grasped:
            # Let the cube settle briefly onto the table before reading final pose
            for _ in range(12):
                scene.step(tcp_mat, 0.96, dt_s)
            reached_place = True
            break

    final_xyz = [float(v) for v in scene.data.qpos[:3]]
    err_mm = math.dist(final_xyz[:2], place_xyz_m[:2]) * 1000.0
    flung = bool(math.hypot(final_xyz[0], final_xyz[1]) > 0.70 or err_mm > 600.0)
    return {
        "kernel": scene.status()["kernel"],
        "mass_kg": round(float(mass_kg), 4),
        "friction": round(float(friction), 3),
        "steps": step,
        "peak_z_m": round(scene.peak_z_m, 4),
        "final_xyz_m": [round(v, 4) for v in final_xyz],
        "place_error_mm": round(err_mm, 2),
        "ever_grasped": ever_grasped,
        "released": reached_place,
        "on_table": bool(scene.on_table),
        "flung": flung,
        "infer_p50_ms": round(float(np.percentile(infer_ms, 50)), 3) if infer_ms else 0.0,
        "infer_p99_ms": round(float(np.percentile(infer_ms, 99)), 3) if infer_ms else 0.0,
        "success": bool(reached_place and err_mm <= 45.0 and scene.peak_z_m > 0.085 and scene.on_table),
    }


def eval_policy_mujoco_suite(
    kin: B601Kinematics,
    policy: Any,
    *,
    n_tasks: int = 20,
    seed: int = 2026,
    stress: bool = False,
    tactile_dropout_prob: float = 0.0,
) -> dict[str, Any]:
    """Multi-task MuJoCo ContactScene benchmark with randomized poses, mass, and friction."""
    rng = np.random.default_rng(seed)
    tasks = _sample_tasks(rng, n_tasks, ood=True)
    episodes: list[dict[str, Any]] = []
    for idx, (obj, place) in enumerate(tasks):
        mass_kg = float(rng.uniform(0.055, 0.20))
        friction = float(rng.uniform(0.45, 1.05))
        res = eval_policy_in_mujoco_contact(
            kin,
            policy,
            object_xyz_m=(float(obj[0]), float(obj[1]), 0.055),
            place_xyz_m=(float(place[0]), float(place[1]), 0.055),
            mass_kg=mass_kg,
            friction=friction,
            obs_pos_noise_m=0.005 if stress else 0.0,
            obs_q_noise_rad=0.008 if stress else 0.0,
            bump_step=24 if stress else 0,
            bump_mag_rad=0.14 if stress else 0.0,
            tactile_dropout_prob=tactile_dropout_prob,
            seed=seed + idx + 1,
        )
        episodes.append(res)

    n = max(1, len(episodes))
    succ_errs = [e["place_error_mm"] for e in episodes if e["success"]]
    all_errs = [e["place_error_mm"] for e in episodes]
    return {
        "tasks": len(episodes),
        "stress": stress,
        "tactile_dropout_prob": tactile_dropout_prob,
        "lift_rate": round(sum(1 for e in episodes if e["peak_z_m"] > 0.085) / n, 4),
        "grasp_rate": round(sum(1 for e in episodes if e["ever_grasped"]) / n, 4),
        "success_rate": round(sum(1 for e in episodes if e["success"]) / n, 4),
        "flung_count": sum(1 for e in episodes if e["flung"]),
        "mean_place_error_mm": round(float(np.mean(succ_errs if succ_errs else all_errs)), 2),
        "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 2),
        "infer_p50_ms": round(float(np.median([e["infer_p50_ms"] for e in episodes])), 3),
        "infer_p99_ms": round(float(np.max([e["infer_p99_ms"] for e in episodes])), 3),
    }


def run_stress_comparison(
    kin: B601Kinematics,
    *,
    eval_tasks_n: int = 40,
    seed: int = 2026,
    save_best_path: Path | None = None,
) -> dict[str, Any]:
    """Compare Expert, BC-Clean, BC-Noisy, and DAgger-Hard on realistic disturbances."""
    expert = ClosedLoopVisualServoPolicy(kin)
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

    eval_rng = np.random.default_rng(seed)
    tasks = _sample_tasks(eval_rng, eval_tasks_n, ood=True)

    # 1. Clean baseline BC (12 demos, like existing policy_trainer)
    r1 = np.random.default_rng(42)
    X_clean, Y_clean = _collect_expert_demos(kin, expert, _sample_tasks(r1, 12))
    bc_clean, t_clean = _fit_rff(X_clean, Y_clean, n_features=128, ridge_lambda=1e-2, rff_sigma=0.28)

    # 2. Noise-augmented BC (24 demos with Gaussian jitter on state/error)
    r2 = np.random.default_rng(42)
    X_aug, Y_aug = _collect_expert_demos(kin, expert, _sample_tasks(r2, 24))
    noise = r2.normal(0.0, [0.02]*6 + [0.015, 0.015, 0.015, 0.0], size=X_aug.shape)
    X_noisy = np.vstack([X_aug, X_aug + noise])
    Y_noisy = np.vstack([Y_aug, Y_aug])
    bc_noisy, t_noisy = _fit_rff(X_noisy, Y_noisy, n_features=128, ridge_lambda=5e-3, rff_sigma=0.35)

    # 3. On-policy DAgger inside the HARD simulator (4 rounds)
    r3 = np.random.default_rng(42)
    X_dag, Y_dag = _collect_expert_demos(kin, expert, _sample_tasks(r3, 12))
    dagger, _ = _fit_rff(X_dag, Y_dag, n_features=128, ridge_lambda=5e-3, rff_sigma=0.35)
    dag_hist: list[dict[str, Any]] = []
    for rnd in range(1, 5):
        r_tasks = _sample_tasks(r3, 14, ood=(rnd >= 2))
        st, ax, ay = rollout_hard_sim(
            kin, dagger, r_tasks, hard if rnd < 3 else extreme, seed=100 + rnd, collect_expert=expert
        )
        if ax:
            X_dag = np.vstack([X_dag, np.asarray(ax, dtype=float)])
            Y_dag = np.vstack([Y_dag, np.asarray(ay, dtype=float)])
        dagger, t_ms = _fit_rff(X_dag, Y_dag, n_features=128, ridge_lambda=5e-3, rff_sigma=0.35)
        dag_hist.append({
            "round": rnd,
            "samples": int(len(X_dag)),
            "train_ms": round(t_ms, 2),
            "sim_difficulty": hard.name if rnd < 3 else extreme.name,
            "rollout_success": st["success_rate"],
            "rollout_mean_err_mm": st["mean_place_error_mm"],
        })

    if save_best_path is not None:
        dagger.save(save_best_path)

    report: dict[str, Any] = {"dagger_history": dag_hist, "results": {}}
    for label, pol, meta in (
        ("expert", expert, {"binding": expert.binding}),
        ("bc_clean", bc_clean, {"samples": len(X_clean), "train_ms": round(t_clean, 2)}),
        ("bc_noisy", bc_noisy, {"samples": len(X_noisy), "train_ms": round(t_noisy, 2)}),
        ("dagger_hard", dagger, {"samples": len(X_dag), "binding": dagger.binding}),
    ):
        h_res, _, _ = rollout_hard_sim(kin, pol, tasks, hard, seed=seed + 1)
        e_res, _, _ = rollout_hard_sim(kin, pol, tasks, extreme, seed=seed + 2)
        report["results"][label] = {"meta": meta, "hard": h_res, "extreme": e_res}

    try:
        report["mujoco_closed_loop"] = {
            "expert": eval_policy_in_mujoco_contact(kin, expert),
            "bc_clean": eval_policy_in_mujoco_contact(kin, bc_clean),
            "dagger_hard": eval_policy_in_mujoco_contact(kin, dagger),
        }
    except ImportError:
        report["mujoco_closed_loop"] = "mujoco_not_installed"
    return report


if __name__ == "__main__":
    import json
    from .kinematics.urdf_model import load_b601_urdf

    model = load_b601_urdf()
    kin = B601Kinematics(model)
    out = run_stress_comparison(kin, eval_tasks_n=40)
    print(json.dumps(out, ensure_ascii=False, indent=2))

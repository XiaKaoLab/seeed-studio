"""ACT-v2: Multimodal (multi-object vision + tactile force) Action-Chunking policy.

Key upgrades over v1 (`policy_chunk_gpu.py`):
1. Zero-error residual anchoring: subtracts `joint_delta(x_zero_err)` so a settled arm
   holds steady at grasp/release without drifting.
2. Separate BCE gripper logit head + hysteresis thresholds (eliminates accidental drops).
3. Multimodal observation (19D x HISTORY=3 = 57D):
   - 6D joint angles + 3D goal error + 1D close intent
   - 6D multi-object visual context (3D object-class one-hot, 2D distractor offset, 1D height)
   - 3D tactile/contact force feedback (left/right jaw normal force, vertical wrench Fz)
4. Two-stage closed-loop DAgger dataset support (clean + hard/extreme on-policy recovery).

Local dataset build:
    python -m b601_studio.backend.policy_act_v2 --build-dataset b601_studio/logs/act_v2_dataset.npz --episodes 520

Remote GPU training (on 食品服务器):
    CUDA_VISIBLE_DEVICES=5 ~/miniconda3/envs/yolo/bin/python policy_act_v2.py \
        --train act_v2_dataset.npz --out act_v2_policy.pt --epochs 120 --batch 256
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


OBS_DIM = 19      # 10 base + 6 multi-object vision + 3 tactile
HISTORY = 3
CHUNK = 4
JOINT_DIM = 6


def squash_tactile_array(arr: np.ndarray, history: int = HISTORY, obs_dim: int = OBS_DIM) -> np.ndarray:
    """Apply smooth bounded compression to tactile channels [16, 17, 18] in every history frame.

    Prevents 10-sigma activation explosions during transient MuJoCo pad impacts (e.g. 22 N spikes).
    """
    out = np.array(arr, dtype=np.float32, copy=True)
    for h in range(history):
        b = h * obs_dim
        out[..., b + 16] = np.tanh(out[..., b + 16] / 6.0)
        out[..., b + 17] = np.tanh(out[..., b + 17] / 6.0)
        out[..., b + 18] = np.tanh(out[..., b + 18] / 4.0)
    return out


def build_multimodal_obs_vec(obs: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Pack a single 19D multimodal observation vector from a B601-RS obs dict."""
    from .policy_trainer import tracking_input

    base, phase = tracking_input(obs)  # 10D: q6 + [dx, dy, dz, close]
    obj_cls = int(obs.get("observation.object_class", 0))
    onehot = [1.0 if i == obj_cls else 0.0 for i in range(3)]

    tcp = obs["observation.tcp_xyz_m"]
    distractor = obs.get("observation.distractor_xyz_m")
    if distractor is not None:
        dist_xy = [float(distractor[0]) - float(tcp[0]), float(distractor[1]) - float(tcp[1])]
    else:
        dist_xy = [0.0, 0.0]

    obj_h = float(obs.get("observation.object_height_m", 0.042))
    raw_normal = obs.get("observation.normal_n")
    has_tactile = raw_normal is not None and len(raw_normal) >= 2
    normal = raw_normal if has_tactile else [0.0, 0.0]
    if "observation.wrench_fz_n" in obs:
        fz = float(obs["observation.wrench_fz_n"])
    elif obs.get("observation.virtual_tactile") and "observation.f_ext_n" in obs and len(obs["observation.f_ext_n"]) >= 3:
        # Sensorless virtual tactile fallback from DenoisedGMO external wrench Fz (~0.15 N floor)
        fz = float(obs["observation.f_ext_n"][2])
    else:
        fz = 0.0

    # Tactile-grounded phase & goal alignment (resolves MuJoCo ContactScene table-lift & touchdown deadlocks)
    if has_tactile:
        carrying = bool(obs.get("observation.grasped", False))
        obj = obs["observation.object_xyz_m"]
        plc = obs["observation.place_xyz_m"]
        obj_z = max(0.045, float(obj[2]))
        plc_z = max(0.045, float(plc[2]))
        standoff = 0.085
        xy_obj = math.hypot(float(obj[0]) - float(tcp[0]), float(obj[1]) - float(tcp[1]))
        z_obj = abs(obj_z - float(tcp[2]))
        obj_at_place = math.hypot(float(obj[0]) - float(plc[0]), float(obj[1]) - float(plc[1])) <= 0.028
        min_n = min(float(normal[0]), float(normal[1]))

        if not carrying:
            if obj_at_place and abs(float(tcp[2]) - plc_z) <= 0.030:
                phase = "RELEASE"
                base = list(base[:6]) + [
                    float(plc[0]) - float(tcp[0]),
                    float(plc[1]) - float(tcp[1]),
                    plc_z - float(tcp[2]),
                    0.0,
                ]
            elif not obj_at_place and min_n >= 1.0 and xy_obj <= 0.045:
                if obj_z > 0.092:
                    plc_xy = math.hypot(float(plc[0]) - float(tcp[0]), float(plc[1]) - float(tcp[1]))
                    if plc_xy > 0.022:
                        phase = "CARRY_TO_PLACE"
                        base = list(base[:6]) + [
                            float(plc[0]) - float(tcp[0]),
                            float(plc[1]) - float(tcp[1]),
                            (plc_z + standoff) - float(tcp[2]),
                            1.0,
                        ]
                    else:
                        phase = "LOWER_PLACE"
                        base = list(base[:6]) + [
                            float(plc[0]) - float(tcp[0]),
                            float(plc[1]) - float(tcp[1]),
                            plc_z - float(tcp[2]),
                            1.0,
                        ]
                else:
                    phase = "LIFT"
                    base = list(base[:6]) + [
                        float(obj[0]) - float(tcp[0]),
                        float(obj[1]) - float(tcp[1]),
                        (obj_z + standoff) - float(tcp[2]),
                        1.0,
                    ]
            elif not obj_at_place and xy_obj <= 0.035 and 0.016 < z_obj <= 0.025:
                phase = "DESCEND"
                base = list(base[:6]) + [
                    float(obj[0]) - float(tcp[0]),
                    float(obj[1]) - float(tcp[1]),
                    obj_z - float(tcp[2]),
                    0.0,
                ]
        else:
            plc_xy = math.hypot(float(plc[0]) - float(tcp[0]), float(plc[1]) - float(tcp[1]))
            if float(tcp[2]) < 0.092 and obj_z < 0.092 and plc_xy > 0.045:
                phase = "LIFT"
                base = list(base[:6]) + [
                    float(obj[0]) - float(tcp[0]),
                    float(obj[1]) - float(tcp[1]),
                    (obj_z + standoff) - float(tcp[2]),
                    1.0,
                ]
            elif plc_xy > 0.022:
                phase = "CARRY_TO_PLACE"
                base = list(base[:6]) + [
                    float(plc[0]) - float(tcp[0]),
                    float(plc[1]) - float(tcp[1]),
                    (plc_z + standoff) - float(tcp[2]),
                    1.0,
                ]
            elif abs(float(tcp[2]) - plc_z) > 0.018:
                phase = "LOWER_PLACE"
                base = list(base[:6]) + [
                    float(plc[0]) - float(tcp[0]),
                    float(plc[1]) - float(tcp[1]),
                    plc_z - float(tcp[2]),
                    1.0,
                ]
            else:
                phase = "RELEASE"
                base = list(base[:6]) + [
                    float(plc[0]) - float(tcp[0]),
                    float(plc[1]) - float(tcp[1]),
                    plc_z - float(tcp[2]),
                    0.0,
                ]

    vec = np.asarray(
        base + onehot + dist_xy + [obj_h, float(normal[0]), float(normal[1]), fz],
        dtype=np.float32,
    )
    return vec, phase


def build_dataset_v2(
    out_path: Path,
    *,
    n_episodes: int = 520,
    seed: int = 2026,
    policy_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Generate multi-object + tactile + hard-dynamics dataset (with optional DAgger rollout)."""
    from .config import PRESET_POSES
    from .kinematics.solver import B601Kinematics
    from .kinematics.urdf_model import load_b601_urdf
    from .policy_eval import _sample_tasks
    from .policy_runner import ClosedLoopVisualServoPolicy

    rng = np.random.default_rng(seed)
    kin = B601Kinematics(load_b601_urdf())
    expert = ClosedLoopVisualServoPolicy(kin)
    student = ActV2Runner(policy_ckpt) if policy_ckpt is not None and policy_ckpt.exists() else None

    tasks = _sample_tasks(rng, n_episodes // 2, ood=False) + _sample_tasks(
        rng, n_episodes - n_episodes // 2, ood=True
    )

    xs: list[np.ndarray] = []
    ys_joint: list[np.ndarray] = []
    ys_grip: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    # 3 object classes matching the live tabletop scene (cube/orange, apple, target-part)
    heights_by_cls = (0.042, 0.054, 0.068)
    masses_by_cls = (0.08, 0.14, 0.18)

    t0 = time.perf_counter()
    for obj_init, place in tasks:
        q = list(PRESET_POSES["home"]["joints"])
        obj = list(obj_init)
        carrying = False
        obj_cls = int(rng.integers(0, 3))
        obj_h = heights_by_cls[obj_cls] + float(rng.uniform(-0.004, 0.004))
        mass_kg = masses_by_cls[obj_cls] * float(rng.uniform(0.75, 1.35))
        distractor = [
            float(rng.uniform(0.20, 0.42)),
            float(rng.uniform(-0.24, 0.22)),
            obj_h,
        ]
        # Keep distractor visually separated from active target
        if math.dist(distractor[:2], obj[:2]) < 0.07:
            distractor[1] += 0.10 if distractor[1] < 0 else -0.10

        servo_alpha = float(rng.uniform(0.32, 0.72))
        max_step = float(rng.uniform(0.10, 0.18))
        pos_noise = float(rng.uniform(0.0, 0.012))
        q_noise = float(rng.uniform(0.0, 0.014))
        bump_step = int(rng.integers(8, 24)) if rng.random() < 0.75 else -1
        bump_mag = float(rng.uniform(0.08, 0.28))
        drift_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        drift_mag = float(rng.uniform(0.0, 0.025))
        slip_prob = 0.20

        obs_buf: deque[np.ndarray] = deque(maxlen=HISTORY)
        ep_obs: list[np.ndarray] = []
        ep_j: list[np.ndarray] = []
        ep_g: list[float] = []

        if student is not None:
            student.reset()

        for step in range(1, 95):
            if not carrying and step == 5 and drift_mag > 0:
                obj[0] = float(np.clip(obj[0] + drift_mag * math.cos(drift_ang), 0.18, 0.45))
                obj[1] = float(np.clip(obj[1] + drift_mag * math.sin(drift_ang), -0.28, 0.22))
            if step == bump_step:
                q[0] += float(rng.uniform(-bump_mag, bump_mag))
                q[1] += float(rng.uniform(-bump_mag * 0.7, bump_mag * 0.7))
                q[2] += float(rng.uniform(-bump_mag * 0.7, bump_mag * 0.7))

            tcp = kin.forward_kinematics(q[:6]).tcp_xyz

            # Synthetic tactile force/wrench consistent with ContactScene physics
            # Apply 40% modality dropout so policy never relies solely on tactile to keep grip closed
            if carrying:
                if rng.random() < 0.40:
                    normal_n = [0.0, 0.0]
                    fz_n = 0.0
                else:
                    weight_n = mass_kg * 9.81
                    slip = rng.random() < slip_prob
                    nf = float(rng.uniform(0.6, 1.4)) if slip else float(rng.uniform(2.5, 5.5))
                    normal_n = [nf, nf + float(rng.normal(0.0, 0.15))]
                    fz_n = -weight_n + float(rng.normal(0.0, 0.05))
            else:
                normal_n = [0.0, 0.0]
                fz_n = 0.0

            obs_true = {
                "observation.state": q,
                "observation.tcp_xyz_m": tcp,
                "observation.object_xyz_m": obj,
                "observation.place_xyz_m": place,
                "observation.grasped": carrying,
                "observation.object_class": obj_cls,
                "observation.distractor_xyz_m": distractor,
                "observation.object_height_m": obj_h,
                "observation.normal_n": normal_n,
                "observation.wrench_fz_n": fz_n,
            }
            act_exp, phase = expert.predict(obs_true)

            # Force closed grip during low-friction slip events while carrying
            grip_label = 1.0 if (phase in ("GRASP", "CARRY_TO_PLACE", "LOWER_PLACE") or (carrying and phase != "RELEASE")) else 0.0

            q_seen = [q[i] + (float(rng.normal(0.0, q_noise)) if i < 6 else 0.0) for i in range(7)]
            obj_seen = [
                obj[0] + float(rng.normal(0.0, pos_noise)),
                obj[1] + float(rng.normal(0.0, pos_noise)),
                obj[2],
            ]
            obs_noisy = dict(obs_true)
            obs_noisy["observation.state"] = q_seen
            obs_noisy["observation.object_xyz_m"] = obj_seen

            vec_np, _ = build_multimodal_obs_vec(obs_noisy)
            obs_buf.append(vec_np)
            while len(obs_buf) < HISTORY:
                obs_buf.appendleft(vec_np.copy())

            ep_obs.append(np.concatenate(list(obs_buf), axis=0))
            ep_j.append(np.asarray(act_exp[:6], dtype=np.float32) - np.asarray(q[:6], dtype=np.float32))
            ep_g.append(grip_label)

            # On-policy DAgger mixing when student checkpoint is supplied
            if student is not None and rng.random() < 0.65:
                q_cmd, _ = student.predict(obs_noisy)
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
            ch_j = np.zeros((CHUNK, JOINT_DIM), dtype=np.float32)
            ch_g = np.zeros((CHUNK, 1), dtype=np.float32)
            m = np.zeros((CHUNK,), dtype=np.float32)
            for k in range(CHUNK):
                idx = min(T - 1, t + k)
                ch_j[k] = ep_j[idx]
                ch_g[k, 0] = ep_g[idx]
                m[k] = 1.0 if (t + k < T) else 0.25
            xs.append(ep_obs[t])
            ys_joint.append(ch_j)
            ys_grip.append(ch_g)
            masks.append(m)

    X = np.stack(xs, axis=0)
    YJ = np.stack(ys_joint, axis=0)
    YG = np.stack(ys_grip, axis=0)
    M = np.stack(masks, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X, YJ=YJ, YG=YG, M=M,
        history=HISTORY, chunk=CHUNK, obs_dim=OBS_DIM,
    )
    return {
        "episodes": len(tasks),
        "samples": int(len(X)),
        "x_shape": list(X.shape),
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "dagger_student": str(policy_ckpt) if student is not None else None,
        "build_s": round(time.perf_counter() - t0, 2),
    }


def build_contact_mixed_dataset(
    out_path: Path,
    *,
    n_contact_episodes: int = 180,
    n_kin_episodes: int = 240,
    seed: int = 2026,
    student: Any | None = None,
    dagger_mix_prob: float = 0.55,
) -> dict[str, Any]:
    """Build unified dataset mixing real MuJoCo ContactScene rollouts + hard kinematic rollouts.

    Collects real pad contact forces (`normal_n`, `wrench_fz_n`) directly from MuJoCo
    alongside non-tactile disturbed rollouts so one policy masters both modalities.
    """
    from .config import PRESET_POSES
    from .contact_scene import ContactScene
    from .kinematics.solver import B601Kinematics
    from .kinematics.urdf_model import load_b601_urdf
    from .policy_eval import _sample_tasks
    from .policy_runner import ClosedLoopVisualServoPolicy
    from .policy_stress import policy_grip_to_urdf_opening

    rng = np.random.default_rng(seed)
    kin = B601Kinematics(load_b601_urdf())
    expert = ClosedLoopVisualServoPolicy(kin)

    xs: list[np.ndarray] = []
    ys_joint: list[np.ndarray] = []
    ys_grip: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    def _append_episode(ep_obs: list[np.ndarray], ep_j: list[np.ndarray], ep_g: list[float]) -> None:
        T = len(ep_obs)
        for t in range(T):
            ch_j = np.zeros((CHUNK, JOINT_DIM), dtype=np.float32)
            ch_g = np.zeros((CHUNK, 1), dtype=np.float32)
            m = np.zeros((CHUNK,), dtype=np.float32)
            for k in range(CHUNK):
                idx = min(T - 1, t + k)
                ch_j[k] = ep_j[idx]
                ch_g[k, 0] = ep_g[idx]
                m[k] = 1.0 if (t + k < T) else 0.25
            xs.append(ep_obs[t])
            ys_joint.append(ch_j)
            ys_grip.append(ch_g)
            masks.append(m)

    t0 = time.perf_counter()
    contact_tasks = _sample_tasks(rng, n_contact_episodes // 2, ood=False) + _sample_tasks(
        rng, n_contact_episodes - n_contact_episodes // 2, ood=True
    )
    tcp_mat = np.eye(4)
    tcp_mat[:3, :3] = np.diag([1.0, -1.0, -1.0])
    contact_ok = 0

    # Part A: Real MuJoCo ContactScene closed-loop episodes (with real tactile forces + dropout)
    for obj_init, place in contact_tasks:
        mass_kg = float(rng.uniform(0.055, 0.20))
        friction = float(rng.uniform(0.45, 1.08))
        scene = ContactScene(mass_kg, friction)
        scene.reset([float(obj_init[0]), float(obj_init[1]), 0.055])
        q = list(PRESET_POSES["home"]["joints"])
        q[6] = 0.0
        pos_noise = float(rng.uniform(0.0, 0.008))
        q_noise = float(rng.uniform(0.0, 0.010))
        bump_step = int(rng.integers(14, 42)) if rng.random() < 0.45 else -1
        bump_mag = float(rng.uniform(0.06, 0.16))
        drop_prob = 0.25 if rng.random() < 0.65 else 0.0

        obs_buf: deque[np.ndarray] = deque(maxlen=HISTORY)
        ep_obs: list[np.ndarray] = []
        ep_j: list[np.ndarray] = []
        ep_g: list[float] = []
        if student is not None and hasattr(student, "reset"):
            student.reset()

        for step in range(1, 115):
            if step == bump_step:
                q[0] += float(rng.uniform(-bump_mag, bump_mag))
                q[1] += float(rng.uniform(-bump_mag * 0.6, bump_mag * 0.6))
                q[2] += float(rng.uniform(-bump_mag * 0.6, bump_mag * 0.6))

            tcp = list(kin.forward_kinematics(q[:6]).tcp_xyz)
            cube = [float(v) for v in scene.data.qpos[:3]]
            normal_true = [float(scene.normal_n[0]), float(scene.normal_n[1])]
            fz_true = float(scene.wrench[2])

            obs_true = {
                "observation.state": list(q),
                "observation.tcp_xyz_m": tcp,
                "observation.object_xyz_m": cube,
                "observation.place_xyz_m": list(place),
                "observation.grasped": bool(scene.grasped),
                "observation.normal_n": normal_true,
                "observation.wrench_fz_n": fz_true,
            }
            act_exp, phase = expert.predict(obs_true)
            grip_label = 1.0 if phase in ("GRASP", "LIFT", "CARRY_TO_PLACE", "LOWER_PLACE") else 0.0

            q_seen = [q[i] + (float(rng.normal(0.0, q_noise)) if i < 6 else 0.0) for i in range(7)]
            cube_seen = [
                cube[0] + float(rng.normal(0.0, pos_noise)),
                cube[1] + float(rng.normal(0.0, pos_noise)),
                cube[2],
            ]
            # Modality dropout only while already airborne (keeps table-contact LIFT detectable)
            if scene.grasped and drop_prob > 0.0 and rng.random() < drop_prob:
                norm_seen = [0.0, 0.0]
                fz_seen = 0.0
            else:
                norm_seen = normal_true
                fz_seen = fz_true

            obs_noisy = dict(obs_true)
            obs_noisy["observation.state"] = q_seen
            obs_noisy["observation.object_xyz_m"] = cube_seen
            obs_noisy["observation.normal_n"] = norm_seen
            obs_noisy["observation.wrench_fz_n"] = fz_seen

            vec_np, _ = build_multimodal_obs_vec(obs_noisy)
            obs_buf.append(vec_np)
            while len(obs_buf) < HISTORY:
                obs_buf.appendleft(vec_np.copy())

            ep_obs.append(np.concatenate(list(obs_buf), axis=0))
            ep_j.append(np.asarray(act_exp[:6], dtype=np.float32) - np.asarray(q[:6], dtype=np.float32))
            ep_g.append(grip_label)

            if student is not None and rng.random() < dagger_mix_prob:
                q_cmd, _ = student.predict(obs_noisy)
            else:
                q_cmd = act_exp

            opening = policy_grip_to_urdf_opening(q_cmd[6])
            for _ in range(6):
                for i in range(6):
                    q[i] += 0.25 * (float(q_cmd[i]) - q[i])
                q[6] = float(np.clip(q_cmd[6], 0.0, 1.0))
                tcp_mat[:3, 3] = kin.forward_kinematics(q[:6]).tcp_xyz
                scene.step(tcp_mat, opening, 0.005)

            if phase == "RELEASE" and not scene.grasped:
                contact_ok += 1
                break

        _append_episode(ep_obs, ep_j, ep_g)

    # Part B: Hardened non-tactile kinematic episodes (preserves 100% robustness without tactile)
    kin_tasks = _sample_tasks(rng, n_kin_episodes // 2, ood=False) + _sample_tasks(
        rng, n_kin_episodes - n_kin_episodes // 2, ood=True
    )
    for obj_init, place in kin_tasks:
        q = list(PRESET_POSES["home"]["joints"])
        obj = list(obj_init)
        carrying = False
        servo_alpha = float(rng.uniform(0.32, 0.72))
        max_step = float(rng.uniform(0.10, 0.18))
        pos_noise = float(rng.uniform(0.0, 0.014))
        q_noise = float(rng.uniform(0.0, 0.018))
        bump_step = int(rng.integers(8, 24)) if rng.random() < 0.75 else -1
        bump_mag = float(rng.uniform(0.08, 0.28))
        drift_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        drift_mag = float(rng.uniform(0.0, 0.028))

        obs_buf = deque(maxlen=HISTORY)
        ep_obs = []
        ep_j = []
        ep_g = []
        if student is not None and hasattr(student, "reset"):
            student.reset()

        for step in range(1, 95):
            if not carrying and step == 5 and drift_mag > 0:
                obj[0] = float(np.clip(obj[0] + drift_mag * math.cos(drift_ang), 0.18, 0.45))
                obj[1] = float(np.clip(obj[1] + drift_mag * math.sin(drift_ang), -0.28, 0.22))
            if step == bump_step:
                q[0] += float(rng.uniform(-bump_mag, bump_mag))
                q[1] += float(rng.uniform(-bump_mag * 0.7, bump_mag * 0.7))
                q[2] += float(rng.uniform(-bump_mag * 0.7, bump_mag * 0.7))

            tcp = list(kin.forward_kinematics(q[:6]).tcp_xyz)
            obs_true = {
                "observation.state": list(q),
                "observation.tcp_xyz_m": tcp,
                "observation.object_xyz_m": list(obj),
                "observation.place_xyz_m": list(place),
                "observation.grasped": carrying,
            }
            act_exp, phase = expert.predict(obs_true)
            grip_label = 1.0 if (phase in ("GRASP", "CARRY_TO_PLACE", "LOWER_PLACE") or (carrying and phase != "RELEASE")) else 0.0

            q_seen = [q[i] + (float(rng.normal(0.0, q_noise)) if i < 6 else 0.0) for i in range(7)]
            obj_seen = [
                obj[0] + float(rng.normal(0.0, pos_noise)),
                obj[1] + float(rng.normal(0.0, pos_noise)),
                obj[2],
            ]
            obs_noisy = dict(obs_true)
            obs_noisy["observation.state"] = q_seen
            obs_noisy["observation.object_xyz_m"] = obj_seen

            vec_np, _ = build_multimodal_obs_vec(obs_noisy)
            obs_buf.append(vec_np)
            while len(obs_buf) < HISTORY:
                obs_buf.appendleft(vec_np.copy())

            ep_obs.append(np.concatenate(list(obs_buf), axis=0))
            ep_j.append(np.asarray(act_exp[:6], dtype=np.float32) - np.asarray(q[:6], dtype=np.float32))
            ep_g.append(grip_label)

            if student is not None and rng.random() < dagger_mix_prob:
                q_cmd, _ = student.predict(obs_noisy)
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

        _append_episode(ep_obs, ep_j, ep_g)

    X = np.stack(xs, axis=0)
    YJ = np.stack(ys_joint, axis=0)
    YG = np.stack(ys_grip, axis=0)
    M = np.stack(masks, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X, YJ=YJ, YG=YG, M=M,
        history=HISTORY, chunk=CHUNK, obs_dim=OBS_DIM,
    )
    return {
        "contact_episodes": len(contact_tasks),
        "contact_released": contact_ok,
        "kin_episodes": len(kin_tasks),
        "samples": int(len(X)),
        "x_shape": list(X.shape),
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "build_s": round(time.perf_counter() - t0, 2),
    }


def _make_model_class(nn_mod: Any):
    class ResBlock(nn_mod.Module):
        def __init__(self, dim: int, dropout: float = 0.05) -> None:
            super().__init__()
            self.net = nn_mod.Sequential(
                nn_mod.LayerNorm(dim),
                nn_mod.SiLU(),
                nn_mod.Linear(dim, dim),
                nn_mod.Dropout(dropout),
                nn_mod.LayerNorm(dim),
                nn_mod.SiLU(),
                nn_mod.Linear(dim, dim),
            )

        def forward(self, x):
            return x + self.net(x)

    class MultiModalChunkPolicyV2(nn_mod.Module):
        """Dual-head chunking policy with zero-error residual anchoring."""

        def __init__(self, in_dim: int, hidden: int = 256, chunk_len: int = 4) -> None:
            super().__init__()
            self.chunk_len = chunk_len
            self.stem = nn_mod.Linear(in_dim, hidden)
            self.blocks = nn_mod.Sequential(ResBlock(hidden), ResBlock(hidden), ResBlock(hidden))
            self.joint_head = nn_mod.Sequential(
                nn_mod.LayerNorm(hidden), nn_mod.SiLU(), nn_mod.Linear(hidden, chunk_len * JOINT_DIM)
            )
            self.grip_head = nn_mod.Sequential(
                nn_mod.LayerNorm(hidden), nn_mod.SiLU(), nn_mod.Linear(hidden, chunk_len)
            )

        def forward(self, x, x_zero=None):
            h = self.blocks(self.stem(x))
            dq = self.joint_head(h).view(-1, self.chunk_len, JOINT_DIM)
            if x_zero is not None:
                hz = self.blocks(self.stem(x_zero))
                dq = dq - self.joint_head(hz).view(-1, self.chunk_len, JOINT_DIM)
            grip_logits = self.grip_head(h).unsqueeze(-1)  # (B, chunk, 1)
            return dq, grip_logits

    return MultiModalChunkPolicyV2


def _zero_err_clone(x_norm, x_mean_t, x_std_t, history: int, obs_dim: int):
    """Clone normalized stacked obs with Cartesian error [dx,dy,dz] zeroed in every frame."""
    xz = x_norm.clone()
    for h in range(history):
        base = h * obs_dim
        for k in (6, 7, 8):
            xz[:, base + k] = (0.0 - x_mean_t[base + k]) / x_std_t[base + k]
    return xz


def train_gpu_v2(
    dataset_path: Path,
    out_pt: Path,
    *,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 1e-3,
    init_pt: Path | None = None,
    tactile_squash: bool = True,
) -> dict[str, Any]:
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

    x_mean_t = torch.from_numpy(x_mean).to(device)
    x_std_t = torch.from_numpy(x_std).to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(Xn[tr]), torch.from_numpy(YJ[tr]),
        torch.from_numpy(YG[tr]), torch.from_numpy(M[tr]),
    )
    va_x = torch.from_numpy(Xn[va]).to(device)
    va_yj = torch.from_numpy(YJ[va]).to(device)
    va_yg = torch.from_numpy(YG[va]).to(device)
    va_m = torch.from_numpy(M[va]).to(device)
    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    ModelCls = _make_model_class(nn)
    model = ModelCls(X.shape[1], hidden=256, chunk_len=chunk).to(device)
    if init_pt is not None and init_pt.exists():
        ck = torch.load(init_pt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def loss_fn(dq_pred, g_logits, yj, yg, mask):
        w = mask.unsqueeze(-1)
        j_err = nn.functional.smooth_l1_loss(dq_pred, yj, reduction="none", beta=0.04)
        j_loss = (j_err * w).sum() / (w.sum() * JOINT_DIM + 1e-8)
        g_err = nn.functional.binary_cross_entropy_with_logits(g_logits, yg, reduction="none")
        g_loss = (g_err * w).sum() / (w.sum() + 1e-8)
        return j_loss + 0.15 * g_loss, j_loss, g_loss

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
            opt.zero_grad(set_to_none=True)
            dq, gl = model(bx, bxz)
            loss, _, _ = loss_fn(dq, gl, byj, byg, bm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_xz = _zero_err_clone(va_x, x_mean_t, x_std_t, history, obs_dim)
            dq_v, gl_v = model(va_x, va_xz)
            va_loss, va_j, va_g = loss_fn(dq_v, gl_v, va_yj, va_yg, va_m)
            va_loss_f = float(va_loss.item())
            mae_deg = float(torch.rad2deg((dq_v[:, 0, :] - va_yj[:, 0, :]).abs()).mean().item())
            grip_acc = float(((torch.sigmoid(gl_v[:, 0, 0]) > 0.5) == (va_yg[:, 0, 0] > 0.5)).float().mean().item())

        if va_loss_f < best_val:
            best_val = va_loss_f
            torch.save(
                {
                    "schema": "b601_act_v2",
                    "state_dict": model.state_dict(),
                    "x_mean": x_mean,
                    "x_std": x_std,
                    "in_dim": int(X.shape[1]),
                    "hidden": 256,
                    "chunk": chunk,
                    "history": history,
                    "obs_dim": obs_dim,
                    "tactile_squash": tactile_squash,
                    "val_loss": va_loss_f,
                    "joint_mae_deg": mae_deg,
                    "grip_acc": grip_acc,
                },
                out_pt,
            )

        if ep in (1, 10, 30, 60, 90, epochs):
            row = {
                "epoch": ep,
                "train_loss": round(tr_loss / max(1, nb), 6),
                "val_loss": round(va_loss_f, 6),
                "val_joint_loss": round(float(va_j.item()), 6),
                "val_grip_bce": round(float(va_g.item()), 6),
                "step0_joint_mae_deg": round(mae_deg, 3),
                "step0_grip_acc": round(grip_acc, 4),
            }
            history_log.append(row)
            print(json.dumps(row), flush=True)

    summary = {
        "schema": "b601_act_v2",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "samples": int(len(X)),
        "epochs": epochs,
        "train_s": round(time.perf_counter() - t0, 2),
        "best_val_loss": round(best_val, 6),
        "out_pt": str(out_pt),
        "history": history_log,
    }
    out_pt.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class ActV2Runner:
    """Closed-loop inference wrapper for ACT-v2 with zero-error anchor + BCE hysteresis."""

    name = "act_v2_multimodal"
    backend = "pytorch_act_v2"
    binding = "torch_cpu"

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        temporal_ensemble: bool = False,
        decay: float = 0.5,
        close_thresh: float = 0.65,
        open_thresh: float = 0.35,
        max_contact_dq: float = 0.14,
    ) -> None:
        import torch
        import torch.nn as nn

        if torch.get_num_threads() > 2:
            torch.set_num_threads(1)

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.checkpoint_path = Path(checkpoint_path)
        self.x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
        self.history = int(ckpt["history"])
        self.chunk = int(ckpt["chunk"])
        self.obs_dim = int(ckpt["obs_dim"])
        self.tactile_squash = bool(ckpt.get("tactile_squash", False))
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

        ModelCls = _make_model_class(nn)
        self._model = ModelCls(int(ckpt["in_dim"]), hidden=int(ckpt["hidden"]), chunk_len=self.chunk)
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.eval()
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
            dq_pred, g_logits = self._model(tx, txz)
            dq_arr = dq_pred[0].numpy()
            p_arr = self._torch.sigmoid(g_logits[0, :, 0]).numpy()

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

        # Hysteresis prevents mid-carry flicker/drops
        if not self._grip_closed and p_close >= self.close_thresh:
            self._grip_closed = True
        elif self._grip_closed and p_close <= self.open_thresh:
            self._grip_closed = False

        # Extra tactile safety reflex: if carrying and jaw normal force drops, squeeze harder
        grip_val = 0.85 if self._grip_closed else 0.0
        normal = obs.get("observation.normal_n")
        if self._grip_closed and normal is not None and min(float(normal[0]), float(normal[1])) < 1.5:
            grip_val = 0.96

        # Smooth step limit while holding real contact object prevents flinging
        if normal is not None and (self._grip_closed or bool(obs.get("observation.grasped", False))):
            dq = np.clip(dq, -self.max_contact_dq, self.max_contact_dq)

        q_cur = np.asarray(obs["observation.state"][:6], dtype=np.float64)
        q_next = (q_cur + dq.astype(np.float64)).tolist()
        self.last_inference_us = (time.perf_counter() - t0) * 1e6
        return q_next + [grip_val], phase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dataset", type=Path)
    ap.add_argument("--episodes", type=int, default=520)
    ap.add_argument("--dagger-ckpt", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--init-pt", type=Path)
    ap.add_argument("--out", type=Path, default=Path("act_v2_policy.pt"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    if args.build_dataset:
        print(json.dumps(build_dataset_v2(args.build_dataset, n_episodes=args.episodes, policy_ckpt=args.dagger_ckpt), indent=2))
    elif args.train:
        print(json.dumps(train_gpu_v2(args.train, args.out, epochs=args.epochs, batch_size=args.batch, init_pt=args.init_pt), indent=2))
    else:
        ap.error("Specify --build-dataset or --train")


if __name__ == "__main__":
    main()

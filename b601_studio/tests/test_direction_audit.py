# Synthetic static-board sign recovery and rejection checks.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from b601_studio.backend.direction_audit import search, summarize
from b601_studio.backend.config import ARM_JOINTS, SOFT_LIMIT_MARGIN_RAD
from b601_studio.backend.kinematics import B601Kinematics, load_b601_urdf


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("signs", [[-1, 1, -1, 1, 1, -1], [1, -1, 1, -1, -1, 1]])
def test_offline_signs(signs: list[int], planned: bool) -> None:
    kin = B601Kinematics(load_b601_urdf())
    rng = np.random.default_rng(28)
    rows = []
    mount = np.eye(4)
    mount[:3, 3] = [35, 18, 74]
    board = np.eye(4)
    if planned:
        path = Path(__file__).resolve().parents[1]/"frontend/src/calibrationPoses.json"
        plan = json.loads(path.read_text(encoding="utf8"))
        assert plan["purpose"] == "simulation_preview_only"
        poses = np.array([p["q_rad"] for p in plan["poses"]])
        assert poses.shape == (9, 6)
        for axis, col in zip(ARM_JOINTS, poses.T, strict=True):
            assert axis.lower + SOFT_LIMIT_MARGIN_RAD <= col.min()
            assert col.max() <= axis.upper - SOFT_LIMIT_MARGIN_RAD
    else:
        poses = rng.normal([0, .6, .9, 0, 0, 0], .15, (12, 6))
    for i, q in enumerate(poses):
        t = kin.forward_kinematics(q).tcp_transform.copy()
        t[:3, 3] *= 1000
        if not i:
            board = t @ mount
            board[:3, 3] += board[:3, 2]*500
        g = np.linalg.inv(t @ mount) @ board
        view = dict(tick=i, R_camera_grid=g[:3, :3].tolist(), center_mm=g[:3, 3].tolist())
        rows.append(dict(stable=True, view=view, q_rad=[*(q*signs), 0.]))
    result = search(rows)
    assert result["direction"] == signs+[None]
    assert not any(result["direction_verified"])
    rows[-1]["view"]["center_mm"][0] += 40
    assert "direction" not in search(rows)


def test_static_bracket() -> None:
    views = [dict(tick=i, pixels=[[0., 0.]]*40, rms_px=.8) for i in range(5)]
    data = dict(square_mm=28, pattern=[5, 8], samples=views,
                before=dict(position_rad=[0.]*7), after=dict(position_rad=[0.]*7))
    assert search([summarize(data)])["status"] == "insufficient_poses"
    data["after"]["position_rad"][0] = .05
    assert search([summarize(data)])["status"] == "unstable"

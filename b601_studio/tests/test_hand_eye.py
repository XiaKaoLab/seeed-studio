# Validate transform direction and reject unpaired, degenerate or inconsistent poses.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from b601_studio.backend.hand_eye import analyze, pose, Matrix


def fixture_data(single_axis: bool = False) -> tuple[dict[str, Any], Matrix]:
    rng = np.random.default_rng(28)
    x = pose(cv2.Rodrigues(np.array([.2, -.3, .4]))[0], np.array([31., 15., 58.]))
    board = pose(np.eye(3), np.array([300., 40., 5.]))
    rows = []
    for i in range(10):
        v = rng.normal(0, .25, 3)
        if single_axis:
            v[:2] = 0
        g = pose(cv2.Rodrigues(v)[0], rng.normal([0, 0, 500], 30))
        t = board @ np.linalg.inv(g) @ np.linalg.inv(x)
        rows.append(dict(tick=i, R_camera_grid=g[:3, :3].tolist(), center_mm=g[:3, 3].tolist(),
                         base_from_tool_mm=t.tolist()))
    return dict(square_mm=28, pattern=[5, 8], samples=rows), x


def test_recovery_and_board_movement() -> None:
    data, x = fixture_data()
    result = analyze(data)
    np.testing.assert_allclose(result["tool_from_camera_mm"], x, atol=1e-8)
    assert result["loo_max_mm"] < 1e-8
    data["samples"][2]["center_mm"][0] += 30
    assert analyze(data)["status"] == "inconsistent_board"


def test_missing_and_degenerate() -> None:
    data, _ = fixture_data(True)
    with pytest.raises(ValueError, match="independent rotations"):
        analyze(data)
    for row in data["samples"]:
        del row["base_from_tool_mm"]
    assert analyze(data)["status"] == "insufficient_pairs"
    data["samples"][1]["tick"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        analyze(data)

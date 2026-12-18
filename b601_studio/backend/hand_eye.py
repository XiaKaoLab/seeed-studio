# Offline eye-in-hand calibration from paired base-to-tool and camera-to-grid poses.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]


def pose(rotation: Matrix, xyz_mm: Matrix) -> Matrix:
    t = np.eye(4)
    if rotation.shape != (3, 3) or xyz_mm.shape != (3,):
        raise ValueError("Invalid pose shape")
    t[:3, :3], t[:3, 3] = rotation, xyz_mm
    if (not np.isfinite(t).all() or np.linalg.det(rotation) <= 0 or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)):
        raise ValueError("Invalid rigid pose")
    return t


def angles(poses: list[Matrix]) -> Matrix:
    return np.array([cv2.Rodrigues(p[:3, :3] @ poses[0][:3, :3].T)[0].ravel()
                     for p in poses])


def fit(tool: list[Matrix], grid: list[Matrix]) -> Matrix:
    # Screening heuristics for offline data, not motion authorization.
    for group in (tool, grid):
        spectrum = np.linalg.svd(angles(group), compute_uv=False)
        if spectrum[1] < np.deg2rad(5):
            raise ValueError("Insufficient independent rotations")
    r, t = cv2.calibrateHandEye(
        [p[:3, :3] for p in tool], [p[:3, 3] for p in tool],
        [p[:3, :3] for p in grid], [p[:3, 3] for p in grid],
        method=cv2.CALIB_HAND_EYE_PARK)
    return pose(r, t.ravel())


def analyze(data: dict[str, Any]) -> dict[str, Any]:
    if data["pattern"] != [5, 8] or data["square_mm"] != 28:
        raise ValueError("Expected 5x8 inner corners at 28 mm")
    rows = data["samples"]
    if not rows or len({r["tick"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate observations")
    grid = [pose(np.asarray(r["R_camera_grid"], float), np.asarray(r["center_mm"], float))
            for r in rows]
    paired = [i for i, r in enumerate(rows) if "base_from_tool_mm" in r]
    report: dict[str, Any] = dict(samples=len(rows), paired=len(paired), diagnostic_only=True,
        rotation_from_first_max_deg=float(np.rad2deg(np.linalg.norm(angles(grid), axis=1).max())),
        center_span_mm=np.ptp(np.array([p[:3, 3] for p in grid]), axis=0).tolist())
    if len(paired) < 5:
        return dict(report, status="insufficient_pairs")
    tool = []
    for i in paired:
        p = np.asarray(rows[i]["base_from_tool_mm"], float)
        if p.shape != (4, 4) or not np.array_equal(p[3], [0, 0, 0, 1]):
            raise ValueError("Invalid base_from_tool_mm")
        tool.append(pose(p[:3, :3], p[:3, 3]))
    grid = [grid[i] for i in paired]
    errors = []
    for i in range(len(tool)):
        a, b = tool[:i]+tool[i+1:], grid[:i]+grid[i+1:]
        x = fit(a, b)
        held = tool[i] @ x @ grid[i]
        # Fixed board must reconstruct at the same base pose for the unseen sample.
        residual = [np.linalg.inv(t @ x @ g) @ held for t, g in zip(a, b)]
        errors.append([np.median([np.linalg.norm(d[:3, 3]) for d in residual]),
                       np.median([np.rad2deg(np.linalg.norm(cv2.Rodrigues(d[:3, :3])[0]))
                                  for d in residual])])
    mm, deg = np.max(errors, axis=0)
    report.update(loo_max_mm=float(mm), loo_max_deg=float(deg))
    if mm > 5 or deg > 2:
        return dict(report, status="inconsistent_board")
    return dict(report, status="offline_candidate", tool_from_camera_mm=fit(tool, grid).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline hand-eye data audit, no device access")
    parser.add_argument("input", type=Path)
    print(json.dumps(analyze(json.loads(parser.parse_args().input.read_text(encoding="utf8"))),
                     indent=2, allow_nan=False))

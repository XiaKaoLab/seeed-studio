# Offline direction hypotheses for fixed-board, eye-in-hand observations.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .hand_eye import analyze, angles, fit, pose
from .kinematics import B601Kinematics, load_b601_urdf

Row = dict[str, Any]


def summarize(record: Row) -> Row:
    if record["square_mm"] != 28 or record["pattern"] != [5, 8]:
        raise ValueError("Unexpected grid")
    views = record["samples"]
    q = np.array([record[key]["position_rad"] for key in ("before", "after")])
    if q.shape != (2, 7) or not np.isfinite(q).all() or len(views) < 3:
        raise ValueError("Incomplete capture")
    ticks = [v["tick"] for v in views]
    pixels = np.asarray([v["pixels"] for v in views])
    if pixels.shape != (len(views), 40, 2) or min(np.diff(ticks)) <= 0:
        raise ValueError("Invalid frame sequence")
    jitter = np.linalg.norm(np.ptp(pixels, axis=0), axis=1).max()
    drift = np.rad2deg(np.ptp(q, axis=0))
    errors = np.asarray([v["rms_px"] for v in views])
    return dict(view=views[len(views)//2], q_rad=q.mean(axis=0).tolist(),
                span_deg=drift.tolist(), pixel_span=float(jitter), frames=len(views),
                stable=bool(drift.max() <= .1 and jitter <= 2 and errors.max() <= 1.5))


def search(rows: list[Row]) -> Row:
    # Heuristics for offline screening only. Never change calibration or gate flags.
    report = dict(diagnostic_only=True, poses=len(rows), zero_verified=[False]*7,
                  direction_verified=[False]*7, assumptions="raw zero, fixed board and mount")
    if any(not r["stable"] for r in rows):
        return dict(report, status="unstable")
    if len(rows) < 7:
        return dict(report, status="insufficient_poses")
    q = np.asarray([r["q_rad"] for r in rows], float)
    if q.shape != (len(rows), 7) or not np.isfinite(q).all():
        raise ValueError("Invalid encoder data")
    views = [r["view"] for r in rows]
    if any(a["tick"] >= b["tick"] for a, b in zip(views, views[1:])):
        raise ValueError("Repeated or unordered pose")
    if np.any(np.ptp(q[:, :6], axis=0) < np.deg2rad(3)):
        return dict(report, status="insufficient_axis_span")
    grid = [pose(np.array(v["R_camera_grid"]), np.array(v["center_mm"])) for v in views]
    kin = B601Kinematics(load_b601_urdf())
    scores = []
    for signs in product((-1, 1), repeat=6):
        tool = [kin.forward_kinematics(a).tcp_transform.copy() for a in q[:, :6]*signs]
        for t in tool:
            t[:3, 3] *= 1000
        try:
            x = fit(tool, grid)
        except (ValueError, cv2.error):
            continue
        boards = [t @ x @ g for t, g in zip(tool, grid)]
        xyz = np.array([b[:3, 3] for b in boards])
        # Express rotation mismatch as displacement at a nominal 100 mm radius.
        score = np.sqrt(np.mean(np.sum((xyz-xyz.mean(axis=0))**2 +
                                       (100*angles(boards))**2, axis=1)))
        scores.append((float(score), signs, tool))
    scores.sort(key=lambda s: s[0])
    if len(scores) < 2:
        return dict(report, status="degenerate")
    best, signs, tool = scores[0]
    report.update(best_score=best, runner_up=scores[1][0], evaluated=len(scores))
    if scores[1][0]-best < 2:
        return dict(report, status="ambiguous")
    try:
        check = analyze(dict(square_mm=28, pattern=[5, 8], samples=[
            dict(v, base_from_tool_mm=t.tolist()) for v, t in zip(views, tool)]))
    except (ValueError, cv2.error):
        return dict(report, status="degenerate")
    if check["status"] != "offline_candidate":
        return dict(report, status=check["status"])
    return dict(report, status="offline_hypothesis", direction=list(signs)+[None], check=check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit ordered static capture files offline")
    parser.add_argument("files", type=Path, nargs="+")
    rows = [summarize(json.loads(p.read_text(encoding="utf8"))) for p in parser.parse_args().files]
    print(json.dumps(dict(report=search(rows), observations=rows), indent=2, allow_nan=False))

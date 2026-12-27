# Local RealSense D415 aligned RGB-D preview with frame-matched point measurements.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import asyncio
import threading
import time
import json
import struct
from .rgbd_scene import analyze
from .scene_tracks import SceneTracks, FORECAST_S
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

app = FastAPI()
lock = threading.Lock()
ready = threading.Condition(lock)
analysis_slot = threading.Lock()
frames: OrderedDict[int, tuple[float, bytes, bytes, np.ndarray, Any, float, np.ndarray]] = OrderedDict()
state: dict[str, Any] = {"error": "", "fps": 0, "until": 0, "running": False}
WIDTH, HEIGHT = 848, 480


def capture() -> None:
    # Bound OpenCV fan-out in the standalone camera process alongside telemetry.
    cv2.setNumThreads(2)
    pipeline = rs.pipeline()
    started = False
    try:
        devices = [d for d in rs.context().devices if d.get_info(rs.camera_info.name).endswith("D415")]
        if len(devices) != 1:
            raise RuntimeError("需要连接一台 D415")
        cfg = rs.config()
        cfg.enable_device(devices[0].get_info(rs.camera_info.serial_number))
        cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, 30)
        align = rs.align(rs.stream.color)
        profile = pipeline.start(cfg)
        started = True
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        begin = time.monotonic()
        count = 0
        while time.monotonic() < state["until"]:
            frameset = pipeline.wait_for_frames(2500)
            acquired = time.monotonic()
            pair = align.process(frameset)
            color, depth = pair.get_color_frame(), pair.get_depth_frame()
            if not color or not depth:
                continue
            z = np.asanyarray(depth.get_data()).copy()
            rgb = np.asanyarray(color.get_data())
            view = cv2.applyColorMap(np.clip(255-z*scale*150, 0, 255).astype("uint8"), cv2.COLORMAP_TURBO)
            view[z == 0] = 0
            images = [cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes()
                      for img in (rgb, view)]
            now = time.monotonic()
            count += 1
            with lock:
                frames[time.monotonic_ns()//1000] = (acquired, images[0], images[1], z,
                    color.profile.as_video_stream_profile().intrinsics, scale, rgb.copy())
                ready.notify_all()
                if len(frames) > 32:
                    frames.popitem(last=False)
                if now-begin >= 1:
                    state["fps"] = round(count/(now-begin), 1)
                    begin, count = now, 0
    except Exception as exc:
        state["error"] = str(exc)
    finally:
        if started:
            pipeline.stop()
        with lock:
            frames.clear()
            state["running"] = False


@app.get("/")
def page() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parents[1] / "frontend/d415.html")


def latest(after: int = 0) -> tuple[int, tuple[Any, ...]]:
    with lock:
        state["until"] = time.monotonic()+3
        if not state["running"]:
            state.update(running=True, fps=0)
            threading.Thread(target=capture, daemon=True).start()
        if after and frames and next(reversed(frames)) == after:
            ready.wait_for(lambda: not frames or next(reversed(frames)) != after, timeout=.12)
        if not frames:
            raise HTTPException(503, state["error"] or "正在启动 D415")
        key = next(reversed(frames))
        if time.monotonic()-frames[key][0] > .5:
            raise HTTPException(503, "画面已过期")
        return key, frames[key]


@app.post("/frame")
def frame() -> Response:
    key, (_, rgb, heat, z, _, _, _) = latest()
    return Response(rgb+heat, media_type="application/octet-stream", headers={
            "X-Tick": str(key), "X-Split": str(len(rgb)), "X-Fps": str(state["fps"]),
            "X-Valid": str(round(100*np.count_nonzero(z)/z.size,1))})


@app.get("/point")
def point(tick: int, x: int, y: int) -> dict[str, Any]:
    with lock:
        item = frames.get(tick)
    if not item or time.monotonic()-item[0] > 1:
        raise HTTPException(410, "该帧已过期，请重新点选")
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
        raise HTTPException(400, "像素越界")
    _, _, _, z, intr, scale, _ = item
    if not z[y,x]:
        raise HTTPException(422, "此处没有有效深度")
    xyz = rs.rs2_deproject_pixel_to_point(intr, [x,y], float(z[y,x])*scale)
    return {"mm": [round(v*1000,1) for v in xyz], "tick": tick}


@app.post("/scene")
def scene(stride: int = 2, after: int = 0) -> Response:
    _, _, data = scene_packet(stride, after)
    if not data:
        return Response(status_code=204)
    return Response(data, media_type="application/octet-stream")


def scene_packet(stride: int, after: int, ack_ms: float | None = None, compact: bool = False, tracks: SceneTracks | None = None) -> tuple[int, float, bytes]:
    if stride not in (1, 2, 4):
        raise HTTPException(400, "Invalid stride")
    with analysis_slot:
        key, (ts, rgb, heat, z, intr, scale, bgr) = latest(after)
        if key == after:
            return key, ts, b""
        start = time.monotonic()
        meta, raster = analyze(bgr, z, intr, scale, stride, compact=compact)
        if compact:
            meta['format'] = 'z14l2'
        if tracks is not None:
            meta.update(missing=tracks.update(ts, meta['objects']), capture_ms=round(ts*1000, 2),
                        horizon_ms=round(FORECAST_S*1000))
        done = time.monotonic()
    meta.update(tick=key, ack_ms=ack_ms, rgb=len(rgb), heat=len(heat), fps=state["fps"],
                valid=round(100*np.count_nonzero(z)/z.size,1),
                source_ms=round((done-ts)*1000,1),
                compute_ms=round((done-start)*1000,1))
    header = json.dumps(meta).encode()
    return key, ts, b"".join((struct.pack("<I",len(header)), header, rgb, heat, raster))


@app.websocket("/stream")
async def stream(ws: WebSocket, stride: int = 2, compact: bool = False) -> None:
    if stride not in (1,2,4) or ws.headers.get("origin") not in (
        "http://127.0.0.1:8618", "http://localhost:8618",
        "http://127.0.0.1:8601", "http://localhost:8601",
    ):
        await ws.close(code=1008)
        return
    await ws.accept()
    tracks = SceneTracks()
    async def prepare(after: int, ack_ms: float | None) -> tuple[int, float, bytes] | None:
        try:
            return await asyncio.to_thread(scene_packet, stride, after, ack_ms, compact, tracks)
        except HTTPException:
            return None

    async def deliver(key: int, ts: float, data: bytes) -> float | None:
        async with asyncio.timeout(3):
            await ws.send_bytes(data)
            if await ws.receive_text() != str(key):
                await ws.close(code=1008)
                return None
            return round((time.monotonic()-ts)*1000, 1)

    after = 0
    ack_ms = None
    packet = None
    try:
        while True:
            if packet is None:
                packet = await prepare(after, ack_ms)
            if packet is None:
                await ws.send_json({"detail": state["error"] or "等待 D415"})
                await asyncio.sleep(.25)
                continue
            key, ts, data = packet
            # Discard superseded work after a slow acknowledgement.
            with lock:
                superseded = bool(frames) and next(reversed(frames)) != key
            if not data or (superseded and time.monotonic()-ts > .075) or time.monotonic()-ts > .5:
                packet = None
                continue
            # One in flight, one being prepared. ACK timing travels two frames later.
            ack_ms, packet = await asyncio.gather(deliver(key, ts, data), prepare(key, ack_ms))
            if ack_ms is None:
                return
            after = key
    except WebSocketDisconnect:
        return
    except TimeoutError:
        await ws.close(code=1013)


@app.get("/viewer.js")
def viewer() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parents[1]/"frontend/d415.js", media_type="text/javascript")


@app.get("/three/{name}")
def three(name: str) -> FileResponse:
    base = Path(__file__).resolve().parents[1]/"frontend/node_modules/three"
    paths = {"three.module.js": "build/three.module.js", "three.core.js": "build/three.core.js",
             "OrbitControls.js": "examples/jsm/controls/OrbitControls.js"}
    if name not in paths:
        raise HTTPException(404)
    return FileResponse(base/paths[name], media_type="text/javascript")

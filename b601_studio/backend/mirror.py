# Local-only USB mirror service. No motion controller is instantiated.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
from __future__ import annotations

import asyncio
import ctypes
import math
import struct
import time
from pathlib import Path
from typing import Any, Callable

import serial
from serial.tools.list_ports import comports
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from .config import MESHES_DIR
from .mirror_clock import MirrorClock
from .kinematics import load_b601_urdf

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend/dist"
CMD = b"T2ID-a61bc410-A"
app = FastAPI()
app.mount("/meshes", StaticFiles(directory=MESHES_DIR))
app.mount("/assets", StaticFiles(directory=DIST / "assets"))
busy = asyncio.Lock()


@app.get("/mirror")
def page() -> FileResponse:
    return FileResponse(DIST / "index.html")


@app.get("/api/robot/model")
def model() -> dict[str, Any]:
    return {"urdf": load_b601_urdf().to_scene_dict()}


def collect(publish: Callable[[dict[str, Any]], None], alive: Callable[[], bool]) -> None:
    decode = ctypes.CDLL(str(ROOT / "logs/t2can/mirror.dll")).mirror_decode
    decode.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)]
    decode.restype = ctypes.c_uint8
    candidates = [p.device for p in comports() if (p.vid, p.pid) == (0x303A, 0x1001)]
    if len(candidates) != 1:
        raise RuntimeError("需要唯一的 ESP32-S3 USB 串口")
    with serial.Serial(candidates[0], 115200, timeout=.015, write_timeout=.15) as port:
        def expect(marker: bytes) -> str:
            until = time.monotonic() + 3
            buf = bytearray()
            while time.monotonic() < until:
                buf.extend(port.read_until())
                if marker.startswith(b"BATCH") and b"BATCH " in buf and buf.endswith(b"\n"):
                    fields = buf[buf.index(b"BATCH "):].split()
                    if fields[:5] != marker.split():
                        detail = b" ".join(fields[:5]).decode("ascii", "replace")
                        raise RuntimeError(f"七轴身份核验失败 · {detail}")
                if marker in buf and buf.endswith(b"\n"):
                    return buf[buf.index(marker):].decode("ascii", "replace").strip()
            raise RuntimeError("板端未确认 " + marker.decode())

        expect(b"MIRROR1 LISTEN 1000000 A=OK")
        port.write(CMD + b"0")
        expect(b"internal=1 issued=1 match=1")
        port.write(CMD + b"1")
        expect(b"BATCH 0 7 7 0 ")
        if not alive():
            return
        port.write(CMD + b"2")
        buf = bytearray()
        output = (ctypes.c_double * 4)()
        latest: dict[int, tuple[float, dict[str, Any]]] = {}
        seq = None
        clock = MirrorClock()
        count = lost = bad = 0
        start = beat = sent = last = time.monotonic()
        try:
            while alive():
                buf.extend(port.read(max(1, port.in_waiting)))
                now = time.monotonic()
                if now - last > .25 or now - beat > .4:
                    raise RuntimeError("遥测超时，已停止续期")
                if now - beat >= .1:
                    port.write(CMD + b"3")
                    beat = now
                while len(buf) >= 24:
                    if not buf.startswith(b"\xb6\x01"):
                        del buf[0]
                        continue
                    packet = bytes(buf[:24])
                    axis = decode(packet, output)
                    if not axis:
                        bad += 1
                        clock.reset()
                        del buf[0]
                        continue
                    del buf[:24]
                    number, tick = struct.unpack_from("<II", packet, 2)
                    if seq is not None and number != (seq + 1) & 0xffffffff:
                        lost += (number - seq - 1) & 0xffffffff
                        clock.reset()
                    seq = number
                    count += 1
                    last = now
                    q, v, torque, temp = output
                    clock.push(axis, tick, q)
                    latest[axis] = (now, dict(name=f"joint{axis}" if axis < 7 else "gripper",
                        deg=math.degrees(q), velocity=v, torque=torque,
                        temp=temp, tick_us=tick))
                if clock.pose is not None and now - sent >= 1/30:
                    clock.refresh()
                    if clock.pose is None:
                        continue
                    joints = [dict(latest[i][1], q_actual=clock.pose[i-1],
                                   age_ms=round((now-latest[i][0])*1000, 1))
                              for i in range(1,8)]
                    if max(j["age_ms"] for j in joints) > 50:
                        raise RuntimeError("单轴数据过期")
                    publish(dict(joints=joints, count=count, lost=lost, bad=bad,
                                 span_us=clock.span_us, pose_lag_us=clock.now_us-clock.target_us,
                                 pose_tick_us=clock.target_us, aligned=clock.cycles, resets=clock.resets,
                                 fps=round(count/(now-start)), mode="MIRROR"))
                    sent = now
        finally:
            port.write(CMD + b"4")
            stopped = expect(b"STOP ")
            print(stopped, flush=True)
            if "off=1 late=0 bad=0 errors=0" not in stopped:
                raise RuntimeError(stopped)


@app.websocket("/mirror/live")
async def stream(ws: WebSocket) -> None:
    if ws.headers.get("origin") != "http://127.0.0.1:8617" or busy.locked():
        await ws.close()
        return
    async with busy:
        await ws.accept()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(1)
        def put(data: dict[str, Any]) -> None:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(data)
        reader = asyncio.create_task(ws.receive_text())
        worker = asyncio.create_task(asyncio.to_thread(
            collect, lambda data: loop.call_soon_threadsafe(put, data), lambda: not reader.done()))
        try:
            while not reader.done() and not worker.done():
                try:
                    data = await asyncio.wait_for(queue.get(), .1)
                except asyncio.TimeoutError:
                    continue
                await asyncio.wait_for(ws.send_json(data), .3)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            try:
                await worker
            except Exception as exc:
                print(str(exc), flush=True)
                if not reader.cancelled():
                    return
                await ws.send_json({"error": str(exc)})
            if reader.cancelled():
                await ws.close()


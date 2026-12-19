# B601-RS control API with explicit stop-confirmation failures.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""FastAPI + WebSocket server for B601-RS Bottom-Up Control Studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import MESHES_DIR, PRESET_POSES
from .controller import B601Controller
from .protocol import PARAMETER_TABLE
from .rust_bridge import RustKernelBridge

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"

controller = B601Controller(defer_virtual_enable=True)
rust_kernel = RustKernelBridge()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    controller.start()
    try:
        yield
    finally:
        controller.stop()


app = FastAPI(title="Seeed B601-RS Studio", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Schemas ───────────────────────────────────────────────────────

class ModeRequest(BaseModel):
    mode: str


class JointMitRequest(BaseModel):
    q_des: float | None = None
    kp: float | None = None
    kd: float | None = None
    tau_ff: float | None = None


class GravityRequest(BaseModel):
    feedforward: bool | None = None
    gain: float | None = None
    sim_gravity_enabled: bool | None = None
    coupled: bool | None = None


class PoseMoveRequest(BaseModel):
    joints: list[float]
    duration: float = 1.5


class CartesianRequest(BaseModel):
    xyz: list[float]
    rpy: list[float] | None = None
    lock_orientation: bool | None = None
    gripper: float | None = None


class WaypointRecordRequest(BaseModel):
    name: str | None = None
    duration: float = 1.8


class PlayTrajectoryRequest(BaseModel):
    loop: bool = False


class ParamWriteRequest(BaseModel):
    param_name: str
    value: float | int


class RawCanRequest(BaseModel):
    comm_type: int
    extra_data: int
    device_id: int
    data_hex: str = "00 00 00 00 00 00 00 00"


class BusSwitchRequest(BaseModel):
    interface: str
    channel: str = "can0"
    bitrate: int = 1_000_000


class FaultInjectRequest(BaseModel):
    can_id: int
    fault_name: str


class NudgeRequest(BaseModel):
    can_id: int
    torque_nm: float
    duration: float = 0.35


class CaptureToggleRequest(BaseModel):
    capture_periodic: bool


class SafetyProfileRequest(BaseModel):
    profile: str


class SafetyGuardsRequest(BaseModel):
    z_fence_enabled: bool | None = None
    table_z_min_mm: float | None = None
    collision_guard_enabled: bool | None = None
    collision_sensitivity: float | None = None
    collision_reflex: str | None = None


class ImpedanceRequest(BaseModel):
    stiffness_n_m: list[float] | None = None
    damping_ns_m: list[float] | None = None
    target_xyz_m: list[float] | None = None


class TcpWrenchRequest(BaseModel):
    force_xyz_n: list[float]
    duration_s: float = 0.45


class TimeoutAuditRequest(BaseModel):
    apply_safe_default: bool = False
    timeout_ms: int = 300


class SafeJogRequest(BaseModel):
    can_id: int
    delta_deg: float


class JointCalibUpdateRequest(BaseModel):
    direction: int | None = None
    direction_verified: bool | None = None
    zero_verified: bool | None = None


class DurationRequest(BaseModel):
    duration_s: float = 15.0


# ── Robot Metadata & Telemetry ────────────────────────────────────────────

@app.get("/api/robot/model")
def get_robot_model() -> dict[str, Any]:
    return {
        "urdf": controller.urdf.to_scene_dict(),
        "presets": PRESET_POSES,
        "parameters": [
            {
                "id": f"0x{p.param_id:04X}",
                "name": p.name,
                "unit": p.unit,
                "description": p.description,
                "writable": p.writable,
                "fmt": p.fmt,
            }
            for p in PARAMETER_TABLE.values()
        ],
    }


@app.get("/api/perf/stages")
def cycle_profile() -> dict[str, Any]:
    return controller.cycle_profile()


@app.get("/api/state")
def get_state(after_seq: int = 0) -> dict[str, Any]:
    return controller.telemetry(after_can_seq=after_seq)


# ── Power, Safety & Mode Controls ─────────────────────────────────────────

@app.post("/api/enable")
def enable_all() -> dict[str, Any]:
    try:
        return controller.enable_all()
    except (PermissionError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _stop_response(result: dict[str, Any]) -> JSONResponse:
    if result["ok"]:
        return JSONResponse(result)
    return JSONResponse({**result, "detail": result["reason"] + "，机械停稳未验证"}, status_code=409)


@app.post("/api/disable")
def disable_all(clear_fault: bool = False) -> JSONResponse:
    return _stop_response(controller.disable_all(clear_fault=clear_fault))


@app.post("/api/estop")
def emergency_stop() -> JSONResponse:
    return _stop_response(controller.emergency_stop())


@app.post("/api/mode")
def set_mode(req: ModeRequest) -> JSONResponse:
    try:
        result = controller.set_mode(req.mode)
        return _stop_response(result) if req.mode == "IDLE" else JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/joints/{can_id}/enable")
def enable_joint(can_id: int) -> dict[str, Any]:
    try:
        return controller.enable_joint(can_id)
    except (PermissionError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/joints/{can_id}/disable")
def disable_joint(can_id: int, clear_fault: bool = False) -> JSONResponse:
    return _stop_response(controller.disable_joint(can_id, clear_fault=clear_fault))


@app.post("/api/joints/{can_id}/zero")
def set_zero(can_id: int) -> dict[str, Any]:
    try:
        return controller.set_zero(can_id)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/safety")
def get_safety() -> dict[str, Any]:
    return controller.safety.status_dict()


@app.post("/api/safety/profile")
def set_safety_profile(req: SafetyProfileRequest) -> dict[str, Any]:
    try:
        return controller.set_safety_profile(req.profile)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/safety/guards")
def set_safety_guards(req: SafetyGuardsRequest) -> dict[str, Any]:
    return controller.set_safety_guards(
        z_fence_enabled=req.z_fence_enabled,
        table_z_min_mm=req.table_z_min_mm,
        collision_guard_enabled=req.collision_guard_enabled,
        collision_sensitivity=req.collision_sensitivity,
        collision_reflex=req.collision_reflex,
    )


@app.post("/api/impedance")
def set_impedance(req: ImpedanceRequest) -> dict[str, Any]:
    return controller.set_impedance_options(
        stiffness_n_m=req.stiffness_n_m,
        damping_ns_m=req.damping_ns_m,
        target_xyz_m=req.target_xyz_m,
    )


@app.post("/api/sim/wrench")
def apply_tcp_wrench(req: TcpWrenchRequest) -> dict[str, Any]:
    try:
        return controller.apply_tcp_wrench(req.force_xyz_n, duration_s=req.duration_s)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Audit Events & 5s Flight Blackbox ─────────────────────────────────────

@app.get("/api/logs/events")
def get_audit_events(limit: int = 50) -> dict[str, Any]:
    return {"events": controller.logger.recent_events(limit=max(1, min(200, limit)))}


@app.get("/api/logs/blackbox")
def get_blackbox_info() -> dict[str, Any]:
    return {
        "status": controller.logger.status_dict(),
        "files": controller.logger.list_blackbox_files(),
    }


@app.post("/api/logs/blackbox/dump")
def dump_blackbox_manual(reason: str = "手动触发黑匣子快照") -> dict[str, Any]:
    filename = controller.logger.trigger_blackbox_dump(
        reason=reason,
        tag="manual",
        can_frames=controller.bus.get_recent_frames(limit=60),
        safety_status=controller.safety.status_dict(),
    )
    return {"ok": True, "file": filename}


# ── Stage 2 Cold-Start Commissioning & Calibration ────────────────────────

@app.get("/api/commissioning/status")
def get_commissioning_status() -> dict[str, Any]:
    return controller.get_commissioning_status()


@app.post("/api/commissioning/timeout")
def audit_can_timeouts(req: TimeoutAuditRequest) -> dict[str, Any]:
    return controller.audit_can_timeouts(
        apply_safe_default=req.apply_safe_default,
        timeout_ms=req.timeout_ms,
    )


@app.post("/api/commissioning/jog")
def safe_single_axis_jog(req: SafeJogRequest) -> dict[str, Any]:
    try:
        return controller.safe_single_axis_jog(req.can_id, req.delta_deg)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/commissioning/joint/{can_id}")
def update_joint_calibration(can_id: int, req: JointCalibUpdateRequest) -> dict[str, Any]:
    try:
        return controller.update_joint_calibration(
            can_id=can_id,
            direction=req.direction,
            direction_verified=req.direction_verified,
            zero_verified=req.zero_verified,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/commissioning/reset")
def reset_commissioning() -> dict[str, Any]:
    return controller.reset_commissioning()


# ── Stage 3 Closed-Loop Bench, Gravity ID, Drift & Soak ───────────────────

@app.get("/api/stage3/status")
def get_stage3_status() -> dict[str, Any]:
    return controller.get_stage3_status()


@app.post("/api/stage3/benchmark")
def run_stage3_benchmark() -> dict[str, Any]:
    return controller.run_stage3_benchmark()


@app.post("/api/stage3/gravity_id")
def run_stage3_gravity_id() -> dict[str, Any]:
    return controller.run_stage3_gravity_id()


@app.post("/api/stage3/drift_test")
def start_stage3_drift_test(req: DurationRequest) -> dict[str, Any]:
    try:
        return controller.start_stage3_drift_test(duration_s=req.duration_s)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/stage3/soak/start")
def start_stage3_soak(req: DurationRequest) -> dict[str, Any]:
    try:
        return controller.start_stage3_soak(duration_s=req.duration_s)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/stage3/soak/stop")
def stop_stage3_soak() -> dict[str, Any]:
    return controller.stop_stage3_soak()


# ── Stage 4 Rust Real-Time Kernel Benchmark ───────────────────────────────

@app.get("/api/stage4/rust/status")
def get_rust_status() -> dict[str, Any]:
    return rust_kernel.status_dict()


@app.post("/api/stage4/rust/benchmark")
def run_rust_benchmark(iterations: int = 2000, target_hz: float = 500.0) -> dict[str, Any]:
    return rust_kernel.benchmark_python_vs_rust(iterations=iterations, target_hz=target_hz)


@app.post("/api/dynamics/payload")
def set_or_estimate_payload(mass_kg: float | None = None, auto_estimate: bool = False) -> dict[str, Any]:
    with controller._lock:
        if auto_estimate:
            q6 = [j.q_actual for j in controller.joints[:6]]
            bundle = controller.kin.compute_state_bundle(q6, controller.joints[6].q_actual)
            return controller.dynamics.estimate_payload_mass_kg(
                Jv_3x6=bundle.jacobian[:3, :],
                tau_actual_6_nm=[j.tau_actual for j in controller.joints[:6]],
                tau_g_unloaded_6_nm=bundle.gravity_torques,
                apply_immediately=True,
            )
        if mass_kg is not None:
            m = controller.dynamics.set_payload_mass_kg(mass_kg)
            return {"payload_mass_kg": m}
        return controller.dynamics.status_dict()


@app.post("/api/joints/{can_id}/mit")
def update_joint_mit(can_id: int, req: JointMitRequest) -> dict[str, Any]:
    try:
        return controller.update_joint_mit(
            can_id=can_id,
            q_des=req.q_des,
            kp=req.kp,
            kd=req.kd,
            tau_ff=req.tau_ff,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/gravity")
def update_gravity(req: GravityRequest) -> dict[str, Any]:
    try:
        return controller.set_gravity_options(
            feedforward=req.feedforward, gain=req.gain,
            sim_gravity_enabled=req.sim_gravity_enabled, coupled=req.coupled,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/move/pose")
def move_pose(req: PoseMoveRequest) -> dict[str, Any]:
    try:
        return controller.move_to_pose(req.joints, duration=req.duration)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/move/preset/{preset_key}")
def move_preset(preset_key: str) -> dict[str, Any]:
    try:
        return controller.move_to_preset(preset_key)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/move/cartesian")
def move_cartesian(req: CartesianRequest) -> dict[str, Any]:
    try:
        return controller.set_cartesian_target(
            xyz=req.xyz,
            rpy=req.rpy,
            lock_orientation=req.lock_orientation,
            gripper=req.gripper,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Waypoints & Trajectory ────────────────────────────────────────────────

@app.post("/api/waypoints/record")
def record_waypoint(req: WaypointRecordRequest) -> dict[str, Any]:
    return controller.record_waypoint(name=req.name, duration=req.duration)


@app.delete("/api/waypoints/{wp_id}")
def delete_waypoint(wp_id: str) -> dict[str, Any]:
    return controller.delete_waypoint(wp_id)


@app.post("/api/waypoints/clear")
def clear_waypoints() -> dict[str, Any]:
    return controller.clear_waypoints()


@app.post("/api/trajectory/play")
def play_trajectory(req: PlayTrajectoryRequest) -> dict[str, Any]:
    try:
        return controller.play_trajectory(loop=req.loop)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/trajectory/stop")
def stop_trajectory() -> dict[str, Any]:
    return controller.stop_trajectory()


# ── Low-Level CAN & RobStride Protocol Lab ────────────────────────────────

@app.get("/api/can/interfaces")
def get_can_interfaces() -> dict[str, Any]:
    return controller.hardware_info()


@app.post("/api/can/switch")
def switch_can_bus(req: BusSwitchRequest) -> dict[str, Any]:
    try:
        return controller.switch_bus(req.interface, req.channel, req.bitrate)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/can/scan")
def scan_can_bus() -> dict[str, Any]:
    return {"devices": controller.scan_bus()}


@app.get("/api/can/param/{can_id}/{param_name}")
def read_can_param(can_id: int, param_name: str) -> dict[str, Any]:
    try:
        return controller.read_parameter(can_id, param_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/can/param/{can_id}")
def write_can_param(can_id: int, req: ParamWriteRequest) -> dict[str, Any]:
    try:
        return controller.write_parameter(can_id, req.param_name, req.value)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/can/raw")
def send_raw_can(req: RawCanRequest) -> dict[str, Any]:
    try:
        return controller.send_raw_frame(
            comm_type=req.comm_type,
            extra_data=req.extra_data,
            device_id=req.device_id,
            data_hex=req.data_hex,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/can/capture")
def toggle_capture(req: CaptureToggleRequest) -> dict[str, Any]:
    return controller.set_can_capture_periodic(req.capture_periodic)


@app.post("/api/can/clear")
def clear_can_log() -> dict[str, Any]:
    controller.bus.clear_history()
    return {"ok": True}


@app.post("/api/sim/fault")
def inject_sim_fault(req: FaultInjectRequest) -> dict[str, Any]:
    try:
        return controller.inject_fault(req.can_id, req.fault_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sim/nudge")
def virtual_nudge(req: NudgeRequest) -> dict[str, Any]:
    try:
        return controller.virtual_nudge(req.can_id, req.torque_nm, req.duration)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Frontier Engines API (RNEA, S-Curve, Rust 500 Hz Daemon, LeRobot) ────

class FrontierOptionsRequest(BaseModel):
    rnea_feedforward: bool | None = None
    scurve_online: bool | None = None


class RustDaemonBenchRequest(BaseModel):
    cycles: int = 500
    hz: int = 500


class LeRobotStartRequest(BaseModel):
    task_prompt: str = "pick_and_place"


@app.get("/api/frontier/status")
def get_frontier_status() -> dict[str, Any]:
    return controller.get_frontier_status()


@app.post("/api/frontier/options")
def set_frontier_options(req: FrontierOptionsRequest) -> dict[str, Any]:
    return controller.set_frontier_options(
        rnea_feedforward=req.rnea_feedforward,
        scurve_online=req.scurve_online,
    )


@app.post("/api/frontier/rust-daemon")
def run_rust_daemon_bench(req: RustDaemonBenchRequest) -> dict[str, Any]:
    try:
        return controller.run_rust_daemon_bench(cycles=req.cycles, hz=req.hz)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/frontier/lerobot/start")
def start_lerobot_recording(req: LeRobotStartRequest) -> dict[str, Any]:
    return controller.start_lerobot_recording(task_prompt=req.task_prompt)


@app.post("/api/frontier/lerobot/stop")
def stop_lerobot_recording() -> dict[str, Any]:
    return controller.stop_lerobot_recording()


@app.post("/api/frontier/lerobot/replay")
def replay_lerobot_episode() -> dict[str, Any]:
    try:
        return controller.replay_latest_lerobot_episode()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class NlCommandRequest(BaseModel):
    text: str


@app.post("/api/frontier/nl-command")
def execute_nl_command(req: NlCommandRequest) -> dict[str, Any]:
    try:
        return controller.execute_nl_command(req.text)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── 25 Hz Closed-Loop Embodied Policy API ────────────────────────────────

@app.get("/api/policy/status")
def get_policy_status() -> dict[str, Any]:
    return controller.get_policy_status()


class PolicyModeRequest(BaseModel):
    mode: str = ""


@app.post("/api/policy/mode")
def set_policy_mode(req: PolicyModeRequest) -> dict[str, Any]:
    try:
        return controller.set_policy_mode(req.mode)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/policy/start")
def start_policy(req: PolicyModeRequest | None = None) -> dict[str, Any]:
    try:
        return controller.start_policy(req.mode if req else None)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/policy/stop")
def stop_policy() -> dict[str, Any]:
    return controller.stop_policy()


@app.post("/api/policy/train")
def train_policy() -> dict[str, Any]:
    try:
        return controller.train_embodied_policy()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── PBVS 3D Visual Servoing Pick & Place API ─────────────────────────────

class ContactRequest(BaseModel):
    enabled: bool
    mass_kg: float = Field(default=0.08, ge=0.01, le=0.5)
    friction: float = Field(default=0.9, ge=0.0, le=2.0)


@app.post("/api/pbvs/contact")
def configure_contact(req: ContactRequest) -> dict[str, Any]:
    try:
        return controller.set_contact_scene(req.enabled, req.mass_kg, req.friction)
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="接触仿真需要安装 MuJoCo") from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class PbvsSceneRequest(BaseModel):
    object_xyz_m: list[float] | None = None
    place_xyz_m: list[float] | None = None


@app.post("/api/pbvs/scene")
def update_pbvs_scene(req: PbvsSceneRequest) -> dict[str, Any]:
    try:
        return controller.set_pbvs_scene(
            object_xyz_m=req.object_xyz_m,
            place_xyz_m=req.place_xyz_m,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/pbvs/pick-place")
def execute_pbvs_pick_place(req: PbvsSceneRequest) -> dict[str, Any]:
    try:
        return controller.execute_pbvs_pick_place(
            object_xyz_m=req.object_xyz_m,
            place_xyz_m=req.place_xyz_m,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── WebSocket Live Telemetry Stream (30 Hz) ───────────────────────────────

@app.websocket("/ws/telemetry")
async def telemetry_ws(ws: WebSocket) -> None:
    await ws.accept()
    last_seq = 0
    try:
        while True:
            payload = controller.telemetry(after_can_seq=last_seq)
            frames = payload.get("can_frames", [])
            if frames:
                last_seq = frames[-1]["seq"]
            await ws.send_json(payload)
            await asyncio.sleep(1.0 / 30.0)
    except WebSocketDisconnect:
        return
    except Exception:
        return


# ── Static Official STL Meshes & Built Frontend ───────────────────────────

if MESHES_DIR.exists():
    app.mount("/meshes", StaticFiles(directory=str(MESHES_DIR)), name="meshes")

if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")

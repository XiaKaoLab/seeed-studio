# B601-RS control API with explicit stop-confirmation failures.
# Created on 2026-12-19, updated 2026-12-25
# @author: https://github.com/Linmoqian
"""FastAPI + WebSocket server for B601-RS Bottom-Up Control Studio."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import MESHES_DIR, PRESET_POSES
from .controller import B601Controller
from .protocol import PARAMETER_TABLE
from .rust_bridge import RustKernelBridge
from .chat_stream import StreamRequest, stream_response, steer_stream
from .taichu import router as taichu_router
from .taichu_control import ChunkRequest, ControlRequest, run_control, submit_chunk, tool_catalog
from .model_profiles import local_request, router as model_router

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
app.include_router(taichu_router)
app.include_router(model_router)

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
    compliant_enabled: bool | None = None
    ori_stiffness_nm_rad: list[float] | None = None
    damping_ratio: float | None = None
    stiction_scale: float | None = None
    int_scale: float | None = None
    torque_limit_nm: float | None = None


class DynamicsOptionsRequest(BaseModel):
    friction_comp_enabled: bool | None = None
    use_passive_load_friction: bool | None = None
    fric_scale: float | None = None
    rs06_knee_enabled: bool | None = None
    rs06_knee_in_sim: bool | None = None
    gmo_enabled: bool | None = None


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


@app.post("/api/disable/recover")
def disable_recover(clear_fault: bool = False, max_attempts: int = 3) -> JSONResponse:
    attempts = max(1, min(int(max_attempts), 5))
    result = controller.disable_all(clear_fault=clear_fault)
    for _ in range(attempts - 1):
        if result["ok"] or result.get("unsafe_ids"):
            break
        time.sleep(0.03)
        result = controller.disable_all(clear_fault=clear_fault)
    return _stop_response(result)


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
        compliant_enabled=req.compliant_enabled,
        ori_stiffness_nm_rad=req.ori_stiffness_nm_rad,
        damping_ratio=req.damping_ratio,
        stiction_scale=req.stiction_scale,
        int_scale=req.int_scale,
        torque_limit_nm=req.torque_limit_nm,
    )


@app.post("/api/dynamics/options")
def set_dynamics_options(req: DynamicsOptionsRequest) -> dict[str, Any]:
    return controller.set_dynamics_options(
        friction_comp_enabled=req.friction_comp_enabled,
        use_passive_load_friction=req.use_passive_load_friction,
        fric_scale=req.fric_scale,
        rs06_knee_enabled=req.rs06_knee_enabled,
        rs06_knee_in_sim=req.rs06_knee_in_sim,
        gmo_enabled=req.gmo_enabled,
    )


@app.post("/api/gmo/zero")
def zero_gmo_bias() -> dict[str, Any]:
    return controller.zero_gmo_bias()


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
    checkpoint_path: str | None = None


class PolicyLoadRequest(BaseModel):
    spec: str = Field(..., min_length=1)
    action_space: str = "joint_abs"
    max_step_rad: float = Field(default=0.35, ge=0.0, le=3.14)
    timeout_ms: float = Field(default=0.0, ge=0.0, le=5000.0)
    grip_invert: bool = False


@app.post("/api/policy/mode")
def set_policy_mode(req: PolicyModeRequest) -> dict[str, Any]:
    try:
        return controller.set_policy_mode(req.mode, checkpoint_path=req.checkpoint_path)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/policy/load")
def load_policy_any(req: PolicyLoadRequest) -> dict[str, Any]:
    try:
        return controller.load_policy_harness(
            req.spec,
            action_space=req.action_space,
            max_step_rad=req.max_step_rad,
            timeout_ms=req.timeout_ms,
            grip_invert=req.grip_invert,
        )
    except (FileNotFoundError, ValueError, TypeError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class LLMHarnessRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str = "rule"
    dry_run: bool = False
    max_steps: int = Field(default=1, ge=1, le=6)
    fast_path: bool = False
    image_b64: str | None = None
    include_camera: bool = False
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


@app.get("/api/harness/tools")
def harness_tools():
    return tool_catalog(controller.bus.is_virtual)


app.post("/api/harness/stream/{stream_id}/steer", dependencies=[Depends(local_request)])(steer_stream)


@app.post("/api/harness/action-chunk", dependencies=[Depends(local_request)])
def action_chunk(req: ChunkRequest):
    try:
        return submit_chunk(controller, req)
    except (PermissionError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/harness/stream", dependencies=[Depends(local_request)])
def stream_chat(req: StreamRequest):
    return stream_response(controller, req)


@app.post("/api/harness/taichu", dependencies=[Depends(local_request)])
def taichu_command(req: ControlRequest):
    try:
        return run_control(controller, req)
    except (PermissionError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/harness/llm")
def run_llm_harness(req: LLMHarnessRequest) -> dict[str, Any]:
    from .llm_harness import EmbodiedLLMHarness, LLMConfig

    img_b64 = req.image_b64
    if req.include_camera and not img_b64:
        try:
            import base64
            from . import d415 as _d415_mod
            if hasattr(_d415_mod, "frame"):
                f = _d415_mod.frame()
                if isinstance(f, dict) and f.get("color"):
                    img_b64 = str(f["color"])
                elif isinstance(f, (bytes, bytearray)):
                    img_b64 = base64.b64encode(f).decode("ascii")
        except Exception:
            img_b64 = None
    cfg = LLMConfig(temperature=req.temperature, api_key=req.api_key, base_url=req.base_url)
    try:
        return EmbodiedLLMHarness(req.model, config=cfg).run(
            req.prompt,
            controller,
            image_b64=img_b64,
            dry_run=req.dry_run,
            max_steps=req.max_steps,
            fast_path=req.fast_path,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (ValueError, TypeError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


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


# ── Dynamic Grasping (Moving-Target Tracking & Intercept) API ─────────────

class DynamicGraspStartRequest(BaseModel):
    place_xyz_m: list[float] | None = None
    object_xyz_m: list[float] | None = None
    velocity_m_s: list[float] | None = None
    sim_mode: str | None = None


class DynamicTargetRequest(BaseModel):
    xyz_m: list[float] | None = None
    velocity_m_s: list[float] | None = None
    timestamp_s: float | None = None
    track_id: int | None = None
    source: str = "external"
    sim_enabled: bool | None = None
    sim_mode: str = "linear"
    amp_m: float = Field(default=0.08, ge=0.01, le=0.18)
    freq_hz: float = Field(default=0.35, ge=0.05, le=1.0)


@app.get("/api/dynamic-grasp/status")
def get_dynamic_grasp_status() -> dict[str, Any]:
    return controller.get_dynamic_grasp_status()


@app.post("/api/dynamic-grasp/start")
def start_dynamic_grasp(req: DynamicGraspStartRequest) -> dict[str, Any]:
    try:
        return controller.start_dynamic_grasp(
            place_xyz_m=req.place_xyz_m,
            object_xyz_m=req.object_xyz_m,
            velocity_m_s=req.velocity_m_s,
            sim_mode=req.sim_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dynamic-grasp/stop")
def stop_dynamic_grasp() -> dict[str, Any]:
    return controller.stop_dynamic_grasp()


@app.post("/api/dynamic-grasp/target")
def update_dynamic_grasp_target(req: DynamicTargetRequest) -> dict[str, Any]:
    try:
        if req.sim_enabled is not None:
            return controller.configure_dynamic_target_sim(
                enabled=req.sim_enabled,
                mode=req.sim_mode,
                velocity_m_s=req.velocity_m_s,
                origin_xyz_m=req.xyz_m,
                amp_m=req.amp_m,
                freq_hz=req.freq_hz,
            )
        if req.xyz_m is None:
            raise ValueError("请提供 xyz_m 或设置 sim_enabled")
        return controller.update_dynamic_target(
            xyz_m=req.xyz_m,
            velocity_m_s=req.velocity_m_s,
            timestamp_s=req.timestamp_s,
            track_id=req.track_id,
            source=req.source,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class DynamicD415Request(BaseModel):
    objects: list[dict[str, Any]]
    base_from_camera_m: list[list[float]]
    timestamp_s: float | None = None
    preferred_track_id: int | None = None
    preferred_name: str | None = None


@app.post("/api/dynamic-grasp/from-d415")
def update_dynamic_grasp_from_d415(req: DynamicD415Request) -> dict[str, Any]:
    try:
        return controller.update_dynamic_target_from_d415(
            objects=req.objects,
            base_from_camera_m=req.base_from_camera_m,
            timestamp_s=req.timestamp_s,
            preferred_track_id=req.preferred_track_id,
            preferred_name=req.preferred_name,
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


# ── Integrated RealSense D415 / 4D Perception Routes ──────────────────────

FRONTEND_ROOT = Path(__file__).resolve().parents[1] / "frontend"


@app.get("/d415")
def d415_page() -> FileResponse:
    return FileResponse(FRONTEND_ROOT / "d415.html")


@app.get("/viewer.js")
def d415_viewer() -> FileResponse:
    return FileResponse(FRONTEND_ROOT / "d415.js", media_type="text/javascript")


@app.get("/three/{name}")
def d415_three(name: str) -> FileResponse:
    base = FRONTEND_ROOT / "node_modules/three"
    paths = {
        "three.module.js": "build/three.module.js",
        "three.core.js": "build/three.core.js",
        "OrbitControls.js": "examples/jsm/controls/OrbitControls.js",
    }
    if name not in paths:
        raise HTTPException(status_code=404)
    return FileResponse(base / paths[name], media_type="text/javascript")


try:
    from . import d415 as _d415

    app.add_api_route("/frame", _d415.frame, methods=["POST"])
    app.add_api_route("/point", _d415.point, methods=["GET"])
    app.add_api_route("/scene", _d415.scene, methods=["POST"])
    app.add_api_websocket_route("/stream", _d415.stream)
except ImportError as _d415_exc:
    _d415_err = f"D415 依赖缺失: {_d415_exc}"

    @app.post("/frame")
    def _d415_frame_unavailable() -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": _d415_err})

    @app.get("/point")
    def _d415_point_unavailable() -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": _d415_err})

    @app.post("/scene")
    def _d415_scene_unavailable() -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": _d415_err})

    @app.websocket("/stream")
    async def _d415_stream_unavailable(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_json({"detail": _d415_err})
        await ws.close(code=1011)


# ── Full-Duplex Multimodal Voice Routes (/voice & /ws/voice) ─────────────

@app.get("/voice")
def voice_page() -> FileResponse:
    return FileResponse(FRONTEND_ROOT / "voice.html")


@app.get("/voice.js")
def voice_script() -> FileResponse:
    return FileResponse(FRONTEND_ROOT / "voice.js", media_type="text/javascript")


@app.get("/api/voice/status")
def voice_status() -> dict[str, Any]:
    import os
    return {
        "ws_path": "/ws/voice",
        "page_path": "/voice",
        "sample_rate_in": 16000,
        "backends": ["local:<llm_spec>", "gemini_live:<model>", "openai_realtime:<model>"],
        "keys_present": {
            "gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
            "openai": bool(os.environ.get("OPENAI_API_KEY")),
            "deepseek": bool(os.environ.get("DEEPSEEK_API_KEY")),
            "qwen": bool(os.environ.get("DASHSCOPE_API_KEY")),
        },
    }


@app.websocket("/ws/voice")
async def voice_duplex_ws(ws: WebSocket) -> None:
    import base64
    import json
    from .voice_duplex import VoiceConfig, create_voice_session

    await ws.accept()
    params = ws.query_params
    spec = params.get("spec", "local:rule")
    dry_run = params.get("dry_run", "false").lower() in ("1", "true", "yes")
    cfg = VoiceConfig(
        dry_run=dry_run,
        api_key=params.get("api_key") or None,
        base_url=params.get("base_url") or None,
        voice_name=params.get("voice_name") or "Aoede",
        asr_url=params.get("asr_url") or None,
        asr_model=params.get("asr_model") or "whisper-1",
        tts_url=params.get("tts_url") or None,
        tts_model=params.get("tts_model") or "tts-1",
        tts_voice=params.get("tts_voice") or "alloy",
    )
    send_lock = asyncio.Lock()

    async def emit(event: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(event)

    try:
        session = create_voice_session(spec, controller, emit, cfg=cfg)
        await session.start()
        await emit({
            "type": "ready",
            "spec": spec,
            "backend": session.backend,
            "dry_run": dry_run,
            "sample_rate_in": cfg.sample_rate_in,
            "sample_rate_out": cfg.sample_rate_out,
        })
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await session.push_audio(msg["bytes"])
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                kind = data.get("type", "")
                if kind == "audio" and data.get("pcm16_b64"):
                    await session.push_audio(base64.b64decode(data["pcm16_b64"]))
                elif kind == "video" and data.get("jpeg_b64"):
                    await session.push_video_jpeg(str(data["jpeg_b64"]))
                elif kind == "text" and data.get("text"):
                    await session.push_text(str(data["text"]))
                elif kind == "barge_in":
                    await session.trigger_barge_in(reason="client_barge_in")
                elif kind == "ping":
                    await emit({"type": "pong", "ts": time.time()})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await emit({"type": "error", "detail": str(exc)})
        except Exception:
            pass
    finally:
        if "session" in locals():
            await session.stop()


# ── Built-in JSON-RPC 2.0 MCP Endpoint ───────────────────────────────────

@app.post("/mcp")
def mcp_endpoint(msg: dict[str, Any], request: Request) -> JSONResponse:
    from ..mcp_server import handle_embedded

    resp = handle_embedded(msg, request.scope["server"][1])
    if resp is None:
        return JSONResponse(status_code=204, content=None)
    return JSONResponse(resp)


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

# B601-RS simulation policy deployment and CAN fault interlocks.
# Created on 2026-12-19, updated 2026-12-25
# @author: https://github.com/Linmoqian
"""Real-time 200 Hz Control Loop, Safety Interlocks & Latency Telemetry for B601-RS."""

from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import platform
import subprocess
import threading
import time
from typing import Any

import numpy as np

from .bus import CanTransport, DualCanBus, HardwareCanBus, VirtualRobstrideBus, detect_hardware_interfaces
from .bus.mujoco_bus import detect_mujoco_status
from .config import (
    ARM_JOINTS,
    B601_RS_JOINTS,
    CAN_ACK_TIMEOUT_S,
    CAN_BITRATE,
    CAN_STATUS_TIMEOUT_S,
    CONTROL_LOOP_HZ,
    DEFAULT_HOST_ID,
    GRIPPER_FINGER_MAX_M,
    GRIPPER_MOTOR_MAX_RAD,
    JointSpec,
    LOGS_DIR,
    PRESET_POSES,
    WATCHDOG_TIMEOUT_S,
    TEMP_TRIP_C,
)
from .cycle_profile import WINDOW, summarize_cycles
from .native_feedback import NativeFeedback
from .kinematics import B601Kinematics, StateBundle, load_b601_urdf, quintic_blend
from .kinematics.online_scurve import OnlineSCurvePlanner
from .kinematics.rnea import B601RNEA
from .kinematics.solver import rotation_error_vector
from .protocol.robstride import CAN_TIMEOUT_TICKS_PER_MS, decode_active_report
from .protocol import (
    CanFrame,
    CommunicationType,
    MotorStatus,
    PARAMETER_TABLE,
    decode_param_response,
    decode_status_frame,
    encode_disable_frame,
    encode_enable_frame,
    encode_get_device_id_frame,
    encode_mit_frame,
    encode_read_param_frame,
    encode_set_zero_frame,
    encode_write_param_frame,
    inspect_frame,
    pack_ext_id,
)
from .calibration import CalibrationStore, MAX_SAFE_CAN_TIMEOUT_MS
from .collision import CollisionAvoidance, compute_min_quintic_duration_s
from .compliant_dynamics import (
    CompliantImpedanceConfig,
    CompliantImpedanceController,
    DenoisedGMO,
    active_kd_base,
)
from .dynamics import DynamicsCompensator
from .safety import SafetyGuard, SafetyProfile
from .stage3_bench import Stage3Bench
from .telemetry_log import StudioTelemetryLogger
from .nl_skill_router import parse_nl_command
from .contact_scene import ContactScene
from .d415_grasp_bridge import select_d415_track
from .dynamic_grasp import DynamicGraspConfig, DynamicGraspPlanner
from .pbvs_pick_place import plan_pbvs_pick_place, serialize_pbvs_plan
from .policy_runner import ClosedLoopVisualServoPolicy
from .policy_trainer import UltraFastRffPolicy, train_fast_imitation_policy
from .vision_lerobot import LeRobotEpisodeRecorder


_EYE3 = np.eye(3, dtype=np.float64)
_ZERO_TORQUES = (0.0,) * 6
_EYE6 = np.eye(6, dtype=np.float64)


class ControlMode(str, Enum):
    IDLE = "IDLE"
    MIT_JOINT = "MIT_JOINT"
    CARTESIAN_IK = "CARTESIAN_IK"
    GRAVITY_COMP = "GRAVITY_COMP"
    IMPEDANCE = "IMPEDANCE"
    TRAJECTORY = "TRAJECTORY"


@dataclass
class JointControlState:
    spec: JointSpec
    can_id: int
    name: str
    label: str
    model: str
    is_gripper: bool
    lower: float
    upper: float
    # Commanded MIT parameters
    q_des: float
    q_cmd_filtered: float = 0.0
    dq_des: float = 0.0
    kp: float = 30.0
    kd: float = 2.0
    tau_ff_user: float = 0.0
    tau_g: float = 0.0
    # Feedback from CAN status frame
    q_actual: float = 0.0
    dq_actual: float = 0.0
    tau_actual: float = 0.0
    tau_ext_nm: float = 0.0
    temperature: float = 28.5
    vbus: float = 48.0
    motor_mode: str = "RESET"
    faults: list[str] = field(default_factory=list)


@dataclass
class Waypoint:
    id: str
    name: str
    joints: list[float]  # 7 values: J1..J6 rad, J7 gripper 0..1
    duration: float = 2.0


@dataclass
class ActiveMotion:
    q_start: list[float]
    q_end: list[float]
    start_time: float
    duration: float


def _percentile(values: deque[float], q: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(math.ceil(q * len(arr))) - 1))
    return arr[idx]


class _FeedbackKinematics:
    """Reuse only the last exact pose. Payload compensation stays outside this cache."""

    def __init__(self, kin: B601Kinematics | NativeFeedback) -> None:
        self._kin = kin
        self._force_factor: tuple[float, float, float, float, float, float] | None = None
        self._last: tuple[tuple[float, ...], StateBundle] | None = None
        self._velocity: tuple[tuple[float, ...], np.ndarray, np.ndarray] | None = None

    def evaluate(self, q6: list[float], grip: float) -> StateBundle:
        key = (*q6, grip)
        if self._last is None or self._last[0] != key:
            self._last = key, self._kin.compute_state_bundle(q6, grip)
            self._force_factor = None
            self._velocity = None
        return self._last[1]

    def velocities(self, dq_rad_s: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Read-only joint and TCP velocities for the current exact pose and speed."""
        if self._last is None:
            raise RuntimeError("Evaluate feedback before projecting velocity")
        if self._velocity is None or self._velocity[0] != dq_rad_s:
            dq = np.asarray(dq_rad_s, dtype=np.float64)
            tcp = self._last[1].jacobian[:3] @ dq
            dq.flags.writeable = tcp.flags.writeable = False
            self._velocity = dq_rad_s, dq, tcp
        return self._velocity[1], self._velocity[2]

    def estimate_force_n(self, residual_nm: np.ndarray) -> list[float]:
        """Solve (J Jᵀ + 0.012 I) f = J τ, reusing only the pose-dependent factor."""
        if self._last is None:
            raise RuntimeError("Evaluate feedback before estimating force")
        j = self._last[1].jacobian[:3]
        if self._force_factor is None:
            gram = j @ j.T
            damping = 0.012
            l00 = math.sqrt(float(gram[0, 0]) + damping)
            l10 = float(gram[1, 0]) / l00
            l20 = float(gram[2, 0]) / l00
            l11 = math.sqrt(float(gram[1, 1]) + damping - l10 * l10)
            l21 = (float(gram[2, 1]) - l20 * l10) / l11
            l22 = math.sqrt(float(gram[2, 2]) + damping - l20 * l20 - l21 * l21)
            self._force_factor = l00, l10, l11, l20, l21, l22
        l00, l10, l11, l20, l21, l22 = self._force_factor
        b0, b1, b2 = (j @ residual_nm).tolist()
        y0 = b0 / l00
        y1 = (b1 - l10 * y0) / l11
        y2 = (b2 - l20 * y0 - l21 * y1) / l22
        z = y2 / l22
        y = (y1 - l21 * z) / l11
        x = (y0 - l10 * y - l20 * z) / l00
        return [x, y, z]


class B601Controller:
    """High-level & low-level 200 Hz controller with SafetyGuard & latency profiling."""

    def __init__(self, logs_dir: Path | None = None, calibration_path: Path | None = None,
                 *, defer_virtual_enable: bool = False) -> None:
        self.urdf = load_b601_urdf()
        self.kin = B601Kinematics(self.urdf)
        self.safety = SafetyGuard(profile=SafetyProfile.SAFE_DEBUG)
        self.calibration = CalibrationStore(path=calibration_path)
        self._simulation_calibration = self.calibration
        self._pending_calibration_save: CalibrationStore | None = None
        self.stage3 = Stage3Bench(initial_scales=self.calibration.gravity_scales)
        self.dynamics = DynamicsCompensator()
        self.collision = CollisionAvoidance()
        self.rnea = B601RNEA()
        self.scurve = OnlineSCurvePlanner(dof=6, max_vel=1.5, max_acc=4.0, max_jerk=30.0)
        self.lerobot = LeRobotEpisodeRecorder()
        self.rnea_feedforward_enabled: bool = False
        self.scurve_online_enabled: bool = False
        self._last_rust_daemon_bench: dict[str, Any] | None = None
        self._lerobot_tick_div: int = 0
        self._pbvs_object_xyz_m: list[float] = [0.34, -0.10, 0.055]
        self._pbvs_place_xyz_m: list[float] = [0.24, 0.18, 0.055]
        self._contact: ContactScene | None = None
        self._pbvs_grasped: bool = False
        self._pbvs_phase: str = "IDLE"
        self._dynamic_grasp = DynamicGraspPlanner(
            self.kin,
            DynamicGraspConfig(z_floor_min_m=max(0.045, self.safety.table_z_min_m)),
        )
        self._dynamic_grasp_active: bool = False
        self._dynamic_grasp_divider: int = 0
        self._dynamic_sim_enabled: bool = False
        self._dynamic_sim_mode: str = "linear"
        self._dynamic_sim_vel_m_s: list[float] = [0.0, 0.0, 0.0]
        self._dynamic_sim_origin_m: list[float] = [0.34, -0.10, 0.055]
        self._dynamic_sim_t0_s: float = 0.0
        self._dynamic_sim_amp_m: float = 0.08
        self._dynamic_sim_freq_hz: float = 0.35
        self._dynamic_sim_last_step_s: float = 0.0
        self._dynamic_sim_next_switch_s: float = 0.0
        self._dynamic_sim_pos_m: list[float] = [0.34, -0.10, 0.055]
        self._dynamic_sim_speed_limit: float = 0.10
        self._mujoco_cached = detect_mujoco_status()
        self._rust_daemon_ready = (
            Path(__file__).resolve().parent.parent
            / "rust_core"
            / "target"
            / "release"
            / "b601_rt_daemon.exe"
        ).exists()
        self._mcp_server_ready = (Path(__file__).resolve().parent.parent / "mcp_server.py").exists()
        self._expert = ClosedLoopVisualServoPolicy(self.kin)
        self._rff: UltraFastRffPolicy | None = None
        self._act_v2: Any | None = None
        self._diffusion: Any | None = None
        self._harness: Any | None = None
        self._policy_mode: str = "rust"
        self._policy: Any = self._expert
        self._training = False
        self._policy_inference_us: deque[float] = deque(maxlen=500)
        self._policy_wake_us: deque[float] = deque(maxlen=500)
        self._policy_feedback_to_command_us: deque[float] = deque(maxlen=500)
        self._policy_feedback_s = 0.0
        self._policy_pending_s: float | None = None
        self._policy_to_batch_us: deque[float] = deque(maxlen=500)
        self._policy_inline = self._policy.binding == "pyo3"
        self._policy_jitter_us: deque[float] = deque(maxlen=500)
        self._policy_active: bool = False
        self._policy_phase: str = "IDLE"
        self._policy_stop_ev = threading.Event()
        self._policy_started_s = 0.0
        self._policy_count = 0
        self._policy_first_s = 0.0
        self._policy_prev_s: float | None = None
        self._policy_held = False
        self._policy_tick = threading.Event()
        self._policy_divider = 0
        self._policy_thread: threading.Thread | None = None
        self._last_train_metrics: dict[str, Any] | None = None
        self.logger = StudioTelemetryLogger(logs_dir=logs_dir)
        self._last_warnings_key: tuple[str, ...] = ()

        self.host_id = DEFAULT_HOST_ID
        self.bus: CanTransport = VirtualRobstrideBus(initial_pose=PRESET_POSES["home"]["joints"])
        self.bus.connect()
        self.logger.log_event(
            "INFO",
            "controller_init",
            {"bus": self.bus.backend_name, "target_hz": CONTROL_LOOP_HZ, "safety_profile": self.safety.profile.value},
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.mode: ControlMode = ControlMode.IDLE
        self._jog_axis: int | None = None
        self._jog_until_s = 0.0
        self.estop_active: bool = False
        self.gravity_feedforward: bool = True
        self.gravity_gain: float = 1.0
        self.gravity_comp_damping_scale: float = 0.22

        # Real-time performance & latency rolling windows (last 1 second @ 200 Hz)
        self.loop_hz_actual: float = CONTROL_LOOP_HZ
        self._cycle_samples: deque[tuple[float, ...]] = deque(maxlen=WINDOW)
        self._step_compute_ms: deque[float] = deque(maxlen=200)
        self._cycle_jitter_ms: deque[float] = deque(maxlen=200)
        self._can_rtt_ms: deque[float] = deque(maxlen=200)

        # Initialize 7 joint states from home pose
        home = PRESET_POSES["home"]["joints"]
        self.joints: list[JointControlState] = []
        for j in B601_RS_JOINTS:
            q0 = home[j.index]
            self.joints.append(
                JointControlState(
                    spec=j,
                    can_id=j.can_id,
                    name=j.name,
                    label=j.label,
                    model=j.motor_model,
                    is_gripper=j.is_gripper,
                    lower=j.lower,
                    upper=j.upper,
                    q_des=q0,
                    q_cmd_filtered=q0,
                    kp=j.default_kp,
                    kd=j.default_kd,
                    q_actual=q0,
                )
            )

        # Cartesian IK & Cartesian Impedance targets
        self._native_feedback = NativeFeedback.create(self.kin)
        self._multibody = self._native_feedback.multibody(self.rnea) if self._native_feedback else None
        self._feedback_kin = _FeedbackKinematics(self._native_feedback or self.kin)
        self._residual_nm = np.empty(6, dtype=np.float64)
        bundle0 = self._feedback_kin.evaluate(home[:6], home[6])
        self.ik_target_xyz: list[float] = list(bundle0.fk.tcp_xyz)
        self.ik_target_rpy: list[float] = list(bundle0.fk.tcp_rpy)
        self.ik_lock_orientation: bool = False
        self.ik_last_error_mm: float = 0.0
        self.ik_reachable: bool = True

        self.imp_target_xyz: list[float] = list(bundle0.fk.tcp_xyz)
        self._imp_target_R: np.ndarray = bundle0.fk.tcp_transform[:3, :3].copy()
        self.imp_stiffness_n_m: list[float] = [240.0, 240.0, 240.0]
        self.imp_damping_ns_m: list[float] = [22.0, 22.0, 22.0]
        self._imp_null_q_ref: np.ndarray = np.asarray(home[:6], dtype=np.float64)
        self.compliant_impedance_enabled: bool = True
        self.compliant_imp = CompliantImpedanceController(
            cfg=CompliantImpedanceConfig(
                stiffness_6=(240.0, 240.0, 240.0, 4.5, 4.5, 4.5),
                damping_ratio=0.80,
                torque_limit_nm=6.0,
            ),
            friction=self.dynamics.passive_friction,
        )
        # Sensorless Denoised GMO (14-bit encoder dirty-derivative 8 Hz LPF + 7 Hz output LPF)
        self.gmo = DenoisedGMO(vel_cutoff_hz=8.0, out_cutoff_hz=7.0)
        self.gmo_enabled: bool = True
        self._gmo_tau_ext_nm: np.ndarray = np.zeros(6, dtype=np.float64)
        self._gmo_f_ext_n: np.ndarray = np.zeros(6, dtype=np.float64)
        self._sim_rotor_inertia: np.ndarray = np.array([j.rotor_inertia for j in ARM_JOINTS], dtype=np.float64)
        self._sim_viscous: np.ndarray = np.array([j.viscous_damping for j in ARM_JOINTS], dtype=np.float64)
        self._mass_cache_q: np.ndarray | None = None
        self._mass_cache_grip: float = -1.0
        self._mass_cache_M: np.ndarray = np.diag([0.08, 0.14, 0.06, 0.015, 0.008, 0.005])
        self._tcp_force_est_n: list[float] = [0.0, 0.0, 0.0]
        self._virtual_tcp_wrench_n: list[float] = [0.0, 0.0, 0.0]
        self._virtual_wrench_until: float = 0.0

        # Smooth point-to-point motion & trajectory playback
        self._active_motion: ActiveMotion | None = None
        self.waypoints: list[Waypoint] = [
            Waypoint("wp-1", "待机起势", list(PRESET_POSES["home"]["joints"]), 1.8),
            Waypoint("wp-2", "左侧抓取点", [0.65, 1.48, 1.18, -0.55, 0.25, 0.0, 0.9], 2.2),
            Waypoint("wp-3", "闭合夹爪", [0.65, 1.48, 1.18, -0.55, 0.25, 0.0, 0.12], 0.9),
            Waypoint("wp-4", "右侧放置点", [-0.65, 1.38, 1.25, -0.45, -0.25, 0.5, 0.12], 2.4),
            Waypoint("wp-5", "释放回位", [-0.65, 1.38, 1.25, -0.45, -0.25, 0.5, 0.85], 0.9),
        ]
        self._traj_playing: bool = False
        self._transient_points: list[Waypoint] | None = None
        self._completed_chunk: str | None = None
        self._traj_loop: bool = False
        self._traj_index: int = 0

        # Cached kinematics metrics
        self._tcp_xyz: tuple[float, float, float] = bundle0.fk.tcp_xyz
        self._tcp_rpy: tuple[float, float, float] = bundle0.fk.tcp_rpy
        self._manipulability: float = bundle0.manipulability

        # The server constructs its routes before it starts the control loop.
        # Bind the one-off simulation startup to this exact initial virtual bus.
        self._initial_sim_bus: CanTransport | None = self.bus if defer_virtual_enable else None
        if not defer_virtual_enable:
            self.enable_all()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            initial, self._initial_sim_bus = self._initial_sim_bus, None
            if (initial is self.bus and type(initial) is VirtualRobstrideBus and initial.is_virtual
                    and initial.is_connected and self.mode == ControlMode.IDLE and not self.estop_active):
                self.enable_all()
                self.safety.mark_active()
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._control_loop, name="b601-ctrl-200hz", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._cancel_policy()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        try:
            self.disable_all()
        except Exception:
            pass
        if self.bus.is_connected:
            self.bus.disconnect()
        if self._pending_calibration_save is not None:
            self._pending_calibration_save.save()
            self._pending_calibration_save = None
        self.logger.log_event("INFO", "controller_stop", {"bus": self.bus.backend_name})
        self.logger.close()

    # ── Low-level motor helpers ───────────────────────────────────────────

    def _to_motor_rad(self, j: JointControlState, user_val: float) -> float:
        if j.is_gripper:
            return user_val * GRIPPER_MOTOR_MAX_RAD
        cal = self.calibration.get(j.can_id)
        return user_val * cal.direction + cal.homing_offset_rad

    def _from_motor_rad(self, j: JointControlState, motor_rad: float) -> float:
        if j.is_gripper:
            return max(0.0, min(1.0, motor_rad / GRIPPER_MOTOR_MAX_RAD))
        cal = self.calibration.get(j.can_id)
        return (motor_rad - cal.homing_offset_rad) * cal.direction

    def _apply_status(self, j: JointControlState, st: MotorStatus) -> None:
        cal = self.calibration.get(j.can_id)
        dir_sign = 1 if j.is_gripper else cal.direction
        j.q_actual = self._from_motor_rad(j, st.position)
        j.dq_actual = (st.velocity / GRIPPER_MOTOR_MAX_RAD) if j.is_gripper else (st.velocity * dir_sign)
        j.tau_actual = st.torque * dir_sign
        j.temperature = st.temperature
        j.motor_mode = st.mode.name
        j.faults = st.faults.active_names()

    def _send_and_read_status(
        self, frame: CanFrame, j: JointControlState, periodic: bool = False
    ) -> bool:
        window_s = CAN_STATUS_TIMEOUT_S if (periodic or self.bus.is_virtual) else CAN_ACK_TIMEOUT_S
        t0 = time.perf_counter()
        deadline = t0 + window_s
        self.bus.send(frame, periodic=periodic)  # type: ignore[call-arg]
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return False
            reply = self.bus.recv(timeout=remaining)
            if reply is None:
                return False
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            if not frame.timestamp <= reply.timestamp <= time.time():
                continue
            if not self.bus.is_virtual and rtt_ms >= window_s * 1000:
                return False
            comm_type = (reply.arbitration_id >> 24) & 0x1F
            if comm_type == CommunicationType.FAULT_REPORT:
                return False
            if comm_type == CommunicationType.OPERATION_STATUS:
                st = decode_status_frame(reply, j.model)
                if st.device_id == j.can_id and st.host_id == self.host_id:
                    self._can_rtt_ms.append(rtt_ms)
                    self._apply_status(j, st)
                    return True

    def _bumpless_sync(self) -> None:
        """Align desired & filtered commands with current actuals to prevent jumps."""
        for j in self.joints:
            j.q_des = j.q_actual
            j.q_cmd_filtered = j.q_actual
            j.dq_des = 0.0

    # ── Power / Safety / Bus Management ───────────────────────────────────

    def set_safety_profile(self, profile_name: str) -> dict[str, Any]:
        prof = SafetyProfile(profile_name)
        with self._lock:
            prev = self.safety.profile.value
            self.safety.set_profile(prof)
            self.logger.log_event(
                "WARNING" if prof == SafetyProfile.FULL_POWER else "INFO",
                "safety_profile_changed",
                {"from": prev, "to": prof.value},
            )
            return self.safety.status_dict()

    def _check_enable(self, *, single: bool) -> None:
        if self.bus.is_virtual:
            return
        if single:
            raise PermissionError("真机单轴使能必须使用带停止看门狗的专用点动通道")
        if self.mode != ControlMode.IDLE or self.safety.profile != SafetyProfile.SAFE_DEBUG:
            raise PermissionError("真机使能前须处于 IDLE 和 SAFE_DEBUG")
        if not self.bus.is_connected:
            raise PermissionError("真机未连接")

    def _enable_checked(self, j: JointControlState) -> None:
        try:
            ok = self._send_and_read_status(encode_enable_frame(self.host_id, j.can_id), j)
            if not ok or j.motor_mode != "RUN" or j.faults:
                raise RuntimeError(f"J{j.can_id} 未收到无故障 RUN 确认")
        except Exception:
            self.emergency_stop(f"J{j.can_id} enable acknowledgement failed")
            raise

    def enable_all(self) -> dict[str, Any]:
        with self._lock:
            self._initial_sim_bus = None
            if self._jog_axis is not None:
                raise PermissionError("End the commissioning jog before enabling all axes")
            self._check_enable(single=False)
            self.estop_active = False
            for j in self.joints:
                self._enable_checked(j)
            self._bumpless_sync()
            self.safety.mark_active()
            if self.mode == ControlMode.IDLE:
                self.mode = ControlMode.MIT_JOINT
            self.logger.log_event("INFO", "motors_enable_all", {"mode": self.mode.value})
            return {"ok": True, "mode": self.mode.value, "safety": self.safety.status_dict()}

    def _disable_targets(self, targets: list[JointControlState],
                         clear_fault: bool) -> tuple[list[int], list[int]]:
        """Report missing RESET acknowledgements and unsafe axes independently."""
        if not self.bus.is_virtual:
            return self._disable_physical(targets, clear_fault)
        unconfirmed: list[int] = []
        unsafe: list[int] = []
        for j in targets:
            frame = encode_disable_frame(self.host_id, j.can_id, clear_fault=clear_fault)
            try:
                received = self._send_and_read_status(frame, j, periodic=False)
            except Exception:
                received = False
            if not received:
                j.motor_mode = "UNKNOWN"
            elif j.faults or j.temperature >= TEMP_TRIP_C:
                unsafe.append(j.can_id)
            if j.motor_mode != "RESET":
                unconfirmed.append(j.can_id)
        return unconfirmed, unsafe

    def _disable_physical(self, targets: list[JointControlState],
                          clear_fault: bool) -> tuple[list[int], list[int]]:
        """Dispatch Type 4 first. Only Type 2 can confirm, queued faults can revoke."""
        sent: dict[int, tuple[JointControlState, float, float]] = {}
        reset: set[int] = set()
        unsafe: set[int] = set()
        started_at = time.time()
        for j in targets:
            j.motor_mode = "UNKNOWN"
            tx = encode_disable_frame(self.host_id, j.can_id, clear_fault=clear_fault)
            deadline = time.perf_counter() + CAN_ACK_TIMEOUT_S
            try:
                self.bus.send(tx)
            except Exception:
                continue  # A failed transmission must not suppress the next axis.
            sent[j.can_id] = j, tx.timestamp, deadline

        pending = set(sent)
        # A Type 21 or contradictory status may already be behind the last ACK.
        # Drain without waiting or extending the original observation window.
        end = max((item[2] for item in sent.values()), default=0.)
        drained = False
        while (remaining := end - time.perf_counter()) > 0:
            try:
                if pending:
                    rx = self.bus.recv(timeout=remaining)
                else:
                    errors = self.bus.stats()["error_count"]
                    rx = self.bus.recv(timeout=0.)
                    if self.bus.stats()["error_count"] != errors:
                        break
                    if rx is None:
                        drained = True
                        break
            except Exception:
                break
            if rx is None:
                continue
            axis = (rx.arbitration_id >> 8) & 255
            kind = (rx.arbitration_id >> 24) & 31
            if kind == CommunicationType.FAULT_REPORT:
                unsafe.add(axis)
                continue
            if kind not in (CommunicationType.OPERATION_STATUS, CommunicationType.ACTIVE_REPORT):
                continue
            if not 1 <= axis <= len(self.joints):
                continue
            # A broadcast report or a different joint's fault can veto a
            # single-axis stop, but neither can confirm a directed request.
            if axis in sent:
                j, sent_at, deadline = sent[axis]
            else:
                j, sent_at, deadline = self._joint_by_id(axis), started_at, end
            if not sent_at <= rx.timestamp <= time.time():
                continue
            try:
                status = (decode_status_frame(rx, j.model) if kind == CommunicationType.OPERATION_STATUS
                          else decode_active_report(rx, j.model))
            except ValueError:
                if axis in sent:
                    pending.discard(axis)
                    reset.discard(axis)
                    j.motor_mode = "UNKNOWN"
                continue
            hazard = status.faults.has_fault or status.temperature >= TEMP_TRIP_C
            if hazard:
                unsafe.add(axis)
            if axis in reset:
                if hazard or status.mode.name != "RESET":
                    self._apply_status(j, status)
                if status.mode.name != "RESET":
                    reset.remove(axis)
                continue
            if (kind != CommunicationType.OPERATION_STATUS or axis not in pending
                    or status.host_id != self.host_id):
                continue
            pending.remove(axis)
            if time.perf_counter() >= deadline:
                continue
            self._apply_status(j, status)
            if j.motor_mode == "RESET":
                reset.add(axis)
        if not pending and not drained:
            # Unreadable or continuously full queue after the last response.
            for axis in reset:
                sent[axis][0].motor_mode = "UNKNOWN"
            reset.clear()
        return [j.can_id for j in targets if j.can_id not in reset], sorted(unsafe)

    def _invalidate_interlocks(self) -> None:
        if self.calibration.interlocks_verified:
            self.calibration.interlocks_verified = False
            if threading.current_thread() is self._thread:
                # The loop only changes in-memory evidence. Physical sessions always
                # start unverified. Persist the invalidation outside the 200 Hz loop.
                self._pending_calibration_save = self.calibration
            else:
                self.calibration.save()

    def _stop_all(self, *, reason: str | None, clear_fault: bool,
                  single_failure: dict[str, Any] | None = None) -> dict[str, Any]:
        """Called with the controller lock. Attempt every axis even on partial bus loss."""
        self._initial_sim_bus = None
        self._cancel_policy()
        self._cancel_dynamic_grasp()
        self._active_motion = None
        self._traj_playing = False
        self.mode = ControlMode.IDLE
        self._jog_axis = None
        self.safety.mark_idle()
        if reason:
            self.estop_active = True
        unconfirmed, unsafe = self._disable_targets(self.joints, clear_fault)
        self._bumpless_sync()
        for j in self.joints:
            j.tau_ff_user = 0.0
        ok = not (unconfirmed or unsafe or single_failure)
        result: dict[str, Any] = dict(
            ok=ok, mode=self.mode.value, unconfirmed_ids=unconfirmed, unsafe_ids=unsafe,
            reset_ids=[j.can_id for j in self.joints if j.can_id not in unconfirmed],
            mechanical_stop_verified=False,
        )
        if single_failure:
            result["single_failure"] = single_failure
        if not reason and ok:
            self.logger.log_event("INFO", "motors_disable_all", {"clear_fault": clear_fault, **result})
            return {**result, "estop": self.estop_active}

        self.estop_active = True
        trip = reason or "失能检查失败"
        if unconfirmed or unsafe:
            trip += f"；未确认 RESET 的轴 {unconfirmed}，故障或过温轴 {unsafe}"
        self.safety.last_trip_reason = trip
        self.logger.log_event("CRITICAL", "emergency_stop", {"reason": trip, **result})
        dump_file = self.logger.trigger_blackbox_dump(
            reason=trip, tag="estop", can_frames=self.bus.get_recent_frames(limit=60),
            safety_status={**self.safety.status_dict(), **result},
        )
        # An automatic rollback is not a successful commissioning rehearsal.
        if not ok:
            self._invalidate_interlocks()
        return {**result, "estop": True, "reason": trip, "blackbox_file": dump_file}

    def disable_all(self, clear_fault: bool = False) -> dict[str, Any]:
        with self._lock:
            return self._stop_all(reason=None, clear_fault=clear_fault)

    def emergency_stop(self, reason: str | None = None) -> dict[str, Any]:
        with self._lock:
            result = self._stop_all(reason=reason or "人工触发急停 (E-STOP)", clear_fault=False)
            if (reason is None and self.bus.is_virtual and result["ok"]
                    and not self.calibration.interlocks_verified):
                self.calibration.interlocks_verified = True
                self.calibration.save()
            return result

    def enable_joint(self, can_id: int) -> dict[str, Any]:
        with self._lock:
            self._initial_sim_bus = None
            j = self._joint_by_id(can_id)
            if self._jog_axis is not None:
                raise PermissionError("End the commissioning jog before enabling another axis")
            self._check_enable(single=True)
            self.estop_active = False
            self._enable_checked(j)
            j.q_des = j.q_actual
            j.q_cmd_filtered = j.q_actual
            j.dq_des = 0.0
            self.safety.mark_active()
            return {"ok": True, "can_id": can_id, "motor_mode": j.motor_mode}

    def disable_joint(self, can_id: int, clear_fault: bool = False) -> dict[str, Any]:
        with self._lock:
            self._initial_sim_bus = None
            self._cancel_policy()
            self._cancel_dynamic_grasp()
            j = self._joint_by_id(can_id)
            unconfirmed, unsafe = self._disable_targets([j], clear_fault)
            reset = not unconfirmed
            evidence = {"can_id": can_id, "reset_ack": reset, "motor_mode": j.motor_mode,
                        "unsafe": bool(unsafe), "unsafe_ids": unsafe}
            self.logger.log_event("INFO" if reset and not unsafe else "ERROR",
                                  "motor_disable_single", evidence)
            if not reset or unsafe:
                reason = f"J{can_id} 单轴失能检查失败，反馈 {j.motor_mode}，故障或过温轴 {unsafe}"
                result = self._stop_all(reason=reason, clear_fault=False, single_failure=evidence)
                return {**result, "ok": False, "can_id": can_id, "motor_mode": j.motor_mode,
                        "faults": j.faults, "single_reset_ack": reset}
            if clear_fault and not j.faults and not self.estop_active:
                self.safety.last_trip_reason = None
            return {"ok": True, "can_id": can_id, "motor_mode": j.motor_mode, "faults": j.faults,
                    "mechanical_stop_verified": False}

    def set_zero(self, can_id: int) -> dict[str, Any]:
        """Set zero position (Type 6) — strictly blocked unless motor is RESET (disabled)."""
        with self._lock:
            j = self._joint_by_id(can_id)
            try:
                if not self.bus.is_virtual and self.estop_active:
                    raise PermissionError("真机急停已锁存，禁止设零")
                self.safety.check_zeroing_allowed(can_id, j.motor_mode)
            except PermissionError as exc:
                self.logger.log_event(
                    "WARNING",
                    "set_zero_blocked",
                    {"can_id": can_id, "motor_mode": j.motor_mode, "reason": str(exc)},
                )
                raise
            frame = encode_set_zero_frame(self.host_id, can_id)
            try:
                confirmed = self._send_and_read_status(frame, j, periodic=False)
            except Exception:
                confirmed = False
            if not confirmed or j.motor_mode != "RESET" or j.faults or j.temperature >= TEMP_TRIP_C:
                self.emergency_stop(f"J{can_id} 设零结果未确认")
                self.calibration.update_joint(can_id, zero_verified=False)
                raise PermissionError(f"J{can_id} 设零结果未确认，请核验机械零位")
            j.q_des = j.q_actual
            j.q_cmd_filtered = j.q_actual
            self.calibration.update_joint(can_id, zero_verified=True)
            self.logger.log_event("WARNING", "set_zero_executed", {"can_id": can_id})
            return {"ok": True, "can_id": can_id, "q_actual": j.q_actual}

    def scan_bus(self) -> list[dict[str, Any]]:
        """Send real RobStride Type-0 GET_DEVICE_ID frames across CAN IDs 1..7."""
        found = []
        with self._lock:
            for j in self.joints:
                tx = encode_get_device_id_frame(self.host_id, j.can_id)
                self.bus.send(tx, periodic=False)  # type: ignore[call-arg]
                rx = self.bus.recv(timeout=0.04)
                if rx is not None:
                    found.append(
                        {
                            "can_id": j.can_id,
                            "joint": j.name,
                            "label": j.label,
                            "model": j.model,
                            "online": True,
                            "uuid": rx.data.hex().upper(),
                            "mode": j.motor_mode,
                        }
                    )
                else:
                    found.append(
                        {
                            "can_id": j.can_id,
                            "joint": j.name,
                            "label": j.label,
                            "model": j.model,
                            "online": False,
                            "uuid": None,
                            "mode": "OFFLINE",
                        }
                    )
            self.calibration.record_scan(found)
        return found

    # ── Stage 2 Cold-Start & Single-Axis Commissioning ────────────────────

    def get_commissioning_status(self) -> dict[str, Any]:
        with self._lock:
            return {**self.calibration.stage2_gate_report(),
                    "jog_preview": type(self.bus) is VirtualRobstrideBus and self.bus.is_virtual,
                    "evidence_scope": "simulation" if self.bus.is_virtual else "physical_can",
                    "independent_stop": "not_instrumented", "mechanical_stop_verified": False}

    def audit_can_timeouts(
        self,
        apply_safe_default: bool = False,
        timeout_ms: int = 300,
    ) -> dict[str, Any]:
        """Read (and optionally configure <= 500 ms) firmware canTimeout (0x7028) on ID 1..7."""
        target_ms = max(50, min(MAX_SAFE_CAN_TIMEOUT_MS, int(timeout_ms)))
        spec = PARAMETER_TABLE["canTimeout"]
        target_raw = target_ms * CAN_TIMEOUT_TICKS_PER_MS
        results: list[dict[str, Any]] = []
        with self._lock:
            for j in self.joints:
                self.calibration.get(j.can_id).can_timeout_ms = None
                try:
                    if apply_safe_default:
                        tx_w = encode_write_param_frame(self.host_id, j.can_id, spec, target_raw)
                        self._send_and_read_status(tx_w, j, periodic=False)
                    tx_r = encode_read_param_frame(self.host_id, j.can_id, spec)
                    self.bus.send(tx_r, periodic=False)  # type: ignore[call-arg]
                    rx = self.bus.recv(timeout=0.05)
                    if rx is None:
                        results.append({"can_id": j.can_id, "ok": False, "timeout_ms": None})
                        continue
                    expected = pack_ext_id(CommunicationType.READ_PARAMETER, j.can_id, self.host_id)
                    if rx.arbitration_id != expected or len(rx.data) != 8 or rx.data[:4] != tx_r.data[:4]:
                        raise ValueError("Unexpected CAN timeout readback")
                    _, _, val = decode_param_response(rx)
                    raw = int(val)
                    ms = raw / CAN_TIMEOUT_TICKS_PER_MS
                    matched = not apply_safe_default or raw == target_raw
                    if matched:
                        self.calibration.record_can_timeout(j.can_id, math.ceil(ms))
                    results.append(
                        {
                            "can_id": j.can_id,
                            "ok": matched and 0 < ms <= MAX_SAFE_CAN_TIMEOUT_MS,
                            "timeout_raw": raw,
                            "timeout_ms": ms,
                        }
                    )
                except Exception as exc:
                    results.append({"can_id": j.can_id, "ok": False, "error": str(exc)})
            self.calibration.save()
            self.logger.log_event(
                "INFO",
                "can_timeout_audit",
                {"apply_safe_default": apply_safe_default, "target_ms": target_ms, "results": results},
            )
            return {"results": results, "report": self.calibration.stage2_gate_report()}

    def safe_single_axis_jog(self, can_id: int, delta_deg: float) -> dict[str, Any]:
        """Rehearse one isolated axis on virtual CAN with a 500 ms deadline."""
        if not math.isfinite(delta_deg) or not 0 < abs(delta_deg) <= 10.0:
            raise ValueError("Stage 2 安全点动步幅限制在 ±10° 以内")
        with self._lock:
            if self.safety.profile != SafetyProfile.SAFE_DEBUG:
                raise PermissionError("Stage 2 单轴点动仅允许在 SAFE_DEBUG (50%) 安全档位下执行")
            if self.estop_active:
                raise RuntimeError("急停状态已锁存，请先解除急停")

            j = self._joint_by_id(can_id)
            # MIRROR1 cannot acknowledge a bounded motor command or board-side stop.
            if type(self.bus) is not VirtualRobstrideBus or not self.bus.is_virtual:
                raise PermissionError("Physical jog requires a verified single-axis transport and stop watchdog")
            if self._policy_active or self._active_motion or self._traj_playing or self._jog_axis is not None:
                raise PermissionError("Stop the active operation before a single-axis jog")
            if self.mode != ControlMode.IDLE and not self.disable_all()["ok"]:
                raise PermissionError("失能未确认，禁止点动")
            if any(axis.motor_mode != "RESET" or axis.faults for axis in self.joints):
                raise PermissionError("All axes must report RESET without faults")
            self._bumpless_sync()
            self._enable_checked(j)
            self._bumpless_sync()
            self._jog_axis = can_id
            self._jog_until_s = time.perf_counter() + 0.5
            self.safety.mark_active()
            self.mode = ControlMode.MIT_JOINT
            self.logger.log_event("INFO", "motor_enable_single", {"can_id": can_id})

            # Use gentle low stiffness on target axis for safe hardware direction probing
            j.kp = min(j.kp, 22.0 if j.model == "rs-06" else 10.0)
            j.kd = min(j.kd, 2.5 if j.model == "rs-06" else 0.9)

            delta_val = (delta_deg / 100.0) if j.is_gripper else math.radians(delta_deg)
            lo, hi = self.safety.soft_limits(j.spec)
            j.q_des = max(lo, min(hi, j.q_actual + delta_val))
            self.logger.log_event(
                "INFO",
                "commissioning_single_jog",
                {"can_id": can_id, "delta_deg": round(delta_deg, 2), "kp": j.kp},
            )
            return {"ok": True, "can_id": can_id, "q_des": round(j.q_des, 4), "kp": j.kp}

    def update_joint_calibration(
        self,
        can_id: int,
        direction: int | None = None,
        direction_verified: bool | None = None,
        zero_verified: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._joint_by_id(can_id)
            if (direction is not None and direction < 0 and can_id <= 6
                    and getattr(self.bus, "multibody", None) is not None):
                raise RuntimeError("请先切回独立轴仿真再修改电机方向")
            jc = self.calibration.update_joint(
                can_id=can_id,
                direction=direction,
                direction_verified=direction_verified,
                zero_verified=zero_verified,
            )
            self._bumpless_sync()
            self.logger.log_event(
                "INFO",
                "joint_calibration_updated",
                {
                    "can_id": can_id,
                    "direction": jc.direction,
                    "direction_verified": jc.direction_verified,
                    "zero_verified": jc.zero_verified,
                },
            )
            return self.calibration.stage2_gate_report()

    def reset_commissioning(self) -> dict[str, Any]:
        with self._lock:
            self.calibration.reset_verifications()
            self.logger.log_event("WARNING", "commissioning_reset", {})
            return self.calibration.stage2_gate_report()

    # ── Stage 3 Closed-Loop Bench, Gravity ID, Drift & Soak ───────────────

    def get_stage3_status(self) -> dict[str, Any]:
        with self._lock:
            return self.stage3.report()

    def run_stage3_benchmark(self) -> dict[str, Any]:
        """Measure 7-axis CAN polling time & P99 loop jitter against Stage 3 < 3.5 ms gate."""
        with self._lock:
            rtt_avg_one = (
                sum(self._can_rtt_ms) / len(self._can_rtt_ms)
                if self._can_rtt_ms
                else 0.08
            )
            rtt_max_one = max(self._can_rtt_ms, default=0.12)
            poll_avg_7 = rtt_avg_one * 7.0
            poll_max_7 = rtt_max_one * 7.0
            jitter_p99 = _percentile(self._cycle_jitter_ms, 0.99)
            rep = self.stage3.record_bus_benchmark(poll_avg_7, poll_max_7, jitter_p99)
            self.logger.log_event("INFO", "stage3_bus_benchmark", rep["metrics"])
            return rep

    def run_stage3_gravity_id(self) -> dict[str, Any]:
        """Identify per-joint gravity compensation scales alpha_1..alpha_6 from static holding."""
        with self._lock:
            tau_g_cur = [j.tau_g for j in self.joints[:6]]
            tau_act_cur = [j.tau_actual for j in self.joints[:6]]
            scales = self.stage3.identify_gravity_scales([(tau_g_cur, tau_act_cur)])
            self.calibration.gravity_scales = list(scales)
            self.calibration.save()
            self.logger.log_event("INFO", "stage3_gravity_id", {"scales": scales})
            return self.stage3.report()

    def start_stage3_drift_test(self, duration_s: float = 3.0) -> dict[str, Any]:
        with self._lock:
            if self.estop_active:
                raise RuntimeError("急停状态已锁存，请先解除急停")
            self.set_mode(ControlMode.GRAVITY_COMP.value)
            q6 = [j.q_actual for j in self.joints[:6]]
            self.stage3.start_drift_test(q6, duration_s=duration_s)
            self.logger.log_event("INFO", "stage3_drift_test_start", {"duration_s": duration_s})
            return self.stage3.report()

    def start_stage3_soak(self, duration_s: float = 15.0) -> dict[str, Any]:
        with self._lock:
            if self.estop_active:
                raise RuntimeError("急停状态已锁存，请先解除急停")
            self.stage3.start_soak_test(duration_s=duration_s)
            if self.waypoints:
                self.play_trajectory(loop=True)
            self.logger.log_event("INFO", "stage3_soak_start", {"duration_s": duration_s})
            return self.stage3.report()

    def stop_stage3_soak(self) -> dict[str, Any]:
        with self._lock:
            self.stage3.stop_soak_test()
            self.stop_trajectory()
            self.logger.log_event("INFO", "stage3_soak_stop", {})
            return self.stage3.report()

    def read_parameter(self, can_id: int, param_name: str) -> dict[str, Any]:
        spec = PARAMETER_TABLE.get(param_name)
        if spec is None:
            raise ValueError(f"Unknown RobStride parameter: {param_name}")
        with self._lock:
            tx = encode_read_param_frame(self.host_id, can_id, spec)
            self.bus.send(tx, periodic=False)  # type: ignore[call-arg]
            rx = self.bus.recv(timeout=0.05)
            if rx is None:
                raise TimeoutError(f"No parameter response from CAN ID {can_id}")
            pid, pname, val = decode_param_response(rx)
            return {
                "can_id": can_id,
                "param_id": f"0x{pid:04X}",
                "name": pname,
                "value": round(val, 5) if isinstance(val, float) else val,
                "unit": spec.unit,
                "description": spec.description,
            }

    def write_parameter(self, can_id: int, param_name: str, value: float | int) -> dict[str, Any]:
        spec = PARAMETER_TABLE.get(param_name)
        if spec is None:
            raise ValueError(f"Unknown RobStride parameter: {param_name}")
        if not spec.writable:
            raise ValueError(f"Parameter {param_name} is read-only")
        with self._lock:
            if not self.bus.is_virtual:
                raise PermissionError("真机禁止通用参数写入，请使用专用标定或超时核验流程")
            j = self._joint_by_id(can_id)
            tx = encode_write_param_frame(self.host_id, can_id, spec, value)
            self._send_and_read_status(tx, j, periodic=False)
            return {"ok": True, "can_id": can_id, "name": param_name, "value": value}

    def send_raw_frame(
        self,
        comm_type: int,
        extra_data: int,
        device_id: int,
        data_hex: str,
    ) -> dict[str, Any]:
        cleaned = data_hex.replace(" ", "").replace("0x", "").replace(",", "")
        raw_bytes = bytes.fromhex(cleaned) if cleaned else bytes(8)
        if len(raw_bytes) < 8:
            raw_bytes = raw_bytes.ljust(8, b"\x00")
        if len(raw_bytes) > 8:
            raise ValueError("CAN data payload must be <= 8 bytes")
        ext_id = pack_ext_id(comm_type, extra_data, device_id)
        tx = CanFrame(arbitration_id=ext_id, data=raw_bytes, direction="TX")
        with self._lock:
            if not self.bus.is_virtual and comm_type not in (
                    CommunicationType.GET_DEVICE_ID, CommunicationType.READ_PARAMETER):
                raise PermissionError("真机 CAN 实验室只允许身份和参数读取")
            self.bus.send(tx, periodic=False)  # type: ignore[call-arg]
            rx = self.bus.recv(timeout=0.05)
            model_map = {j.can_id: j.model for j in self.joints}
            return {
                "tx": inspect_frame(tx, model_map),
                "rx": inspect_frame(rx, model_map) if rx is not None else None,
            }

    def _select_calibration(self, virtual: bool) -> None:
        store = self._simulation_calibration
        if not virtual:
            path = store.path
            store = CalibrationStore(path=path.with_name(path.stem + ".physical.json"))
            # A reconnect may be a different arm. Never inherit session evidence.
            for axis in self.joints:
                axis.motor_mode = "UNKNOWN"
            store.interlocks_verified = False
            for joint in store.joints.values():
                joint.uuid = None
                joint.can_timeout_ms = None
                joint.direction_verified = False
                joint.zero_verified = False
        self.calibration = store
        self.stage3 = Stage3Bench(initial_scales=store.gravity_scales)

    def switch_bus(
        self,
        interface: str,
        channel: str = "can0",
        bitrate: int = CAN_BITRATE,
    ) -> dict[str, Any]:
        with self._lock:
            stopped = self.disable_all()
            if not self.bus.is_virtual and not stopped["ok"]:
                raise RuntimeError("真机失能或健康检查失败，保留原连接和急停状态")
            if self.bus.is_connected:
                self.bus.disconnect()

            self._cycle_samples.clear()
            self._contact = None
            self._pbvs_grasped = False
            self.gmo.reset()
            self._gmo_tau_ext_nm.fill(0.0)
            self._gmo_f_ext_n.fill(0.0)
            self.compliant_imp.reset()
            self._mass_cache_q = None
            # Reset pose-dependent caches and keep physical transports on NumPy.
            self._feedback_kin = _FeedbackKinematics(
                (self._native_feedback or self.kin) if interface == "virtual" else self.kin
            )
            # Reset to SAFE_DEBUG whenever switching bus interfaces
            self.safety.set_profile(SafetyProfile.SAFE_DEBUG)

            self._select_calibration(interface == "virtual")
            if interface == "virtual":
                new_bus: CanTransport = VirtualRobstrideBus(
                    initial_pose=PRESET_POSES["home"]["joints"]
                )
                new_bus.connect()
                self.bus = new_bus
                self.enable_all()
            elif interface.startswith("dual_"):
                base_iface = interface[len("dual_"):]
                parts = [p.strip() for p in channel.split(",") if p.strip()]
                if len(parts) != 2:
                    raise ValueError("双路 CAN 通道格式需为 'can0,can1'（用英文逗号分隔两路通道）")
                b0 = HardwareCanBus(interface=base_iface, channel=parts[0], bitrate=bitrate)
                b1 = HardwareCanBus(interface=base_iface, channel=parts[1], bitrate=bitrate)
                new_bus = DualCanBus(primary=b0, secondary=b1)
                new_bus.connect()
                self.bus = new_bus
                self.mode = ControlMode.IDLE
                self.safety.mark_idle()
            else:
                new_bus = HardwareCanBus(interface=interface, channel=channel, bitrate=bitrate)
                new_bus.connect()
                self.bus = new_bus
                # Physical hardware ALWAYS starts disabled in IDLE
                self.mode = ControlMode.IDLE
                self.safety.mark_idle()
            self.logger.log_event(
                "WARNING" if interface != "virtual" else "INFO",
                "can_bus_switched",
                {"interface": interface, "channel": channel, "bitrate": bitrate, "backend": self.bus.backend_name},
            )
            return self.bus.stats()

    def hardware_info(self) -> dict[str, Any]:
        info = detect_hardware_interfaces()
        info["active"] = self.bus.stats()
        return info

    # ── High-level Control Modes ──────────────────────────────────────────

    def set_mode(self, mode_str: str) -> dict[str, Any]:
        new_mode = ControlMode(mode_str)
        with self._lock:
            self.stop_policy()
            if new_mode == ControlMode.IDLE:
                return self.disable_all()

            if self.estop_active:
                raise RuntimeError("急停状态已锁存，请先排查原因并点击【解除急停并使能】")

            if self.mode == ControlMode.IDLE:
                self.enable_all()

            self._active_motion = None
            if new_mode != ControlMode.TRAJECTORY:
                self._traj_playing = False

            self._bumpless_sync()

            if new_mode == ControlMode.CARTESIAN_IK:
                q6 = [j.q_actual for j in self.joints[:6]]
                fk = self.kin.forward_kinematics(q6, self.joints[6].q_actual)
                self.ik_target_xyz = list(fk.tcp_xyz)
                self.ik_target_rpy = list(fk.tcp_rpy)
                self.ik_reachable = True
                self.ik_last_error_mm = 0.0
            elif new_mode == ControlMode.IMPEDANCE:
                q6 = [j.q_actual for j in self.joints[:6]]
                fk = self.kin.forward_kinematics(q6, self.joints[6].q_actual)
                self.imp_target_xyz = list(fk.tcp_xyz)
                self._imp_target_R = fk.tcp_transform[:3, :3].copy()
                self._imp_null_q_ref = np.asarray(q6, dtype=np.float64)
                self.compliant_imp.reset()

            self.mode = new_mode
            return {"ok": True, "mode": self.mode.value}

    def update_joint_mit(
        self,
        can_id: int,
        q_des: float | None = None,
        kp: float | None = None,
        kd: float | None = None,
        tau_ff: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            j = self._joint_by_id(can_id)
            self._active_motion = None
            lo, hi = self.safety.soft_limits(j.spec)
            if q_des is not None:
                j.q_des = max(lo, min(hi, float(q_des)))
            if kp is not None:
                j.kp = max(0.0, min(self.safety.max_kp_for(j.spec), float(kp)))
            if kd is not None:
                j.kd = max(0.0, float(kd))
            if tau_ff is not None:
                lim_tau = self.safety.max_torque_for(j.spec)
                j.tau_ff_user = max(-lim_tau, min(lim_tau, float(tau_ff)))
            return {"ok": True, "can_id": can_id, "q_des": j.q_des, "kp": j.kp, "kd": j.kd}

    def set_gravity_options(
        self,
        feedforward: bool | None = None,
        gain: float | None = None,
        sim_gravity_enabled: bool | None = None,
        coupled: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if coupled is not None:
                if not isinstance(self.bus, VirtualRobstrideBus):
                    raise RuntimeError("六轴耦合仅支持虚拟 CAN")
                if coupled and self._multibody is None:
                    raise RuntimeError("请构建带 Python 扩展的新版 Rust 动力学内核")
                if coupled and any(
                    self.calibration.get(j.can_id).direction != 1
                    or self.calibration.get(j.can_id).homing_offset_rad != 0.0
                    for j in self.joints[:6]
                ):
                    raise RuntimeError("耦合仿真需要 URDF 默认方向与零偏")
                self.bus.multibody = self._multibody if coupled else None
                self.logger.log_event("INFO", "simulation_dynamics", {"coupled": coupled})
            if feedforward is not None:
                self.gravity_feedforward = bool(feedforward)
            if gain is not None:
                self.gravity_gain = max(0.0, min(1.5, float(gain)))
            if sim_gravity_enabled is not None and isinstance(self.bus, VirtualRobstrideBus):
                self.bus.gravity_enabled = bool(sim_gravity_enabled)
            return {
                "gravity_feedforward": self.gravity_feedforward,
                "gravity_gain": self.gravity_gain,
                "sim_gravity_enabled": getattr(self.bus, "gravity_enabled", True),
                "coupled": getattr(self.bus, "multibody", None) is not None,
            }

    def move_to_pose(self, target_joints_7: list[float], duration: float = 1.6) -> dict[str, Any]:
        if len(target_joints_7) != 7:
            raise ValueError("target_joints must have 7 elements (J1..J6 + gripper)")
        with self._lock:
            if self.estop_active:
                raise RuntimeError("急停状态已锁存，请先解除急停")
            if self.mode == ControlMode.IDLE:
                self.enable_all()
            self._traj_playing = False
            self.mode = ControlMode.MIT_JOINT
            q_start = [j.q_actual for j in self.joints]
            q_end = []
            for i in range(7):
                lo, hi = self.safety.soft_limits(self.joints[i].spec)
                q_end.append(max(lo, min(hi, float(target_joints_7[i]))))
            min_dur = compute_min_quintic_duration_s(
                q_start, q_end, self.safety.limits.max_joint_vel, min_duration_s=0.35
            )
            eff_dur = max(min_dur, float(duration))
            self._active_motion = ActiveMotion(
                q_start=q_start,
                q_end=q_end,
                start_time=time.perf_counter(),
                duration=eff_dur,
            )
            return {"ok": True, "target": q_end, "duration": eff_dur}

    def move_to_preset(self, preset_key: str) -> dict[str, Any]:
        preset = PRESET_POSES.get(preset_key)
        if preset is None:
            raise ValueError(f"Unknown preset: {preset_key}")
        return self.move_to_pose(preset["joints"], duration=1.5)

    def set_cartesian_target(
        self,
        xyz: list[float],
        rpy: list[float] | None = None,
        lock_orientation: bool | None = None,
        gripper: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.estop_active:
                raise RuntimeError("急停状态已锁存，请先解除急停")
            if self.mode == ControlMode.IDLE:
                self.enable_all()
            self.mode = ControlMode.CARTESIAN_IK
            self._active_motion = None
            self._traj_playing = False

            z_clamped, _ = self.safety.clamp_cartesian_z(float(xyz[2]))
            self.ik_target_xyz = [float(xyz[0]), float(xyz[1]), z_clamped]
            if rpy is not None:
                self.ik_target_rpy = [float(rpy[0]), float(rpy[1]), float(rpy[2])]
            if lock_orientation is not None:
                self.ik_lock_orientation = bool(lock_orientation)
            if gripper is not None:
                self.joints[6].q_des = max(0.0, min(1.0, float(gripper)))

            q_init = [j.q_des for j in self.joints[:6]]
            res = self.kin.inverse_kinematics(
                target_xyz=self.ik_target_xyz,
                target_rpy=self.ik_target_rpy if self.ik_lock_orientation else None,
                q_init=q_init,
            )
            self.ik_reachable = res.success
            self.ik_last_error_mm = round(res.pos_error_m * 1000.0, 2)
            for i in range(6):
                lo, hi = self.safety.soft_limits(self.joints[i].spec)
                self.joints[i].q_des = max(lo, min(hi, res.q[i]))
            return {
                "success": res.success,
                "pos_error_mm": self.ik_last_error_mm,
                "ori_error_deg": round(math.degrees(res.ori_error_rad), 2),
                "iterations": res.iterations,
                "q": res.q,
            }

    # ── Waypoints & Trajectory Playback ───────────────────────────────────

    def record_waypoint(self, name: str | None = None, duration: float = 1.8) -> dict[str, Any]:
        with self._lock:
            wp_id = f"wp-{int(time.time() * 1000) % 100000}"
            wp_name = name or f"路点 {len(self.waypoints) + 1}"
            joints = [round(j.q_actual, 4) for j in self.joints]
            wp = Waypoint(id=wp_id, name=wp_name, joints=joints, duration=max(0.4, float(duration)))
            self.waypoints.append(wp)
            return self._serialize_waypoints()

    def delete_waypoint(self, wp_id: str) -> dict[str, Any]:
        with self._lock:
            self.waypoints = [w for w in self.waypoints if w.id != wp_id]
            return self._serialize_waypoints()

    def clear_waypoints(self) -> dict[str, Any]:
        with self._lock:
            self._traj_playing = False
            self.waypoints.clear()
            return self._serialize_waypoints()

    def _playback_points(self):
        return self._transient_points if self._traj_playing and self._transient_points else self.waypoints

    def play_trajectory(self, loop: bool = False, *, transient: list[Waypoint] | None = None) -> dict[str, Any]:
        with self._lock:
            if self.estop_active:
                raise RuntimeError("急停状态已锁存，请先解除急停")
            if not (self.waypoints if transient is None else transient):
                raise ValueError("路点列表为空，请先记录至少 1 个路点")
            if self.mode == ControlMode.IDLE:
                self.enable_all()
            self.mode = ControlMode.TRAJECTORY
            self._transient_points = transient
            self._traj_playing = True
            self._traj_loop = bool(loop)
            self._traj_index = 0
            wp = self._playback_points()[0]
            self._active_motion = ActiveMotion(
                q_start=[j.q_actual for j in self.joints],
                q_end=list(wp.joints),
                start_time=time.perf_counter(),
                duration=wp.duration,
            )
            return {"ok": True, "playing": True, "loop": self._traj_loop}

    def stop_trajectory(self) -> dict[str, Any]:
        with self._lock:
            self._traj_playing = False
            self._active_motion = None
            if self.mode == ControlMode.TRAJECTORY:
                self.mode = ControlMode.MIT_JOINT
                self._bumpless_sync()
            return {"ok": True, "playing": False}

    def _serialize_waypoints(self) -> dict[str, Any]:
        return {
            "playing": self._traj_playing,
            "loop": self._traj_loop,
            "active_index": self._traj_index if self._traj_playing else -1,
            "completed_chunk": self._completed_chunk,
            "items": [
                {"id": w.id, "name": w.name, "joints": w.joints, "duration": w.duration}
                for w in self._playback_points()
            ],
        }

    # ── Virtual Simulation Extras ─────────────────────────────────────────

    def set_impedance_options(
        self,
        stiffness_n_m: list[float] | None = None,
        damping_ns_m: list[float] | None = None,
        target_xyz_m: list[float] | None = None,
        *,
        compliant_enabled: bool | None = None,
        ori_stiffness_nm_rad: list[float] | None = None,
        damping_ratio: float | None = None,
        stiction_scale: float | None = None,
        int_scale: float | None = None,
        torque_limit_nm: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if stiffness_n_m is not None and len(stiffness_n_m) == 3:
                self.imp_stiffness_n_m = [max(0.0, min(600.0, float(v))) for v in stiffness_n_m]
            if damping_ns_m is not None and len(damping_ns_m) == 3:
                self.imp_damping_ns_m = [max(0.0, min(80.0, float(v))) for v in damping_ns_m]
            if target_xyz_m is not None and len(target_xyz_m) == 3:
                z_clamped, _ = self.safety.clamp_cartesian_z(float(target_xyz_m[2]))
                self.imp_target_xyz = [float(target_xyz_m[0]), float(target_xyz_m[1]), z_clamped]
            if compliant_enabled is not None:
                self.compliant_impedance_enabled = bool(compliant_enabled)
                self.compliant_imp.reset()
            ori_k = list(self.compliant_imp.cfg.stiffness_6[3:6])
            if ori_stiffness_nm_rad is not None and len(ori_stiffness_nm_rad) == 3:
                ori_k = [max(0.0, min(25.0, float(v))) for v in ori_stiffness_nm_rad]
            self.compliant_imp.cfg.stiffness_6 = (
                self.imp_stiffness_n_m[0],
                self.imp_stiffness_n_m[1],
                self.imp_stiffness_n_m[2],
                ori_k[0],
                ori_k[1],
                ori_k[2],
            )
            if damping_ratio is not None:
                self.compliant_imp.cfg.damping_ratio = max(0.2, min(1.8, float(damping_ratio)))
            if stiction_scale is not None:
                self.compliant_imp.cfg.stiction_scale = max(0.0, min(0.85, float(stiction_scale)))
            if int_scale is not None:
                self.compliant_imp.cfg.int_scale = max(0.0, min(1.2, float(int_scale)))
            if torque_limit_nm is not None:
                self.compliant_imp.cfg.torque_limit_nm = max(0.5, min(12.0, float(torque_limit_nm)))
            return {
                "stiffness_n_m": list(self.imp_stiffness_n_m),
                "damping_ns_m": list(self.imp_damping_ns_m),
                "target_xyz_m": [round(v, 4) for v in self.imp_target_xyz],
                "compliant_enabled": self.compliant_impedance_enabled,
                "ori_stiffness_nm_rad": [round(v, 2) for v in self.compliant_imp.cfg.stiffness_6[3:6]],
                "damping_ratio": round(self.compliant_imp.cfg.damping_ratio, 3),
                "stiction_scale": round(self.compliant_imp.cfg.stiction_scale, 3),
                "int_scale": round(self.compliant_imp.cfg.int_scale, 3),
                "torque_limit_nm": round(self.compliant_imp.cfg.torque_limit_nm, 2),
            }

    def set_dynamics_options(
        self,
        *,
        friction_comp_enabled: bool | None = None,
        use_passive_load_friction: bool | None = None,
        fric_scale: float | None = None,
        rs06_knee_enabled: bool | None = None,
        rs06_knee_in_sim: bool | None = None,
        gmo_enabled: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if friction_comp_enabled is not None:
                self.dynamics.cfg.friction_comp_enabled = bool(friction_comp_enabled)
            if use_passive_load_friction is not None:
                self.dynamics.cfg.use_passive_load_friction = bool(use_passive_load_friction)
            if fric_scale is not None:
                s = max(0.0, min(1.0, float(fric_scale)))
                self.dynamics.cfg.fric_scale = s
                self.compliant_imp.cfg.fric_scale = s
            if rs06_knee_enabled is not None:
                self.dynamics.cfg.rs06_knee_enabled = bool(rs06_knee_enabled)
            if rs06_knee_in_sim is not None:
                self.dynamics.cfg.rs06_knee_in_sim = bool(rs06_knee_in_sim)
            if gmo_enabled is not None:
                self.gmo_enabled = bool(gmo_enabled)
                if self.gmo_enabled:
                    self.gmo.reset()
            out = self.dynamics.status_dict()
            out["gmo_enabled"] = self.gmo_enabled
            self.logger.log_event("INFO", "dynamics_options_updated", out)
            return out

    def zero_gmo_bias(self) -> dict[str, Any]:
        """Capture current stationary GMO residual as zero-force baseline."""
        with self._lock:
            self.gmo.zero_bias()
            self._gmo_tau_ext_nm.fill(0.0)
            self._gmo_f_ext_n.fill(0.0)
            self._tcp_force_est_n = [0.0, 0.0, 0.0]
            for j in self.joints[:6]:
                j.tau_ext_nm = 0.0
            return {
                "ok": True,
                "bias_zeroed": self.gmo.bias_zeroed,
                "r_bias_nm": [round(float(v), 4) for v in self.gmo.r_bias],
            }

    def _link_mass_matrix(self, q6_act: list[float], grip_act: float) -> np.ndarray:
        """Fast 6x6 URDF link mass matrix M_links(q) with small-motion pose caching."""
        q_arr = np.asarray(q6_act, dtype=np.float64)
        if (
            self._mass_cache_q is not None
            and abs(grip_act - self._mass_cache_grip) < 0.02
            and float(np.max(np.abs(q_arr - self._mass_cache_q))) < 0.006
        ):
            return self._mass_cache_M
        if self._multibody is not None:
            mass_with_rotor, _ = self._multibody.terms(
                q6_act, [0.0] * 6, max(0.0, min(1.0, float(grip_act))) * GRIPPER_FINGER_MAX_M, 0.0
            )
            M_links = np.asarray(mass_with_rotor, dtype=np.float64).copy()
            M_links[np.diag_indices(6)] -= self._sim_rotor_inertia
        else:
            M_links = self.rnea.mass_matrix(q6_act, gripper_norm=grip_act)
        self._mass_cache_M = M_links
        self._mass_cache_q = q_arr
        self._mass_cache_grip = float(grip_act)
        return M_links

    def _coriolis_transpose_dq(
        self,
        q6_act: list[float],
        dq6: np.ndarray,
        grip_act: float,
        eps_s: float = 1e-5,
    ) -> np.ndarray | None:
        """Compute C(q, dq)^T @ dq = Mdot @ dq - C @ dq for high-speed GMO accuracy."""
        if float(dq6 @ dq6) < 1e-4:
            return None
        if self._multibody is not None:
            q = np.asarray(q6_act, dtype=np.float64)
            delta = float(eps_s) * dq6
            travel = max(0.0, min(1.0, float(grip_act))) * GRIPPER_FINGER_MAX_M
            zeros = [0.0] * 6
            # Rotor inertia cancels identically in (M_plus - M_minus) @ dq.
            m_plus, _ = self._multibody.terms((q + delta).tolist(), zeros, travel, 0.0)
            m_minus, _ = self._multibody.terms((q - delta).tolist(), zeros, travel, 0.0)
            _, c_v = self._multibody.terms(q6_act, dq6.tolist(), travel, 0.0)
            mdot_v = (np.asarray(m_plus, dtype=np.float64) - np.asarray(m_minus, dtype=np.float64)) @ dq6 / (2.0 * float(eps_s))
            return mdot_v - np.asarray(c_v, dtype=np.float64)
        return self.rnea.coriolis_transpose_dq(q6_act, dq6, gripper_norm=grip_act, eps_s=eps_s)

    def set_safety_guards(
        self,
        z_fence_enabled: bool | None = None,
        table_z_min_mm: float | None = None,
        collision_guard_enabled: bool | None = None,
        collision_sensitivity: float | None = None,
        collision_reflex: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if z_fence_enabled is not None:
                self.safety.z_fence_enabled = bool(z_fence_enabled)
            if table_z_min_mm is not None:
                self.safety.table_z_min_m = max(0.01, min(0.30, float(table_z_min_mm) / 1000.0))
            if collision_guard_enabled is not None:
                self.safety.collision_guard_enabled = bool(collision_guard_enabled)
            if collision_sensitivity is not None:
                self.safety.collision_sensitivity = max(0.5, min(2.0, float(collision_sensitivity)))
            if collision_reflex in ("GRAVITY_COMP", "ESTOP"):
                self.safety.collision_reflex = collision_reflex
            self.logger.log_event("INFO", "safety_guards_updated", self.safety.status_dict())
            return self.safety.status_dict()

    def apply_tcp_wrench(
        self,
        force_xyz_n: list[float],
        duration_s: float = 0.45,
    ) -> dict[str, Any]:
        """Inject a temporary virtual 3D external force at TCP (for impedance & collision demos)."""
        if not isinstance(self.bus, VirtualRobstrideBus):
            raise RuntimeError("虚拟末端外力仅在虚拟仿真总线可用")
        if len(force_xyz_n) != 3:
            raise ValueError("force_xyz_n must have 3 elements [Fx, Fy, Fz] in Newtons")
        with self._lock:
            fx = max(-45.0, min(45.0, float(force_xyz_n[0])))
            fy = max(-45.0, min(45.0, float(force_xyz_n[1])))
            fz = max(-45.0, min(45.0, float(force_xyz_n[2])))
            self._virtual_tcp_wrench_n = [fx, fy, fz]
            self._virtual_wrench_until = time.perf_counter() + max(0.05, min(3.0, float(duration_s)))
            return {"ok": True, "force_xyz_n": [fx, fy, fz], "duration_s": duration_s}

    def virtual_nudge(self, can_id: int, torque_nm: float, duration: float = 0.35) -> dict[str, Any]:
        if not isinstance(self.bus, VirtualRobstrideBus):
            raise RuntimeError("虚拟推力仅在虚拟仿真总线可用")
        self.bus.nudge(can_id, torque_nm, duration)
        return {"ok": True, "can_id": can_id, "torque_nm": torque_nm, "duration": duration}

    def inject_fault(self, can_id: int, fault_name: str) -> dict[str, Any]:
        if not isinstance(self.bus, VirtualRobstrideBus):
            raise RuntimeError("故障注入仅在虚拟仿真总线可用")
        with self._lock:
            res = self.bus.inject_fault(can_id, fault_name)
            j = self._joint_by_id(can_id)
            j.faults = res["faults"]
            j.motor_mode = "RESET"
            # Enforce single-motor fault -> full-arm E-STOP interlock
            self.emergency_stop(reason=f"单轴故障联锁：ID {can_id} 触发 {', '.join(j.faults)}")
            return res

    def set_can_capture_periodic(self, enabled: bool) -> dict[str, Any]:
        self.bus._capture_periodic_mit = bool(enabled)
        return {"capture_periodic": self.bus._capture_periodic_mit}

    # ── 200 Hz Real-time Control Loop (Hybrid Precision Timer) ────────────

    def _control_loop(self) -> None:
        winmm = None
        if platform.system() == "Windows":
            try:
                winmm = ctypes.WinDLL("winmm")
                winmm.timeBeginPeriod(1)
            except Exception:
                winmm = None

        dt_target = 1.0 / CONTROL_LOOP_HZ
        next_deadline = time.perf_counter()
        last_t = next_deadline

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                raw_dt = t0 - last_t
                dt = max(0.0005, min(0.05, raw_dt))
                last_t = t0

                # Track actual frequency & jitter relative to 5.0 ms nominal period
                self.loop_hz_actual = 0.92 * self.loop_hz_actual + 0.08 * (1.0 / dt)
                self._cycle_jitter_ms.append(abs(raw_dt - dt_target) * 1000.0)

                try:
                    self._step_once(t0, dt)
                except Exception as exc:
                    with self._lock:
                        if self.mode != ControlMode.IDLE and not self.estop_active:
                            self.emergency_stop(f"控制周期异常 {type(exc).__name__}")
                compute_ms = (time.perf_counter() - t0) * 1000.0
                self._step_compute_ms.append(compute_ms)

                next_deadline += dt_target
                now = time.perf_counter()
                # If we fell behind by more than 2 cycles, resync deadline smoothly
                if next_deadline < now - dt_target:
                    next_deadline = now + dt_target

                remaining = next_deadline - now
                if remaining > 0.0012:
                    time.sleep(remaining - 0.0007)
                while time.perf_counter() < next_deadline:
                    if self._stop_event.is_set():
                        break
        finally:
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass

    def _step_once(self, now: float, dt: float) -> None:
        clock = time.perf_counter
        started = clock()
        with self._lock:
            if not self.bus.is_connected:
                if self._jog_axis is not None or self.mode != ControlMode.IDLE:
                    self.emergency_stop("Control bus disconnected, motor stop unconfirmed")
                return

            locked = clock()
            realtime = not self.bus.is_virtual or threading.current_thread() is self._thread
            if self.mode != ControlMode.IDLE and not self.estop_active:
                overdue = self.safety.feedback_timeout(locked if realtime else now, self._jog_axis)
                if overdue:
                    self.emergency_stop(overdue)
                    return
            if self._jog_axis is not None:
                if locked >= self._jog_until_s:
                    self.disable_all()
                elif type(self.bus) is not VirtualRobstrideBus:
                    self.emergency_stop("Unexpected transport during virtual jog")
                    return
                else:
                    for axis in self.joints:
                        vm = self.bus.motors[axis.can_id]
                        expected = "RUN" if axis.can_id == self._jog_axis else "RESET"
                        if vm.mode.name != expected or vm.faults.has_fault or vm.temperature >= TEMP_TRIP_C:
                            self.emergency_stop(f"Jog interlock ID={axis.can_id} {vm.mode.name} {vm.temperature} {vm.faults.active_names()}")
                            return
            q6_act = [j.q_actual for j in self.joints[:6]]
            grip_act = self.joints[6].q_actual

            # 1. Single-pass URDF FK + 6x6 Jacobian + Manipulability + Gravity Torques
            # Reuse only exact seven-axis feedback matches. Safety and bus I/O run every tick.
            bundle = self._feedback_kin.evaluate(q6_act, grip_act)
            self._tcp_xyz = bundle.fk.tcp_xyz
            self._tcp_rpy = bundle.fk.tcp_rpy
            self._manipulability = bundle.manipulability

            Jv = bundle.jacobian[:3, :]
            dq6, v_tcp = self._feedback_kin.velocities(tuple(j.dq_actual for j in self.joints[:6]))
            # Model C2 RS-06 high-torque knee (> 7.5 Nm on physical hardware) + TCP payload gravity
            tau_g_comp = self.dynamics.compensated_gravity_torques(
                bundle.gravity_torques,
                Jv,
                is_virtual=self.bus.is_virtual,
            )
            for i in range(6):
                self.joints[i].tau_g = tau_g_comp[i]
            self.joints[6].tau_g = 0.0

            kinematics = clock()
            # 1b. Denoised Generalized Momentum Observer (14-bit encoder dirty-derivative LPF)
            M_links = self._link_mass_matrix(q6_act, grip_act) if (
                self.gmo_enabled or (self.mode == ControlMode.IMPEDANCE and self.compliant_impedance_enabled)
            ) else None
            if self.gmo_enabled and M_links is not None:
                tau_act_6 = np.array([j.tau_actual for j in self.joints[:6]], dtype=np.float64)
                tau_g_6 = np.asarray(tau_g_comp, dtype=np.float64)
                if self.bus.is_virtual:
                    # Virtual bus velocity has zero encoder quantization noise; using exact dq6
                    # avoids 8 Hz LPF phase-lag residuals across the large simulated rotor inertia.
                    dq_gmo = dq6
                    self.gmo.dq_est = dq6.copy()
                    tau_f_obs = 0.08 * np.tanh(dq_gmo * 12.0) + self._sim_viscous * dq_gmo
                    arm_obs = self._sim_rotor_inertia
                    M_obs = M_links if getattr(self.bus, "multibody", None) is not None else np.zeros((6, 6), dtype=np.float64)
                    ct_dq_obs = (
                        self._coriolis_transpose_dq(q6_act, dq_gmo, grip_act)
                        if getattr(self.bus, "multibody", None) is not None
                        else None
                    )
                else:
                    # Physical RobStride hardware: 14-bit encoder dirty-derivative 8 Hz LPF
                    dq_gmo = self.gmo.estimate_velocity(dt, q6_act, dq_fallback=dq6)
                    tau_f_obs = self.dynamics.model_friction_torques(dq_gmo, tau_g_6)
                    arm_obs = np.asarray(self.dynamics.cfg.armature_kg_m2, dtype=np.float64)
                    M_obs = M_links
                    ct_dq_obs = self._coriolis_transpose_dq(q6_act, dq_gmo, grip_act)
                try:
                    tau_ext_gmo, f_ext_gmo = self.gmo.update(
                        dt,
                        M_obs,
                        bundle.jacobian,
                        q6_act,
                        tau_act_6,
                        tau_g_6,
                        tau_f_obs,
                        coriolis_T_dq=ct_dq_obs,
                        dq_override=dq_gmo,
                        armature_override=arm_obs,
                    )
                    self._gmo_tau_ext_nm = tau_ext_gmo
                    self._gmo_f_ext_n = f_ext_gmo
                    for i in range(6):
                        self.joints[i].tau_ext_nm = float(tau_ext_gmo[i])
                    self._tcp_force_est_n = [float(f_ext_gmo[0]), float(f_ext_gmo[1]), float(f_ext_gmo[2])]
                except Exception:
                    self._tcp_force_est_n = [0.0, 0.0, 0.0]
            else:
                tau_ext_vec = self._residual_nm
                for i in range(6):
                    j = self.joints[i]
                    raw_ext = j.tau_actual - j.tau_g
                    j.tau_ext_nm = 0.78 * j.tau_ext_nm + 0.22 * raw_ext
                    tau_ext_vec[i] = j.tau_ext_nm
                try:
                    self._tcp_force_est_n = self._feedback_kin.estimate_force_n(tau_ext_vec)
                except Exception:
                    self._tcp_force_est_n = [0.0, 0.0, 0.0]

            # 1c. Apply active virtual TCP wrench onto virtual motors (if in simulation)
            if isinstance(self.bus, VirtualRobstrideBus):
                if now < self._virtual_wrench_until:
                    f_ext = np.asarray(self._virtual_tcp_wrench_n, dtype=np.float64)
                    tau_ext_sim = Jv.T @ f_ext
                    for i in range(6):
                        self.bus.set_external_torque(self.joints[i].can_id, float(tau_ext_sim[i]))
                elif any(v != 0.0 for v in self._virtual_tcp_wrench_n):
                    self._virtual_tcp_wrench_n = [0.0, 0.0, 0.0]
                    for i in range(6):
                        self.bus.set_external_torque(self.joints[i].can_id, 0.0)

            observer = clock()
            # 1d. Table Z-fence + Workspace obstacle repulsive potential field + Self-collision check
            f_z_wall = self.safety.compute_z_fence_force_n(self._tcp_xyz[2], float(v_tcp[2]))
            f_obs = self.collision.compute_obstacle_repulsive_force_n(self._tcp_xyz)
            f_repulse = (f_obs[0], f_obs[1], f_obs[2] + f_z_wall)
            if any(f_repulse):
                tau_z_wall = Jv.T @ np.asarray(f_repulse, dtype=np.float64)
            else:
                tau_z_wall = _ZERO_TORQUES
            self.collision.check_self_collision(bundle.fk.joint_origins, self._tcp_xyz)

            # 1d-2. Passive load-dependent friction feedforward (Model C2 + payload already in tau_g)
            dq_ctrl = self.gmo.dq_est if (self.gmo_enabled and not self.bus.is_virtual) else dq6
            kd_gc_vec: np.ndarray | None = None
            if self.mode == ControlMode.GRAVITY_COMP:
                if self.dynamics.cfg.use_passive_load_friction:
                    kd_gc_vec = self.dynamics.gravity_comp_kd_base()
                    tau_fric_6 = self.dynamics.friction_torques(dq_ctrl, tau_g_comp, kd_base=kd_gc_vec)
                else:
                    tau_fric_6 = self.dynamics.friction_torques(dq6)
            else:
                tau_fric_6 = _ZERO_TORQUES

            # 1e. Precompute Cartesian impedance torques if in IMPEDANCE mode
            tau_imp_6 = _ZERO_TORQUES
            kd_imp_vec: np.ndarray | None = None
            if self.mode == ControlMode.IMPEDANCE:
                p_err = np.asarray(self.imp_target_xyz, dtype=np.float64) - np.asarray(self._tcp_xyz, dtype=np.float64)
                if self.compliant_impedance_enabled and M_links is not None:
                    o_err = rotation_error_vector(bundle.fk.tcp_transform[:3, :3], self._imp_target_R)
                    e6 = np.concatenate([p_err, o_err])
                    q6_arr = np.asarray(q6_act, dtype=np.float64)
                    f_ext_norm = float(np.linalg.norm(self._gmo_f_ext_n[:3]))
                    tau_imp_arr = self.compliant_imp.step(
                        dt=dt,
                        err_6=e6,
                        q=q6_arr,
                        q_ref=self._imp_null_q_ref,
                        dq_filt=dq_ctrl,
                        M_links=M_links,
                        J_6x6=bundle.jacobian,
                        tau_g=tau_g_comp,
                        f_ext_norm_n=f_ext_norm,
                    )
                    if f_z_wall != 0.0:
                        tau_imp_arr = tau_imp_arr + Jv[2, :] * f_z_wall
                    tau_imp_6 = tau_imp_arr
                    kd_imp_vec = active_kd_base(self.compliant_imp.cfg.fric_scale)
                else:
                    k_vec = np.asarray(self.imp_stiffness_n_m, dtype=np.float64)
                    d_vec = np.asarray(self.imp_damping_ns_m, dtype=np.float64)
                    f_task = k_vec * p_err - d_vec * v_tcp
                    f_task[2] += f_z_wall
                    tau_task = Jv.T @ f_task

                    # Null-space posture damping keeps wrist calm without disturbing TCP spring force
                    q6_arr = np.asarray(q6_act, dtype=np.float64)
                    Jv_pinv = Jv.T @ np.linalg.inv(Jv @ Jv.T + 0.01 * _EYE3)
                    null_proj = _EYE6 - Jv.T @ Jv_pinv.T
                    tau_null = null_proj @ (1.6 * (self._imp_null_q_ref - q6_arr) - 0.45 * dq6)
                    tau_imp_6 = tau_task + tau_null

            dynamics = clock()
            # 2. Advance active quintic motion / trajectory playback
            if self._active_motion is not None:
                m = self._active_motion
                u = (now - m.start_time) / m.duration
                s, ds, _ = quintic_blend(u)
                for i in range(7):
                    dq_seg = m.q_end[i] - m.q_start[i]
                    self.joints[i].q_des = m.q_start[i] + s * dq_seg
                    self.joints[i].dq_des = (ds / m.duration) * dq_seg
                if u >= 1.0:
                    for i in range(7):
                        self.joints[i].q_des = m.q_end[i]
                        self.joints[i].dq_des = 0.0
                    self._active_motion = None
                    if self._traj_playing and self._playback_points():
                        points = self._playback_points()
                        next_idx = self._traj_index + 1
                        if next_idx < len(points):
                            self._traj_index = next_idx
                            wp = points[next_idx]
                            self._active_motion = ActiveMotion(
                                q_start=[j.q_actual for j in self.joints],
                                q_end=list(wp.joints),
                                start_time=now,
                                duration=wp.duration,
                            )
                        elif self._traj_loop:
                            self._traj_index = 0
                            wp = points[0]
                            self._active_motion = ActiveMotion(
                                q_start=[j.q_actual for j in self.joints],
                                q_end=list(wp.joints),
                                start_time=now,
                                duration=wp.duration,
                            )
                        else:
                            if self._transient_points:
                                self._completed_chunk = points[0].id.split("-")[0]
                            self._traj_playing = False
                            self.mode = ControlMode.MIT_JOINT

            trajectory = clock()
            # 3. Apply SafetyGuard filtering & transmit 29-bit MIT CAN frames
            is_active = self.mode != ControlMode.IDLE and not self.estop_active
            trip_reason: str | None = None

            complete_feedback = False
            if is_active:
                g_scales = self.stage3.m.gravity_scales
                tx_batch: list[CanFrame] = []
                for idx, j in enumerate(self.joints):
                    if self._jog_axis is not None and j.can_id != self._jog_axis:
                        continue
                    g_scale = g_scales[idx] if idx < 6 else 1.0
                    if self.mode == ControlMode.GRAVITY_COMP and not j.is_gripper:
                        kp_raw = 0.0
                        kd_raw = float(kd_gc_vec[idx]) if kd_gc_vec is not None else (j.kd * self.gravity_comp_damping_scale)
                        tau_raw = (
                            self.gravity_gain * g_scale * j.tau_g
                            + tau_fric_6[idx]
                            + j.tau_ff_user
                            + float(tau_z_wall[idx])
                        )
                        q_target_raw = j.q_actual
                        dq_target_raw = 0.0
                        j.q_des = j.q_actual
                        j.q_cmd_filtered = j.q_actual
                    elif self.mode == ControlMode.IMPEDANCE and not j.is_gripper:
                        kp_raw = 0.0
                        kd_raw = float(kd_imp_vec[idx]) if (kd_imp_vec is not None and not self.bus.is_virtual) else 0.15
                        tau_raw = float(tau_imp_6[idx]) + self.gravity_gain * g_scale * j.tau_g + j.tau_ff_user
                        q_target_raw = j.q_actual
                        dq_target_raw = 0.0
                        j.q_des = j.q_actual
                        j.q_cmd_filtered = j.q_actual
                    else:
                        kp_raw = j.kp
                        kd_raw = j.kd
                        ff_g = (
                            self.gravity_gain * g_scale * j.tau_g
                            if (self.gravity_feedforward and not j.is_gripper)
                            else 0.0
                        )
                        tau_raw = ff_g + j.tau_ff_user + (float(tau_z_wall[idx]) if idx < 6 else 0.0)
                        q_target_raw = j.q_des
                        dq_target_raw = j.dq_des

                    if self._jog_axis is not None:
                        tau_raw = 0.0
                    safe_cmd = self.safety.filter_mit_command(
                        spec=j.spec,
                        q_prev=j.q_cmd_filtered,
                        q_des=q_target_raw,
                        dq_des=dq_target_raw,
                        kp=kp_raw,
                        kd=kd_raw,
                        tau_ff=tau_raw,
                        dt=dt,
                    )
                    j.q_cmd_filtered = safe_cmd.q_cmd

                    cal = self.calibration.get(j.can_id)
                    dir_sign = 1 if j.is_gripper else cal.direction
                    tx_batch.append(
                        encode_mit_frame(
                            device_id=j.can_id,
                            model=j.model,
                            position=self._to_motor_rad(j, safe_cmd.q_cmd),
                            velocity=(
                                safe_cmd.dq_cmd * GRIPPER_MOTOR_MAX_RAD
                                if j.is_gripper
                                else safe_cmd.dq_cmd * dir_sign
                            ),
                            kp=safe_cmd.kp,
                            kd=safe_cmd.kd,
                            torque=safe_cmd.tau_ff * dir_sign,
                        )
                    )

                    if self._jog_axis == 6 and j.can_id == 6 and not self.safety.jog_effort_allowed(
                            j.spec, tx_batch[-1], self._to_motor_rad(j, j.q_actual), j.dq_actual * dir_sign):
                        self.emergency_stop("J6 jog MIT torque reference outside SAFE_DEBUG")
                        return

                # Pipelined 7-axis batch TX -> batch RX (eliminates 6 serial USB round-trips)
                t_can0 = clock()
                if realtime:
                    overdue = self.safety.feedback_timeout(t_can0, self._jog_axis)
                    if overdue:
                        self.emergency_stop(overdue)
                        return
                replies = self.bus.exchange_batch(tx_batch, timeout_s=CAN_STATUS_TIMEOUT_S, periodic=True)
                if replies.fault is not None:
                    fault = replies.fault
                    motor_id = (fault.arbitration_id >> 8) & 0xFF
                    self.emergency_stop(
                        reason=f"CAN FAULT_REPORT Type 21 ID={motor_id} data={fault.data.hex()}"
                    )
                    return
                exchanged = clock()
                if self._policy_pending_s is not None:
                    self._policy_to_batch_us.append((t_can0 - self._policy_pending_s) * 1e6)
                    self._policy_pending_s = None
                complete_feedback = True
                batch_rtt_ms = (exchanged - t_can0) * 1000.0
                if replies:
                    self._can_rtt_ms.append(batch_rtt_ms / max(1, len(replies)))

                received_at = time.time()
                for axis_index, j in enumerate(self.joints):
                    if self._jog_axis is not None and j.can_id != self._jog_axis:
                        continue
                    rx_frame = replies.get(j.can_id)
                    got_reply = False
                    sent = tx_batch[0 if self._jog_axis is not None else axis_index]
                    if rx_frame is not None and sent.timestamp <= rx_frame.timestamp <= received_at:
                        try:
                            st = decode_status_frame(rx_frame, j.model)
                        except ValueError:
                            self.emergency_stop(f"J{j.can_id} 状态帧无效")
                            return
                        if st.device_id == j.can_id and st.host_id == self.host_id:
                            self._apply_status(j, st)
                            if not self.bus.is_virtual and j.motor_mode != "RUN":
                                self.emergency_stop(f"J{j.can_id} 运行中反馈为 {j.motor_mode}")
                                return
                            got_reply = True

                    complete_feedback &= got_reply
                    reason = self.safety.evaluate_motor_health(
                        can_id=j.can_id,
                        temperature=j.temperature,
                        faults=j.faults,
                        received_reply=got_reply,
                        now=exchanged if realtime else now,
                        is_active=True,
                    )
                    if reason and trip_reason is None:
                        trip_reason = reason

            else:
                t_can0 = exchanged = clock()
            decoded = clock()
            # 4. Step virtual physics and refresh passive telemetry if IDLE
            if isinstance(self.bus, VirtualRobstrideBus):
                try:
                    pad_tau = None
                    if self._contact is not None:
                        pad_tau = (bundle.jacobian.T @ self._contact.wrench).tolist()
                    self.bus.step_physics(dt, bundle.gravity_torques, pad_tau)
                except (ValueError, ArithmeticError) as exc:
                    if self.bus.multibody is None:
                        raise
                    self.bus.multibody = None
                    self.emergency_stop(reason=f"虚拟耦合动力学求解失败: {exc}")
                    return
                if not is_active:
                    for j in self.joints:
                        vm = self.bus.motors[j.can_id]
                        j.q_actual = self._from_motor_rad(j, vm.position)
                        j.dq_actual = vm.velocity / GRIPPER_MOTOR_MAX_RAD if j.is_gripper else vm.velocity
                        j.tau_actual = vm.torque
                        j.temperature = vm.temperature
                        j.vbus = vm.vbus
                        if j.motor_mode != "UNKNOWN":
                            j.motor_mode = vm.mode.name
                        j.faults = vm.faults.active_names()
                else:
                    for j in self.joints:
                        j.vbus = self.bus.motors[j.can_id].vbus

                if self._contact is not None:
                    try:
                        self._contact.step(bundle.fk.tcp_transform, grip_act, dt)
                    except Exception as exc:
                        self._contact = None
                        self._pbvs_grasped = False
                        self.emergency_stop(reason=f"虚拟接触求解失败: {exc}")
                        return
                    self._pbvs_object_xyz_m = self._contact.data.qpos[:3].tolist()
                    self._pbvs_grasped = self._contact.grasped

            physics = clock()
            warns = self.safety.refresh_warnings()
            warns_key = tuple(warns)
            if warns_key and warns_key != self._last_warnings_key:
                self.logger.log_event("WARNING", "thermal_warning", {"warnings": warns})
            self._last_warnings_key = warns_key

            if self.lerobot.recording:
                self._lerobot_tick_div += 30
                if self._lerobot_tick_div >= CONTROL_LOOP_HZ:
                    self._lerobot_tick_div -= CONTROL_LOOP_HZ
                    self.lerobot.append_frame(
                        now, [j.q_actual for j in self.joints], [j.q_des for j in self.joints],
                        self._tcp_xyz, [j.tau_ext_nm for j in self.joints[:6]], self._get_pbvs_telemetry()
                    )

            # 5. Record 200 Hz frame into zero-I/O 5-second memory blackbox ring
            last_step_ms = self._step_compute_ms[-1] if self._step_compute_ms else 0.0
            self.logger.record_sample(
                ts_perf=now,
                mode=self.mode.value,
                estop=self.estop_active,
                step_ms=last_step_ms,
                tcp_xyz_m=self._tcp_xyz,
                joints_snapshot=[
                    (j.q_des, j.q_actual, j.dq_actual, j.tau_actual, j.temperature)
                    for j in self.joints
                ],
            )

            recorded = clock()
            # 5b. Advance Stage 3 drift / soak runners if active
            if self.stage3.m.drift_running:
                if self.stage3.step_drift_test(now, [j.q_actual for j in self.joints[:6]]):
                    self.logger.log_event("INFO", "stage3_drift_test_done", self.stage3.report()["metrics"])
            if self.stage3.m.soak_running:
                max_t = max(j.temperature for j in self.joints)
                poll_7_ms = (self._can_rtt_ms[-1] * 7.0) if self._can_rtt_ms else 0.0
                has_err = self.estop_active or any(bool(j.faults) for j in self.joints)
                if self.stage3.step_soak_test(now, max_t, poll_7_ms, has_err):
                    self._traj_playing = False
                    self.logger.log_event("INFO", "stage3_soak_done", self.stage3.report()["metrics"])

            if trip_reason is not None:
                self.emergency_stop(reason=trip_reason)
            elif is_active and self.mode in (
                ControlMode.MIT_JOINT,
                ControlMode.CARTESIAN_IK,
                ControlMode.TRAJECTORY,
            ):
                # Evaluate unexpected external collision during position-controlled modes
                col_msg = self.safety.evaluate_collision(
                    tau_ext_6_nm=[j.tau_ext_nm for j in self.joints[:6]],
                    dq_6_rad_s=[j.dq_actual for j in self.joints[:6]],
                    enabled_now=True,
                )
                if col_msg is not None:
                    self.logger.log_event(
                        "WARNING",
                        "collision_detected",
                        {"detail": col_msg, "reflex": self.safety.collision_reflex},
                    )
                    self.logger.trigger_blackbox_dump(
                        reason=col_msg,
                        tag="collision",
                        can_frames=self.bus.get_recent_frames(limit=60),
                        safety_status=self.safety.status_dict(),
                    )
                    if self.safety.collision_reflex == "ESTOP":
                        self.emergency_stop(reason=col_msg)
                    else:
                        # Compliant cobot reflex: immediately yield into zero-gravity mode
                        self._active_motion = None
                        self._traj_playing = False
                        self._bumpless_sync()
                        self.mode = ControlMode.GRAVITY_COMP

            interlocks = clock()
            # Only complete virtual feedback may drive a new action. Time spent here
            # remains part of the measured 200 Hz step, including the native inference.
            if self._policy_active and is_active and complete_feedback and not self.estop_active:
                self._policy_divider += 100
                if self._policy_divider >= CONTROL_LOOP_HZ:
                    self._policy_divider -= CONTROL_LOOP_HZ
                    self._policy_feedback_s = time.perf_counter()
                    if self._policy_inline:
                        self._policy_step(self._policy_stop_ev)
                    else:
                        self._policy_tick.set()

            if (
                self._dynamic_sim_enabled
                and not self._pbvs_grasped
                and self._dynamic_grasp.phase in ("IDLE", "SEARCH", "TRACK_INTERCEPT", "DESCEND", "GRASP")
            ):
                self._step_dynamic_sim_target(now)

            if (
                self._dynamic_grasp_active
                and is_active
                and not self.estop_active
                and self.mode == ControlMode.MIT_JOINT
            ):
                self._dynamic_grasp_divider += 50
                if self._dynamic_grasp_divider >= CONTROL_LOOP_HZ:
                    self._dynamic_grasp_divider -= CONTROL_LOOP_HZ
                    self._step_dynamic_grasp(now)
            elif self._dynamic_grasp_active and self.mode != ControlMode.MIT_JOINT:
                self._cancel_dynamic_grasp()

            self._cycle_samples.append((
                started, locked, kinematics, observer, dynamics, trajectory,
                t_can0, exchanged, decoded, physics, recorded, interlocks, clock(),
            ))

    def cycle_profile(self) -> dict[str, Any]:
        with self._lock:
            samples = tuple(self._cycle_samples)
        return summarize_cycles(samples)

    def _joint_by_id(self, can_id: int) -> JointControlState:
        for j in self.joints:
            if j.can_id == can_id:
                return j
        raise KeyError(f"Unknown CAN motor ID: {can_id}")

    # ── Telemetry Snapshot ────────────────────────────────────────────────

    def telemetry(self, after_can_seq: int = 0) -> dict[str, Any]:
        with self._lock:
            avg_compute = (
                sum(self._step_compute_ms) / len(self._step_compute_ms)
                if self._step_compute_ms
                else 0.0
            )
            avg_rtt = (
                sum(self._can_rtt_ms) / len(self._can_rtt_ms)
                if self._can_rtt_ms
                else 0.0
            )
            return {
                "ts": round(time.time(), 3),
                "mode": self.mode.value,
                "estop": self.estop_active,
                "loop_hz": round(self.loop_hz_actual, 1),
                "perf": {
                    "feedback_kernel": "rust" if self._feedback_kin._kin is self._native_feedback else "numpy",
                    "target_hz": CONTROL_LOOP_HZ,
                    "actual_hz": round(self.loop_hz_actual, 1),
                    "step_compute_ms": round(avg_compute, 3),
                    "step_compute_p99_ms": round(_percentile(self._step_compute_ms, 0.99), 3),
                    "cycle_jitter_p99_ms": round(_percentile(self._cycle_jitter_ms, 0.99), 3),
                    "can_rtt_avg_ms": round(avg_rtt, 3),
                    "can_rtt_max_ms": round(max(self._can_rtt_ms, default=0.0), 3),
                },
                "safety": self.safety.status_dict(),
                "dynamics": {**self.dynamics.status_dict(), "gmo_enabled": self.gmo_enabled},
                "gmo": {
                    "enabled": self.gmo_enabled,
                    "bias_zeroed": self.gmo.bias_zeroed,
                    "tau_ext_nm": [round(float(v), 3) for v in self._gmo_tau_ext_nm],
                    "f_ext_n": [round(float(v), 3) for v in self._gmo_f_ext_n],
                    "f_ext_norm_n": round(float(np.linalg.norm(self._gmo_f_ext_n[:3])), 3),
                    "dq_filt": [round(float(v), 4) for v in self.gmo.dq_est],
                },
                "collision": self.collision.status_dict(),
                "frontier": self.get_frontier_status(),
                "pbvs": self._get_pbvs_telemetry(),
                "dynamic_grasp": self.get_dynamic_grasp_status(),
                "policy": self.get_policy_status(),
                "blackbox": self.logger.status_dict(),
                "bus": self.bus.stats(),
                "capture_periodic": self.bus._capture_periodic_mit,
                "gravity": {
                    "feedforward": self.gravity_feedforward,
                    "gain": round(self.gravity_gain, 2),
                    "sim_gravity_enabled": getattr(self.bus, "gravity_enabled", True),
                    "coupled": getattr(self.bus, "multibody", None) is not None,
                    "coupled_available": isinstance(self.bus, VirtualRobstrideBus) and self._multibody is not None,
                },
                "impedance": {
                    "stiffness_n_m": [round(v, 1) for v in self.imp_stiffness_n_m],
                    "damping_ns_m": [round(v, 1) for v in self.imp_damping_ns_m],
                    "target_xyz": [round(v, 4) for v in self.imp_target_xyz],
                    "tcp_force_est_n": [round(v, 2) for v in self._tcp_force_est_n],
                    "compliant_enabled": self.compliant_impedance_enabled,
                    "damping_ratio": round(self.compliant_imp.cfg.damping_ratio, 3),
                    "directional_damping": [round(float(v), 2) for v in self.compliant_imp.last_d_cart],
                    "tau_int_nm": [round(float(v), 4) for v in self.compliant_imp.tau_int],
                    "stiction_scale": round(self.compliant_imp.cfg.stiction_scale, 3),
                    "int_scale": round(self.compliant_imp.cfg.int_scale, 3),
                },
                "tcp": {
                    "xyz": [round(v, 4) for v in self._tcp_xyz],
                    "rpy": [round(v, 4) for v in self._tcp_rpy],
                    "manipulability": round(self._manipulability, 4),
                    "target_xyz": [round(v, 4) for v in self.ik_target_xyz],
                    "target_rpy": [round(v, 4) for v in self.ik_target_rpy],
                    "lock_orientation": self.ik_lock_orientation,
                    "reachable": self.ik_reachable,
                    "error_mm": self.ik_last_error_mm,
                },
                "gripper_opening_mm": round(self.joints[6].q_actual * GRIPPER_FINGER_MAX_M * 2000.0, 1),
                "joints": [
                    {
                        "can_id": j.can_id,
                        "name": j.name,
                        "label": j.label,
                        "model": j.model,
                        "is_gripper": j.is_gripper,
                        "lower": round(self.safety.soft_limits(j.spec)[0], 4),
                        "upper": round(self.safety.soft_limits(j.spec)[1], 4),
                        "max_kp": round(self.safety.max_kp_for(j.spec), 1),
                        "q_des": round(j.q_des, 4),
                        "q_actual": round(j.q_actual, 4),
                        "dq_actual": round(j.dq_actual, 3),
                        "tau_actual": round(j.tau_actual, 3),
                        "tau_g": round(j.tau_g, 3),
                        "tau_ext_nm": round(j.tau_ext_nm, 3),
                        "tau_ff_user": round(j.tau_ff_user, 3),
                        "kp": round(j.kp, 2),
                        "kd": round(j.kd, 2),
                        "temperature": round(j.temperature, 1),
                        "vbus": round(j.vbus, 2),
                        "motor_mode": j.motor_mode,
                        "faults": j.faults,
                    }
                    for j in self.joints
                ],
                "waypoints": self._serialize_waypoints(),
                "can_frames": self.bus.get_recent_frames(limit=35, after_seq=after_can_seq),
            }

    # ── Frontier Engines (RNEA, S-Curve, Rust 500 Hz Daemon, MuJoCo, LeRobot) ─

    def set_frontier_options(
        self,
        rnea_feedforward: bool | None = None,
        scurve_online: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if rnea_feedforward is not None:
                self.rnea_feedforward_enabled = bool(rnea_feedforward)
            if scurve_online is not None:
                self.scurve_online_enabled = bool(scurve_online)
                if self.scurve_online_enabled:
                    self.scurve.sync([j.q_actual for j in self.joints[:6]])
        self.logger.log_event(
            "INFO",
            "frontier_options_updated",
            {
                "rnea_feedforward": self.rnea_feedforward_enabled,
                "scurve_online": self.scurve_online_enabled,
            },
        )
        return self.get_frontier_status()

    def start_lerobot_recording(self, task_prompt: str = "pick_and_place") -> dict[str, Any]:
        with self._lock:
            self._lerobot_tick_div = 0
            res = self.lerobot.start(task_prompt=task_prompt)
        self.logger.log_event("INFO", "lerobot_recording_started", res)
        return self.get_frontier_status()

    def stop_lerobot_recording(self) -> dict[str, Any]:
        with self._lock:
            saved = self.lerobot.stop_and_save()
        self.logger.log_event("INFO", "lerobot_recording_saved", saved or {})
        return {"saved": saved, "status": self.get_frontier_status()}

    def run_rust_daemon_bench(self, cycles: int = 500, hz: int = 500) -> dict[str, Any]:
        exe = (
            Path(__file__).resolve().parent.parent
            / "rust_core"
            / "target"
            / "release"
            / "b601_rt_daemon.exe"
        )
        if not exe.exists():
            raise FileNotFoundError(f"Rust 500 Hz daemon binary not found: {exe}")
        safe_cycles = max(50, min(2000, int(cycles)))
        safe_hz = max(100, min(1000, int(hz)))
        proc = subprocess.run(
            [str(exe), "--cycles", str(safe_cycles), "--hz", str(safe_hz)],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        summary = json.loads(proc.stdout.strip().splitlines()[-1])
        self._last_rust_daemon_bench = summary
        self.logger.log_event("INFO", "rust_rt_daemon_bench", summary)
        return summary

    def get_frontier_status(self) -> dict[str, Any]:
        mj = self._mujoco_cached
        return {
            "rnea_feedforward_enabled": self.rnea_feedforward_enabled,
            "scurve_online_enabled": self.scurve_online_enabled,
            "rust_daemon_ready": self._rust_daemon_ready,
            "rust_daemon_last_bench": self._last_rust_daemon_bench,
            "mujoco": {
                "installed": mj["mujoco_installed"],
                "scene_ready": mj["grasp_scene_xml_exists"],
            },
            "lerobot": {
                "recording": self.lerobot.recording,
                "task": self.lerobot.task_prompt,
                "recorded_frames": len(self.lerobot._frames),
                "episodes_saved": self.lerobot._episode_idx,
            },
            "mcp_server_ready": self._mcp_server_ready,
        }

    # ── PBVS 3D Visual Servoing Pick & Place ──────────────────────────────────

    def set_contact_scene(self, enabled: bool, mass_kg: float, friction: float) -> dict[str, Any]:
        # XML compilation and optional dependency loading stay outside the loop lock.
        scene = ContactScene(mass_kg, friction) if enabled else None
        with self._lock:
            if type(self.bus) is not VirtualRobstrideBus:
                raise RuntimeError("接触场景仅支持虚拟 CAN")
            if self._policy_active or self._traj_playing or self._active_motion is not None:
                raise RuntimeError("请先停止策略和轨迹")
            self._pbvs_grasped = False
            self._pbvs_object_xyz_m = [0.34, -0.1, 0.055]
            self._pbvs_place_xyz_m = [0.24, 0.18, 0.055]
            self._contact = scene
            return self._get_pbvs_telemetry()

    def _update_pbvs_grasp(self) -> None:
        if self._contact is not None:
            return
        grip = float(self.joints[6].q_actual)
        tcp = self._tcp_xyz
        obj = self._pbvs_object_xyz_m
        dist_m = math.sqrt(
            (tcp[0] - obj[0]) ** 2 + (tcp[1] - obj[1]) ** 2 + (tcp[2] - obj[2]) ** 2
        )
        if not self._pbvs_grasped and grip >= 0.55 and dist_m <= 0.075:
            self._pbvs_grasped = True
        elif self._pbvs_grasped and grip <= 0.35:
            self._pbvs_grasped = False
            self._pbvs_object_xyz_m = [
                round(tcp[0], 4),
                round(tcp[1], 4),
                round(max(0.055, tcp[2]), 4),
            ]
        if self._pbvs_grasped:
            self._pbvs_object_xyz_m = [round(tcp[0], 4), round(tcp[1], 4), round(tcp[2], 4)]

    def _get_pbvs_telemetry(self) -> dict[str, Any]:
        self._update_pbvs_grasp()
        phase = "IDLE"
        if self._traj_playing and 0 <= self._traj_index < len(self._playback_points()):
            phase = self._playback_points()[self._traj_index].name
        elif self._pbvs_grasped:
            phase = "HOLDING"
        self._pbvs_phase = phase

        return {
            "object_xyz_m": [round(v, 4) for v in self._pbvs_object_xyz_m],
            "place_xyz_m": [round(v, 4) for v in self._pbvs_place_xyz_m],
            "grasped": self._pbvs_grasped,
            "contact_available": type(self.bus) is VirtualRobstrideBus,
            "contact": self._contact.status() if self._contact is not None else None,
            "phase": self._pbvs_phase,
        }

    def set_pbvs_scene(
        self,
        object_xyz_m: list[float] | None = None,
        place_xyz_m: list[float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._contact is not None and self._traj_playing:
                raise RuntimeError("Stop the transfer before changing the contact scene")
            if self._contact is None or object_xyz_m is not None:
                self._pbvs_grasped = False
            if object_xyz_m is not None and len(object_xyz_m) == 3:
                self._pbvs_object_xyz_m = [
                    max(0.16, min(0.46, float(object_xyz_m[0]))),
                    max(-0.32, min(0.32, float(object_xyz_m[1]))),
                    max(0.055, min(0.35, float(object_xyz_m[2]))),
                ]
                if self._contact is not None:
                    self._contact.reset(self._pbvs_object_xyz_m)
            if place_xyz_m is not None and len(place_xyz_m) == 3:
                self._pbvs_place_xyz_m = [
                    max(0.16, min(0.46, float(place_xyz_m[0]))),
                    max(-0.32, min(0.32, float(place_xyz_m[1]))),
                    max(0.055, min(0.35, float(place_xyz_m[2]))),
                ]
            return self._get_pbvs_telemetry()

    def execute_pbvs_pick_place(
        self,
        object_xyz_m: list[float] | None = None,
        place_xyz_m: list[float] | None = None,
        *,
        hold_after_lift: bool = False,
    ) -> dict[str, Any]:
        if self.estop_active:
            raise RuntimeError("急停状态下禁止执行 PBVS 视觉抓取，请先解除急停。")
        if object_xyz_m is not None or place_xyz_m is not None:
            self.set_pbvs_scene(object_xyz_m=object_xyz_m, place_xyz_m=place_xyz_m)

        with self._lock:
            q_cur = [j.q_actual for j in self.joints[:6]]
            scene = self._contact
            if scene is not None and (self._traj_playing or not scene.on_table or self._policy_active):
                raise RuntimeError("请等待方块落稳且轨迹停止")
            obj = list(self._pbvs_object_xyz_m)
            plc = list(self._pbvs_place_xyz_m)

        stages = plan_pbvs_pick_place(
            kin=self.kin,
            q_current_6=q_cur,
            object_xyz_m=obj,
            place_xyz_m=plc,
            z_floor_min_m=max(0.045, self.safety.table_z_min_m),
            contact=scene is not None,
            standoff_z_m=0.047 if scene is not None else 0.085,
        )
        if hold_after_lift:
            lift = next(i for i, stage in enumerate(stages) if stage.name == "LIFT_OBJECT")
            stages = stages[:lift + 1]
        with self._lock:
            if hold_after_lift and (not self.bus.is_virtual or self._pbvs_grasped):
                raise RuntimeError("仅支持在仿真中夹取未抓持的方块")
            if scene is not None and (self._traj_playing or not scene.on_table
                                      or plc != self._pbvs_place_xyz_m
                                      or math.dist(obj, self._pbvs_object_xyz_m) > 0.001):
                raise RuntimeError("Contact scene changed while planning")
            if self._contact is not scene or self.estop_active or self._policy_active:
                raise RuntimeError("场景已改变或急停，取消执行")
            self.waypoints = [
                Waypoint(
                    id=f"pbvs_{idx}",
                    name=s.name,
                    joints=list(s.joints),
                    duration=s.duration_s,
                )
                for idx, s in enumerate(stages)
            ]
            self.play_trajectory(loop=False)
        self.logger.log_event(
            "INFO",
            "pbvs_pick_place_started",
            {"object_xyz_m": obj, "place_xyz_m": plc, "stages": len(stages)},
        )
        return {
            "started": True,
            "stages": serialize_pbvs_plan(stages),
            "pbvs": self._get_pbvs_telemetry(),
        }

    # ── Dynamic Grasping (Moving-Target Tracking & Intercept) ─────────────────

    def _step_dynamic_sim_target(self, now_s: float) -> None:
        """Advance a simulated moving object in virtual CAN for dynamic grasp testing."""
        if type(self.bus) is not VirtualRobstrideBus:
            self._dynamic_sim_enabled = False
            return
        t = max(0.0, now_s - self._dynamic_sim_t0_s)
        ox, oy, oz = self._dynamic_sim_origin_m
        if self._dynamic_sim_mode == "oscillate":
            w = 2.0 * math.pi * self._dynamic_sim_freq_hz
            y = oy + self._dynamic_sim_amp_m * math.sin(w * t)
            vy = self._dynamic_sim_amp_m * w * math.cos(w * t)
            pos = [ox, max(-0.30, min(0.30, y)), oz]
            vel = [0.0, vy, 0.0]
        elif self._dynamic_sim_mode == "random":
            import random as _random
            dt = max(0.0, min(0.04, now_s - self._dynamic_sim_last_step_s))
            self._dynamic_sim_last_step_s = now_s
            if now_s >= self._dynamic_sim_next_switch_s:
                ang = _random.uniform(0.0, 2.0 * math.pi)
                spd = _random.uniform(0.03, self._dynamic_sim_speed_limit)
                self._dynamic_sim_vel_m_s = [spd * math.cos(ang), spd * math.sin(ang), 0.0]
                self._dynamic_sim_next_switch_s = now_s + 0.35
            px = self._dynamic_sim_pos_m[0] + self._dynamic_sim_vel_m_s[0] * dt
            py = self._dynamic_sim_pos_m[1] + self._dynamic_sim_vel_m_s[1] * dt
            pz = self._dynamic_sim_pos_m[2]
            if px < 0.22 or px > 0.42:
                self._dynamic_sim_vel_m_s[0] = -self._dynamic_sim_vel_m_s[0]
                px = max(0.22, min(0.42, px))
            if py < -0.20 or py > 0.16:
                self._dynamic_sim_vel_m_s[1] = -self._dynamic_sim_vel_m_s[1]
                py = max(-0.20, min(0.16, py))
            self._dynamic_sim_pos_m = [px, py, pz]
            pos = list(self._dynamic_sim_pos_m)
            vel = list(self._dynamic_sim_vel_m_s)
        else:
            vx, vy, vz = self._dynamic_sim_vel_m_s
            pos = [
                max(0.16, min(0.46, ox + vx * t)),
                max(-0.30, min(0.30, oy + vy * t)),
                max(0.055, min(0.35, oz + vz * t)),
            ]
            # Stop velocity if hitting workspace boundary so intercept stays physical
            eff_vx = 0.0 if (pos[0] <= 0.16 or pos[0] >= 0.46) else vx
            eff_vy = 0.0 if (pos[1] <= -0.30 or pos[1] >= 0.30) else vy
            eff_vz = 0.0 if (pos[2] <= 0.055 or pos[2] >= 0.35) else vz
            vel = [eff_vx, eff_vy, eff_vz]

        self._pbvs_object_xyz_m = pos
        if self._dynamic_grasp_active:
            self._dynamic_grasp.observe_target(
                xyz_m=pos,
                velocity_m_s=vel,
                timestamp_s=now_s,
                track_id=1,
                source="sim",
            )

    def _step_dynamic_grasp(self, now_s: float) -> None:
        q_cur = [j.q_actual for j in self.joints[:6]]
        self._update_pbvs_grasp()
        if self._contact is not None:
            # Feed live MuJoCo cube position into dynamic grasp estimator (when not yet holding)
            self._dynamic_grasp.observe_target(
                xyz_m=self._contact.data.qpos[:3].tolist(),
                velocity_m_s=self._contact.data.qvel[:3].tolist(),
                timestamp_s=now_s,
                track_id=1,
                source="mujoco_contact",
            )
        res = self._dynamic_grasp.step(
            q_cur_6=q_cur,
            tcp_xyz_m=self._tcp_xyz,
            grasped=self._pbvs_grasped,
            now_s=now_s,
        )
        if res.target_joints_7 is not None:
            # Smoothly slew q_des per 50 Hz tick so contact approach avoids collision-reflex spikes
            max_arm_step = 0.020 if self._contact is not None else 0.08
            max_grip_step = 0.04 if self._contact is not None else 0.12
            for idx, (j, val) in enumerate(zip(self.joints, res.target_joints_7)):
                lo, hi = self.safety.soft_limits(j.spec)
                target = max(lo, min(hi, float(val)))
                step_lim = max_grip_step if idx == 6 else max_arm_step
                delta = target - j.q_des
                if abs(delta) > step_lim:
                    target = j.q_des + math.copysign(step_lim, delta)
                j.q_des = target
                j.dq_des = 0.0
        if res.done:
            self._dynamic_grasp_active = False
            self._dynamic_sim_enabled = False
            self._bumpless_sync()
            self.logger.log_event(
                "INFO" if res.phase == "DONE" else "WARN",
                "dynamic_grasp_finished",
                {"phase": res.phase, "reason": res.abort_reason},
            )

    def _cancel_dynamic_grasp(self) -> None:
        if self._dynamic_grasp_active or self._dynamic_sim_enabled:
            self._dynamic_grasp_active = False
            self._dynamic_sim_enabled = False
            if self._dynamic_grasp.phase not in ("DONE", "ABORT", "IDLE"):
                self._dynamic_grasp.phase = "IDLE"
            if self.mode == ControlMode.MIT_JOINT and self._active_motion is None:
                self._bumpless_sync()

    def get_dynamic_grasp_status(self) -> dict[str, Any]:
        with self._lock:
            out = self._dynamic_grasp.status(active=self._dynamic_grasp_active)
            out["sim_enabled"] = self._dynamic_sim_enabled
            out["sim_mode"] = self._dynamic_sim_mode
            out["sim_vel_m_s"] = [round(v, 4) for v in self._dynamic_sim_vel_m_s]
            return out

    def update_dynamic_target(
        self,
        xyz_m: list[float],
        velocity_m_s: list[float] | None = None,
        timestamp_s: float | None = None,
        track_id: int | None = None,
        source: str = "external",
    ) -> dict[str, Any]:
        with self._lock:
            est = self._dynamic_grasp.observe_target(
                xyz_m=xyz_m,
                velocity_m_s=velocity_m_s,
                timestamp_s=timestamp_s,
                track_id=track_id,
                source=source,
            )
            self._pbvs_object_xyz_m = [
                max(0.16, min(0.46, est.xyz_m[0])),
                max(-0.32, min(0.32, est.xyz_m[1])),
                max(0.055, min(0.35, est.xyz_m[2])),
            ]
            return self.get_dynamic_grasp_status()

    def update_dynamic_target_from_d415(
        self,
        objects: list[dict[str, Any]],
        base_from_camera_m: list[list[float]],
        timestamp_s: float | None = None,
        preferred_track_id: int | None = None,
        preferred_name: str | None = None,
    ) -> dict[str, Any]:
        selected = select_d415_track(
            objects=objects,
            base_from_camera_m=base_from_camera_m,
            preferred_track_id=preferred_track_id,
            preferred_name=preferred_name,
            z_floor_min_m=max(0.045, self.safety.table_z_min_m),
        )
        if selected is None:
            status = self.get_dynamic_grasp_status()
            status["d415_matched"] = False
            return status
        status = self.update_dynamic_target(
            xyz_m=selected["xyz_m"],
            velocity_m_s=selected["velocity_m_s"],
            timestamp_s=timestamp_s,
            track_id=selected["track_id"],
            source="d415",
        )
        status["d415_matched"] = True
        status["d415_name"] = selected.get("name")
        return status

    def configure_dynamic_target_sim(
        self,
        enabled: bool,
        mode: str = "linear",
        velocity_m_s: list[float] | None = None,
        origin_xyz_m: list[float] | None = None,
        amp_m: float = 0.08,
        freq_hz: float = 0.35,
    ) -> dict[str, Any]:
        with self._lock:
            if type(self.bus) is not VirtualRobstrideBus:
                raise RuntimeError("模拟移动目标仅支持虚拟 CAN")
            self._dynamic_sim_enabled = bool(enabled)
            self._dynamic_sim_mode = mode if mode in ("linear", "oscillate", "random") else "linear"
            if velocity_m_s is not None and len(velocity_m_s) == 3:
                self._dynamic_sim_vel_m_s = [float(v) for v in velocity_m_s]
            if origin_xyz_m is not None and len(origin_xyz_m) == 3:
                self._dynamic_sim_origin_m = [
                    max(0.16, min(0.46, float(origin_xyz_m[0]))),
                    max(-0.30, min(0.30, float(origin_xyz_m[1]))),
                    max(0.055, min(0.35, float(origin_xyz_m[2]))),
                ]
            self._dynamic_sim_amp_m = max(0.01, min(0.18, float(amp_m)))
            self._dynamic_sim_freq_hz = max(0.05, min(1.0, float(freq_hz)))
            now_s = time.monotonic()
            self._dynamic_sim_t0_s = now_s
            self._dynamic_sim_last_step_s = now_s
            self._dynamic_sim_next_switch_s = now_s + 0.35
            self._dynamic_sim_pos_m = list(self._dynamic_sim_origin_m)
            if self._dynamic_sim_enabled:
                self._pbvs_object_xyz_m = list(self._dynamic_sim_origin_m)
            return self.get_dynamic_grasp_status()

    def start_dynamic_grasp(
        self,
        place_xyz_m: list[float] | None = None,
        object_xyz_m: list[float] | None = None,
        velocity_m_s: list[float] | None = None,
        sim_mode: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.estop_active:
                raise RuntimeError("急停状态下禁止启动动态抓取，请先解除急停。")
            if self._policy_active:
                raise RuntimeError("请先停止当前策略后再启动动态抓取。")
            if self.mode == ControlMode.IDLE:
                if type(self.bus) is not VirtualRobstrideBus:
                    raise RuntimeError("真机 CAN 未使能，请先手动使能并切换到 MIT 模式。")
                raise RuntimeError("请先使能并切换到 MIT_JOINT 模式。")
            self._traj_playing = False
            self._active_motion = None
            self._pbvs_grasped = False
            now_s = time.monotonic()
            self._bumpless_sync()
            if self.mode != ControlMode.MIT_JOINT:
                self.mode = ControlMode.MIT_JOINT
            self._dynamic_grasp.cfg = DynamicGraspConfig(
                z_floor_min_m=max(0.045, self.safety.table_z_min_m),
                contact=self._contact is not None,
            )
            self._dynamic_grasp.reset(
                place_xyz_m=place_xyz_m or self._pbvs_place_xyz_m,
                now_s=now_s,
            )
            if place_xyz_m is not None and len(place_xyz_m) == 3:
                self._pbvs_place_xyz_m = list(self._dynamic_grasp.place_xyz_m)
            if object_xyz_m is not None and len(object_xyz_m) == 3:
                vel = velocity_m_s if (velocity_m_s is not None and len(velocity_m_s) == 3) else [0.0, 0.0, 0.0]
                self._dynamic_grasp.observe_target(
                    xyz_m=object_xyz_m,
                    velocity_m_s=vel,
                    timestamp_s=now_s,
                    track_id=1,
                    source="manual",
                )
                self._pbvs_object_xyz_m = list(self._dynamic_grasp.estimator.estimate.xyz_m)
                if sim_mode in ("linear", "oscillate", "random") and type(self.bus) is VirtualRobstrideBus:
                    self._dynamic_sim_enabled = True
                    self._dynamic_sim_mode = sim_mode
                    self._dynamic_sim_origin_m = list(self._dynamic_grasp.estimator.estimate.xyz_m)
                    self._dynamic_sim_pos_m = list(self._dynamic_sim_origin_m)
                    self._dynamic_sim_vel_m_s = [float(v) for v in vel]
                    self._dynamic_sim_t0_s = now_s
                    self._dynamic_sim_last_step_s = now_s
                    self._dynamic_sim_next_switch_s = now_s + 0.35
            self._dynamic_grasp_divider = 0
            self._dynamic_grasp_active = True
            self.logger.log_event(
                "INFO",
                "dynamic_grasp_started",
                {
                    "place_xyz_m": self._pbvs_place_xyz_m,
                    "object_xyz_m": self._pbvs_object_xyz_m,
                    "sim_mode": sim_mode,
                },
            )
            return self.get_dynamic_grasp_status()

    def stop_dynamic_grasp(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_dynamic_grasp()
            return self.get_dynamic_grasp_status()

    def replay_latest_lerobot_episode(self) -> dict[str, Any]:
        files = sorted(self.lerobot.episodes_dir.glob("episode_*.jsonl"))
        if not files:
            raise FileNotFoundError("尚未录制任何 LeRobot 示范轨迹，请先点击录制。")
        latest = files[-1]
        rows: list[dict[str, Any]] = []
        for line in latest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "observation.state" in obj:
                rows.append(obj)
        if not rows:
            raise ValueError(f"示范文件 {latest.name} 不包含有效帧数据。")

        # Downsample into smooth replay waypoints (up to 16 keyframes)
        step = max(1, len(rows) // 16)
        keyframes = rows[::step]
        if keyframes[-1] is not rows[-1]:
            keyframes.append(rows[-1])

        with self._lock:
            self.waypoints = [
                Waypoint(
                    id=f"lerobot_replay_{i}",
                    name=f"REPLAY_{i+1}",
                    joints=[float(v) for v in row["observation.state"][:7]],
                    duration=0.45,
                )
                for i, row in enumerate(keyframes)
            ]
        self.logger.log_event(
            "INFO",
            "lerobot_episode_replay",
            {"file": latest.name, "keyframes": len(keyframes)},
        )
        self.play_trajectory(loop=False)
        return {"replaying": latest.name, "keyframes": len(keyframes)}

    def execute_nl_command(self, text: str) -> dict[str, Any]:
        intent = parse_nl_command(text)
        skill = intent["skill"]
        result: dict[str, Any] = {"intent": intent, "executed": False}
        if skill == "estop":
            self.emergency_stop(reason=f"自然语言指令急停: {text}")
            result["executed"] = True
        elif skill == "move_preset":
            self.move_to_preset(intent["preset"])
            result["executed"] = True
        elif skill == "gripper":
            with self._lock:
                self.joints[6].q_des = float(intent["value"])
            result["executed"] = True
        elif skill == "dynamic_grasp":
            result["dynamic_grasp"] = self.start_dynamic_grasp(
                place_xyz_m=intent["place_xyz_m"],
                object_xyz_m=self._pbvs_object_xyz_m,
                velocity_m_s=[0.0, 0.0, 0.0],
            )
            result["executed"] = True
        elif skill == "pbvs_pick_place":
            result["pbvs"] = self.execute_pbvs_pick_place(place_xyz_m=intent["place_xyz_m"])
            result["executed"] = True
        elif skill == "lerobot_replay":
            result["replay"] = self.replay_latest_lerobot_episode()
            result["executed"] = True
        self.logger.log_event("INFO", "nl_command", {"text": text, "skill": skill, "executed": result["executed"]})
        return result

    # ── 100 Hz Closed-Loop Embodied Policy Runner ──────────────────────────────

    def _find_neural_checkpoint(self, mode: str) -> Path | None:
        names = (
            ("act_v2_contact.pt", "act_v2_dagger.pt", "act_v2_policy.pt")
            if mode == "act_v2"
            else ("diffusion_contact.pt",)
        )
        search_dirs: list[Path] = [self.logger.logs_dir]
        if LOGS_DIR not in search_dirs:
            search_dirs.append(LOGS_DIR)
        for d in search_dirs:
            for name in names:
                cand = d / name
                if cand.exists():
                    return cand
        return None

    def get_policy_status(self) -> dict[str, Any]:
        with self._lock:
            act_ready = self._act_v2 is not None or self._find_neural_checkpoint("act_v2") is not None
            diff_ready = self._diffusion is not None or self._find_neural_checkpoint("diffusion") is not None
            modes = ["rust"]
            if self._rff is not None:
                modes.append("rff")
            if act_ready:
                modes.append("act_v2")
            if diff_ready:
                modes.append("diffusion")
            if self._harness is not None:
                modes.append("harness")
            return {
                "active": self._policy_active,
                "mode": self._policy_mode,
                "rff_ready": self._rff is not None,
                "act_v2_ready": act_ready,
                "diffusion_ready": diff_ready,
                "harness_spec": self._harness.spec if self._policy_mode == "harness" and self._harness is not None else None,
                "available_modes": modes,
                "training": self._training,
                "available": type(self.bus) is VirtualRobstrideBus,
                "name": self._policy.name,
                "backend": self._policy.backend,
                "binding": self._policy.binding,
                "schedule": "inline" if self._policy_inline else "worker",
                "feedback_to_batch_p50_us": round(_percentile(self._policy_to_batch_us, 0.5), 2),
                "feedback_to_batch_p99_us": round(_percentile(self._policy_to_batch_us, 0.99), 2),
                "wake_p50_us": round(_percentile(self._policy_wake_us, 0.5), 2),
                "feedback_to_command_p50_us": round(_percentile(self._policy_feedback_to_command_us, 0.5), 2),
                "feedback_to_command_p99_us": round(_percentile(self._policy_feedback_to_command_us, 0.99), 2),
                "phase": self._policy_phase,
                "step_count": self._policy.step_count,
                "last_inference_us": round(self._policy.last_inference_us, 2),
                "inference_p50_us": round(_percentile(self._policy_inference_us, 0.50), 2),
                "inference_p99_us": round(_percentile(self._policy_inference_us, 0.99), 2),
                "period_jitter_p99_us": round(_percentile(self._policy_jitter_us, 0.99), 2),
                "actual_hz": round((self._policy_count - 1) /
                                   max(1e-9, self._policy_prev_s - self._policy_first_s), 1)
                             if self._policy_prev_s and self._policy_count > 1 else 0.0,
                "rate_hz": 100,
                "last_train": self._last_train_metrics,
            }

    def set_policy_mode(self, mode: str, checkpoint_path: str | Path | None = None) -> dict[str, Any]:
        if mode not in ("rust", "rff", "act_v2", "diffusion"):
            raise ValueError("未知策略")
        loaded_neural: Any | None = None
        if mode in ("act_v2", "diffusion"):
            ckpt = Path(checkpoint_path) if checkpoint_path else self._find_neural_checkpoint(mode)
            if ckpt is None or not ckpt.exists():
                raise RuntimeError(f"未找到 {mode} 策略权重文件")
            if mode == "act_v2":
                from .fast_inference import FastNumpyActV2
                loaded_neural = FastNumpyActV2(ckpt)
            else:
                from .fast_inference import FastNumpyDiffusion
                loaded_neural = FastNumpyDiffusion(ckpt, ddim_steps=3)

        with self._lock:
            if self._policy_active or self._training:
                raise RuntimeError("请先停止策略或等待训练结束")
            if mode == "rust":
                selected: Any = self._expert
            elif mode == "rff":
                if self._rff is None:
                    raise RuntimeError("请先训练 RFF 策略")
                selected = self._rff
            elif mode == "act_v2":
                self._act_v2 = loaded_neural
                selected = loaded_neural
            else:
                self._diffusion = loaded_neural
                selected = loaded_neural
            self._policy = selected
            self._policy_mode = mode
            self._clear_policy_metrics()
            self._policy_phase = "IDLE"
            return self.get_policy_status()

    def load_policy_harness(
        self,
        spec: Any,
        *,
        action_space: str = "joint_abs",
        max_step_rad: float = 0.35,
        timeout_ms: float = 0.0,
        grip_invert: bool = False,
    ) -> dict[str, Any]:
        """Hot-plug ANY model (callable, .pt/.onnx/.json, http://, lerobot:, mod:obj) into the loop."""
        from .policy_harness import HarnessConfig, load_policy

        cfg = HarnessConfig(
            action_space=action_space,
            max_step_rad=max_step_rad,
            timeout_ms=timeout_ms,
            grip_invert=grip_invert,
        )
        harness = load_policy(spec, kin=self.kin, config=cfg)
        with self._lock:
            if self._policy_active or self._training:
                raise RuntimeError("请先停止策略或等待训练结束")
            self._harness = harness
            self._policy = harness
            self._policy_mode = "harness"
            self._clear_policy_metrics()
            self._policy_phase = "IDLE"
            status = self.get_policy_status()
        self.logger.log_event(
            "INFO",
            "policy_harness_loaded",
            {"spec": harness.spec, "backend": harness.backend, "action_space": action_space},
        )
        return status

    def train_embodied_policy(self) -> dict[str, Any]:
        with self._lock:
            if self._policy_active or self._training:
                raise RuntimeError("已有策略运行或正在训练")
            self._training = True
        try:
            policy, metrics = train_fast_imitation_policy(
                self.kin, self.lerobot.episodes_dir, self.logger.logs_dir / "trained_policy.json"
            )
            with self._lock:
                self._rff = policy
                self._policy = policy
                self._policy_mode = "rff"
                self._clear_policy_metrics()
                self._policy_phase = "IDLE"
                self._last_train_metrics = metrics
            self.logger.log_event("INFO", "policy_trained_fast", metrics)
            return metrics
        finally:
            with self._lock:
                self._training = False

    def _clear_policy_metrics(self) -> None:
        self._policy.reset()
        self._policy_prev_s = None
        self._policy_count = 0
        self._policy_inference_us.clear()
        self._policy_wake_us.clear()
        self._policy_feedback_to_command_us.clear()
        self._policy_pending_s = None
        self._policy_to_batch_us.clear()
        self._policy_inline = self._policy.binding == "pyo3"
        self._policy_jitter_us.clear()

    def _policy_permitted(self) -> bool:
        return (self._contact is None and type(self.bus) is VirtualRobstrideBus and self.bus.is_connected
                and not self.estop_active and self.mode == ControlMode.MIT_JOINT
                and self._active_motion is None and not self._traj_playing
                and all(j.motor_mode == "RUN" and not j.faults for j in self.joints))

    def start_policy(self, expected_mode: str | None = None) -> dict[str, Any]:
        with self._lock:
            if expected_mode and self.get_policy_status()["mode"] != expected_mode:
                raise RuntimeError("策略已切换，请重新启动")
            if self._training or self._policy_active or not self._policy_permitted():
                raise RuntimeError("策略仅允许在虚拟总线、全轴使能且空闲的 MIT 模式启动")
            self._bumpless_sync()
            self._clear_policy_metrics()
            self._policy_active = True
            self._policy_phase = "APPROACH"
            self._policy_divider = 0
            self._policy_started_s = self._policy_feedback_s = time.perf_counter()
            self._policy_prev_s = None
            self._policy_held = False
            event = self._policy_stop_ev = threading.Event()
            self._policy_tick = threading.Event()
            if self._policy_inline:
                self._policy_thread = threading.Thread(
                    target=self._policy_watchdog, args=(event,), name="b601-policy-monitor", daemon=True
                )
            else:
                self._policy_thread = threading.Thread(
                    target=self._policy_loop, args=(event, self._policy_tick), name="b601-policy-100hz", daemon=True
                )
            self._policy_thread.start()
            self.logger.log_event("INFO", "policy_started", {"name": self._policy.name})
            return self.get_policy_status()

    def _policy_watchdog(self, event: threading.Event) -> None:
        # Wait for the silence deadline, not for every sample. Recheck under the
        # lock so a late wake cannot cancel a new run or a fresh observation.
        while not event.is_set():
            remaining = WATCHDOG_TIMEOUT_S - (time.perf_counter() - self._policy_feedback_s)
            if remaining > 0:
                event.wait(remaining)
                continue
            with self._lock:
                if not event.is_set() and time.perf_counter() - self._policy_feedback_s >= WATCHDOG_TIMEOUT_S:
                    self.stop_policy()
                    self._policy_phase = "TIMEOUT"
                    return

    def _policy_loop(self, event: threading.Event, tick: threading.Event) -> None:
        while not event.is_set():
            if not tick.wait(timeout=WATCHDOG_TIMEOUT_S):
                with self._lock:
                    if not event.is_set():
                        self.stop_policy()
                        self._policy_phase = "TIMEOUT"
                return
            tick.clear()
            self._policy_step(event)

    def _policy_step(self, event: threading.Event) -> None:
        feedback_s = self._policy_feedback_s
        tick = time.perf_counter()
        try:
            with self._lock:
                if event.is_set():
                    return
                if not self._policy_permitted():
                    self.stop_policy()
                    return
                self._update_pbvs_grasp()
                if self._policy_held and not self._pbvs_grasped:
                    error_m = math.dist(self._pbvs_object_xyz_m, self._pbvs_place_xyz_m)
                    self.stop_policy()
                    self._policy_phase = "DONE" if error_m <= 0.045 else "MISSED"
                    return
                if tick - self._policy_started_s > 20:
                    self.stop_policy()
                    self._policy_phase = "TIMEOUT"
                    return
                self._policy_held = self._pbvs_grasped
                policy = self._policy
                obs = {"observation.state": [j.q_actual for j in self.joints],
                       "observation.tcp_xyz_m": self._tcp_xyz,
                       "observation.object_xyz_m": self._pbvs_object_xyz_m.copy(),
                       "observation.place_xyz_m": self._pbvs_place_xyz_m.copy(),
                       "observation.grasped": self._policy_held,
                       "observation.tau_ext_nm": [j.tau_ext_nm for j in self.joints[:6]],
                       "observation.f_ext_n": self._gmo_f_ext_n.tolist()}
            action, phase = policy.predict(obs)
            if len(action) != 7 or not all(map(math.isfinite, action)):
                raise ValueError("策略动作无效")
            with self._lock:
                if event.is_set() or not self._policy_permitted():
                    return
                if feedback_s != self._policy_feedback_s:
                    return  # Worker result superseded by a newer observation.
                if time.perf_counter() - feedback_s >= WATCHDOG_TIMEOUT_S:
                    self.stop_policy()
                    self._policy_phase = "TIMEOUT"
                    return
                self._policy_count += 1
                self._policy_inference_us.append(policy.last_inference_us)
                if self._policy_prev_s is not None:
                    self._policy_jitter_us.append(abs(tick - self._policy_prev_s - 0.01) * 1e6)
                else:
                    self._policy_first_s = tick
                self._policy_prev_s = tick
                self._policy_phase = phase
                for j, value in zip(self.joints, action):
                    lo, hi = self.safety.soft_limits(j.spec)
                    j.q_des = max(lo, min(hi, value))
                self._policy_pending_s = feedback_s
                self._policy_wake_us.append((tick - feedback_s) * 1e6)
                self._policy_feedback_to_command_us.append((time.perf_counter() - feedback_s) * 1e6)
        except Exception as exc:
            with self._lock:
                if not event.is_set():
                    self.stop_policy()
                    self._policy_phase = "ERROR"
                    self.logger.log_event("ERROR", "policy_failed", {"reason": str(exc)})

    def _cancel_policy(self) -> None:
        """Cancel under the controller lock without computing diagnostic percentiles."""
        if self._policy_active:
            self._policy_stop_ev.set()
            self._policy_tick.set()
            self._policy_active = False
            self._policy_pending_s = None
            if self.mode == ControlMode.MIT_JOINT and self._active_motion is None:
                self._bumpless_sync()
            self._policy_phase = "IDLE"
            self._policy_thread = None

    def stop_policy(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_policy()
            return self.get_policy_status()

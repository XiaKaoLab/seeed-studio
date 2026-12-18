# Virtual motor dynamics under the motor lock.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Physics-coupled Virtual RobStride CAN Bus for B601-RS.

Every command passes through real 29-bit CAN 2.0B frame encoding & decoding.
The 7 virtual actuators (J1-J3 RS-06, J4-J7 RS-00) implement:
  - Authentic RobStride state machine (RESET / RUN / Fault)
  - MIT impedance control law: tau = Kp*(q_des - q) + Kd*(dq_des - dq) + tau_ff
  - Real URDF gravity torque loading & joint limit hard stops
  - Per-motor parameter table (0x2005, 0x7005..0x7029) & thermal/bus-voltage model
  - Safe fault injection for practicing fault-frame decoding
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import struct
import threading
import time
from typing import Any

from ..config import (
    ARM_JOINTS, B601_RS_JOINTS, DEFAULT_HOST_ID, GRIPPER_MOTOR_MAX_RAD, JointSpec, PRESET_POSES,
    GRIPPER_FINGER_MAX_M,
    SIM_MAX_PENETRATION_RAD, SIM_STOP_DAMPING_NM_S_RAD, SIM_STOP_STIFFNESS_NM_RAD,
)
from ..protocol.robstride import (
    CanFrame,
    CommunicationType,
    CAN_TIMEOUT_TICKS_PER_MS,
    FaultFlags,
    MODEL_LIMITS,
    MotorMode,
    PARAMETER_BY_ID,
    RunMode,
    _pack_param_value,
    _unpack_param_value,
    decode_mit_payload,
    encode_status_frame,
    pack_ext_id,
    unpack_ext_id,
)
from .base import CanTransport


def _stop_velocity_rad_s(
    depth_rad: float, speed_rad_s: float, inertia: float, h_s: float,
) -> float:
    """Implicit unilateral stop. Positive speed points into the stop.

    For predicted contact, solve I*(v - v_free) = -h*k*x_next
    - d*max(0, x_next - max(0, x)), where x_next = x + h*v.
    A crossing from free space damps only the newly compressed distance.
    """
    spring = h_s * SIM_STOP_STIFFNESS_NM_RAD
    numerator = inertia * speed_rad_s - spring * depth_rad
    denominator = inertia + h_s * spring
    if depth_rad < 0.0 or numerator > 0.0:
        numerator -= SIM_STOP_DAMPING_NM_S_RAD * min(0.0, depth_rad)
        denominator += h_s * SIM_STOP_DAMPING_NM_S_RAD
    return numerator / denominator


@dataclass
class VirtualMotor:
    spec: JointSpec
    device_id: int
    model: str
    uuid: bytes
    mode: MotorMode = MotorMode.RESET
    run_mode: RunMode = RunMode.MIT
    position: float = 0.0         # rad (motor/joint angle)
    velocity: float = 0.0         # rad/s
    torque: float = 0.0           # Nm (actual electromagnetic torque)
    temperature: float = 29.0     # C
    vbus: float = 48.1            # V
    mech_offset: float = 0.0      # rad
    faults: FaultFlags = field(default_factory=FaultFlags)

    # Latched MIT targets
    target_pos: float = 0.0
    target_vel: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    tau_ff: float = 0.0

    # External virtual disturbance torque (e.g. user "pushing" arm in gravity-comp demo)
    external_torque: float = 0.0
    pad_torque_nm: float = 0.0
    nudge_nm: float = 0.0
    nudge_until_s: float = 0.0

    # Parameter table mirror
    params: dict[int, int | float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.params = {
            0x2005: 0.0,
            0x3016: self.position,
            0x3017: self.velocity,
            0x302C: self.torque,
            0x7005: int(self.run_mode),
            0x7006: 0.0,
            0x700A: 0.0,
            0x700B: self.spec.max_effort,
            0x7010: 0.125,
            0x7011: 0.0158,
            0x7014: 0.1,
            0x7016: self.position,
            0x7017: self.spec.max_velocity,
            0x7018: 23.0 if self.model == "rs-06" else 12.0,
            0x7019: self.position,
            0x701A: 0.0,
            0x701B: self.velocity,
            0x701C: self.vbus,
            0x701E: 30.0,
            0x701F: 2.0,
            0x7020: 0.02,
            0x7021: 0.1,
            0x7022: 20.0,
            0x7024: 10.0,
            0x7025: 15.0,
            0x7026: 10,
            0x7028: 500 * CAN_TIMEOUT_TICKS_PER_MS,
            0x7029: 1,
        }

    def sync_read_params(self) -> None:
        kt = 2.2 if self.model == "rs-06" else 0.95
        iq = self.torque / kt
        self.params[0x2005] = self.mech_offset
        self.params[0x3016] = self.position
        self.params[0x3017] = self.velocity
        self.params[0x302C] = self.torque
        self.params[0x7005] = int(self.run_mode)
        self.params[0x7019] = self.position
        self.params[0x701A] = iq
        self.params[0x701B] = self.velocity
        self.params[0x701C] = self.vbus

    def build_status_frame(self, host_id: int = DEFAULT_HOST_ID) -> CanFrame:
        return encode_status_frame(
            host_id=host_id,
            device_id=self.device_id,
            model=self.model,
            position=self.position,
            velocity=self.velocity,
            torque=self.torque,
            temperature=self.temperature,
            mode=self.mode,
            faults=self.faults,
        )


class VirtualRobstrideBus(CanTransport):
    """In-memory 1 Mbps virtual CAN bus hosting 7 RobStride B601-RS motors."""

    def __init__(self, initial_pose: list[float] | None = None) -> None:
        model_by_id = {j.can_id: j.motor_model for j in B601_RS_JOINTS}
        super().__init__(model_by_id=model_by_id, history_size=500)
        self._connected = False
        self._rx_queue: deque[CanFrame] = deque(maxlen=512)
        self._motor_lock = threading.Lock()
        self.host_id = DEFAULT_HOST_ID
        self.gravity_enabled = True
        self.multibody: Any | None = None

        pose = initial_pose if initial_pose is not None else list(PRESET_POSES["home"]["joints"])
        self.motors: dict[int, VirtualMotor] = {}
        for j in B601_RS_JOINTS:
            q0 = pose[j.index]
            if j.is_gripper:
                q0 = q0 * GRIPPER_MOTOR_MAX_RAD
            uuid = bytes([0xB6, 0x01, 0x52, 0x53, 0x00, 0x00, 0x00, j.can_id])
            m = VirtualMotor(
                spec=j,
                device_id=j.can_id,
                model=j.motor_model,
                uuid=uuid,
                position=q0,
                target_pos=q0,
                kp=j.default_kp,
                kd=j.default_kd,
                temperature=28.5 + j.index * 0.4,
            )
            self.motors[j.can_id] = m

    @property
    def backend_name(self) -> str:
        return "virtual-can0 (B601-RS 物理仿真总线)"

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_virtual(self) -> bool:
        return True

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        with self._motor_lock:
            for m in self.motors.values():
                m.mode = MotorMode.RESET
                m.torque = 0.0
        self._connected = False

    def send(self, frame: CanFrame, periodic: bool = False) -> None:
        if not self._connected:
            raise RuntimeError("VirtualRobstrideBus is not connected")

        frame.direction = "TX"
        frame.timestamp = time.time()
        self.record_frame(frame, periodic=periodic)

        comm_type, extra_data, device_id = unpack_ext_id(frame.arbitration_id)

        with self._motor_lock:
            motor = self.motors.get(device_id)
            if motor is None:
                return

            reply: CanFrame | None = None

            if comm_type == CommunicationType.OPERATION_CONTROL:
                # Routing already unpacked the command type, torque and motor ID.
                (motor.target_pos, motor.target_vel, motor.kp, motor.kd,
                 motor.tau_ff) = decode_mit_payload(frame.data, extra_data, motor.model)
                reply = motor.build_status_frame(self.host_id)
            elif comm_type == CommunicationType.GET_DEVICE_ID:
                self.host_id = extra_data & 0xFF
                ext_id = pack_ext_id(CommunicationType.GET_DEVICE_ID, device_id, 0xFE)
                reply = CanFrame(arbitration_id=ext_id, data=motor.uuid, direction="RX")

            elif comm_type == CommunicationType.ENABLE:
                self.host_id = extra_data & 0xFF
                if not motor.faults.has_fault:
                    motor.mode = MotorMode.RUN
                reply = motor.build_status_frame(self.host_id)

            elif comm_type == CommunicationType.DISABLE:
                self.host_id = extra_data & 0xFF
                if frame.data and frame.data[0] == 1:
                    motor.faults = FaultFlags()
                motor.mode = MotorMode.RESET
                motor.torque = 0.0
                motor.kp = 0.0
                motor.kd = 0.0
                motor.tau_ff = 0.0
                reply = motor.build_status_frame(self.host_id)

            elif comm_type == CommunicationType.SET_ZERO_POSITION:
                self.host_id = extra_data & 0xFF
                motor.mech_offset += motor.position
                motor.position = 0.0
                motor.target_pos = 0.0
                motor.velocity = 0.0
                motor.sync_read_params()
                reply = motor.build_status_frame(self.host_id)

            elif comm_type == CommunicationType.READ_PARAMETER:
                self.host_id = extra_data & 0xFF
                param_id, _ = struct.unpack("<HH", frame.data[:4])
                motor.sync_read_params()
                spec = PARAMETER_BY_ID.get(param_id)
                val = motor.params.get(param_id, 0.0)
                if spec is not None:
                    payload = struct.pack("<HH", param_id, 0) + _pack_param_value(spec.fmt, val)
                else:
                    payload = struct.pack("<HHI", param_id, 0, 0)
                ext_id = pack_ext_id(CommunicationType.READ_PARAMETER, device_id, self.host_id)
                reply = CanFrame(arbitration_id=ext_id, data=payload, direction="RX")

            elif comm_type == CommunicationType.WRITE_PARAMETER:
                self.host_id = extra_data & 0xFF
                param_id, _ = struct.unpack("<HH", frame.data[:4])
                spec = PARAMETER_BY_ID.get(param_id)
                if spec is not None and spec.writable:
                    val = _unpack_param_value(spec.fmt, frame.data[4:8])
                    motor.params[param_id] = val
                    if param_id == 0x7005 and int(val) in (0, 1, 2, 3, 5):
                        motor.run_mode = RunMode(int(val))
                reply = motor.build_status_frame(self.host_id)

            if reply is not None:
                reply.timestamp = time.time()
                self._rx_queue.append(reply)
                self.record_frame(reply, periodic=periodic)

    def recv(self, timeout: float = 0.05) -> CanFrame | None:
        with self._motor_lock:
            if self._rx_queue:
                return self._rx_queue.popleft()
        return None

    @staticmethod
    def _external_nm(m: VirtualMotor, now_s: float) -> float:
        if not m.nudge_nm:
            return m.external_torque
        if now_s >= m.nudge_until_s:
            m.nudge_nm = 0.0
            return m.external_torque
        return max(-15.0, min(15.0, m.external_torque + m.nudge_nm))

    def _step_arm(self, dt_s: float, now_s: float) -> None:
        """Integrate six coupled axes before publishing any of the new state."""
        motors = [self.motors[j.can_id] for j in ARM_JOINTS]
        commands = []
        for m in motors:
            j = m.spec
            limit = min(float(m.params.get(0x700B, j.max_effort)), MODEL_LIMITS[m.model].torque)
            kp, kd, pos, vel, ff = m.kp, m.kd, m.target_pos, m.target_vel, m.tau_ff
            if m.mode != MotorMode.RUN or m.faults.has_fault:
                kp = kd = pos = vel = ff = limit = 0.0
            elif m.run_mode == RunMode.VELOCITY:
                kp, kd, vel, ff = 0.0, 2.0, float(m.params.get(0x700A, 0.0)), 0.0
            elif m.run_mode == RunMode.CURRENT:
                kp = kd = 0.0
                ff = float(m.params.get(0x7006, 0.0)) * (2.2 if m.model == "rs-06" else 0.95)
            elif m.run_mode != RunMode.MIT:
                kp, kd = j.default_kp, j.default_kd
                pos, vel, ff = float(m.params.get(0x7016, m.target_pos)), 0.0, 0.0
            commands.append((kp, kd, pos, vel, ff, limit, self._external_nm(m, now_s) + m.pad_torque_nm))

        grip = self.motors[B601_RS_JOINTS[6].can_id].position / GRIPPER_MOTOR_MAX_RAD
        travel = max(0.0, min(1.0, grip)) * GRIPPER_FINGER_MAX_M
        positions, speeds, torques = self.multibody.step(
            [m.position for m in motors], [m.velocity for m in motors],
            travel, 9.81 if self.gravity_enabled else 0.0, commands, min(dt_s, 0.04),
        )
        for i, m in enumerate(motors):
            m.position, m.velocity, m.torque = positions[i], speeds[i], torques[i]

    def step_physics(
        self, dt: float, gravity_torques_6: list[float], pad_tau_nm: list[float] | None = None,
    ) -> None:
        """Advance virtual motor mechanics under MIT impedance law + URDF gravity."""
        if dt <= 0.0:
            return
        substeps = 5
        h = min(dt, 0.04) / substeps

        with self._motor_lock:
            now_s = time.perf_counter()
            for j in ARM_JOINTS:
                self.motors[j.can_id].pad_torque_nm = pad_tau_nm[j.index] if pad_tau_nm else 0.0
            coupled = self.multibody is not None
            if coupled:
                self._step_arm(dt, now_s)
            for j in (B601_RS_JOINTS[6:] if coupled else B601_RS_JOINTS):
                idx = j.index
                m = self.motors[j.can_id]
                g_tau = gravity_torques_6[idx] if (self.gravity_enabled and idx < 6) else 0.0
                lim = MODEL_LIMITS[m.model]
                tau_limit = min(float(m.params.get(0x700B, j.max_effort)), lim.torque)

                q_min = 0.0 if j.is_gripper else j.lower
                q_max = GRIPPER_MOTOR_MAX_RAD if j.is_gripper else j.upper

                running = m.mode == MotorMode.RUN and not m.faults.has_fault
                mit = m.run_mode == RunMode.MIT
                # Hold inputs constant under the motor lock, publish once after five substeps.
                q, v = m.position, m.velocity
                kp, kd, feedforward = m.kp, m.kd, m.tau_ff
                target_q, target_v = m.target_pos, m.target_vel
                damping, inertia = j.viscous_damping, j.rotor_inertia
                speed_limit = lim.velocity
                external_nm = self._external_nm(m, now_s) + m.pad_torque_nm
                for _ in range(substeps):
                    if running:
                        if mit:
                            tau_cmd = (
                                kp * (target_q - q)
                                + kd * (target_v - v)
                                + feedforward
                            )
                        elif m.run_mode == RunMode.VELOCITY:
                            v_ref = float(m.params.get(0x700A, 0.0))
                            tau_cmd = 2.0 * (v_ref - v)
                        elif m.run_mode == RunMode.CURRENT:
                            iq_ref = float(m.params.get(0x7006, 0.0))
                            kt = 2.2 if m.model == "rs-06" else 0.95
                            tau_cmd = iq_ref * kt
                        else:
                            loc_ref = float(m.params.get(0x7016, target_q))
                            tau_cmd = j.default_kp * (loc_ref - q) - j.default_kd * v
                        tau_motor = tau_cmd
                        if not -tau_limit <= tau_cmd <= tau_limit:
                            tau_motor = max(-tau_limit, min(tau_limit, tau_cmd))
                    else:
                        tau_motor = 0.0

                    # Subtle Coulomb + viscous gearbox friction
                    coulomb = 0.08 * math.tanh(v * 12.0)
                    tau_fric = damping * v + coulomb

                    tau_net = tau_motor - g_tau - tau_fric + external_nm
                    acc = tau_net / inertia

                    v += acc * h
                    # Test the free endpoint so the first crossing is resolved in this substep.
                    free_q = q + v * h
                    if q_min <= free_q <= q_max and -speed_limit <= v <= speed_limit:
                        q = free_q
                        continue
                    if free_q > q_max:
                        v = _stop_velocity_rad_s(q - q_max, v, inertia, h)
                    elif free_q < q_min:
                        v = -_stop_velocity_rad_s(q_min - q, -v, inertia, h)
                    v = max(-speed_limit, min(speed_limit, v))
                    q += v * h

                    # Hard clamp safety against numerical overshoot
                    if q < q_min - SIM_MAX_PENETRATION_RAD:
                        q = q_min - SIM_MAX_PENETRATION_RAD
                        if v < 0:
                            v = 0.0
                    elif q > q_max + SIM_MAX_PENETRATION_RAD:
                        q = q_max + SIM_MAX_PENETRATION_RAD
                        if v > 0:
                            v = 0.0

                m.position, m.velocity, m.torque = q, v, tau_motor

            total_abs_torque = 0.0
            for m in self.motors.values():
                # Thermal model & bus voltage droop
                total_abs_torque += abs(m.torque)
                heat_in = 0.008 * (m.torque * m.torque) * dt
                cool_out = 0.04 * (m.temperature - 28.5) * dt
                m.temperature = max(25.0, min(105.0, m.temperature + heat_in - cool_out))
                if m.temperature > 85.0:
                    m.faults.overtemperature = True
                    m.mode = MotorMode.RESET

            vbus_now = max(42.0, 48.1 - 0.015 * total_abs_torque)
            for m in self.motors.values():
                m.vbus = vbus_now
                m.sync_read_params()

    def inject_fault(self, device_id: int, fault_name: str) -> dict[str, Any]:
        with self._motor_lock:
            m = self.motors.get(device_id)
            if m is None:
                raise KeyError(f"Unknown CAN device_id {device_id}")
            if not hasattr(m.faults, fault_name):
                raise ValueError(f"Unknown fault '{fault_name}'")
            setattr(m.faults, fault_name, True)
            m.mode = MotorMode.RESET
            m.torque = 0.0
            # Also emit an authentic FAULT_REPORT (type 21) frame onto the bus log
            fault_word = 0
            warn_word = 0
            if fault_name == "overtemperature":
                fault_word |= 1 << 0
                warn_word |= 1 << 0
            elif fault_name == "undervoltage":
                fault_word |= 1 << 2
            elif fault_name == "uncalibrated":
                fault_word |= 1 << 7
            elif fault_name == "stall":
                warn_word |= 1 << 14
            elif fault_name == "overcurrent":
                fault_word |= 1 << 1
            elif fault_name == "magnetic_encoder":
                fault_word |= 1 << 7
            ext_id = pack_ext_id(CommunicationType.FAULT_REPORT, device_id, self.host_id)
            fault_frame = CanFrame(
                arbitration_id=ext_id,
                data=struct.pack("<II", fault_word, warn_word),
                direction="RX",
            )
            self.record_frame(fault_frame, periodic=False)
            return {"device_id": device_id, "faults": m.faults.active_names()}

    def nudge(self, device_id: int, torque_nm: float, duration_s: float) -> None:
        """Replace the timed nudge without disturbing the ongoing TCP wrench."""
        with self._motor_lock:
            motor = self.motors[device_id]
            motor.nudge_nm = max(-15.0, min(15.0, float(torque_nm)))
            motor.nudge_until_s = time.perf_counter() + max(0.05, min(2.0, duration_s))

    def set_external_torque(self, device_id: int, torque_nm: float) -> None:
        with self._motor_lock:
            m = self.motors.get(device_id)
            if m is not None:
                m.external_torque = max(-15.0, min(15.0, float(torque_nm)))

    def snapshot_positions(self) -> list[float]:
        with self._motor_lock:
            return [self.motors[j.can_id].position for j in B601_RS_JOINTS]

    def reset_pose(self, joints_7: list[float]) -> None:
        with self._motor_lock:
            for j in B601_RS_JOINTS:
                m = self.motors[j.can_id]
                val = joints_7[j.index]
                if j.is_gripper:
                    val *= GRIPPER_MOTOR_MAX_RAD
                m.nudge_nm = 0.0
                m.position = val
                m.target_pos = val
                m.velocity = 0.0
                m.torque = 0.0
                m.sync_read_params()

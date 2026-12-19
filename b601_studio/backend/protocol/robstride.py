# RobStride CAN frame encoding and status decoding.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Pure-Python RobStride CAN 2.0B 29-bit Extended Frame Protocol.

Bit-compatible with the official RobStride private protocol & Robstride-Dynamics SDK:

29-bit Extended Arbitration ID Layout:
    bits [28..24] (5 bits)  : CommunicationType (0..31)
    bits [23..8]  (16 bits) : Extra Data (Data Area 2: host_id / torque_u16 / fault+status+motor_id)
    bits [7..0]   (8 bits)  : Target Device ID (or Host ID in reply frames)

Data Payload (8 bytes):
    - MIT Operation Control (Type 1): Big-Endian >HHHH [pos_u16, vel_u16, kp_u16, kd_u16]
      while feedforward torque_u16 is packed in bits [23..8] of the 29-bit CAN ID.
    - Motor Feedback Status (Type 2): Big-Endian >HHHH [pos_u16, vel_u16, torque_u16, temp_u16 (0.1 C)]
      while mode, fault flags, and motor_id live in bits [23..8] of the 29-bit CAN ID.
    - Parameter Read/Write (Type 17/18): Little-Endian <HH param_id + 4-byte value.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
import struct
import time
from typing import Any


# RS-00/06 0x7028 is uint32 ticks at 20 kHz. Zero disables the timeout.
CAN_TIMEOUT_TICKS_PER_MS = 20


class CommunicationType(IntEnum):
    GET_DEVICE_ID = 0
    OPERATION_CONTROL = 1
    OPERATION_STATUS = 2
    ENABLE = 3
    DISABLE = 4
    SET_ZERO_POSITION = 6
    SET_DEVICE_ID = 7
    READ_PARAMETER = 17
    WRITE_PARAMETER = 18
    FAULT_REPORT = 21
    SAVE_PARAMETERS = 22
    SET_BAUDRATE = 23
    ACTIVE_REPORT = 24
    SET_PROTOCOL = 25


COMM_TYPE_LABELS: dict[int, str] = {
    0: "GET_DEVICE_ID (获取设备ID)",
    1: "OPERATION_CONTROL (MIT运控指令)",
    2: "OPERATION_STATUS (电机状态反馈)",
    3: "ENABLE (电机使能)",
    4: "DISABLE (电机失能/停止)",
    6: "SET_ZERO_POSITION (设置机械零位)",
    7: "SET_DEVICE_ID (修改CAN ID)",
    17: "READ_PARAMETER (读取单个参数)",
    18: "WRITE_PARAMETER (写入单个参数)",
    21: "FAULT_REPORT (故障反馈帧)",
    22: "SAVE_PARAMETERS (参数掉电保存)",
    23: "SET_BAUDRATE (设置波特率)",
    24: "ACTIVE_REPORT (主动上报开关)",
    25: "SET_PROTOCOL (协议切换)",
}


class RunMode(IntEnum):
    MIT = 0
    POSITION_PP = 1
    VELOCITY = 2
    CURRENT = 3
    POSITION_CSP = 5


class MotorMode(IntEnum):
    RESET = 0      # Reset / Disabled
    CALI = 1       # Calibration
    RUN = 2        # Enabled / Running


@dataclass(frozen=True)
class ModelLimits:
    model: str
    position: float  # +/- rad
    velocity: float  # +/- rad/s
    torque: float    # +/- Nm
    kp: float        # 0..kp Nm/rad
    kd: float        # 0..kd Nm/(rad/s)


MODEL_LIMITS: dict[str, ModelLimits] = {
    "rs-00": ModelLimits("rs-00", 4.0 * math.pi, 50.0, 17.0, 500.0, 5.0),
    "rs-01": ModelLimits("rs-01", 4.0 * math.pi, 44.0, 17.0, 500.0, 5.0),
    "rs-02": ModelLimits("rs-02", 4.0 * math.pi, 44.0, 17.0, 500.0, 5.0),
    "rs-03": ModelLimits("rs-03", 4.0 * math.pi, 50.0, 60.0, 5000.0, 100.0),
    "rs-04": ModelLimits("rs-04", 4.0 * math.pi, 15.0, 120.0, 5000.0, 100.0),
    "rs-05": ModelLimits("rs-05", 4.0 * math.pi, 33.0, 17.0, 500.0, 5.0),
    "rs-06": ModelLimits("rs-06", 4.0 * math.pi, 20.0, 60.0, 5000.0, 100.0),
}


@dataclass(frozen=True)
class ParameterSpec:
    param_id: int
    fmt: str         # struct format char: B, b, H, h, I, i, f
    name: str
    unit: str
    description: str
    writable: bool = True


PARAMETER_TABLE: dict[str, ParameterSpec] = {
    "mechOffset": ParameterSpec(0x2005, "f", "mechOffset", "rad", "机械零点偏移", False),
    "mechPos_meas": ParameterSpec(0x3016, "f", "mechPos_meas", "rad", "实测机械位置", False),
    "mechVel_meas": ParameterSpec(0x3017, "f", "mechVel_meas", "rad/s", "实测机械速度", False),
    "torque_fdb": ParameterSpec(0x302C, "f", "torque_fdb", "Nm", "实测反馈力矩", False),
    "run_mode": ParameterSpec(0x7005, "b", "run_mode", "", "运行模式 (0:MIT 1:PP 2:Vel 3:Cur 5:CSP)", True),
    "iq_ref": ParameterSpec(0x7006, "f", "iq_ref", "A", "电流环 Iq 指令", True),
    "spd_ref": ParameterSpec(0x700A, "f", "spd_ref", "rad/s", "速度环目标转速", True),
    "limit_torque": ParameterSpec(0x700B, "f", "limit_torque", "Nm", "最大输出力矩限制", True),
    "cur_kp": ParameterSpec(0x7010, "f", "cur_kp", "", "电流环 Kp", True),
    "cur_ki": ParameterSpec(0x7011, "f", "cur_ki", "", "电流环 Ki", True),
    "cur_filter_gain": ParameterSpec(0x7014, "f", "cur_filter_gain", "", "电流滤波系数", True),
    "loc_ref": ParameterSpec(0x7016, "f", "loc_ref", "rad", "位置环目标角度", True),
    "limit_spd": ParameterSpec(0x7017, "f", "limit_spd", "rad/s", "位置模式最大速度", True),
    "limit_cur": ParameterSpec(0x7018, "f", "limit_cur", "A", "最大电流限制", True),
    "mechPos": ParameterSpec(0x7019, "f", "mechPos", "rad", "负载端计圈机械角度", False),
    "iqf": ParameterSpec(0x701A, "f", "iqf", "A", "滤波后 Iq 电流", False),
    "mechVel": ParameterSpec(0x701B, "f", "mechVel", "rad/s", "负载端转速", False),
    "VBUS": ParameterSpec(0x701C, "f", "VBUS", "V", "母线电压", False),
    "loc_kp": ParameterSpec(0x701E, "f", "loc_kp", "", "位置环 Kp", True),
    "spd_kp": ParameterSpec(0x701F, "f", "spd_kp", "", "速度环 Kp", True),
    "spd_ki": ParameterSpec(0x7020, "f", "spd_ki", "", "速度环 Ki", True),
    "spd_filter_gain": ParameterSpec(0x7021, "f", "spd_filter_gain", "", "速度滤波系数", True),
    "acc_rad": ParameterSpec(0x7022, "f", "acc_rad", "rad/s^2", "速度模式加速度", True),
    "vel_max": ParameterSpec(0x7024, "f", "vel_max", "rad/s", "PP模式最大速度", True),
    "acc_set": ParameterSpec(0x7025, "f", "acc_set", "rad/s^2", "PP模式加速度", True),
    "EPScan_time": ParameterSpec(0x7026, "H", "EPScan_time", "ms", "主动上报周期", True),
    "canTimeout": ParameterSpec(0x7028, "I", "canTimeout", "tick (50 us)", "CAN通信超时保护", True),
    "zero_sta": ParameterSpec(0x7029, "B", "zero_sta", "", "零位标志位", True),
}

PARAMETER_BY_ID: dict[int, ParameterSpec] = {spec.param_id: spec for spec in PARAMETER_TABLE.values()}


@dataclass
class CanFrame:
    arbitration_id: int
    data: bytes
    is_extended_id: bool = True
    timestamp: float = 0.0
    direction: str = "TX"  # "TX" or "RX"

    def __post_init__(self) -> None:
        if self.timestamp == 0.0:
            self.timestamp = time.time()
        if len(self.data) > 8:
            raise ValueError(f"CAN payload exceeds 8 bytes: {len(self.data)}")


@dataclass
class FaultFlags:
    uncalibrated: bool = False
    stall: bool = False
    magnetic_encoder: bool = False
    overtemperature: bool = False
    overcurrent: bool = False
    undervoltage: bool = False

    def to_bits(self) -> int:
        bits = 0
        if self.undervoltage:
            bits |= 1 << 0
        if self.overcurrent:
            bits |= 1 << 1
        if self.overtemperature:
            bits |= 1 << 2
        if self.magnetic_encoder:
            bits |= 1 << 3
        if self.stall:
            bits |= 1 << 4
        if self.uncalibrated:
            bits |= 1 << 5
        return bits

    @classmethod
    def from_extra_data(cls, extra_data: int) -> "FaultFlags":
        if not (extra_data & 0x3F00):
            return cls()
        return cls(
            undervoltage=bool((extra_data >> 8) & 0x01),
            overcurrent=bool((extra_data >> 9) & 0x01),
            overtemperature=bool((extra_data >> 10) & 0x01),
            magnetic_encoder=bool((extra_data >> 11) & 0x01),
            stall=bool((extra_data >> 12) & 0x01),
            uncalibrated=bool((extra_data >> 13) & 0x01),
        )

    def active_names(self) -> list[str]:
        names = []
        if self.undervoltage:
            names.append("undervoltage")
        if self.overcurrent:
            names.append("overcurrent")
        if self.overtemperature:
            names.append("overtemperature")
        if self.magnetic_encoder:
            names.append("magnetic_encoder")
        if self.stall:
            names.append("stall")
        if self.uncalibrated:
            names.append("uncalibrated")
        return names

    @property
    def has_fault(self) -> bool:
        return bool(self.to_bits())


@dataclass(slots=True)
class MitCommand:
    device_id: int
    position: float
    velocity: float
    kp: float
    kd: float
    torque: float


@dataclass(slots=True)
class MotorStatus:
    device_id: int
    host_id: int
    position: float     # rad
    velocity: float     # rad/s
    torque: float       # Nm
    temperature: float  # Celsius
    mode: MotorMode
    faults: FaultFlags


def _clip(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)


def _float_to_uint16_signed(val: float, max_abs: float) -> int:
    # The signed wire format maps +limit to 65534, not 65535.
    if val >= max_abs:
        return 0xFFFE
    if val <= -max_abs:
        return 0
    return int(((val / max_abs) + 1.0) * 0x7FFF)


def _uint16_to_float_signed(raw: int, max_abs: float) -> float:
    return (float(raw) / 0x7FFF - 1.0) * max_abs


def _float_to_uint16_unsigned(val: float, max_val: float) -> int:
    if val >= max_val:
        return 0xFFFF
    if val <= 0.0:
        return 0
    return int((val / max_val) * 0xFFFF)


def _uint16_to_float_unsigned(raw: int, max_val: float) -> float:
    return (float(raw) / 0xFFFF) * max_val


def pack_ext_id(comm_type: int, extra_data: int, device_id: int) -> int:
    if not (0 <= comm_type <= 0x1F):
        raise ValueError(f"comm_type out of 5-bit range: {comm_type}")
    if not (0 <= extra_data <= 0xFFFF):
        raise ValueError(f"extra_data out of 16-bit range: {extra_data}")
    if not (0 <= device_id <= 0xFF):
        raise ValueError(f"device_id out of 8-bit range: {device_id}")
    return ((comm_type & 0x1F) << 24) | ((extra_data & 0xFFFF) << 8) | (device_id & 0xFF)


def unpack_ext_id(ext_id: int) -> tuple[int, int, int]:
    comm_type = (ext_id >> 24) & 0x1F
    extra_data = (ext_id >> 8) & 0xFFFF
    low_id = ext_id & 0xFF
    return comm_type, extra_data, low_id


def encode_mit_frame(
    device_id: int,
    model: str,
    position: float,
    velocity: float = 0.0,
    kp: float = 0.0,
    kd: float = 0.0,
    torque: float = 0.0,
) -> CanFrame:
    lim = MODEL_LIMITS[model]
    pos_u16 = _float_to_uint16_signed(position, lim.position)
    vel_u16 = _float_to_uint16_signed(velocity, lim.velocity)
    kp_u16 = _float_to_uint16_unsigned(kp, lim.kp)
    kd_u16 = _float_to_uint16_unsigned(kd, lim.kd)
    torque_u16 = _float_to_uint16_signed(torque, lim.torque)

    ext_id = pack_ext_id(CommunicationType.OPERATION_CONTROL, torque_u16, device_id)
    data = struct.pack(">HHHH", pos_u16, vel_u16, kp_u16, kd_u16)
    return CanFrame(ext_id, data)


def decode_mit_frame(frame: CanFrame, model: str) -> MitCommand:
    comm_type, torque_u16, device_id = unpack_ext_id(frame.arbitration_id)
    if comm_type != CommunicationType.OPERATION_CONTROL:
        raise ValueError(f"Expected OPERATION_CONTROL (1), got {comm_type}")
    return MitCommand(device_id, *decode_mit_payload(frame.data, torque_u16, model))


def decode_mit_payload(
    data: bytes, torque_u16: int, model: str,
) -> tuple[float, float, float, float, float]:
    """Decode a validated OPERATION_CONTROL payload after routing the extended ID."""
    lim = MODEL_LIMITS[model]
    pos, vel, kp, kd = struct.unpack(">HHHH", data)
    return (
        _uint16_to_float_signed(pos, lim.position),
        _uint16_to_float_signed(vel, lim.velocity),
        _uint16_to_float_unsigned(kp, lim.kp),
        _uint16_to_float_unsigned(kd, lim.kd),
        _uint16_to_float_signed(torque_u16, lim.torque),
    )


def encode_status_frame(
    host_id: int,
    device_id: int,
    model: str,
    position: float,
    velocity: float,
    torque: float,
    temperature: float,
    mode: MotorMode = MotorMode.RUN,
    faults: FaultFlags | None = None,
) -> CanFrame:
    lim = MODEL_LIMITS[model]
    fault_bits = faults.to_bits() if faults else 0
    extra_data = ((int(mode) & 0x03) << 14) | ((fault_bits & 0x3F) << 8) | (device_id & 0xFF)
    ext_id = pack_ext_id(CommunicationType.OPERATION_STATUS, extra_data, host_id)

    pos_u16 = _float_to_uint16_signed(position, lim.position)
    vel_u16 = _float_to_uint16_signed(velocity, lim.velocity)
    trq_u16 = _float_to_uint16_signed(torque, lim.torque)
    temp_u16 = int(_clip(round(temperature * 10.0), 0, 0xFFFF))
    data = struct.pack(">HHHH", pos_u16, vel_u16, trq_u16, temp_u16)
    return CanFrame(ext_id, data, direction="RX")


_STATUS_MODES = (MotorMode.RESET, MotorMode.CALI, MotorMode.RUN)


def _status_mode(extra_data: int) -> MotorMode:
    index = (extra_data >> 14) & 3
    if index == 3:
        raise ValueError("Reserved motor mode 3 cannot confirm RESET")
    return _STATUS_MODES[index]


def decode_status_frame(frame: CanFrame, model: str) -> MotorStatus:
    comm_type, extra_data, host_id = unpack_ext_id(frame.arbitration_id)
    if (comm_type != CommunicationType.OPERATION_STATUS or frame.direction != "RX"
            or not frame.is_extended_id or len(frame.data) != 8
            or not 0 <= frame.arbitration_id < (1 << 29)):
        raise ValueError("Expected extended eight-byte OPERATION_STATUS (2) reply")
    lim = MODEL_LIMITS[model]
    mode = _status_mode(extra_data)
    faults = FaultFlags.from_extra_data(extra_data)
    device_id = extra_data & 0xFF
    pos_u16, vel_u16, trq_u16, temp_u16 = struct.unpack(">HHHH", frame.data)
    return MotorStatus(
        device_id, host_id,
        _uint16_to_float_signed(pos_u16, lim.position),
        _uint16_to_float_signed(vel_u16, lim.velocity),
        _uint16_to_float_signed(trq_u16, lim.torque),
        float(temp_u16) * 0.1, mode, faults,
    )


def decode_active_report(frame: CanFrame, model: str) -> MotorStatus:
    """Decode received Type 24 telemetry using the model manual's reporting ranges."""
    kind, extra, host = unpack_ext_id(frame.arbitration_id)
    if (kind != CommunicationType.ACTIVE_REPORT or frame.direction != "RX"
            or not frame.is_extended_id or len(frame.data) != 8
            or not 0 <= frame.arbitration_id < (1 << 29)):
        raise ValueError("Expected extended Type 24 feedback")
    # Type 24 reporting scales are independent of MIT command saturation.
    velocity, torque = {"rs-06": (50.0, 36.0), "rs-00": (33.0, 14.0)}[model]
    q, dq, tau, temp = struct.unpack(">HHHH", frame.data)
    return MotorStatus(
        extra & 255, host,
        (2 * q / 65535 - 1) * 4 * math.pi,
        (2 * dq / 65535 - 1) * velocity,
        (2 * tau / 65535 - 1) * torque,
        temp / 10, _status_mode(extra), FaultFlags.from_extra_data(extra),
    )


def encode_get_device_id_frame(host_id: int, device_id: int) -> CanFrame:
    ext_id = pack_ext_id(CommunicationType.GET_DEVICE_ID, host_id, device_id)
    return CanFrame(arbitration_id=ext_id, data=bytes(8), direction="TX")


def encode_enable_frame(host_id: int, device_id: int) -> CanFrame:
    ext_id = pack_ext_id(CommunicationType.ENABLE, host_id, device_id)
    return CanFrame(arbitration_id=ext_id, data=bytes(8), direction="TX")


def encode_disable_frame(host_id: int, device_id: int, clear_fault: bool = False) -> CanFrame:
    ext_id = pack_ext_id(CommunicationType.DISABLE, host_id, device_id)
    payload = bytes([1 if clear_fault else 0, 0, 0, 0, 0, 0, 0, 0])
    return CanFrame(arbitration_id=ext_id, data=payload, direction="TX")


def encode_set_zero_frame(host_id: int, device_id: int) -> CanFrame:
    ext_id = pack_ext_id(CommunicationType.SET_ZERO_POSITION, host_id, device_id)
    payload = bytes([1, 0, 0, 0, 0, 0, 0, 0])
    return CanFrame(arbitration_id=ext_id, data=payload, direction="TX")


def _pack_param_value(fmt: str, value: Any) -> bytes:
    if fmt == "B":
        return struct.pack("<BBH", int(value), 0, 0)
    if fmt == "b":
        return struct.pack("<bBH", int(value), 0, 0)
    if fmt == "H":
        return struct.pack("<HH", int(value), 0)
    if fmt == "h":
        return struct.pack("<hH", int(value), 0)
    if fmt == "I":
        return struct.pack("<I", int(value))
    if fmt == "i":
        return struct.pack("<i", int(value))
    if fmt == "f":
        return struct.pack("<f", float(value))
    raise ValueError(f"Unsupported format: {fmt}")


def _unpack_param_value(fmt: str, raw4: bytes) -> int | float:
    if fmt == "B":
        return struct.unpack("<BBH", raw4)[0]
    if fmt == "b":
        return struct.unpack("<bBH", raw4)[0]
    if fmt == "H":
        return struct.unpack("<HH", raw4)[0]
    if fmt == "h":
        return struct.unpack("<hH", raw4)[0]
    if fmt == "I":
        return struct.unpack("<I", raw4)[0]
    if fmt == "i":
        return struct.unpack("<i", raw4)[0]
    if fmt == "f":
        return struct.unpack("<f", raw4)[0]
    raise ValueError(f"Unsupported format: {fmt}")


def encode_read_param_frame(host_id: int, device_id: int, param: ParameterSpec) -> CanFrame:
    ext_id = pack_ext_id(CommunicationType.READ_PARAMETER, host_id, device_id)
    data = struct.pack("<HHI", param.param_id, 0, 0)
    return CanFrame(arbitration_id=ext_id, data=data, direction="TX")


def encode_write_param_frame(host_id: int, device_id: int, param: ParameterSpec, value: int | float) -> CanFrame:
    ext_id = pack_ext_id(CommunicationType.WRITE_PARAMETER, host_id, device_id)
    data = struct.pack("<HH", param.param_id, 0) + _pack_param_value(param.fmt, value)
    return CanFrame(arbitration_id=ext_id, data=data, direction="TX")


def decode_param_response(frame: CanFrame) -> tuple[int, str, int | float]:
    param_id, _ = struct.unpack("<HH", frame.data[:4])
    spec = PARAMETER_BY_ID.get(param_id)
    if spec is None:
        raw_val = struct.unpack("<I", frame.data[4:8])[0]
        return param_id, f"0x{param_id:04X}", raw_val
    val = _unpack_param_value(spec.fmt, frame.data[4:8])
    return param_id, spec.name, val


def decode_fault_frame(frame: CanFrame) -> dict[str, bool]:
    fault_val, warn_val = struct.unpack("<II", frame.data)
    return {
        "fault_overtemperature": bool((fault_val >> 0) & 1),
        "fault_gate_driver": bool((fault_val >> 1) & 1),
        "fault_undervoltage": bool((fault_val >> 2) & 1),
        "fault_overvoltage": bool((fault_val >> 3) & 1),
        "fault_uncalibrated": bool((fault_val >> 7) & 1),
        "fault_stall": bool((warn_val >> 14) & 1),
        "warning_overtemperature": bool((warn_val >> 0) & 1),
    }


def inspect_frame(frame: CanFrame, model_by_id: dict[int, str] | None = None) -> dict[str, Any]:
    """Decode any 29-bit RobStride CAN frame into a rich educational inspection record."""
    comm_type, extra_data, low_id = unpack_ext_id(frame.arbitration_id)
    comm_name = COMM_TYPE_LABELS.get(comm_type, f"UNKNOWN ({comm_type})")
    models = model_by_id or {}

    decoded: dict[str, Any] = {}
    summary = ""
    motor_id = low_id

    try:
        if comm_type == CommunicationType.OPERATION_CONTROL:
            motor_id = low_id
            model = models.get(motor_id, "rs-06")
            cmd = decode_mit_frame(frame, model)
            decoded = {
                "motor_id": motor_id,
                "model": model,
                "q_des_rad": round(cmd.position, 4),
                "dq_des_rad_s": round(cmd.velocity, 3),
                "kp": round(cmd.kp, 2),
                "kd": round(cmd.kd, 2),
                "tau_ff_nm": round(cmd.torque, 3),
            }
            summary = (
                f"ID{motor_id} MIT → q={cmd.position:+.3f} rad, "
                f"Kp={cmd.kp:.1f}, Kd={cmd.kd:.2f}, τff={cmd.torque:+.2f} Nm"
            )
        elif comm_type == CommunicationType.OPERATION_STATUS or (
            comm_type == CommunicationType.ACTIVE_REPORT and frame.direction == "RX"
        ):
            motor_id = extra_data & 0xFF
            if comm_type == CommunicationType.ACTIVE_REPORT:
                model = models.get(motor_id, "rs-00" if 4 <= motor_id <= 7 else "rs-06")
                st = decode_active_report(frame, model)
            else:
                st = decode_status_frame(frame, models.get(motor_id, "rs-06"))
            decoded = {
                "motor_id": st.device_id,
                "mode": st.mode.name,
                "q_rad": round(st.position, 4),
                "dq_rad_s": round(st.velocity, 3),
                "tau_nm": round(st.torque, 3),
                "temp_c": round(st.temperature, 1),
                "faults": st.faults.active_names(),
            }
            summary = (
                f"ID{st.device_id} [{st.mode.name}] ← q={st.position:+.3f} rad, "
                f"dq={st.velocity:+.2f}, τ={st.torque:+.2f} Nm, {st.temperature:.1f}°C"
            )
        elif comm_type == CommunicationType.ENABLE:
            summary = f"ID{low_id} 使能电机 (Host 0x{extra_data:02X})"
            decoded = {"motor_id": low_id, "host_id": f"0x{extra_data:02X}"}
        elif comm_type == CommunicationType.DISABLE:
            clear_f = bool(frame.data[0]) if frame.data else False
            summary = f"ID{low_id} 失能电机" + (" + 清除故障" if clear_f else "")
            decoded = {"motor_id": low_id, "clear_fault": clear_f}
        elif comm_type == CommunicationType.SET_ZERO_POSITION:
            summary = f"ID{low_id} 设定当前位置为机械零点"
            decoded = {"motor_id": low_id}
        elif comm_type == CommunicationType.GET_DEVICE_ID:
            if frame.direction == "TX":
                summary = f"Ping ID{low_id} 请求设备 MCU UUID"
                decoded = {"motor_id": low_id}
            else:
                motor_id = extra_data & 0xFF
                uuid_hex = frame.data.hex().upper()
                summary = f"ID{motor_id} 在线响应 UUID={uuid_hex}"
                decoded = {"motor_id": motor_id, "uuid": uuid_hex}
        elif comm_type in (CommunicationType.READ_PARAMETER, CommunicationType.WRITE_PARAMETER):
            param_id, pname, pval = decode_param_response(frame)
            if frame.direction == "TX" and comm_type == CommunicationType.READ_PARAMETER:
                summary = f"ID{low_id} 读参数 {pname} (0x{param_id:04X})"
                decoded = {"motor_id": low_id, "param_id": f"0x{param_id:04X}", "param": pname}
            elif comm_type == CommunicationType.WRITE_PARAMETER:
                summary = f"ID{low_id} 写参数 {pname} (0x{param_id:04X}) = {pval}"
                decoded = {"motor_id": low_id, "param_id": f"0x{param_id:04X}", "param": pname, "value": pval}
            else:
                motor_id = extra_data & 0xFF
                summary = f"ID{motor_id} 参数返回 {pname} = {round(pval, 4) if isinstance(pval, float) else pval}"
                decoded = {"motor_id": motor_id, "param_id": f"0x{param_id:04X}", "param": pname, "value": pval}
        elif comm_type == CommunicationType.FAULT_REPORT:
            motor_id = extra_data & 0xFF
            faults = decode_fault_frame(frame)
            active = [k for k, v in faults.items() if v]
            summary = f"ID{motor_id} 故障帧: {', '.join(active) or 'none'}"
            decoded = {"motor_id": motor_id, "faults": active}
        else:
            summary = f"Type {comm_type} extra=0x{extra_data:04X} id={low_id}"
    except Exception as exc:
        summary = f"Decode error: {exc}"

    return {
        "ts": round(frame.timestamp, 4),
        "dir": frame.direction,
        "ext_id": f"0x{frame.arbitration_id:08X}",
        "comm_type": comm_type,
        "comm_name": comm_name,
        "extra_hex": f"0x{extra_data:04X}",
        "low_id": low_id,
        "motor_id": motor_id,
        "data_hex": " ".join(f"{b:02X}" for b in frame.data),
        "summary": summary,
        "decoded": decoded,
    }

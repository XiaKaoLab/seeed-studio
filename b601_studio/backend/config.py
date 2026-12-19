# Shared B601 hardware specifications and simulation defaults.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
"""Hardware specification and defaults for Seeed Studio reBot Arm B601-RS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
STUDIO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = STUDIO_ROOT / "logs"
OFFICIAL_RS_DIR = WORKSPACE_ROOT / "official_ref" / "reBot-DevArm" / "Rebot_Arm_description" / "RS"
URDF_PATH = OFFICIAL_RS_DIR / "urdf" / "ReBot_Arm_RS.urdf"
MESHES_DIR = OFFICIAL_RS_DIR / "meshes"


@dataclass(frozen=True)
class JointSpec:
    index: int          # 0..6
    name: str           # joint1..joint6, gripper
    label: str          # Human-friendly joint name
    can_id: int         # CAN device ID 1..7
    motor_model: str    # "rs-06" or "rs-00"
    lower: float        # rad (or 0..1 normalized for gripper)
    upper: float        # rad (or 0..1 normalized for gripper)
    max_effort: float   # Nm
    max_velocity: float # rad/s
    default_kp: float   # MIT stiffness
    default_kd: float   # MIT damping
    rotor_inertia: float # Simulated effective link+reflected inertia (kg*m^2)
    viscous_damping: float # Simulated mechanical damping (Nm*s/rad)
    is_gripper: bool = False


# Authentic B601-RS joint & motor layout matching ReBot_Arm_RS.urdf and Seeed B601-RS docs
B601_RS_JOINTS: tuple[JointSpec, ...] = (
    JointSpec(
        index=0, name="joint1", label="J1 底座回转", can_id=1, motor_model="rs-06",
        lower=-2.80, upper=2.80, max_effort=36.0, max_velocity=50.0,
        default_kp=45.0, default_kd=3.0, rotor_inertia=0.18, viscous_damping=0.45,
    ),
    JointSpec(
        index=1, name="joint2", label="J2 肩部俯仰", can_id=2, motor_model="rs-06",
        lower=0.00, upper=3.14, max_effort=36.0, max_velocity=50.0,
        default_kp=65.0, default_kd=4.5, rotor_inertia=0.28, viscous_damping=0.60,
    ),
    JointSpec(
        index=2, name="joint3", label="J3 肘部屈伸", can_id=3, motor_model="rs-06",
        lower=0.00, upper=3.14, max_effort=36.0, max_velocity=50.0,
        default_kp=55.0, default_kd=3.5, rotor_inertia=0.16, viscous_damping=0.40,
    ),
    JointSpec(
        index=3, name="joint4", label="J4 腕部俯仰", can_id=4, motor_model="rs-00",
        lower=-1.57, upper=1.57, max_effort=14.0, max_velocity=40.0,
        default_kp=24.0, default_kd=1.4, rotor_inertia=0.06, viscous_damping=0.18,
    ),
    JointSpec(
        index=4, name="joint5", label="J5 腕部偏航", can_id=5, motor_model="rs-00",
        lower=-1.57, upper=1.57, max_effort=14.0, max_velocity=40.0,
        default_kp=18.0, default_kd=1.0, rotor_inertia=0.035, viscous_damping=0.12,
    ),
    JointSpec(
        index=5, name="joint6", label="J6 末端旋转", can_id=6, motor_model="rs-00",
        lower=-3.14, upper=3.14, max_effort=14.0, max_velocity=40.0,
        default_kp=14.0, default_kd=0.7, rotor_inertia=0.02, viscous_damping=0.08,
    ),
    JointSpec(
        index=6, name="gripper", label="J7 并行夹爪", can_id=7, motor_model="rs-00",
        lower=0.00, upper=1.00, max_effort=3.5, max_velocity=15.0,
        default_kp=16.0, default_kd=0.8, rotor_inertia=0.012, viscous_damping=0.08,
        is_gripper=True,
    ),
)

ARM_JOINTS = B601_RS_JOINTS[:6]
GRIPPER_JOINT = B601_RS_JOINTS[6]

# Virtual joint stops, expressed in motor coordinates including the gripper.
SIM_STOP_STIFFNESS_NM_RAD = 450.0
SIM_STOP_DAMPING_NM_S_RAD = 18.0
SIM_MAX_PENETRATION_RAD = 0.03

# Gripper mechanical mapping: normalized [0.0 (closed) .. 1.0 (open)] <-> motor rad & finger travel (m)
GRIPPER_MOTOR_MAX_RAD = 1.60   # Motor angle at full open
GRIPPER_FINGER_MAX_M = 0.05    # Each finger travels 0..50 mm (100 mm total jaw opening)

# Curated safe poses (J1..J6 in rad, J7 gripper normalized 0..1)
PRESET_POSES: dict[str, dict] = {
    "home": {
        "name": "待机姿态",
        "description": "自然折弯的工作起始位姿，远离奇异点与限位",
        "joints": [0.0, 1.05, 1.35, -0.35, 0.0, 0.0, 0.55],
    },
    "ready": {
        "name": "前探作业",
        "description": "面向桌面前方的抓取预备位姿",
        "joints": [0.0, 1.45, 1.15, -0.55, 0.0, 0.0, 0.85],
    },
    "upright": {
        "name": "竖直伸展",
        "description": "竖直向上展开姿态，适合零点核对与低重力力矩测试",
        "joints": [0.0, 1.5708, 3.05, 0.0, 0.0, 0.0, 0.25],
    },
    "fold": {
        "name": "收纳折叠",
        "description": "紧凑低重心收纳位姿，下电前推荐停靠位置",
        "joints": [0.0, 0.25, 0.35, 0.0, 0.0, 0.0, 0.0],
    },
}

DEFAULT_HOST_ID = 0xFD  # Standard RobStride host ID (high value for bus arbitration)
CAN_BITRATE = 1_000_000
CONTROL_LOOP_HZ = 200.0

# Safety interlock constants (see AGENTS.md)
SOFT_LIMIT_MARGIN_RAD = 0.05236  # 3.0 deg inset from URDF mechanical hard stops
TEMP_WARN_C = 65.0
TEMP_TRIP_C = 75.0
CAN_STATUS_TIMEOUT_S = 0.004    # Existing controller status observation window
CAN_TX_TIMEOUT_S = 0.001        # Bound adapter queue waits when supported by the driver
WATCHDOG_TIMEOUT_S = 0.050       # 50 ms max CAN silence while active
WATCHDOG_MAX_MISSED = 3          # 3 consecutive dropped feedback frames triggers E-STOP
SINGULARITY_MANIP_THRESHOLD = 0.003

# Workspace table Z-fence & collision observer defaults
DEFAULT_TABLE_Z_MIN_M = 0.040    # 40 mm virtual floor above desk
COLLISION_THRESH_RS06_NM = 6.5   # External torque residual threshold for RS-06
COLLISION_THRESH_RS00_NM = 3.2   # External torque residual threshold for RS-00



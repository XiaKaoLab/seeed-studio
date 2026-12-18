# Low-latency B601-RS policy execution.
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
"""Native Python ctypes bridge to the native Rust `b601_rs_core` real-time kernel."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from importlib.machinery import ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_loader
from types import ModuleType
import math
import os
from pathlib import Path
import platform
import struct
import time
from typing import Any

from .config import B601_RS_JOINTS, STUDIO_ROOT
from .protocol import encode_mit_frame
from .safety import SafetyGuard, SafetyProfile


_ModelBuffer = ctypes.c_double * (20 + 9 * 128 + 128 + 132 * 7)
_pack_tracking = struct.Struct("=17d").pack


@lru_cache(maxsize=2)
def _tracking_extension(path: Path) -> ModuleType | None:
    """Use the exact same library as ctypes, never a second set of kernels."""
    if not hasattr(ctypes.PyDLL(str(path)), "PyInit__b601_tracking"):
        return None
    name = "_b601_tracking"
    loader = ExtensionFileLoader(name, str(path))
    spec = spec_from_loader(name, loader)
    if spec is None:
        return None
    module = module_from_spec(spec)
    loader.exec_module(module)
    return module


class NativeTracking:
    def __init__(self, path: Path, model: ctypes.Array[Any] | None = None) -> None:
        if model is not None and not isinstance(model, _ModelBuffer):
            raise ValueError("Invalid RFF buffer")
        extension = _tracking_extension(path)
        self.binding = "pyo3" if extension is not None else "ctypes"
        self._predict = None
        if extension is not None:
            self._predict = extension.Tracking(None if model is None else bytes(model)).predict
            return
        self.model = ctypes.cast(model, ctypes.c_void_p) if model is not None else None
        self.kernel = ctypes.PyDLL(str(path)).rs_tracking_v3
        self.kernel.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
        self.kernel.restype = PolicyStepResultC

    def predict(self, obs: dict[str, Any], floor_m: float = 0.045) -> tuple[list[float], str]:
        q = obs["observation.state"]
        x, y, z = obs["observation.tcp_xyz_m"]
        ox, oy, oz = obs["observation.object_xyz_m"]
        px, py, pz = obs["observation.place_xyz_m"]
        data = _pack_tracking(q[0], q[1], q[2], q[3], q[4], q[5], x, y, z,
                              ox, oy, oz, px, py, pz, bool(obs.get("observation.grasped")), floor_m)
        if self._predict is not None:
            return self._predict(data)
        result = self.kernel(data, self.model)
        return result.q_next[:], _POLICY_PHASES[result.phase_code]


class RffOutput(ctypes.Structure):
    _fields_ = [("action", ctypes.c_double * 7)]


class NativeRff128:
    """Own a packed v3 model snapshot. No shared mutable inference scratch space."""

    def __init__(self, packed: bytes) -> None:
        if len(packed) != ctypes.sizeof(_ModelBuffer):
            raise ValueError("Invalid RFF model size")
        self.model = _ModelBuffer.from_buffer_copy(packed)
        self.tracking = NativeTracking(_default_lib_path(), self.model)
        self.obs_type = ctypes.c_double * 10
        # Only bounded, allocation-free kernels hold the GIL across the FFI boundary.
        self.kernel = ctypes.PyDLL(str(_default_lib_path())).rs_rff128_v3
        self.kernel.argtypes = [ctypes.POINTER(ctypes.c_double), self.obs_type]
        self.kernel.restype = RffOutput

    def predict(self, vector: list[float]) -> list[float]:
        if len(vector) != 10:
            raise ValueError("Expected 10 RFF inputs")
        return self.kernel(self.model, self.obs_type(*vector)).action[:]


class RawCanFrameC(ctypes.Structure):
    _fields_ = [
        ("arbitration_id", ctypes.c_uint32),
        ("data", ctypes.c_uint8 * 8),
    ]


class FilteredMitC(ctypes.Structure):
    _fields_ = [
        ("q_cmd", ctypes.c_double),
        ("dq_cmd", ctypes.c_double),
        ("kp", ctypes.c_double),
        ("kd", ctypes.c_double),
        ("tau_ff", ctypes.c_double),
    ]


class RtBenchmarkResultC(ctypes.Structure):
    _fields_ = [
        ("iterations", ctypes.c_uint32),
        ("target_hz", ctypes.c_double),
        ("avg_step_us", ctypes.c_double),
        ("p99_step_us", ctypes.c_double),
        ("max_step_us", ctypes.c_double),
        ("total_ms", ctypes.c_double),
    ]


class FkGravityResultC(ctypes.Structure):
    _fields_ = [
        ("tcp_xyz", ctypes.c_double * 3),
        ("tau_g", ctypes.c_double * 6),
    ]


class PolicyStepResultC(ctypes.Structure):
    _fields_ = [
        ("q_next", ctypes.c_double * 7),
        ("phase_code", ctypes.c_uint8),
        ("ik_err_mm", ctypes.c_double),
    ]


_POLICY_PHASES = (
    "TRACK_ABOVE",
    "DESCEND",
    "GRASP",
    "CARRY_TO_PLACE",
    "LOWER_PLACE",
    "RELEASE",
)


def _default_lib_path() -> Path:
    sys_name = platform.system()
    fname = (
        "b601_rs_core.dll"
        if sys_name == "Windows"
        else ("libb601_rs_core.dylib" if sys_name == "Darwin" else "libb601_rs_core.so")
    )
    local = STUDIO_ROOT / "rust_core" / "target" / "release" / fname
    if local.exists():
        return local
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        env_path = Path(cargo_target) / "release" / fname
        if env_path.exists():
            return env_path
    return local


class RustKernelBridge:
    """Loads `b601_rs_core` native library when built and provides parity + benchmark APIs."""

    def __init__(self, lib_path: Path | None = None) -> None:
        self.lib_path = lib_path or _default_lib_path()
        self._lib: ctypes.CDLL | None = None
        self.load_error: str | None = None
        self._try_load()
        self.tracking: NativeTracking | None = None
        if self.available:
            try:
                self.tracking = NativeTracking(self.lib_path)
            except AttributeError:
                pass  # Older library: use the scalar servo ABI.

    def _try_load(self) -> None:
        if not self.lib_path.exists():
            self.load_error = f"Rust library not built yet: {self.lib_path}"
            return
        try:
            lib = ctypes.CDLL(str(self.lib_path))
            lib.rs_encode_mit_frame.argtypes = [
                ctypes.c_uint8,
                ctypes.c_uint8,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
            ]
            lib.rs_encode_mit_frame.restype = RawCanFrameC

            lib.rs_filter_mit_command.argtypes = [
                ctypes.c_uint8,
                ctypes.c_uint8,
                ctypes.c_uint8,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
            ]
            lib.rs_filter_mit_command.restype = FilteredMitC

            lib.rs_benchmark_7axis_pipeline.argtypes = [ctypes.c_uint32, ctypes.c_double]
            lib.rs_benchmark_7axis_pipeline.restype = RtBenchmarkResultC

            lib.rs_compute_fk_and_gravity.argtypes = [
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
            ]
            lib.rs_compute_fk_and_gravity.restype = FkGravityResultC

            self._servo = ctypes.PyDLL(str(self.lib_path)).rs_policy_visual_servo_step
            self._servo.argtypes = [
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_uint8, ctypes.c_double,
            ]
            self._servo.restype = PolicyStepResultC

            self._lib = lib
            self.load_error = None
        except Exception as exc:
            self._lib = None
            self.load_error = str(exc)

    @property
    def available(self) -> bool:
        return self._lib is not None

    def encode_mit_frame(
        self,
        device_id: int,
        model: str,
        position: float,
        velocity: float,
        kp: float,
        kd: float,
        torque: float,
    ) -> tuple[int, bytes]:
        if self._lib is None:
            raise RuntimeError(self.load_error or "Rust kernel not available")
        is_rs06 = 1 if model == "rs-06" else 0
        raw = self._lib.rs_encode_mit_frame(
            device_id, is_rs06, position, velocity, kp, kd, torque
        )
        return int(raw.arbitration_id), bytes(raw.data)

    def policy_visual_servo_step(
        self,
        q_cur: list[float],
        tcp_xyz: list[float],
        obj_xyz: list[float],
        plc_xyz: list[float],
        grasped: bool,
        z_floor_min_m: float = 0.045,
    ) -> tuple[list[float], str, float]:
        if self._lib is None:
            raise RuntimeError(self.load_error or "Rust kernel not available")
        res = self._servo(
            q_cur[0], q_cur[1], q_cur[2], q_cur[3], q_cur[4], q_cur[5],
            tcp_xyz[0], tcp_xyz[1], tcp_xyz[2], obj_xyz[0], obj_xyz[1], obj_xyz[2],
            plc_xyz[0], plc_xyz[1], plc_xyz[2], grasped, z_floor_min_m,
        )
        phase = _POLICY_PHASES[res.phase_code] if res.phase_code < len(_POLICY_PHASES) else "TRACK_ABOVE"
        return res.q_next[:], phase, float(res.ik_err_mm)

    def compute_fk_and_gravity(
        self,
        q6_rad: list[float],
        payload_mass_kg: float = 0.0,
    ) -> tuple[list[float], list[float]]:
        if self._lib is None:
            raise RuntimeError(self.load_error or "Rust kernel not available")
        res = self._lib.rs_compute_fk_and_gravity(
            float(q6_rad[0]),
            float(q6_rad[1]),
            float(q6_rad[2]),
            float(q6_rad[3]),
            float(q6_rad[4]),
            float(q6_rad[5]),
            float(payload_mass_kg),
        )
        return [float(res.tcp_xyz[i]) for i in range(3)], [float(res.tau_g[i]) for i in range(6)]

    def benchmark_python_vs_rust(
        self,
        iterations: int = 2000,
        target_hz: float = 500.0,
    ) -> dict[str, Any]:
        """Run identical 7-axis SafetyGuard + 29-bit MIT encode workload in Python & Rust."""
        n = max(200, min(20_000, int(iterations)))
        dt = 1.0 / max(50.0, float(target_hz))

        # 1. Python benchmark (same 7-axis SafetyGuard + encode_mit_frame pipeline)
        guard = SafetyGuard(SafetyProfile.SAFE_DEBUG)
        q_prev = [0.0, 1.05, 1.35, -0.35, 0.0, 0.0, 0.55]
        py_step_us: list[float] = []
        t_py_total = time.perf_counter()
        for k in range(n):
            t0 = time.perf_counter()
            phase = k * 0.01
            for i, spec in enumerate(B601_RS_JOINTS):
                q_des = q_prev[i] + 0.002 * math.sin(phase)
                safe = guard.filter_mit_command(
                    spec=spec,
                    q_prev=q_prev[i],
                    q_des=q_des,
                    dq_des=0.0,
                    kp=45.0,
                    kd=2.5,
                    tau_ff=1.2,
                    dt=dt,
                )
                q_prev[i] = safe.q_cmd
                _ = encode_mit_frame(
                    device_id=spec.can_id,
                    model=spec.motor_model,
                    position=safe.q_cmd,
                    velocity=safe.dq_cmd,
                    kp=safe.kp,
                    kd=safe.kd,
                    torque=safe.tau_ff,
                )
            py_step_us.append((time.perf_counter() - t0) * 1_000_000.0)
        py_total_ms = (time.perf_counter() - t_py_total) * 1000.0
        py_step_us.sort()
        py_avg_us = sum(py_step_us) / n
        py_p99_us = py_step_us[min(n - 1, int(math.ceil(0.99 * n)) - 1)]

        result: dict[str, Any] = {
            "iterations": n,
            "target_hz": target_hz,
            "rust_available": self.available,
            "lib_path": str(self.lib_path),
            "python": {
                "avg_step_us": round(py_avg_us, 2),
                "p99_step_us": round(py_p99_us, 2),
                "max_step_us": round(py_step_us[-1], 2),
                "total_ms": round(py_total_ms, 2),
            },
            "rust": None,
            "speedup_avg": None,
            "speedup_p99": None,
        }

        # 2. Native Rust benchmark
        if self._lib is not None:
            rs_res = self._lib.rs_benchmark_7axis_pipeline(n, target_hz)
            rs_avg = max(0.001, float(rs_res.avg_step_us))
            rs_p99 = max(0.001, float(rs_res.p99_step_us))
            result["rust"] = {
                "avg_step_us": round(rs_avg, 3),
                "p99_step_us": round(rs_p99, 3),
                "max_step_us": round(float(rs_res.max_step_us), 3),
                "total_ms": round(float(rs_res.total_ms), 2),
            }
            result["speedup_avg"] = round(py_avg_us / rs_avg, 1)
            result["speedup_p99"] = round(py_p99_us / rs_p99, 1)

        return result

    def status_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "lib_path": str(self.lib_path),
            "error": self.load_error,
        }

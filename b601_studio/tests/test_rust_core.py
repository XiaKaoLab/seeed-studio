"""Bit-exact parity & latency benchmark tests between Python and native Rust b601_rs_core."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b601_studio.backend.protocol import encode_mit_frame
from b601_studio.backend.rust_bridge import RustKernelBridge


def test_rust_kernel_loaded_and_bit_exact_mit_parity():
    bridge = RustKernelBridge()
    assert bridge.available, f"Rust DLL failed to load: {bridge.load_error}"

    # Verify bit-exact 29-bit ExtID & 8-byte payload parity for both RS-06 and RS-00
    for dev_id, model, pos, vel, kp, kd, trq in [
        (2, "rs-06", 1.234, -2.5, 120.0, 4.5, 8.25),
        (5, "rs-00", -0.75, 3.0, 40.0, 1.2, -2.1),
    ]:
        py_frame = encode_mit_frame(dev_id, model, pos, vel, kp, kd, trq)
        rs_id, rs_data = bridge.encode_mit_frame(dev_id, model, pos, vel, kp, kd, trq)
        assert rs_id == py_frame.arbitration_id
        assert rs_data == py_frame.data


def test_rust_vs_python_500hz_benchmark_speedup():
    bridge = RustKernelBridge()
    assert bridge.available
    res = bridge.benchmark_python_vs_rust(iterations=1500, target_hz=500.0)
    assert res["rust"] is not None
    assert res["rust"]["avg_step_us"] < 50.0
    assert res["speedup_avg"] > 5.0, f"Expected >5x Rust speedup, got {res['speedup_avg']}x"

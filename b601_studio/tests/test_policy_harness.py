"""Multi-backend tests for the ultra-minimal universal PolicyHarness."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pytest

from b601_studio.backend.config import B601_RS_JOINTS
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.policy_harness import (
    HarnessConfig,
    PolicyHarness,
    load_policy,
    register_loader,
)


def _sample_obs() -> dict[str, Any]:
    return {
        "observation.state": [0.0, 0.8, 1.0, -0.3, 0.0, 0.0, 0.0],
        "observation.tcp_xyz_m": [0.34, -0.10, 0.14],
        "observation.object_xyz_m": [0.34, -0.10, 0.055],
        "observation.place_xyz_m": [0.24, 0.18, 0.055],
        "observation.grasped": False,
    }


def dummy_factory_policy(obs: dict[str, Any]) -> tuple[list[float], str]:
    return list(obs["observation.state"][:6]) + [0.5], "FACTORY"


def test_callable_and_safety_envelope() -> None:
    obs = _sample_obs()

    # 1. Step clamp + URDF soft limit + grip invert
    h = load_policy(
        lambda o: [99.0, -99.0, 1.5, 0.0, 0.0, 0.0, 0.2],
        config=HarnessConfig(action_space="joint_abs", max_step_rad=0.1, grip_invert=True),
    )
    act, phase = h.predict(obs)
    assert phase == "POLICY"
    assert act[0] == pytest.approx(0.1)
    assert act[1] == pytest.approx(0.7)  # 0.8 - 0.1
    assert act[2] == pytest.approx(1.1)  # 1.0 + 0.1
    assert act[6] == pytest.approx(0.8)  # 1 - 0.2
    for i in range(6):
        assert B601_RS_JOINTS[i].lower <= act[i] <= B601_RS_JOINTS[i].upper

    # 2. joint_delta mode
    hd = load_policy(
        lambda o: ([0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.9], "DELTA"),
        config=HarnessConfig(action_space="joint_delta", max_step_rad=0.2),
    )
    act_d, ph_d = hd.predict(obs)
    assert ph_d == "DELTA"
    assert act_d[0] == pytest.approx(0.05)
    assert act_d[1] == pytest.approx(0.85)
    assert act_d[6] == pytest.approx(0.9)

    # 3. NaN rejection
    h_nan = load_policy(lambda o: [float("nan")] * 7)
    with pytest.raises(ValueError, match="7 维有限"):
        h_nan.predict(obs)

    # 4. Timeout guard
    def slow_fn(o: dict[str, Any]) -> list[float]:
        time.sleep(0.015)
        return list(o["observation.state"][:7])

    h_slow = load_policy(slow_fn, config=HarnessConfig(timeout_ms=5.0))
    with pytest.raises(TimeoutError, match="超时"):
        h_slow.predict(obs)


def test_python_module_spec_and_custom_scheme() -> None:
    obs = _sample_obs()
    h_mod = load_policy("b601_studio.tests.test_policy_harness:dummy_factory_policy")
    act, phase = h_mod.predict(obs)
    assert phase == "FACTORY"
    assert act[6] == pytest.approx(0.5)

    register_loader("mockvla", lambda tag: (lambda o: (list(o["observation.state"][:6]) + [0.75], f"MOCK:{tag}")))
    h_custom = load_policy("mockvla:demo-v1")
    act2, phase2 = h_custom.predict(obs)
    assert phase2 == "MOCK:demo-v1"
    assert act2[6] == pytest.approx(0.75)


def test_http_remote_vla_adapter() -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            q = list(body["observation.state"][:6])
            resp = json.dumps({"action": [q[0] + 0.02] + q[1:] + [0.8], "phase": "VLA_OK"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        h = load_policy(f"http://127.0.0.1:{port}/act", config=HarnessConfig(timeout_ms=500.0))
        act, phase = h.predict(_sample_obs())
        assert h.backend == "http_remote"
        assert phase == "VLA_OK"
        assert act[0] == pytest.approx(0.02)
        assert act[6] == pytest.approx(0.8)
    finally:
        srv.shutdown()
        srv.server_close()


def test_onnx_and_torchscript_adapters(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")

    class TinyNet(torch.nn.Module):
        def __init__(self, in_dim: int) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(in_dim, 7, bias=True)
            with torch.no_grad():
                self.fc.weight.zero_()
                self.fc.bias.copy_(torch.tensor([0.05, 0.82, 1.0, -0.3, 0.0, 0.0, 0.6]))

        def forward(self, x):
            return self.fc(x)

    # TorchScript (.ts) 19D multimodal
    ts_path = tmp_path / "tiny.ts"
    traced = torch.jit.trace(TinyNet(19).eval(), torch.zeros(1, 19))
    traced.save(str(ts_path))
    h_ts = load_policy(ts_path)
    act_ts, _ = h_ts.predict(_sample_obs())
    assert h_ts.backend == "torchscript"
    assert act_ts[0] == pytest.approx(0.05, abs=1e-4)
    assert act_ts[6] == pytest.approx(0.6, abs=1e-4)

    # ONNX (.onnx) 10D tracking
    onnx_path = tmp_path / "tiny.onnx"
    try:
        torch.onnx.export(
            TinyNet(10).eval(),
            torch.zeros(1, 10),
            str(onnx_path),
            input_names=["obs"],
            output_names=["action"],
            opset_version=17,
            dynamo=False,
        )
    except Exception:
        pytest.skip("torch.onnx.export unavailable in this environment")
    h_onnx = load_policy(onnx_path)
    act_onnx, _ = h_onnx.predict(_sample_obs())
    assert h_onnx.backend == "onnxruntime"
    assert act_onnx[0] == pytest.approx(0.05, abs=1e-4)
    assert act_onnx[6] == pytest.approx(0.6, abs=1e-4)


def test_controller_hot_plug_policy_harness_closed_loop(tmp_path: Path) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json", defer_virtual_enable=True)
    try:
        spec = "b601_studio/logs/diffusion_contact.pt" if Path("b601_studio/logs/diffusion_contact.pt").exists() else "rust"
        st = ctrl.load_policy_harness(spec, max_step_rad=0.35)
        assert st["mode"] == "harness"
        assert st["harness_spec"] == spec
        assert "harness" in st["available_modes"]
        ctrl.start()
        ctrl.start_policy("harness")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            state = ctrl.telemetry()
            if not state["policy"]["active"]:
                break
            time.sleep(0.02)
        assert state["policy"]["mode"] == "harness"
        assert state["policy"]["step_count"] > 0
        assert state["policy"]["phase"] == "DONE"
        assert not state["pbvs"]["grasped"]
    finally:
        ctrl.stop()

"""Multi-backend tests for EmbodiedLLMHarness (Brain -> PolicyHarness -> B601Controller)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from b601_studio.backend.controller import B601Controller
from b601_studio.backend.llm_harness import (
    EmbodiedLLMHarness,
    LLMConfig,
    register_llm_loader,
)


def test_openai_compat_http_multimodal_vlm_and_multi_step(tmp_path: Path) -> None:
    seen_payloads: list[dict[str, Any]] = []

    class _MockOpenAI(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen_payloads.append(body)
            step = len(seen_payloads)
            if step == 1:
                content = '```json\n{"thought": "先张开夹爪", "skill": "gripper", "args": {"value": 0.0}}\n```'
            else:
                content = '{"thought": "已完成", "skill": "done", "args": {"message": "ready"}}'
            resp = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _MockOpenAI)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        harness = EmbodiedLLMHarness(
            f"http://127.0.0.1:{port}/v1::mock-vlm-7b",
            config=LLMConfig(api_key="test-key", timeout_s=5.0),
        )
        res = harness.run("打开夹爪后待命", ctrl, image_b64="AAAA", max_steps=3)
        assert res["model"] == "openai_compat:mock-vlm-7b"
        assert len(res["steps"]) == 2
        assert res["steps"][0]["skill"] == "gripper" and res["steps"][0]["executed"] is True
        assert res["steps"][1]["skill"] == "done" and res["steps"][1]["executed"] is False
        # Verify multimodal image_url block was sent to the OpenAI-compatible VLM
        user_content = seen_payloads[0]["messages"][1]["content"]
        assert isinstance(user_content, list)
        assert any(part.get("type") == "image_url" for part in user_content)
    finally:
        ctrl.stop()
        srv.shutdown()
        srv.server_close()


def test_llm_safety_whitelist_workspace_and_estop_interlock(tmp_path: Path) -> None:
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        # 1. Reject hallucinated / non-whitelisted skill
        bad_skill = EmbodiedLLMHarness(lambda s, u, **kw: {"skill": "shell_exec", "args": {"cmd": "rm -rf"}})
        with pytest.raises(ValueError, match="未授权技能"):
            bad_skill.run("hack", ctrl)

        # 2. Reject out-of-workspace Z below Z-Fence
        bad_z = EmbodiedLLMHarness(lambda s, u, **kw: {"skill": "move_cartesian", "args": {"xyz_m": [0.3, 0.0, 0.01]}})
        with pytest.raises(ValueError, match="安全工作空间"):
            bad_z.run("压进桌面", ctrl)

        # 3. Dry-run never mutates robot state
        res_dry = EmbodiedLLMHarness("rule").run("急停", ctrl, dry_run=True)
        assert res_dry["steps"][0]["skill"] == "estop"
        assert res_dry["steps"][0]["executed"] is False
        assert not ctrl.estop_active

        # 4. Refuse motion while ESTOP is active
        ctrl.emergency_stop("test estop")
        motion_brain = EmbodiedLLMHarness("rule")
        with pytest.raises(PermissionError, match="急停"):
            motion_brain.run("打开夹爪", ctrl)
    finally:
        ctrl.stop()


def test_custom_llm_scheme_and_brain_to_cerebellum_end_to_end(tmp_path: Path) -> None:
    spec = "diffusion" if Path("b601_studio/logs/diffusion_contact.pt").exists() else "rust"
    register_llm_loader(
        "localmock",
        lambda model, cfg: (lambda s, u, **kw: {"thought": f"via {model}", "skill": "run_policy", "args": {"spec": spec}}),
    )
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    try:
        ctrl.start()
        t0 = time.monotonic()
        while ctrl.mode.value != "MIT_JOINT" and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        res = EmbodiedLLMHarness("localmock:qwen-embodied").run("用扩散策略把方块抓过去", ctrl)
        assert res["steps"][0]["skill"] == "run_policy"
        assert res["steps"][0]["executed"] is True
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = ctrl.telemetry()
            if not st["policy"]["active"]:
                break
            time.sleep(0.02)
        assert st["policy"]["mode"] == "harness"
        assert st["policy"]["phase"] == "DONE"
        assert not st["pbvs"]["grasped"]
    finally:
        ctrl.stop()

# Studio Harness target binding and visual input regression tests.
# Created on 2026-12-25, updated 2026-12-25.
import json
import pytest
from fastapi.testclient import TestClient

from b601_studio.backend import taichu
from b601_studio.backend.controller import B601Controller
from b601_studio.backend.taichu_control import ControlRequest, run_control


@pytest.fixture
def arm(tmp_path):
    ctrl = B601Controller(logs_dir=tmp_path, calibration_path=tmp_path / "cal.json")
    ctrl.start()
    try:
        yield ctrl
    finally:
        ctrl.stop()


def command(ctrl):
    return ControlRequest(prompt="夹爪开度调到百分之三十", backend=ctrl.bus.stats()["backend"], virtual=True)


def test_harness_uses_real_planner_path(arm, monkeypatch):
    def plan(system, content, tokens):
        assert 'RobotState:' in content[0]['text']
        return {"answer": '{"skill":"gripper","args":{"value":0.3}}', "truncated": False}
    monkeypatch.setattr(taichu, "complete", plan)
    response = run_control(arm, command(arm))
    assert response["executed"] and not response["fast_path"]
    assert arm.joints[6].q_des == 0.3


def test_wrong_target_and_stale_plan_are_rejected(arm, monkeypatch):
    req = command(arm)
    with pytest.raises(PermissionError):
        run_control(arm, req.model_copy(update={"virtual": False}))

    def change_target(*args, **kwargs):
        arm.update_joint_mit(7, q_des=0.6)
        return '{"skill":"gripper","args":{"value":0.3}}'
    monkeypatch.setattr(taichu.TaichuModel, "complete", change_target)
    with pytest.raises(PermissionError):
        run_control(arm, req)
    assert arm.joints[6].q_des == 0.6


@pytest.mark.parametrize("skill,args", [
    ("run_policy", {"spec":"https://example.org"}),
    ("gripper", {"value":2}),
    ("move_preset", {}),
    ("move_cartesian", {"xyz_m":[0.3,0,0.01]}),
])
def test_reject_model_actions(arm, monkeypatch, skill, args):
    monkeypatch.setattr(taichu.TaichuModel, "complete", lambda *a, **k: json.dumps(dict(skill=skill,args=args)))
    with pytest.raises(ValueError):
        run_control(arm, command(arm))


def test_stop_during_inference(arm, monkeypatch):
    def stop(*args, **kwargs):
        arm.emergency_stop("test")
        return '{"skill":"move_preset","args":{"preset":"ready"}}'
    monkeypatch.setattr(taichu.TaichuModel, "complete", stop)
    with pytest.raises(PermissionError):
        run_control(arm, command(arm))
    assert arm.estop_active and arm._active_motion is None


def test_vision_never_dispatches(monkeypatch):
    def answer(system, content, tokens):
        assert content[0]["type"] == "video_url"
        return {"answer":"只读", "truncated":False}
    monkeypatch.setattr(taichu, "complete", answer)
    client = TestClient(taichu.bridge)
    path = "/api/taichu/ask"
    assert client.post(path, json={"prompt":"描述", "media":"data:video/mp4;base64,YWJj"}).json()["answer"] == "只读"
    assert client.post(path, json={"prompt":"描述", "media":"file:///local.mp4"}).status_code == 400
    assert client.post("/api/harness/taichu", json={}).status_code == 404


def test_registered_model_and_chat_isolation(tmp_path, monkeypatch, arm):
    from fastapi import FastAPI
    from b601_studio.backend import model_profiles as profiles
    app = FastAPI()
    app.include_router(profiles.router)
    client = TestClient(app)
    monkeypatch.setattr(profiles, "PROFILES", tmp_path / "models.json")
    secrets = {}
    def store(uid, value=None):
        if value:
            secrets[uid] = value
        return secrets[uid]
    monkeypatch.setattr(profiles, "credential", store)
    calls = []
    def complete(self, system, prompt, *, image_b64=None):
        calls.append((self.name, prompt))
        return '{"skill":"gripper","args":{"value":0.3}}'
    monkeypatch.setattr(profiles.RegisteredModel, "complete", complete)
    data = dict(base="http://localhost:9000/v1", model="test", key="secret-value", pi=True)
    path = "/api/studio/models"
    assert client.post(path, headers={"Origin":"https://example.org"}, json=data).status_code == 403
    registered = client.post(path, json=data).json()
    assert "secret-value" not in profiles.PROFILES.read_text()
    assert "secret-value" not in client.get(path).text
    req = command(arm).model_copy(update=dict(model=registered["id"], chat_only=True, history="上一轮"))
    before = arm.joints[6].q_des
    assert not run_control(arm, req)["executed"]
    assert calls[-1][0] == "test" and "上一轮" in calls[-1][1]
    assert arm.joints[6].q_des == before
    assert run_control(arm, req.model_copy(update={"chat_only":False}))["executed"]
    assert arm.joints[6].q_des == .3


def test_stream_validates_before_motion(arm, monkeypatch):
    import threading
    from b601_studio.backend import chat_stream as stream
    req = stream.StreamRequest(**command(arm).model_dump())
    stop = threading.Event()
    updates = []
    initial = arm.joints[6].q_des

    def generate(*args):
        yield '{"summary":"调整'
        assert arm.joints[6].q_des == initial
        yield '开度","skill":"gripper","args":{"value":0.3}}'
        assert arm.joints[6].q_des == initial

    monkeypatch.setattr(stream, "jack_chunks", generate)
    def wrap(model):
        return stream.LiveModel(model, req, updates.append, stop)
    assert run_control(arm, req, wrap, stop)["executed"]
    assert [e["text"] for e in updates] == ["调整", "开度"]
    assert arm.joints[6].q_des == 0.3


@pytest.mark.parametrize("aborted", [True, False])
def test_stream_no_partial_dispatch(arm, monkeypatch, aborted):
    import threading
    from b601_studio.backend import chat_stream as stream
    req = stream.StreamRequest(**command(arm).model_dump())
    stop = threading.Event()
    initial = arm.joints[6].q_des
    def generate(*args):
        yield '{"skill":"gripper","args":{"value":0.3}}'
        if aborted:
            stop.set()
        else:
            yield ' incomplete'
    monkeypatch.setattr(stream, "jack_chunks", generate)
    with pytest.raises(RuntimeError):
        run_control(arm, req, lambda m: stream.LiveModel(m, req, lambda e: None, stop), stop)
    assert arm.joints[6].q_des == initial


@pytest.mark.parametrize("reply,expected", [
    ("依据：画面有橙色方块。", "画面有橙色方块。"),
    ("依据：可见方块。\n橙色", "橙色"),
    ("方块是橙色。", "方块是橙色。"),
])
def test_camera_answer_fallback(monkeypatch, reply, expected):
    import threading
    from b601_studio.backend import chat_stream as stream
    req = stream.StreamRequest(prompt="颜色", virtual=True, backend="sim", chat_only=True)
    monkeypatch.setattr(stream, "jack_chunks", lambda *args: iter(reply))
    model = stream.LiveModel(taichu.TaichuModel(), req, lambda e: None, threading.Event())
    assert model.complete("中文", req.prompt) == expected


def test_steering_replaces_unfinished_action(arm, monkeypatch):
    import threading
    from fastapi import HTTPException
    from b601_studio.backend import chat_stream as stream
    req = stream.StreamRequest(**command(arm).model_dump(), guidance="关注夹爪")
    steering = stream.Steering(req.guidance)
    prompts, events = [], []
    initial = arm.joints[6].q_des

    def generate(system, content, control):
        prompts.append(content[-1]["text"])
        if len(prompts) == 1:
            yield '{"summary":"夹爪'
            steering.add("改成四成开度")
            yield '","skill":"gripper","args":{"value":0.3}}'
        else:
            assert arm.joints[6].q_des == initial
            yield '{"summary":"更正","skill":"gripper","args":{"value":0.4}}'

    monkeypatch.setattr(stream, "jack_chunks", generate)
    stop = threading.Event()
    def wrap(model):
        return stream.LiveModel(model, req, events.append, stop, steering)
    assert run_control(arm, req, wrap, stop)["executed"]
    assert arm.joints[6].q_des == 0.4
    assert "关注夹爪" in prompts[0] and "改成四成开度" in prompts[1]
    assert [e["notes"] for e in events if e["type"] == "guided"][-1] == ["关注夹爪", "改成四成开度"]
    with pytest.raises(HTTPException) as err:
        steering.add("再改")
    assert err.value.status_code == 409


def test_steering_reuses_frame_and_discards_completed_old_reply(monkeypatch):
    import threading
    from b601_studio.backend import chat_stream as stream
    req = stream.StreamRequest(prompt="观察", virtual=True, backend="sim", chat_only=True, jpeg="YWJj")
    steering = stream.Steering()
    frames = []
    def generate(system, content, control):
        frames.append(content[0])
        yield "观察原图" if len(frames) == 1 else "仅看颜色"
        if len(frames) == 1:
            steering.add("只看颜色")
    monkeypatch.setattr(stream, "jack_chunks", generate)
    model = stream.LiveModel(taichu.TaichuModel(), req, lambda e: None, threading.Event(), steering)
    assert model.complete("中文", req.prompt) == "仅看颜色"
    assert len(frames) == 2 and frames[0] == frames[1]


def test_embodied_harness_supplies_body_frame_and_pick_only(arm, monkeypatch):
    from b601_studio.backend.chat_stream import StreamRequest
    req = StreamRequest(prompt="找到方块并夹取它", virtual=True, embodied=True,
                        backend=arm.bus.stats()["backend"], jpeg="YWJj")

    def plan(system, user_text, *, image_b64=None):
        assert image_b64 == req.jpeg and "Body:" in system
        assert "J2" in system and "第一人称" in system and "仿真视图" in system
        assert "RobotState:" in user_text
        return '{"summary":"目标在前方","skill":"pbvs_pick_place","args":{"hold":true}}'

    monkeypatch.setattr(taichu.TaichuModel, "complete", lambda self, *a, **kw: plan(*a, **kw))
    result = run_control(arm, req)
    assert result["executed"] and result["args"]["hold"]
    assert [wp.name for wp in arm.waypoints] == [
        "APPROACH_PICK", "DESCEND_PICK", "CLOSE_GRIPPER", "LIFT_OBJECT"]


def test_stream_accepts_one_fenced_plan_only(monkeypatch):
    import threading
    from b601_studio.backend import chat_stream as stream
    req = stream.StreamRequest(prompt="夹取", virtual=True, backend="sim")
    plan = '{"summary":"看见目标","skill":"pbvs_pick_place","args":{"hold":true}}'
    def run(reply):
        monkeypatch.setattr(stream, "jack_chunks", lambda *args: iter([reply]))
        model = stream.LiveModel(taichu.TaichuModel(), req, lambda e: None, threading.Event())
        return model.complete("中文", req.prompt)
    fenced = "```json\n" + plan + "\n```"
    assert run(fenced) == plan
    with pytest.raises(RuntimeError):
        run(fenced + fenced)


def test_chunk_preview_and_play(arm):
    import time
    from b601_studio.backend.taichu_control import ChunkRequest, submit_chunk
    original = arm.waypoints.copy()
    args = dict(start_s=0.1, frames=[dict(at_s=0.6, gripper=0.45), dict(at_s=1.1, gripper=0.55)])
    req = ChunkRequest(backend=arm.bus.stats()["backend"], virtual=True, input={**args, "preview": True})
    preview = submit_chunk(arm, req)
    assert not arm._traj_playing and not preview["executed"]
    segments = preview["output"]["segments"]
    assert [(s["start_s"], s["end_s"]) for s in segments] == [(0, .1), (.1, .6), (.6, 1.1)]
    assert segments[1]["joints"][6] == .45
    req.input.preview = False
    result = submit_chunk(arm, req)
    assert result["executed"] and arm._traj_playing
    deadline = time.monotonic() + 3
    while arm._traj_playing and time.monotonic() < deadline:
        time.sleep(.02)
    assert arm.telemetry()["waypoints"]["completed_chunk"] == result["output"]["id"]
    assert arm.waypoints == original and arm.joints[6].q_des == .55


@pytest.mark.parametrize("bad", [
    {"at_s":1,"preset":"fold"}, {"at_s":2,"joints":[0]*6},
    {"at_s":2,"joints":[40]*7}, {"at_s":2,"gripper":1.1},
    {"at_s":2,"gripper":0,"hold":True}, {"at_s":2,"hold":True,"unknown":1},
    {"at_s":1.01,"preset":"ready"}, {"at_s":float("inf"),"hold":True},
])
def test_bad_chunks_atomic(arm, bad):
    from b601_studio.backend.taichu_control import ChunkRequest, submit_chunk
    with pytest.raises(ValueError):
        submit_chunk(arm, ChunkRequest(backend=arm.bus.stats()["backend"],virtual=True,
                     input=dict(frames=[dict(at_s=1,gripper=.5),bad])))
    assert not arm._traj_playing and not arm._active_motion


def test_chunk_model_route(arm, monkeypatch):
    plan = dict(skill="action_chunk", args={"preview": True, "frames":[dict(at_s=3,preset="ready")]})
    monkeypatch.setattr(taichu.TaichuModel,"complete",lambda *a, **kw:json.dumps(plan))
    result = run_control(arm, command(arm))
    assert not result["executed"] and result["tool"] == "tool:action_chunk"
    assert len(result["output"]["segments"][0]["joints"]) == 7


def test_chunk_preview_while_locked_does_not_enable(arm):
    from b601_studio.backend.taichu_control import ChunkRequest, submit_chunk
    arm.emergency_stop("test")
    req = ChunkRequest(backend=arm.bus.stats()["backend"], virtual=True,
                       input=dict(preview=True,frames=[dict(at_s=5,preset="home")]))
    assert not submit_chunk(arm, req)["output"]["started"]
    req.input.preview = False
    with pytest.raises(PermissionError):
        submit_chunk(arm, req)
    assert arm.estop_active and not arm._traj_playing

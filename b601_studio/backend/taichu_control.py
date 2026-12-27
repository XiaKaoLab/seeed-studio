# Bind one Taichu Harness instruction to the selected Studio arm.
# Created on 2026-12-25, updated 2026-12-25.
import math
import json
import threading
import time

from pydantic import BaseModel, Field

from .config import PRESET_POSES
from .action_chunk import ActionChunk, play_chunk
from .llm_harness import ALLOWED_SKILLS, EmbodiedLLMHarness
from .model_profiles import select_model


ARM_ACTIONS = ("move_preset", "gripper", "move_cartesian", "estop")
IDENTITY = (
    "你就是 B601 机械臂，用第一人称中文与操作者交流。相机是你的眼睛，夹爪是你的手。"
    "Body 是你此刻的本体感知。只引用本轮提供的画面、测量值和工具回执。"
    "结合当前任务给出一小段自然的公开状态说明。动作任务中选一个相关关节及其实际角度，"
    "描述你在画面里看见的目标和位置，再说你即将做什么。只描述与本次任务相关的信息。"
    "没有图像时不能声称看见目标。仿真坐标来自场景，不能当成实机测量值。"
    "发出动作前用将来时，只有反馈确认才能说已经完成。回答日常问题无需罗列关节。"
)


def body_context(state, has_frame):
    virtual = state["bus"]["virtual"]
    body = {
        "环境": "仿真" if virtual else "实机",
        "模式": state["mode"],
        "反馈连接": state["bus"]["connected"],
        "关节角度_deg": {f"J{i}": round(math.degrees(j["q_actual"]), 1)
                       for i, j in enumerate(state["joints"][:6], 1)},
        "夹爪反馈": round(state["joints"][6]["q_actual"], 3),
        "末端基座坐标_mm": [round(v * 1000, 1) for v in state["tcp"]["xyz"]],
        "tool:camera": ("仿真视图" if virtual else "D415 RGB") if has_frame else "未读取",
    }
    if virtual:
        body["方块基座坐标_mm"] = [round(v * 1000, 1) for v in state["pbvs"]["object_xyz_m"]]
        body["抓持反馈"] = state["pbvs"]["grasped"]
        body["执行阶段"] = state["pbvs"]["phase"]
    return "\nBody: " + json.dumps(body, ensure_ascii=False)


def tool_catalog(virtual):
    return [
        {"name":"tool:camera", "source":"仿真视图" if virtual else "D415 RGB",
         "description":"读取一帧并回答问题，不下发动作。"},
        {"name":"tool:action_chunk", "description":"按相对秒数规划或播放七轴动作块。J1–J6 用弧度，夹爪开度 0–1。",
         "inputSchema": ActionChunk.model_json_schema(),
         "example":{"start_s":0,"frames":[{"at_s":2,"preset":"ready"},{"at_s":4,"preset":"home"}],"preview":True}},
        {"name":"tool:control_arm", "description":"通过 Harness 向当前机械臂下发一个动作。",
         "skills":[{"name":key, "description":"夹爪开度 0 为闭合，1 为打开" if key=="gripper" else desc,
                    "available":key in ARM_ACTIONS or (virtual and key=="pbvs_pick_place")}
                   for key,desc in ALLOWED_SKILLS.items() if key not in ("done","ask_user")]},
    ]


class ControlRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=600)
    backend: str
    virtual: bool
    model: str = Field(default="jack", max_length=64)
    history: str = Field(default="", max_length=1600)
    chat_only: bool = False


class TaichuHarness(EmbodiedLLMHarness):
    system_prompt = (
        '你是B601机械臂。只输出单行JSON {"summary":"第一人称观察和意图","skill":"技能名","args":{}}。'
        '只执行最新明确任务，不猜坐标，未执行不说完成，无图不声称看见。'
        '技能和args：move_preset{"preset":"home"}(home待机/ready前探/upright竖直/fold收纳)，'
        'gripper{"value":0.5}开度0闭1开，move_cartesian{"xyz_m":[x,y,z]}米，estop{}急停。'
        '按时间分段用action_chunk{"start_s":0,"frames":[{"at_s":2,"preset":"ready"},{"at_s":4,"preset":"home"}]}，'
        'at_s是累计秒数，仅规划时加preview:true。'
        '问答用done，不明确或不支持用ask_user，二者args为{"message":"中文回答"}。'
    )

    def format_instruction(self, instruction, state, step_idx, trace):
        return f"RobotState:见Body\n任务：{instruction}"

    def validate_plan(self, plan, state):
        if plan.get("skill") == "action_chunk":
            args = plan.get("args")
            ActionChunk.model_validate(args)
            return "action_chunk", args
        return super().validate_plan(plan, state)

    def __init__(self, controller, request):
        super().__init__(select_model(request.model))
        with controller._lock:
            self.bus = controller.bus
            self.enabled_at = controller.safety._active_since
            if request.backend != self.bus.stats()["backend"] or request.virtual != self.bus.is_virtual:
                raise PermissionError("连接目标已变化，请按当前状态重新下达指令")
            if not request.chat_only:
                self.check_ready(controller)
            self.targets = tuple(j.q_des for j in controller.joints)
            self.object_xyz = list(controller._pbvs_object_xyz_m)
            self.body = body_context(controller.telemetry(), bool(getattr(request, "jpeg", None)))
            self.system_prompt += self.body + "\n"
            if self.bus.is_virtual:
                self.system_prompt += '仿真找方块并夹取用pbvs_pick_place{"hold":true}，明确要求搬运放置才用{"hold":false}。'
            self.system_prompt += '动作summary以J2实测角度开头，简述目标与意图，限25字，省略坐标和技能名。'

    def check_ready(self, ctrl):
        if ctrl.bus is not self.bus or not self.bus.is_connected or self.enabled_at != ctrl.safety._active_since:
            raise PermissionError("总线或使能状态已变化，本次指令已取消")
        if (ctrl.estop_active or ctrl.mode.value != "MIT_JOINT" or self.enabled_at is None
                or ctrl.safety.last_trip_reason or ctrl.safety.feedback_timeout(time.monotonic())
                or not all(j.motor_mode == "RUN" and not j.faults for j in ctrl.joints)):
            raise PermissionError("请检查七轴反馈，太初需要已使能的 MIT 模式")
        if ctrl._active_motion or ctrl._traj_playing or ctrl._policy_active or ctrl._dynamic_grasp_active:
            raise PermissionError("机械臂正在执行任务，请等待结束")

    def dispatch(self, controller, skill, args):
        # No controller lock is held during the network call.
        with controller._lock:
            if getattr(self, "cancelled", None) and self.cancelled.is_set():
                raise PermissionError("对话已中断")
            self.check_ready(controller)
            if tuple(j.q_des for j in controller.joints) != self.targets:
                raise PermissionError("推理期间目标已调整，本次指令已取消")
            if skill == "action_chunk":
                return play_chunk(controller, args)
            if skill not in ARM_ACTIONS and not (skill == "pbvs_pick_place" and self.bus.is_virtual):
                raise ValueError("当前目标不支持该技能")
            if skill == "move_preset":
                valid = set(args) == {"preset"} and args["preset"] in PRESET_POSES
            elif skill == "gripper":
                val = args.get("value")
                valid = set(args) == {"value"} and type(val) in (float, int) and 0 <= val <= 1
            elif skill == "move_cartesian":
                valid = set(args) == {"xyz_m"} and all(type(v) in (float, int) and math.isfinite(v) for v in args["xyz_m"])
            elif skill == "pbvs_pick_place":
                valid = self.bus.is_virtual and (not args or (set(args) == {"hold"} and type(args["hold"]) is bool))
                if math.dist(self.object_xyz, controller._pbvs_object_xyz_m) > 0.005:
                    raise PermissionError("方块位置已改变，请重新观察")
                if valid and args.get("hold", True):
                    args["hold"] = True
                    return {"ok": True, "result": controller.execute_pbvs_pick_place(hold_after_lift=True)}
            else:
                valid = skill == "estop" and not args
            if not valid:
                raise ValueError("当前目标不支持该技能或参数无效")
            return super().dispatch(controller, skill, args)


_busy = threading.Lock()


class ChunkRequest(BaseModel):
    backend: str
    virtual: bool
    input: ActionChunk


def submit_chunk(controller, request: ChunkRequest):
    if not _busy.acquire(blocking=False):
        raise PermissionError("上一条指令仍在处理中")
    try:
        args = request.input.model_dump(exclude_unset=True)
        if request.input.preview:
            with controller._lock:
                if request.backend != controller.bus.stats()["backend"] or request.virtual != controller.bus.is_virtual:
                    raise PermissionError("连接目标已变化，请重新预览")
                output = play_chunk(controller, args)
        else:
            req = ControlRequest(prompt="tool:action_chunk", backend=request.backend, virtual=request.virtual)
            harness = TaichuHarness(controller, req)
            output = harness.dispatch(controller, "action_chunk", args)
        return dict(tool="tool:action_chunk", skill="action_chunk", args=args, output=output,
                    executed=output["started"], backend=request.backend, llm_ms=0, fast_path=True)
    finally:
        _busy.release()


def run_control(controller, request: ControlRequest, wrap=None, cancelled=None):
    if not request.prompt.strip():
        raise ValueError("请输入动作")
    if not _busy.acquire(blocking=False):
        raise PermissionError("太初正在处理上一条指令")
    try:
        harness = TaichuHarness(controller, request)
        if wrap:
            harness.llm = wrap(harness.llm)
            harness.cancelled = cancelled
        prompt = request.prompt.strip()
        if request.history:
            prompt = f"历史对话（仅供参考，不重复执行）\n{request.history}\n最新输入：{prompt}"
        if request.chat_only:
            answer = harness.llm.complete(IDENTITY + harness.body + "\n本轮只对话，不执行动作。", prompt,
                                          image_b64=getattr(request, "jpeg", None))
            return dict(model=harness.llm.name, backend=request.backend, skill="done",
                        args={"message":answer}, executed=False, fast_path=False)
        result = harness.run(prompt, controller, image_b64=getattr(request, "jpeg", None),
                             max_steps=1, fast_path=False)
        step = result["steps"][0]
        if step["skill"] == "action_chunk":
            output = step["result"]
            return dict(tool="tool:action_chunk", skill="action_chunk", args=step["args"], output=output,
                        executed=output["started"], backend=request.backend, llm_ms=step["llm_ms"], fast_path=False)
        return {"model": result["model"], "backend": request.backend, "tool":"tool:control_arm" if step["executed"] else None,
                **{key: step[key] for key in ("skill", "args", "executed", "llm_ms", "fast_path")}}
    finally:
        _busy.release()

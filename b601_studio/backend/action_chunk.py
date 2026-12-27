# Compile timed Harness keyframes into the existing Studio trajectory format.
# Created on 2026-12-25, updated 2026-12-25.
import math
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .collision import compute_min_quintic_duration_s
from .config import PRESET_POSES


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    at_s: float = Field(gt=0)
    preset: Literal["home", "ready", "fold", "upright"] | None = None
    joints: list[float] | None = Field(default=None, min_length=7, max_length=7)
    gripper: float | None = Field(default=None, ge=0, le=1)
    hold: bool = False


class ActionChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    start_s: float = Field(default=0, ge=0)
    frames: list[Frame] = Field(min_length=1, max_length=32)
    preview: bool = False


def play_chunk(controller, args):
    """Called under the Harness dispatch lock after checking the bound arm."""
    from .controller import Waypoint

    chunk = ActionChunk.model_validate(args)
    q = [j.q_actual for j in controller.joints]
    previous = chunk.start_s
    segments = []
    uid = uuid.uuid4().hex[:10]
    if previous:
        segments.append(dict(start_s=0, end_s=previous, joints=q, name="等待开始"))
    for index, frame in enumerate(chunk.frames, 1):
        if frame.at_s <= previous:
            raise ValueError("动作块时间必须从 start_s 开始严格递增")
        if frame.hold and (frame.preset or frame.joints or frame.gripper is not None):
            raise ValueError("保持段不能同时指定新目标")
        if frame.joints and (frame.preset or frame.gripper is not None):
            raise ValueError("七轴目标不能与预设或夹爪参数混用")
        if not (frame.joints or frame.preset or frame.hold or frame.gripper is not None):
            raise ValueError("动作块缺少目标")
        target = list(PRESET_POSES[frame.preset]["joints"] if frame.preset else frame.joints or q)
        if frame.gripper is not None:
            target[6] = frame.gripper
        for axis, (joint, value) in enumerate(zip(controller.joints, target), 1):
            lo, hi = controller.safety.soft_limits(joint.spec)
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"第 {index} 段 J{axis} 超出软限位")
        minimum = compute_min_quintic_duration_s(q, target, controller.safety.limits.max_joint_vel)
        if not frame.hold and frame.at_s - previous + 1e-9 < minimum:
            raise ValueError(f"第 {index} 段至少需要 {minimum:.3f} 秒，请延长时间")
        name = PRESET_POSES[frame.preset]["name"] if frame.preset else (
            "保持" if frame.hold else "七轴位姿" if frame.joints else "调节夹爪")
        segments.append(dict(start_s=previous, end_s=frame.at_s, joints=target, name=name))
        previous, q = frame.at_s, target

    if not chunk.preview:
        if controller._traj_playing or controller._active_motion:
            raise RuntimeError("请等待当前轨迹完成")
        # Keep user-recorded waypoints intact. Playback uses its own buffer.
        points = [Waypoint(id=f"{uid}-{i}", name=s["name"], joints=s["joints"],
                           duration=s["end_s"] - s["start_s"]) for i, s in enumerate(segments)]
        controller.play_trajectory(loop=False, transient=points)
    return dict(id=uid, start_s=chunk.start_s, end_s=previous, segments=segments, started=not chunk.preview)

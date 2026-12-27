// Joint controls and isolated calibration preview.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
import { useState } from "react";
import CalibrationPoses from "./CalibrationPoses.jsx";
import { apiPost } from "../api.js";
import {
  IconArrowUp,
  IconArrowUpRight,
  IconFeather,
  IconHome,
  IconMinimize,
  IconPower,
  IconSliders,
  IconTarget,
} from "./Icons.jsx";

const RAD2DEG = 180 / Math.PI;
const DEG2RAD = Math.PI / 180;

const PRESET_ICONS = {
  home: { Icon: IconHome, short: "待机", keyHint: "H" },
  ready: { Icon: IconArrowUpRight, short: "前探" },
  upright: { Icon: IconArrowUp, short: "竖直" },
  fold: { Icon: IconMinimize, short: "折叠" },
};

function JointCard({ joint, onMitChange, onToast }) {
  const [expanded, setExpanded] = useState(false);
  const [dragAngle, setDragAngle] = useState(null);
  const [dragKp, setDragKp] = useState(null);
  const [dragKd, setDragKd] = useState(null);

  const minVal = joint.is_gripper ? 0 : Math.round(joint.lower * RAD2DEG);
  const maxVal = joint.is_gripper ? 100 : Math.round(joint.upper * RAD2DEG);
  const sliderVal =
    dragAngle !== null
      ? dragAngle
      : joint.is_gripper
        ? Number((joint.q_des * 100).toFixed(1))
        : Number((joint.q_des * RAD2DEG).toFixed(1));

  const kpVal = dragKp !== null ? dragKp : joint.kp;
  const kdVal = dragKd !== null ? dragKd : joint.kd;
  const maxKp = joint.max_kp ?? (joint.model === "rs-06" ? 108 : 36);
  const maxKd = joint.model === "rs-06" ? 12 : 4;
  const hasFault = joint.faults && joint.faults.length > 0;
  const isRun = joint.motor_mode === "RUN";

  const displayAngle = joint.is_gripper
    ? `${(joint.q_actual * 100).toFixed(1)} mm`
    : `${(joint.q_actual * RAD2DEG).toFixed(1)}°`;

  async function handleZero() {
    if (
      !window.confirm(
        `确认将 ID ${joint.can_id} (${joint.label}) 设为机械零点？\n仅允许在失能 (RESET) 状态下执行。`
      )
    ) {
      return;
    }
    try {
      await apiPost(`/api/joints/${joint.can_id}/zero`);
      onToast(`ID ${joint.can_id} 已设零`);
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleToggleMotor() {
    try {
      if (isRun) {
        await apiPost(`/api/joints/${joint.can_id}/disable`);
        onToast(`J${joint.can_id} 回报 RESET，机械停稳未验证`);
      } else {
        await apiPost(`/api/joints/${joint.can_id}/enable`);
        onToast(`ID ${joint.can_id} 已使能`);
      }
    } catch (err) {
      onToast(err.message);
    }
  }

  return (
    <div className={`joint-item ${hasFault ? "has-fault" : ""}`}>
      <div className="joint-top">
        <div className="joint-title">
          <span className="joint-code mono">J{joint.can_id}</span>
          <span>{joint.label.replace(/^J\d\s*/, "")}</span>
          <span className="joint-id-tag">{joint.model.toUpperCase()}</span>
        </div>
        <div className="joint-right">
          <span className="joint-angle mono">{displayAngle}</span>
          <button
            type="button"
            className={`mit-toggle ${expanded ? "open" : ""}`}
            title="展开 MIT Kp/Kd 参数与单轴操作"
            onClick={() => setExpanded((v) => !v)}
          >
            <IconSliders size={12} />
          </button>
        </div>
      </div>

      <input
        type="range"
        min={minVal}
        max={maxVal}
        step="0.5"
        value={sliderVal}
        style={{ "--pct": `${Math.max(0, Math.min(100, ((sliderVal - minVal) / (maxVal - minVal || 1)) * 100))}%` }}
        onPointerDown={() => setDragAngle(sliderVal)}
        onPointerUp={() => setDragAngle(null)}
        onBlur={() => setDragAngle(null)}
        onChange={(e) => {
          const val = parseFloat(e.target.value);
          setDragAngle(val);
          const qDes = joint.is_gripper ? val / 100.0 : val * DEG2RAD;
          onMitChange(joint.can_id, { q_des: qDes });
        }}
      />

      <div className="joint-sub-telemetry mono">
        <span title="实测力矩">
          τ {joint.tau_actual >= 0 ? "+" : ""}
          {joint.tau_actual.toFixed(2)}
        </span>
        <span title={joint.is_gripper ? "电机状态" : "重力力矩"}>
          {joint.is_gripper
            ? joint.motor_mode
            : `τg ${joint.tau_g >= 0 ? "+" : ""}${joint.tau_g.toFixed(2)}`}
        </span>
        <span>{joint.temperature.toFixed(1)}°C</span>
      </div>

      {expanded && (
        <div className="joint-mit-detail open">
          <div className="mit-gain-grid">
            <div className="mit-input-group">
              <label>
                <span>Kp</span>
                <span className="mono">{Number(kpVal).toFixed(0)}</span>
              </label>
              <input
                type="range"
                min="0"
                max={maxKp}
                step="1"
                value={kpVal}
                style={{ "--pct": `${Math.max(0, Math.min(100, (kpVal / (maxKp || 1)) * 100))}%` }}
                onPointerDown={() => setDragKp(kpVal)}
                onPointerUp={() => setDragKp(null)}
                onChange={(e) => {
                  const kp = parseFloat(e.target.value);
                  setDragKp(kp);
                  onMitChange(joint.can_id, { kp });
                }}
              />
            </div>
            <div className="mit-input-group">
              <label>
                <span>Kd</span>
                <span className="mono">{Number(kdVal).toFixed(1)}</span>
              </label>
              <input
                type="range"
                min="0"
                max={maxKd}
                step="0.1"
                value={kdVal}
                style={{ "--pct": `${Math.max(0, Math.min(100, (kdVal / (maxKd || 1)) * 100))}%` }}
                onPointerDown={() => setDragKd(kdVal)}
                onPointerUp={() => setDragKd(null)}
                onChange={(e) => {
                  const kd = parseFloat(e.target.value);
                  setDragKd(kd);
                  onMitChange(joint.can_id, { kd });
                }}
              />
            </div>
          </div>
          <div className="mit-actions">
            <button
              type="button"
              className="btn btn-icon-label btn-subtle btn-sm"
              title="将当前位置设为机械零点 (仅失能态)"
              onClick={handleZero}
            >
              <IconTarget size={13} />
              <span>设零</span>
            </button>
            <button
              type="button"
              className={`btn btn-icon-label btn-subtle btn-sm ${isRun ? "active-state" : ""}`}
              onClick={handleToggleMotor}
            >
              <IconPower size={13} />
              <span>{isRun ? "失能" : "使能"}</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default function JointMitPanel({ urdf, presets, telemetry, onMitChange, onToast }) {
  const joints = telemetry?.joints ?? [];
  const gravFf = telemetry?.gravity?.feedforward ?? true;

  async function handlePreset(key, info) {
    try {
      await apiPost(`/api/move/preset/${key}`);
      onToast(`前往「${info.name}」`);
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleGravFfToggle() {
    const next = !gravFf;
    await apiPost("/api/gravity", { feedforward: next });
    onToast(next ? "重力前馈：开" : "重力前馈：关");
  }

  return (
    <section className="panel-view active">
      <div className="section-head">
        <h2>关节</h2>
        <button
          type="button"
          className={`chip-toggle ${gravFf ? "active" : ""}`}
          title="切换解析重力前馈 τg(q) (快捷键 G)"
          onClick={handleGravFfToggle}
        >
          <IconFeather size={13} />
          <span>重力前馈</span>
          <kbd className="kbd-mini">G</kbd>
        </button>
      </div>

      <div className="preset-row">
        {Object.entries(presets).map(([key, info]) => {
          const meta = PRESET_ICONS[key] ?? { Icon: IconTarget, short: info.name };
          const IconComp = meta.Icon;
          return (
            <button
              key={key}
              type="button"
              className="preset-btn"
              title={`${info.name}${meta.keyHint ? ` (快捷键 ${meta.keyHint})` : ""} — ${info.description}`}
              onClick={() => handlePreset(key, info)}
            >
              <IconComp size={14} />
              <span>{meta.short}</span>
            </button>
          );
        })}
      </div>

      {urdf && telemetry?.bus?.virtual === true && !telemetry.estop &&
        <CalibrationPoses urdf={urdf} />}
      <div className="joint-list">
        {joints.map((j) => (
          <JointCard key={j.can_id} joint={j} onMitChange={onMitChange} onToast={onToast} />
        ))}
      </div>
    </section>
  );
}

// Virtual multibody selection, gravity compensation and external pushes.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
import { useState } from "react";
import { apiPost } from "../api.js";
import { IconArrowDown, IconArrowUp, IconBookmark } from "./Icons.jsx";

const NUDGE_ACTIONS = [
  { id: 2, tau: -3.5, label: "J2", dir: "up" },
  { id: 2, tau: 3.5, label: "J2", dir: "down" },
  { id: 3, tau: 2.8, label: "J3", dir: "up" },
  { id: 3, tau: -2.8, label: "J3", dir: "down" },
];

export default function GravityCompPanel({ telemetry, onToast, offline }) {
  const [switching, setSwitching] = useState(false);
  const coupled = telemetry?.gravity?.coupled === true;
  const available = telemetry?.gravity?.coupled_available === true;

  async function switchDynamics() {
    setSwitching(true);
    try {
      const result = await apiPost("/api/gravity", { coupled: !coupled });
      onToast(result.coupled ? "已启用六轴耦合动力学" : "已切回独立轴仿真");
    } catch (err) {
      onToast(err.message);
    } finally {
      setSwitching(false);
    }
  }

  const [gainDraft, setGainDraft] = useState(null);
  const gain = gainDraft !== null ? gainDraft : (telemetry?.gravity?.gain ?? 1.0);
  const armJoints = (telemetry?.joints ?? []).slice(0, 6);

  async function handleGainChange(val) {
    setGainDraft(val);
    await apiPost("/api/gravity", { gain: val });
  }

  async function handleNudge(canId, torqueNm) {
    try {
      await apiPost("/api/sim/nudge", { can_id: canId, torque_nm: torqueNm, duration: 0.35 });
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleRecord() {
    await apiPost("/api/waypoints/record", { duration: 1.8 });
    onToast("已记录路点");
  }

  return (
    <section className="panel-view active">
      <div className="section-head">
        <h2>零重力</h2>
        <span className="status-pill mono">Kp = 0</span>
      </div>

      {telemetry?.bus?.virtual && (
        <div className="control-block">
          <div className="section-subhead">
            <span>仿真动力学</span>
            <span className="mono">{coupled ? "6 × 6" : "独立轴"}</span>
          </div>
          <button
            type="button"
            className={`btn full-width ${coupled ? "btn-primary" : "btn-subtle"}`}
            disabled={offline || switching || !available}
            aria-pressed={coupled}
            title="六轴共享质量矩阵，夹爪开度参与惯量计算。轻推 J2 可观察其他轴的响应。"
            onClick={switchDynamics}
          >
            {!available ? "耦合内核未加载" : switching ? "切换中" : coupled ? "六轴耦合已开启 · 切回独立轴" : "开启六轴耦合"}
          </button>
        </div>
      )}

      <div className="control-block">
        <div className="slider-field">
          <div className="slider-head">
            <span>补偿系数 α</span>
            <strong className="mono">{Number(gain).toFixed(2)}</strong>
          </div>
          <input
            type="range"
            min="0"
            max="1.4"
            step="0.02"
            value={gain}
            style={{ "--pct": `${Math.max(0, Math.min(100, (gain / 1.4) * 100))}%` }}
            onPointerUp={() => setGainDraft(null)}
            onBlur={() => setGainDraft(null)}
            onChange={(e) => handleGainChange(parseFloat(e.target.value))}
          />
          <div className="range-caption mono">
            <span>0.0</span>
            <span>1.0 平衡</span>
            <span>1.4</span>
          </div>
        </div>
      </div>

      <div className="control-block">
        <div className="section-subhead">
          <span>虚拟轻推</span>
          <span className="muted mono">±Nm</span>
        </div>
        <div className="nudge-grid">
          {NUDGE_ACTIONS.map((a) => (
            <button
              key={`${a.id}-${a.tau}`}
              type="button"
              className="btn btn-icon-label btn-subtle"
              onClick={() => handleNudge(a.id, a.tau)}
            >
              {a.dir === "up" ? <IconArrowUp size={13} /> : <IconArrowDown size={13} />}
              <span className="mono">{a.label}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="control-block">
        <div className="section-subhead">
          <span className="mono">τg(q)</span>
          <span className="muted mono">Nm</span>
        </div>
        <div className="grav-bars">
          {armJoints.map((j) => {
            const pct = Math.min(50, (Math.abs(j.tau_g) / 14.0) * 50);
            const left = j.tau_g >= 0 ? "50%" : `${50 - pct}%`;
            return (
              <div className="grav-bar-row mono" key={j.can_id}>
                <span>J{j.can_id}</span>
                <div className="grav-track">
                  <div className="grav-mid" />
                  <div className="grav-fill" style={{ left, width: `${pct}%` }} />
                </div>
                <span style={{ textAlign: "right" }}>
                  {j.tau_g >= 0 ? "+" : ""}
                  {j.tau_g.toFixed(2)}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <button
        type="button"
        className="btn btn-icon-label btn-primary full-width"
        title="记录当前姿态为路点 (快捷键 K)"
        onClick={handleRecord}
      >
        <IconBookmark size={14} />
        <span>记录路点</span>
        <kbd className="kbd-mini kbd-dark">K</kbd>
      </button>
    </section>
  );
}

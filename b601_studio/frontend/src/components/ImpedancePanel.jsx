import { useState } from "react";
import { apiPost } from "../api.js";
import { IconArrowDown, IconArrowUp, IconShield, IconZap } from "./Icons.jsx";

const STIFFNESS_PRESETS = [
  { label: "柔顺", k: 90, d: 14 },
  { label: "均衡", k: 240, d: 22 },
  { label: "刚性", k: 440, d: 34 },
];

const WRENCH_POKES = [
  { label: "+X", f: [18, 0, 0] },
  { label: "-X", f: [-18, 0, 0] },
  { label: "+Y", f: [0, 18, 0] },
  { label: "-Y", f: [0, -18, 0] },
  { label: "+Z", f: [0, 0, 18] },
  { label: "-Z", f: [0, 0, -18] },
];

export default function ImpedancePanel({ telemetry, onToast }) {
  const [kDraft, setKDraft] = useState(null);
  const [dDraft, setDDraft] = useState(null);
  const [zDraft, setZDraft] = useState(null);
  const [zetaDraft, setZetaDraft] = useState(null);
  const [intDraft, setIntDraft] = useState(null);

  const imp = telemetry?.impedance;
  const gmo = telemetry?.gmo;
  const safety = telemetry?.safety;

  const kVal = kDraft !== null ? kDraft : (imp?.stiffness_n_m?.[0] ?? 240);
  const dVal = dDraft !== null ? dDraft : (imp?.damping_ns_m?.[0] ?? 22);
  const compliantOn = imp?.compliant_enabled ?? true;
  const zetaVal = zetaDraft !== null ? zetaDraft : (imp?.damping_ratio ?? 0.8);
  const intVal = intDraft !== null ? intDraft : (imp?.int_scale ?? 0.85);
  const dCart = imp?.directional_damping ?? [0, 0, 0, 0, 0, 0];
  const tauInt = imp?.tau_int_nm ?? [0, 0, 0, 0, 0, 0];
  const tauIntNorm = Math.hypot(...tauInt);
  const [fx, fy, fz] = gmo?.enabled ? (gmo.f_ext_n ?? [0, 0, 0]) : (imp?.tcp_force_est_n ?? [0, 0, 0]);

  const zFenceOn = safety?.z_fence_enabled ?? true;
  const zMinMm = zDraft !== null ? zDraft : (safety?.table_z_min_mm ?? 40);
  const colOn = safety?.collision_guard_enabled ?? true;
  const colReflex = safety?.collision_reflex ?? "GRAVITY_COMP";

  async function updateImpedance(k, d) {
    await apiPost("/api/impedance", {
      stiffness_n_m: [k, k, k],
      damping_ns_m: [d, d, d],
    });
  }

  async function patchImpedance(patch, toastMsg) {
    try {
      await apiPost("/api/impedance", patch);
      if (toastMsg) onToast(toastMsg);
    } catch (err) {
      onToast(err.message);
    }
  }

  async function zeroGmo() {
    try {
      await apiPost("/api/gmo/zero");
      onToast("GMO 静止外力零偏已归零");
    } catch (err) {
      onToast(err.message);
    }
  }

  async function poke(forceVec, label, duration = 0.45) {
    try {
      await apiPost("/api/sim/wrench", { force_xyz_n: forceVec, duration_s: duration });
      onToast(`施加虚拟外力 ${label}`);
    } catch (err) {
      onToast(err.message);
    }
  }

  async function updateGuards(patch) {
    try {
      await apiPost("/api/safety/guards", patch);
    } catch (err) {
      onToast(err.message);
    }
  }

  return (
    <section className="panel-view active">
      <div className="section-head">
        <h2>柔顺阻抗</h2>
        <span className="status-pill mono">
          F {Math.hypot(fx, fy, fz).toFixed(1)} N
        </span>
      </div>

      {/* Stiffness Presets */}
      <div className="preset-row" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>
        {STIFFNESS_PRESETS.map((p) => (
          <button
            key={p.label}
            type="button"
            className="preset-btn"
            onClick={() => {
              setKDraft(null);
              setDDraft(null);
              updateImpedance(p.k, p.d);
              onToast(`阻抗手感：${p.label} (K=${p.k})`);
            }}
          >
            <span>{p.label}</span>
            <span className="mono muted">{p.k}</span>
          </button>
        ))}
      </div>

      {/* Virtual Spring-Damper Sliders */}
      <div className="control-block">
        <div className="slider-field">
          <div className="slider-head">
            <span>虚拟刚度 K</span>
            <strong className="mono">{Number(kVal).toFixed(0)} N/m</strong>
          </div>
          <input
            type="range"
            min="20"
            max="550"
            step="5"
            value={kVal}
            style={{ "--pct": `${((kVal - 20) / 530) * 100}%` }}
            onPointerUp={() => setKDraft(null)}
            onBlur={() => setKDraft(null)}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              setKDraft(v);
              updateImpedance(v, dVal);
            }}
          />
        </div>
        <div className="slider-field">
          <div className="slider-head">
            <span>虚拟阻尼 D</span>
            <strong className="mono">{Number(dVal).toFixed(0)} N·s/m</strong>
          </div>
          <input
            type="range"
            min="2"
            max="60"
            step="1"
            value={dVal}
            style={{ "--pct": `${((dVal - 2) / 58) * 100}%` }}
            onPointerUp={() => setDDraft(null)}
            onBlur={() => setDDraft(null)}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              setDDraft(v);
              updateImpedance(kVal, v);
            }}
          />
        </div>
      </div>

      {/* Cholesky Anti-Chatter & Sub-mm Return Integrator */}
      <div className="control-block">
        <div className="section-subhead">
          <span>亚毫米防振阻抗</span>
          <button
            type="button"
            className={`chip-toggle ${compliantOn ? "active" : ""}`}
            title="Cholesky 方向等效质量临界阻尼 + 静摩擦死区辅助 + 接触门控有界微积分器"
            onClick={() =>
              patchImpedance(
                { compliant_enabled: !compliantOn },
                !compliantOn ? "已启用 Cholesky 防振阻抗" : "已切回基础弹簧阻尼"
              )
            }
          >
            <span>{compliantOn ? "Cholesky 防振" : "基础模式"}</span>
          </button>
        </div>
        {compliantOn && (
          <>
            <div className="slider-field">
              <div className="slider-head">
                <span>临界阻尼比 ζ</span>
                <strong className="mono">{Number(zetaVal).toFixed(2)}</strong>
              </div>
              <input
                type="range"
                min="0.35"
                max="1.4"
                step="0.05"
                value={zetaVal}
                style={{ "--pct": `${((zetaVal - 0.35) / 1.05) * 100}%` }}
                onPointerUp={() => setZetaDraft(null)}
                onBlur={() => setZetaDraft(null)}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  setZetaDraft(v);
                  patchImpedance({ damping_ratio: v });
                }}
              />
            </div>
            <div className="slider-field">
              <div className="slider-head">
                <span>死区微积分</span>
                <strong className="mono">
                  {Number(intVal).toFixed(2)} · |τᵢ| {tauIntNorm.toFixed(2)}
                </strong>
              </div>
              <input
                type="range"
                min="0"
                max="1.1"
                step="0.05"
                value={intVal}
                style={{ "--pct": `${(intVal / 1.1) * 100}%` }}
                onPointerUp={() => setIntDraft(null)}
                onBlur={() => setIntDraft(null)}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  setIntDraft(v);
                  patchImpedance({ int_scale: v });
                }}
              />
            </div>
            <div className="range-caption mono" title="方向等效质量临界阻尼（平动上限 25 / 腕部上限 0.80）">
              <span>D平 [{dCart.slice(0, 3).map((v) => Number(v).toFixed(1)).join(",")}]</span>
              <span>D腕 [{dCart.slice(3, 6).map((v) => Number(v).toFixed(2)).join(",")}]</span>
            </div>
          </>
        )}
      </div>

      {/* 3D Virtual TCP Force Poke */}
      <div className="control-block">
        <div className="section-subhead">
          <span>末端外力 (GMO)</span>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span className="mono muted">
              {fx >= 0 ? "+" : ""}
              {fx.toFixed(1)} / {fy >= 0 ? "+" : ""}
              {fy.toFixed(1)} / {fz >= 0 ? "+" : ""}
              {fz.toFixed(1)} N
            </span>
            <button type="button" className="chip-toggle" title="校准 GMO 静止零偏" onClick={zeroGmo}>
              归零
            </button>
          </div>
        </div>
        <div className="nudge-grid" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>
          {WRENCH_POKES.map((w) => (
            <button
              key={w.label}
              type="button"
              className="btn btn-icon-label btn-subtle btn-sm mono"
              onClick={() => poke(w.f, `${w.label} 18N`)}
            >
              {w.label.startsWith("+") ? <IconArrowUp size={12} /> : <IconArrowDown size={12} />}
              <span>{w.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Workspace Z-Fence & Collision Guard */}
      <div className="control-block">
        <div className="section-subhead">
          <span>桌面电子围栏</span>
          <button
            type="button"
            className={`chip-toggle ${zFenceOn ? "active" : ""}`}
            onClick={() => updateGuards({ z_fence_enabled: !zFenceOn })}
          >
            <IconShield size={12} />
            <span>{zFenceOn ? `Z ≥ ${Math.round(zMinMm)}mm` : "已关闭"}</span>
          </button>
        </div>
        <div className="slider-field">
          <input
            type="range"
            min="20"
            max="200"
            step="5"
            value={zMinMm}
            disabled={!zFenceOn}
            style={{ "--pct": `${((zMinMm - 20) / 180) * 100}%` }}
            onPointerUp={() => setZDraft(null)}
            onBlur={() => setZDraft(null)}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              setZDraft(v);
              updateGuards({ table_z_min_mm: v });
            }}
          />
        </div>
      </div>

      <div className="control-block">
        <div className="section-subhead">
          <span>碰撞检测</span>
          <button
            type="button"
            className={`chip-toggle ${colOn ? "active" : ""}`}
            onClick={() => updateGuards({ collision_guard_enabled: !colOn })}
          >
            <IconZap size={12} />
            <span>{colOn ? (colReflex === "GRAVITY_COMP" ? "柔顺泄力" : "立即急停") : "已关闭"}</span>
          </button>
        </div>
        <div className="btn-row">
          <button
            type="button"
            className={`btn btn-subtle btn-sm ${colReflex === "GRAVITY_COMP" ? "active-state" : ""}`}
            onClick={() => updateGuards({ collision_reflex: "GRAVITY_COMP" })}
          >
            泄力回弹
          </button>
          <button
            type="button"
            className={`btn btn-subtle btn-sm ${colReflex === "ESTOP" ? "warn-state" : ""}`}
            onClick={() => updateGuards({ collision_reflex: "ESTOP" })}
          >
            急停锁存
          </button>
        </div>
      </div>
    </section>
  );
}

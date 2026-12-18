import { useEffect, useRef, useState } from "react";
import { IconPlay, IconSquare } from "./Icons.jsx";

const RAD2DEG = 180 / Math.PI;
const MAX_POINTS = 180; // ~6 seconds at 30 Hz WS telemetry

const CHANNELS = [
  { id: "torque", label: "力矩 & 外力残差" },
  { id: "track", label: "位置跟踪" },
  { id: "latency", label: "200Hz 步耗 & 抖动" },
];

export default function ScopeView({ telemetry }) {
  const [channel, setChannel] = useState("torque");
  const [jointIdx, setJointIdx] = useState(1); // J2 default (highest gravity & dynamics)
  const [paused, setPaused] = useState(false);

  const canvasRef = useRef(null);
  const historyRef = useRef([]);

  // Push incoming telemetry frame into ring buffer
  useEffect(() => {
    if (!telemetry || paused) return;
    const j = telemetry.joints?.[jointIdx];
    if (!j) return;

    historyRef.current.push({
      qDes: j.q_des * RAD2DEG,
      qAct: j.q_actual * RAD2DEG,
      tauAct: j.tau_actual,
      tauG: j.tau_g,
      tauExt: j.tau_ext_nm ?? 0,
      stepMs: telemetry.perf?.step_compute_ms ?? 0,
      jitterMs: telemetry.perf?.cycle_jitter_p99_ms ?? 0,
    });
    if (historyRef.current.length > MAX_POINTS) {
      historyRef.current.shift();
    }
  }, [telemetry, jointIdx, paused]);

  // Clear history when switching joint so scale stays clean
  useEffect(() => {
    historyRef.current = [];
  }, [jointIdx]);

  // Draw HiDPI oscilloscope canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padL = 42;
    const padR = 10;
    const padT = 10;
    const padB = 18;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const pts = historyRef.current;

    // Determine Y bounds
    let yMin = -10;
    let yMax = 10;
    let series = [];
    let unit = "Nm";

    if (channel === "torque") {
      unit = "Nm";
      let peak = 6;
      for (const p of pts) {
        peak = Math.max(peak, Math.abs(p.tauAct), Math.abs(p.tauG), Math.abs(p.tauExt));
      }
      const lim = Math.ceil(peak * 1.25);
      yMin = -lim;
      yMax = lim;
      series = [
        { key: "tauG", color: "#8d948f", dash: [4, 3], width: 1.3 },
        { key: "tauAct", color: "#161917", dash: [], width: 1.7 },
        { key: "tauExt", color: "#c85a17", dash: [], width: 1.8 },
      ];
    } else if (channel === "track") {
      unit = "°";
      let lo = Infinity;
      let hi = -Infinity;
      for (const p of pts) {
        lo = Math.min(lo, p.qDes, p.qAct);
        hi = Math.max(hi, p.qDes, p.qAct);
      }
      if (!Number.isFinite(lo)) {
        lo = -30;
        hi = 90;
      }
      const span = Math.max(10, hi - lo);
      yMin = lo - span * 0.2;
      yMax = hi + span * 0.2;
      series = [
        { key: "qDes", color: "#8d948f", dash: [4, 3], width: 1.4 },
        { key: "qAct", color: "#4c7816", dash: [], width: 2.0 },
      ];
    } else {
      unit = "ms";
      yMin = 0;
      yMax = 2.4;
      for (const p of pts) {
        yMax = Math.max(yMax, p.stepMs * 1.25, p.jitterMs * 1.25);
      }
      series = [
        { key: "stepMs", color: "#4c7816", dash: [], width: 1.8 },
        { key: "jitterMs", color: "#2b6298", dash: [], width: 1.6 },
      ];
    }

    const toY = (v) => padT + ph - ((v - yMin) / (yMax - yMin || 1)) * ph;

    // Subtle horizontal grid & Y-axis ticks
    ctx.strokeStyle = "rgba(22, 25, 23, 0.08)";
    ctx.fillStyle = "#8d948f";
    ctx.font = "10px ui-monospace, monospace";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const val = yMax - frac * (yMax - yMin);
      const y = padT + frac * ph;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${val.toFixed(channel === "latency" ? 1 : 0)}`, 4, y + 3);
    }

    // 1.5 ms performance budget reference line in latency view
    if (channel === "latency" && 1.5 <= yMax) {
      const yBud = toY(1.5);
      ctx.save();
      ctx.strokeStyle = "rgba(200, 55, 45, 0.55)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, yBud);
      ctx.lineTo(w - padR, yBud);
      ctx.stroke();
      ctx.fillStyle = "#c8372d";
      ctx.fillText("1.5ms", w - padR - 36, yBud - 4);
      ctx.restore();
    }

    // Draw curves
    if (pts.length >= 2) {
      for (const s of series) {
        ctx.save();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width;
        ctx.setLineDash(s.dash);
        ctx.beginPath();
        for (let i = 0; i < pts.length; i++) {
          const x = padL + (i / (MAX_POINTS - 1)) * pw;
          const y = toY(pts[i][s.key]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    ctx.fillStyle = "#8d948f";
    ctx.fillText(unit, 4, h - 4);
    ctx.restore();
  }, [telemetry, channel, paused]);

  const latest = historyRef.current[historyRef.current.length - 1];

  return (
    <div className="lab-pane active scope-pane">
      <div className="lab-toolbar">
        <div className="btn-row">
          {CHANNELS.map((c) => (
            <button
              key={c.id}
              type="button"
              className={`btn btn-subtle btn-sm ${channel === c.id ? "active-state" : ""}`}
              onClick={() => setChannel(c.id)}
            >
              {c.label}
            </button>
          ))}
        </div>

        {channel !== "latency" && (
          <select
            className="scope-select mono"
            value={jointIdx}
            onChange={(e) => setJointIdx(Number(e.target.value))}
          >
            {[0, 1, 2, 3, 4, 5].map((i) => (
              <option key={i} value={i}>
                J{i + 1}
              </option>
            ))}
          </select>
        )}

        <button
          type="button"
          className="btn btn-icon-label btn-subtle btn-sm"
          onClick={() => setPaused((v) => !v)}
        >
          {paused ? <IconPlay size={12} /> : <IconSquare size={12} />}
          <span>{paused ? "继续" : "冻结"}</span>
        </button>

        <div className="scope-legend mono">
          {channel === "torque" && latest && (
            <>
              <span>τ {latest.tauAct.toFixed(2)}</span>
              <span style={{ color: "#8d948f" }}>τg {latest.tauG.toFixed(2)}</span>
              <span style={{ color: "#c85a17" }}>τext {latest.tauExt.toFixed(2)} Nm</span>
            </>
          )}
          {channel === "track" && latest && (
            <>
              <span style={{ color: "#8d948f" }}>目标 {latest.qDes.toFixed(1)}°</span>
              <span style={{ color: "#4c7816" }}>实测 {latest.qAct.toFixed(1)}°</span>
              <span>Δ {(latest.qDes - latest.qAct).toFixed(2)}°</span>
            </>
          )}
          {channel === "latency" && latest && (
            <>
              <span style={{ color: "#4c7816" }}>步耗 {latest.stepMs.toFixed(2)}ms</span>
              <span style={{ color: "#2b6298" }}>抖动 {latest.jitterMs.toFixed(2)}ms</span>
            </>
          )}
        </div>
      </div>

      <div className="scope-canvas-wrap">
        <canvas ref={canvasRef} className="scope-canvas" />
      </div>
    </div>
  );
}

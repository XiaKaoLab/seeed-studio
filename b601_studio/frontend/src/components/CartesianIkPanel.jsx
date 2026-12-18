import { useState } from "react";
import { IconLock, IconUnlock } from "./Icons.jsx";

const RAD2DEG = 180 / Math.PI;
const DEG2RAD = Math.PI / 180;

export default function CartesianIkPanel({ telemetry, onSendIk }) {
  const [draft, setDraft] = useState({});

  const tcp = telemetry?.tcp;
  const [tx, ty, tz] = tcp?.target_xyz ?? [0.407, 0, 0.471];
  const [tr, tp, tyw] = tcp?.target_rpy ?? [0, 0, 0];
  const lockOri = Boolean(tcp?.lock_orientation);
  const reachable = tcp?.reachable ?? true;
  const errMm = tcp?.error_mm ?? 0;

  const val = (key, fallback) => (draft[key] !== undefined ? draft[key] : fallback);
  const xMm = val("x", Math.round(tx * 1000));
  const yMm = val("y", Math.round(ty * 1000));
  const zMm = val("z", Math.round(tz * 1000));
  const rDeg = val("r", Math.round(tr * RAD2DEG));
  const pDeg = val("p", Math.round(tp * RAD2DEG));
  const ywDeg = val("yw", Math.round(tyw * RAD2DEG));
  const gripMm = val("grip", Math.round(telemetry?.gripper_opening_mm ?? 55));

  function updateField(key, numVal, overrideLock = lockOri) {
    const next = { ...draft, [key]: numVal };
    setDraft(next);
    const nx = (next.x ?? Math.round(tx * 1000)) / 1000;
    const ny = (next.y ?? Math.round(ty * 1000)) / 1000;
    const nz = (next.z ?? Math.round(tz * 1000)) / 1000;
    const nr = (next.r ?? Math.round(tr * RAD2DEG)) * DEG2RAD;
    const np = (next.p ?? Math.round(tp * RAD2DEG)) * DEG2RAD;
    const nyw = (next.yw ?? Math.round(tyw * RAD2DEG)) * DEG2RAD;
    const ng = (next.grip ?? Math.round(telemetry?.gripper_opening_mm ?? 55)) / 100.0;
    onSendIk([nx, ny, nz], overrideLock ? [nr, np, nyw] : null, overrideLock, ng);
  }

  function clearField(key) {
    setDraft((prev) => {
      const copy = { ...prev };
      delete copy[key];
      return copy;
    });
  }

  return (
    <section className="panel-view active">
      <div className="section-head">
        <h2>末端 IK</h2>
        <span className={`status-pill mono ${reachable ? "" : "warn"}`}>
          {reachable ? `OK · ${errMm.toFixed(1)}mm` : `超限 · ${errMm.toFixed(1)}mm`}
        </span>
      </div>

      <div className="control-block">
        {[
          { key: "x", label: "X", value: xMm, min: -550, max: 620 },
          { key: "y", label: "Y", value: yMm, min: -550, max: 550 },
          { key: "z", label: "Z", value: zMm, min: 40, max: 720 },
        ].map((axis) => (
          <div className="slider-field" key={axis.key}>
            <div className="slider-head">
              <span className="mono">{axis.label}</span>
              <strong className="mono">{axis.value} mm</strong>
            </div>
            <input
              type="range"
              min={axis.min}
              max={axis.max}
              step="1"
              value={axis.value}
              style={{ "--pct": `${Math.max(0, Math.min(100, ((axis.value - axis.min) / (axis.max - axis.min)) * 100))}%` }}
              onPointerUp={() => clearField(axis.key)}
              onBlur={() => clearField(axis.key)}
              onChange={(e) => updateField(axis.key, parseFloat(e.target.value))}
            />
          </div>
        ))}
      </div>

      <div className="control-block">
        <div className="section-subhead">
          <span className="mono">RPY</span>
          <button
            type="button"
            className={`chip-toggle ${lockOri ? "active" : ""}`}
            onClick={() => {
              const locked = !lockOri;
              onSendIk(
                [xMm / 1000, yMm / 1000, zMm / 1000],
                locked ? [rDeg * DEG2RAD, pDeg * DEG2RAD, ywDeg * DEG2RAD] : null,
                locked
              );
            }}
          >
            {lockOri ? <IconLock size={12} /> : <IconUnlock size={12} />}
            <span>{lockOri ? "姿态已锁" : "自由姿态"}</span>
          </button>
        </div>

        <div className={`rpy-group ${lockOri ? "" : "disabled"}`}>
          {[
            { key: "r", label: "R", value: rDeg },
            { key: "p", label: "P", value: pDeg },
            { key: "yw", label: "Y", value: ywDeg },
          ].map((rot) => (
            <div className="slider-field" key={rot.key}>
              <div className="slider-head">
                <span className="mono">{rot.label}</span>
                <strong className="mono">{rot.value}°</strong>
              </div>
              <input
                type="range"
                min="-180"
                max="180"
                step="1"
                value={rot.value}
                style={{ "--pct": `${Math.max(0, Math.min(100, ((rot.value + 180) / 360) * 100))}%` }}
                onPointerUp={() => clearField(rot.key)}
                onBlur={() => clearField(rot.key)}
                onChange={(e) => updateField(rot.key, parseFloat(e.target.value))}
              />
            </div>
          ))}
        </div>
      </div>

      <div className="control-block">
        <div className="slider-field">
          <div className="slider-head">
            <span>夹爪</span>
            <strong className="mono">{gripMm} mm</strong>
          </div>
          <input
            type="range"
            min="0"
            max="100"
            step="1"
            value={gripMm}
            style={{ "--pct": `${Math.max(0, Math.min(100, gripMm))}%` }}
            onPointerUp={() => clearField("grip")}
            onBlur={() => clearField("grip")}
            onChange={(e) => updateField("grip", parseFloat(e.target.value))}
          />
        </div>
      </div>
    </section>
  );
}

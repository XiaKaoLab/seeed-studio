// Stage 2 single-axis virtual rehearsal and calibration status.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
import { useCallback, useEffect, useState } from "react";
import { apiGet, apiPost } from "../api.js";
import { IconRadio, IconRefresh, IconShield, IconTarget } from "./Icons.jsx";

export default function CommissioningView({ telemetry, onToast }) {
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [stepDeg, setStepDeg] = useState(1);

  const refresh = useCallback(async () => {
    try {
      const data = await apiGet("/api/commissioning/status");
      setReport(data);
    } catch (err) {
      onToast(err.message);
    }
  }, [onToast]);

  useEffect(() => {
    setReport(null);
    refresh();
  }, [refresh, telemetry?.bus?.backend, telemetry?.estop]);

  async function handleScan() {
    setBusy(true);
    try {
      const res = await apiPost("/api/can/scan");
      const online = res.devices.filter((d) => d.online).length;
      onToast(`扫描完成：${online}/7 台在线`);
      await refresh();
    } catch (err) {
      onToast(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleTimeoutAudit(applyDefault) {
    setBusy(true);
    try {
      const res = await apiPost("/api/commissioning/timeout", {
        apply_safe_default: applyDefault,
        timeout_ms: 300,
      });
      setReport(res.report);
      onToast(applyDefault ? "已将 7 轴 canTimeout 设为 300 ms" : "已完成 7 轴固件超时核验");
    } catch (err) {
      onToast(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleJog(canId, deltaDeg) {
    try {
      await apiPost("/api/commissioning/jog", { can_id: canId, delta_deg: deltaDeg });
      onToast(`J${canId} 仿真点动 ${deltaDeg > 0 ? "+" : ""}${deltaDeg}${canId === 7 ? "%" : "°"}`);
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleJointCalib(canId, patch) {
    try {
      const next = await apiPost(`/api/commissioning/joint/${canId}`, patch);
      setReport(next);
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleSafeZero(canId) {
    if (
      !window.confirm(
        `确认对 ID ${canId} 执行失能并设零 (Type 6)？\n系统将先失能该轴，再发送机械设零帧。`
      )
    ) {
      return;
    }
    try {
      await apiPost(`/api/joints/${canId}/disable`);
      await apiPost(`/api/joints/${canId}/zero`);
      onToast(`ID ${canId} 已在失能态设零`);
      await refresh();
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleReset() {
    if (!window.confirm("确认重置 Stage 2 全部标定核验记录？")) return;
    const next = await apiPost("/api/commissioning/reset");
    setReport(next);
    onToast("已重置标定进度");
  }

  const jointModes = new Map((telemetry?.joints ?? []).map((j) => [j.can_id, j.motor_mode]));

  return (
    <div className="lab-pane active comm-pane">
      {/* Stage 2 Gate Chips + Toolbar */}
      <div className="comm-bar">
        <div className="comm-gates">
          <span className="status-pill mono warn"
            title="CAN 的 RESET 状态无法证明机械停稳或独立切断驱动。实机须由外部记录仪验证停机和复位。">
            {report?.evidence_scope === "simulation" ? "仿真演练" : "独立停机未验证"}
          </span>
          {(report?.gates ?? []).map((g) => (
            <span
              key={g.id}
              className={`gate-chip mono ${g.passed ? "passed" : ""}`}
              title={g.label}
            >
              {g.passed ? "✓" : "○"} {g.label.slice(0, 4)} {g.progress}
            </span>
          ))}
          {report && (
            <span className={`status-pill mono ${report.ready_for_stage3 ? "" : "warn"}`}>
              {report.ready_for_stage3
                ? "Stage 2 准出 ✓"
                : `Stage 2 · ${report.passed_count}/${report.total_gates}`}
            </span>
          )}
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn btn-icon-label btn-subtle btn-sm"
            disabled={busy}
            onClick={handleScan}
          >
            <IconRadio size={12} />
            <span>扫描</span>
          </button>
          <button
            type="button"
            className="btn btn-icon-label btn-subtle btn-sm"
            disabled={busy}
            title="将 7 轴固件 canTimeout (0x7028) 统一写入 300 ms 并回读校验"
            onClick={() => handleTimeoutAudit(true)}
          >
            <IconShield size={12} />
            <span>超时 300ms</span>
          </button>
          <button
            type="button"
            className="btn btn-icon-only btn-subtle btn-sm"
            title="重置标定状态"
            onClick={handleReset}
          >
            <IconRefresh size={12} />
          </button>
        </div>
      </div>

      {/* Per-Joint Commissioning Table */}
      <div className="can-table-wrap">
        <table className="can-table mono">
          <thead>
            <tr>
              <th>轴 / 型号</th>
              <th>UUID</th>
              <th>超时</th>
              <th>
                <label>仿真点动 · 500 ms{" "}
                  <select className="mono" aria-label="旋转关节点动幅度" value={stepDeg}
                    disabled={busy || !report?.jog_preview}
                    onChange={(e) => setStepDeg(Number(e.target.value))}>
                    <option value={1}>小幅 1°</option>
                    <option value={5}>中幅 5°</option>
                    <option value={10}>大幅 10°</option>
                  </select>
                </label>
              </th>
              <th>转向核对</th>
              <th>机械设零</th>
            </tr>
          </thead>
          <tbody>
            {(report?.joints ?? []).map((jc) => {
              const mode = jointModes.get(jc.can_id) ?? "UNKNOWN";
              const step = jc.can_id === 7 ? 0.5 : stepDeg;
              const tmoOk = jc.can_timeout_ms > 0 && jc.can_timeout_ms <= 500;
              return (
                <tr key={jc.can_id}>
                  <td>
                    <strong>J{jc.can_id}</strong> {jc.model.toUpperCase()}
                    <span className="muted"> ({mode})</span>
                  </td>
                  <td>{jc.uuid ? jc.uuid.slice(-8) : "—"}</td>
                  <td className={tmoOk ? "dir-tx" : "muted"}>
                    {jc.can_timeout_ms === 0 ? "0 · 未通过" : jc.can_timeout_ms != null ? `${jc.can_timeout_ms}ms` : "—"}
                  </td>
                  <td>
                    <div className="btn-row">
                      <button
                        type="button"
                        className="btn btn-subtle btn-xs"
                        disabled={busy || !report?.jog_preview}
                        onClick={() => handleJog(jc.can_id, -step)}
                      >
                        -{step}{jc.can_id === 7 ? "%" : "°"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-subtle btn-xs"
                        disabled={busy || !report?.jog_preview}
                        onClick={() => handleJog(jc.can_id, step)}
                      >
                        +{step}{jc.can_id === 7 ? "%" : "°"}
                      </button>
                    </div>
                  </td>
                  <td>
                    <div className="btn-row">
                      <button
                        type="button"
                        className="btn btn-subtle btn-xs"
                        title="翻转该轴电机转向 (+1 / -1)"
                        onClick={() =>
                          handleJointCalib(jc.can_id, {
                            direction: jc.direction > 0 ? -1 : 1,
                          })
                        }
                      >
                        {jc.direction > 0 ? "+1" : "-1"}
                      </button>
                      <button
                        type="button"
                        className={`btn btn-subtle btn-xs ${jc.direction_verified ? "active-state" : ""}`}
                        onClick={() =>
                          handleJointCalib(jc.can_id, {
                            direction_verified: !jc.direction_verified,
                          })
                        }
                      >
                        {jc.direction_verified ? "✓ 一致" : "确认"}
                      </button>
                    </div>
                  </td>
                  <td>
                    <button
                      type="button"
                      className={`btn btn-icon-label btn-subtle btn-xs ${jc.zero_verified ? "active-state" : ""}`}
                      onClick={() => handleSafeZero(jc.can_id)}
                    >
                      <IconTarget size={11} />
                      <span>{jc.zero_verified ? "已设零" : "失能设零"}</span>
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

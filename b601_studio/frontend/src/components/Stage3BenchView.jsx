import { useCallback, useEffect, useState } from "react";
import { apiGet, apiPost } from "../api.js";
import { IconActivity, IconFeather, IconPlay, IconSquare, IconZap } from "./Icons.jsx";

export default function Stage3BenchView({ onToast }) {
  const [report, setReport] = useState(null);
  const [rustBench, setRustBench] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const data = await apiGet("/api/stage3/status");
      setReport(data);
    } catch {
      // ignore transient polling error
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 500);
    return () => clearInterval(timer);
  }, [refresh]);

  async function runAction(path, body, msg) {
    try {
      const data = await apiPost(path, body);
      setReport(data);
      if (msg) onToast(msg);
    } catch (err) {
      onToast(err.message);
    }
  }

  const m = report?.metrics;
  const soakPct =
    m && m.soak_target_s > 0
      ? Math.min(100, (m.soak_elapsed_s / m.soak_target_s) * 100)
      : 0;

  return (
    <div className="lab-pane active comm-pane">
      {/* Stage 3 Exit Gate Chips */}
      <div className="comm-bar">
        <div className="comm-gates">
          {(report?.gates ?? []).map((g) => (
            <span
              key={g.id}
              className={`gate-chip mono ${g.passed ? "passed" : ""}`}
              title={g.label}
            >
              {g.passed ? "✓" : "○"} {g.label.slice(0, 5)} {g.progress}
            </span>
          ))}
          {report && (
            <span className={`status-pill mono ${report.ready_for_stage4 ? "" : "warn"}`}>
              {report.ready_for_stage4
                ? "Stage 3 准出 ✓"
                : `Stage 3 · ${report.passed_count}/${report.total_gates}`}
            </span>
          )}
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn btn-icon-label btn-subtle btn-sm"
            onClick={() => runAction("/api/stage3/benchmark", null, "7 轴 CAN 轮询基准完成")}
          >
            <IconZap size={12} />
            <span>测 RTT</span>
          </button>
          <button
            type="button"
            className="btn btn-subtle btn-sm mono"
            title="同机对比 Python vs Rust 原生核 500 Hz 7 轴编码与安全滤波耗时"
            onClick={async () => {
              try {
                const res = await apiPost("/api/stage4/rust/benchmark?iterations=2000&target_hz=500");
                setRustBench(res);
                onToast(
                  res.speedup_avg
                    ? `Rust 原生核提速 ${res.speedup_avg}x (均值 ${res.rust.avg_step_us} µs)`
                    : "已完成基准测试"
                );
              } catch (err) {
                onToast(err.message);
              }
            }}
          >
            Rust 核对比
          </button>
          <button
            type="button"
            className="btn btn-icon-label btn-subtle btn-sm"
            onClick={() => runAction("/api/stage3/gravity_id", null, "已完成分轴重力补偿辨识")}
          >
            <IconFeather size={12} />
            <span>辨识 α</span>
          </button>
          <button
            type="button"
            className="btn btn-icon-label btn-subtle btn-sm"
            disabled={m?.drift_running}
            onClick={() => runAction("/api/stage3/drift_test", { duration_s: 3.0 }, "开始 3s 零重力漂移测试")}
          >
            <IconActivity size={12} />
            <span>测漂移</span>
          </button>
          {m?.soak_running ? (
            <button
              type="button"
              className="btn btn-icon-label btn-danger btn-sm"
              onClick={() => runAction("/api/stage3/soak/stop", null, "已停止拷机")}
            >
              <IconSquare size={11} />
              <span>停止</span>
            </button>
          ) : (
            <>
              <button
                type="button"
                className="btn btn-icon-label btn-primary btn-sm"
                onClick={() => runAction("/api/stage3/soak/start", { duration_s: 15.0 }, "开始 15s 闭环预演拷机")}
              >
                <IconPlay size={11} />
                <span>拷机 15s</span>
              </button>
              <button
                type="button"
                className="btn btn-subtle btn-sm mono"
                title="真机 Stage 3 准出标准：连续运行 10 分钟无告警"
                onClick={() => runAction("/api/stage3/soak/start", { duration_s: 600.0 }, "开始 10 分钟真机验收拷机")}
              >
                10min
              </button>
            </>
          )}
        </div>
      </div>

      {/* Metrics & Per-Axis Gravity Scales */}
      <div className="lab-grid">
        <div className="lab-card">
          <h3>分轴重力补偿系数 α₁..α₆ (已持久化)</h3>
          <div className="comm-gates">
            {(m?.gravity_scales ?? [1, 1, 1, 1, 1, 1]).map((sc, idx) => (
              <span key={idx} className="gate-chip mono passed">
                J{idx + 1} ×{Number(sc).toFixed(3)}
              </span>
            ))}
          </div>
          <div className="lab-output mono">
            {`7轴轮询均值: ${m?.poll_7axis_avg_ms != null ? `${m.poll_7axis_avg_ms} ms` : "—"} (峰值 ${
              m?.poll_7axis_max_ms != null ? `${m.poll_7axis_max_ms} ms` : "—"
            })\n` +
              `200Hz P99 抖动: ${m?.jitter_p99_ms != null ? `${m.jitter_p99_ms} ms` : "—"}\n` +
              `零重力最大漂移: ${m?.drift_max_deg != null ? `${m.drift_max_deg}°` : "—"} (门禁 < 2.0°)`}
          </div>
        </div>

        <div className="lab-card">
          <h3>闭环耐力拷机监控</h3>
          <div className="grav-track" style={{ height: "7px" }}>
            <div className="grav-fill" style={{ left: "0%", width: `${soakPct}%` }} />
          </div>
          <div className="lab-output mono">
            {rustBench?.rust
              ? `Python 500Hz: 均值 ${rustBench.python.avg_step_us} µs | P99 ${rustBench.python.p99_step_us} µs\n` +
                `Rust   500Hz: 均值 ${rustBench.rust.avg_step_us} µs | P99 ${rustBench.rust.p99_step_us} µs\n` +
                `原生提速: 均值 ${rustBench.speedup_avg}x | P99 ${rustBench.speedup_p99}x`
              : `状态: ${m?.soak_running ? "运行中" : report?.gates?.[3]?.passed ? "已通过 ✓" : "待机"}\n` +
                `进度: ${(m?.soak_elapsed_s ?? 0).toFixed(1)} / ${(m?.soak_target_s ?? 15).toFixed(0)} s\n` +
                `最高电机温度: ${(m?.soak_max_temp_c ?? 0).toFixed(1)}°C | 故障/急停数: ${m?.soak_faults ?? 0}`}
          </div>
        </div>
      </div>
    </div>
  );
}

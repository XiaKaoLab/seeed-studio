// Live control-cycle timings and frozen worst-cycle inspection.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
import { useEffect, useState } from "react";
import { IconActivity } from "./Icons.jsx";

const labels = {
  lock: "等待控制锁", kinematics: "运动学与重力", observer: "外力观测",
  dynamics: "动力学与碰撞", trajectory: "轨迹插补", mit: "限幅与编码",
  can: "CAN 批量交换", decode: "解码与健康检查", physics: "虚拟物理",
  record: "温度与记录", interlocks: "台架与联锁", policy: "策略调度与执行",
};
const metrics = { mean_us: "均值", p50_us: "P50", p95_us: "P95", p99_us: "P99", max_us: "最大", worst_cycle_us: "最慢一帧" };

function CycleTrace({ data }) {
  const { peaks_us: peaks, step_budget_us: budget, worst_index, stride } = data;
  const scale = Math.max(data.p99_budget_us, ...peaks);
  const y = value => 78 - 75 * value / scale;
  return (
    <svg className="cycle-trace" viewBox="0 0 400 80" preserveAspectRatio="none"
      role="img" aria-label="由左至右为最近控制周期的分组峰值，虚线为单步预算">
      {peaks.map((value, i) => (
        <rect key={i} x={i * 4} y={y(value)} width="3" height={78 - y(value)}
          className={value >= budget ? "cycle-hot" : ""}>
          <title>{`第 ${i * stride + 1}–${Math.min((i + 1) * stride, data.count)} 帧 · ${value.toFixed(1)} µs`}</title>
        </rect>
      ))}
      <path d={`M0 ${y(budget)}H400`} />
      <circle cx={Math.floor(worst_index / stride) * 4 + 1.5} cy={y(data.total.max_us)} r="2.8" />
    </svg>
  );
}

export default function CycleProfile({ visible, offline, policy, label, onBack, onRun, disabled }) {
  const [data, setData] = useState(null);
  const [frozen, setFrozen] = useState(false);
  const [error, setError] = useState(false);
  const [metric, setMetric] = useState("p99_us");

  useEffect(() => {
    if (!visible || frozen || offline) return;
    const abort = new AbortController();
    let timer;
    async function poll() {
      try {
        const res = await fetch("/api/perf/stages", { signal: abort.signal, cache: "no-store" });
        if (!res.ok) throw new Error("profile");
        const snapshot = await res.json();
        if (!abort.signal.aborted) {
          setData(snapshot);
          setError(false);
        }
      } catch {
        if (!abort.signal.aborted) setError(true);
      } finally {
        if (!abort.signal.aborted) timer = setTimeout(poll, 500);
      }
    }
    poll();
    return () => { abort.abort(); clearTimeout(timer); };
  }, [visible, frozen, offline]);

  const rows = Object.entries(data?.stages ?? {}).sort((a, b) => b[1][metric] - a[1][metric]);
  const largest = rows[0]?.[1][metric] || 1;
  const status = offline ? "离线" : error ? "采样中断" : frozen ? "画面冻结" : "实时";
  return (
    <section className="cycle-panel">
      <header>
        <button className="btn btn-sm btn-ghost" onClick={onBack}>返回前沿</button>
        <strong><IconActivity size={15} /> 周期剖析</strong>
        <span className="mono">{status} · {data?.count ?? 0} 帧</span>
        <span className="cycle-live mono">{label} · {policy.phase} · {Number(policy.actual_hz ?? 0).toFixed(1)} Hz</span>
        <button className="btn btn-sm btn-ghost" onClick={() => setFrozen(!frozen)}
          disabled={!data?.count} title="仅冻结统计视图，控制循环继续运行">{frozen ? "恢复实时" : "冻结统计"}</button>
        <button className={`btn btn-sm ${policy.active ? "btn-danger" : "btn-accent"}`}
          disabled={disabled} onClick={onRun}>{policy.active ? "停止策略" : "启动闭环抓取"}</button>
      </header>
      {data?.count > 0 && <div className="cycle-main">
        <div className="cycle-summary">
          <div className="mono">
            <b className={data.total.p99_us >= data.p99_budget_us ? "cycle-hot" : ""}>
              {(data.total.p99_us / 1000).toFixed(3)} ms
            </b> P99 · 预算 &lt; {data.p99_budget_us / 1000} ms
          </div>
          <CycleTrace data={data} />
          <div className="mono">近 {data.duration_s.toFixed(2)} s · ≥ {data.step_budget_us / 1000} ms {data.over_budget} 帧 · ≥ {data.period_us / 1000} ms {data.over_period} 帧</div>
        </div>
        <div>
          <div className="cycle-controls">
            {Object.entries(metrics).map(([key, title]) =>
              <button key={key} className={`lab-tab ${metric === key ? "active" : ""}`}
                aria-pressed={metric === key} onClick={() => setMetric(key)}>{title}</button>)}
            <span className="mono">整帧 {data.total[metric].toFixed(1)} µs</span>
          </div>
          <div className="cycle-bars">
            {rows.map(([key, row]) => (
              <div key={key} className="cycle-row" title={`${labels[key]} · 各条相对当前最大阶段缩放`}>
                <span>{labels[key]}</span>
                <svg viewBox="0 0 100 6" preserveAspectRatio="none">
                  <rect width={100 * row[metric] / largest} height="6" />
                </svg>
                <span className="mono">{row[metric].toFixed(1)} µs</span>
              </div>
            ))}
          </div>
        </div>
      </div>}
    </section>
  );
}

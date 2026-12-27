import { IconRotateCcw } from "./Icons.jsx";

export default function TcpHud({ telemetry, onResetCamera }) {
  const [x, y, z] = telemetry?.tcp?.xyz ?? [0, 0, 0];
  const vbus = telemetry?.joints?.[0]?.vbus ?? 48.0;
  const stepMs = telemetry?.perf?.step_compute_ms ?? 0;
  const jitterMs = telemetry?.perf?.cycle_jitter_p99_ms ?? 0;
  const fExtNorm = telemetry?.gmo?.f_ext_norm_n ?? 0;

  return (
    <aside className="tcp-hud" aria-label="末端实时位姿">
      <div className="tcp-row">
        <div className="tcp-cell">
          <span className="tcp-axis">X</span>
          <span className="tcp-val">{(x * 1000).toFixed(1)}</span>
        </div>
        <div className="tcp-cell">
          <span className="tcp-axis">Y</span>
          <span className="tcp-val">{(y * 1000).toFixed(1)}</span>
        </div>
        <div className="tcp-cell">
          <span className="tcp-axis">Z</span>
          <span className="tcp-val">{(z * 1000).toFixed(1)}</span>
        </div>
        <span className="tcp-unit">mm</span>
      </div>
      <div className="tcp-meta">
        <span>{vbus.toFixed(1)}V</span>
        {telemetry?.gmo?.enabled && (
          <span title="降噪 GMO 末端外力模长 |F_ext|">F {fExtNorm.toFixed(2)}N</span>
        )}
        <span title="200 Hz 单步计算耗时">{stepMs.toFixed(2)}ms</span>
        <span title="P99 周期抖动">±{jitterMs.toFixed(2)}ms</span>
        <button
          type="button"
          className="hud-icon-btn"
          title="重置 3D 视角 (快捷键 R)"
          onClick={onResetCamera}
        >
          <IconRotateCcw size={13} />
          <kbd className="kbd-mini">R</kbd>
        </button>
      </div>
    </aside>
  );
}

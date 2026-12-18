import { useState } from "react";
import { apiDelete, apiPost } from "../api.js";
import { IconBookmark, IconPlay, IconRepeat, IconSquare, IconTrash } from "./Icons.jsx";

export default function TrajectoryPanel({ telemetry, onToast }) {
  const [loop, setLoop] = useState(false);
  const wpData = telemetry?.waypoints ?? { items: [], active_index: -1, playing: false };

  async function handleRecord() {
    await apiPost("/api/waypoints/record", { duration: 1.8 });
    onToast("已记录路点");
  }

  async function handlePlay() {
    try {
      await apiPost("/api/trajectory/play", { loop });
      onToast(loop ? "循环播放" : "开始播放");
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleStop() {
    await apiPost("/api/trajectory/stop");
    onToast("已停止");
  }

  return (
    <section className="panel-view active">
      <div className="section-head">
        <h2>轨迹</h2>
        <button
          type="button"
          className={`chip-toggle ${loop ? "active" : ""}`}
          title="循环播放开关"
          onClick={() => setLoop((v) => !v)}
        >
          <IconRepeat size={13} />
          <span>循环</span>
        </button>
      </div>

      <div className="traj-actions">
        <button
          type="button"
          className="btn btn-icon-label btn-subtle"
          title="记录当前姿态 (快捷键 K)"
          onClick={handleRecord}
        >
          <IconBookmark size={14} />
          <span>记录</span>
          <kbd className="kbd-mini">K</kbd>
        </button>
        <button
          type="button"
          className="btn btn-icon-label btn-primary"
          title="播放/停止轨迹 (快捷键 P)"
          onClick={wpData.playing ? handleStop : handlePlay}
        >
          {wpData.playing ? <IconSquare size={13} /> : <IconPlay size={13} />}
          <span>{wpData.playing ? "停止" : "播放"}</span>
          <kbd className="kbd-mini kbd-dark">P</kbd>
        </button>
      </div>

      <div className="waypoint-list">
        {wpData.items.map((wp, idx) => (
          <div className={`wp-item ${wpData.active_index === idx ? "active" : ""}`} key={wp.id}>
            <div>
              <div className="wp-name">{wp.name}</div>
              <div className="wp-meta mono">
                {wp.duration.toFixed(1)}s · {Math.round(wp.joints[6] * 100)}mm
              </div>
            </div>
            <div className="wp-btns">
              <button
                type="button"
                className="btn btn-icon-only btn-subtle btn-sm"
                title={`前往「${wp.name}」`}
                onClick={async () => {
                  await apiPost("/api/move/pose", { joints: wp.joints, duration: wp.duration });
                  onToast(`前往「${wp.name}」`);
                }}
              >
                <IconPlay size={12} />
              </button>
              <button
                type="button"
                className="btn btn-icon-only btn-subtle btn-sm"
                title="删除路点"
                onClick={() => apiDelete(`/api/waypoints/${wp.id}`)}
              >
                <IconTrash size={12} />
              </button>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

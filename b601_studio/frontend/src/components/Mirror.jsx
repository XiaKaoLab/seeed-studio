// Read-only physical arm preview with explicit subscription and stale-frame lockout.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
import { useEffect, useRef, useState } from "react";
import Viewport3D from "./Viewport3D.jsx";
import "./mirror.css";

const waiting = {mode: "MIRROR", joints: Array.from({length:7}, (_, i) => ({
  name: i === 6 ? "gripper" : "joint" + (i+1), q_actual: 0
}))};

export default function Mirror() {
  const [model, setModel] = useState(null);
  const [frame, setFrame] = useState(null);
  const [status, setStatus] = useState("等待连接");
  const [active, setActive] = useState(false);
  const view = useRef(null);
  useEffect(() => {
    const abort = new AbortController();
    fetch("/api/robot/model", { signal: abort.signal }).then(r => r.json())
      .then(data => setModel(data.urdf)).catch(() => {
        if (!abort.signal.aborted) setStatus("模型读取失败");
      });
    return () => abort.abort();
  }, []);
  useEffect(() => {
    if (!active) return;
    let last = 0, closed = false, reason = "";
    setFrame(null);
    setStatus("正在核对七轴身份");
    const ws = new WebSocket("ws://" + location.host + "/mirror/live");
    ws.onmessage = ({data}) => {
      if (closed) return;
      const value = JSON.parse(data);
      if (value.error) { reason = value.error; ws.close(); return; }
      last = performance.now();
      setFrame(value);
      setStatus("实时 · 只读");
    };
    ws.onclose = () => {
      if (closed) return;
      setStatus(reason || "已断开 · 画面冻结");
      setActive(false);
    };
    const timer = setInterval(() => {
      if (last && performance.now() - last > 250) {
        reason = "数据过期 · 画面冻结";
        setStatus(reason);
        ws.close();
      }
    }, 50);
    return () => { closed = true; clearInterval(timer); ws.close(); };
  }, [active]);
  const live = active && status === "实时 · 只读";
  return <main className="mirror">
    <Viewport3D ref={view} urdf={model} telemetry={frame ?? waiting}/>
    <aside>
      <small>B601-RS　/　CAN A　·　TYPE 24</small>
      <h2>真机映射</h2>
      <strong className={live ? "fresh" : ""}>{status}</strong>
      <p>未标定 · 3D 按板端接收时间插值，夹爪开度为估算值</p>
      <div className="mirrorStats mono">{frame && live ?
        frame.fps + " 帧/s　·　累计 " + frame.count + "　·　缺帧 " + frame.lost + "　·　坏帧 " + frame.bad :
        "未接收实时数据"}</div>
      {live && <div className="mirrorStats mono">
        七轴到达跨度 {(frame.span_us/1000).toFixed(2)} ms　姿态滞后 {(frame.pose_lag_us/1000).toFixed(2)} ms
        <br/>已对齐 {frame.aligned} 组　重新同步 {frame.resets} 次
      </div>}
      <table className="mono">
        <thead><tr>{["轴","°","rad/s","Nm","°C","ms"].map(k=><th key={k}>{k}</th>)}</tr></thead>
        <tbody>{Array.from({length:7},(_,i)=>{
          const j = frame?.joints[i];
          return <tr key={i}><th>J{i+1}</th>
            <td>{j?.deg.toFixed(2) ?? "—"}</td><td>{j?.velocity.toFixed(3) ?? "—"}</td>
            <td>{j?.torque.toFixed(4) ?? "—"}</td><td>{j?.temp.toFixed(1) ?? "—"}</td>
            <td>{live ? j.age_ms : "—"}</td></tr>;
        })}</tbody>
      </table>
      <p>表内为各轴最新原始值。ms 为主机收包年龄，姿态滞后相对于最新板端收包时间。</p>
      <button disabled={!model} onClick={()=>{
        if (active) setStatus("已停止订阅 · 画面冻结");
        setActive(!active);
      }}>{active ? "停止订阅" : "开始只读映射"}</button>
      <button onClick={()=>view.current?.resetCamera()}>重置视角</button>
    </aside>
  </main>;
}

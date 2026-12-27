// Local-only eye-in-hand pose storyboard, independent of command APIs.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
import { useEffect, useState } from "react";
import Viewport3D from "./Viewport3D.jsx";
import plan from "../calibrationPoses.json";

const frames = plan.poses.map(({ q_rad }) => ({
  mode: "MIRROR",
  joints: [...q_rad.map((q_actual, i) => ({ name: "joint" + (i + 1), q_actual })),
    { name: "gripper", q_actual: 0.55 }],
}));
const download = "data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(plan, null, 2));

function Sequence({ urdf }) {
  const [index, select] = useState(0);
  const [playing, play] = useState(false);
  const current = plan.poses[index];
  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => {
      if (index === frames.length - 1) play(false);
      else select(index + 1);
    }, 2000);
    return () => clearTimeout(timer);
  }, [index, playing]);

  return <>
    <div className="pose-stage">
      <Viewport3D urdf={urdf} telemetry={frames[index]} />
      <span className="mono">{current.id} · {current.name}</span>
    </div>
    <div className="preset-row pose-grid">
      {plan.poses.map((p, i) => <button key={p.id} type="button" className="preset-btn"
        aria-pressed={index === i} onClick={() => { play(false); select(i); }}>
        {p.id} {p.name}
      </button>)}
    </div>
    <div className="pose-values mono">{current.q_rad.map((q, i) =>
      <span key={i}>J{i + 1} {(q * 180 / Math.PI).toFixed(1)}°</span>)}</div>
    <div className="section-subhead">
      <button type="button" className="chip-toggle" onClick={() => {
        if (!playing && index === frames.length - 1) select(0);
        play(!playing);
      }}>{playing ? "暂停预览" : index === frames.length - 1 ? "重新预览" : "顺序预览"}</button>
      <a href={download} download="b601-calibration-preview.json">导出计划 JSON</a>
    </div>
    <p>计划每姿态 {plan.grid.frames_per_pose} 帧 · 仅仿真，不移动真机或采集</p>
  </>;
}

export default function CalibrationPoses({ urdf }) {
  const [open, setOpen] = useState(false);
  return <div className="pose-plan">
    <button type="button" className="section-subhead" aria-expanded={open}
      onClick={() => setOpen(!open)}>
      <strong>标定姿态 · {frames.length} 组</strong><span>{open ? "收起 −" : "仿真预览 ＋"}</span>
    </button>
    {open && <Sequence urdf={urdf} />}
  </div>;
}

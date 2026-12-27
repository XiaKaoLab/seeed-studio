// Frontier simulation policy controls and offline lock.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
import { useState } from "react";
import { apiPost } from "../api.js";
import CycleProfile from "./CycleProfile.jsx";
import { IconActivity, IconCpu, IconRadio, IconSave, IconTarget, IconZap } from "./Icons.jsx";

export default function FrontierView({ visible, offline, telemetry, onToast }) {
  const frontier = telemetry?.frontier ?? {};
  const pbvs = telemetry?.pbvs ?? {};
  const policy = telemetry?.policy ?? {};
  const rneaOn = Boolean(frontier.rnea_feedforward_enabled);
  const scurveOn = Boolean(frontier.scurve_online_enabled);
  const rustReady = Boolean(frontier.rust_daemon_ready);
  const rustBench = frontier.rust_daemon_last_bench;
  const lerobot = frontier.lerobot ?? {};
  const mujoco = frontier.mujoco ?? {};

  const [taskPrompt, setTaskPrompt] = useState("pick_cube");
  const [nlText, setNlText] = useState("");
  const [benching, setBenching] = useState(false);
  const [picking, setPicking] = useState(false);
  const [training, setTraining] = useState(false);

  const [profiling, setProfiling] = useState(false);
  const [pending, setPending] = useState(false);
  const busy = pending || training || policy.training;
  const rff = policy.mode === "rff";
  const label =
    policy.mode === "diffusion"
      ? "Diffusion · DDIM"
      : policy.mode === "act_v2"
        ? "ACT-v2"
        : rff
          ? (policy.backend === "rust_rff" ? "RFF · Rust" : "RFF · NumPy")
          : policy.backend === "rust_native"
            ? "Rust"
            : "Python";
  const locked = Boolean(pbvs.contact) || offline || !policy.available || telemetry?.estop || telemetry?.mode !== "MIT_JOINT";

  async function selectPolicyMode(nextMode) {
    setPending(true);
    try {
      await apiPost("/api/policy/mode", { mode: nextMode });
    } catch (err) {
      onToast?.(err.message);
    } finally {
      setPending(false);
    }
  }

  async function switchPolicy() {
    await selectPolicyMode(rff ? "rust" : "rff");
  }

  async function runFastTrain() {
    setTraining(true);
    try {
      const res = await apiPost("/api/policy/train", {});
      await apiPost("/api/policy/start", { mode: "rff" });
      onToast?.(`RFF 已启动 · 求解 ${res.train_ms} ms（${res.samples} 样本 · 误差 ${res.val_mae_deg}°）`);
    } catch (err) {
      onToast?.(err.message);
    } finally {
      setTraining(false);
    }
  }

  async function submitNlCommand(e) {
    e?.preventDefault();
    const cmd = nlText.trim();
    if (!cmd) return;
    try {
      const res = await apiPost("/api/frontier/nl-command", { text: cmd });
      onToast?.(res?.intent?.summary || "指令已发送");
      setNlText("");
    } catch (err) {
      onToast?.(err.message);
    }
  }

  async function replayLeRobot() {
    try {
      const res = await apiPost("/api/frontier/lerobot/replay", {});
      onToast?.(`开始回放 ${res.replaying}（${res.keyframes} 关键帧）`);
    } catch (err) {
      onToast?.(err.message);
    }
  }

  async function togglePolicy() {
    setPending(true);
    try {
      if (policy.active) {
        await apiPost("/api/policy/stop", {});
        onToast?.("已停止闭环策略");
      } else {
        await apiPost("/api/policy/start", { mode: policy.mode });
        onToast?.("已启动闭环抓取");
      }
    } catch (err) {
      onToast?.(err.message);
    } finally {
      setPending(false);
    }
  }

  const contact = pbvs.contact;
  const sceneBusy = picking || busy || offline || policy.active || telemetry?.waypoints?.playing;

  async function selectContact(mu) {
    setPending(true);
    try {
      await apiPost("/api/pbvs/contact", { enabled: mu !== null, friction: mu ?? 0.9 });
      onToast?.(mu === null ? "已恢复原始演示" : "方块已复位，可开始接触抓取");
    } catch (err) {
      onToast?.(err.message);
    } finally {
      setPending(false);
    }
  }

  async function runPbvsPickPlace() {
    setPicking(true);
    try {
      await apiPost("/api/pbvs/pick-place", {});
      onToast?.(contact ? "已启动 8 阶段接触搬运" : "已启动 7 阶段 PBVS 视觉抓取搬运");
    } catch (err) {
      onToast?.(err.message);
    } finally {
      setPicking(false);
    }
  }

  async function randomizePbvsCube() {
    const rx = Number((0.26 + Math.random() * 0.12).toFixed(3));
    const ry = Number((-0.18 + Math.random() * 0.16).toFixed(3));
    try {
      await apiPost("/api/pbvs/scene", { object_xyz_m: [rx, ry, 0.055] });
      onToast?.(`目标方块已移至 (${rx.toFixed(2)}, ${ry.toFixed(2)}) m`);
    } catch (err) {
      onToast?.(err.message);
    }
  }

  async function toggleOption(key, nextVal) {
    try {
      await apiPost("/api/frontier/options", { [key]: nextVal });
      onToast?.(
        key === "rnea_feedforward"
          ? `RNEA 全动力学前馈：${nextVal ? "开" : "关"}`
          : `C² 在线 S 曲线重规划：${nextVal ? "开" : "关"}`
      );
    } catch (err) {
      onToast?.(err.message);
    }
  }

  async function runRustBench() {
    setBenching(true);
    try {
      const res = await apiPost("/api/frontier/rust-daemon", { cycles: 500, hz: 500 });
      onToast?.(`Rust 500 Hz 压测完成：均值 ${res.avg_step_us.toFixed(2)} µs`);
    } catch (err) {
      onToast?.(err.message);
    } finally {
      setBenching(false);
    }
  }

  async function toggleLeRobot() {
    try {
      if (lerobot.recording) {
        const res = await apiPost("/api/frontier/lerobot/stop", {});
        const cnt = res?.saved?.frame_count ?? 0;
        onToast?.(`已保存 LeRobot 示范轨迹（${cnt} 帧）`);
      } else {
        await apiPost("/api/frontier/lerobot/start", { task_prompt: taskPrompt || "pick_cube" });
        onToast?.(`开始录制 LeRobot 示范：${taskPrompt || "pick_cube"}`);
      }
    } catch (err) {
      onToast?.(err.message);
    }
  }

  if (profiling) {
    return <CycleProfile visible={visible} offline={offline} policy={policy} label={label}
      onBack={() => setProfiling(false)} onRun={togglePolicy}
      disabled={pending || (!policy.active && (busy || locked))} />;
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <form onSubmit={submitNlCommand} style={{ display: "flex", gap: "8px", alignItems: "center" }}>
        <input
          type="text"
          className="input"
          value={nlText}
          onChange={(e) => setNlText(e.target.value)}
          placeholder="自然语言控臂：如「把方块抓到左边」「回待机」「打开夹爪」「回放示范」..."
          style={{ flex: 1, fontSize: "12px", padding: "6px 10px" }}
        />
        <button type="submit" className="btn btn-sm btn-accent">
          执行指令
        </button>
        <button type="button" className="btn btn-sm btn-ghost" onClick={() => setProfiling(true)}>
          <IconActivity size={14} /> 周期剖析
        </button>
      </form>
      <div className="lab-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: "10px" }}>
      {/* Card 0: PBVS 3D Visual Servoing Pick & Place */}
      <div className="card" style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "8px" }}>
        <div className="row-between">
          <span className="eyebrow" style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
            <IconTarget size={14} /> PBVS 视觉抓取
          </span>
          <span className={`badge mono ${pbvs.grasped ? "ok" : ""}`}>
            {pbvs.phase || "IDLE"}
          </span>
        </div>

        {pbvs.contact_available && (
          <div className="row-between">
            {[[null, "演示"], [0.9, "高摩擦"], [0.01, "低摩擦"]].map(([mu, title]) => (
              <button type="button" key={title} className="btn btn-sm btn-subtle"
                title={mu === null ? "恢复原始演示" : `复位场景 · 80 g · μ = ${mu}`}
                aria-pressed={mu === null ? !contact : contact?.friction === mu}
                disabled={sceneBusy || (mu !== null && !mujoco.installed)}
                onClick={() => selectContact(mu)}>{title}</button>
            ))}
          </div>
        )}
        {contact && (
          <div className="mono">
            <div className="row-between">
              <span>μ {contact.friction} · {Math.round(contact.mass_kg * 1000)} g</span>
              <span>{pbvs.grasped ? "夹持" : contact.on_table ? "在桌面" : "空中"}</span>
            </div>
            <div>双指 {contact.normal_n.map(v => v.toFixed(2)).join(" / ")} N</div>
            <div>抬升峰值 {Math.max(0, (contact.peak_z_m - 0.055) * 1000).toFixed(1)} mm</div>
          </div>
        )}
        <div className="mono" style={{ fontSize: "11px", color: "var(--muted)" }}>
          方块: [{(pbvs.object_xyz_m ?? [0.34, -0.1, 0.055]).map((v) => v.toFixed(2)).join(", ")}] m
        </div>

        <div style={{ display: "flex", gap: "6px" }}>
          <button
            type="button"
            className="btn btn-sm btn-accent"
            style={{ flex: 1 }}
            disabled={sceneBusy || telemetry?.estop || (contact && !contact.on_table)}
            onClick={runPbvsPickPlace}
          >
            {picking ? "规划中..." : "一键抓取搬运"}
          </button>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            disabled={sceneBusy && Boolean(contact)}
            onClick={randomizePbvsCube}
          >
            换位置
          </button>
        </div>

        {!contact && <>
        <div className="row-between" style={{ gap: "4px" }}>
          {[
            ["rust", "Rust", true],
            ["rff", "RFF", Boolean(policy.rff_ready)],
            ["act_v2", "ACT-v2", Boolean(policy.act_v2_ready)],
            ["diffusion", "DDIM", Boolean(policy.diffusion_ready)],
          ].map(([m, title, ready]) => (
            <button
              type="button"
              key={m}
              className={`btn btn-sm ${policy.mode === m ? "btn-accent" : "btn-subtle"}`}
              style={{ flex: 1, paddingInline: "4px" }}
              aria-pressed={policy.mode === m}
              disabled={offline || busy || policy.active || !ready}
              onClick={() => selectPolicyMode(m)}
            >
              {title}
            </button>
          ))}
        </div>
        <label className="row-between" title="先训练并抓取，停止后可在策略之间切换">
          <span>部署 RFF 策略</span>
          <input type="checkbox" role="switch" aria-label="Deploy RFF Policy"
            checked={rff} disabled={offline || busy || policy.active || !policy.rff_ready}
            onChange={switchPolicy} />
        </label>
        <div className="row-between mono" aria-live="polite">
          <span>{label} · {policy.phase || "IDLE"}</span>
          <span>{Number(policy.last_inference_us ?? 0).toFixed(1)} µs</span>
        </div>
        <div className="row-between mono"
          title="从反馈发布开始计时。目标写入包含推理和限幅，下一批发送计到调用虚拟 CAN 总线，均为 P50。">
          <span>写入 {policy.feedback_to_command_p50_us > 0
            ? `${policy.feedback_to_command_p50_us.toFixed(1)} µs` : "—"}</span>
          <span>下批发送 {policy.feedback_to_batch_p50_us > 0
            ? `${(policy.feedback_to_batch_p50_us / 1000).toFixed(2)} ms` : "—"}</span>
        </div>
        <button type="button" className={`btn btn-sm ${policy.active ? "btn-danger" : "btn-ghost"}`}
          disabled={pending || (!policy.active && (busy || locked))}
          onClick={togglePolicy}>
          {pending ? "切换中…" : policy.active ? "停止策略" : `启动 ${label} 闭环抓取`}
        </button>
        </>}
      </div>
      {/* Card 1: RNEA & Online S-Curve */}
      <div className="card" style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
        <div className="row-between">
          <span className="eyebrow" style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
            <IconCpu size={14} /> 动力学与在线规划
          </span>
          <span className="badge mono">6-DOF</span>
        </div>

        <div className="row-between">
          <span style={{ fontSize: "12px" }}>RNEA 全动力学前馈</span>
          <button
            type="button"
            className={`btn btn-sm ${rneaOn ? "btn-accent" : "btn-ghost"}`}
            onClick={() => toggleOption("rnea_feedforward", !rneaOn)}
          >
            {rneaOn ? "已开启" : "开启"}
          </button>
        </div>

        <div className="row-between">
          <span style={{ fontSize: "12px" }}>C² 在线 S 曲线重规划</span>
          <button
            type="button"
            className={`btn btn-sm ${scurveOn ? "btn-accent" : "btn-ghost"}`}
            onClick={() => toggleOption("scurve_online", !scurveOn)}
          >
            {scurveOn ? "已开启" : "开启"}
          </button>
        </div>

        <div className="mono" style={{ fontSize: "11px", color: "var(--muted)" }}>
          MuJoCo 场景: {mujoco.scene_ready ? "官方 XML 就绪" : "未找到"} ·{" "}
          {mujoco.installed ? "引擎已装" : "待 pip install mujoco"}
        </div>
      </div>

      {/* Card 2: Rust 500 Hz Hard RT Daemon */}
      <div className="card" style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
        <div className="row-between">
          <span className="eyebrow" style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
            <IconZap size={14} /> Rust 500 Hz 实时核
          </span>
          <span className={`badge mono ${rustReady ? "ok" : ""}`}>
            {rustReady ? "READY" : "MISSING"}
          </span>
        </div>

        <button
          type="button"
          className="btn btn-sm btn-accent"
          disabled={!rustReady || benching}
          onClick={runRustBench}
        >
          {benching ? "500 Hz 压测中..." : "运行 500 Hz 独立守护进程压测"}
        </button>

        {rustBench ? (
          <div className="mono" style={{ fontSize: "11px", lineHeight: 1.55 }}>
            <div>均值耗时: {Number(rustBench.avg_step_us).toFixed(3)} µs</div>
            <div>P99 耗时: {Number(rustBench.p99_step_us).toFixed(3)} µs</div>
            <div>周期: {rustBench.cycles} @ {rustBench.target_hz} Hz</div>
          </div>
        ) : (
          <div className="mono" style={{ fontSize: "11px", color: "var(--muted)" }}>
            零 Python GIL 独立进程，点击实测 500 Hz 微秒级抖动。
          </div>
        )}
      </div>

      {/* Card 3: LeRobot Recorder & MCP */}
      <div className="card" style={{ padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
        <div className="row-between">
          <span className="eyebrow" style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
            <IconSave size={14} /> 具身数据 & MCP
          </span>
          <span className={`badge mono ${lerobot.recording ? "danger" : "ok"}`}>
            {lerobot.recording ? `REC ${lerobot.recorded_frames}` : `${lerobot.episodes_saved ?? 0} EP`}
          </span>
        </div>

        <div style={{ display: "flex", gap: "6px" }}>
          <input
            type="text"
            className="input"
            value={taskPrompt}
            onChange={(e) => setTaskPrompt(e.target.value)}
            placeholder="任务标签 (如 pick_cube)"
            disabled={lerobot.recording}
            style={{ flex: 1, fontSize: "12px", padding: "4px 8px" }}
          />
          <button
            type="button"
            className={`btn btn-sm ${lerobot.recording ? "btn-danger" : "btn-accent"}`}
            onClick={toggleLeRobot}
          >
            {lerobot.recording ? "停止保存" : "录制"}
          </button>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            disabled={lerobot.recording || !(lerobot.episodes_saved > 0)}
            onClick={replayLeRobot}
            title="在 3D 机械臂上回放最近录制的示范轨迹"
          >
            回放
          </button>
        </div>

        <button
          type="button"
          className="btn btn-sm btn-accent"
          disabled={busy || policy.active || locked}
          title="仅限虚拟总线，全轴使能并处于 MIT 模式"
          onClick={runFastTrain}
        >
          {training || policy.training ? "正在训练…" : "训练并抓取 · RFF"}
        </button>
        {policy.last_train && (
          <div className="mono" title={`${policy.last_train.samples} 帧 · 含示范和保存共 ${policy.last_train.total_ms} ms`}>
            求解 {policy.last_train.train_ms} ms · MAE {policy.last_train.val_mae_deg}°
          </div>
        )}

        <div className="mono" style={{ fontSize: "11px", color: "var(--muted)", display: "flex", alignItems: "center", gap: "6px" }}>
          <IconRadio size={12} /> MCP Server: {frontier.mcp_server_ready ? "stdio 就绪" : "未就绪"}
        </div>
      </div>
    </div>
    </div>
  );
}

// Studio conversation, model commands and live Harness receipts.
// Created on 2026-12-25, updated 2026-12-25
import { useEffect, useRef, useState } from "react";
import { apiGet, apiPost } from "../api.js";
import { IconX } from "./Icons.jsx";
import {
  ArrowUp,
  ArrowDown,
  Bot,
  User,
  SquarePen,
  Square,
  ChevronDown,
  Layers,
  Brain,
  Slash,
  Wrench,
} from "lucide-react";
import ToolCallCard, { ToolCallStack } from "./ToolCallCard.jsx";
import ui from "./ChatSurface.module.css";
import "./taichu.css";
import { Catalog, readFrame } from "./ToolCatalog.jsx";

const jack = { id: "jack", model: "TaichuAI/ZDTaichu5.1-4B", host: "JACK" };
const commands = {
  chunk: "动作块 JSON",
  model: "切换模型",
  login: "注册模型",
  tools: "查看工具",
  mcp: "查看 MCP",
};
const chunkTool = "tool:action_chunk";
const chunkExample = {
  start_s: 0,
  frames: [
    { at_s: 2, preset: "ready" },
    { at_s: 4, preset: "home" },
  ],
  preview: true,
};
const actions = {
  move_preset: "切换姿态",
  gripper: "调节夹爪",
  move_cartesian: "移动末端",
  estop: "急停",
  pbvs_pick_place: "抓取搬运",
};
const pose = { home: "待机", ready: "前探", fold: "收纳", upright: "竖直" };
function describe({ skill, args }) {
  if (skill === "pbvs_pick_place")
    return args.hold ? "夹取并抬起" : "搬运至目标区";
  if (skill === "move_preset") return pose[args.preset];
  if (skill === "gripper") return Math.round(args.value * 100) + "% 开度";
  if (skill === "move_cartesian")
    return args.xyz_m.map((x) => Math.round(x * 1000)).join(" / ") + " mm";
  return actions[skill];
}

async function stream(body, signal, receive) {
  const response = await fetch("/api/harness/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok)
    throw new Error((await response.json()).detail || "对话服务不可用");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) throw new Error("响应中断，请检查当前状态");
    const lines = (buffer + value).split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.type === "error") throw new Error(event.text);
      if (event.type === "result") return event.data;
      receive(event);
    }
  }
}

function receipts(row) {
  const { id, frame, source, result, seconds, reached } = row;
  const cards = [];
  if (source)
    cards.push({
      name: "tool:camera",
      callId: "camera-" + id,
      input: { source },
      summary: source,
      frame,
      status: frame ? "complete" : row.error ? "error" : "running",
      label: frame ? "已读取" : null,
      output: frame ? "已获取一帧" : row.error,
    });
  if (result?.tool === chunkTool) {
    const { start_s, end_s, segments } = result.output;
    cards.push({
      name: chunkTool,
      callId: id,
      input: result.args,
      output: JSON.stringify(result.output, null, 2),
      summary:
        start_s +
        "–" +
        end_s +
        " s · " +
        segments.length +
        " 段 · " +
        (result.fast_path ? "直接输入" : "模型生成"),
      status: row.failed ? "error" : row.running ? "running" : "complete",
      label: row.phase || (result.executed ? "执行中" : "预览"),
    });
  } else if (result)
    cards.push({
      name: "tool:control_arm",
      callId: id,
      input: { skill: result.skill, args: result.args },
      summary:
        actions[result.skill] +
        " · " +
        describe(result) +
        " · " +
        seconds +
        " s",
      status: row.failed ? "error" : row.running ? "running" : "complete",
      label: row.phase || (reached ? "已到位" : "已下发"),
      output: result.backend,
      details: result,
    });
  return cards;
}

const phases = {
  APPROACH_PICK: "接近方块",
  DESCEND_PICK: "下降对准",
  CLOSE_GRIPPER: "闭合夹爪",
  LIFT_OBJECT: "抬起方块",
  MOVE_TO_PLACE: "移动中",
  LOWER_PLACE: "下降放置",
  RELEASE_OBJECT: "松开夹爪",
  RETREAT_CLEAR: "撤回",
};
function Login({ onSave, onClose }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(e) {
    e.preventDefault();
    const data = Object.fromEntries(new FormData(e.currentTarget));
    setBusy(true);
    setError("");
    try {
      onSave(await apiPost("/api/studio/models", { ...data, pi: !!data.pi }));
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  }
  return (
    <form className="model-login" onSubmit={submit}>
      <div>
        <b>注册模型</b>
        <button
          type="button"
          aria-label="关闭注册"
          disabled={busy}
          onClick={onClose}
        >
          <IconX />
        </button>
      </div>
      <label>
        服务地址
        <input
          name="base"
          type="url"
          required
          maxLength={512}
          placeholder="http://localhost:8000/v1"
        />
      </label>
      <label>
        模型 ID
        <input
          name="model"
          required
          maxLength={160}
          placeholder="服务返回的模型名称"
        />
      </label>
      <label>
        API Key
        <input
          type="password"
          name="key"
          autoComplete="new-password"
          placeholder="免鉴权可留空"
        />
      </label>
      <label>
        <input type="checkbox" name="pi" /> 用 Pi AI SDK 连接流式服务
      </label>
      <small>
        兼容 OpenAI Chat
        Completions。注册时会发送一条测试消息，密钥存入系统凭据库。
      </small>
      {error && <p role="alert">{error}</p>}
      <button className="btn btn-primary" disabled={busy}>
        {busy ? "正在验证…" : "验证并使用"}
      </button>
    </form>
  );
}

function busReady(t) {
  return t?.bus?.connected && !t.estop;
}

export default function TaichuControl({
  telemetry,
  offline,
  visible,
  presets,
  snapshot,
}) {
  const [models, setModels] = useState([jack]);
  const [model, setModel] = useState(jack);
  const [mode, setMode] = useState("auto");
  const [guide, setGuide] = useState("");
  const [showGuide, setShowGuide] = useState(false);
  const [streamId, setStreamId] = useState("");
  const [steering, setSteering] = useState(false);
  const [panel, setPanel] = useState("");
  const [text, setText] = useState("");
  const [pending, setPending] = useState(false);
  const [rows, setRows] = useState([]);
  const [error, setError] = useState("");
  const log = useRef(),
    input = useRef(),
    request = useRef(),
    follow = useRef(true),
    seq = useRef(0);
  const [away, setAway] = useState(false);
  const [stack, setStack] = useState(false);
  const cards = rows.flatMap(receipts).reverse();
  const last = rows.findLast((r) => r.result);
  const phase = telemetry?.pbvs?.phase;
  const held = telemetry?.pbvs?.grasped;
  const playback = telemetry?.waypoints;
  const chunk = last?.result?.tool === chunkTool ? last.result.output : null;
  useEffect(() => {
    if (!chunk || !last.running || offline || !playback) return;
    const active =
      playback.playing && playback.items[0]?.id === chunk.id + "-0";
    const done = playback.completed_chunk === chunk.id;
    const timer = setTimeout(
      () => {
        const label = active
          ? playback.items[playback.active_index]?.name
          : done
            ? "播放结束"
            : "已中断";
        setRows((rs) =>
          rs.map((r) =>
            r.id === last.id
              ? {
                  ...r,
                  running: active,
                  failed: !active && !done,
                  phase: label,
                  answer: label,
                }
              : r,
          ),
        );
      },
      active || done ? 0 : 650,
    );
    return () => clearTimeout(timer);
  }, [
    chunk,
    last?.running,
    offline,
    playback?.playing,
    playback?.active_index,
    playback?.completed_chunk,
  ]);
  useEffect(() => {
    if (chunk || !last?.running || offline || !phase) return;
    const timer = setTimeout(
      () => {
        const running = !!phases[phase] && !telemetry.estop;
        const success =
          !telemetry.estop &&
          (last.result.args.hold
            ? held && phase === "HOLDING"
            : !held &&
              Math.hypot(
                ...telemetry.pbvs.object_xyz_m.map(
                  (x, i) => x - telemetry.pbvs.place_xyz_m[i],
                ),
              ) < 0.05);
        const label = running
          ? phases[phase]
          : telemetry.estop
            ? "已急停"
            : !success
              ? "未完成"
              : held
                ? "已夹持"
                : "已放置";
        setRows((rs) =>
          rs.map((r) =>
            r.id === last.id
              ? {
                  ...r,
                  running,
                  phase: label,
                  failed: !running && !success,
                  answer: label,
                  progress:
                    r.progress?.at(-1) === label
                      ? r.progress
                      : [...(r.progress || []), label],
                }
              : r,
          ),
        );
      },
      phases[phase] ? 0 : 450,
    );
    return () => clearTimeout(timer);
  }, [last?.id, last?.running, phase, held, offline, telemetry?.estop]);
  const { skill, args } = last?.result || {};
  const match =
    !offline &&
    busReady(telemetry) &&
    !last?.reached &&
    (skill === "gripper"
      ? Math.abs(telemetry.joints[6].q_actual - args.value) < 0.015
      : skill === "move_preset"
        ? presets[args.preset]?.joints.every(
            (q, i) => Math.abs(telemetry.joints[i].q_actual - q) < 0.025,
          )
        : skill === "move_cartesian" &&
          Math.hypot(...args.xyz_m.map((x, i) => x - telemetry.tcp.xyz[i])) <
            0.005);
  useEffect(() => {
    if (!match) return;
    const timer = setTimeout(
      () =>
        setRows((rs) =>
          rs.map((r) => (r.id === last.id ? { ...r, reached: true } : r)),
        ),
      300,
    );
    return () => clearTimeout(timer);
  }, [match, last?.id]);
  useEffect(() => () => request.current?.abort(), []);
  useEffect(() => {
    if (!input.current) return;
    input.current.style.height = "auto";
    input.current.style.height = input.current.scrollHeight + "px";
  }, [text, panel, visible]);
  const bus = telemetry?.bus;
  const target = bus?.connected ? (bus.virtual ? "仿真" : "实机") : "未连接";
  const locked =
    offline || !bus?.connected
      ? "连接已断开"
      : telemetry.estop
        ? "急停已锁存"
        : telemetry.mode !== "MIT_JOINT"
          ? "请先使能并切至 MIT"
          : "";
  const control = mode === "control" || (mode === "auto" && !locked);
  const isChunk =
    text.trimStart().startsWith(chunkTool) || text.trimStart().startsWith("{");
  const blocked = offline || (control && locked && !isChunk);
  const history = rows
    .filter((r) => r.answer)
    .slice(-4)
    .map(
      (r) =>
        "用户 " +
        [r.prompt, ...(r.notes || [])].join("\n") +
        "\n助手 " +
        r.answer,
    )
    .join("\n")
    .slice(-1500);
  const tools = Object.keys(commands).filter((c) =>
    ("/" + c).startsWith(text.trim()),
  );
  const slash = !pending && text.startsWith("/");
  useEffect(() => {
    if (log.current && visible && follow.current)
      log.current.scrollTop = log.current.scrollHeight;
  }, [rows, pending, visible, panel]);
  function open(name) {
    if (pending) return;
    if (name === "chunk") {
      fillChunk();
      return;
    }
    setError("");
    setPanel(name);
    setStack(false);
    if (slash) setText("");
    if (name === "model")
      apiGet("/api/studio/models")
        .then(setModels)
        .catch((e) => setError(e.message));
  }
  function fillChunk(example = chunkExample) {
    setPanel("");
    setError("");
    setMode("control");
    setText(chunkTool + " " + JSON.stringify(example, null, 2));
  }
  function choose(next) {
    if (next.id !== model.id) setRows([]);
    setModel(next);
    open("");
  }
  async function send(e) {
    e.preventDefault();
    const prompt = text.trim();
    if (!prompt) return;
    if (
      prompt.length > 600 &&
      (pending || !(prompt.startsWith(chunkTool) || prompt.startsWith("{")))
    ) {
      setError("消息或引导最多 600 字");
      return;
    }
    if (pending) {
      if (!streamId || steering) return;
      setSteering(true);
      setError("");
      try {
        await apiPost("/api/harness/stream/" + streamId + "/steer", {
          text: prompt,
        });
        setText((value) => (value.trim() === prompt ? "" : value));
        follow.current = true;
      } catch (err) {
        setError(err.message);
      } finally {
        setSteering(false);
      }
      return;
    }
    if (prompt.startsWith("/")) {
      if (tools.length === 1) open(tools[0]);
      else setError("输入 /chunk、/model、/login、/tools 或 /mcp");
      return;
    }
    if (["tool:camera", "tool:control_arm"].includes(prompt)) {
      setMode(prompt === "tool:camera" ? "camera" : "control");
      setText("");
      return;
    }
    if (prompt === chunkTool) {
      fillChunk();
      return;
    }
    const direct = prompt.startsWith(chunkTool) || prompt.startsWith("{");
    let actionInput;
    if (direct) {
      if (!["auto", "control"].includes(mode) || offline) {
        setError("请连接工作台并切换到器灵或控臂模式");
        return;
      }
      try {
        actionInput = JSON.parse(
          prompt.slice(prompt.startsWith(chunkTool) ? chunkTool.length : 0),
        );
        if (!Array.isArray(actionInput?.frames))
          throw new Error("动作块需要 frames 数组");
      } catch (err) {
        setError("动作块 JSON 无效，" + err.message);
        return;
      }
    }
    if (direct && locked && actionInput.preview !== true) {
      setError(locked + "，仅可预览，请设置 preview 为 true");
      return;
    }
    if (blocked) return;
    const id = ++seq.current;
    const source =
      !direct && (mode === "camera" || (mode === "auto" && bus?.connected))
        ? bus.virtual
          ? "仿真视图"
          : "D415 RGB"
        : null;
    const row = {
      id,
      prompt,
      source,
      summary: "",
      answer: "",
      notes: guide.trim() ? [guide.trim()] : [],
    };
    const abort = new AbortController();
    request.current = abort;
    follow.current = true;
    setAway(false);
    setStack(false);
    setError("");
    setPending(true);
    setGuide("");
    setShowGuide(false);
    setText("");
    setRows((prev) => [...prev.slice(-39), row]);
    const patch = (update) =>
      setRows((prev) =>
        prev.map((r) => (r.id === id ? { ...r, ...update } : r)),
      );
    let answer = "",
      summary = "";
    const start = performance.now();
    try {
      const frame = source
        ? await readFrame(bus.virtual, () =>
            snapshot(mode === "auto" ? 512 : undefined),
          )
        : null;
      if (source && !frame) throw new Error("相机尚未就绪");
      if (frame) patch({ frame });
      const result = direct
        ? await apiPost("/api/harness/action-chunk", {
            backend: bus.backend,
            virtual: bus.virtual,
            input: actionInput,
          })
        : await stream(
            {
              prompt,
              guidance: guide.trim(),
              embodied: mode === "auto",
              history,
              model: model.id,
              virtual: bus.virtual,
              backend: bus.backend,
              chat_only: !control,
              jpeg: frame?.split(",")[1],
            },
            abort.signal,
            (event) => {
              if (event.type === "start") setStreamId(event.stream_id);
              if (event.type === "guided") {
                answer = "";
                summary = "";
                patch({ notes: event.notes, summary, answer });
              }
              if (event.type === "summary") {
                summary += event.text;
                patch({ summary });
              }
              if (event.type === "delta") {
                answer += event.text;
                patch({ answer });
              }
            },
          );
      if (!answer && summary && result.args.message === summary.trim())
        patch({ summary: "" });
      const seconds = ((performance.now() - start) / 1000).toFixed(2);
      if (result.tool === chunkTool) {
        patch({
          result,
          seconds,
          running: result.executed,
          answer: result.executed ? "已启动动作块" : "已预览动作块",
        });
        return;
      }
      const pick = result.skill === "pbvs_pick_place";
      patch(
        result.executed
          ? {
              result,
              answer: "已下发 " + describe(result),
              seconds,
              running: pick,
            }
          : {
              answer: String(result.args.message || answer || "请补充任务细节"),
              seconds,
            },
      );
    } catch (err) {
      if (direct) setText(prompt);
      patch({ error: abort.signal.aborted ? "生成已停止" : err.message });
    } finally {
      setStreamId("");
      setPending(false);
      request.current = null;
    }
  }
  if (!visible) return null;
  return (
    <section className="arm-chat" aria-label="模型对话">
      <div className="chat-head">
        <button
          className="pick-model"
          title="/model 切换模型"
          disabled={pending}
          onClick={() => open("model")}
        >
          <Bot size={18} />
          <b>{model.model.split("/").pop()}</b>
          <ChevronDown size={14} />
        </button>
        <a href="/d415" target="_blank" rel="noreferrer">
          视觉问答
        </a>
        {cards.length > 0 && !panel && (
          <button
            title="工具记录"
            aria-label="工具记录"
            aria-pressed={stack}
            onClick={() => setStack(!stack)}
          >
            <Layers size={16} />
            {cards.length}
          </button>
        )}
        <button
          aria-label="新对话"
          title="新对话"
          disabled={pending}
          onClick={() => {
            open("");
            setRows([]);
            setGuide("");
            setShowGuide(false);
            setText("");
          }}
        >
          <SquarePen size={17} />
        </button>
      </div>
      {["tools", "mcp"].includes(panel) ? (
        <Catalog
          initial={panel}
          close={() => open("")}
          pick={(name, example) => {
            if (name === chunkTool) {
              fillChunk(example);
              return;
            }
            setMode(name === "tool:camera" ? "camera" : "control");
            open("");
          }}
        />
      ) : panel === "login" ? (
        <Login onClose={() => open("")} onSave={choose} />
      ) : panel === "model" ? (
        <div className="model-list">
          <div>
            <b>切换模型</b>
            <button aria-label="关闭模型列表" onClick={() => open("")}>
              <IconX />
            </button>
          </div>
          {models.map((m) => (
            <button
              key={m.id}
              aria-pressed={m.id === model.id}
              onClick={() => choose(m)}
            >
              <b>{m.model}</b>
              <small>
                {m.host}
                {m.pi ? " · Pi AI" : ""}
              </small>
            </button>
          ))}
          <small>切换模型后开启新对话。</small>
          <button className="btn btn-primary" onClick={() => open("login")}>
            注册模型
          </button>
          {error && <p role="alert">{error}</p>}
        </div>
      ) : (
        <>
          <div className={ui.viewport}>
            {stack && (
              <div className="receipt-stack">
                <ToolCallStack tools={cards} activeCallId={cards[0].callId} />
              </div>
            )}
            <div
              className={ui.messages}
              role="log"
              ref={log}
              onScroll={(e) => {
                const el = e.currentTarget;
                follow.current =
                  el.scrollHeight - el.scrollTop - el.clientHeight < 36;
                setAway(!follow.current);
              }}
            >
              {!rows.length && (
                <div className="chat-welcome">
                  <span className="chat-avatar">
                    <Bot size={25} />
                  </span>
                  <strong>我是 B601</strong>
                  <p>
                    {mode === "auto"
                      ? target +
                        (locked ? " · 控臂不可用" : " · 视觉与控臂工具默认开启")
                      : control
                        ? target + " · 输入动作指令"
                        : mode === "camera"
                          ? "发送时读取一帧画面"
                          : "仅对话"}
                  </p>
                  {(control
                    ? [
                        ...(mode === "auto" && bus.virtual
                          ? ["找到方块并夹取它", "你看到了什么？"]
                          : ["移动到前探作业姿态"]),
                        "把夹爪开度调到 30%",
                        "回到待机姿态",
                      ]
                    : mode === "camera"
                      ? ["描述当前画面", "夹爪处于什么状态？"]
                      : ["介绍一下 B601 机械臂", "什么是末端位姿？"]
                  ).map((q) => (
                    <button
                      className={ui.suggestion}
                      key={q}
                      onClick={() => {
                        setText(q);
                        input.current.focus();
                      }}
                    >
                      {q}
                    </button>
                  ))}
                </div>
              )}
              <div className={ui.messageContent}>
                {rows.map((r, i) => {
                  const writing = pending && i === rows.length - 1;
                  const turnCards = receipts(r);
                  return (
                    <div className="chat-turn" key={r.id}>
                      <div className="bubble-line mine">
                        <span className="chat-avatar">
                          <User size={16} />
                        </span>
                        <div className="bubble">{r.prompt}</div>
                      </div>
                      {r.notes?.map((note, index) => (
                        <div className={ui.guideNote} key={index}>
                          <Brain size={14} />
                          引导 · {note}
                        </div>
                      ))}
                      <div className="bubble-line">
                        <span className="chat-avatar">
                          <Bot size={17} />
                        </span>
                        <div className="response">
                          {(r.summary || writing) && (
                            <details
                              className="thought"
                              open={!!r.result || (writing && !r.answer)}
                            >
                              <summary>
                                <Brain size={14} />
                                {writing && !r.answer
                                  ? "思考中…"
                                  : r.summary
                                    ? "思考摘要"
                                    : "正在回答"}
                                <ChevronDown size={13} />
                              </summary>
                              {r.summary}
                            </details>
                          )}
                          {turnCards.map((card) => (
                            <ToolCallCard key={card.callId} tool={card} />
                          ))}
                          {r.progress?.length > 0 && (
                            <div className={ui.timeline} aria-live="polite">
                              {r.progress.map((line, i) => (
                                <div key={i}>{line}</div>
                              ))}
                            </div>
                          )}
                          {r.answer && !r.result && (
                            <div
                              className={"bubble" + (writing ? " writing" : "")}
                            >
                              {r.answer.replace(/^\s*(正文|回答)[：:]\s*/, "")}
                            </div>
                          )}
                          {r.error && <span role="alert">{r.error}</span>}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
            {away && (
              <button
                className={ui.latest}
                aria-label="回到最新消息"
                onClick={() =>
                  (log.current.scrollTop = log.current.scrollHeight)
                }
              >
                <ArrowDown size={16} />
              </button>
            )}
          </div>
          {error && <p role="alert">{error}</p>}
          <div className={ui.footer}>
            {locked && (mode === "control" || mode === "auto") && (
              <small>{locked} · 只读，动作块仅可预览</small>
            )}
            {!pending && showGuide && (
              <input
                className={ui.guideInput}
                aria-label="本轮引导"
                maxLength={600}
                value={guide}
                onChange={(e) => setGuide(e.target.value)}
                placeholder="本轮引导，例如先看夹爪位置"
                autoFocus
              />
            )}
            <form className={ui.composer} onSubmit={send}>
              {slash && tools.length > 0 && (
                <div className="slash-list">
                  {tools.map((c) => (
                    <button type="button" key={c} onClick={() => open(c)}>
                      <code>/{c}</code>
                      {commands[c]}
                    </button>
                  ))}
                </div>
              )}
              <textarea
                aria-label="太初控制指令"
                ref={input}
                rows="1"
                className={ui.input}
                value={text}
                maxLength={16000}
                placeholder={
                  pending
                    ? "补充引导，按 Enter 重新生成"
                    : control && locked
                      ? locked
                      : "输入消息，或键入 / 查看命令"
                }
                onChange={(e) => {
                  setText(e.target.value);
                  setError("");
                }}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing
                  )
                    send(e);
                }}
              />

              <div className={ui.tools}>
                {pending ? (
                  <span className={ui.guideHint}>
                    <Brain size={15} />
                    {steering ? "提交中" : "引导思考"}
                  </span>
                ) : (
                  <>
                    <button
                      type="button"
                      title="模型命令"
                      aria-label="模型命令"
                      disabled={pending}
                      onClick={() => {
                        setText("/");
                        input.current.focus();
                      }}
                    >
                      <Slash size={16} />
                    </button>
                    <button
                      type="button"
                      title="工具和 MCP"
                      aria-label="工具"
                      disabled={pending}
                      onClick={() => open("tools")}
                    >
                      <Wrench size={17} />
                    </button>
                    <button
                      type="button"
                      title="引导思考"
                      aria-label="引导思考"
                      aria-pressed={showGuide}
                      disabled={pending}
                      onClick={() => {
                        setShowGuide(!showGuide);
                        if (showGuide) setGuide("");
                      }}
                    >
                      <Brain size={18} />
                    </button>
                  </>
                )}
              </div>
              <select
                aria-label="对话方式"
                value={mode}
                disabled={pending}
                onChange={(e) => setMode(e.target.value)}
              >
                <option value="auto">器灵 · {target}</option>
                <option value="control">控臂 · {target}</option>
                <option value="camera">相机 · {target}</option>
                <option value="chat">仅对话</option>
              </select>
              {pending ? (
                <>
                  <button
                    className={ui.action + " " + ui.send}
                    type="submit"
                    title="发送引导"
                    aria-label="发送引导"
                    disabled={!text.trim() || !streamId || steering}
                  >
                    <ArrowUp size={19} />
                  </button>
                  <button
                    type="button"
                    className={ui.action + " " + ui.stop}
                    aria-label="停止生成"
                    title="停止生成"
                    onClick={() => request.current?.abort()}
                  >
                    <Square size={14} fill="currentColor" />
                  </button>
                </>
              ) : (
                <button
                  className={ui.action + " " + ui.send}
                  type="submit"
                  aria-label="发送"
                  disabled={!text.trim() || (!slash && !!blocked)}
                >
                  <ArrowUp size={20} />
                </button>
              )}
            </form>
          </div>
        </>
      )}
    </section>
  );
}

// Studio tool catalog and live MCP discovery. Created on 2026-12-25, updated 2026-12-25
import { useEffect, useState } from "react";
import { apiGet, apiPost } from "../api.js";
import { IconX } from "./Icons.jsx";

const labels = {
  get_state: "读取状态",
  move_preset: "预设姿态",
  move_cartesian: "移动末端",
  set_mode: "切换模式",
  estop: "急停",
  enable: "使能",
  disable_recover: "失能恢复",
  move_pose: "七轴位姿",
  camera_frame: "相机帧",
  camera_point: "单点测距",
  camera_scene: "桌面场景",
  dynamic_grasp_status: "动态抓取状态",
  dynamic_grasp_start: "开始动态抓取",
  dynamic_grasp_stop: "停止动态抓取",
};

export function Catalog({ initial, close, pick }) {
  const [tab, setTab] = useState(initial);
  const [tools, setTools] = useState([]);
  const [mcp, setMcp] = useState([]);
  const [error, setError] = useState("");
  useEffect(() => {
    apiGet("/api/harness/tools")
      .then(setTools)
      .catch((e) => setError(e.message));
    apiPost("/mcp", { jsonrpc: "2.0", method: "tools/list", id: 1, params: {} })
      .then((r) => {
        if (!Array.isArray(r.result?.tools))
          throw new Error("未能读取 MCP 工具");
        setMcp(r.result.tools);
      })
      .catch((e) => setError(e.message));
  }, []);
  return (
    <div className="tool-catalog">
      <nav>
        <button aria-pressed={tab === "tools"} onClick={() => setTab("tools")}>
          工具 {tools.length}
        </button>
        <button aria-pressed={tab === "mcp"} onClick={() => setTab("mcp")}>
          MCP {mcp.length}
        </button>
        <button aria-label="返回对话" onClick={close}>
          <IconX />
        </button>
      </nav>
      {error && <p role="alert">{error}</p>}
      {tab === "tools" ? (
        tools.map((t) => (
          <section key={t.name}>
            <button onClick={() => pick(t.name, t.example)}>
              <b>{t.name}</b>
              <span>{t.example ? "填入 JSON" : "选用"}</span>
            </button>
            <p>
              {t.source && t.source + " · "}
              {t.description}
            </p>
            {t.example && (
              <details>
                <summary>输入格式</summary>
                <pre>{JSON.stringify(t.inputSchema, null, 2)}</pre>
              </details>
            )}
            {t.skills?.map((s) => (
              <details key={s.name}>
                <summary>
                  {s.name}
                  <small>{s.available ? "已开放" : "未接入对话"}</small>
                </summary>
                <p>{s.description}</p>
              </details>
            ))}
          </section>
        ))
      ) : (
        <>
          <small>来自 /mcp 的 tools/list。展开可查看参数，不会调用工具。</small>
          {mcp.map((t) => (
            <details key={t.name}>
              <summary>
                {labels[t.name.slice(5)] || t.name}
                <code>{t.name}</code>
              </summary>
              <p>{t.description}</p>
              <pre>{JSON.stringify(t.inputSchema, null, 2)}</pre>
            </details>
          ))}
        </>
      )}
    </div>
  );
}

export async function readFrame(virtual, snapshot) {
  if (virtual) return snapshot();
  const response = await fetch("/frame", { method: "POST" });
  if (!response.ok) throw new Error("未取得 D415 画面，请检查连接或稍后重试");
  const bytes = await response.arrayBuffer();
  const size = Number(response.headers.get("X-Split"));
  if (!size || size > bytes.byteLength) throw new Error("相机帧格式不正确");
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("相机帧读取失败"));
    reader.readAsDataURL(
      new Blob([bytes.slice(0, size)], { type: "image/jpeg" }),
    );
  });
}

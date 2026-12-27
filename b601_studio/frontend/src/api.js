// REST and WebSocket client with strict stop confirmation across server versions.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian

function checkStopEvidence(path, body, result) {
  const endpoint = path.split("?")[0];
  const joint = /^\/api\/joints\/(\d+)\/disable$/.exec(endpoint);
  const estop = endpoint === "/api/estop";
  const all = estop || endpoint === "/api/disable" || (endpoint === "/api/mode" && body?.mode === "IDLE");
  if (!joint && !all) return;
  const empty = (ids) => Array.isArray(ids) && ids.length === 0;
  const confirmed = result?.ok === true && result.mechanical_stop_verified === false && (joint
    ? result.can_id === Number(joint[1]) && result.motor_mode === "RESET" && empty(result.faults)
    : result.mode === "IDLE" && (!estop || result.estop === true) &&
      empty(result.unconfirmed_ids) && empty(result.unsafe_ids) &&
      Array.isArray(result.reset_ids) && result.reset_ids.length === 7 &&
      [1, 2, 3, 4, 5, 6, 7].every((id) => result.reset_ids.includes(id)));
  if (!confirmed) throw new Error("失能结果未确认，缺少完整的 RESET 反馈，请核查控制服务与现场状态");
}

export async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

export async function apiPost(path, body = null) {
  const opts = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  };
  if (body !== null) {
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  const result = await res.json();
  checkStopEvidence(path, body, result);
  return result;
}

export async function apiDelete(path) {
  const res = await fetch(path, { method: "DELETE" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

export function connectTelemetry(onMessage, onStatus) {
  let ws = null;
  let closed = false;

  function open() {
    if (closed) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
    ws.onopen = () => onStatus?.(true);
    ws.onmessage = (ev) => {
      try {
        onMessage(JSON.parse(ev.data));
      } catch {
        // ignore malformed packet
      }
    };
    ws.onclose = () => {
      onStatus?.(false);
      if (!closed) {
        setTimeout(open, 1000);
      }
    };
    ws.onerror = () => ws?.close();
  }

  open();
  return () => {
    closed = true;
    ws?.close();
  };
}

// Full-Duplex Multimodal WebSocket + WebAudio PCM16 Client for B601-RS Studio
const $ = (id) => document.getElementById(id);

const statePill = $("state-pill");
const logEl = $("log");
const waveCanvas = $("wave");
const waveCtx = waveCanvas.getContext("2d");
const camVideo = $("cam");

let ws = null;
let audioCtx = null;
let micStream = null;
let micNode = null;
let camStream = null;
let camTimer = null;
let speechRec = null;
let playTime = 0;
let activeSources = [];

function setState(st) {
  statePill.textContent = st;
  statePill.dataset.state = st;
}

function addLog(role, text) {
  const div = document.createElement("div");
  div.className = "msg";
  div.dataset.role = role;
  div.textContent = text;
  logEl.appendChild(div);
  logEl.scrollTop = logEl.scrollHeight;
}

function flushPlayback() {
  for (const src of activeSources) {
    try { src.stop(); } catch {}
  }
  activeSources = [];
  if (audioCtx) playTime = audioCtx.currentTime;
  if ("speechSynthesis" in window) {
    try { window.speechSynthesis.cancel(); } catch {}
  }
}

function playPcm16Base64(b64, sampleRate) {
  if (!audioCtx) return;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const int16 = new Int16Array(bytes.buffer);
  const buf = audioCtx.createBuffer(1, int16.length, sampleRate || 16000);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < int16.length; i++) ch[i] = int16[i] / 32768;

  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(audioCtx.destination);
  const now = audioCtx.currentTime;
  if (playTime < now + 0.01) playTime = now + 0.01;
  src.start(playTime);
  playTime += buf.duration;
  activeSources.push(src);
  src.onended = () => {
    activeSources = activeSources.filter((s) => s !== src);
  };
}

function drawWave(samples) {
  const w = waveCanvas.width, h = waveCanvas.height;
  waveCtx.clearRect(0, 0, w, h);
  waveCtx.strokeStyle = "#2dd4bf";
  waveCtx.lineWidth = 1.5;
  waveCtx.beginPath();
  const step = Math.max(1, Math.floor(samples.length / w));
  for (let x = 0; x < w; x++) {
    const v = samples[x * step] || 0;
    const y = h * 0.5 - v * h * 0.45;
    x === 0 ? waveCtx.moveTo(x, y) : waveCtx.lineTo(x, y);
  }
  waveCtx.stroke();
}

function downsampleTo16k(float32, inRate) {
  if (inRate === 16000) return float32;
  const ratio = inRate / 16000;
  const len = Math.floor(float32.length / ratio);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = float32[Math.floor(i * ratio)];
  return out;
}

async function startCameraStream() {
  if (!$("cam-toggle").checked) return;
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 } });
    camVideo.srcObject = camStream;
    camVideo.style.display = "block";
    const off = document.createElement("canvas");
    off.width = 320;
    off.height = 240;
    const ctx = off.getContext("2d");
    camTimer = setInterval(() => {
      if (!ws || ws.readyState !== WebSocket.OPEN || camVideo.readyState < 2) return;
      ctx.drawImage(camVideo, 0, 0, 320, 240);
      const jpegB64 = off.toDataURL("image/jpeg", 0.65).split(",")[1];
      ws.send(JSON.stringify({ type: "video", jpeg_b64: jpegB64 }));
    }, 1000);
  } catch (err) {
    addLog("barge_in", `摄像头打开失败：${err.message}`);
  }
}

async function startCall() {
  const qs = new URLSearchParams({
    spec: $("spec-input").value.trim() || "local:rule",
    dry_run: String($("dry-run").checked),
  });
  if ($("base-url").value.trim()) qs.set("base_url", $("base-url").value.trim());
  if ($("api-key").value.trim()) qs.set("api_key", $("api-key").value.trim());

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/voice?${qs}`);
  ws.binaryType = "arraybuffer";

  ws.onopen = async () => {
    $("btn-call").textContent = "结束通话";
    audioCtx = new AudioContext();
    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const src = audioCtx.createMediaStreamSource(micStream);
      micNode = audioCtx.createScriptProcessor(1024, 1, 1);
      micNode.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        drawWave(input);
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        const pcmF = downsampleTo16k(input, audioCtx.sampleRate);
        const pcm16 = new Int16Array(pcmF.length);
        for (let i = 0; i < pcmF.length; i++) {
          pcm16[i] = Math.max(-32768, Math.min(32767, Math.round(pcmF[i] * 32767)));
        }
        ws.send(pcm16.buffer);
      };
      src.connect(micNode);
      micNode.connect(audioCtx.destination);
    } catch (err) {
      addLog("tool", `未检测到麦克风（仍可文本全双工测试）：${err.message}`);
    }

    // Optional browser Web Speech ASR bridge for local: backends without cloud Whisper
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SR && ($("spec-input").value.startsWith("local:") || $("spec-input").value === "local")) {
      speechRec = new SR();
      speechRec.lang = "zh-CN";
      speechRec.continuous = true;
      speechRec.interimResults = false;
      speechRec.onresult = (e) => {
        const txt = e.results[e.results.length - 1][0].transcript.trim();
        if (txt && ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "text", text: txt }));
        }
      };
      try { speechRec.start(); } catch {}
    }
    await startCameraStream();
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "ready") {
      addLog("tool", `已连接全双工后端：${msg.backend} (${msg.spec})${msg.dry_run ? " [Dry-Run]" : ""}`);
    } else if (msg.type === "state") {
      setState(msg.state);
    } else if (msg.type === "audio_clear" || msg.type === "barge_in") {
      flushPlayback();
      if (msg.type === "barge_in") addLog("barge_in", `⚡ Barge-in 打断 (${msg.reason})`);
    } else if (msg.type === "audio_chunk") {
      playPcm16Base64(msg.pcm16_b64, msg.sample_rate);
    } else if (msg.type === "transcript") {
      addLog(msg.role, `${msg.role === "user" ? "你" : "B601"}：${msg.text}`);
    } else if (msg.type === "plan" || msg.type === "tool_result") {
      addLog("tool", `[${msg.type}] ${JSON.stringify(msg.step || msg)}`);
    } else if (msg.type === "error") {
      addLog("barge_in", `错误：${msg.detail}`);
    }
  };

  ws.onclose = () => stopCall();
}

function stopCall() {
  if (ws) { try { ws.close(); } catch {} ws = null; }
  if (speechRec) { try { speechRec.stop(); } catch {} speechRec = null; }
  if (camTimer) { clearInterval(camTimer); camTimer = null; }
  if (camStream) { camStream.getTracks().forEach((t) => t.stop()); camStream = null; camVideo.style.display = "none"; }
  if (micNode) { try { micNode.disconnect(); } catch {} micNode = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
  flushPlayback();
  if (audioCtx) { try { audioCtx.close(); } catch {} audioCtx = null; }
  $("btn-call").textContent = "开始全双工通话";
  setState("IDLE");
}

$("btn-call").addEventListener("click", () => (ws ? stopCall() : startCall()));
$("btn-estop").addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "text", text: "急停" }));
  } else {
    fetch("/api/estop", { method: "POST" }).catch(() => {});
  }
});
$("text-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("text-input").value.trim();
  if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({ type: "text", text }));
  $("text-input").value = "";
});

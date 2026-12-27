// Control panels, explicit stop feedback and offline lock.
// Created on 2026-12-19, updated 2026-12-25
// @author: https://github.com/Linmoqian
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, apiPost, connectTelemetry } from "./api.js";
import Viewport3D from "./components/Viewport3D.jsx";
import TaichuControl from "./components/TaichuControl.jsx";
import TopBar from "./components/TopBar.jsx";
import TcpHud from "./components/TcpHud.jsx";
import JointMitPanel from "./components/JointMitPanel.jsx";
import CartesianIkPanel from "./components/CartesianIkPanel.jsx";
import GravityCompPanel from "./components/GravityCompPanel.jsx";
import ImpedancePanel from "./components/ImpedancePanel.jsx";
import TrajectoryPanel from "./components/TrajectoryPanel.jsx";
import CanLabDrawer from "./components/CanLabDrawer.jsx";
import ShortcutModal from "./components/ShortcutModal.jsx";

const MAX_CAN_LOGS = 80;

function makeThrottled(fn, ms) {
  let last = 0;
  let timer = null;
  return (...args) => {
    const now = performance.now();
    if (now - last >= ms) {
      last = now;
      fn(...args);
    } else {
      clearTimeout(timer);
      timer = setTimeout(() => {
        last = performance.now();
        fn(...args);
      }, ms);
    }
  };
}

export default function App() {
  const [robotModel, setRobotModel] = useState(null);
  const [telemetry, setTelemetry] = useState(null);
  const [wsOnline, setWsOnline] = useState(false);
  const [wsOfflineLocked, setWsOfflineLocked] = useState(false);
  const [activeView, setActiveView] = useState("MIT_JOINT");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [chatOpen, setChatOpen] = useState(true);
  const [switching, setSwitching] = useState(false);
  const [hardware, setHardware] = useState({interface:"t2can", channel:"COM10"});
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [canLogs, setCanLogs] = useState([]);
  const [toast, setToast] = useState("");

  const viewportRef = useRef(null);
  const toastTimerRef = useRef(null);
  const offlineTimerRef = useRef(null);
  const latestTelemetryRef = useRef(null);

  const showToast = useCallback((msg) => {
    setToast(msg);
    clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(""), 2400);
  }, []);

  async function switchBus(target) {
    if (!wsOnline || switching) return;
    setSwitching(true);
    try {
      const result = await apiPost("/api/can/switch", {...target, bitrate:1000000});
      if (!result.virtual) setHardware(target);
      setCanLogs([]);
      showToast(result.virtual ? "已连接仿真机械臂" : `已连接 ${result.backend} · 失能 IDLE`);
      return true;
    } catch (err) {
      showToast("切换失败 · " + err.message);
      return false;
    } finally {
      setSwitching(false);
    }
  }

  // Load static URDF + parameter catalog + initial state, then open 30 Hz WebSocket
  useEffect(() => {
    let disconnect = () => {};
    let cancelled = false;

    Promise.all([apiGet("/api/robot/model"), apiGet("/api/state")])
      .then(([modelData, initState]) => {
        if (cancelled) return;
        setRobotModel(modelData);
        setTelemetry(initState);
        latestTelemetryRef.current = initState;
        if (initState.can_frames?.length) {
          setCanLogs(initState.can_frames.slice(-MAX_CAN_LOGS));
        }

        disconnect = connectTelemetry(
          (state) => {
            latestTelemetryRef.current = state;
            setTelemetry(state);
            if (state.mode && state.mode !== "IDLE") {
              setActiveView(state.mode);
            }
            if (state.can_frames?.length) {
              setCanLogs((prev) => {
                const merged = prev.concat(state.can_frames);
                return merged.length > MAX_CAN_LOGS ? merged.slice(-MAX_CAN_LOGS) : merged;
              });
            }
          },
          (online) => {
            setWsOnline(online);
            if (online) {
              clearTimeout(offlineTimerRef.current);
              setWsOfflineLocked(false);
            } else {
              clearTimeout(offlineTimerRef.current);
              offlineTimerRef.current = setTimeout(() => {
                setWsOfflineLocked(true);
              }, 500);
            }
          }
        );
      })
      .catch((err) => showToast(`初始化失败: ${err.message}`));

    return () => {
      cancelled = true;
      clearTimeout(offlineTimerRef.current);
      disconnect();
    };
  }, [showToast]);

  const sendMitThrottled = useMemo(
    () =>
      makeThrottled(async (canId, payload) => {
        try {
          await apiPost(`/api/joints/${canId}/mit`, payload);
        } catch (err) {
          showToast(err.message);
        }
      }, 28),
    [showToast]
  );

  const sendIkThrottled = useMemo(
    () =>
      makeThrottled(async (xyz, rpy = null, lockOri = null, gripper = null) => {
        try {
          await apiPost("/api/move/cartesian", {
            xyz,
            rpy,
            lock_orientation: lockOri,
            gripper,
          });
        } catch (err) {
          showToast(err.message);
        }
      }, 35),
    [showToast]
  );

  const handleEstop = useCallback(async () => {
    try {
      await apiPost("/api/estop");
      showToast("急停已锁存，七轴回报 RESET，机械停稳未验证");
    } catch (err) {
      showToast(err.message);
    }
  }, [showToast]);

  const handleTogglePower = useCallback(async () => {
    const cur = latestTelemetryRef.current;
    try {
      if (!cur) {
        showToast("未收到遥测，禁止使能");
        return;
      }
      if (cur.mode === "IDLE" || cur.estop) {
        await apiPost("/api/enable");
        showToast("全部 7 路 RobStride 电机已使能");
      } else {
        await apiPost("/api/disable");
        showToast("七轴回报 RESET，机械停稳未验证");
      }
    } catch (err) {
      showToast(err.message);
    }
  }, [showToast]);

  const handleToggleSafetyProfile = useCallback(async () => {
    const curProf = latestTelemetryRef.current?.safety?.profile ?? "SAFE_DEBUG";
    const nextProf = curProf === "SAFE_DEBUG" ? "FULL_POWER" : "SAFE_DEBUG";
    if (
      nextProf === "FULL_POWER" &&
      !window.confirm(
        "确认解锁【全功率模式】？\nRS-06 力矩上限将由 18 Nm 提升至 36 Nm，最高角速度提升至 4.0 rad/s。请确认工作区域安全。"
      )
    ) {
      return;
    }
    try {
      const res = await apiPost("/api/safety/profile", { profile: nextProf });
      showToast(`安全档位已切换：${res.profile_label} (限速 ${res.max_joint_vel} rad/s)`);
    } catch (err) {
      showToast(err.message);
    }
  }, [showToast]);

  const handleSelectMode = useCallback(
    async (modeId) => {
      try {
        await apiPost("/api/mode", { mode: modeId });
        setActiveView(modeId);
        if (modeId === "GRAVITY_COMP") {
          showToast("已切换至零重力自由示教模式 (Kp = 0)");
        } else if (modeId === "CARTESIAN_IK") {
          showToast("末端 IK 模式：可在 3D 视口直接拖动目标轴");
        }
      } catch (err) {
        showToast(err.message);
      }
    },
    [showToast]
  );

  const handleIkDrag = useCallback(
    (urdfXyz) => {
      const curMode = latestTelemetryRef.current?.mode;
      if (curMode === "IMPEDANCE") {
        apiPost("/api/impedance", { target_xyz_m: urdfXyz }).catch(() => {});
        return;
      }
      const tcp = latestTelemetryRef.current?.tcp;
      const lockOri = Boolean(tcp?.lock_orientation);
      const rpy = lockOri ? tcp?.target_rpy : null;
      sendIkThrottled(urdfXyz, rpy, lockOri);
    },
    [sendIkThrottled]
  );

  // Global keyboard shortcuts (automatically ignored when typing in inputs)
  useEffect(() => {
    const onKeyDown = (ev) => {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      const key = ev.key.toLowerCase();

      if (ev.code === "Space") {
        ev.preventDefault();
        handleEstop();
      } else if (ev.code === "Escape") {
        if (shortcutsOpen) {
          setShortcutsOpen(false);
        } else if (latestTelemetryRef.current?.waypoints?.playing) {
          apiPost("/api/trajectory/stop")
            .then(() => showToast("轨迹已停止"))
            .catch(() => {});
        } else if (drawerOpen) {
          setDrawerOpen(false);
        }
      } else if (ev.key === "?" || (ev.shiftKey && ev.code === "Slash")) {
        ev.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (key === "1") {
        handleSelectMode("MIT_JOINT");
      } else if (key === "2") {
        handleSelectMode("CARTESIAN_IK");
      } else if (key === "3") {
        handleSelectMode("GRAVITY_COMP");
      } else if (key === "4") {
        handleSelectMode("IMPEDANCE");
      } else if (key === "5") {
        handleSelectMode("TRAJECTORY");
      } else if (key === "e") {
        handleTogglePower();
      } else if (key === "r") {
        viewportRef.current?.resetCamera();
        showToast("已重置视角");
      } else if (key === "h") {
        apiPost("/api/move/preset/home")
          .then(() => showToast("平滑回到待机姿态"))
          .catch((err) => showToast(err.message));
      } else if (key === "g") {
        const curFf = latestTelemetryRef.current?.gravity?.feedforward ?? true;
        apiPost("/api/gravity", { feedforward: !curFf })
          .then(() => showToast(!curFf ? "重力前馈：开" : "重力前馈：关"))
          .catch((err) => showToast(err.message));
      } else if (key === "k") {
        apiPost("/api/waypoints/record", { duration: 1.8 })
          .then(() => showToast("已记录路点"))
          .catch((err) => showToast(err.message));
      } else if (key === "p") {
        const playing = latestTelemetryRef.current?.waypoints?.playing;
        if (playing) {
          apiPost("/api/trajectory/stop")
            .then(() => showToast("轨迹已停止"))
            .catch((err) => showToast(err.message));
        } else {
          apiPost("/api/trajectory/play", { loop: false })
            .then(() => showToast("开始播放轨迹"))
            .catch((err) => showToast(err.message));
        }
      } else if (ev.code === "Backquote") {
        ev.preventDefault();
        setDrawerOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleEstop, handleSelectMode, handleTogglePower, drawerOpen, shortcutsOpen, showToast]);

  return (
    <div className={`app-shell ${drawerOpen ? "drawer-open" : ""}`}>
      <Viewport3D
        ref={viewportRef}
        urdf={robotModel?.urdf ?? null}
        telemetry={telemetry}
        onIkDrag={handleIkDrag}
      />

      <TopBar
        hardware={hardware}
        switching={switching}
        onSwitchBus={switchBus}
        telemetry={telemetry}
        wsOnline={wsOnline}
        activeView={activeView}
        onSelectMode={mode=>{setChatOpen(false);handleSelectMode(mode);}}
        onTogglePower={handleTogglePower}
        onToggleSafetyProfile={handleToggleSafetyProfile}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onEstop={handleEstop}
      />

      <TcpHud telemetry={telemetry} onResetCamera={() => viewportRef.current?.resetCamera()} />

      {(wsOfflineLocked || (telemetry?.estop && telemetry?.safety?.last_trip_reason)) && (
        <div className="safety-banner" role="alert">
          {wsOfflineLocked
            ? "控制链路断连 > 500 ms，已锁定操控面板，正在重连..."
            : `急停锁存：${telemetry.safety.last_trip_reason}`}
        </div>
      )}

      <aside
        className={`inspector ${chatOpen ? "chat-open" : ""} ${wsOfflineLocked ? "inspector-locked" : ""}`}
        aria-label="机械臂控制面板"
        aria-disabled={wsOfflineLocked}
      >
        <div className="panel-tabs">
          <button aria-pressed={chatOpen} onClick={()=>setChatOpen(true)}>对话</button>
          <button aria-pressed={!chatOpen} onClick={()=>setChatOpen(false)}>手动控制</button>
        </div>
        <TaichuControl visible={chatOpen} snapshot={(maxSide)=>viewportRef.current?.snapshot(maxSide)} presets={robotModel?.presets ?? {}} key={telemetry?.bus?.backend} telemetry={telemetry} offline={!wsOnline || switching} />
        <div hidden={chatOpen}>
        {activeView === "MIT_JOINT" && (
          <JointMitPanel
            urdf={robotModel?.urdf}
            presets={robotModel?.presets ?? {}}
            telemetry={telemetry}
            onMitChange={sendMitThrottled}
            onToast={showToast}
          />
        )}
        {activeView === "CARTESIAN_IK" && (
          <CartesianIkPanel telemetry={telemetry} onSendIk={sendIkThrottled} />
        )}
        {activeView === "GRAVITY_COMP" && (
          <GravityCompPanel telemetry={telemetry} onToast={showToast} offline={wsOfflineLocked} />
        )}
        {activeView === "IMPEDANCE" && (
          <ImpedancePanel telemetry={telemetry} onToast={showToast} />
        )}
        {activeView === "TRAJECTORY" && (
          <TrajectoryPanel telemetry={telemetry} onToast={showToast} />
        )}
        </div>
      </aside>

      <CanLabDrawer
        onSwitchBus={switchBus}
        switching={switching}
        offline={wsOfflineLocked}
        open={drawerOpen}
        onToggleOpen={() => setDrawerOpen((v) => !v)}
        telemetry={telemetry}
        parameters={robotModel?.parameters ?? []}
        canLogs={canLogs}
        onClearCanLogs={() => setCanLogs([])}
        onToast={showToast}
      />

      <ShortcutModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />

      <div className={`toast ${toast ? "show" : ""}`} role="status" aria-live="polite">
        {toast}
      </div>
    </div>
  );
}

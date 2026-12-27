// Studio connection target, modes and power controls.
// Created on 2026-12-19, updated 2026-12-25
import {
  IconCrosshair,
  IconFeather,
  IconKeyboard,
  IconOctagonAlert,
  IconPower,
  IconRoute,
  IconShield,
  IconSliders,
  IconZap,
} from "./Icons.jsx";

const MODES = [
  { id: "MIT_JOINT", label: "MIT", keyHint: "1", Icon: IconSliders, title: "关节 MIT 控制 (快捷键 1)" },
  { id: "CARTESIAN_IK", label: "IK", keyHint: "2", Icon: IconCrosshair, title: "末端逆运动学 (快捷键 2)" },
  { id: "GRAVITY_COMP", label: "重力", keyHint: "3", Icon: IconFeather, title: "零重力自由示教 (快捷键 3)" },
  { id: "IMPEDANCE", label: "柔顺", keyHint: "4", Icon: IconShield, title: "笛卡尔阻抗柔顺控制 (快捷键 4)" },
  { id: "TRAJECTORY", label: "轨迹", keyHint: "5", Icon: IconRoute, title: "轨迹录制与回放 (快捷键 5)" },
];

export default function TopBar({
  hardware, switching, onSwitchBus,
  telemetry,
  wsOnline,
  activeView,
  onSelectMode,
  onTogglePower,
  onToggleSafetyProfile,
  onOpenShortcuts,
  onEstop,
}) {
  const isIdle = !telemetry || telemetry.mode === "IDLE";
  const isEstop = Boolean(telemetry?.estop);
  const safety = telemetry?.safety;
  const isFullPower = safety?.profile === "FULL_POWER";

  const markClass = isEstop
    ? "brand-mark estop"
    : isIdle
      ? "brand-mark idle"
      : "brand-mark";

  const bus = telemetry?.bus;
  const busText = switching ? "连接切换中…" : !wsOnline
    ? "离线重连..."
    : !bus?.connected ? "总线未连接"
    : telemetry
      ? `${telemetry.bus.virtual ? "SIM" : telemetry.bus.backend} · ${Math.round(telemetry.loop_hz)} Hz`
      : "...";

  const powerLabel = isEstop ? "复位" : isIdle ? "使能" : "运行";

  return (
    <header className="topbar">
      <div className="brand">
        <span className={markClass} aria-hidden="true" />
        <div className="brand-text">
          <span className="brand-title">B601-RS</span>
          <span className="brand-sub mono">{busText}</span>
        </div>
        <div className="arm-target" role="group" aria-label="连接机械臂">
          {[true,false].map(virtual => {
            const selected = bus?.connected && bus.virtual === virtual;
            return <button type="button" key={String(virtual)} aria-pressed={Boolean(selected)}
              disabled={!wsOnline || switching || selected}
              title={virtual ? "切换至内置仿真" : `连接 ${hardware.interface} · ${hardware.channel}，可在总线面板修改`}
              onClick={() => onSwitchBus(virtual ? {interface:"virtual",channel:"vcan0"} : hardware)}>
              {virtual ? "仿真" : "实机"}
            </button>;
          })}
        </div>
      </div>

      <nav className="mode-switch" role="tablist" aria-label="控制模式">
        {MODES.map(({ id, label, keyHint, Icon, title }) => (
          <button
            key={id}
            type="button"
            role="tab"
            title={title}
            aria-selected={activeView === id}
            className={`mode-btn ${activeView === id ? "active" : ""}`}
            onClick={() => onSelectMode(id)}
          >
            <Icon size={14} />
            <span>{label}</span>
            <kbd className="kbd-mini">{keyHint}</kbd>
          </button>
        ))}
      </nav>

      <div className="topbar-actions">
        <button
          type="button"
          className={`btn btn-icon-label btn-subtle ${isFullPower ? "warn-state" : ""}`}
          title="切换功率档位：50% 安全限幅 / 100% 全功率"
          onClick={onToggleSafetyProfile}
        >
          {isFullPower ? <IconZap size={14} /> : <IconShield size={14} />}
          <span className="mono">{isFullPower ? "100%" : "50%"}</span>
        </button>

        <button
          type="button"
          className={`btn btn-icon-label btn-subtle ${!isIdle && !isEstop ? "active-state" : ""}`}
          title="使能或失能全部电机 (快捷键 E)"
          onClick={onTogglePower}
        >
          <IconPower size={14} />
          <span>{powerLabel}</span>
          <kbd className="kbd-mini">E</kbd>
        </button>

        <button
          type="button"
          className="btn btn-icon-only btn-subtle"
          title="快捷键速查 (快捷键 ?)"
          onClick={onOpenShortcuts}
        >
          <IconKeyboard size={15} />
        </button>

        <button
          type="button"
          className="btn btn-icon-label btn-danger"
          title="全臂急停并保存 5s 黑匣子 (快捷键 Space)"
          onClick={onEstop}
        >
          <IconOctagonAlert size={14} />
          <span>急停</span>
          <kbd className="kbd-mini kbd-danger">Space</kbd>
        </button>
      </div>
    </header>
  );
}

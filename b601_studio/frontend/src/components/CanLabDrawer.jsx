// Frontier simulation policy controls and offline lock.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
import { useEffect, useState } from "react";
import { apiGet, apiPost } from "../api.js";
import CommissioningView from "./CommissioningView.jsx";
import FrontierView from "./FrontierView.jsx";
import ScopeView from "./ScopeView.jsx";
import Stage3BenchView from "./Stage3BenchView.jsx";
import {
  IconActivity,
  IconChevronUp,
  IconCpu,
  IconEraser,
  IconPlug,
  IconRadio,
  IconRefresh,
  IconSave,
  IconSend,
  IconTarget,
  IconTerminal,
  IconZap,
} from "./Icons.jsx";

const DEFAULT_CHANNEL_BY_IFACE = {
  virtual: "vcan0",
  socketcan: "can0",
  pcan: "PCAN_USBBUS1",
  gs_usb: "0",
  slcan: "COM3",
  canalystii: "0",
};

const LAB_TABS = [
  { id: "scope", label: "示波器", Icon: IconActivity },
  { id: "commissioning", label: "标定", Icon: IconTarget },
  { id: "stage3", label: "闭环", Icon: IconZap },
  { id: "frontier", label: "前沿", Icon: IconCpu },
  { id: "sniffer", label: "抓包", Icon: IconTerminal },
  { id: "params", label: "参数", Icon: IconCpu },
  { id: "raw", label: "原始帧", Icon: IconSend },
  { id: "hardware", label: "总线", Icon: IconPlug },
  { id: "audit", label: "黑匣子", Icon: IconSave },
];

export default function CanLabDrawer({
  offline,
  open,
  onToggleOpen,
  telemetry,
  parameters,
  canLogs,
  onClearCanLogs,
  onToast,
}) {
  const [activeLab, setActiveLab] = useState("sniffer");
  const [captureMit, setCaptureMit] = useState(true);

  // Param tab state
  const [motorId, setMotorId] = useState(1);
  const [paramName, setParamName] = useState("VBUS");
  const [paramValue, setParamValue] = useState("");
  const [paramResult, setParamResult] = useState("等待读写操作...");
  const [scanResult, setScanResult] = useState("点击“扫描总线”查看 ID 1–7 在线 MCU UUID");

  // Raw frame tab state
  const [rawCommType, setRawCommType] = useState(17);
  const [rawExtra, setRawExtra] = useState("00FD");
  const [rawDevId, setRawDevId] = useState(1);
  const [rawData, setRawData] = useState("1C 70 00 00 00 00 00 00");
  const [rawResponse, setRawResponse] = useState(
    "默认示例：读取 ID 1 电机参数 0x701C (VBUS 母线电压，小端序 1C 70)。点击发送查看真实 29 位往返帧。"
  );

  // Hardware switcher state
  const [hwIface, setHwIface] = useState("virtual");
  const [hwChannel, setHwChannel] = useState("vcan0");
  const [hwInfoText, setHwInfoText] = useState("正在获取总线信息...");

  // Audit & blackbox tab state
  const [auditEvents, setAuditEvents] = useState([]);
  const [blackboxFiles, setBlackboxFiles] = useState([]);

  const lastFrame = canLogs.length > 0 ? canLogs[canLogs.length - 1] : null;
  const txCount = telemetry?.bus?.tx_count ?? 0;
  const rxCount = telemetry?.bus?.rx_count ?? 0;

  const ctVal = Number(rawCommType) & 0x1f;
  const exVal = (parseInt(rawExtra || "0", 16) || 0) & 0xffff;
  const idVal = Number(rawDevId || 1) & 0xff;
  const previewExtId = (((ctVal << 24) | (exVal << 8) | idVal) >>> 0)
    .toString(16)
    .toUpperCase()
    .padStart(8, "0");

  async function refreshHardwareInfo() {
    try {
      const info = await apiGet("/api/can/interfaces");
      const detectedText =
        info.detected && info.detected.length > 0
          ? info.detected.map((d) => `  • ${d.interface} : ${d.channel}`).join("\n")
          : "  (未检测到已插入的物理 USB-CAN 适配器)";
      setHwInfoText(
        `当前总线: ${info.active.backend}\n` +
          `系统环境: ${info.os} | python-can: ${info.python_can_installed ? "已安装" : "未安装"}\n` +
          `检测到设备:\n${detectedText}\n` +
          (info.probe_note ? `\n提示: ${info.probe_note}\n` : "") +
          `\n安全机制: 切换至真机总线后默认保持【失能 IDLE】状态，请确认周边清空后再使能。`
      );
    } catch (err) {
      setHwInfoText(err.message);
    }
  }

  async function refreshAuditLogs() {
    try {
      const [evRes, bbRes] = await Promise.all([
        apiGet("/api/logs/events?limit=25"),
        apiGet("/api/logs/blackbox"),
      ]);
      setAuditEvents((evRes.events || []).slice().reverse());
      setBlackboxFiles(bbRes.files || []);
    } catch (err) {
      onToast(err.message);
    }
  }

  useEffect(() => {
    if (open && activeLab === "hardware") {
      refreshHardwareInfo();
    } else if (open && activeLab === "audit") {
      refreshAuditLogs();
    }
  }, [open, activeLab, telemetry?.blackbox?.last_saved_file, telemetry?.blackbox?.last_failed_file]);

  async function handleScanBus() {
    try {
      const res = await apiPost("/api/can/scan");
      const lines = res.devices.map(
        (d) => `ID ${d.can_id} (${d.model.toUpperCase()}) · ${d.online ? `在线 UUID=${d.uuid}` : "离线"}`
      );
      setScanResult(lines.join("\n"));
      onToast(`总线扫描完成：发现 ${res.devices.filter((d) => d.online).length}/7 台电机`);
    } catch (err) {
      onToast(err.message);
    }
  }

  async function handleReadParam() {
    try {
      const res = await apiGet(`/api/can/param/${motorId}/${paramName}`);
      setParamResult(
        `[READ OK] ID ${res.can_id} · ${res.name} (${res.param_id}) = ${res.value} ${res.unit}\n说明: ${res.description}`
      );
    } catch (err) {
      setParamResult(`[READ ERR] ${err.message}`);
    }
  }

  async function handleWriteParam() {
    if (paramValue === "") {
      onToast("请先输入要写入的参数值");
      return;
    }
    try {
      const res = await apiPost(`/api/can/param/${motorId}`, {
        param_name: paramName,
        value: parseFloat(paramValue),
      });
      setParamResult(`[WRITE OK] ID ${res.can_id} · ${res.name} ← ${res.value}`);
    } catch (err) {
      setParamResult(`[WRITE ERR] ${err.message}`);
    }
  }

  async function handleSendRaw() {
    try {
      const res = await apiPost("/api/can/raw", {
        comm_type: ctVal,
        extra_data: exVal,
        device_id: idVal,
        data_hex: rawData,
      });
      setRawResponse(
        `TX: ${res.tx.ext_id}  [${res.tx.data_hex}]\n    ${res.tx.summary}\n\n` +
          (res.rx
            ? `RX: ${res.rx.ext_id}  [${res.rx.data_hex}]\n    ${res.rx.summary}\n    ${JSON.stringify(res.rx.decoded)}`
            : "RX: (无返回帧)")
      );
    } catch (err) {
      setRawResponse(`发送失败: ${err.message}`);
    }
  }

  async function handleSwitchBus() {
    if (
      hwIface !== "virtual" &&
      !window.confirm(
        `确认切换至物理 CAN 总线 (${hwIface}:${hwChannel})？\n切换后系统将强制保持失能 IDLE 与 50% 安全限幅。`
      )
    ) {
      return;
    }
    try {
      const res = await apiPost("/api/can/switch", {
        interface: hwIface,
        channel: hwChannel,
        bitrate: 1000000,
      });
      onToast(`已切换至 ${res.backend}`);
      refreshHardwareInfo();
    } catch (err) {
      onToast(`切换失败: ${err.message}`);
    }
  }

  const visibleRows = open ? canLogs.slice(-36).reverse() : [];

  return (
    <section className="can-drawer" aria-label="CAN 2.0B 底层协议实验室">
      <div className="drawer-bar" onClick={onToggleOpen} title="展开/收起 CAN 实验室 (快捷键 `)">
        <div className="drawer-bar-left">
          <span className="drawer-chevron">
            <IconChevronUp size={14} />
          </span>
          <IconTerminal size={13} />
          <span className="drawer-title">CAN 2.0B</span>
          <kbd className="kbd-mini">`</kbd>
          <span className="can-ticker mono">
            {lastFrame ? `${lastFrame.dir} ${lastFrame.ext_id} · ${lastFrame.summary}` : "等待报文..."}
          </span>
        </div>
        <div className="drawer-bar-right mono">
          <span>
            TX {txCount} / RX {rxCount}
          </span>
        </div>
      </div>

      <div className="drawer-body">
        <div className="lab-tabs">
          {LAB_TABS.map(({ id, label, Icon }) => (
            <button
              key={id}
              type="button"
              className={`lab-tab ${activeLab === id ? "active" : ""}`}
              onClick={() => setActiveLab(id)}
            >
              <Icon size={13} />
              <span>{label}</span>
            </button>
          ))}
        </div>

        {activeLab === "scope" && <ScopeView telemetry={telemetry} />}

        {activeLab === "commissioning" && (
          <CommissioningView telemetry={telemetry} onToast={onToast} />
        )}

        {activeLab === "stage3" && <Stage3BenchView onToast={onToast} />}

        {activeLab === "sniffer" && (
          <div className="lab-pane active">
            <div className="lab-toolbar">
              <label className="toggle-inline">
                <input
                  type="checkbox"
                  checked={captureMit}
                  onChange={async (e) => {
                    const checked = e.target.checked;
                    setCaptureMit(checked);
                    await apiPost("/api/can/capture", { capture_periodic: checked });
                  }}
                />
                <span>MIT 周期帧</span>
              </label>
              <button type="button" className="btn btn-icon-label btn-subtle btn-sm" onClick={handleScanBus}>
                <IconRadio size={13} />
                <span>扫描 ID 1–7</span>
              </button>
              <button
                type="button"
                className="btn btn-icon-label btn-subtle btn-sm"
                onClick={async () => {
                  onClearCanLogs();
                  await apiPost("/api/can/clear");
                }}
              >
                <IconEraser size={13} />
                <span>清空</span>
              </button>
            </div>
            <div className="can-table-wrap">
              <table className="can-table mono">
                <thead>
                  <tr>
                    <th>方向</th>
                    <th>29-bit ExtID</th>
                    <th>Type</th>
                    <th>Extra (23..8)</th>
                    <th>ID</th>
                    <th>Data (8 Bytes)</th>
                    <th>协议解码</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleRows.map((f) => (
                    <tr key={`${f.seq}-${f.dir}`}>
                      <td className={f.dir === "TX" ? "dir-tx" : "dir-rx"}>{f.dir}</td>
                      <td>{f.ext_id}</td>
                      <td>{f.comm_type}</td>
                      <td>{f.extra_hex}</td>
                      <td>{f.motor_id}</td>
                      <td>{f.data_hex}</td>
                      <td>{f.summary}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {activeLab === "params" && (
          <div className="lab-pane active">
            <div className="lab-grid">
              <div className="lab-card">
                <h3>寄存器读写 (Type 17 / 18)</h3>
                <div className="form-row">
                  <label>电机 ID</label>
                  <select value={motorId} onChange={(e) => setMotorId(Number(e.target.value))}>
                    <option value={1}>ID 1 · J1 (RS-06)</option>
                    <option value={2}>ID 2 · J2 (RS-06)</option>
                    <option value={3}>ID 3 · J3 (RS-06)</option>
                    <option value={4}>ID 4 · J4 (RS-00)</option>
                    <option value={5}>ID 5 · J5 (RS-00)</option>
                    <option value={6}>ID 6 · J6 (RS-00)</option>
                    <option value={7}>ID 7 · 夹爪 (RS-00)</option>
                  </select>
                </div>
                <div className="form-row">
                  <label>参数名</label>
                  <select value={paramName} onChange={(e) => setParamName(e.target.value)}>
                    {parameters.map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.id} · {p.name} ({p.description})
                        {p.writable ? "" : " [只读]"}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="form-row">
                  <label>写入值</label>
                  <input
                    type="number"
                    step="any"
                    value={paramValue}
                    onChange={(e) => setParamValue(e.target.value)}
                    placeholder="仅写入时填写"
                  />
                </div>
                <div className="btn-row">
                  <button type="button" className="btn btn-subtle btn-sm" onClick={handleReadParam}>
                    读取参数
                  </button>
                  <button type="button" className="btn btn-primary btn-sm" onClick={handleWriteParam}>
                    写入参数
                  </button>
                </div>
                <div className="lab-output mono">{paramResult}</div>
              </div>

              <div className="lab-card">
                <h3>零点与故障演练</h3>
                <p className="panel-hint">在仿真总线上演练设零 (Type 6) 及故障帧 (Type 21) 解码与清除。</p>
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-icon-label btn-subtle btn-sm"
                    onClick={async () => {
                      if (!window.confirm(`确认将 ID ${motorId} 设为机械零位 (Type 6)？\n提示：目标电机须处于失能 (RESET) 状态。`)) {
                        return;
                      }
                      try {
                        await apiPost(`/api/joints/${motorId}/zero`);
                        onToast(`ID ${motorId} 已设零`);
                      } catch (err) {
                        onToast(err.message);
                      }
                    }}
                  >
                    <IconTarget size={13} />
                    <span>设零</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-subtle btn-sm"
                    onClick={async () => {
                      try {
                        await apiPost(`/api/joints/${motorId}/disable?clear_fault=true`);
                        onToast(`J${motorId} 回报 RESET，故障位已清除`);
                      } catch (err) {
                        onToast(err.message);
                      }
                    }}
                  >
                    清故障
                  </button>
                </div>
                <div className="btn-row">
                  {[
                    { key: "overtemperature", label: "模拟过温" },
                    { key: "stall", label: "模拟堵转" },
                    { key: "undervoltage", label: "模拟欠压" },
                  ].map((f) => (
                    <button
                      key={f.key}
                      type="button"
                      className="btn btn-subtle btn-sm"
                      onClick={async () => {
                        try {
                          await apiPost("/api/sim/fault", { can_id: motorId, fault_name: f.key });
                          onToast(`已在 ID ${motorId} 注入 ${f.key} 故障，请在抓包表查看 Type 21 帧`);
                        } catch (err) {
                          onToast(err.message);
                        }
                      }}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
                <div className="lab-output mono">{scanResult}</div>
              </div>
            </div>
          </div>
        )}

        {activeLab === "raw" && (
          <div className="lab-pane active">
            <div className="raw-layout">
              <div className="raw-form">
                <div className="form-row">
                  <label>Comm Type (28..24)</label>
                  <select value={rawCommType} onChange={(e) => setRawCommType(Number(e.target.value))}>
                    <option value={0}>0 · GET_DEVICE_ID</option>
                    <option value={3}>3 · ENABLE</option>
                    <option value={4}>4 · DISABLE</option>
                    <option value={6}>6 · SET_ZERO_POSITION</option>
                    <option value={17}>17 · READ_PARAMETER</option>
                    <option value={18}>18 · WRITE_PARAMETER</option>
                    <option value={1}>1 · OPERATION_CONTROL (MIT)</option>
                  </select>
                </div>
                <div className="form-row">
                  <label>Extra Hex (23..8)</label>
                  <input
                    type="text"
                    className="mono"
                    value={rawExtra}
                    onChange={(e) => setRawExtra(e.target.value)}
                  />
                </div>
                <div className="form-row">
                  <label>Target ID (7..0)</label>
                  <input
                    type="number"
                    min="1"
                    max="127"
                    value={rawDevId}
                    onChange={(e) => setRawDevId(Number(e.target.value))}
                  />
                </div>
                <div className="form-row">
                  <label>Data 8 Bytes</label>
                  <input
                    type="text"
                    className="mono"
                    value={rawData}
                    onChange={(e) => setRawData(e.target.value)}
                  />
                </div>
                <div className="raw-preview mono">
                  ExtID = 0x{previewExtId} [Type={ctVal} | Extra=0x
                  {exVal.toString(16).toUpperCase().padStart(4, "0")} | ID={idVal}]
                </div>
                <button type="button" className="btn btn-primary btn-sm" onClick={handleSendRaw}>
                  发送原始 CAN 帧
                </button>
              </div>
              <div className="raw-response mono">{rawResponse}</div>
            </div>
          </div>
        )}

        {activeLab === "hardware" && (
          <div className="lab-pane active">
            <div className="lab-grid">
              <div className="lab-card">
                <h3>无缝切换至真机 CAN 总线</h3>
                <div className="form-row">
                  <label>总线驱动</label>
                  <select
                    value={hwIface}
                    onChange={(e) => {
                      const iface = e.target.value;
                      setHwIface(iface);
                      setHwChannel(DEFAULT_CHANNEL_BY_IFACE[iface] || "can0");
                    }}
                  >
                    <option value="virtual">virtual · 内置 7 电机物理仿真总线</option>
                    <option value="socketcan">socketcan · Linux 原生 can0</option>
                    <option value="pcan">pcan · PEAK PCAN-USB</option>
                    <option value="gs_usb">gs_usb · CandleLight / USB-CAN</option>
                    <option value="slcan">slcan · 串口转 CAN (COM / ttyACM)</option>
                    <option value="canalystii">canalystii · 创芯科技 Canalyst-II</option>
                  </select>
                </div>
                <div className="form-row">
                  <label>通道名</label>
                  <input
                    type="text"
                    className="mono"
                    value={hwChannel}
                    onChange={(e) => setHwChannel(e.target.value)}
                  />
                </div>
                <div className="btn-row">
                  <button type="button" className="btn btn-primary btn-sm" onClick={handleSwitchBus}>
                    连接所选总线
                  </button>
                  <button type="button" className="btn btn-subtle btn-sm" onClick={refreshHardwareInfo}>
                    检测本机适配器
                  </button>
                </div>
              </div>
              <div className="lab-card">
                <h3>真机接入安全提示</h3>
                <div className="lab-output mono">{hwInfoText}</div>
              </div>
            </div>
          </div>
        )}

        {activeLab === "audit" && (
          <div className="lab-pane active">
            <div className="lab-grid">
              <div className="lab-card">
                <h3>5s 飞行黑匣子</h3>
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-icon-label btn-primary btn-sm"
                    onClick={async () => {
                      try {
                        await apiPost("/api/logs/blackbox/dump");
                        onToast("已请求保存，写入完成后自动更新快照列表");
                      } catch (err) {
                        onToast(err.message);
                      }
                    }}
                  >
                    <IconSave size={13} />
                    <span>保存快照</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-icon-label btn-subtle btn-sm"
                    onClick={refreshAuditLogs}
                  >
                    <IconRefresh size={13} />
                    <span>刷新</span>
                  </button>
                </div>
                <div className="lab-output mono">
                  {telemetry?.blackbox?.last_failed_file && (
                    <div role="alert" className="status-pill warn">
                      快照保存失败 · {telemetry.blackbox.last_failed_file}
                    </div>
                  )}
                  {`内存缓冲: ${telemetry?.blackbox?.buffered_frames ?? 0} / ${
                    telemetry?.blackbox?.capacity_frames ?? 1000
                  } 帧 (${telemetry?.blackbox?.buffer_seconds ?? 0} s)\n` +
                    `已落盘快照 (${blackboxFiles.length}):\n` +
                    (blackboxFiles.length
                      ? blackboxFiles
                          .slice(0, 6)
                          .map((f) => `  • ${f.name} (${Math.round(f.size_bytes / 1024)} KB)`)
                          .join("\n")
                      : "  (暂无快照；急停/故障触发时自动生成)")}
                </div>
              </div>
              <div className="lab-card">
                <h3>安全审计日志 (events.jsonl)</h3>
                <div className="lab-output mono">
                  {auditEvents.length
                    ? auditEvents
                        .slice(0, 12)
                        .map((e) => `[${e.level}] ${e.ts_iso.slice(11, 19)} ${e.event} ${JSON.stringify(e.detail)}`)
                        .join("\n")
                    : "暂无审计记录"}
                </div>
              </div>
            </div>
          </div>
        )}

        {activeLab === "frontier" && (
          <div className="lab-pane active">
            <FrontierView visible={open} offline={offline} telemetry={telemetry} onToast={onToast} />
          </div>
        )}
      </div>
    </section>
  );
}


import { IconKeyboard, IconX } from "./Icons.jsx";

const SHORTCUTS = [
  { keys: ["Space"], desc: "全臂急停 + 保存 5s 黑匣子" },
  { keys: ["E"], desc: "全部使能 / 失能切换" },
  { keys: ["1", "2", "3", "4", "5"], desc: "切换 MIT / IK / 重力 / 柔顺 / 轨迹" },
  { keys: ["H"], desc: "平滑回到待机姿态 (Home)" },
  { keys: ["R"], desc: "重置 3D 视口相机角度" },
  { keys: ["G"], desc: "开关解析重力前馈 τg(q)" },
  { keys: ["K"], desc: "记录当前姿态为轨迹路点" },
  { keys: ["P"], desc: "播放 / 停止轨迹" },
  { keys: ["`"], desc: "展开 / 收起底部 CAN 实验室" },
  { keys: ["Esc"], desc: "停止轨迹 / 关闭浮层与抽屉" },
  { keys: ["?"], desc: "打开 / 关闭此快捷键面板" },
];

export default function ShortcutModal({ open, onClose }) {
  if (!open) return null;

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="快捷键速查">
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div className="modal-title">
            <IconKeyboard size={16} />
            <span>快捷键</span>
          </div>
          <button type="button" className="btn btn-icon-only btn-subtle btn-sm" onClick={onClose}>
            <IconX size={14} />
          </button>
        </div>

        <div className="shortcut-list">
          {SHORTCUTS.map((item) => (
            <div className="shortcut-row" key={item.keys.join("-")}>
              <span className="shortcut-desc">{item.desc}</span>
              <span className="shortcut-keys">
                {item.keys.map((k) => (
                  <kbd className="kbd-pill mono" key={k}>
                    {k}
                  </kbd>
                ))}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

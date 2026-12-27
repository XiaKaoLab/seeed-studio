// Z-Line tool stack adapted for Studio Harness receipts.
// Created on 2026-10-09, updated 2026-12-25
// @author: https://github.com/Linmoqian
import { useEffect, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  CircleAlert,
  LoaderCircle,
  Square,
  Wrench,
} from "lucide-react";
import styles from "./ToolCallCard.module.css";
const names = {
  "tool:camera": "读取相机画面",
  "tool:control_arm": "控制机械臂",
  "tool:action_chunk": "动作块",
};
const states = {
  running: { label: "执行中", Icon: LoaderCircle },
  complete: { label: "已返回", Icon: Check },
  error: { label: "调用失败", Icon: CircleAlert },
  interrupted: { label: "已中断", Icon: Square },
};
function format(value) {
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2) ?? "无";
}
export function ToolCallStack({ tools, activeCallId }) {
  const [index, setIndex] = useState(() =>
    Math.max(
      0,
      tools.findIndex((tool) => tool.callId === activeCallId),
    ),
  );
  const [direction, setDirection] = useState("next");
  const [detailsOpen, setDetailsOpen] = useState(false);
  const deckRef = useRef(null);
  const touchStart = useRef(null);
  const lastWheelMove = useRef(0);
  const active = Math.min(index, Math.max(0, tools.length - 1));
  useEffect(() => {
    const deck = deckRef.current;
    if (!deck) return;
    let distance = 0;
    const wheel = (event) => {
      if (
        detailsOpen ||
        event.target.closest("details, button, a, input, textarea, select")
      )
        return;
      if (!event.deltaY) return;
      const direction2 = event.deltaY > 0 ? 1 : -1;
      if (
        (active === 0 && direction2 < 0) ||
        (active === tools.length - 1 && direction2 > 0)
      )
        return;
      event.preventDefault();
      event.stopPropagation();
      distance += event.deltaY;
      if (Math.abs(distance) < 25 || Date.now() - lastWheelMove.current < 300)
        return;
      lastWheelMove.current = Date.now();
      distance = 0;
      setDirection(direction2 > 0 ? "next" : "previous");
      setIndex((current) =>
        Math.max(0, Math.min(tools.length - 1, current + direction2)),
      );
    };
    deck.addEventListener("wheel", wheel, { passive: false });
    return () => deck.removeEventListener("wheel", wheel);
  }, [active, tools.length, detailsOpen]);
  const move = (direction2) => {
    setDetailsOpen(false);
    setDirection(direction2 > 0 ? "next" : "previous");
    setIndex((current) =>
      Math.max(0, Math.min(tools.length - 1, current + direction2)),
    );
  };
  if (!tools.length) return null;
  return (
    <div className={styles.stack} data-direction={direction}>
      <div
        className={styles.deck}
        ref={deckRef}
        tabIndex={0}
        role="group"
        aria-label="上下滑动查看工具调用"
        data-details-open={detailsOpen}
        onKeyDown={(event) => {
          if (detailsOpen || event.target !== event.currentTarget) return;
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            move(event.key === "ArrowDown" ? 1 : -1);
          }
        }}
        onTouchStart={(event) => {
          touchStart.current =
            event.target.closest(
              "details, button, a, input, textarea, select",
            ) ||
            detailsOpen ||
            event.touches.length !== 1
              ? null
              : (event.touches[0]?.clientY ?? null);
        }}
        onTouchEnd={(event) => {
          const start = touchStart.current;
          touchStart.current = null;
          const end = event.changedTouches[0]?.clientY;
          if (
            !detailsOpen &&
            start != null &&
            end != null &&
            Math.abs(start - end) > 30
          )
            move(start > end ? 1 : -1);
        }}
        onTouchCancel={() => {
          touchStart.current = null;
        }}
      >
        {tools
          .slice(Math.max(0, active - 3), active + 4)
          .map((tool, localIndex) => {
            const position = Math.max(0, active - 3) + localIndex;
            const offset = position - active;
            const depth = Math.min(3, Math.abs(offset));
            return (
              <div
                key={tool.callId}
                className={styles.layer}
                data-active={position === active}
                aria-hidden={position !== active}
                style={{
                  zIndex: tools.length - depth,
                  transform: `translateY(${offset < 0 ? -depth * 7 : depth * 9}px) scale(${1 - depth * 0.025})`,
                  opacity: depth > 2 ? 0 : 1,
                }}
              >
                <ToolCallCard
                  tool={tool}
                  animateEntry={false}
                  interactive={position === active}
                  onDetailsToggle={
                    position === active ? setDetailsOpen : void 0
                  }
                />
              </div>
            );
          })}
      </div>
      {tools.length > 1 && (
        <div className={styles.deckNav}>
          <span aria-live="polite">
            {active + 1} / {tools.length}{" "}
            <span className={styles.swipeHint}>
              {detailsOpen ? "详情内滚动" : "上下滑动"}
            </span>
          </span>
          <div>
            <button
              type="button"
              onClick={() => move(-1)}
              disabled={active === 0}
              aria-label="上一个工具调用"
            >
              <ChevronUp size={14} />
            </button>
            <button
              type="button"
              onClick={() => move(1)}
              disabled={active === tools.length - 1}
              aria-label="下一个工具调用"
            >
              <ChevronDown size={14} />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
export default function ToolCallCard({
  tool,
  interactive = true,
  onDetailsToggle,
}) {
  const { label, Icon } = states[tool.status];
  const summary = tool.summary?.trim().slice(0, 160);
  return (
    <section
      className={styles.card}
      data-state={tool.status}
      aria-label={`工具调用：${tool.name}`}
    >
      <header className={styles.header}>
        <span className={styles.toolIcon}>
          <Wrench size={15} aria-hidden="true" />
        </span>
        <div className={styles.heading}>
          <strong>{names[tool.name] ?? tool.name.replace(/_/g, " ")}</strong>
        </div>
        <span className={styles.status} role="status">
          <Icon
            size={13}
            aria-hidden="true"
            className={tool.status === "running" ? styles.spinner : void 0}
          />
          {tool.label || label}
        </span>
      </header>
      {summary && <p className={styles.summary}>{summary}</p>}
      {interactive && (
        <details
          className={styles.details}
          onToggle={(event) => onDetailsToggle?.(event.currentTarget.open)}
        >
          <summary>调用详情</summary>
          <div className={styles.body}>
            <code className={styles.name}>{tool.name}</code>
            <h4>调用参数</h4>
            <pre>{format(tool.input)}</pre>
            {tool.frame && (
              <img src={tool.frame} alt="相机画面" style={{ width: "100%" }} />
            )}
            {tool.output && (
              <>
                <h4>返回结果</h4>
                <pre>{tool.output}</pre>
              </>
            )}
            {tool.details != null && (
              <>
                <h4>结构化数据</h4>
                <pre>{format(tool.details)}</pre>
              </>
            )}
          </div>
        </details>
      )}
    </section>
  );
}

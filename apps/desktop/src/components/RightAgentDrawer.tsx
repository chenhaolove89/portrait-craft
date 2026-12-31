import { useEffect, useRef, useState } from "react";
import { Activity, Bot, Plug, Send, Wrench } from "lucide-react";
import { connectAgentWebSocket } from "../services/client";
import { parseAgentEditProposal } from "../services/agentEdits";
import type { AgentEditProposal } from "../services/agentEdits";
import type { AgentEvent, HealthReport, WorkbenchRecipe } from "../types/api";

interface ChatEntry {
  id: string;
  role: "user" | "assistant" | "tool";
  text: string;
  toolName?: string;
  payload?: unknown;
  proposal?: AgentEditProposal;
  previewState?: "rendering" | "ready" | "error";
  actionError?: string;
}

interface RightAgentDrawerProps {
  open?: boolean;
  health: HealthReport | null;
  healthError: string | null;
  onRefreshHealth: () => void;
  inputPath: string;
  recipe: WorkbenchRecipe;
  onPrepareEdit: (proposal: AgentEditProposal) => Promise<void>;
  onApplyEdit: (proposal: AgentEditProposal) => boolean;
}

export function RightAgentDrawer({
  open = true,
  health,
  healthError,
  onRefreshHealth,
  inputPath,
  recipe,
  onPrepareEdit,
  onApplyEdit,
}: RightAgentDrawerProps) {
  const [connected, setConnected] = useState(false);
  const [reconnectTick, setReconnectTick] = useState(0);
  const [input, setInput] = useState("");
  const [entries, setEntries] = useState<ChatEntry[]>([
    {
      id: "welcome",
      role: "assistant",
      text: "修图助手已就绪。选择照片后可直接描述修图需求（如“祛油光、祛黑眼圈眼袋并开启中性灰磨皮”），所有 AI 方案都会先生成实图预览，经你确认后才应用。",
    },
  ]);
  const wsRef = useRef<WebSocket | null>(null);
  const [renderingId, setRenderingId] = useState<string | null>(null);
  const [appliedIds, setAppliedIds] = useState<Set<string>>(() => new Set());
  const contextRef = useRef({ input_path: inputPath, recipe });
  contextRef.current = { input_path: inputPath, recipe };
  const prepareRef = useRef(onPrepareEdit);
  prepareRef.current = onPrepareEdit;
  const healthReady = Boolean(health && !healthError);

  useEffect(() => {
    if (!open || (!healthReady && reconnectTick === 0)) {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      setConnected(false);
      return;
    }

    let disposed = false;
    let activeWs: WebSocket | null = null;
    let retryTimer: number | null = null;
    let attempt = 0;

    const connectNow = () => {
      if (disposed) return;
      const ws = connectAgentWebSocket({
        onOpen: () => {
          if (disposed) {
            ws.close();
            return;
          }
          attempt = 0;
          setConnected(true);
        },
        onClose: () => {
          if (wsRef.current === ws) wsRef.current = null;
          if (disposed) return;
          setConnected(false);
          if (healthReady && attempt < 4) {
            const delayMs = Math.min(8000, 1000 * 2 ** attempt);
            attempt += 1;
            retryTimer = window.setTimeout(connectNow, delayMs);
          }
        },
        onError: () => {
          if (!disposed) setConnected(false);
        },
        onEvent: (event: AgentEvent) => {
          if (disposed) return;
          if (event.event_type === "assistant_delta" || event.event_type === "error") {
            setEntries((prev) => [
              ...prev,
              {
                id: `${Date.now()}-${Math.random()}`,
                role: "assistant",
                text: event.content,
              },
            ]);
          } else if (event.event_type === "tool_call") {
            setEntries((prev) => [
              ...prev,
              {
                id: `${Date.now()}-${Math.random()}`,
                role: "tool",
                toolName: event.tool_name || "tool",
                text: `正在调用 ${event.tool_name}`,
                payload: event.tool_args,
              },
            ]);
          } else if (event.event_type === "tool_result") {
            const proposal = event.tool_name === "prepare_edit"
              ? parseAgentEditProposal(event.tool_result) : null;
            const id = `${Date.now()}-${Math.random()}`;
            if (!proposal) {
              setEntries((prev) => [...prev, {
                id, role: "tool", toolName: event.tool_name || "tool",
                text: `${event.tool_name} 执行完成`, payload: event.tool_result,
              }]);
              return;
            }
            setRenderingId(proposal.id);
            setEntries((prev) => [...prev, {
              id, role: "tool", toolName: "prepare_edit",
              text: "正在生成精修预览…", proposal, previewState: "rendering",
            }]);
            void prepareRef.current(proposal).then(() => {
              setEntries((prev) => prev.map((entry) => entry.id === id
                ? { ...entry, text: "预览已生成，确认效果后即可应用。", previewState: "ready" }
                : entry));
            }).catch((problem: unknown) => {
              setEntries((prev) => prev.map((entry) => entry.id === id ? {
                ...entry, text: "预览生成未完成。", previewState: "error",
                actionError: problem instanceof Error ? problem.message : "预览生成失败",
              } : entry));
            }).finally(() => setRenderingId((current) => (current === proposal.id ? null : current)));
          }
        },
      });
      activeWs = ws;
      wsRef.current = ws;
    };

    // Defer socket creation by one tick so React StrictMode's immediate dev unmount-remount
    // cancels cleanly without logging a spurious "closed before connection established" warning.
    const openTimer = window.setTimeout(connectNow, 0);

    return () => {
      disposed = true;
      window.clearTimeout(openTimer);
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      if (activeWs) {
        if (activeWs.readyState === WebSocket.OPEN) {
          activeWs.close();
        } else if (activeWs.readyState === WebSocket.CONNECTING) {
          activeWs.onopen = () => activeWs?.close();
        }
        if (wsRef.current === activeWs) wsRef.current = null;
      }
      setConnected(false);
    };
  }, [open, healthReady, reconnectTick]);

  const handleRefreshConnection = () => {
    onRefreshHealth();
    setReconnectTick((n) => n + 1);
  };

  const sendMessage = (textOverride?: string) => {
    const prompt = (textOverride ?? input).trim();
    if (!prompt || renderingId) return;

    setEntries((prev) => [
      ...prev,
      { id: `${Date.now()}-user`, role: "user", text: prompt },
    ]);

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      const payload = contextRef.current.input_path.trim()
        ? { message: prompt, context: contextRef.current }
        : { message: prompt };
      wsRef.current.send(JSON.stringify(payload));
    } else {
      setEntries((prev) => [
        ...prev,
        {
          id: `${Date.now()}-err`,
          role: "assistant",
          text: "修图助手连接已断开，请确认本地后端服务正在运行，或点击上方「刷新连接」重连。",
        },
      ]);
    }
    if (!textOverride) {
      setInput("");
    }
  };

  return (
    <aside className="panel panel-right">
      <div className="panel-header">
        <div className="brand-title">
          <Bot size={17} className="accent-icon" aria-hidden="true" />
          <span>修图助手</span>
        </div>
        <span className={`badge ${connected ? "badge-ok" : "badge-offline"}`}>
          {connected ? "已连接" : "未连接"}
        </span>
      </div>

      <section className="section-card status-card">
        <div className="section-header-row">
          <div className="section-label">
            <Activity size={13} /> 后端与工具
          </div>
          <button type="button" className="link-btn" onClick={handleRefreshConnection}>
            刷新连接
          </button>
        </div>

        {health ? (
          <div className="health-grid">
            <div className="health-row">
              <span>本地后端</span>
              <span className="pill-ok">{health.status} v{health.version}</span>
            </div>
            <div className="health-row">
              <span>PhotoCraft CLI</span>
              <span className={health.tools.photocraft.available ? "pill-ok" : "pill-warn"}>
                {health.tools.photocraft.available ? "已就绪" : "未安装"}
              </span>
            </div>
            <div className="health-row">
              <span>darktable CLI</span>
              <span className={health.tools.darktable.available ? "pill-ok" : "pill-warn"}>
                {health.tools.darktable.available ? "已就绪" : "未安装"}
              </span>
            </div>
            <div className="health-row">
              <span>修复 / 抠图</span>
              <span
                className="pill-ok"
                title={`${String(health.compute.local.inpaint_backend ?? "texture-preserving-cv")} · ${String(health.compute.local.subject_matting_backend ?? "mediapipe")}`}
              >
                {String(health.compute.local.inpaint_backend ?? "").includes("onnx") ? "LaMa ONNX" : "纹理保留修复"} · {String(health.compute.local.subject_matting_backend ?? "").includes("onnx") ? "ONNX 抠图" : "MediaPipe"}
              </span>
            </div>
            <div className="health-row">
              <span>
                <Plug size={12} /> MCP 工具
              </span>
              <span className="pill-ok">{health.mcp.tool_count} 个</span>
            </div>
          </div>
        ) : (
          <div className="empty-muted">{healthError || "正在检查后端连接…"}</div>
        )}
      </section>

      <div className="quick-prompts">
        <button
          type="button"
          className="chip-btn"
          disabled={Boolean(renderingId)}
          onClick={() => sendMessage("查看全部预设")}
        >
          查看预设
        </button>
        <button type="button" className="chip-btn" disabled={!inputPath || !!renderingId}
          onClick={() => sendMessage("提亮、暖一点、柔肤，稍微背景虚化")}>
          自然精修
        </button>
        <button type="button" className="chip-btn" disabled={!inputPath || !!renderingId}
          onClick={() => sendMessage("祛油光、祛黑眼圈和法令纹，开启中性灰磨皮")}>
          商业精修专项
        </button>
      </div>

      <div className="chat-stream">
        {entries.map((entry) => (
          <div key={entry.id} className={`chat-bubble chat-${entry.role}`}>
            {entry.proposal ? (
              <div className="agent-edit-proposal">
                <div className="tool-card-title"><Wrench size={12} /><span>{entry.text}</span></div>
                <ul>{entry.proposal.changes.map((change) => <li key={change}>{change}</li>)}</ul>
                <button type="button" className="btn btn-secondary" aria-label="应用 AI 调节"
                  disabled={entry.previewState !== "ready" || appliedIds.has(entry.proposal.id)}
                  onClick={() => {
                    if (onApplyEdit(entry.proposal!)) {
                      setAppliedIds((prev) => new Set(prev).add(entry.proposal!.id));
                    } else {
                      setEntries((prev) => prev.map((candidate) => candidate.id === entry.id ? {
                        ...candidate, actionError: "该预览已过期，请选回对应照片后重新生成。",
                      } : candidate));
                    }
                  }}>
                  {appliedIds.has(entry.proposal.id) ? "已应用" : "应用调节"}
                </button>
                {entry.actionError && <div className="text-warn" role="alert">{entry.actionError}</div>}
              </div>
            ) : entry.role === "tool" ? (
              <div className="tool-card">
                <div className="tool-card-title">
                  <Wrench size={12} />
                  <span>{entry.text}</span>
                </div>
                {entry.payload !== undefined && (
                  <pre className="tool-json">
                    {JSON.stringify(entry.payload, null, 2)}
                  </pre>
                )}
              </div>
            ) : (
              <div>{entry.text}</div>
            )}
          </div>
        ))}
      </div>

      <form
        className="chat-composer"
        onSubmit={(e) => {
          e.preventDefault();
          sendMessage();
        }}
      >
        <input
          type="text"
          value={input}
          disabled={Boolean(renderingId)}
          onChange={(e) => setInput(e.target.value)}
          aria-label="给修图助手的消息"
          placeholder={renderingId ? "正在生成预览，请稍候…" : "输入修图需求"}
        />
        <button
          type="submit"
          className="btn btn-primary btn-icon"
          disabled={Boolean(renderingId)}
          title={renderingId ? "正在生成预览，请稍候…" : "发送"}
          aria-label={renderingId ? "正在生成预览，请稍候…" : "发送"}
        >
          <Send size={15} aria-hidden="true" />
        </button>
      </form>
    </aside>
  );
}

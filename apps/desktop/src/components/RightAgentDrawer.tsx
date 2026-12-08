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
  health: HealthReport | null;
  healthError: string | null;
  onRefreshHealth: () => void;
  inputPath: string;
  recipe: WorkbenchRecipe;
  onPrepareEdit: (proposal: AgentEditProposal) => Promise<void>;
  onApplyEdit: (proposal: AgentEditProposal) => boolean;
}

export function RightAgentDrawer({
  health,
  healthError,
  onRefreshHealth,
  inputPath,
  recipe,
  onPrepareEdit,
  onApplyEdit,
}: RightAgentDrawerProps) {
  const [connected, setConnected] = useState(false);
  const [input, setInput] = useState("");
  const [entries, setEntries] = useState<ChatEntry[]>([
    {
      id: "welcome",
      role: "assistant",
      text: "修图助手已就绪。选择照片后可直接描述修图需求（如“祛油光、淡化眼袋并轻度中性灰匀肤”），所有 AI 方案都会先生成实图预览，经你确认后才应用。",
    },
  ]);
  const wsRef = useRef<WebSocket | null>(null);
  const [renderingId, setRenderingId] = useState<string | null>(null);
  const [appliedId, setAppliedId] = useState<string | null>(null);
  const contextRef = useRef({ input_path: inputPath, recipe });
  contextRef.current = { input_path: inputPath, recipe };
  const prepareRef = useRef(onPrepareEdit);
  prepareRef.current = onPrepareEdit;

  useEffect(() => {
    const ws = connectAgentWebSocket({
      onOpen: () => setConnected(true),
      onClose: () => setConnected(false),
      onError: () => setConnected(false),
      onEvent: (event: AgentEvent) => {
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
              text: `Calling ${event.tool_name}`,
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
              text: `${event.tool_name} result`, payload: event.tool_result,
            }]);
            return;
          }
          setRenderingId(proposal.id);
          setEntries((prev) => [...prev, {
            id, role: "tool", toolName: "prepare_edit",
            text: "Rendering the proposed edit…", proposal, previewState: "rendering",
          }]);
          void prepareRef.current(proposal).then(() => {
            setEntries((prev) => prev.map((entry) => entry.id === id
              ? { ...entry, text: "Preview ready. Review it before applying.", previewState: "ready" }
              : entry));
          }).catch((problem: unknown) => {
            setEntries((prev) => prev.map((entry) => entry.id === id ? {
              ...entry, text: "Preview was not rendered.", previewState: "error",
              actionError: problem instanceof Error ? problem.message : "Preview failed",
            } : entry));
          }).finally(() => setRenderingId(null));
        }
      },
    });
    wsRef.current = ws;
    return () => {
      ws.close();
    };
  }, []);

  const sendMessage = (textOverride?: string) => {
    const prompt = (textOverride ?? input).trim();
    if (!prompt || renderingId) return;

    setEntries((prev) => [
      ...prev,
      { id: `${Date.now()}-user`, role: "user", text: prompt },
    ]);

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ message: prompt, context: contextRef.current }));
    } else {
      setEntries((prev) => [
        ...prev,
        {
          id: `${Date.now()}-err`,
          role: "assistant",
          text: "Agent WebSocket is disconnected. Ensure `portrait-craft serve` is running.",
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
          <button type="button" className="link-btn" onClick={onRefreshHealth}>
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
                {health.tools.photocraft.available ? "Ready" : "Missing"}
              </span>
            </div>
            <div className="health-row">
              <span>darktable CLI</span>
              <span className={health.tools.darktable.available ? "pill-ok" : "pill-warn"}>
                {health.tools.darktable.available ? "Ready" : "Missing"}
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
          onClick={() => sendMessage("list presets")}
        >
          查看预设
        </button>
        <button type="button" className="chip-btn" disabled={!inputPath || !!renderingId}
          onClick={() => sendMessage("提亮、暖一点、柔肤，稍微背景虚化")}>
          自然精修
        </button>
        <button type="button" className="chip-btn" disabled={!inputPath || !!renderingId}
          onClick={() => sendMessage("祛油光、淡化眼袋和法令纹，加中性灰匀肤")}>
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
                  disabled={entry.previewState !== "ready" || appliedId === entry.proposal.id}
                  onClick={() => {
                    if (onApplyEdit(entry.proposal!)) setAppliedId(entry.proposal!.id);
                    else setEntries((prev) => prev.map((candidate) => candidate.id === entry.id ? {
                      ...candidate, actionError: "该预览已过期，请选回对应照片后重新生成。",
                    } : candidate));
                  }}>
                  {appliedId === entry.proposal.id ? "已应用" : "应用调节"}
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
          onChange={(e) => setInput(e.target.value)}
          aria-label="给修图助手的消息" placeholder="输入修图需求"
        />
        <button type="submit" className="btn btn-primary btn-icon" title="发送" aria-label="发送">
          <Send size={15} aria-hidden="true" />
        </button>
      </form>
    </aside>
  );
}

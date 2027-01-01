import { tr } from "../i18n";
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
      text: tr("rightAgentDrawer.selectAPhotoAndDescribeThe"),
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
                text: tr("rightAgentDrawer.calling", { tool_name: event.tool_name }),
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
                text: tr("rightAgentDrawer.complete", { tool_name: event.tool_name }), payload: event.tool_result,
              }]);
              return;
            }
            setRenderingId(proposal.id);
            setEntries((prev) => [...prev, {
              id, role: "tool", toolName: "prepare_edit",
              text: tr("rightAgentDrawer.generatingRetouchPreview"), proposal, previewState: "rendering",
            }]);
            void prepareRef.current(proposal).then(() => {
              setEntries((prev) => prev.map((entry) => entry.id === id
                ? { ...entry, text: tr("rightAgentDrawer.previewReadyReviewAndApply"), previewState: "ready" }
                : entry));
            }).catch((problem: unknown) => {
              setEntries((prev) => prev.map((entry) => entry.id === id ? {
                ...entry, text: tr("rightAgentDrawer.previewIncomplete"), previewState: "error",
                actionError: problem instanceof Error ? problem.message : tr("rightAgentDrawer.previewFailed"),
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
          text: tr("rightAgentDrawer.assistantDisconnectedCheckTheLocalEngine"),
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
          <span>{tr("rightAgentDrawer.editAssistant")}</span>
        </div>
        <span className={`badge ${connected ? "badge-ok" : "badge-offline"}`}>
          {connected ? tr("appSettingsDialog.connected") : tr("collaborationPanel.disconnected")}
        </span>
      </div>

      <section className="section-card status-card">
        <div className="section-header-row">
          <div className="section-label">
            <Activity size={13} /> {tr("rightAgentDrawer.engineAndTools")}
          </div>
          <button type="button" className="link-btn" onClick={handleRefreshConnection}>
            {tr("rightAgentDrawer.refreshConnection")}
          </button>
        </div>

        {health ? (
          <div className="health-grid">
            <div className="health-row">
              <span>{tr("rightAgentDrawer.localEngine")}</span>
              <span className="pill-ok">{health.status} v{health.version}</span>
            </div>
            <div className="health-row">
              <span>PhotoCraft CLI</span>
              <span className={health.tools.photocraft.available ? "pill-ok" : "pill-warn"}>
                {health.tools.photocraft.available ? tr("rightAgentDrawer.ready") : tr("rightAgentDrawer.notInstalled")}
              </span>
            </div>
            <div className="health-row">
              <span>darktable CLI</span>
              <span className={health.tools.darktable.available ? "pill-ok" : "pill-warn"}>
                {health.tools.darktable.available ? tr("rightAgentDrawer.ready") : tr("rightAgentDrawer.notInstalled")}
              </span>
            </div>
            <div className="health-row">
              <span>{tr("rightAgentDrawer.healCutOut")}</span>
              <span
                className="pill-ok"
                title={`${String(health.compute.local.inpaint_backend ?? "texture-preserving-cv")} · ${String(health.compute.local.subject_matting_backend ?? "mediapipe")}`}
              >
                {String(health.compute.local.inpaint_backend ?? "").includes("onnx") ? "LaMa ONNX" : tr("rightAgentDrawer.texturePreservingRepair")} · {String(health.compute.local.subject_matting_backend ?? "").includes("onnx") ? tr("rightAgentDrawer.onnxMatting") : "MediaPipe"}
              </span>
            </div>
            <div className="health-row">
              <span>
                <Plug size={12} /> {tr("rightAgentDrawer.mcpTools")}
              </span>
              <span className="pill-ok">{health.mcp.tool_count} {tr("communityPlazaView.feeds")}</span>
            </div>
          </div>
        ) : (
          <div className="empty-muted">{healthError || tr("rightAgentDrawer.checkingEngineConnection")}</div>
        )}
      </section>

      <div className="quick-prompts">
        <button
          type="button"
          className="chip-btn"
          disabled={Boolean(renderingId)}
          onClick={() => sendMessage(tr("rightAgentDrawer.viewAllPresets"))}
        >
          {tr("rightAgentDrawer.viewPresets")}
        </button>
        <button type="button" className="chip-btn" disabled={!inputPath || !!renderingId}
          onClick={() => sendMessage(tr("rightAgentDrawer.brightenWarmSlightlySoftenSkinAnd"))}>
          {tr("rightAgentDrawer.naturalRetouch")}
        </button>
        <button type="button" className="chip-btn" disabled={!inputPath || !!renderingId}
          onClick={() => sendMessage(tr("rightAgentDrawer.reduceShineDarkCirclesAndSmile"))}>
          {tr("rightAgentDrawer.studioRetouch")}
        </button>
      </div>

      <div className="chat-stream">
        {entries.map((entry) => (
          <div key={entry.id} className={`chat-bubble chat-${entry.role}`}>
            {entry.proposal ? (
              <div className="agent-edit-proposal">
                <div className="tool-card-title"><Wrench size={12} /><span>{entry.text}</span></div>
                <ul>{entry.proposal.changes.map((change) => <li key={change}>{change}</li>)}</ul>
                <button type="button" className="btn btn-secondary" aria-label={tr("rightAgentDrawer.applyAiAdjustments")}
                  disabled={entry.previewState !== "ready" || appliedIds.has(entry.proposal.id)}
                  onClick={() => {
                    if (onApplyEdit(entry.proposal!)) {
                      setAppliedIds((prev) => new Set(prev).add(entry.proposal!.id));
                    } else {
                      setEntries((prev) => prev.map((candidate) => candidate.id === entry.id ? {
                        ...candidate, actionError: tr("rightAgentDrawer.thisPreviewIsStaleReselectThe"),
                      } : candidate));
                    }
                  }}>
                  {appliedIds.has(entry.proposal.id) ? tr("rightAgentDrawer.applied") : tr("rightAgentDrawer.applyEdits")}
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
          aria-label={tr("rightAgentDrawer.messageTheAssistant")}
          placeholder={renderingId ? tr("rightAgentDrawer.preparingPreview") : tr("rightAgentDrawer.describeYourEdit")}
        />
        <button
          type="submit"
          className="btn btn-primary btn-icon"
          disabled={Boolean(renderingId)}
          title={renderingId ? tr("rightAgentDrawer.preparingPreview") : tr("rightAgentDrawer.send")}
          aria-label={renderingId ? tr("rightAgentDrawer.preparingPreview") : tr("rightAgentDrawer.send")}
        >
          <Send size={15} aria-hidden="true" />
        </button>
      </form>
    </aside>
  );
}

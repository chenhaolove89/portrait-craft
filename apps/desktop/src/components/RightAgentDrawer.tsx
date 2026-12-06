import { useEffect, useRef, useState } from "react";
import { Activity, Bot, Plug, Send, Wrench } from "lucide-react";
import { connectAgentWebSocket } from "../services/client";
import type { AgentEvent, HealthReport } from "../types/api";

interface ChatEntry {
  id: string;
  role: "user" | "assistant" | "tool";
  text: string;
  toolName?: string;
  payload?: unknown;
}

interface RightAgentDrawerProps {
  health: HealthReport | null;
  healthError: string | null;
  onRefreshHealth: () => void;
}

export function RightAgentDrawer({
  health,
  healthError,
  onRefreshHealth,
}: RightAgentDrawerProps) {
  const [connected, setConnected] = useState(false);
  const [input, setInput] = useState("");
  const [entries, setEntries] = useState<ChatEntry[]>([
    {
      id: "welcome",
      role: "assistant",
      text: "Studio Assistant ready. Ask me to list presets, inspect a photo folder, or start a non-destructive batch job.",
    },
  ]);
  const wsRef = useRef<WebSocket | null>(null);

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
          setEntries((prev) => [
            ...prev,
            {
              id: `${Date.now()}-${Math.random()}`,
              role: "tool",
              toolName: event.tool_name || "tool",
              text: `${event.tool_name} result`,
              payload: event.tool_result,
            },
          ]);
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
    if (!prompt) return;

    setEntries((prev) => [
      ...prev,
      { id: `${Date.now()}-user`, role: "user", text: prompt },
    ]);

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ message: prompt }));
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
          <Bot size={17} className="accent-icon" />
          <span>In-App Agent</span>
        </div>
        <span className={`badge ${connected ? "badge-ok" : "badge-offline"}`}>
          {connected ? "WS Live" : "Offline"}
        </span>
      </div>

      <section className="section-card status-card">
        <div className="section-header-row">
          <div className="section-label">
            <Activity size={13} /> Backend & MCP Status
          </div>
          <button type="button" className="link-btn" onClick={onRefreshHealth}>
            Refresh
          </button>
        </div>

        {health ? (
          <div className="health-grid">
            <div className="health-row">
              <span>API Backend</span>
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
              <span>
                <Plug size={12} /> MCP Registry
              </span>
              <span className="pill-ok">{health.mcp.tool_count} tools</span>
            </div>
          </div>
        ) : (
          <div className="empty-muted">{healthError || "Checking backend /health..."}</div>
        )}
      </section>

      <div className="quick-prompts">
        <button
          type="button"
          className="chip-btn"
          onClick={() => sendMessage("list presets")}
        >
          List presets
        </button>
        <button
          type="button"
          className="chip-btn"
          onClick={() => sendMessage("help")}
        >
          Commands
        </button>
      </div>

      <div className="chat-stream">
        {entries.map((entry) => (
          <div key={entry.id} className={`chat-bubble chat-${entry.role}`}>
            {entry.role === "tool" ? (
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
          placeholder="Ask agent (e.g. list presets, inspect folder)..."
        />
        <button type="submit" className="btn btn-primary btn-icon" title="Send">
          <Send size={15} />
        </button>
      </form>
    </aside>
  );
}

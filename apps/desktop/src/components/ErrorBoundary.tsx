import { tr } from "../i18n";
import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
  title?: string;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    message: "",
  };

  static getDerivedStateFromError(error: unknown): ErrorBoundaryState {
    const message = error instanceof Error ? error.message : String(error || tr("errorBoundary.unknownRenderError"));
    return { hasError: true, message };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("[PortraitCraft] Uncaught UI error:", error, info.componentStack);
  }

  handleRecover = () => {
    this.setState({ hasError: false, message: "" });
  };

  handleReload = () => {
    window.location.reload();
  };

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }
    return (
      <div
        role="alert"
        style={{
          minHeight: "100vh",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: 24,
          background: "#12141a",
          color: "#eceef4",
          fontFamily: "system-ui, -apple-system, sans-serif",
        }}
      >
        <div
          style={{
            maxWidth: 480,
            width: "100%",
            padding: 24,
            borderRadius: 16,
            background: "rgba(30, 34, 44, 0.92)",
            border: "1px solid rgba(255, 255, 255, 0.12)",
            boxShadow: "0 20px 60px rgba(0, 0, 0, 0.45)",
          }}
        >
          <h1 style={{ margin: "0 0 10px", fontSize: 18 }}>
            {this.props.title ?? tr("errorBoundary.unexpectedInterfaceError")}
          </h1>
          <p style={{ margin: "0 0 14px", fontSize: 13, lineHeight: 1.6, color: "#b6bccb" }}>
            {tr("errorBoundary.originalsAndLocalHistoryAreSafe")}
          </p>
          {this.state.message && (
            <pre
              style={{
                margin: "0 0 16px",
                padding: 10,
                borderRadius: 8,
                background: "rgba(0, 0, 0, 0.35)",
                color: "#f2a3a3",
                fontSize: 12,
                whiteSpace: "pre-wrap",
                wordBreak: "break-word",
                maxHeight: 140,
                overflow: "auto",
              }}
            >
              {this.state.message}
            </pre>
          )}
          <div style={{ display: "flex", gap: 10, justifyContent: "flex-end" }}>
            <button
              type="button"
              onClick={this.handleRecover}
              style={{
                padding: "8px 14px",
                borderRadius: 8,
                border: "1px solid rgba(255, 255, 255, 0.18)",
                background: "rgba(255, 255, 255, 0.08)",
                color: "#eceef4",
                cursor: "pointer",
                fontSize: 13,
              }}
            >
              {tr("errorBoundary.restoreView")}
            </button>
            <button
              type="button"
              onClick={this.handleReload}
              style={{
                padding: "8px 14px",
                borderRadius: 8,
                border: "none",
                background: "#c89b63",
                color: "#15171d",
                fontWeight: 600,
                cursor: "pointer",
                fontSize: 13,
              }}
            >
              {tr("errorBoundary.reloadWorkspace")}
            </button>
          </div>
        </div>
      </div>
    );
  }
}

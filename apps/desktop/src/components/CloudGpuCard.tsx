import { useEffect, useRef, useState } from "react";
import { Cloud, CloudOff, PlugZap } from "lucide-react";
import {
  fetchCloudComputeConfig,
  testCloudComputeConnection,
  updateCloudComputeConfig,
} from "../services/client";
import type {
  CloudComputeStatus,
  CloudComputeTestResult,
  CloudProviderKind,
} from "../types/api";

export interface CloudGpuCardProps {
  onNotice?: (message: string) => void;
  initialStatus?: CloudComputeStatus | null;
  syncVersion?: number;
  onCloudChanged?: () => void;
  defaultCollapsed?: boolean;
  sharedWithPersonal?: boolean;
}

const PROVIDER_OPTIONS: ReadonlyArray<{
  value: CloudProviderKind;
  code: string;
  label: string;
  placeholder: string;
}> = [
  {
    value: "gcp_cloud_run",
    code: "GCP L4",
    label: "Google Cloud Run GPU",
    placeholder: "https://portrait-craft-gpu-xxxx.a.run.app",
  },
  {
    value: "gcp_gce_tunnel",
    code: "SSH 隧道",
    label: "GCE GPU + SSH 隧道",
    placeholder: "http://127.0.0.1:8443",
  },
  {
    value: "custom",
    code: "HTTPS",
    label: "自建私有 HTTPS 节点",
    placeholder: "https://gpu.example.com",
  },
];

export function CloudGpuCard({
  onNotice,
  initialStatus = null,
  syncVersion = 0,
  onCloudChanged,
  defaultCollapsed = false,
  sharedWithPersonal = false,
}: CloudGpuCardProps) {
  const [status, setStatus] = useState<CloudComputeStatus | null>(initialStatus);
  const [expanded, setExpanded] = useState(
    defaultCollapsed ? false : Boolean(initialStatus?.enabled),
  );
  const [providerKind, setProviderKind] = useState<CloudProviderKind>(
    initialStatus?.provider_kind ?? "gcp_cloud_run",
  );
  const [baseUrl, setBaseUrl] = useState(initialStatus?.base_url ?? "");
  const [tokenDraft, setTokenDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const [actionBusy, setActionBusy] = useState<"save" | "test" | null>(null);
  const busy: "load" | "save" | "test" | null = actionBusy ?? (loading ? "load" : null);
  const [testResult, setTestResult] = useState<CloudComputeTestResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const formDirtyRef = useRef(false);
  const mountedRef = useRef(true);
  const dataSeqRef = useRef(0);
  const actionSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (initialStatus) {
      setLoading(false);
      return;
    }
    let active = true;
    const seq = ++dataSeqRef.current;
    setLoading(true);
    void fetchCloudComputeConfig()
      .then((next) => {
        if (!active || !mountedRef.current || dataSeqRef.current !== seq) return;
        setStatus(next);
        if (!formDirtyRef.current) {
          setProviderKind(next.provider_kind);
          setBaseUrl(next.base_url);
        }
        if (next.enabled && !defaultCollapsed) setExpanded(true);
      })
      .catch(() => {
        // Optional feature; ignore errors when running against remote/non-local host
      })
      .finally(() => {
        if (active && mountedRef.current && dataSeqRef.current === seq) {
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [initialStatus, syncVersion, defaultCollapsed]);

  const activeProvider =
    PROVIDER_OPTIONS.find((item) => item.value === providerKind) ?? PROVIDER_OPTIONS[0];

  const handleSave = async (enable: boolean) => {
    const dataSeq = ++dataSeqRef.current;
    const actionSeq = ++actionSeqRef.current;
    setActionBusy("save");
    setError(null);
    setTestResult(null);
    try {
      const next = await updateCloudComputeConfig(
        enable
          ? {
              enabled: true,
              provider_kind: providerKind,
              base_url: baseUrl.trim(),
              ...(tokenDraft.trim() ? { token: tokenDraft.trim() } : {}),
              fallback_to_local: true,
            }
          : { enabled: false },
      );
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      formDirtyRef.current = false;
      setStatus(next);
      setProviderKind(next.provider_kind);
      setBaseUrl(next.base_url);
      setTokenDraft("");
      onCloudChanged?.();
      onNotice?.(
        next.enabled
          ? "已启用可选自带云 GPU 算力（混合模式自动加速，异常时无缝回退本机 GPU）"
          : "已关闭云端算力，保持 100% 本机离线推理",
      );
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : "保存云算力配置失败");
    } finally {
      if (mountedRef.current && actionSeqRef.current === actionSeq) setActionBusy(null);
    }
  };

  const handleTest = async () => {
    const actionSeq = ++actionSeqRef.current;
    const trimmedDraft = baseUrl.trim();
    const savedBase = (status?.base_url ?? "").trim().replace(/\/+$/, "");
    const testingSavedEndpoint = !trimmedDraft || trimmedDraft.replace(/\/+$/, "") === savedBase;
    setActionBusy("test");
    setError(null);
    setTestResult(null);
    try {
      const result = await testCloudComputeConnection({
        base_url: trimmedDraft || undefined,
        token: tokenDraft.trim() || undefined,
      });
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setTestResult(result);
      if (result.ok && status?.enabled && testingSavedEndpoint) {
        onCloudChanged?.();
      }
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : "云算力连通性测试失败");
    } finally {
      if (mountedRef.current && actionSeqRef.current === actionSeq) setActionBusy(null);
    }
  };

  const remoteGpuLabel =
    typeof testResult?.remote?.gpu === "string"
      ? `${testResult.remote.gpu}${
          typeof testResult.remote.vram_total_mb === "number" && testResult.remote.vram_total_mb > 0
            ? ` · ${(testResult.remote.vram_total_mb / 1024).toFixed(1)} GB`
            : ""
        }`
      : null;

  return (
    <section className="ai-tier-section ai-cloud-section" aria-labelledby="ai-cloud-gpu-title">
      <div className="ai-section-head">
        <span id="ai-cloud-gpu-title" className="ai-section-title">
          {status?.enabled ? <Cloud size={13} aria-hidden="true" /> : <CloudOff size={13} aria-hidden="true" />}{" "}
          {sharedWithPersonal
            ? "私有云节点（Cloud Run / SSH 隧道）"
            : "自带云算力（Google Cloud GPU / 私有节点）"}
        </span>
        <button
          type="button"
          className="btn btn-glass btn-xs"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
        >
          {expanded ? "收起" : status?.enabled ? "已连接 · 编辑" : "纯本地 · 配置"}
        </button>
      </div>

      {!expanded && (
        <p className="ai-personal-message">
          {status?.enabled
            ? `当前已接入云节点 (${status.base_url})${sharedWithPersonal ? "，与上方 Colab 节点同步" : ""}；异常时自动回退本机显卡。`
            : sharedWithPersonal
              ? "与上方 Colab 节点共用云端配置，如需切换为 Cloud Run L4 或 SSH 隧道可展开配置。"
              : "本机显卡在严格串行模式下即可独立完成全部 AI 精修；如需接入自有 Google Cloud L4 / GCE GPU 可展开配置。"}
        </p>
      )}

      {expanded && (
        <div className="ai-model-row ai-personal-model">
          <div className="ai-tier-pills ai-pills-3" role="group" aria-label="云 GPU 节点类型">
            {PROVIDER_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={`ai-tier-pill ${providerKind === opt.value ? "selected" : ""}`}
                aria-pressed={providerKind === opt.value}
                disabled={busy !== null}
                onClick={() => {
                  formDirtyRef.current = true;
                  setProviderKind(opt.value);
                }}
              >
                <span className="ai-tier-pill-code">{opt.code}</span>
                <span className="ai-tier-pill-name">{opt.label}</span>
              </button>
            ))}
          </div>

          <div className="ai-personal-model-line">
            <input
              type="url"
              aria-label="云端 GPU 服务地址"
              placeholder={activeProvider.placeholder}
              value={baseUrl}
              disabled={busy !== null}
              onChange={(event) => {
                formDirtyRef.current = true;
                setBaseUrl(event.currentTarget.value);
              }}
            />
          </div>

          <div className="ai-personal-model-line">
            <input
              type="password"
              aria-label="Bearer 访问密钥"
              placeholder={
                status?.has_token
                  ? "已安全保存 Bearer Token（留空保持不变）"
                  : "可选：Bearer Token（部署脚本自动生成）"
              }
              value={tokenDraft}
              disabled={busy !== null}
              onChange={(event) => setTokenDraft(event.currentTarget.value)}
            />
          </div>

          <div className="ai-personal-model-line">
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={busy !== null || !baseUrl.trim()}
              onClick={() => void handleTest()}
            >
              <PlugZap size={13} aria-hidden="true" />
              {busy === "test" ? "正在探测…" : "测试连通性"}
            </button>
            <button
              type="button"
              className="btn btn-accent btn-xs"
              disabled={busy !== null || !baseUrl.trim()}
              onClick={() => void handleSave(true)}
            >
              保存并启用云算力
            </button>
            {status?.enabled && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                disabled={busy !== null}
                onClick={() => void handleSave(false)}
              >
                关闭并切回纯本地
              </button>
            )}
          </div>

          <p className="ai-personal-message">
            仅支持 HTTPS 远端地址或本机 SSH 隧道（127.0.0.1），部署脚本位于仓库{" "}
            <code>deploy/gcp-gpu-worker/</code>（Google Cloud Run L4 闲置自动缩容 0 费用）。
          </p>

          {testResult && (
            <p
              className={`ai-personal-message ${testResult.ok ? "ai-verified-ok" : "ai-dl-error"}`}
              role="status"
            >
              {testResult.ok
                ? `连接成功（${testResult.latency_ms} ms）${remoteGpuLabel ? ` · 远端显卡：${remoteGpuLabel}` : ""}`
                : `无法连接：${testResult.error ?? testResult.status}`}
            </p>
          )}
          {error && (
            <p className="ai-personal-message ai-dl-error" role="alert">
              {error}
            </p>
          )}
        </div>
      )}
    </section>
  );
}

import { tr } from "../i18n";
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
    get code() { return tr("cloudGpuCard.sshTunnel"); },
    get label() { return tr("cloudGpuCard.gceGpuSshTunnel"); },
    placeholder: "http://127.0.0.1:8443",
  },
  {
    value: "custom",
    code: "HTTPS",
    get label() { return tr("cloudGpuCard.privateHttpsEndpoint"); },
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
          ? tr("cloudGpuCard.cloudGpuEnabledHybridModeAccelerates")
          : tr("cloudGpuCard.cloudOffAllInferenceRunsOffline"),
      );
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : tr("cloudGpuCard.couldNotSaveCloudSettings"));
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
      setError(err instanceof Error ? err.message : tr("cloudGpuCard.cloudConnectionTestFailed"));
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
            ? tr("cloudGpuCard.privateCloudCloudRunSsh")
            : tr("cloudGpuCard.yourCloudGpuGoogleCloudPrivate")}
        </span>
        <button
          type="button"
          className="btn btn-glass btn-xs"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
        >
          {expanded ? tr("cloudGpuCard.collapse") : status?.enabled ? tr("cloudGpuCard.connectedEdit") : tr("cloudGpuCard.localConfigure")}
        </button>
      </div>

      {!expanded && (
        <p className="ai-personal-message">
          {status?.enabled
            ? tr("cloudGpuCard.cloudConnectedFallsBackToLocal", { base_url: status.base_url, value: sharedWithPersonal ? tr("cloudGpuCard.syncedWithColabAbove") : "" })
            : sharedWithPersonal
              ? tr("cloudGpuCard.sharesSettingsWithColabAboveExpand")
              : tr("cloudGpuCard.sequentialModeRunsAllEditsLocally")}
        </p>
      )}

      {expanded && (
        <div className="ai-model-row ai-personal-model">
          <div className="ai-tier-pills ai-pills-3" role="group" aria-label={tr("cloudGpuCard.cloudGpuType")}>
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
              aria-label={tr("cloudGpuCard.cloudGpuEndpoint")}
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
              aria-label={tr("cloudGpuCard.bearerToken")}
              placeholder={
                status?.has_token
                  ? tr("cloudGpuCard.tokenStoredSecurelyLeaveBlankTo")
                  : tr("cloudGpuCard.optionalDeploymentToken")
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
              {busy === "test" ? tr("cloudGpuCard.probing") : tr("cloudGpuCard.testConnection")}
            </button>
            <button
              type="button"
              className="btn btn-accent btn-xs"
              disabled={busy !== null || !baseUrl.trim()}
              onClick={() => void handleSave(true)}
            >
              {tr("cloudGpuCard.saveAndEnableCloud")}
            </button>
            {status?.enabled && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                disabled={busy !== null}
                onClick={() => void handleSave(false)}
              >
                {tr("cloudGpuCard.disableAndReturnToLocal")}
              </button>
            )}
          </div>

          <p className="ai-personal-message">
            {tr("cloudGpuCard.useHttpsOrALocalSsh")}{" "}
            <code>deploy/gcp-gpu-worker/</code>{tr("cloudGpuCard.cloudRunL4ScalesToZero")}
          </p>

          {testResult && (
            <p
              className={`ai-personal-message ${testResult.ok ? "ai-verified-ok" : "ai-dl-error"}`}
              role="status"
            >
              {testResult.ok
                ? tr("cloudGpuCard.connectedMs", { latency_ms: testResult.latency_ms, value: remoteGpuLabel ? " " + tr("cloudGpuCard.remoteGpu", { remoteGpuLabel }) : "" })
                : tr("cloudGpuCard.connectionFailed", { status: testResult.error ?? testResult.status })}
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

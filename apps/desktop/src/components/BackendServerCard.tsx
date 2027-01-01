import { tr } from "../i18n";
import { useState } from "react";
import { CheckCircle2, Cloud, Loader2, Server, ShieldCheck } from "lucide-react";
import {
  configureBackendConnection,
  fetchEditionInfo,
  getBackendConnectionProfile,
  probeBackendServer,
} from "../services/client";
import type { RemoteServerProbeResult } from "../services/client";
import {
  getBuildLockedCloudUrl,
  getLockedBackendMode,
  isRemoteOnlyBuild,
} from "../services/edition";

export interface BackendServerCardProps {
  onConnected?: () => void;
  onNotice?: (message: string) => void;
}

/**
 * Render-only-for-remote-builds server configuration card.
 * Backend topology (`local_sidecar` / `lan_server` / `cloud_saas`) is fixed at build time;
 * end users never see or switch across topology modes at runtime.
 */
export function BackendServerCard({ onConnected, onNotice }: BackendServerCardProps) {
  if (!isRemoteOnlyBuild()) {
    return null;
  }

  const lockedMode = getLockedBackendMode();
  const isCloudBuild = lockedMode === "cloud_saas";
  const lockedCloudUrl = isCloudBuild ? getBuildLockedCloudUrl() : "";

  const initial = getBackendConnectionProfile();
  const [baseUrl, setBaseUrl] = useState<string>(lockedCloudUrl || initial.baseUrl);
  const [token, setToken] = useState<string>(initial.token ?? "");
  const [probing, setProbing] = useState(false);
  const [probeResult, setProbeResult] = useState<RemoteServerProbeResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const effectiveUrl = lockedCloudUrl || baseUrl.trim();

  const handleProbe = async () => {
    setError(null);
    setProbing(true);
    try {
      const res = await probeBackendServer(effectiveUrl, token);
      setProbeResult(res);
      if (!res.reachable && res.error) {
        setError(res.error);
      }
    } finally {
      setProbing(false);
    }
  };

  const handleSave = async () => {
    setError(null);
    try {
      configureBackendConnection({
        baseUrl: effectiveUrl,
        token: token.trim() || undefined,
      });
      setProbing(true);
      const res = await probeBackendServer(effectiveUrl, token);
      setProbeResult(res);
      await fetchEditionInfo();
      if (res.reachable) {
        onNotice?.(
          isCloudBuild
            ? tr("backendServerCard.cloudEngineAuthenticated", { baseUrl: res.baseUrl })
            : tr("backendServerCard.connectedToStudioServer", { baseUrl: res.baseUrl }),
        );
        onConnected?.();
      } else {
        setError(res.error || tr("backendServerCard.credentialsSavedServerUnreachable"));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : tr("backendServerCard.couldNotSaveServerSettings"));
    } finally {
      setProbing(false);
    }
  };

  return (
    <div className="health-model-box" data-testid="backend-server-card">
      <strong>
        {isCloudBuild ? (
          <Cloud size={13} aria-hidden="true" style={{ marginRight: "6px", verticalAlign: "-2px" }} />
        ) : (
          <Server size={13} aria-hidden="true" style={{ marginRight: "6px", verticalAlign: "-2px" }} />
        )}
        {isCloudBuild ? tr("backendServerCard.commercialCloudCluster") : tr("backendServerCard.studioLanServerRtx5090Nas")}
      </strong>
      <p className="empty-muted" style={{ margin: "4px 0 10px" }}>
        {isCloudBuild
          ? tr("backendServerCard.thisCloudEditionHasAFixed")
          : tr("backendServerCard.enterTheStudioRtx5090Host")}
      </p>

      <div style={{ display: "grid", gap: "8px", marginBottom: "10px" }}>
        {isCloudBuild && lockedCloudUrl ? (
          <div style={{ fontSize: "12px", opacity: 0.88 }}>
            <span>{tr("backendServerCard.fixedEndpoint")}</span>
            <code>{lockedCloudUrl}</code>
          </div>
        ) : (
          <label style={{ display: "grid", gap: "4px", fontSize: "12px" }}>
            <span>{isCloudBuild ? tr("backendServerCard.cloudEndpointHttps") : tr("backendServerCard.lanServer")}</span>
            <input
              type="url"
              className="input"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder={isCloudBuild ? "https://api.portraitcraft.example.com" : "http://192.168.1.50:8765"}
            />
          </label>
        )}

        <label style={{ display: "grid", gap: "4px", fontSize: "12px" }}>
          <span>{tr("backendServerCard.accessTokenStudioCloudBearer")}</span>
          <input
            type="password"
            className="input"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            placeholder={tr("backendServerCard.atLeast32Characters")}
          />
        </label>
      </div>

      <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", alignItems: "center" }}>
        <button
          type="button"
          className="btn btn-glass btn-xs"
          disabled={probing}
          onClick={() => void handleProbe()}
        >
          {probing ? <Loader2 size={13} className="ai-spin" /> : <ShieldCheck size={13} />}
          <span>{tr("backendServerCard.testConnectionAndLicense")}</span>
        </button>
        <button
          type="button"
          className="btn btn-accent btn-xs"
          disabled={probing}
          onClick={() => void handleSave()}
        >
          <CheckCircle2 size={13} />
          <span>{isCloudBuild ? tr("backendServerCard.saveTokenAndVerify") : tr("backendServerCard.saveAndConnect")}</span>
        </button>
      </div>

      {error && (
        <p style={{ color: "#f87171", fontSize: "12px", marginTop: "8px" }} role="alert">
          {error}
        </p>
      )}

      {probeResult?.reachable && probeResult.editionInfo && (
        <div
          className="health-summary-row"
          style={{ marginTop: "10px", gap: "6px", flexWrap: "wrap" }}
          data-testid="backend-server-probe-summary"
        >
          <span className="health-badge is-ok">
            {probeResult.editionInfo.edition === "commercial" ? tr("backendServerCard.commercial") : tr("backendServerCard.personal")} ·{" "}
            {probeResult.editionInfo.server_mode}
          </span>
          {probeResult.license && (
            <span className={`health-badge ${probeResult.license.valid ? "is-ok" : ""}`}>
              {tr("backendServerCard.license")} {probeResult.license.enforced
                ? probeResult.license.valid
                  ? tr("backendServerCard.seats", { value: probeResult.license.customer ?? tr("backendServerCard.licensed"), value2: probeResult.license.active_seats ?? 0, value3: probeResult.license.max_concurrent_seats ?? "-" })
                  : tr("backendServerCard.invalid", { reason: probeResult.license.reason })
                : tr("backendServerCard.optional")}
            </span>
          )}
          {probeResult.nasMounts.length > 0 && (
            <span className="health-badge is-ok">
              {tr("backendServerCard.nasShare")} {probeResult.nasMounts.map((m) => m.name).join(", ")}
            </span>
          )}
          {probeResult.scheduler && (
            <span className="health-badge">
              {tr("backendServerCard.queueActive")} {probeResult.scheduler.active_count}/{probeResult.scheduler.max_concurrent} {tr("backendServerCard.queued")}{" "}
              {probeResult.scheduler.queued_total}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

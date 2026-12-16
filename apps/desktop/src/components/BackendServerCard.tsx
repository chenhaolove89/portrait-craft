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
            ? `云端商业引擎鉴权成功：${res.baseUrl}`
            : `已连接至局域网商业引擎服务器：${res.baseUrl}`,
        );
        onConnected?.();
      } else {
        setError(res.error || "连接凭证已保存，但暂时无法连接到目标服务器。");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存服务器连接配置失败。");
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
        {isCloudBuild ? "云端商业算力集群连接" : "影楼局域网商业服务器连接（RTX 5090 / NAS）"}
      </strong>
      <p className="empty-muted" style={{ margin: "4px 0 10px" }}>
        {isCloudBuild
          ? "当前为商业云端版安装包，服务端点已在发版期锁定；请填写访问令牌以连接云端精修算力。"
          : "当前为影楼私有化局域网版安装包，请填写局域网 RTX 5090 主机地址与访问令牌。"}
      </p>

      <div style={{ display: "grid", gap: "8px", marginBottom: "10px" }}>
        {isCloudBuild && lockedCloudUrl ? (
          <div style={{ fontSize: "12px", opacity: 0.88 }}>
            <span>已锁定云端服务地址：</span>
            <code>{lockedCloudUrl}</code>
          </div>
        ) : (
          <label style={{ display: "grid", gap: "4px", fontSize: "12px" }}>
            <span>{isCloudBuild ? "云端服务地址（HTTPS）" : "局域网服务器地址"}</span>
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
          <span>访问令牌（Studio / Cloud Bearer Token）</span>
          <input
            type="password"
            className="input"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            placeholder="输入 >=32 位访问令牌"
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
          <span>测试连接与合规探测</span>
        </button>
        <button
          type="button"
          className="btn btn-accent btn-xs"
          disabled={probing}
          onClick={() => void handleSave()}
        >
          <CheckCircle2 size={13} />
          <span>{isCloudBuild ? "保存令牌并验证连接" : "保存并连接服务器"}</span>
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
            {probeResult.editionInfo.edition === "commercial" ? "Commercial 商业合规" : "Personal 个人版"} ·{" "}
            {probeResult.editionInfo.server_mode}
          </span>
          {probeResult.license && (
            <span className={`health-badge ${probeResult.license.valid ? "is-ok" : ""}`}>
              授权：{probeResult.license.enforced
                ? probeResult.license.valid
                  ? `${probeResult.license.customer ?? "已授权"} (${probeResult.license.active_seats ?? 0}/${probeResult.license.max_concurrent_seats ?? "-"} 席位)`
                  : `无效 (${probeResult.license.reason})`
                : "未强制授权"}
            </span>
          )}
          {probeResult.nasMounts.length > 0 && (
            <span className="health-badge is-ok">
              NAS 共享：{probeResult.nasMounts.map((m) => m.name).join(", ")}
            </span>
          )}
          {probeResult.scheduler && (
            <span className="health-badge">
              调度队列：活跃 {probeResult.scheduler.active_count}/{probeResult.scheduler.max_concurrent} · 排队{" "}
              {probeResult.scheduler.queued_total}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

import { t } from "../i18n";
import React, { useState } from "react";
import {
  CheckCircle2,
  Cpu,
  ExternalLink,
  FolderSearch,
  Globe,
  KeyRound,
  Link2,
  Loader2,
  PlugZap,
  QrCode,
  RefreshCw,
  Server,
  ShieldCheck,
  UploadCloud,
  X,
} from "lucide-react";
import type {
  HomeRigConnection,
  MobileComputeSource,
  MobilePhotoSource,
  RemoteFolderImage,
  RemoteTetherSession,
  UploadBandwidthMode,
} from "../types/mobile";
import type { MobileUploadProgress, PreferredTransportChannel } from "../services/homeRigClient";
import { formatHomeRigRouteBadge, openMobileExternalBrowser } from "../services/tsnetTunnelClient";
import { QrPairingScanner } from "./QrPairingScanner";

interface HomeRigConnectSheetProps {
  open: boolean;
  onClose: () => void;
  connection: HomeRigConnection;
  computeSource: MobileComputeSource;
  currentPhoto: MobilePhotoSource | null;
  uploadMode: UploadBandwidthMode;
  onChangeUploadMode: (mode: UploadBandwidthMode) => void;
  onConnectPairingCode: (
    code: string,
    customRelayUrl?: string,
    extra?: { customControlUrl?: string; tsnetAuthKey?: string },
  ) => Promise<void>;
  onConnectManualP2p: (params: {
    endpointId: string;
    token: string;
    customRelayUrl?: string;
  }) => Promise<void>;
  onConnectManual: (url: string, token: string) => Promise<void>;
  onSwitchTransportChannel?: (channel: PreferredTransportChannel) => Promise<void>;
  onRefreshP2pStatus: () => Promise<void>;
  onDisconnect: () => void;
  onSwitchComputeSource: (source: MobileComputeSource) => void;
  onUploadCurrentPhoto: (
    forceOriginalRaw?: boolean,
    onProgress?: (progress: MobileUploadProgress) => void,
  ) => Promise<void>;
  onBrowseHomeFolder: (folder: string) => Promise<RemoteFolderImage[]>;
  onSelectRemoteImage: (img: RemoteFolderImage) => Promise<void>;
  activeTether: RemoteTetherSession | null;
  onStartRemoteTether: (watchDir: string) => Promise<void>;
  onStopRemoteTether: () => Promise<void>;
}

export const HomeRigConnectSheet: React.FC<HomeRigConnectSheetProps> = ({
  open,
  onClose,
  connection,
  computeSource,
  currentPhoto,
  uploadMode,
  onChangeUploadMode,
  onConnectPairingCode,
  onConnectManualP2p,
  onConnectManual,
  onSwitchTransportChannel,
  onRefreshP2pStatus,
  onDisconnect,
  onSwitchComputeSource,
  onUploadCurrentPhoto,
  onBrowseHomeFolder,
  onSelectRemoteImage,
}) => {
  const [connectMode, setConnectMode] = useState<"pairing" | "p2p_manual" | "manual">("pairing");
  const [pairingCode, setPairingCode] = useState("");
  const [p2pEndpointId, setP2pEndpointId] = useState(connection.p2pEndpointId || "");
  const [p2pToken, setP2pToken] = useState(connection.token || "");
  const [customControlUrl, setCustomControlUrl] = useState(connection.tsnetControlUrl || "");
  const [tsnetAuthKey, setTsnetAuthKey] = useState("");
  const [customRelayUrl, setCustomRelayUrl] = useState("");
  const [showAdvancedConfig, setShowAdvancedConfig] = useState(false);
  const [scannerOpen, setScannerOpen] = useState(false);
  const [manualUrl, setManualUrl] = useState(connection.baseUrl || "http://192.168.1.20:8765");
  const [manualToken, setManualToken] = useState(connection.token || "");
  const [folderPath, setFolderPath] = useState("");
  const [folderImages, setFolderImages] = useState<RemoteFolderImage[]>([]);
  const [busyText, setBusyText] = useState<string | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);

  if (!open) return null;

  const routeBadge = formatHomeRigRouteBadge(connection);

  const runPairingConnect = async (rawCode: string) => {
    setErrorText(null);
    setBusyText(t("rig.choosing"));
    try {
      await onConnectPairingCode(rawCode.trim(), customRelayUrl.trim() || undefined, {
        customControlUrl: customControlUrl.trim() || undefined,
        tsnetAuthKey: tsnetAuthKey.trim() || undefined,
      });
      setPairingCode("");
      setTsnetAuthKey("");
      setScannerOpen(false);
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handlePairingSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await runPairingConnect(pairingCode);
  };

  const handleQrDetected = (detectedCode: string) => {
    setPairingCode(detectedCode);
    setScannerOpen(false);
    void runPairingConnect(detectedCode);
  };

  const handleManualP2pSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorText(null);
    setBusyText(t("rig.irohConnecting"));
    try {
      await onConnectManualP2p({
        endpointId: p2pEndpointId,
        token: p2pToken,
        customRelayUrl: customRelayUrl.trim() || undefined,
      });
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorText(null);
    setBusyText(t("rig.connecting"));
    try {
      await onConnectManual(manualUrl, manualToken);
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleRefreshRoute = async () => {
    setErrorText(null);
    setBusyText(t("rig.refreshing"));
    try {
      await onRefreshP2pStatus();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleSwitchChannel = async (channel: PreferredTransportChannel) => {
    if (!onSwitchTransportChannel) return;
    setErrorText(null);
    setBusyText(
      channel === "p2p_hole_punch"
        ? t("rig.toIroh")
        : channel === "embedded_tsnet"
          ? t("rig.toTailscale")
          : t("rig.autoSwitch"),
    );
    try {
      await onSwitchTransportChannel(channel);
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleUploadClick = async (forceOriginalRaw = false) => {
    setErrorText(null);
    setBusyText(t("upload.start"));
    try {
      await onUploadCurrentPhoto(forceOriginalRaw, (progress) => {
        setBusyText(
          t("upload.resume", { percent: progress.percent, chunk: progress.chunkIndex, total: progress.totalChunks }),
        );
      });
      onClose();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleInspectFolder = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!folderPath.trim()) return;
    setErrorText(null);
    setBusyText(t("photo.readingFolder"));
    try {
      const list = await onBrowseHomeFolder(folderPath);
      setFolderImages(list);
      if (list.length === 0) {
        setErrorText(t("photo.none"));
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handlePickRemote = async (item: RemoteFolderImage) => {
    setErrorText(null);
    setBusyText(t("photo.loading", { name: item.filename }));
    try {
      await onSelectRemoteImage(item);
      onClose();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  return (
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label={t("rig.connect")}>
      <div className="pc-sheet">
        <div className="pc-sheet-grabber" aria-hidden="true" />
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <Server size={17} />
            <h2>{t("rig.connect")}</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label={t("common.close")}>
            <X size={17} />
          </button>
        </header>

        <div className="pc-sheet-body">
          {connection.tsnetNeedsLogin ? (
            <div className="pc-workflow-card">
              <div className="pc-workflow-head">
                <ShieldCheck size={15} />
                <strong>{t("rig.signInTitle")}</strong>
              </div>
              <p className="pc-tsnet-auth-hint">
                {t("rig.signInInfo")}</p>
              {connection.tsnetAuthUrl && (
                <button
                  type="button"
                  className="pc-btn pc-btn-primary"
                  onClick={() => openMobileExternalBrowser(connection.tsnetAuthUrl!)}
                >
                  <ExternalLink size={14} />
                  <span>{t("rig.authorize")}</span>
                </button>
              )}
              <div className="pc-inline-actions pc-tsnet-auth-actions">
                <button
                  type="button"
                  className="pc-btn pc-btn-secondary"
                  disabled={Boolean(busyText)}
                  onClick={() => void handleRefreshRoute()}
                >
                  <RefreshCw size={13} />
                  <span>{t("rig.authorized")}</span>
                </button>
                {connection.unifiedTicket?.iroh && onSwitchTransportChannel && (
                  <button
                    type="button"
                    className="pc-btn pc-btn-secondary"
                    disabled={Boolean(busyText)}
                    onClick={() => void handleSwitchChannel("p2p_hole_punch")}
                  >
                    <span>{t("rig.fallback")}</span>
                  </button>
                )}
                <button type="button" className="pc-link-danger" onClick={onDisconnect}>
                  {t("common.cancel")}</button>
              </div>
            </div>
          ) : connection.connected && connection.nodeInfo ? (
            <>
              <div className="pc-mode-switch">
                <button
                  type="button"
                  className={`pc-mode-btn ${computeSource === "offline_local" ? "is-active" : ""}`}
                  onClick={() => onSwitchComputeSource("offline_local")}
                >
                  <Cpu size={14} />
                  <span>{t("rig.local")}</span>
                </button>
                <button
                  type="button"
                  className={`pc-mode-btn ${computeSource === "home_rig" ? "is-active" : ""}`}
                  onClick={() => onSwitchComputeSource("home_rig")}
                >
                  <Server size={14} />
                  <span>{t("rig.desktop")}</span>
                </button>
              </div>

              <div className="pc-node-card">
                <div className="pc-node-head">
                  <span className="pc-status-online">
                    <CheckCircle2 size={15} />
                    <span>{connection.nodeInfo.hostname}</span>
                  </span>
                  <div className="pc-inline-actions">
                    <button
                      type="button"
                      className="pc-link-refresh"
                      disabled={Boolean(busyText)}
                      onClick={handleRefreshRoute}
                    >
                      <RefreshCw size={12} />
                      <span>{t("common.refresh")}</span>
                    </button>
                    <button type="button" className="pc-link-danger" onClick={onDisconnect}>
                      {t("rig.disconnect")}</button>
                  </div>
                </div>

                <div className="pc-route-badge-row">
                  <span className="pc-route-badge">{routeBadge}</span>
                  {connection.tsnetControlUrl && (
                    <span className="pc-route-subbadge">{t("rig.headscale")}</span>
                  )}
                </div>

                <div className="pc-node-meta">
                  <span>{connection.nodeInfo.gpu_name}</span>
                  <span>{t("rig.latency", { ms: connection.latencyMs ?? "-" })}</span>
                </div>

                {connection.unifiedTicket && onSwitchTransportChannel && (
                  <div className="pc-channel-switch-row">
                    <button
                      type="button"
                      className="pc-channel-chip"
                      disabled={Boolean(busyText)}
                      onClick={() => void handleSwitchChannel("auto")}
                    >
                      {t("rig.auto")}</button>
                    {connection.unifiedTicket.tailscale && (
                      <button
                        type="button"
                        className={`pc-channel-chip ${connection.transportMode === "embedded_tsnet" ? "is-active" : ""}`}
                        disabled={Boolean(busyText)}
                        onClick={() => void handleSwitchChannel("embedded_tsnet")}
                      >
                        {t("rig.embedded")}</button>
                    )}
                    {connection.unifiedTicket.iroh && (
                      <button
                        type="button"
                        className={`pc-channel-chip ${connection.transportMode === "p2p_hole_punch" ? "is-active" : ""}`}
                        disabled={Boolean(busyText)}
                        onClick={() => void handleSwitchChannel("p2p_hole_punch")}
                      >
                        {t("rig.iroh")}</button>
                    )}
                  </div>
                )}
              </div>

              <div className="pc-workflow-card">
                <div className="pc-workflow-head">
                  <UploadCloud size={15} />
                  <strong>{t("rig.sendPhoto")}</strong>
                </div>
                <div className="pc-segment">
                  <button
                    type="button"
                    className={uploadMode === "smart_preview" ? "is-active" : ""}
                    onClick={() => onChangeUploadMode("smart_preview")}
                  >
                    <span>{t("rig.preview")}</span>
                  </button>
                  <button
                    type="button"
                    className={uploadMode === "original_raw" ? "is-active" : ""}
                    onClick={() => onChangeUploadMode("original_raw")}
                  >
                    <span>{t("rig.original")}</span>
                  </button>
                </div>
                {(() => {
                  const canUploadCurrentPhoto = Boolean(
                    currentPhoto?.localFile || currentPhoto?.hasPersistedOriginal,
                  );
                  const uploadLabel = canUploadCurrentPhoto
                    ? t("rig.send", { name: currentPhoto!.name })
                    : !currentPhoto
                      ? t("rig.importFirst")
                      : currentPhoto.origin === "home_folder"
                        ? t("rig.alreadySent")
                        : t("rig.originalMissing");
                  return (
                    <button
                      type="button"
                      className="pc-btn pc-btn-primary"
                      disabled={Boolean(busyText) || !canUploadCurrentPhoto}
                      onClick={() => handleUploadClick(false)}
                    >
                      <span>{uploadLabel}</span>
                    </button>
                  );
                })()}
              </div>

              <div className="pc-workflow-card">
                <div className="pc-workflow-head">
                  <FolderSearch size={15} />
                  <strong>{t("rig.folder")}</strong>
                </div>
                <form className="pc-inline-form" onSubmit={handleInspectFolder}>
                  <input
                    type="text"
                    placeholder={t("rig.folderExample")}
                    value={folderPath}
                    onChange={(e) => setFolderPath(e.target.value)}
                  />
                  <button type="submit" className="pc-btn pc-btn-secondary" disabled={Boolean(busyText)}>
                    {t("common.open")}</button>
                </form>

                {folderImages.length > 0 && (
                  <ul className="pc-remote-list">
                    {folderImages.slice(0, 40).map((item) => (
                      <li key={item.path}>
                        <button
                          type="button"
                          className="pc-remote-item"
                          onClick={() => handlePickRemote(item)}
                        >
                          <span className="pc-remote-name">{item.filename}</span>
                          <span className="pc-remote-meta">
                            {(item.size_bytes / (1024 * 1024)).toFixed(1)} MB
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </>
          ) : (
            <div className="pc-connect-box">
              <div className="pc-segment pc-segment-3">
                <button
                  type="button"
                  className={connectMode === "pairing" ? "is-active" : ""}
                  onClick={() => setConnectMode("pairing")}
                >
                  <PlugZap size={13} />
                  <span>{t("rig.scanPair")}</span>
                </button>
                <button
                  type="button"
                  className={connectMode === "p2p_manual" ? "is-active" : ""}
                  onClick={() => setConnectMode("p2p_manual")}
                >
                  <Globe size={13} />
                  <span>{t("rig.iroh")}</span>
                </button>
                <button
                  type="button"
                  className={connectMode === "manual" ? "is-active" : ""}
                  onClick={() => setConnectMode("manual")}
                >
                  <KeyRound size={13} />
                  <span>{t("rig.lan")}</span>
                </button>
              </div>

              {connectMode === "pairing" && (
                <form className="pc-form" onSubmit={handlePairingSubmit}>
                  <div className="pc-form-toolbar">
                    <span className="pc-form-label">{t("rig.code")}</span>
                    <button
                      type="button"
                      className="pc-btn pc-btn-secondary pc-btn-sm"
                      onClick={() => setScannerOpen((v) => !v)}
                    >
                      <QrCode size={14} />
                      <span>{scannerOpen ? t("common.collapse") : t("rig.scan")}</span>
                    </button>
                  </div>

                  {scannerOpen && (
                    <QrPairingScanner
                      onDetected={handleQrDetected}
                      onCancel={() => setScannerOpen(false)}
                    />
                  )}

                  <label className="pc-field">
                    <textarea
                      rows={3}
                      placeholder={t("rig.paste")}
                      value={pairingCode}
                      onChange={(e) => setPairingCode(e.target.value)}
                      required
                    />
                  </label>

                  <button
                    type="button"
                    className="pc-relay-toggle"
                    onClick={() => setShowAdvancedConfig((v) => !v)}
                  >
                    {showAdvancedConfig
                      ? t("rig.hideAdvanced")
                      : t("rig.advanced")}
                  </button>

                  {showAdvancedConfig && (
                    <div className="pc-advanced-stack">
                      <label className="pc-field">
                        <span>{t("rig.controlUrl")}</span>
                        <input
                          type="url"
                          placeholder={t("rig.defaultControl")}
                          value={customControlUrl}
                          onChange={(e) => setCustomControlUrl(e.target.value)}
                        />
                      </label>
                      <label className="pc-field">
                        <span>{t("rig.authKey")}</span>
                        <input
                          type="password"
                          placeholder="tskey-auth-..."
                          value={tsnetAuthKey}
                          onChange={(e) => setTsnetAuthKey(e.target.value)}
                        />
                      </label>
                      <label className="pc-field">
                        <span>{t("rig.relay")}</span>
                        <input
                          type="url"
                          placeholder="https://relay.example.com"
                          value={customRelayUrl}
                          onChange={(e) => setCustomRelayUrl(e.target.value)}
                        />
                      </label>
                    </div>
                  )}

                  <button
                    type="submit"
                    className="pc-btn pc-btn-primary"
                    disabled={Boolean(busyText) || !pairingCode.trim()}
                  >
                    <span>{t("rig.smartConnect")}</span>
                  </button>
                </form>
              )}

              {connectMode === "p2p_manual" && (
                <form className="pc-form" onSubmit={handleManualP2pSubmit}>
                  <label className="pc-field">
                    <span>{t("rig.endpoint")}</span>
                    <input
                      type="text"
                      placeholder={t("rig.endpointHint")}
                      value={p2pEndpointId}
                      onChange={(e) => setP2pEndpointId(e.target.value)}
                      required
                    />
                  </label>
                  <label className="pc-field">
                    <span>{t("rig.token")}</span>
                    <input
                      type="password"
                      placeholder={t("rig.tokenHint")}
                      value={p2pToken}
                      onChange={(e) => setP2pToken(e.target.value)}
                      required
                    />
                  </label>
                  <button
                    type="submit"
                    className="pc-btn pc-btn-primary"
                    disabled={Boolean(busyText) || !p2pEndpointId.trim() || !p2pToken.trim()}
                  >
                    <span>{t("common.connect")}</span>
                  </button>
                </form>
              )}

              {connectMode === "manual" && (
                <form className="pc-form" onSubmit={handleManualSubmit}>
                  <label className="pc-field">
                    <span>{t("rig.address")}</span>
                    <input
                      type="text"
                      placeholder="http://192.168.1.20:8765"
                      value={manualUrl}
                      onChange={(e) => setManualUrl(e.target.value)}
                      required
                    />
                  </label>
                  <label className="pc-field">
                    <span>{t("rig.token")}</span>
                    <input
                      type="password"
                      placeholder={t("rig.tokenHint")}
                      value={manualToken}
                      onChange={(e) => setManualToken(e.target.value)}
                      required
                    />
                  </label>
                  <button
                    type="submit"
                    className="pc-btn pc-btn-primary"
                    disabled={Boolean(busyText)}
                  >
                    <Link2 size={15} />
                    <span>{t("common.connect")}</span>
                  </button>
                </form>
              )}
            </div>
          )}

          {busyText && (
            <div className="pc-feedback pc-feedback-info">
              <Loader2 size={14} className="pc-spin" />
              <span>{busyText}</span>
            </div>
          )}

          {(errorText || (!connection.connected ? connection.lastError : null)) && (
            <div className="pc-feedback pc-feedback-error">
              {errorText || connection.lastError}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

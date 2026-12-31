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
    setBusyText("正在多通道择优连接（局域网 / Tailscale / 备用 iroh）…");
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
    setBusyText("正在通过备用 iroh 连接…");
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
    setBusyText("正在直连…");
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
    setBusyText("刷新通道状态…");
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
        ? "正在切换到备用 iroh 通道…"
        : channel === "embedded_tsnet"
          ? "正在切换到内嵌 Tailscale 通道…"
          : "正在自动重新择优最佳通道…",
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
    setBusyText("正在上传…");
    try {
      await onUploadCurrentPhoto(forceOriginalRaw, (progress) => {
        setBusyText(
          `分片续传中 ${progress.percent}% (${progress.chunkIndex}/${progress.totalChunks})…`,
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
    setBusyText("读取中…");
    try {
      const list = await onBrowseHomeFolder(folderPath);
      setFolderImages(list);
      if (list.length === 0) {
        setErrorText("未找到图片");
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handlePickRemote = async (item: RemoteFolderImage) => {
    setErrorText(null);
    setBusyText(`正在加载 ${item.filename}…`);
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
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label="连接电脑">
      <div className="pc-sheet">
        <div className="pc-sheet-grabber" aria-hidden="true" />
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <Server size={17} />
            <h2>连接电脑</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label="关闭">
            <X size={17} />
          </button>
        </header>

        <div className="pc-sheet-body">
          {connection.tsnetNeedsLogin ? (
            <div className="pc-workflow-card">
              <div className="pc-workflow-head">
                <ShieldCheck size={15} />
                <strong>首次连接需授权您的 Tailscale 账号</strong>
              </div>
              <p className="pc-tsnet-auth-hint">
                纯用户态内嵌，无需安装系统 VPN 客户端、不与现有梯子冲突。授权完成后登录态永久保存在手机端。
              </p>
              {connection.tsnetAuthUrl && (
                <button
                  type="button"
                  className="pc-btn pc-btn-primary"
                  onClick={() => openMobileExternalBrowser(connection.tsnetAuthUrl!)}
                >
                  <ExternalLink size={14} />
                  <span>前往浏览器授权登录 Tailscale</span>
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
                  <span>我已完成授权，立即连通</span>
                </button>
                {connection.unifiedTicket?.iroh && onSwitchTransportChannel && (
                  <button
                    type="button"
                    className="pc-btn pc-btn-secondary"
                    disabled={Boolean(busyText)}
                    onClick={() => void handleSwitchChannel("p2p_hole_punch")}
                  >
                    <span>先用备用 iroh 通道</span>
                  </button>
                )}
                <button type="button" className="pc-link-danger" onClick={onDisconnect}>
                  取消
                </button>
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
                  <span>本机处理</span>
                </button>
                <button
                  type="button"
                  className={`pc-mode-btn ${computeSource === "home_rig" ? "is-active" : ""}`}
                  onClick={() => onSwitchComputeSource("home_rig")}
                >
                  <Server size={14} />
                  <span>电脑处理</span>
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
                      <span>刷新</span>
                    </button>
                    <button type="button" className="pc-link-danger" onClick={onDisconnect}>
                      断开
                    </button>
                  </div>
                </div>

                <div className="pc-route-badge-row">
                  <span className="pc-route-badge">{routeBadge}</span>
                  {connection.tsnetControlUrl && (
                    <span className="pc-route-subbadge">自定义 Headscale</span>
                  )}
                </div>

                <div className="pc-node-meta">
                  <span>{connection.nodeInfo.gpu_name}</span>
                  <span>延迟 {connection.latencyMs ?? "-"} ms</span>
                </div>

                {connection.unifiedTicket && onSwitchTransportChannel && (
                  <div className="pc-channel-switch-row">
                    <button
                      type="button"
                      className="pc-channel-chip"
                      disabled={Boolean(busyText)}
                      onClick={() => void handleSwitchChannel("auto")}
                    >
                      自动择优
                    </button>
                    {connection.unifiedTicket.tailscale && (
                      <button
                        type="button"
                        className={`pc-channel-chip ${connection.transportMode === "embedded_tsnet" ? "is-active" : ""}`}
                        disabled={Boolean(busyText)}
                        onClick={() => void handleSwitchChannel("embedded_tsnet")}
                      >
                        内嵌 Tailscale
                      </button>
                    )}
                    {connection.unifiedTicket.iroh && (
                      <button
                        type="button"
                        className={`pc-channel-chip ${connection.transportMode === "p2p_hole_punch" ? "is-active" : ""}`}
                        disabled={Boolean(busyText)}
                        onClick={() => void handleSwitchChannel("p2p_hole_punch")}
                      >
                        备用 iroh
                      </button>
                    )}
                  </div>
                )}
              </div>

              <div className="pc-workflow-card">
                <div className="pc-workflow-head">
                  <UploadCloud size={15} />
                  <strong>发送当前照片至电脑</strong>
                </div>
                <div className="pc-segment">
                  <button
                    type="button"
                    className={uploadMode === "smart_preview" ? "is-active" : ""}
                    onClick={() => onChangeUploadMode("smart_preview")}
                  >
                    <span>预览图</span>
                  </button>
                  <button
                    type="button"
                    className={uploadMode === "original_raw" ? "is-active" : ""}
                    onClick={() => onChangeUploadMode("original_raw")}
                  >
                    <span>原片（支持 2MB 分片续传）</span>
                  </button>
                </div>
                {(() => {
                  const canUploadCurrentPhoto = Boolean(
                    currentPhoto?.localFile || currentPhoto?.hasPersistedOriginal,
                  );
                  const uploadLabel = canUploadCurrentPhoto
                    ? `发送 ${currentPhoto!.name}`
                    : !currentPhoto
                      ? "请先导入照片"
                      : currentPhoto.origin === "home_folder"
                        ? "当前照片已在电脑端"
                        : "本地原片缺失，请重新导入";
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
                  <strong>打开电脑文件夹</strong>
                </div>
                <form className="pc-inline-form" onSubmit={handleInspectFolder}>
                  <input
                    type="text"
                    placeholder="例如 D:\Photos"
                    value={folderPath}
                    onChange={(e) => setFolderPath(e.target.value)}
                  />
                  <button type="submit" className="pc-btn pc-btn-secondary" disabled={Boolean(busyText)}>
                    打开
                  </button>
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
                  <span>扫码配对</span>
                </button>
                <button
                  type="button"
                  className={connectMode === "p2p_manual" ? "is-active" : ""}
                  onClick={() => setConnectMode("p2p_manual")}
                >
                  <Globe size={13} />
                  <span>备用 iroh</span>
                </button>
                <button
                  type="button"
                  className={connectMode === "manual" ? "is-active" : ""}
                  onClick={() => setConnectMode("manual")}
                >
                  <KeyRound size={13} />
                  <span>局域网</span>
                </button>
              </div>

              {connectMode === "pairing" && (
                <form className="pc-form" onSubmit={handlePairingSubmit}>
                  <div className="pc-form-toolbar">
                    <span className="pc-form-label">配对码（支持 PCM3 多通道 / PCM2 / PCM1）</span>
                    <button
                      type="button"
                      className="pc-btn pc-btn-secondary pc-btn-sm"
                      onClick={() => setScannerOpen((v) => !v)}
                    >
                      <QrCode size={14} />
                      <span>{scannerOpen ? "收起" : "扫码"}</span>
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
                      placeholder="粘贴 PCM3: / PCM2: / PCM1: 配对码"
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
                      ? "隐藏 Headscale / 中继高级设置"
                      : "高级：自定义 Headscale URL / Auth Key / iroh 中继 (可选)"}
                  </button>

                  {showAdvancedConfig && (
                    <div className="pc-advanced-stack">
                      <label className="pc-field">
                        <span>自定义 Headscale 控制面 URL（可选）</span>
                        <input
                          type="url"
                          placeholder="留空走 Tailscale 官方云，或填 https://hs.example.com"
                          value={customControlUrl}
                          onChange={(e) => setCustomControlUrl(e.target.value)}
                        />
                      </label>
                      <label className="pc-field">
                        <span>Tailscale / Headscale Auth Key（可选，免浏览器登录）</span>
                        <input
                          type="password"
                          placeholder="tskey-auth-..."
                          value={tsnetAuthKey}
                          onChange={(e) => setTsnetAuthKey(e.target.value)}
                        />
                      </label>
                      <label className="pc-field">
                        <span>备用 iroh 自定义中继 URL（可选）</span>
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
                    <span>智能连接电脑</span>
                  </button>
                </form>
              )}

              {connectMode === "p2p_manual" && (
                <form className="pc-form" onSubmit={handleManualP2pSubmit}>
                  <label className="pc-field">
                    <span>节点公钥 (iroh EndpointId)</span>
                    <input
                      type="text"
                      placeholder="输入电脑公钥"
                      value={p2pEndpointId}
                      onChange={(e) => setP2pEndpointId(e.target.value)}
                      required
                    />
                  </label>
                  <label className="pc-field">
                    <span>访问密钥</span>
                    <input
                      type="password"
                      placeholder="输入密钥"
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
                    <span>连接</span>
                  </button>
                </form>
              )}

              {connectMode === "manual" && (
                <form className="pc-form" onSubmit={handleManualSubmit}>
                  <label className="pc-field">
                    <span>电脑地址</span>
                    <input
                      type="text"
                      placeholder="http://192.168.1.20:8765"
                      value={manualUrl}
                      onChange={(e) => setManualUrl(e.target.value)}
                      required
                    />
                  </label>
                  <label className="pc-field">
                    <span>访问密钥</span>
                    <input
                      type="password"
                      placeholder="输入密钥"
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
                    <span>连接</span>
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

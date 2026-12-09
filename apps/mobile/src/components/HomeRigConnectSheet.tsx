import React, { useState } from "react";
import {
  CheckCircle2,
  Cpu,
  FolderSearch,
  Globe,
  KeyRound,
  Link2,
  Loader2,
  PlugZap,
  QrCode,
  Radio,
  RefreshCw,
  Server,
  ShieldCheck,
  UploadCloud,
  X,
  Zap,
} from "lucide-react";
import {
  formatEndpointFingerprint,
  isTauriP2pRuntime,
} from "../services/p2pTunnelClient";
import type {
  HomeRigConnection,
  MobileComputeSource,
  MobilePhotoSource,
  P2pRouteMode,
  RemoteFolderImage,
  RemoteTetherSession,
  UploadBandwidthMode,
} from "../types/mobile";
import { QrPairingScanner } from "./QrPairingScanner";

interface HomeRigConnectSheetProps {
  open: boolean;
  onClose: () => void;
  connection: HomeRigConnection;
  computeSource: MobileComputeSource;
  currentPhoto: MobilePhotoSource | null;
  uploadMode: UploadBandwidthMode;
  onChangeUploadMode: (mode: UploadBandwidthMode) => void;
  onConnectPairingCode: (code: string, customRelayUrl?: string) => Promise<void>;
  onConnectManualP2p: (params: {
    endpointId: string;
    token: string;
    customRelayUrl?: string;
  }) => Promise<void>;
  onConnectManual: (url: string, token: string) => Promise<void>;
  onRefreshP2pStatus: () => Promise<void>;
  onDisconnect: () => void;
  onSwitchComputeSource: (source: MobileComputeSource) => void;
  onUploadCurrentPhoto: (forceOriginalRaw?: boolean) => Promise<void>;
  onBrowseHomeFolder: (folder: string) => Promise<RemoteFolderImage[]>;
  onSelectRemoteImage: (img: RemoteFolderImage) => Promise<void>;
  activeTether: RemoteTetherSession | null;
  onStartRemoteTether: (watchDir: string) => Promise<void>;
  onStopRemoteTether: () => Promise<void>;
}

function renderRouteBadge(
  transportMode?: HomeRigConnection["transportMode"],
  routeMode?: P2pRouteMode | null,
): { label: string; className: string; icon: React.ReactNode } {
  if (transportMode === "p2p_hole_punch") {
    if (routeMode === "p2p_direct") {
      return {
        label: "P2P 异地打洞直连 (UDP QUIC)",
        className: "pc-route-badge is-direct",
        icon: <Zap size={13} />,
      };
    }
    if (routeMode === "encrypted_relay") {
      return {
        label: "P2P 加密中继保底 (TLS Relay)",
        className: "pc-route-badge is-relay",
        icon: <ShieldCheck size={13} />,
      };
    }
    return {
      label: "P2P 正在协商打洞路径…",
      className: "pc-route-badge is-negotiating",
      icon: <Globe size={13} />,
    };
  }
  return {
    label: "HTTP 地址直连",
    className: "pc-route-badge is-http",
    icon: <Link2 size={13} />,
  };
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
  onRefreshP2pStatus,
  onDisconnect,
  onSwitchComputeSource,
  onUploadCurrentPhoto,
  onBrowseHomeFolder,
  onSelectRemoteImage,
  activeTether,
  onStartRemoteTether,
  onStopRemoteTether,
}) => {
  const [connectMode, setConnectMode] = useState<"pairing" | "p2p_manual" | "manual">("pairing");
  const [pairingCode, setPairingCode] = useState("");
  const [p2pEndpointId, setP2pEndpointId] = useState(connection.p2pEndpointId || "");
  const [p2pToken, setP2pToken] = useState(connection.token || "");
  const [customRelayUrl, setCustomRelayUrl] = useState("");
  const [showRelayConfig, setShowRelayConfig] = useState(false);
  const [scannerOpen, setScannerOpen] = useState(false);
  const [manualUrl, setManualUrl] = useState(connection.baseUrl || "http://192.168.1.20:8765");
  const [manualToken, setManualToken] = useState(connection.token || "");
  const [folderPath, setFolderPath] = useState("");
  const [tetherWatchDir, setTetherWatchDir] = useState("");
  const [folderImages, setFolderImages] = useState<RemoteFolderImage[]>([]);
  const [busyText, setBusyText] = useState<string | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);

  if (!open) return null;

  const nativeP2pReady = isTauriP2pRuntime();

  const runPairingConnect = async (rawCode: string) => {
    setErrorText(null);
    const trimmed = rawCode.trim();
    setBusyText(
      trimmed.startsWith("PCM2:")
        ? "正在发起 QUIC P2P 异地打洞并建立加密隧道…"
        : "正在探测配对地址并验证密钥…",
    );
    try {
      await onConnectPairingCode(trimmed, customRelayUrl.trim() || undefined);
      setPairingCode("");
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
    setBusyText("正在通过电脑公钥发起 QUIC P2P 异地打洞…");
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
    setBusyText("正在验证家庭电脑地址与密钥…");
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
    setBusyText("正在检测当前 P2P 打洞链路状态…");
    try {
      await onRefreshP2pStatus();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleUploadClick = async (forceOriginalRaw = false) => {
    setErrorText(null);
    setBusyText(
      forceOriginalRaw
        ? "正在补传完整原始 RAW 到家里电脑…"
        : "正在上传图片至家里电脑并唤醒 AI 管线…",
    );
    try {
      await onUploadCurrentPhoto(forceOriginalRaw);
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
    setBusyText("正在读取家里电脑目录…");
    try {
      const list = await onBrowseHomeFolder(folderPath);
      setFolderImages(list);
      if (list.length === 0) {
        setErrorText("该目录下未发现支持的人像 RAW / JPEG 照片。");
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handlePickRemote = async (item: RemoteFolderImage) => {
    setErrorText(null);
    setBusyText(`正在从家里电脑拉取 ${item.filename} 的 WebP 预览…`);
    try {
      await onSelectRemoteImage(item);
      onClose();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleStartTether = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!tetherWatchDir.trim()) return;
    setErrorText(null);
    setBusyText("正在开启相机热目录实时跟拍…");
    try {
      await onStartRemoteTether(tetherWatchDir);
      onClose();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const handleStopTether = async () => {
    setErrorText(null);
    setBusyText("正在停止热目录跟拍…");
    try {
      await onStopRemoteTether();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyText(null);
    }
  };

  const routeBadge = renderRouteBadge(connection.transportMode, connection.p2pRouteMode);

  return (
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label="家庭私有算力协同">
      <div className="pc-sheet">
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <Server size={18} />
            <h2>家庭电脑私有算力 (P2P 打洞)</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label="关闭">
            <X size={18} />
          </button>
        </header>

        <div className="pc-sheet-body">
          {/* Compute Mode Switch */}
          <div className="pc-mode-switch">
            <button
              type="button"
              className={`pc-mode-btn ${computeSource === "offline_local" ? "is-active" : ""}`}
              onClick={() => onSwitchComputeSource("offline_local")}
            >
              <Cpu size={15} />
              <span>手机端侧离线 (WebGL2)</span>
            </button>
            <button
              type="button"
              className={`pc-mode-btn ${computeSource === "home_rig" ? "is-active" : ""}`}
              disabled={!connection.connected}
              onClick={() => onSwitchComputeSource("home_rig")}
            >
              <Server size={15} />
              <span>家庭电脑满血 AI</span>
            </button>
          </div>

          {connection.connected && connection.nodeInfo ? (
            <div className="pc-node-card">
              <div className="pc-node-head">
                <span className="pc-status-online">
                  <CheckCircle2 size={15} />
                  <span>已连接：{connection.nodeInfo.hostname}</span>
                </span>
                <button type="button" className="pc-link-danger" onClick={onDisconnect}>
                  断开绑定
                </button>
              </div>

              <div className="pc-route-row">
                <span className={routeBadge.className}>
                  {routeBadge.icon}
                  <span>{routeBadge.label}</span>
                </span>
                {connection.transportMode === "p2p_hole_punch" && (
                  <button
                    type="button"
                    className="pc-link-refresh"
                    disabled={Boolean(busyText)}
                    onClick={handleRefreshRoute}
                  >
                    <RefreshCw size={12} />
                    <span>刷新链路</span>
                  </button>
                )}
              </div>

              <div className="pc-node-meta">
                <span>显卡：{connection.nodeInfo.gpu_name}</span>
                <span>
                  显存：
                  {connection.nodeInfo.vram_total_mb > 0
                    ? `${(connection.nodeInfo.vram_total_mb / 1024).toFixed(1)} GB`
                    : "CPU 模式"}
                </span>
                <span>档位：{connection.nodeInfo.effective_tier}</span>
                <span>延迟：{connection.latencyMs ?? "-"} ms</span>
                <span>基础模型：{connection.nodeInfo.foundation_ready ? "已就绪" : "待安装"}</span>
              </div>

              {connection.transportMode === "p2p_hole_punch" && connection.p2pEndpointId ? (
                <div className="pc-node-url">
                  节点公钥：{formatEndpointFingerprint(connection.p2pEndpointId)} · 本地隧道：
                  {connection.baseUrl}
                </div>
              ) : (
                <div className="pc-node-url">{connection.baseUrl}</div>
              )}
            </div>
          ) : (
            <div className="pc-connect-box">
              <div className="pc-segment pc-segment-3">
                <button
                  type="button"
                  className={connectMode === "pairing" ? "is-active" : ""}
                  onClick={() => setConnectMode("pairing")}
                >
                  <PlugZap size={14} />
                  <span>异地打洞码 (PCM2)</span>
                </button>
                <button
                  type="button"
                  className={connectMode === "p2p_manual" ? "is-active" : ""}
                  onClick={() => setConnectMode("p2p_manual")}
                >
                  <Globe size={14} />
                  <span>P2P 公钥直连</span>
                </button>
                <button
                  type="button"
                  className={connectMode === "manual" ? "is-active" : ""}
                  onClick={() => setConnectMode("manual")}
                >
                  <KeyRound size={14} />
                  <span>HTTP 地址</span>
                </button>
              </div>

              {!nativeP2pReady && connectMode !== "manual" && (
                <div className="pc-p2p-env-hint">
                  提示：当前处于网页浏览器调试环境，原生 QUIC UDP 打洞需在 Android APK 或 Tauri
                  桌面调试壳中运行。
                </div>
              )}

              {connectMode === "pairing" && (
                <form className="pc-form" onSubmit={handlePairingSubmit}>
                  <div className="pc-form-toolbar">
                    <span className="pc-form-label">扫码或粘贴家里电脑配对码（支持 PCM2 / PCM1）</span>
                    <button
                      type="button"
                      className="pc-btn pc-btn-secondary pc-btn-sm"
                      onClick={() => setScannerOpen((v) => !v)}
                    >
                      <QrCode size={14} />
                      <span>{scannerOpen ? "收起扫码" : "摄像头扫码"}</span>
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
                      placeholder="PCM2:eyJ2IjoyLCJlbmRwb2ludElkIjoiLi4uIiwidG9rZW4iOiIuLi4ifQ"
                      value={pairingCode}
                      onChange={(e) => setPairingCode(e.target.value)}
                      required
                    />
                  </label>

                  <button
                    type="button"
                    className="pc-relay-toggle"
                    onClick={() => setShowRelayConfig((v) => !v)}
                  >
                    {showRelayConfig ? "隐藏自定义私有中继" : "高级：自定义私有中继服务器 (可选)"}
                  </button>

                  {showRelayConfig && (
                    <label className="pc-field">
                      <span>自建 iroh-relay 地址（留空默认自动打洞 + 内置免费加密中继）</span>
                      <input
                        type="url"
                        placeholder="https://relay.yourdomain.com"
                        value={customRelayUrl}
                        onChange={(e) => setCustomRelayUrl(e.target.value)}
                      />
                    </label>
                  )}

                  <button
                    type="submit"
                    className="pc-btn pc-btn-primary"
                    disabled={Boolean(busyText) || !pairingCode.trim()}
                  >
                    <Zap size={16} />
                    <span>建立异地 P2P 加密打洞隧道</span>
                  </button>
                </form>
              )}

              {connectMode === "p2p_manual" && (
                <form className="pc-form" onSubmit={handleManualP2pSubmit}>
                  <label className="pc-field">
                    <span>家庭电脑节点公钥 (64位 Endpoint ID)</span>
                    <input
                      type="text"
                      placeholder="64 位十六进制 Ed25519 公钥"
                      value={p2pEndpointId}
                      onChange={(e) => setP2pEndpointId(e.target.value)}
                      required
                    />
                  </label>
                  <label className="pc-field">
                    <span>访问密钥 Token</span>
                    <input
                      type="password"
                      placeholder="家庭电脑桥接输出的随机密钥"
                      value={p2pToken}
                      onChange={(e) => setP2pToken(e.target.value)}
                      required
                    />
                  </label>
                  <label className="pc-field">
                    <span>自定义私有中继 URL（可选，留空自动打洞 + 免费中继保底）</span>
                    <input
                      type="url"
                      placeholder="https://relay.yourdomain.com"
                      value={customRelayUrl}
                      onChange={(e) => setCustomRelayUrl(e.target.value)}
                    />
                  </label>
                  <button
                    type="submit"
                    className="pc-btn pc-btn-primary"
                    disabled={Boolean(busyText) || !p2pEndpointId.trim() || !p2pToken.trim()}
                  >
                    <Zap size={16} />
                    <span>通过公钥打洞连接并保存</span>
                  </button>
                </form>
              )}

              {connectMode === "manual" && (
                <form className="pc-form" onSubmit={handleManualSubmit}>
                  <label className="pc-field">
                    <span>家庭电脑 HTTP 地址（局域网 / 已有公网反代兜底）</span>
                    <input
                      type="text"
                      placeholder="http://192.168.1.20:8765 或 https://studio.example.com"
                      value={manualUrl}
                      onChange={(e) => setManualUrl(e.target.value)}
                      required
                    />
                  </label>
                  <label className="pc-field">
                    <span>访问密钥 (PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN)</span>
                    <input
                      type="password"
                      placeholder="至少 32 位高强度随机密钥"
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
                    <Link2 size={16} />
                    <span>测试连接并保存</span>
                  </button>
                </form>
              )}
            </div>
          )}

          {/* Dual Workflow Actions when connected */}
          {connection.connected && (
            <div className="pc-remote-workflows">
              {/* Workflow A: Upload mobile photo to home workstation */}
              <div className="pc-workflow-card">
                <div className="pc-workflow-head">
                  <UploadCloud size={16} />
                  <strong>模式 A：把当前手机照片发回家里精修</strong>
                </div>
                <div className="pc-segment">
                  <button
                    type="button"
                    className={uploadMode === "smart_preview" ? "is-active" : ""}
                    onClick={() => onChangeUploadMode("smart_preview")}
                  >
                    <span>外景省流 (RAW 先传1MB预览)</span>
                  </button>
                  <button
                    type="button"
                    className={uploadMode === "original_raw" ? "is-active" : ""}
                    onClick={() => onChangeUploadMode("original_raw")}
                  >
                    <span>Wi-Fi 直传原始 RAW</span>
                  </button>
                </div>
                <p>
                  {uploadMode === "smart_preview"
                    ? "外景省流：.ARW 先传 1MB 高清预览秒修看效果，最后满血导出时再自动补传 25MB 原始 RAW。"
                    : "Wi-Fi 原片：直接传完整未压缩原片到家里电脑 _mobile_remote/inbox，一步满血精修。"}
                </p>
                <button
                  type="button"
                  className="pc-btn pc-btn-accent"
                  disabled={Boolean(busyText) || !currentPhoto?.localFile}
                  onClick={() => handleUploadClick(false)}
                >
                  <UploadCloud size={16} />
                  <span>
                    {currentPhoto?.localFile
                      ? `上传「${currentPhoto.name}」到家里修`
                      : "请先在手机相册选一张照片"}
                  </span>
                </button>
                {currentPhoto?.isRaw &&
                  currentPhoto.localFile &&
                  currentPhoto.remotePath &&
                  !currentPhoto.uploadedFullRaw && (
                    <button
                      type="button"
                      className="pc-btn pc-btn-secondary pc-btn-sm"
                      disabled={Boolean(busyText)}
                      onClick={() => handleUploadClick(true)}
                    >
                      <span>补传完整原始 RAW（用于 16-bit 满血出片）</span>
                    </button>
                  )}
              </div>

              {/* Workflow B: Browse home workstation folders */}
              <div className="pc-workflow-card">
                <div className="pc-workflow-head">
                  <FolderSearch size={16} />
                  <strong>模式 B：远程打开家里硬盘里的相机原片</strong>
                </div>
                <form className="pc-inline-form" onSubmit={handleInspectFolder}>
                  <input
                    type="text"
                    placeholder="输入家里电脑目录，例如 D:\Photos\2026_Portrait"
                    value={folderPath}
                    onChange={(e) => setFolderPath(e.target.value)}
                  />
                  <button type="submit" className="pc-btn pc-btn-secondary" disabled={Boolean(busyText)}>
                    读取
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
                            {item.is_raw ? "RAW" : item.extension.replace(".", "").toUpperCase()} ·{" "}
                            {(item.size_bytes / (1024 * 1024)).toFixed(1)} MB
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              {/* Workflow C: Camera Hot-Folder Tether Live Push */}
              <div className="pc-workflow-card">
                <div className="pc-workflow-head">
                  <Radio size={16} />
                  <strong>模式 C：相机联机热目录实时跟拍 (Tether Live)</strong>
                </div>
                <p>
                  监听电脑上索尼 Imaging Edge / 相机热目录，每按一次快门自动秒推到手机并套上当前预设。
                </p>
                {activeTether ? (
                  <div className="pc-tether-active">
                    <span className="pc-status-online">
                      跟拍中（已收 {activeTether.captured_count} 张）· {activeTether.watch_dir}
                    </span>
                    <button
                      type="button"
                      className="pc-btn pc-btn-secondary pc-btn-sm"
                      disabled={Boolean(busyText)}
                      onClick={handleStopTether}
                    >
                      停止跟拍
                    </button>
                  </div>
                ) : (
                  <form className="pc-inline-form" onSubmit={handleStartTether}>
                    <input
                      type="text"
                      placeholder="电脑相机落盘目录，如 D:\Tether\ZVE10"
                      value={tetherWatchDir}
                      onChange={(e) => setTetherWatchDir(e.target.value)}
                    />
                    <button
                      type="submit"
                      className="pc-btn pc-btn-accent"
                      disabled={Boolean(busyText) || !tetherWatchDir.trim()}
                    >
                      跟拍
                    </button>
                  </form>
                )}
              </div>
            </div>
          )}

          {busyText && (
            <div className="pc-feedback pc-feedback-info">
              <Loader2 size={15} className="pc-spin" />
              <span>{busyText}</span>
            </div>
          )}

          {errorText && <div className="pc-feedback pc-feedback-error">{errorText}</div>}
        </div>
      </div>
    </div>
  );
};

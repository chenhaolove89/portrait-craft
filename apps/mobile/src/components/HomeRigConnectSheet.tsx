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
  RefreshCw,
  Server,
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
  const [folderImages, setFolderImages] = useState<RemoteFolderImage[]>([]);
  const [busyText, setBusyText] = useState<string | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);

  if (!open) return null;

  const runPairingConnect = async (rawCode: string) => {
    setErrorText(null);
    setBusyText("正在连接…");
    try {
      await onConnectPairingCode(rawCode.trim(), customRelayUrl.trim() || undefined);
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
    setBusyText("正在连接…");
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
    setBusyText("正在连接…");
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
    setBusyText("刷新中…");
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
    setBusyText("正在上传…");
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
          {connection.connected && connection.nodeInfo ? (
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
                    {connection.transportMode === "p2p_hole_punch" && (
                      <button
                        type="button"
                        className="pc-link-refresh"
                        disabled={Boolean(busyText)}
                        onClick={handleRefreshRoute}
                      >
                        <RefreshCw size={12} />
                        <span>刷新</span>
                      </button>
                    )}
                    <button type="button" className="pc-link-danger" onClick={onDisconnect}>
                      断开
                    </button>
                  </div>
                </div>

                <div className="pc-node-meta">
                  <span>{connection.nodeInfo.gpu_name}</span>
                  <span>延迟 {connection.latencyMs ?? "-"} ms</span>
                </div>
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
                    <span>原片</span>
                  </button>
                </div>
                <button
                  type="button"
                  className="pc-btn pc-btn-primary"
                  disabled={Boolean(busyText) || !currentPhoto?.localFile}
                  onClick={() => handleUploadClick(false)}
                >
                  <span>
                    {currentPhoto?.localFile ? `发送 ${currentPhoto.name}` : "请先导入照片"}
                  </span>
                </button>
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
                  <span>公钥直连</span>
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
                    <span className="pc-form-label">配对码</span>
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
                      placeholder="粘贴配对码"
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
                    {showRelayConfig ? "隐藏中继地址" : "自定义中继 (可选)"}
                  </button>

                  {showRelayConfig && (
                    <label className="pc-field">
                      <input
                        type="url"
                        placeholder="https://relay.example.com"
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
                    <span>连接</span>
                  </button>
                </form>
              )}

              {connectMode === "p2p_manual" && (
                <form className="pc-form" onSubmit={handleManualP2pSubmit}>
                  <label className="pc-field">
                    <span>节点公钥</span>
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

          {errorText && <div className="pc-feedback pc-feedback-error">{errorText}</div>}
        </div>
      </div>
    </div>
  );
};

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  Globe,
  KeyRound,
  Loader2,
  Power,
  RefreshCw,
  ShieldCheck,
  Smartphone,
  X,
  Zap,
} from "lucide-react";
import {
  fetchMobileP2pStatus,
  formatDesktopEndpointFingerprint,
  isDesktopP2pSupported,
  rotateMobileP2pToken,
  startMobileP2pHost,
  stopMobileP2pHost,
  type DesktopP2pHostStatus,
} from "../services/mobileP2pHost";

export interface MobileP2pDialogLoaders {
  isSupported?: () => boolean;
  fetchStatus?: typeof fetchMobileP2pStatus;
  startHost?: typeof startMobileP2pHost;
  stopHost?: typeof stopMobileP2pHost;
  rotateToken?: typeof rotateMobileP2pToken;
}

export interface MobileP2pDialogProps {
  open: boolean;
  onClose: () => void;
  initialStatus?: DesktopP2pHostStatus | null;
  onStatusChange?: (status: DesktopP2pHostStatus) => void;
  onNotice?: (message: string) => void;
  loaders?: MobileP2pDialogLoaders;
}

export function MobileP2pDialog({
  open,
  onClose,
  initialStatus = null,
  onStatusChange,
  onNotice,
  loaders,
}: MobileP2pDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [status, setStatus] = useState<DesktopP2pHostStatus | null>(initialStatus);
  const [customRelayUrl, setCustomRelayUrl] = useState(initialStatus?.customRelayUrl ?? "");
  const [showRelayConfig, setShowRelayConfig] = useState(Boolean(initialStatus?.customRelayUrl));
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<"code" | "id" | null>(null);

  const checkSupported = loaders?.isSupported ?? isDesktopP2pSupported;
  const doFetchStatus = loaders?.fetchStatus ?? fetchMobileP2pStatus;
  const doStartHost = loaders?.startHost ?? startMobileP2pHost;
  const doStopHost = loaders?.stopHost ?? stopMobileP2pHost;
  const doRotateToken = loaders?.rotateToken ?? rotateMobileP2pToken;

  const supported = checkSupported();

  const applyStatus = useCallback(
    (next: DesktopP2pHostStatus) => {
      setStatus(next);
      onStatusChange?.(next);
    },
    [onStatusChange],
  );

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (open && !node.open) {
      node.showModal?.();
    } else if (!open && node.open) {
      node.close?.();
    }
  }, [open]);

  useEffect(() => {
    if (!open || !supported) return;
    let cancelled = false;
    setErrorText(null);
    void doFetchStatus()
      .then((next) => {
        if (cancelled) return;
        applyStatus(next);
        setCustomRelayUrl(next.customRelayUrl ?? "");
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorText(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [open, supported, doFetchStatus, applyStatus]);

  // Poll live request/stream metrics every 3s while the dialog is open and host is running.
  useEffect(() => {
    if (!open || !supported || !status?.running) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void doFetchStatus()
        .then((next) => {
          if (!cancelled) applyStatus(next);
        })
        .catch(() => {});
    }, 3000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, supported, status?.running, doFetchStatus, applyStatus]);

  const handleStart = async (overrideAutoStart?: boolean) => {
    setErrorText(null);
    setBusyLabel("正在建立 QUIC P2P 打洞监听并生成配对二维码…");
    try {
      const next = await doStartHost({
        customRelayUrl: customRelayUrl.trim(),
        autoStart: overrideAutoStart ?? status?.autoStart ?? false,
      });
      applyStatus(next);
      onNotice?.("手机异地 P2P 互联已开启，使用 Portrait Craft Mobile 扫码即可连接本机显卡。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyLabel(null);
    }
  };

  const handleStop = async () => {
    setErrorText(null);
    setBusyLabel("正在停止手机异地互联…");
    try {
      const next = await doStopHost(false);
      applyStatus(next);
      onNotice?.("已停止手机异地 P2P 互联。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyLabel(null);
    }
  };

  const handleRotate = async () => {
    setErrorText(null);
    setBusyLabel("正在轮换高强度配对密钥并刷新二维码…");
    try {
      const next = await doRotateToken();
      applyStatus(next);
      onNotice?.("配对密钥已重置，旧设备配对码已立即失效。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyLabel(null);
    }
  };

  const handleToggleAutoStart = async (checked: boolean) => {
    if (!status) return;
    if (status.running) {
      await handleStart(checked);
      return;
    }
    setStatus({ ...status, autoStart: checked });
    if (checked) {
      await handleStart(true);
    }
  };

  const handleCopy = async (text: string, which: "code" | "id") => {
    try {
      await navigator.clipboard?.writeText(text);
      setCopiedKey(which);
      window.setTimeout(() => setCopiedKey((cur) => (cur === which ? null : cur)), 1800);
      onNotice?.(which === "code" ? "已复制 PCM2 异地打洞配对码" : "已复制电脑节点公钥");
    } catch {
      setErrorText("复制失败，请手动选中文本框复制。");
    }
  };

  if (!open) return null;

  return (
    <dialog
      ref={dialogRef}
      className="mobile-p2p-dialog pc-glass-dialog"
      aria-labelledby="mobile-p2p-title"
      {...({ closedby: "any" } as Record<string, unknown>)}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <div className="mobile-p2p-shell">
        <header className="shortcuts-header">
          <div className="shortcuts-title-wrap">
            <Smartphone size={18} className="accent-icon" aria-hidden="true" />
            <h1 id="mobile-p2p-title">手机异地互联 (QUIC P2P 打洞)</h1>
            <span className={`mobile-p2p-pill ${status?.running ? "is-online" : "is-idle"}`}>
              {status?.running ? "在线监听中" : "未开启"}
            </span>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            aria-label="关闭手机互联弹窗"
            autoFocus
            onClick={onClose}
          >
            <X size={15} aria-hidden="true" />
          </button>
        </header>

        {!supported ? (
          <div className="mobile-p2p-empty">
            <Globe size={22} aria-hidden="true" />
            <p>
              当前处于普通浏览器预览模式。原生 QUIC UDP NAT 打洞宿主内置在 Portrait Craft
              桌面客户端中，请通过桌面客户端打开此面板。
            </p>
          </div>
        ) : status?.running ? (
          <div className="mobile-p2p-active-grid">
            <div className="mobile-p2p-qr-card">
              {status.qrSvgDataUrl ? (
                <img
                  src={status.qrSvgDataUrl}
                  alt="Portrait Craft Mobile P2P 配对二维码"
                  className="mobile-p2p-qr-img"
                />
              ) : (
                <div className="mobile-p2p-qr-placeholder">二维码生成中…</div>
              )}
              <span className="mobile-p2p-qr-caption">
                打开手机 App → 家庭算力 → 摄像头扫码即连
              </span>
            </div>

            <div className="mobile-p2p-detail">
              <div className="mobile-p2p-code-box">
                <label htmlFor="desktop-pcm2-code">PCM2 异地打洞配对码（含加密密钥）</label>
                <textarea
                  id="desktop-pcm2-code"
                  rows={3}
                  readOnly
                  value={status.pairingCode ?? ""}
                />
                <div className="mobile-p2p-code-actions">
                  <button
                    type="button"
                    className="btn btn-glass-accent btn-xs"
                    disabled={!status.pairingCode}
                    onClick={() => status.pairingCode && void handleCopy(status.pairingCode, "code")}
                  >
                    {copiedKey === "code" ? <Check size={13} /> : <Copy size={13} />}
                    <span>{copiedKey === "code" ? "已复制配对码" : "复制配对码"}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={Boolean(busyLabel) || status.usingEnvToken}
                    title={
                      status.usingEnvToken
                        ? "当前密钥由环境变量 PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN 接管"
                        : "立即生成新密钥，吊销旧手机的配对权限"
                    }
                    onClick={() => void handleRotate()}
                  >
                    <KeyRound size={13} />
                    <span>重置配对密钥</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void handleStop()}
                  >
                    <Power size={13} />
                    <span>停止互联</span>
                  </button>
                </div>
              </div>

              <dl className="mobile-p2p-meta">
                <div>
                  <dt>本机固定节点公钥</dt>
                  <dd>
                    <span className="tnum">{formatDesktopEndpointFingerprint(status.endpointId)}</span>
                    <button
                      type="button"
                      className="mobile-p2p-inline-copy"
                      onClick={() => void handleCopy(status.endpointId, "id")}
                    >
                      {copiedKey === "id" ? "已复制" : "复制完整公钥"}
                    </button>
                  </dd>
                </div>
                <div>
                  <dt>协助打洞中继</dt>
                  <dd className="tnum">{status.relayUrl || "默认全球加密打洞节点"}</dd>
                </div>
                <div>
                  <dt>本机后端转发</dt>
                  <dd className="tnum">
                    {status.backendAddr}（{status.backendReachable ? "后端在线" : "等待后端启动"} · 零公网暴露）
                  </dd>
                </div>
                <div>
                  <dt>实时连接统计</dt>
                  <dd className="tnum">
                    已响应手机请求 {status.authenticatedRequests} 次 · 活跃流 {status.activeStreams}
                    {status.rejectedAttempts > 0 ? ` · 已拦截未授权 ${status.rejectedAttempts} 次` : ""}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        ) : (
          <div className="mobile-p2p-idle-box">
            <div className="mobile-p2p-feature-row">
              <Zap size={16} className="accent-icon" aria-hidden="true" />
              <div>
                <strong>户外 5G 直连家里显卡，无需公网 IP 与路由器设置</strong>
                <p>
                  本机后端依然只绑 <code>{status?.backendAddr ?? "127.0.0.1:8765"}</code>
                  ，每条 QUIC 流强制验证 256-bit 配对密钥。优先 UDP 打洞直连，严苛网络自动切加密中继保底。
                </p>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-glass-accent"
              disabled={Boolean(busyLabel)}
              onClick={() => void handleStart()}
            >
              {busyLabel ? <Loader2 size={15} className="spin" /> : <ShieldCheck size={15} />}
              <span>一键开启手机异地互联并生成二维码</span>
            </button>
          </div>
        )}

        {supported && (
          <div className="mobile-p2p-prefs">
            <label className="mobile-p2p-checkbox">
              <input
                type="checkbox"
                checked={Boolean(status?.autoStart)}
                disabled={Boolean(busyLabel)}
                onChange={(e) => void handleToggleAutoStart(e.target.checked)}
              />
              <span>随桌面版启动自动开启手机异地互联（开机即连）</span>
            </label>

            <button
              type="button"
              className="mobile-p2p-relay-toggle"
              onClick={() => setShowRelayConfig((v) => !v)}
            >
              {showRelayConfig ? "收起自定义私有中继" : "高级：自定义私有中继 (iroh-relay URL，可选)"}
            </button>

            {showRelayConfig && (
              <div className="mobile-p2p-relay-row">
                <input
                  type="url"
                  placeholder="https://relay.yourdomain.com（留空使用内置免费加密协助中继）"
                  value={customRelayUrl}
                  onChange={(e) => setCustomRelayUrl(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={Boolean(busyLabel)}
                  onClick={() => void handleStart()}
                >
                  <RefreshCw size={12} />
                  <span>应用并重启</span>
                </button>
              </div>
            )}
          </div>
        )}

        {busyLabel && (
          <div className="mobile-p2p-feedback is-info">
            <Loader2 size={14} className="spin" />
            <span>{busyLabel}</span>
          </div>
        )}
        {errorText && <div className="mobile-p2p-feedback is-error">{errorText}</div>}
      </div>
    </dialog>
  );
}

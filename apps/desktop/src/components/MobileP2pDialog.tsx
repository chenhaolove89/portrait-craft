import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Globe,
  KeyRound,
  Loader2,
  LogOut,
  Power,
  RefreshCw,
  ShieldCheck,
  Smartphone,
  X,
  Zap,
} from "lucide-react";
import {
  fetchMobileP2pStatus,
  fetchMobileTsnetStatus,
  formatDesktopEndpointFingerprint,
  isDesktopP2pSupported,
  logoutMobileTsnetHost,
  openDesktopExternalUrl,
  rotateMobileP2pToken,
  rotateMobileTsnetToken,
  startMobileP2pHost,
  startMobileTsnetHost,
  stopMobileP2pHost,
  stopMobileTsnetHost,
  type DesktopP2pHostStatus,
  type DesktopTsnetHostStatus,
} from "../services/mobileP2pHost";

export interface MobileP2pDialogLoaders {
  isSupported?: () => boolean;
  fetchStatus?: typeof fetchMobileP2pStatus;
  startHost?: typeof startMobileP2pHost;
  stopHost?: typeof stopMobileP2pHost;
  rotateToken?: typeof rotateMobileP2pToken;
  fetchTsnetStatus?: typeof fetchMobileTsnetStatus;
  startTsnetHost?: typeof startMobileTsnetHost;
  stopTsnetHost?: typeof stopMobileTsnetHost;
  logoutTsnetHost?: typeof logoutMobileTsnetHost;
  rotateTsnetToken?: typeof rotateMobileTsnetToken;
  openExternalUrl?: typeof openDesktopExternalUrl;
}

export interface MobileP2pDialogProps {
  open: boolean;
  onClose: () => void;
  initialStatus?: DesktopP2pHostStatus | null;
  initialTsnetStatus?: DesktopTsnetHostStatus | null;
  onStatusChange?: (status: DesktopP2pHostStatus) => void;
  onAnyOnlineChange?: (online: boolean) => void;
  onNotice?: (message: string) => void;
  loaders?: MobileP2pDialogLoaders;
}

export function MobileP2pDialog({
  open,
  onClose,
  initialStatus = null,
  initialTsnetStatus = null,
  onStatusChange,
  onAnyOnlineChange,
  onNotice,
  loaders,
}: MobileP2pDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const backdropPointerDownRef = useRef(false);
  const [irohStatus, setIrohStatus] = useState<DesktopP2pHostStatus | null>(initialStatus);
  const [tsnetStatus, setTsnetStatus] = useState<DesktopTsnetHostStatus | null>(initialTsnetStatus);
  const irohStatusRef = useRef<DesktopP2pHostStatus | null>(initialStatus);
  const tsnetStatusRef = useRef<DesktopTsnetHostStatus | null>(initialTsnetStatus);
  irohStatusRef.current = irohStatus;
  tsnetStatusRef.current = tsnetStatus;

  // Tailscale (embedded tsnet / custom Headscale) controls
  const [tsControlUrl, setTsControlUrl] = useState(initialTsnetStatus?.controlUrl ?? "");
  const [tsAuthKey, setTsAuthKey] = useState("");
  const [tsHostname, setTsHostname] = useState(initialTsnetStatus?.hostname ?? "");
  const [showHeadscaleConfig, setShowHeadscaleConfig] = useState(
    Boolean(initialTsnetStatus?.controlUrl),
  );

  // Backup iroh controls (collapsed by default unless iroh is already active)
  const [showIrohBackup, setShowIrohBackup] = useState(
    Boolean(initialStatus?.running && !initialTsnetStatus?.running),
  );
  const [customRelayUrl, setCustomRelayUrl] = useState(initialStatus?.customRelayUrl ?? "");
  const [showRelayConfig, setShowRelayConfig] = useState(Boolean(initialStatus?.customRelayUrl));

  const tsControlUrlDirtyRef = useRef(false);
  const tsHostnameDirtyRef = useRef(false);
  const customRelayUrlDirtyRef = useRef(false);
  const statusSeqRef = useRef(0);
  const busyRef = useRef(false);
  const openRef = useRef(open);
  openRef.current = open;

  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  busyRef.current = Boolean(busyLabel);
  const [hydrating, setHydrating] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [inlineNotice, setInlineNotice] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<"pcm3" | "pcm2" | "id" | "auth" | null>(null);
  const noticeTimerRef = useRef<number | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  const checkSupported = loaders?.isSupported ?? isDesktopP2pSupported;
  const doFetchIrohStatus = loaders?.fetchStatus ?? fetchMobileP2pStatus;
  const doStartIrohHost = loaders?.startHost ?? startMobileP2pHost;
  const doStopIrohHost = loaders?.stopHost ?? stopMobileP2pHost;
  const doRotateIrohToken = loaders?.rotateToken ?? rotateMobileP2pToken;

  const doFetchTsnetStatus = loaders?.fetchTsnetStatus ?? fetchMobileTsnetStatus;
  const doStartTsnetHost = loaders?.startTsnetHost ?? startMobileTsnetHost;
  const doStopTsnetHost = loaders?.stopTsnetHost ?? stopMobileTsnetHost;
  const doLogoutTsnetHost = loaders?.logoutTsnetHost ?? logoutMobileTsnetHost;
  const doRotateTsnetToken = loaders?.rotateTsnetToken ?? rotateMobileTsnetToken;
  const doOpenExternal = loaders?.openExternalUrl ?? openDesktopExternalUrl;

  const supported = checkSupported();

  const emitNotice = useCallback(
    (text: string) => {
      setInlineNotice(text);
      if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
      noticeTimerRef.current = window.setTimeout(() => {
        noticeTimerRef.current = null;
        setInlineNotice(null);
      }, 4500);
      onNotice?.(text);
    },
    [onNotice],
  );

  useEffect(() => {
    return () => {
      if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const notifyOnline = useCallback(
    (nextTsnet: DesktopTsnetHostStatus | null, nextIroh: DesktopP2pHostStatus | null) => {
      const online = Boolean(
        (nextTsnet?.running && nextTsnet?.backendState === "Running") ||
          nextTsnet?.systemTailscale?.running ||
          nextIroh?.running,
      );
      onAnyOnlineChange?.(online);
    },
    [onAnyOnlineChange],
  );

  const applyIrohStatus = useCallback(
    (next: DesktopP2pHostStatus) => {
      irohStatusRef.current = next;
      setIrohStatus(next);
      onStatusChange?.(next);
      notifyOnline(tsnetStatusRef.current, next);
    },
    [onStatusChange, notifyOnline],
  );

  const applyTsnetStatus = useCallback(
    (next: DesktopTsnetHostStatus) => {
      tsnetStatusRef.current = next;
      setTsnetStatus(next);
      notifyOnline(next, irohStatusRef.current);
    },
    [notifyOnline],
  );

  const refreshAll = useCallback(async () => {
    if (busyRef.current) return;
    const seq = ++statusSeqRef.current;
    const needsInitialHydration = !tsnetStatusRef.current || !irohStatusRef.current;
    if (needsInitialHydration) setHydrating(true);
    try {
      const [tsRes, irohRes] = await Promise.allSettled([
        doFetchTsnetStatus(),
        doFetchIrohStatus(),
      ]);
      if (!openRef.current || statusSeqRef.current !== seq || busyRef.current) return;
      let nextTs = tsnetStatusRef.current;
      let nextIroh = irohStatusRef.current;
      let anyFulfilled = false;
      if (tsRes.status === "fulfilled") {
        anyFulfilled = true;
        nextTs = tsRes.value;
        tsnetStatusRef.current = nextTs;
        setTsnetStatus(nextTs);
        if (!tsControlUrlDirtyRef.current && nextTs.controlUrl !== undefined) {
          setTsControlUrl(nextTs.controlUrl ?? "");
        }
        if (!tsHostnameDirtyRef.current && nextTs.hostname) {
          setTsHostname(nextTs.hostname);
        }
      }
      if (irohRes.status === "fulfilled") {
        anyFulfilled = true;
        nextIroh = irohRes.value;
        irohStatusRef.current = nextIroh;
        setIrohStatus(nextIroh);
        onStatusChange?.(nextIroh);
        if (!customRelayUrlDirtyRef.current && nextIroh.customRelayUrl !== undefined) {
          setCustomRelayUrl(nextIroh.customRelayUrl ?? "");
        }
      }
      if (anyFulfilled) {
        setErrorText(null);
        notifyOnline(nextTs, nextIroh);
      } else if (tsRes.status === "rejected" && irohRes.status === "rejected") {
        const err = tsRes.reason ?? irohRes.reason;
        setErrorText(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (statusSeqRef.current === seq) {
        setHydrating(false);
      }
    }
  }, [
    doFetchTsnetStatus,
    doFetchIrohStatus,
    onStatusChange,
    notifyOnline,
  ]);

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (open && !node.open) {
      try {
        node.showModal?.();
      } catch {
        node.setAttribute("open", "true");
      }
    } else if (!open && node.open) {
      node.close?.();
    }
  }, [open]);

  useEffect(() => {
    setTsAuthKey("");
    if (!open) {
      setHydrating(false);
      return;
    }
    if (!supported) return;
    let cancelled = false;
    tsControlUrlDirtyRef.current = false;
    tsHostnameDirtyRef.current = false;
    customRelayUrlDirtyRef.current = false;
    setTsControlUrl(tsnetStatusRef.current?.controlUrl ?? "");
    setTsHostname(tsnetStatusRef.current?.hostname ?? "");
    setCustomRelayUrl(irohStatusRef.current?.customRelayUrl ?? "");
    setErrorText(null);
    setInlineNotice(null);
    void refreshAll().catch((err) => {
      if (!cancelled) setErrorText(err instanceof Error ? err.message : String(err));
    });
    return () => {
      cancelled = true;
    };
  }, [open, supported, refreshAll]);

  // Poll live status every 2.5s after each check settles while waiting for Tailscale OAuth or while active.
  useEffect(() => {
    const shouldPoll = Boolean(
      open && supported && (tsnetStatus?.running || tsnetStatus?.needsLogin || irohStatus?.running),
    );
    if (!shouldPoll) return;
    let cancelled = false;
    let timer: number | null = null;
    const schedule = () => {
      if (cancelled) return;
      timer = window.setTimeout(async () => {
        if (cancelled) return;
        if (!busyRef.current) {
          try {
            await refreshAll();
          } catch {
            // Keep polling loop alive across transient errors.
          }
        }
        schedule();
      }, 2500);
    };
    schedule();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [open, supported, tsnetStatus?.running, tsnetStatus?.needsLogin, irohStatus?.running, refreshAll]);

  const handleStartTsnet = async (opts?: { overrideAutoStart?: boolean; includeAuthKey?: boolean }) => {
    const currentTsnet = tsnetStatusRef.current;
    if (busyRef.current || !currentTsnet) return;
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在启动内嵌 Tailscale (tsnet) 联机节点…");
    try {
      const includeAuthKey = opts?.includeAuthKey !== false;
      const next = await doStartTsnetHost({
        hostname: tsHostname.trim() || undefined,
        controlUrl: tsControlUrl.trim(),
        authKey: includeAuthKey ? tsAuthKey.trim() || undefined : undefined,
        autoStart: opts?.overrideAutoStart ?? currentTsnet.autoStart,
      });
      statusSeqRef.current += 1;
      tsControlUrlDirtyRef.current = false;
      tsHostnameDirtyRef.current = false;
      applyTsnetStatus(next);
      if (includeAuthKey) {
        setTsAuthKey("");
      }
      if (next.needsLogin && next.authUrl) {
        emitNotice("内嵌 Tailscale 已就绪，请点击「前往浏览器授权登录」完成账号绑定。");
      } else if (next.backendState === "Running") {
        emitNotice("内嵌 Tailscale 联机已在线，手机扫码 PCM3 二维码即可全网直连。");
      } else if (next.running) {
        emitNotice("内嵌 Tailscale 节点已启动，正在连接控制平面，请稍候…");
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleStopTsnet = async () => {
    if (busyRef.current) return;
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在停止内嵌 Tailscale 节点…");
    try {
      const next = await doStopTsnetHost(false);
      statusSeqRef.current += 1;
      applyTsnetStatus(next);
      emitNotice("已停止内嵌 Tailscale 联机节点。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleLogoutTsnet = async () => {
    if (busyRef.current) return;
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在退出 Tailscale 账号并清理节点凭证…");
    try {
      const next = await doLogoutTsnetHost();
      statusSeqRef.current += 1;
      applyTsnetStatus(next);
      emitNotice("已退出内嵌 Tailscale 账号，可重新绑定 Tailscale 或 Headscale。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleRotateSharedToken = async () => {
    if (busyRef.current) return;
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在轮换全局共享密钥并刷新 PCM3/PCM2 二维码…");
    try {
      const nextTs = await doRotateTsnetToken();
      statusSeqRef.current += 1;
      applyTsnetStatus(nextTs);
      const nextIroh = await doFetchIrohStatus().catch(() => null);
      if (nextIroh) applyIrohStatus(nextIroh);
      emitNotice("共享配对密钥已轮换，旧手机配对码已全部吊销失效。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleToggleTsnetAutoStart = async (checked: boolean) => {
    const currentTsnet = tsnetStatusRef.current;
    if (!currentTsnet || busyRef.current) return;
    if (currentTsnet.running) {
      await handleStartTsnet({ overrideAutoStart: checked, includeAuthKey: false });
      return;
    }
    if (checked) {
      await handleStartTsnet({ overrideAutoStart: true, includeAuthKey: false });
      return;
    }
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在保存 Tailscale 自启动设置…");
    try {
      const next = await doStopTsnetHost(true);
      statusSeqRef.current += 1;
      applyTsnetStatus(next);
      if (next.autoStart) {
        setErrorText("未能关闭内嵌 Tailscale 开机自启动，请重试或检查配置文件权限。");
      } else {
        emitNotice("已关闭开机自动上线内嵌 Tailscale。");
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  // Backup iroh handlers
  const handleStartIroh = async (overrideAutoStart?: boolean) => {
    const currentIroh = irohStatusRef.current;
    if (busyRef.current || !currentIroh) return;
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在开启备用 QUIC P2P (iroh) 隧道…");
    try {
      const next = await doStartIrohHost({
        customRelayUrl: customRelayUrl.trim(),
        autoStart: overrideAutoStart ?? currentIroh.autoStart,
      });
      statusSeqRef.current += 1;
      customRelayUrlDirtyRef.current = false;
      applyIrohStatus(next);
      const nextTs = await doFetchTsnetStatus().catch(() => null);
      if (nextTs) applyTsnetStatus(nextTs);
      emitNotice("备用 iroh P2P 隧道已开启，已同步附带进 PCM3 统一二维码。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleStopIroh = async () => {
    if (busyRef.current) return;
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在停止备用 iroh 隧道…");
    try {
      const next = await doStopIrohHost(false);
      statusSeqRef.current += 1;
      applyIrohStatus(next);
      const nextTs = await doFetchTsnetStatus().catch(() => null);
      if (nextTs) applyTsnetStatus(nextTs);
      emitNotice("已停止备用 iroh P2P 隧道。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleRotateIrohOnly = async () => {
    if (busyRef.current) return;
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在重置配对密钥并刷新二维码…");
    try {
      const next = await doRotateIrohToken();
      statusSeqRef.current += 1;
      applyIrohStatus(next);
      const nextTs = await doFetchTsnetStatus().catch(() => null);
      if (nextTs) applyTsnetStatus(nextTs);
      emitNotice("配对密钥已重置，旧设备配对码已立即失效。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleToggleIrohAutoStart = async (checked: boolean) => {
    if (!irohStatus || busyRef.current) return;
    if (irohStatus.running) {
      await handleStartIroh(checked);
      return;
    }
    if (checked) {
      await handleStartIroh(true);
      return;
    }
    statusSeqRef.current += 1;
    busyRef.current = true;
    setErrorText(null);
    setBusyLabel("正在保存备用 iroh 自启动设置…");
    try {
      const next = await doStopIrohHost(true);
      statusSeqRef.current += 1;
      applyIrohStatus(next);
      emitNotice("已关闭备用 iroh 通道开机自启动。");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleCopy = async (text: string, which: "pcm3" | "pcm2" | "id" | "auth") => {
    if (!navigator.clipboard?.writeText) {
      setErrorText("当前环境不支持一键复制，请手动选中文本框复制。");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(which);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        setCopiedKey((cur) => (cur === which ? null : cur));
      }, 1800);
      const labels: Record<typeof which, string> = {
        pcm3: "已复制 PCM3 多通道统一配对码",
        pcm2: "已复制 PCM2 备用打洞配对码",
        id: "已复制电脑节点公钥",
        auth: "已复制 Tailscale 登录授权链接",
      };
      emitNotice(labels[which]);
    } catch {
      setErrorText("复制失败，请手动选中文本框复制。");
    }
  };

  if (!open) return null;

  const tsOnline = Boolean(tsnetStatus?.running && tsnetStatus.backendState === "Running");
  const tsStarting = Boolean(tsnetStatus?.running && !tsOnline && !tsnetStatus?.needsLogin);
  const sysTsOnline = Boolean(tsnetStatus?.systemTailscale?.running);
  const irohOnline = Boolean(irohStatus?.running);
  const anyOnline = tsOnline || sysTsOnline || irohOnline;
  const hasUnifiedPairing = Boolean(tsnetStatus?.unifiedPairingCode && (tsOnline || sysTsOnline));
  const onlinePeerCount = tsnetStatus?.peers?.filter((p) => p.online).length ?? 0;

  const isPointerOutside = (event: React.PointerEvent<HTMLDialogElement>): boolean => {
    const node = dialogRef.current;
    if (!node) return false;
    const rect = node.getBoundingClientRect();
    return (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    );
  };

  return (
    <dialog
      ref={dialogRef}
      className="mobile-p2p-dialog pc-glass-dialog"
      aria-labelledby="mobile-p2p-title"
      {...({ closedby: "any" } as Record<string, unknown>)}
      onKeyDown={(event) => event.stopPropagation()}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClose={(event) => {
        if (event.currentTarget.open) return;
        if (open) onClose();
      }}
      onPointerDown={(event) => {
        backdropPointerDownRef.current = isPointerOutside(event);
      }}
      onPointerUp={(event) => {
        if (backdropPointerDownRef.current && isPointerOutside(event)) {
          onClose();
        }
        backdropPointerDownRef.current = false;
      }}
      onPointerCancel={() => {
        backdropPointerDownRef.current = false;
      }}
    >
      <div className="mobile-p2p-shell">
        <header className="shortcuts-header">
          <div className="shortcuts-title-wrap">
            <Smartphone size={18} className="accent-icon" aria-hidden="true" />
            <h1 id="mobile-p2p-title">手机互联</h1>
            <span className={`mobile-p2p-pill ${anyOnline ? "is-online" : "is-idle"}`}>
              {tsOnline
                ? "已连接"
                : tsnetStatus?.needsLogin
                  ? "等待授权"
                  : tsStarting
                    ? "连接中"
                    : irohOnline
                      ? "备用在线"
                      : sysTsOnline
                        ? "系统在线"
                        : "未开启"}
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
              当前处于普通浏览器预览模式。内嵌 Tailscale (tsnet) 与备用 QUIC P2P 宿主内置在
              Portrait Craft 桌面客户端中，请通过桌面客户端打开此面板。
            </p>
          </div>
        ) : (
          <>
            {/* 主引擎：内嵌 Tailscale (tsnet) + PCM3 统一多通道二维码 */}
            {tsnetStatus?.needsLogin ? (
              <div className="mobile-p2p-idle-box">
                <div className="mobile-p2p-feature-row">
                  <ShieldCheck size={17} className="accent-icon" aria-hidden="true" />
                  <div>
                    <strong>请登录您的 Tailscale 账号完成设备授权（仅首次需要）</strong>
                    <p>
                      无需安装系统 VPN 客户端、不干扰梯子。登录凭证保存在本机应用目录，绑定后同账号手机自动穿透家里宽带。
                    </p>
                  </div>
                </div>
                <div className="mobile-p2p-code-actions">
                  {tsnetStatus.authUrl && (
                    <button
                      type="button"
                      className="btn btn-glass-accent btn-xs"
                      onClick={() =>
                        void doOpenExternal(tsnetStatus.authUrl!).catch((err) => {
                          setErrorText(
                            err instanceof Error
                              ? err.message
                              : "无法打开外部浏览器，请点击右侧「复制授权链接」后手动打开。",
                          );
                        })
                      }
                    >
                      <ExternalLink size={13} />
                      <span>前往浏览器授权登录 Tailscale</span>
                    </button>
                  )}
                  {tsnetStatus.authUrl && (
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      onClick={() => void handleCopy(tsnetStatus.authUrl!, "auth")}
                    >
                      {copiedKey === "auth" ? <Check size={13} /> : <Copy size={13} />}
                      <span>{copiedKey === "auth" ? "已复制登录链接" : "复制授权链接"}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void refreshAll()}
                  >
                    <RefreshCw size={13} />
                    <span>检查登录状态</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void handleStopTsnet()}
                  >
                    <Power size={13} />
                    <span>取消</span>
                  </button>
                </div>
              </div>
            ) : tsStarting && !hasUnifiedPairing && tsnetStatus ? (
              <div className="mobile-p2p-idle-box">
                <div className="mobile-p2p-feature-row">
                  <Loader2 size={17} className="accent-icon spin" aria-hidden="true" />
                  <div>
                    <strong>
                      内嵌 Tailscale 节点正在连接控制平面（状态：{tsnetStatus.backendState || "Starting"}）
                    </strong>
                    <p>
                      正在完成 WireGuard 密钥交换与控制面握手，请稍候片刻；如自建 Headscale 地址不可达，可随时点击「停止 / 取消」后修改配置。
                    </p>
                  </div>
                </div>
                <div className="mobile-p2p-code-actions">
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void refreshAll()}
                  >
                    <RefreshCw size={13} />
                    <span>检查状态</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void handleStopTsnet()}
                  >
                    <Power size={13} />
                    <span>停止 / 取消</span>
                  </button>
                </div>
              </div>
            ) : hasUnifiedPairing && tsnetStatus ? (
              <div className="mobile-p2p-active-grid">
                <div className="mobile-p2p-qr-card">
                  {tsnetStatus.unifiedQrSvgDataUrl ? (
                    <img
                      src={tsnetStatus.unifiedQrSvgDataUrl}
                      alt="Portrait Craft PCM3 多通道统一配对二维码"
                      className="mobile-p2p-qr-img"
                    />
                  ) : (
                    <div className="mobile-p2p-qr-placeholder">二维码生成中…</div>
                  )}
                  <span className="mobile-p2p-qr-caption">
                    PCM3 多通道码 · 同 Wi-Fi 自动局域网直连，户外 5G 自动走 Tailscale
                  </span>
                </div>

                <div className="mobile-p2p-detail">
                  <div className="mobile-p2p-code-box">
                    <label htmlFor="desktop-pcm3-code">
                      PCM3 统一多通道配对码（局域网 + Tailscale{irohOnline ? " + 备用 iroh" : ""}）
                    </label>
                    <textarea
                      id="desktop-pcm3-code"
                      rows={3}
                      readOnly
                      value={tsnetStatus.unifiedPairingCode ?? ""}
                    />
                    <div className="mobile-p2p-code-actions">
                      <button
                        type="button"
                        className="btn btn-glass-accent btn-xs"
                        disabled={!tsnetStatus.unifiedPairingCode}
                        onClick={() =>
                          tsnetStatus.unifiedPairingCode &&
                          void handleCopy(tsnetStatus.unifiedPairingCode, "pcm3")
                        }
                      >
                        {copiedKey === "pcm3" ? <Check size={13} /> : <Copy size={13} />}
                        <span>{copiedKey === "pcm3" ? "已复制" : "复制配对码"}</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={Boolean(busyLabel) || tsnetStatus.usingEnvToken}
                        title={
                          tsnetStatus.usingEnvToken
                            ? "当前密钥由环境变量 PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN 接管"
                            : "立即生成新密钥，同时吊销全部通道旧手机"
                        }
                        onClick={() => void handleRotateSharedToken()}
                      >
                        <KeyRound size={13} />
                        <span>轮换密钥</span>
                      </button>
                      {tsOnline && (
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={Boolean(busyLabel)}
                          onClick={() => void handleLogoutTsnet()}
                        >
                          <LogOut size={13} />
                          <span>退出账号</span>
                        </button>
                      )}
                      {(tsOnline || tsStarting) && (
                        <button
                          type="button"
                          className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                          disabled={Boolean(busyLabel)}
                          onClick={() => void handleStopTsnet()}
                        >
                          <Power size={13} />
                          <span>{tsStarting ? "停止连接" : "停止"}</span>
                        </button>
                      )}
                    </div>
                  </div>

                  <dl className="mobile-p2p-meta">
                    <div>
                      <dt>Tailscale 节点地址</dt>
                      <dd className="tnum">
                        {tsOnline
                          ? `${tsnetStatus.tailscaleIps[0] ?? "-"}${tsnetStatus.dnsName ? ` (${tsnetStatus.dnsName})` : ""}`
                          : `${tsnetStatus.systemTailscale.ips[0] ?? "-"}（复用系统 Tailscale）`}
                      </dd>
                    </div>
                    <div>
                      <dt>控制面服务器</dt>
                      <dd className="tnum">
                        {tsnetStatus.controlUrl || "Tailscale 官方云（支持 443 DERP 兜底）"}
                      </dd>
                    </div>
                    <div>
                      <dt>本机局域网直连</dt>
                      <dd className="tnum">
                        {tsnetStatus.lanUrls[0] || tsnetStatus.backendAddr}（
                        {tsnetStatus.backendReachable ? "后端在线" : "等待后端启动"}）
                      </dd>
                    </div>
                    <div>
                      <dt>安全网关统计</dt>
                      <dd className="tnum">
                        在线对端 {onlinePeerCount} 台 · 已响应 {tsnetStatus.authenticatedRequests} 次
                        · 活跃流 {tsnetStatus.activeStreams}
                        {tsnetStatus.rejectedAttempts > 0
                          ? ` · 已拦截 ${tsnetStatus.rejectedAttempts} 次`
                          : ""}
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
                    <strong>内嵌 Tailscale (WireGuard + 443 DERP) 异地联机，无需装 VPN 客户端</strong>
                    <p>
                      纯用户态内嵌，不占系统 VPN 槽位、不与梯子冲突。优先 UDP 打洞直连，国内对称 NAT 自动走 443 HTTPS DERP 稳传 50MB RAW，并同步强制 48 位独立密钥 + 手机路由白名单。
                    </p>
                  </div>
                </div>
                <div className="mobile-p2p-code-actions">
                  <button
                    type="button"
                    className="btn btn-glass-accent"
                    disabled={Boolean(busyLabel) || !tsnetStatus || tsnetStatus.sidecarAvailable === false}
                    onClick={() => void handleStartTsnet()}
                  >
                    {busyLabel || (hydrating && !tsnetStatus) ? (
                      <Loader2 size={15} className="spin" />
                    ) : (
                      <ShieldCheck size={15} />
                    )}
                    <span>
                      {hydrating && !tsnetStatus
                        ? "正在读取本机联机状态…"
                        : "一键开启内嵌 Tailscale 异地联机"}
                    </span>
                  </button>
                  {!tsnetStatus && !hydrating && (
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={Boolean(busyLabel)}
                      onClick={() => void refreshAll()}
                    >
                      <RefreshCw size={13} />
                      <span>重试读取状态</span>
                    </button>
                  )}
                  {tsnetStatus?.sidecarAvailable === false && (
                    <span className="mobile-p2p-hint-warn">
                      当前开发包未附带 portrait-craft-tsnet 侧车，可展开下方启用备用 iroh 通道。
                    </span>
                  )}
                </div>
              </div>
            )}

            {/* Tailscale 偏好与一等公民自定义 Headscale 配置 */}
            <div className="mobile-p2p-prefs">
              <label className="mobile-p2p-checkbox">
                <input
                  type="checkbox"
                  checked={Boolean(tsnetStatus?.autoStart)}
                  disabled={Boolean(busyLabel) || !tsnetStatus || tsnetStatus.sidecarAvailable === false}
                  onChange={(e) => void handleToggleTsnetAutoStart(e.target.checked)}
                />
                <span>随桌面版启动自动上线内嵌 Tailscale 节点（开机即连）</span>
              </label>

              <button
                type="button"
                className="mobile-p2p-relay-toggle"
                onClick={() => setShowHeadscaleConfig((v) => !v)}
              >
                {showHeadscaleConfig
                  ? "收起自定义 Headscale / Auth Key 配置"
                  : "高级：自定义 Headscale 控制面 URL / PreAuthKey（支持自建国内 DERP）"}
              </button>

              {showHeadscaleConfig && (
                <div className="mobile-p2p-ts-advanced">
                  <div className="mobile-p2p-relay-row">
                    <input
                      type="url"
                      placeholder="控制面 URL（留空使用 Tailscale 官方云；自建填 https://hs.example.com）"
                      value={tsControlUrl}
                      onChange={(e) => {
                        tsControlUrlDirtyRef.current = true;
                        setTsControlUrl(e.target.value);
                      }}
                    />
                  </div>
                  <div className="mobile-p2p-relay-row">
                    <input
                      type="password"
                      placeholder="可选：Tailscale / Headscale Auth Key（免浏览器跳转登录）"
                      value={tsAuthKey}
                      onChange={(e) => setTsAuthKey(e.target.value)}
                    />
                    <input
                      type="text"
                      placeholder="节点名（可选）"
                      value={tsHostname}
                      onChange={(e) => {
                        tsHostnameDirtyRef.current = true;
                        setTsHostname(e.target.value);
                      }}
                      style={{ maxWidth: 150 }}
                    />
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={Boolean(busyLabel) || !tsnetStatus || tsnetStatus.sidecarAvailable === false}
                      onClick={() => void handleStartTsnet()}
                    >
                      <RefreshCw size={12} />
                      <span>应用并重连</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* 折叠区：保留现有 QUIC P2P (iroh · PCM2) 作为备用通道 */}
            <div className="mobile-p2p-backup-section">
              <button
                type="button"
                className="mobile-p2p-backup-toggle"
                onClick={() => setShowIrohBackup((v) => !v)}
              >
                {showIrohBackup ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span>备用通道：QUIC P2P 打洞隧道 (iroh · 兼容旧版 PCM2)</span>
                <span className={`mobile-p2p-pill ${irohOnline ? "is-online" : "is-idle"}`}>
                  {irohOnline ? "在线监听中" : "未开启"}
                </span>
              </button>

              {showIrohBackup && (
                <div className="mobile-p2p-backup-body">
                  {irohStatus?.running ? (
                    <div className="mobile-p2p-active-grid">
                      <div className="mobile-p2p-qr-card">
                        {irohStatus.qrSvgDataUrl ? (
                          <img
                            src={irohStatus.qrSvgDataUrl}
                            alt="Portrait Craft Mobile P2P 配对二维码"
                            className="mobile-p2p-qr-img"
                          />
                        ) : (
                          <div className="mobile-p2p-qr-placeholder">二维码生成中…</div>
                        )}
                        <span className="mobile-p2p-qr-caption">
                          PCM2 备用码 · 兼容旧版 Mobile 客户端
                        </span>
                      </div>

                      <div className="mobile-p2p-detail">
                        <div className="mobile-p2p-code-box">
                          <label htmlFor="desktop-pcm2-code">PCM2 异地打洞配对码（含加密密钥）</label>
                          <textarea
                            id="desktop-pcm2-code"
                            rows={2}
                            readOnly
                            value={irohStatus.pairingCode ?? ""}
                          />
                          <div className="mobile-p2p-code-actions">
                            <button
                              type="button"
                              className="btn btn-glass-accent btn-xs"
                              disabled={!irohStatus.pairingCode}
                              onClick={() =>
                                irohStatus.pairingCode &&
                                void handleCopy(irohStatus.pairingCode, "pcm2")
                              }
                            >
                              {copiedKey === "pcm2" ? <Check size={13} /> : <Copy size={13} />}
                              <span>{copiedKey === "pcm2" ? "已复制配对码" : "复制配对码"}</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-glass btn-xs"
                              disabled={Boolean(busyLabel) || irohStatus.usingEnvToken}
                              onClick={() =>
                                void (
                                  tsnetStatus?.sidecarAvailable !== false &&
                                  (tsOnline || tsnetStatus?.running || sysTsOnline)
                                    ? handleRotateSharedToken()
                                    : handleRotateIrohOnly()
                                )
                              }
                            >
                              <KeyRound size={13} />
                              <span>重置配对密钥</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                              disabled={Boolean(busyLabel)}
                              onClick={() => void handleStopIroh()}
                            >
                              <Power size={13} />
                              <span>停止备用通道</span>
                            </button>
                          </div>
                        </div>

                        <dl className="mobile-p2p-meta">
                          <div>
                            <dt>本机固定节点公钥</dt>
                            <dd>
                              <span className="tnum">
                                {formatDesktopEndpointFingerprint(irohStatus.endpointId)}
                              </span>
                              <button
                                type="button"
                                className="mobile-p2p-inline-copy"
                                onClick={() => void handleCopy(irohStatus.endpointId, "id")}
                              >
                                {copiedKey === "id" ? "已复制" : "复制完整公钥"}
                              </button>
                            </dd>
                          </div>
                          <div>
                            <dt>协助打洞中继</dt>
                            <dd className="tnum">{irohStatus.relayUrl || "默认全球加密打洞节点"}</dd>
                          </div>
                          <div>
                            <dt>本机后端转发</dt>
                            <dd className="tnum">
                              {irohStatus.backendAddr}（
                              {irohStatus.backendReachable ? "后端在线" : "等待后端启动"} · 零公网暴露）
                            </dd>
                          </div>
                          <div>
                            <dt>实时连接统计</dt>
                            <dd className="tnum">
                              已响应手机请求 {irohStatus.authenticatedRequests} 次 · 活跃流{" "}
                              {irohStatus.activeStreams}
                              {irohStatus.rejectedAttempts > 0
                                ? ` · 已拦截未授权 ${irohStatus.rejectedAttempts} 次`
                                : ""}
                            </dd>
                          </div>
                        </dl>
                      </div>
                    </div>
                  ) : (
                    <div className="mobile-p2p-code-actions">
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={Boolean(busyLabel) || !irohStatus}
                        onClick={() => void handleStartIroh()}
                      >
                        <ShieldCheck size={13} />
                        <span>
                          {hydrating && !irohStatus
                            ? "正在读取备用通道状态…"
                            : "开启备用 iroh P2P 通道"}
                        </span>
                      </button>
                    </div>
                  )}

                  <div className="mobile-p2p-prefs">
                    <label className="mobile-p2p-checkbox">
                      <input
                        type="checkbox"
                        checked={Boolean(irohStatus?.autoStart)}
                        disabled={Boolean(busyLabel) || !irohStatus}
                        onChange={(e) => void handleToggleIrohAutoStart(e.target.checked)}
                      />
                      <span>随桌面版启动自动开启备用 iroh 通道</span>
                    </label>
                    <button
                      type="button"
                      className="mobile-p2p-relay-toggle"
                      onClick={() => setShowRelayConfig((v) => !v)}
                    >
                      {showRelayConfig
                        ? "收起自定义 iroh 中继"
                        : "高级：自定义私有 iroh 中继 (iroh-relay URL，可选)"}
                    </button>
                    {showRelayConfig && (
                      <div className="mobile-p2p-relay-row">
                        <input
                          type="url"
                          placeholder="https://relay.yourdomain.com（留空使用内置默认中继）"
                          value={customRelayUrl}
                          onChange={(e) => {
                            customRelayUrlDirtyRef.current = true;
                            setCustomRelayUrl(e.target.value);
                          }}
                        />
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={Boolean(busyLabel) || !irohStatus}
                          onClick={() => void handleStartIroh()}
                        >
                          <RefreshCw size={12} />
                          <span>应用并重启</span>
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </>
        )}

        {busyLabel && (
          <div className="mobile-p2p-feedback is-info" role="status">
            <Loader2 size={14} className="spin" />
            <span>{busyLabel}</span>
          </div>
        )}
        {inlineNotice && !busyLabel && (
          <div className="mobile-p2p-feedback is-ok" role="status" aria-live="polite">
            <Check size={14} aria-hidden="true" />
            <span>{inlineNotice}</span>
          </div>
        )}
        {(errorText || tsnetStatus?.lastError) && (
          <div className="mobile-p2p-feedback is-error" role="alert">
            {errorText || tsnetStatus?.lastError}
          </div>
        )}
      </div>
    </dialog>
  );
}

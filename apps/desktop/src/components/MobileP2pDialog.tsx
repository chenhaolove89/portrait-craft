import { tr } from "../i18n";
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
    setBusyLabel(tr("mobileP2pDialog.startingEmbeddedTailscaleTsnet"));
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
        emitNotice(tr("mobileP2pDialog.tailscaleReadySignInThroughYour"));
      } else if (next.backendState === "Running") {
        emitNotice(tr("mobileP2pDialog.tailscaleOnlineScanThePcm3Code"));
      } else if (next.running) {
        emitNotice(tr("mobileP2pDialog.tailscaleStartedConnectingToControlServer"));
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
    setBusyLabel(tr("mobileP2pDialog.stoppingTailscale"));
    try {
      const next = await doStopTsnetHost(false);
      statusSeqRef.current += 1;
      applyTsnetStatus(next);
      emitNotice(tr("mobileP2pDialog.tailscaleStopped"));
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
    setBusyLabel(tr("mobileP2pDialog.signingOutAndClearingNodeCredentials"));
    try {
      const next = await doLogoutTsnetHost();
      statusSeqRef.current += 1;
      applyTsnetStatus(next);
      emitNotice(tr("mobileP2pDialog.signedOutYouCanLinkTailscale"));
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
    setBusyLabel(tr("mobileP2pDialog.rotatingSharedKeyAndRefreshingPcm3"));
    try {
      const nextTs = await doRotateTsnetToken();
      statusSeqRef.current += 1;
      applyTsnetStatus(nextTs);
      const nextIroh = await doFetchIrohStatus().catch(() => null);
      if (nextIroh) applyIrohStatus(nextIroh);
      emitNotice(tr("mobileP2pDialog.keyChangedAllPreviousPairingCodes"));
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
    setBusyLabel(tr("mobileP2pDialog.savingTailscaleStartupSettings"));
    try {
      const next = await doStopTsnetHost(true);
      statusSeqRef.current += 1;
      applyTsnetStatus(next);
      if (next.autoStart) {
        setErrorText(tr("mobileP2pDialog.couldNotDisableAutostartRetryOr"));
      } else {
        emitNotice(tr("mobileP2pDialog.tailscaleAutostartOff"));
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
    setBusyLabel(tr("mobileP2pDialog.startingBackupQuicP2pTunnelIroh"));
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
      emitNotice(tr("mobileP2pDialog.backupIrohTunnelIncludedInThe"));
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
    setBusyLabel(tr("mobileP2pDialog.stoppingIroh"));
    try {
      const next = await doStopIrohHost(false);
      statusSeqRef.current += 1;
      applyIrohStatus(next);
      const nextTs = await doFetchTsnetStatus().catch(() => null);
      if (nextTs) applyTsnetStatus(nextTs);
      emitNotice(tr("mobileP2pDialog.backupIrohTunnelStopped"));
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
    setBusyLabel(tr("mobileP2pDialog.resettingKeyAndRefreshingCode"));
    try {
      const next = await doRotateIrohToken();
      statusSeqRef.current += 1;
      applyIrohStatus(next);
      const nextTs = await doFetchTsnetStatus().catch(() => null);
      if (nextTs) applyTsnetStatus(nextTs);
      emitNotice(tr("mobileP2pDialog.keyResetPreviousDeviceCodesRevoked"));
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
    setBusyLabel(tr("mobileP2pDialog.savingIrohStartupSettings"));
    try {
      const next = await doStopIrohHost(true);
      statusSeqRef.current += 1;
      applyIrohStatus(next);
      emitNotice(tr("mobileP2pDialog.backupIrohAutostartOff"));
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
      setBusyLabel(null);
    }
  };

  const handleCopy = async (text: string, which: "pcm3" | "pcm2" | "id" | "auth") => {
    if (!navigator.clipboard?.writeText) {
      setErrorText(tr("mobileP2pDialog.automaticCopyingUnavailableSelectAndCopy"));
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
        pcm3: tr("mobileP2pDialog.pcm3MultiChannelCodeCopied"),
        pcm2: tr("mobileP2pDialog.pcm2BackupCodeCopied"),
        id: tr("mobileP2pDialog.desktopPublicKeyCopied"),
        auth: tr("mobileP2pDialog.tailscaleSignInLinkCopied"),
      };
      emitNotice(labels[which]);
    } catch {
      setErrorText(tr("mobileP2pDialog.copyFailedSelectAndCopyThe"));
    }
  };

  if (!open) return null;

  const tsOnline = Boolean(tsnetStatus?.running && tsnetStatus.backendState === "Running");
  const tsStarting = Boolean(tsnetStatus?.running && !tsOnline && !tsnetStatus?.needsLogin);
  const irohOnline = Boolean(irohStatus?.running);
  const anyOnline = tsOnline || irohOnline;
  const hasUnifiedPairing = Boolean(tsnetStatus?.unifiedPairingCode && tsOnline);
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
            <h1 id="mobile-p2p-title">{tr("appSettingsDialog.mobileLink")}</h1>
            <span className={`mobile-p2p-pill ${anyOnline ? "is-online" : "is-idle"}`}>
              {tsOnline
                ? tr("appSettingsDialog.connected")
                : tsnetStatus?.needsLogin
                  ? tr("mobileP2pDialog.awaitingApproval")
                  : tsStarting
                    ? tr("mobileP2pDialog.connecting")
                    : irohOnline
                      ? tr("mobileP2pDialog.backupOnline")
                      : tr("appSettingsDialog.off")}
            </span>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            aria-label={tr("mobileP2pDialog.closeMobileLink")}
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
              {tr("mobileP2pDialog.browserPreviewOpenThisPanelIn")}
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
                    <strong>{tr("mobileP2pDialog.signInToTailscaleToAuthorize")}</strong>
                    <p>
                      {tr("mobileP2pDialog.noSystemVpnRequiredCredentialsStay")}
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
                              : tr("mobileP2pDialog.browserUnavailableCopyTheLinkAnd"),
                          );
                        })
                      }
                    >
                      <ExternalLink size={13} />
                      <span>{tr("mobileP2pDialog.signInToTailscaleInBrowser")}</span>
                    </button>
                  )}
                  {tsnetStatus.authUrl && (
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      onClick={() => void handleCopy(tsnetStatus.authUrl!, "auth")}
                    >
                      {copiedKey === "auth" ? <Check size={13} /> : <Copy size={13} />}
                      <span>{copiedKey === "auth" ? tr("mobileP2pDialog.signInLinkCopied") : tr("mobileP2pDialog.copyAuthorizationLink")}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void refreshAll()}
                  >
                    <RefreshCw size={13} />
                    <span>{tr("mobileP2pDialog.checkSignIn")}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void handleStopTsnet()}
                  >
                    <Power size={13} />
                    <span>{tr("aiModelCenterDialog.cancel")}</span>
                  </button>
                </div>
              </div>
            ) : tsStarting && !hasUnifiedPairing && tsnetStatus ? (
              <div className="mobile-p2p-idle-box">
                <div className="mobile-p2p-feature-row">
                  <Loader2 size={17} className="accent-icon spin" aria-hidden="true" />
                  <div>
                    <strong>
                      {tr("mobileP2pDialog.connectingToTailscaleControlServer")}{tsnetStatus.backendState || tr("mobileP2pDialog.starting")}）
                    </strong>
                    <p>
                      {tr("mobileP2pDialog.completingWireguardKeyExchangeAndHandshake")}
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
                    <span>{tr("mobileP2pDialog.checkStatus")}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                    disabled={Boolean(busyLabel)}
                    onClick={() => void handleStopTsnet()}
                  >
                    <Power size={13} />
                    <span>{tr("mobileP2pDialog.stopCancel")}</span>
                  </button>
                </div>
              </div>
            ) : hasUnifiedPairing && tsnetStatus ? (
              <div className="mobile-p2p-active-grid">
                <div className="mobile-p2p-qr-card">
                  {tsnetStatus.unifiedQrSvgDataUrl ? (
                    <img
                      src={tsnetStatus.unifiedQrSvgDataUrl}
                      alt={tr("mobileP2pDialog.portraitCraftPcm3PairingQrCode")}
                      className="mobile-p2p-qr-img"
                    />
                  ) : (
                    <div className="mobile-p2p-qr-placeholder">{tr("mobileP2pDialog.creatingQrCode")}</div>
                  )}
                  <span className="mobile-p2p-qr-caption">
                    {tr("mobileP2pDialog.pcm3DirectOnSharedWiFi")}
                  </span>
                </div>

                <div className="mobile-p2p-detail">
                  <div className="mobile-p2p-code-box">
                    <label htmlFor="desktop-pcm3-code">
                      {tr("mobileP2pDialog.pcm3PairingCodeLanTailscale")}{irohOnline ? " " + tr("mobileP2pDialog.backupIroh") : ""}）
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
                        <span>{copiedKey === "pcm3" ? tr("mobileP2pDialog.copied") : tr("mobileP2pDialog.copyPairingCode")}</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={Boolean(busyLabel) || tsnetStatus.usingEnvToken}
                        title={
                          tsnetStatus.usingEnvToken
                            ? tr("mobileP2pDialog.keyManagedByPortraitCraftReview")
                            : tr("mobileP2pDialog.createANewKeyAndRevoke")
                        }
                        onClick={() => void handleRotateSharedToken()}
                      >
                        <KeyRound size={13} />
                        <span>{tr("mobileP2pDialog.rotateKey")}</span>
                      </button>
                      {tsOnline && (
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={Boolean(busyLabel)}
                          onClick={() => void handleLogoutTsnet()}
                        >
                          <LogOut size={13} />
                          <span>{tr("mobileP2pDialog.signOut")}</span>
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
                          <span>{tsStarting ? tr("mobileP2pDialog.disconnect") : tr("mobileP2pDialog.stop")}</span>
                        </button>
                      )}
                    </div>
                  </div>

                  <dl className="mobile-p2p-meta">
                    <div>
                      <dt>{tr("mobileP2pDialog.tailscaleAddress")}</dt>
                      <dd className="tnum">
                        {`${tsnetStatus.tailscaleIps[0] ?? "-"}${tsnetStatus.dnsName ? ` (${tsnetStatus.dnsName})` : ""}`}
                      </dd>
                    </div>
                    <div>
                      <dt>{tr("mobileP2pDialog.controlServer")}</dt>
                      <dd className="tnum">
                        {tsnetStatus.controlUrl || tr("mobileP2pDialog.tailscaleCloudDerpOn443")}
                      </dd>
                    </div>
                    <div>
                      <dt>{tsnetStatus.lanUrls.length > 0 ? tr("mobileP2pDialog.directLan") : tr("mobileP2pDialog.localForwarding")}</dt>
                      <dd className="tnum">
                        {tsnetStatus.lanUrls[0] || tsnetStatus.backendAddr}（
                        {tsnetStatus.backendReachable ? tr("mobileP2pDialog.engineOnline") : tr("mobileP2pDialog.waitingForEngine")}）
                      </dd>
                    </div>
                    <div>
                      <dt>{tr("mobileP2pDialog.gatewayStatistics")}</dt>
                      <dd className="tnum">
                        {tr("mobileP2pDialog.onlinePeers")} {onlinePeerCount} {tr("mobileP2pDialog.devicesReplies")} {tsnetStatus.authenticatedRequests} {tr("mobileP2pDialog.streams")} {tsnetStatus.activeStreams}
                        {tsnetStatus.rejectedAttempts > 0
                          ? " " + tr("mobileP2pDialog.blocked", { rejectedAttempts: tsnetStatus.rejectedAttempts })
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
                    <strong>{tr("mobileP2pDialog.embeddedTailscaleWireguardDerp443No")}</strong>
                    <p>
                      {tr("mobileP2pDialog.runsInUserSpaceWithoutTaking")}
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
                        ? tr("mobileP2pDialog.readingConnectionStatus")
                        : tr("mobileP2pDialog.enableEmbeddedTailscale")}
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
                      <span>{tr("mobileP2pDialog.retryStatusCheck")}</span>
                    </button>
                  )}
                  {tsnetStatus?.sidecarAvailable === false && (
                    <span className="mobile-p2p-hint-warn">
                      {tr("mobileP2pDialog.thisBuildLacksPortraitCraftTsnet")}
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
                <span>{tr("mobileP2pDialog.startTailscaleWithTheDesktopApp")}</span>
              </label>

              <button
                type="button"
                className="mobile-p2p-relay-toggle"
                onClick={() => setShowHeadscaleConfig((v) => !v)}
              >
                {showHeadscaleConfig
                  ? tr("mobileP2pDialog.hideHeadscaleAuthKeySettings")
                  : tr("mobileP2pDialog.advancedHeadscaleUrlPreauthkeyAndPrivate")}
              </button>

              {showHeadscaleConfig && (
                <div className="mobile-p2p-ts-advanced">
                  <div className="mobile-p2p-relay-row">
                    <input
                      type="url"
                      placeholder={tr("mobileP2pDialog.controlUrlBlankForTailscaleE")}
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
                      placeholder={tr("mobileP2pDialog.optionalTailscaleHeadscaleAuthKeyFor")}
                      value={tsAuthKey}
                      onChange={(e) => setTsAuthKey(e.target.value)}
                    />
                    <input
                      type="text"
                      placeholder={tr("mobileP2pDialog.nodeNameOptional")}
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
                      <span>{tr("mobileP2pDialog.applyAndReconnect")}</span>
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
                <span>{tr("mobileP2pDialog.backupQuicP2pTunnelIrohPcm2")}</span>
                <span className={`mobile-p2p-pill ${irohOnline ? "is-online" : "is-idle"}`}>
                  {irohOnline ? tr("mobileP2pDialog.listening") : tr("appSettingsDialog.off")}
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
                            alt={tr("mobileP2pDialog.portraitCraftMobileP2pPairingQr")}
                            className="mobile-p2p-qr-img"
                          />
                        ) : (
                          <div className="mobile-p2p-qr-placeholder">{tr("mobileP2pDialog.creatingQrCode")}</div>
                        )}
                        <span className="mobile-p2p-qr-caption">
                          {tr("mobileP2pDialog.pcm2BackupOlderMobileClients")}
                        </span>
                      </div>

                      <div className="mobile-p2p-detail">
                        <div className="mobile-p2p-code-box">
                          <label htmlFor="desktop-pcm2-code">{tr("mobileP2pDialog.pcm2RemotePairingCodeWithEncryption")}</label>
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
                              <span>{copiedKey === "pcm2" ? tr("mobileP2pDialog.pairingCodeCopied") : tr("mobileP2pDialog.copyPairingCode")}</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-glass btn-xs"
                              disabled={Boolean(busyLabel) || irohStatus.usingEnvToken}
                              onClick={() =>
                                void (
                                  tsnetStatus?.sidecarAvailable !== false &&
                                  (tsOnline || tsnetStatus?.running)
                                    ? handleRotateSharedToken()
                                    : handleRotateIrohOnly()
                                )
                              }
                            >
                              <KeyRound size={13} />
                              <span>{tr("mobileP2pDialog.resetPairingKey")}</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                              disabled={Boolean(busyLabel)}
                              onClick={() => void handleStopIroh()}
                            >
                              <Power size={13} />
                              <span>{tr("mobileP2pDialog.stopBackupChannel")}</span>
                            </button>
                          </div>
                        </div>

                        <dl className="mobile-p2p-meta">
                          <div>
                            <dt>{tr("mobileP2pDialog.localNodePublicKey")}</dt>
                            <dd>
                              <span className="tnum">
                                {formatDesktopEndpointFingerprint(irohStatus.endpointId)}
                              </span>
                              <button
                                type="button"
                                className="mobile-p2p-inline-copy"
                                onClick={() => void handleCopy(irohStatus.endpointId, "id")}
                              >
                                {copiedKey === "id" ? tr("mobileP2pDialog.copied") : tr("mobileP2pDialog.copyFullPublicKey")}
                              </button>
                            </dd>
                          </div>
                          <div>
                            <dt>{tr("mobileP2pDialog.traversalRelay")}</dt>
                            <dd className="tnum">{irohStatus.relayUrl || tr("mobileP2pDialog.defaultEncryptedGlobalRelay")}</dd>
                          </div>
                          <div>
                            <dt>{tr("mobileP2pDialog.localForwarding")}</dt>
                            <dd className="tnum">
                              {irohStatus.backendAddr}（
                              {irohStatus.backendReachable ? tr("mobileP2pDialog.engineOnline") : tr("mobileP2pDialog.waitingForEngine")} {tr("mobileP2pDialog.noPublicExposure")}
                            </dd>
                          </div>
                          <div>
                            <dt>{tr("mobileP2pDialog.liveStatistics")}</dt>
                            <dd className="tnum">
                              {tr("mobileP2pDialog.mobileRequestsServed")} {irohStatus.authenticatedRequests} {tr("mobileP2pDialog.streams")}{" "}
                              {irohStatus.activeStreams}
                              {irohStatus.rejectedAttempts > 0
                                ? " " + tr("mobileP2pDialog.unauthorizedRequestsBlocked", { rejectedAttempts: irohStatus.rejectedAttempts })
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
                            ? tr("mobileP2pDialog.readingBackupStatus")
                            : tr("mobileP2pDialog.startBackupIrohP2p")}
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
                      <span>{tr("mobileP2pDialog.startIrohWithTheDesktopApp")}</span>
                    </label>
                    <button
                      type="button"
                      className="mobile-p2p-relay-toggle"
                      onClick={() => setShowRelayConfig((v) => !v)}
                    >
                      {showRelayConfig
                        ? tr("mobileP2pDialog.hideCustomRelay")
                        : tr("mobileP2pDialog.advancedPrivateIrohRelayUrlOptional")}
                    </button>
                    {showRelayConfig && (
                      <div className="mobile-p2p-relay-row">
                        <input
                          type="url"
                          placeholder={tr("mobileP2pDialog.httpsRelayYourdomainComBlankFor")}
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
                          <span>{tr("mobileP2pDialog.applyAndRestart")}</span>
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

import { errorDetail } from "../services/errorDetail";
import { tr } from "../i18n";
import { LanguageSelect } from "../i18n/LanguageSelect";
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUpCircle,
  Check,
  CheckCircle2,
  ChevronRight,
  CloudUpload,
  Cpu,
  Download,
  ExternalLink,
  FolderCog,
  Keyboard,
  Loader2,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  checkAppUpdate,
  clearTelemetryQueue,
  fetchAccelerationStatus,
  fetchFoundationModels,
  fetchHealth,
  fetchTelemetrySettings,
  flushTelemetryQueue,
  getNativeSessionInfo,
  installFoundationModels,
  updateTelemetrySettings,
} from "../services/client";
import type { FoundationModelsStatus } from "../services/client";
import {
  GLASS_MATERIAL_OPTIONS,
  applyGlassMaterialToDocument,
  loadGlassMaterial,
  prefersReducedTransparency,
  resolveEffectiveGlassMaterial,
  storeGlassMaterial,
} from "../services/glassMaterial";
import type { GlassMaterialMode } from "../services/glassMaterial";
import {
  loadProjectHubPreferences,
  saveProjectHubPreferences,
} from "../services/projects";
import {
  dismissUpdateVersion,
  formatAssetSize,
  loadUpdatePreferences,
  markStartupUpdateChecked,
  openExternalReleaseUrl,
  setAutoUpdateEnabled,
  updatesManagedByStore,
} from "../services/updater";
import type {
  AccelerationStatus,
  HealthReport,
  TelemetryMode,
  TelemetryStatusResponse,
  UpdateCheckResult,
} from "../types/api";

export type CanonicalSettingsSection =
  | "general"
  | "performance"
  | "experience"
  | "engine"
  | "updates";

export type AppSettingsTab =
  | CanonicalSettingsSection
  | "ai_engine"
  | "telemetry"
  | "security";

export interface AppSettingsDialogProps {
  open: boolean;
  initialTab?: AppSettingsTab;
  onClose: () => void;
  glassMaterial?: GlassMaterialMode;
  effectiveGlassMaterial?: GlassMaterialMode;
  reducedTransparency?: boolean;
  onChangeGlassMaterial?: (mode: GlassMaterialMode) => void;
  health?: HealthReport | null;
  healthError?: string | null;
  onRefreshHealth?: () => void;
  acceleration?: AccelerationStatus | null;
  onOpenModelCenter?: () => void;
  mobileP2pActive?: boolean;
  onOpenMobileP2p?: () => void;
  onOpenShortcuts?: () => void;
  activeProjectName?: string;
  onOpenProjectSettings?: () => void;
  onNotice?: (message: string) => void;
  initialTelemetry?: TelemetryStatusResponse | null;
}

function normalizeSection(tab: AppSettingsTab | undefined): CanonicalSettingsSection {
  switch (tab) {
    case "performance":
    case "ai_engine":
      return "performance";
    case "experience":
    case "telemetry":
      return "experience";
    case "engine":
    case "security":
      return "engine";
    case "updates":
      return updatesManagedByStore() ? "engine" : "updates";
    case "general":
    default:
      return "general";
  }
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatGpuSummary(
  name: string | undefined,
  vramMb: number | undefined,
): { title: string; subtitle: string; hasDedicatedGpu: boolean } {
  const cleanName = (name ?? "").trim();
  const vram = vramMb ?? 0;
  const isCpuArch = !cleanName || /^(x86_64|amd64|arm64|aarch64|cpu)$/i.test(cleanName);
  if (isCpuArch && vram <= 0) {
    return {
      title: tr("appSettingsDialog.cpuInference"),
      subtitle: tr("appSettingsDialog.noDedicatedGpuFoundLightMode"),
      hasDedicatedGpu: false,
    };
  }
  const vramText =
    vram >= 1024
      ? tr("appSettingsDialog.gbVram", { value: (vram / 1024).toFixed(1) })
      : vram > 0
        ? tr("appSettingsDialog.mbVram", { vram })
        : tr("aiModelCenterDialog.sharedMemory");
  return {
    title: cleanName || tr("appSettingsDialog.dedicatedGpu"),
    subtitle: vramText,
    hasDedicatedGpu: vram > 0,
  };
}

const EXPERIENCE_MODES: ReadonlyArray<{
  mode: TelemetryMode;
  title: string;
  subtitle: string;
  tag?: string;
}> = [
  {
    mode: "off",
    get title() { return tr("appSettingsDialog.offOffline"); },
    get subtitle() { return tr("appSettingsDialog.noExportDataRecordedOrSent"); },
    get tag() { return tr("appSettingsDialog.default"); },
  },
  {
    mode: "anonymous_recipe",
    get title() { return tr("appSettingsDialog.anonymousExportStatistics"); },
    get subtitle() { return tr("appSettingsDialog.sendsFormatBitDepthDurationManual"); },
  },
];

const NAV_GROUPS: ReadonlyArray<{
  groupLabel: string;
  items: ReadonlyArray<{
    id: CanonicalSettingsSection;
    label: string;
    icon: typeof SlidersHorizontal;
  }>;
}> = [
  {
    get groupLabel() { return tr("appSettingsDialog.retouchPreferences"); },
    items: [
      { id: "general", get label() { return tr("appSettingsDialog.general"); }, icon: SlidersHorizontal },
      { id: "performance", get label() { return tr("appSettingsDialog.performance"); }, icon: Cpu },
      { id: "experience", get label() { return tr("appSettingsDialog.usageData"); }, icon: Sparkles },
    ],
  },
  {
    get groupLabel() { return tr("appSettingsDialog.system"); },
    items: [
      { id: "engine", get label() { return tr("appSettingsDialog.engineStatus"); }, icon: Activity },
      { id: "updates", get label() { return tr("appSettingsDialog.softwareUpdates"); }, icon: ArrowUpCircle },
    ],
  },
];

const SECTION_META: Record<
  CanonicalSettingsSection,
  { title: string; subtitle: string }
> = {
  general: {
    get title() { return tr("appSettingsDialog.general"); },
    get subtitle() { return tr("appSettingsDialog.appearanceStartupAndShortcuts"); },
  },
  performance: {
    get title() { return tr("appSettingsDialog.performance"); },
    get subtitle() { return tr("appSettingsDialog.graphicsAiModelsAndConnectedDevices"); },
  },
  experience: {
    get title() { return tr("appSettingsDialog.usageData"); },
    get subtitle() { return tr("appSettingsDialog.manageExportStatisticsAndPendingUploads"); },
  },
  engine: {
    get title() { return tr("appSettingsDialog.engineStatus"); },
    get subtitle() { return tr("appSettingsDialog.decodingImageProcessingAndSecurity"); },
  },
  updates: {
    get title() { return tr("appSettingsDialog.softwareUpdates"); },
    get subtitle() { return tr("appSettingsDialog.checkForTheLatestOfflinePortrait"); },
  },
};

export function AppSettingsDialog({
  open,
  initialTab = "general",
  onClose,
  glassMaterial = "liquid",
  effectiveGlassMaterial = "liquid",
  reducedTransparency = false,
  onChangeGlassMaterial,
  health,
  healthError,
  onRefreshHealth,
  acceleration,
  onOpenModelCenter,
  mobileP2pActive = false,
  onOpenMobileP2p,
  onOpenShortcuts,
  activeProjectName,
  onOpenProjectSettings,
  onNotice,
  initialTelemetry = null,
}: AppSettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const pressedOutsideRef = useRef(false);

  const [section, setSection] = useState<CanonicalSettingsSection>(() =>
    normalizeSection(initialTab),
  );
  const [autoOpenLast, setAutoOpenLast] = useState<boolean>(
    () => loadProjectHubPreferences().autoOpenLastProject,
  );

  // Telemetry / Experience Improvement state
  const [telemetry, setTelemetry] = useState<TelemetryStatusResponse | null>(initialTelemetry);
  const [telLoading, setTelLoading] = useState(false);
  const [telSaving, setTelSaving] = useState(false);
  const [flushBusy, setFlushBusy] = useState(false);
  const [clearBusy, setClearBusy] = useState(false);
  const [telError, setTelError] = useState<string | null>(null);
  const telSeqRef = useRef(0);
  const foundationSeqRef = useRef(0);
  const mountedRef = useRef(true);

  // Foundation & Updates state
  const [foundationBusy, setFoundationBusy] = useState(false);
  const [foundationStatus, setFoundationStatus] = useState<FoundationModelsStatus | null>(null);
  const [foundationFeedback, setFoundationFeedback] = useState<{
    kind: "ok" | "error";
    text: string;
  } | null>(null);
  const [autoUpdate, setAutoUpdate] = useState<boolean>(() => loadUpdatePreferences().autoCheckEnabled);
  const [dismissedVer, setDismissedVer] = useState<string | null>(() => loadUpdatePreferences().dismissedVersion);
  const [updateChecking, setUpdateChecking] = useState(false);
  const [updateResult, setUpdateResult] = useState<UpdateCheckResult | null>(null);
  const [localHealth, setLocalHealth] = useState<HealthReport | null>(null);
  const [localAccel, setLocalAccel] = useState<AccelerationStatus | null>(null);
  const [localGlass, setLocalGlass] = useState<GlassMaterialMode>(() => loadGlassMaterial());
  const [inlineNotice, setInlineNotice] = useState<{ kind: "info" | "error"; text: string } | null>(null);
  const inlineNoticeTimerRef = useRef<number | null>(null);

  const emitNotice = (text: string, kind: "info" | "error" = "info") => {
    setInlineNotice({ kind, text });
    if (inlineNoticeTimerRef.current !== null) window.clearTimeout(inlineNoticeTimerRef.current);
    inlineNoticeTimerRef.current = window.setTimeout(() => {
      inlineNoticeTimerRef.current = null;
      setInlineNotice(null);
    }, 4500);
    onNotice?.(text);
  };

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      telSeqRef.current += 1;
      foundationSeqRef.current += 1;
      if (inlineNoticeTimerRef.current !== null) window.clearTimeout(inlineNoticeTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (open) setSection(normalizeSection(initialTab));
  }, [initialTab, open]);

  useEffect(() => {
    setInlineNotice(null);
  }, [section, open]);

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (open && !node.open) {
      try {
        node.showModal();
      } catch {
        node.setAttribute("open", "true");
      }
    } else if (!open && node.open) {
      node.close();
    }
  }, [open]);

  useEffect(() => {
    if (!open) {
      telSeqRef.current += 1;
      foundationSeqRef.current += 1;
      setTelLoading(false);
      setTelSaving(false);
      setFlushBusy(false);
      setClearBusy(false);
      setFoundationBusy(false);
      return;
    }
    let cancelled = false;
    const seq = ++telSeqRef.current;
    const foundationSeq = ++foundationSeqRef.current;
    setAutoOpenLast(loadProjectHubPreferences().autoOpenLastProject);
    const updatePrefs = loadUpdatePreferences();
    setAutoUpdate(updatePrefs.autoCheckEnabled);
    setDismissedVer(updatePrefs.dismissedVersion);
    setLocalGlass(loadGlassMaterial());
    setTelLoading(true);
    setTelSaving(false);
    setFlushBusy(false);
    setClearBusy(false);
    setFoundationBusy(false);
    setTelError(null);
    setFoundationFeedback(null);
    void fetchTelemetrySettings()
      .then((res) => {
        if (!cancelled && mountedRef.current && telSeqRef.current === seq) {
          setTelemetry(res);
        }
      })
      .catch((err) => {
        if (!cancelled && mountedRef.current && telSeqRef.current === seq) {
          setTelError(err instanceof Error ? err.message : tr("appSettingsDialog.couldNotLoadUsageSettings"));
        }
      })
      .finally(() => {
        if (!cancelled && mountedRef.current && telSeqRef.current === seq) {
          setTelLoading(false);
        }
      });
    void fetchFoundationModels()
      .then((res) => {
        if (!cancelled && mountedRef.current && foundationSeqRef.current === foundationSeq) {
          setFoundationStatus(res);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [open]);

  useEffect(() => {
    if (!open || health) return;
    let cancelled = false;
    void fetchHealth()
      .then((res) => {
        if (!cancelled) setLocalHealth(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [open, health]);

  useEffect(() => {
    if (!open || acceleration) return;
    let cancelled = false;
    void fetchAccelerationStatus()
      .then((res) => {
        if (!cancelled) setLocalAccel(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [open, acceleration]);

  if (!open) return null;

  const resolvedHealth = health ?? localHealth;
  const resolvedAccel = acceleration ?? localAccel;
  const resolvedReducedTransp = onChangeGlassMaterial
    ? reducedTransparency
    : prefersReducedTransparency();
  const resolvedGlassPref = onChangeGlassMaterial ? glassMaterial : localGlass;
  const resolvedEffectiveGlass = onChangeGlassMaterial
    ? effectiveGlassMaterial
    : resolveEffectiveGlassMaterial(localGlass, resolvedReducedTransp);

  const handleSelectGlass = (mode: GlassMaterialMode) => {
    if (onChangeGlassMaterial) {
      onChangeGlassMaterial(mode);
      return;
    }
    setLocalGlass(mode);
    storeGlassMaterial(mode);
    applyGlassMaterialToDocument(
      resolveEffectiveGlassMaterial(mode, resolvedReducedTransp),
      resolvedReducedTransp,
    );
  };

  const sessionInfo = getNativeSessionInfo();
  const gpuInfo = resolvedAccel?.hardware.gpu;
  const gpuSummary = formatGpuSummary(gpuInfo?.name, gpuInfo?.vram_total_mb);
  const activeProvider = resolvedAccel?.hardware.selected_provider || "CPUExecutionProvider";
  const tierCode = resolvedAccel?.hardware.active_profile.tier_code;
  const currentVersion = updateResult?.current_version || resolvedHealth?.version || "0.4.0";
  const currentMeta = SECTION_META[section];
  const telBusy = telLoading || telSaving || flushBusy || clearBusy;

  const isPointerOutside = (e: React.PointerEvent<HTMLDialogElement>) => {
    const node = dialogRef.current;
    if (!node) return false;
    const rect = node.getBoundingClientRect();
    return (
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom
    );
  };

  async function applyTelemetryPatch(
    patch: Parameters<typeof updateTelemetrySettings>[0],
    noticeText?: string,
  ) {
    if (telBusy) return;
    const seq = ++telSeqRef.current;
    setTelSaving(true);
    setTelError(null);
    try {
      const updated = await updateTelemetrySettings(patch);
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      setTelemetry(updated);
      if (noticeText) emitNotice(noticeText, "info");
    } catch (err) {
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      const msg = err instanceof Error ? err.message : tr("appSettingsDialog.couldNotSaveUsageSettings");
      setTelError(msg);
      emitNotice(msg, "error");
    } finally {
      if (mountedRef.current && telSeqRef.current === seq) setTelSaving(false);
    }
  }

  async function handleFlushQueue() {
    if (telBusy) return;
    const seq = ++telSeqRef.current;
    setFlushBusy(true);
    setTelError(null);
    try {
      const res = await flushTelemetryQueue();
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      setTelemetry(res.status);
      if (res.deferred) {
        emitNotice(
          res.error ||
            tr("appSettingsDialog.serverRateOrStorageLimitSync", { value: res.retry_after_seconds ?? 15 }),
          "info",
        );
      } else if (res.throttled) {
        emitNotice(
          res.uploaded > 0
            ? tr("appSettingsDialog.syncedRecordsRemainingUploadsWillResume", { uploaded: res.uploaded })
            : tr("appSettingsDialog.clientRateLimitReachedRemainingData"),
          "info",
        );
      } else {
        emitNotice(
          res.error
            ? tr("appSettingsDialog.syncedBatchesFailed", { uploaded: res.uploaded, failed: res.failed, error: res.error })
            : tr("appSettingsDialog.syncedExportRecords", { uploaded: res.uploaded }),
          res.error ? "error" : "info",
        );
      }
    } catch (err) {
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      setTelError(err instanceof Error ? err.message : tr("appSettingsDialog.queueSyncFailed"));
    } finally {
      if (mountedRef.current && telSeqRef.current === seq) setFlushBusy(false);
    }
  }

  async function handleClearQueue() {
    if (telBusy) return;
    const seq = ++telSeqRef.current;
    setClearBusy(true);
    setTelError(null);
    try {
      const next = await clearTelemetryQueue();
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      setTelemetry(next);
      emitNotice(tr("appSettingsDialog.clearedPendingLocalUploads"), "info");
    } catch (err) {
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      setTelError(err instanceof Error ? err.message : tr("appSettingsDialog.couldNotClearQueue"));
    } finally {
      if (mountedRef.current && telSeqRef.current === seq) setClearBusy(false);
    }
  }

  async function handleInstallFoundation() {
    if (foundationBusy) return;
    const seq = ++foundationSeqRef.current;
    setFoundationBusy(true);
    setFoundationFeedback(null);
    try {
      const res = await installFoundationModels(false);
      if (!mountedRef.current || foundationSeqRef.current !== seq) return;
      setFoundationStatus(res);
      onRefreshHealth?.();
      const total = res.models.length || 5;
      const downloadedCount = (res.results ?? []).filter((r) => r.status === "downloaded").length;
      if (res.all_installed) {
        const msg =
          downloadedCount > 0
            ? tr("appSettingsDialog.installedComponentsPassedSha256Verification", { downloadedCount, total, total3: total })
            : tr("appSettingsDialog.allComponentsReadyAndSha256", { total, total2: total });
        setFoundationFeedback({ kind: "ok", text: msg });
        onNotice?.(msg);
      } else {
        const installedCount = res.models.filter((m) => m.installed).length;
        const msg = tr("appSettingsDialog.readySomeComponentsAreStillMissing", { installedCount, total });
        setFoundationFeedback({ kind: "error", text: msg });
        onNotice?.(msg);
      }
    } catch (err) {
      if (!mountedRef.current || foundationSeqRef.current !== seq) return;
      const msg = err instanceof Error ? err.message : tr("appSettingsDialog.componentInstallationFailed");
      setFoundationFeedback({ kind: "error", text: msg });
      onNotice?.(msg);
    } finally {
      if (mountedRef.current && foundationSeqRef.current === seq) {
        setFoundationBusy(false);
      }
    }
  }

  async function handleCheckUpdate() {
    if (updateChecking) return;
    setUpdateChecking(true);
    try {
      const res = await checkAppUpdate(true);
      if (!mountedRef.current) return;
      setUpdateResult(res);
      if (res.checked) markStartupUpdateChecked();
    } catch (err) {
      if (!mountedRef.current) return;
      emitNotice(err instanceof Error ? err.message : tr("appSettingsDialog.updateCheckFailed"), "error");
    } finally {
      if (mountedRef.current) {
        setUpdateChecking(false);
      }
    }
  }

  async function handleOpenExternalUrl(url: string, label: string) {
    const ok = await openExternalReleaseUrl(url);
    if (!ok) {
      emitNotice(tr("appSettingsDialog.couldNotOpenVisitManually", { label, url }), "error");
    }
  }

  const assetSize = formatAssetSize(updateResult?.recommended_asset_size_bytes);
  const downloadUrl = updateResult?.recommended_asset_url || updateResult?.release_url || "";
  const isUpdateDismissed = Boolean(
    updateResult?.update_available &&
      updateResult.latest_version &&
      dismissedVer === updateResult.latest_version,
  );

  return (
    <dialog
      ref={dialogRef}
      className="pc-settings-dialog pc-glass-dialog"
      aria-labelledby="app-settings-dialog-title"
      {...({ closedby: "any" } as Record<string, unknown>)}
      onKeyDown={(e) => e.stopPropagation()}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClose={() => {
        if (open) onClose();
      }}
      onPointerDown={(e) => {
        pressedOutsideRef.current = isPointerOutside(e);
      }}
      onPointerUp={(e) => {
        if (pressedOutsideRef.current && isPointerOutside(e)) {
          onClose();
        }
        pressedOutsideRef.current = false;
      }}
    >
      <div className="pc-settings-layout">
        {/* Left Navigation Sidebar (PixCake style) */}
        <aside className="pc-settings-sidebar">
          <div className="pc-settings-brand">
            <h1 id="app-settings-dialog-title">{tr("appSettingsDialog.settings")}</h1>
          </div>

          <nav
            className="pc-settings-nav"
            role="tablist"
            aria-orientation="vertical"
            aria-label={tr("appSettingsDialog.settingsCategories")}
          >
            {NAV_GROUPS.map((group) => (
              <div key={group.groupLabel} className="pc-settings-nav-group">
                <div className="pc-settings-nav-label">{group.groupLabel}</div>
                {group.items.map((item) => {
                  if (item.id === "updates" && updatesManagedByStore()) return null;
                  const Icon = item.icon;
                  const active = section === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="tab"
                      id={`pc-settings-tab-${item.id}`}
                      aria-selected={active}
                      aria-controls={`pc-settings-panel-${item.id}`}
                      className={`pc-settings-nav-item ${active ? "is-active" : ""}`}
                      onClick={() => setSection(item.id)}
                    >
                      <Icon size={15} aria-hidden="true" />
                      <span>{item.label}</span>
                      {item.id === "updates" && updateResult?.update_available && (
                        <span className="pc-settings-nav-dot" aria-label={tr("appSettingsDialog.updateAvailable")} />
                      )}
                    </button>
                  );
                })}
              </div>
            ))}
          </nav>

          <div className="pc-settings-sidebar-footer">
            <span className="tnum">Portrait Craft v{currentVersion}</span>
          </div>
        </aside>

        {/* Right Content Pane (Fixed Frame, Independent Scroll) */}
        <div className="pc-settings-main">
          <header className="pc-settings-header">
            <div className="pc-settings-header-copy">
              <h2>{currentMeta.title}</h2>
              <p>{currentMeta.subtitle}</p>
            </div>
            <div className="pc-settings-header-actions">
              {(section === "engine" || section === "performance") && onRefreshHealth && (
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  onClick={onRefreshHealth}
                  title={tr("appSettingsDialog.rescanHardwareAndLocalServices")}
                >
                  <RefreshCw size={12} aria-hidden="true" />
                  <span>{tr("aiModelCenterDialog.refresh")}</span>
                </button>
              )}
              <button
                type="button"
                className="btn btn-glass btn-icon"
                onClick={onClose}
                aria-label={tr("appSettingsDialog.closeSettings")}
              >
                <X size={15} aria-hidden="true" />
              </button>
            </div>
          </header>

          <div
            id={`pc-settings-panel-${section}`}
            role="tabpanel"
            aria-labelledby={`pc-settings-tab-${section}`}
            className="pc-settings-body"
          >
            {inlineNotice && (
              <div
                className={`pc-settings-inline-notice ${inlineNotice.kind === "error" ? "is-error" : ""}`}
                role={inlineNotice.kind === "error" ? "alert" : "status"}
                aria-live="polite"
              >
                <span>{inlineNotice.text}</span>
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  aria-label={tr("app.dismiss")}
                  onClick={() => setInlineNotice(null)}
                >
                  <X size={12} aria-hidden="true" />
                </button>
              </div>
            )}
            {/* ── 通用 ─────────────────────────────────────────────────── */}
            {section === "general" && (
              <>
                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.appearance")}</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.language")}</strong>
                      </div>
                      <LanguageSelect />
                    </div>
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.surfaceFinish")}</strong>
                        <span>
                          {tr("appSettingsDialog.adjustDarkroomGlassTransparency")}
                          {resolvedReducedTransp ? tr("appSettingsDialog.systemTransparencyReduced") : ""}
                        </span>
                      </div>
                      <div
                        className="pc-segmented"
                        role="group"
                        aria-label={tr("appSettingsDialog.interfaceMaterial")}
                      >
                        {GLASS_MATERIAL_OPTIONS.map((opt) => {
                          const selected = resolvedGlassPref === opt.mode;
                          const active = resolvedEffectiveGlass === opt.mode;
                          return (
                            <button
                              key={opt.mode}
                              type="button"
                              aria-pressed={selected}
                              className={`pc-segmented-btn ${active ? "is-active" : ""}`}
                              onClick={() => handleSelectGlass(opt.mode)}
                            >
                              {selected && <Check size={11} aria-hidden="true" />}
                              <span>{opt.shortLabel}</span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                </section>

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.workflow")}</h3>
                  <div className="pc-settings-card">
                    <label className="pc-setting-row pc-setting-row-clickable">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.reopenLastProject")}</strong>
                        <span>{tr("appSettingsDialog.resumeTheMostRecentWorkspaceOn")}</span>
                      </div>
                      <input
                        type="checkbox"
                        className="pc-switch"
                        {...({ switch: "" } as Record<string, unknown>)}
                        checked={autoOpenLast}
                        onChange={(e) => {
                          const next = e.target.checked;
                          setAutoOpenLast(next);
                          saveProjectHubPreferences({ autoOpenLastProject: next });
                        }}
                      />
                    </label>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.rawColorDecoding")}</strong>
                        <span>
                          {tr("appSettingsDialog.dualIlluminantDcpMatricesFor18")}
                        </span>
                      </div>
                      <span className="pc-status-pill is-ok">{tr("appSettingsDialog.onByDefault")}</span>
                    </div>
                  </div>
                </section>

                {(onOpenShortcuts || (activeProjectName && onOpenProjectSettings)) && (
                  <section className="pc-settings-section">
                    <h3 className="pc-settings-section-title">{tr("appSettingsDialog.quickAccess")}</h3>
                    <div className="pc-settings-card">
                      {onOpenShortcuts && (
                        <button
                          type="button"
                          className="pc-setting-row pc-setting-row-action"
                          onClick={() => {
                            onClose();
                            onOpenShortcuts();
                          }}
                        >
                          <div className="pc-setting-copy-with-icon">
                            <Keyboard size={15} aria-hidden="true" />
                            <div className="pc-setting-copy">
                              <strong>{tr("appSettingsDialog.keyboardShortcuts")}</strong>
                              <span>{tr("appSettingsDialog.canvasRatingAndRetouchShortcutsPress")}</span>
                            </div>
                          </div>
                          <ChevronRight size={15} className="pc-setting-chevron" aria-hidden="true" />
                        </button>
                      )}

                      {activeProjectName && onOpenProjectSettings && (
                        <button
                          type="button"
                          className="pc-setting-row pc-setting-row-action"
                          onClick={() => {
                            onClose();
                            onOpenProjectSettings();
                          }}
                        >
                          <div className="pc-setting-copy-with-icon">
                            <FolderCog size={15} aria-hidden="true" />
                            <div className="pc-setting-copy">
                              <strong>{tr("appSettingsDialog.projectSettings")}</strong>
                              <span>{tr("appSettingsDialog.currentProject")} {activeProjectName}</span>
                            </div>
                          </div>
                          <ChevronRight size={15} className="pc-setting-chevron" aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  </section>
                )}
              </>
            )}

            {/* ── 性能 ─────────────────────────────────────────────────── */}
            {section === "performance" && (
              <>
                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.graphicsProcessor")}</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{gpuSummary.title}</strong>
                        <span>{gpuSummary.subtitle}</span>
                      </div>
                      <span
                        className={`pc-status-pill ${gpuSummary.hasDedicatedGpu ? "is-ok" : "is-neutral"}`}
                      >
                        {tierCode ? tr("appSettingsDialog.tier", { tierCode }) : tr("appSettingsDialog.autoDetect")}
                      </span>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.inferenceBackend")}</strong>
                        <span>{tr("appSettingsDialog.activeOnnxRuntimeProvider")}</span>
                      </div>
                      <code className="pc-inline-code">{activeProvider}</code>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.liveColorPreview")}</strong>
                        <span>{tr("appSettingsDialog.webgl2DarkroomAccelerationAt60Fps")}</span>
                      </div>
                      <span className="pc-status-pill is-ok">{tr("appSettingsDialog.enabled")}</span>
                    </div>
                  </div>
                </section>

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.extensions")}</h3>
                  <div className="pc-settings-card">
                    {onOpenModelCenter && (
                      <button
                        type="button"
                        className="pc-setting-row pc-setting-row-action"
                        onClick={() => {
                          onClose();
                          onOpenModelCenter();
                        }}
                      >
                        <div className="pc-setting-copy-with-icon">
                          <Cpu size={15} aria-hidden="true" />
                          <div className="pc-setting-copy">
                            <strong>{tr("aiModelCenterDialog.modelManager")}</strong>
                            <span>{tr("appSettingsDialog.manageLocalModelsMirrorsVramAnd")}</span>
                          </div>
                        </div>
                        <span className="pc-setting-action-meta">
                          {tr("appSettingsDialog.open")} <ChevronRight size={14} aria-hidden="true" />
                        </span>
                      </button>
                    )}

                    {onOpenMobileP2p && (
                      <button
                        type="button"
                        className="pc-setting-row pc-setting-row-action"
                        onClick={() => {
                          onClose();
                          onOpenMobileP2p();
                        }}
                      >
                        <div className="pc-setting-copy-with-icon">
                          <Smartphone size={15} aria-hidden="true" />
                          <div className="pc-setting-copy">
                            <strong>{tr("appSettingsDialog.mobileLink")}</strong>
                            <span>{tr("appSettingsDialog.fastLanTransferAndRemoteTethered")}</span>
                          </div>
                        </div>
                        <span className="pc-setting-action-meta">
                          <span
                            className={`pc-status-pill ${mobileP2pActive ? "is-ok" : "is-neutral"}`}
                          >
                            {mobileP2pActive ? tr("appSettingsDialog.connected") : tr("appSettingsDialog.off")}
                          </span>
                          <ChevronRight size={14} aria-hidden="true" />
                        </span>
                      </button>
                    )}

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.portraitComponents")}</strong>
                        <span>
                          {tr("appSettingsDialog.52ExpressionValues3dHeadPose")}
                        </span>
                      </div>
                      <div className="pc-btn-row">
                        {foundationStatus && (
                          <span
                            className={`pc-status-pill tnum ${
                              foundationStatus.all_installed ? "is-ok" : "is-warn"
                            }`}
                          >
                            {foundationStatus.all_installed
                              ? tr("appSettingsDialog.ready", { count: foundationStatus.models.length, count2: foundationStatus.models.length })
                              : tr("appSettingsDialog.missing", { count: foundationStatus.models.filter((m) => !m.installed).length })}
                          </span>
                        )}
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={foundationBusy}
                          onClick={() => void handleInstallFoundation()}
                        >
                          {foundationBusy ? (
                            <Loader2 size={12} className="ai-spin" aria-hidden="true" />
                          ) : (
                            <CheckCircle2 size={12} aria-hidden="true" />
                          )}
                          <span>
                            {foundationBusy
                              ? tr("appSettingsDialog.verifying")
                              : foundationStatus?.all_installed
                                ? tr("appSettingsDialog.verifyAgain")
                                : foundationStatus
                                  ? tr("appSettingsDialog.installMissing")
                                  : tr("appSettingsDialog.verifyAndInstall")}
                          </span>
                        </button>
                      </div>
                    </div>
                  </div>
                  {foundationFeedback &&
                    (foundationFeedback.kind === "ok" ? (
                      <div className="pc-privacy-banner" role="status">
                        <CheckCircle2 size={14} aria-hidden="true" />
                        <p>{foundationFeedback.text}</p>
                      </div>
                    ) : (
                      <p className="health-hint-warn" role="alert" style={{ margin: 0 }}>
                        {foundationFeedback.text}
                      </p>
                    ))}
                </section>
              </>
            )}

            {/* ── 体验改善 ──────────────────────────────────────────────── */}
            {section === "experience" && (
              <>
                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.dataCollection")}</h3>
                  <div className="pc-radio-cards" role="radiogroup" aria-label={tr("appSettingsDialog.usageDataMode")}>
                    {EXPERIENCE_MODES.map((item) => {
                      const selected = (telemetry?.mode ?? "off") === item.mode;
                      return (
                        <label
                          key={item.mode}
                          className={`pc-radio-card ${selected ? "is-selected" : ""}`}
                        >
                          <input
                            type="radio"
                            name="telemetry-mode"
                            checked={selected}
                            disabled={telBusy}
                            onChange={() =>
                              void applyTelemetryPatch(
                                { mode: item.mode },
                                tr("appSettingsDialog.usageModeChangedTo", { title: item.title }),
                              )
                            }
                          />
                          <div className="pc-radio-card-copy">
                            <div className="pc-radio-card-head">
                              <strong>{item.title}</strong>
                              {item.tag && <span className="pc-tag-subtle">{item.tag}</span>}
                            </div>
                            <span>{item.subtitle}</span>
                          </div>
                        </label>
                      );
                    })}
                  </div>
                </section>

                {telemetry && telemetry.mode !== "off" && (
                  <section className="pc-settings-section">
                    <h3 className="pc-settings-section-title">
                      {tr("appSettingsDialog.syncSettings")}
                    </h3>
                    <div className="pc-settings-card">
                      <label className="pc-setting-row pc-setting-row-clickable">
                        <div className="pc-setting-copy">
                          <strong>{tr("appSettingsDialog.syncAfterExport")}</strong>
                        </div>
                        <input
                          type="checkbox"
                          className="pc-switch"
                          {...({ switch: "" } as Record<string, unknown>)}
                          checked={telemetry.auto_upload}
                          disabled={telBusy}
                          onChange={(e) =>
                            void applyTelemetryPatch({ auto_upload: e.target.checked })
                          }
                        />
                      </label>
                    </div>
                  </section>
                )}

                <section className="pc-settings-section">
                  <div className="pc-privacy-banner">
                    <ShieldCheck size={15} aria-hidden="true" />
                    <p>
                      {telemetry?.has_api_key
                        ? <>{tr("appSettingsDialog.destination")} {telemetry.endpoint_url}</>
                        : tr("appSettingsDialog.noWriteTokenStatisticsStayLocal")}
                    </p>
                  </div>
                </section>

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.localQueue")}</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong className="tnum">
                          {tr("appSettingsDialog.pending")} {telemetry?.queued_bundles ?? 0} {tr("appSettingsDialog.batches")}
                          {formatBytes(telemetry?.queued_bytes ?? 0)}）
                        </strong>
                        <span className="tnum">
                          {tr("appSettingsDialog.synced")} {telemetry?.uploaded_total ?? 0} {tr("appSettingsDialog.batchesChildSafeSkips")}{" "}
                          {telemetry?.skipped_child_safe_total ?? 0} {tr("appSettingsDialog.times")}
                        </span>
                      </div>
                      <div className="pc-btn-row">
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={
                            telBusy ||
                            !telemetry?.queued_bundles ||
                            !telemetry?.has_api_key ||
                            telemetry.mode === "off"
                          }
                          onClick={() => void handleFlushQueue()}
                        >
                          {flushBusy ? (
                            <Loader2 size={12} className="ai-spin" aria-hidden="true" />
                          ) : (
                            <CloudUpload size={12} aria-hidden="true" />
                          )}
                          <span>{tr("appSettingsDialog.syncNow")}</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={telBusy || !telemetry?.queued_bundles}
                          onClick={() => void handleClearQueue()}
                        >
                          <Trash2 size={12} aria-hidden="true" />
                          <span>{clearBusy ? tr("appSettingsDialog.clearing") : tr("appSettingsDialog.clearCache")}</span>
                        </button>
                      </div>
                    </div>
                  </div>
                  {(telError || telemetry?.last_error) && (
                    <p className="health-hint-warn" role="alert" style={{ margin: 0 }}>
                      {telError || telemetry?.last_error}
                    </p>
                  )}
                </section>
              </>
            )}

            {/* ── 引擎状态 ──────────────────────────────────────────────── */}
            {section === "engine" && (
              <>
                {healthError && (
                  <div className="health-alert is-error" role="alert">
                    <div>
                      <strong>{tr("appSettingsDialog.localEngineDisconnected")}</strong>
                      <p>{healthError}</p>
                    </div>
                  </div>
                )}

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.localService")}</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.loopbackAddress")}</strong>
                        <span>{tr("appSettingsDialog.loopbackOnlyBlocksUnauthorizedLanAccess")}</span>
                      </div>
                      <code className="pc-inline-code">{sessionInfo.baseUrl}</code>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.dynamicPort")}</strong>
                        <span>{tr("appSettingsDialog.useAFreePortOnConflict")}</span>
                      </div>
                      <span className="pc-status-pill is-ok tnum">{tr("appSettingsDialog.port")} {sessionInfo.port}</span>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.sessionIsolation")}</strong>
                        <span>{tr("appSettingsDialog.webviewCspEnabled")}</span>
                      </div>
                      <span className="pc-status-pill is-ok">
                        {sessionInfo.tokenProtected ? tr("appSettingsDialog.256BitSessionToken") : tr("appSettingsDialog.localDevelopment")}
                      </span>
                    </div>

                    {resolvedHealth && (
                      <div className="pc-setting-row">
                        <div className="pc-setting-copy">
                          <strong>{tr("appSettingsDialog.mcpTools")}</strong>
                          <span>{tr("appSettingsDialog.localEditingToolsForExternalAi")}</span>
                        </div>
                        <span className="pc-status-pill is-neutral tnum">
                          {tr("appSettingsDialog.available")} {resolvedHealth.mcp.tool_count} {tr("appSettingsDialog.items")}
                        </span>
                      </div>
                    )}
                  </div>
                </section>

                {resolvedHealth && (
                  <section className="pc-settings-section">
                    <h3 className="pc-settings-section-title">{tr("appSettingsDialog.imageEngine")}</h3>
                    <div className="pc-settings-card">
                      {[
                        ...(resolvedHealth.tools.rawpy ? [resolvedHealth.tools.rawpy] : []),
                        resolvedHealth.tools.photocraft,
                        resolvedHealth.tools.darktable,
                        resolvedHealth.tools.lightcraft,
                      ].map((tool) => (
                        <div key={tool.tool} className="pc-setting-row">
                          <div className="pc-setting-copy">
                            <strong>{tool.tool}</strong>
                          </div>
                          <span
                            className={`pc-status-pill tnum ${tool.available ? "is-ok" : "is-warn"}`}
                          >
                            {tool.available ? tool.version || tr("appSettingsDialog.available2") : tr("appSettingsDialog.notDetected")}
                          </span>
                        </div>
                      ))}
                    </div>
                  </section>
                )}
              </>
            )}

            {/* ── 软件更新 ──────────────────────────────────────────────── */}
            {section === "updates" && (
              <>
                <section className="pc-settings-section">
                  <div className="pc-update-hero">
                    <div className="pc-update-hero-left">
                      <div className="pc-update-brand-mark" aria-hidden="true">
                        P
                      </div>
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.portraitCraftDesktop")}</strong>
                        <span className="tnum">{tr("appSettingsDialog.versionV")}{currentVersion}</span>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn btn-accent btn-xs"
                      disabled={updateChecking}
                      onClick={() => void handleCheckUpdate()}
                    >
                      <RefreshCw
                        size={12}
                        className={updateChecking ? "ai-spin" : undefined}
                        aria-hidden="true"
                      />
                      <span>{updateChecking ? tr("appSettingsDialog.checking") : tr("appSettingsDialog.checkForUpdates")}</span>
                    </button>
                  </div>
                </section>

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">{tr("appSettingsDialog.updatePolicy")}</h3>
                  <div className="pc-settings-card">
                    <label className="pc-setting-row pc-setting-row-clickable">
                      <div className="pc-setting-copy">
                        <strong>{tr("appSettingsDialog.checkForUpdatesAtStartup")}</strong>
                        <span>{tr("appSettingsDialog.checkGithubReleasesForOfflineInstallers")}</span>
                      </div>
                      <input
                        type="checkbox"
                        className="pc-switch"
                        {...({ switch: "" } as Record<string, unknown>)}
                        checked={autoUpdate}
                        onChange={(e) => {
                          const enabled = e.target.checked;
                          setAutoUpdate(enabled);
                          setAutoUpdateEnabled(enabled);
                        }}
                      />
                    </label>
                  </div>
                </section>

                <section className="pc-settings-section">
                  {updateResult?.update_available && updateResult.latest_version ? (
                    <div className="health-update-card is-available" role="status">
                      <div className="health-update-card-head">
                        <strong>{tr("appSettingsDialog.updateAvailableV")}{updateResult.latest_version}</strong>
                        {updateResult.published_at && (
                          <small>{updateResult.published_at.slice(0, 10)}</small>
                        )}
                      </div>
                      {updateResult.release_notes && (
                        <p className="health-update-notes">{updateResult.release_notes}</p>
                      )}
                      <div className="health-update-actions">
                        <button
                          type="button"
                          className="btn btn-accent btn-xs"
                          onClick={() => void handleOpenExternalUrl(downloadUrl, tr("appSettingsDialog.updateLinks"))}
                        >
                          <Download size={12} aria-hidden="true" />
                          <span>
                            {updateResult.recommended_asset_name
                              ? tr("appSettingsDialog.downloadInstaller", { value: assetSize ? ` (${assetSize})` : "" })
                              : tr("appSettingsDialog.getUpdate")}
                          </span>
                        </button>
                        {updateResult.recommended_asset_url && (
                          <button
                            type="button"
                            className="btn btn-glass btn-xs"
                            onClick={() =>
                              void handleOpenExternalUrl(updateResult.release_url, tr("appSettingsDialog.releasePage"))
                            }
                          >
                            <ExternalLink size={12} aria-hidden="true" />
                            <span>{tr("appSettingsDialog.releaseNotes")}</span>
                          </button>
                        )}
                        {!isUpdateDismissed && (
                          <button
                            type="button"
                            className="link-btn"
                            onClick={() => {
                              dismissUpdateVersion(updateResult.latest_version!);
                              setDismissedVer(updateResult.latest_version!);
                            }}
                          >
                            {tr("appSettingsDialog.skipThisVersion")}
                          </button>
                        )}
                      </div>
                    </div>
                  ) : updateResult?.error ? (
                    <p className="health-hint-warn" role="alert">
                      {errorDetail(updateResult, updateResult.error).message}
                    </p>
                  ) : updateResult?.checked ? (
                    <div className="pc-settings-status-note is-ok" role="status">
                      <CheckCircle2 size={14} aria-hidden="true" />
                      <span>{tr("appSettingsDialog.currentRelease", { version: currentVersion })}</span>
                    </div>
                  ) : (
                    <div className="pc-settings-status-note">
                      <span>{tr("appSettingsDialog.checkForUpdatesAboveToGet")}</span>
                    </div>
                  )}
                </section>
              </>
            )}
          </div>
        </div>
      </div>
    </dialog>
  );
}

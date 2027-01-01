import type { HistoryLabel } from "../i18n/history";
import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  ArrowUpCircle,
  Check,
  CheckCircle2,
  Cloud,
  Copy,
  Cpu,
  Droplets,
  FileImage,
  FolderOpen,
  Keyboard,
  LayoutGrid,
  Loader2,
  PackageCheck,
  Redo2,
  RefreshCw,
  Settings,
  Settings2,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Undo2,
  Upload,
  Workflow,
  X,
} from "lucide-react";
import {
  checkAppUpdate,
  installFoundationModels,
  swapBurstOpenEyes,
} from "../services/client";
import { countAppliedAccelerationSlots } from "../services/aiModelStatus";
import type { AIDownloadSummary } from "../services/aiModelStatus";
import {
  GLASS_MATERIAL_OPTIONS,
  getGlassMaterialOption,
} from "../services/glassMaterial";
import type { GlassMaterialMode } from "../services/glassMaterial";
import { CollapsibleDetails } from "./workbench/CollapsibleDetails";
import {
  dismissUpdateVersion,
  loadUpdatePreferences,
  markStartupUpdateChecked,
  setAutoUpdateEnabled,
  shouldRunStartupUpdateCheck,
} from "../services/updater";
import type { FilenamePreviewInput } from "../services/deliveryNaming";
import { DeliveryArtFrameCard } from "./DeliveryArtFrameCard";
import { DeliveryWatermarkNamingCard } from "./DeliveryWatermarkNamingCard";
import { ExportSettings } from "./workbench/ExportSettings";
import { EyeLoupePanel } from "./EyeLoupePanel";
import { PhotoThumbnail } from "./PhotoLibrary";
import { UpdateCheckSection } from "./UpdateCheckSection";
import type {
  AccelerationStatus,
  AIModelSpec,
  BurstGroup,
  ComputeMode,
  FolderInspection,
  HealthReport,
  PhotoCullAnalysis,
  UpdateCheckResult,
  WorkbenchRecipe,
} from "../types/api";

export type WorkbenchMode = "library" | "edit" | "delivery";

const modes = () => [
  ["library", tr("workbenchPanels.library"), LayoutGrid],
  ["edit", tr("burstEyeMatrixView.retouch"), SlidersHorizontal],
  ["delivery", tr("workbenchPanels.delivery"), PackageCheck],
] as const;

interface WorkbenchHeaderProps {
  mode: WorkbenchMode;
  onMode: (mode: WorkbenchMode) => void;
  assistantOpen: boolean;
  onToggleAssistant: () => void;
  pendingJobs: number;
  offline: boolean;
  health: HealthReport | null;
  healthError: string | null;
  onRefreshHealth: () => void;
  currentFileLabel?: string;
  resolutionLabel?: string;
  colorSpaceLabel?: string;
  facesCount?: number;
  roiStatusLabel?: string;
  roiStatusTone?: "idle" | "hd" | "loading";
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  syncCount: number;
  onOpenSync?: () => void;
  onOpenShortcuts: () => void;
  onOpenFiles: (paths: string[]) => void;
  onOpenFolder: (folder: string) => void;
  onNotice: (message: string) => void;
  glassMaterial: GlassMaterialMode;
  effectiveGlassMaterial: GlassMaterialMode;
  reducedTransparency: boolean;
  onChangeGlassMaterial: (mode: GlassMaterialMode) => void;
  acceleration?: AccelerationStatus | null;
  aiModels?: readonly AIModelSpec[] | null;
  aiDownloadSummary?: AIDownloadSummary | null;
  onOpenModelCenter?: () => void;
  mobileP2pActive?: boolean;
  onOpenMobileP2p?: () => void;
  onOpenAppSettings?: (
    tab?:
      | "general"
      | "performance"
      | "experience"
      | "engine"
      | "updates"
      | "ai_engine"
      | "telemetry"
      | "security",
  ) => void;
  activeProjectName?: string;
  onBackToProjectHub?: () => void;
  onOpenProjectSettings?: () => void;
  modeCounts?: { library: number; edit: number; delivery: number };
  action?: ReactNode;
}

export function WorkbenchHeader({
  mode,
  onMode,
  assistantOpen,
  onToggleAssistant,
  pendingJobs,
  offline,
  health,
  healthError,
  onRefreshHealth,
  currentFileLabel,
  resolutionLabel,
  colorSpaceLabel,
  facesCount = 0,
  roiStatusLabel,
  roiStatusTone = "idle",
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  syncCount,
  onOpenSync,
  onOpenShortcuts,
  onOpenFiles,
  onOpenFolder,
  onNotice,
  glassMaterial,
  effectiveGlassMaterial,
  reducedTransparency,
  onChangeGlassMaterial,
  acceleration = null,
  aiModels = null,
  aiDownloadSummary = null,
  onOpenModelCenter,
  mobileP2pActive = false,
  onOpenMobileP2p,
  onOpenAppSettings,
  activeProjectName,
  onBackToProjectHub,
  onOpenProjectSettings,
  modeCounts,
  action,
}: WorkbenchHeaderProps) {
  const [healthDialogOpen, setHealthDialogOpen] = useState(false);
  const [quickOpenKind, setQuickOpenKind] = useState<"files" | "folder" | null>(null);
  const [quickInput, setQuickInput] = useState("");
  const [settingsMenuOpen, setSettingsMenuOpen] = useState(false);
  const [updateResult, setUpdateResult] = useState<UpdateCheckResult | null>(null);
  const [updateChecking, setUpdateChecking] = useState(false);
  const [foundationInstalling, setFoundationInstalling] = useState(false);
  const [foundationError, setFoundationError] = useState<string | null>(null);
  const [foundationNotice, setFoundationNotice] = useState<string | null>(null);
  const [autoUpdateEnabled, setAutoUpdateState] = useState<boolean>(
    () => loadUpdatePreferences().autoCheckEnabled,
  );
  const [dismissedVersion, setDismissedVersion] = useState<string | null>(
    () => loadUpdatePreferences().dismissedVersion,
  );
  const startupUpdateCheckedRef = useRef(false);
  const startupTimerRef = useRef<number | null>(null);
  const updateCheckSeqRef = useRef(0);
  const healthDialogRef = useRef<HTMLDialogElement>(null);
  const quickDialogRef = useRef<HTMLDialogElement>(null);
  const settingsMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const node = healthDialogRef.current;
    if (!node) return;
    if (healthDialogOpen && !node.open) {
      setFoundationNotice(null);
      setFoundationError(null);
      node.showModal();
    }
    if (!healthDialogOpen && node.open) node.close();
  }, [healthDialogOpen]);

  useEffect(() => {
    const node = quickDialogRef.current;
    if (!node) return;
    if (quickOpenKind && !node.open) node.showModal();
    if (!quickOpenKind && node.open) node.close();
  }, [quickOpenKind]);

  useEffect(() => {
    if (!settingsMenuOpen) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (settingsMenuRef.current && !settingsMenuRef.current.contains(event.target as Node)) {
        setSettingsMenuOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        setSettingsMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown, true);
    return () => {
      window.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown, true);
    };
  }, [settingsMenuOpen]);

  async function handlePickFiles() {
    if (isTauri()) {
      try {
        const selected = await open({
          title: tr("workbenchPanels.choosePortraits"),
          directory: false,
          multiple: true,
          filters: [
            {
              name: tr("workbenchPanels.portraitImages"),
              extensions: ["jpg", "jpeg", "png", "webp", "tif", "tiff", "heic", "heif", "dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2"],
            },
          ],
        });
        const list = Array.isArray(selected) ? selected : selected ? [selected] : [];
        if (list.length) onOpenFiles(list);
        return;
      } catch (error) {
        onNotice(error instanceof Error ? error.message : tr("workbenchPanels.couldNotOpenFilePicker"));
      }
    }
    setQuickInput("");
    setQuickOpenKind("files");
  }

  async function handlePickFolder() {
    if (isTauri()) {
      try {
        const folder = await open({ title: tr("workbenchPanels.openPhotoFolder"), directory: true, multiple: false });
        if (typeof folder === "string" && folder) {
          onOpenFolder(folder);
          return;
        }
        return;
      } catch (error) {
        onNotice(error instanceof Error ? error.message : tr("workbenchPanels.couldNotOpenFolderPicker"));
      }
    }
    setQuickInput("");
    setQuickOpenKind("folder");
  }

  useEffect(() => {
    if (offline || !health?.version || startupUpdateCheckedRef.current) return;
    if (!autoUpdateEnabled || !shouldRunStartupUpdateCheck()) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      startupTimerRef.current = null;
      if (cancelled || startupUpdateCheckedRef.current) return;
      startupUpdateCheckedRef.current = true;
      const seq = ++updateCheckSeqRef.current;
      setUpdateChecking(true);
      void checkAppUpdate(false)
        .then((res) => {
          if (cancelled || updateCheckSeqRef.current !== seq) return;
          setUpdateResult(res);
          if (res.checked) markStartupUpdateChecked();
        })
        .catch(() => {
          // Silent failure during automatic background check
        })
        .finally(() => {
          if (updateCheckSeqRef.current === seq) setUpdateChecking(false);
        });
    }, 1800);
    startupTimerRef.current = timer;
    return () => {
      cancelled = true;
      if (startupTimerRef.current === timer) {
        window.clearTimeout(timer);
        startupTimerRef.current = null;
      }
    };
  }, [autoUpdateEnabled, health?.version, offline]);

  async function handleManualUpdateCheck() {
    if (startupTimerRef.current !== null) {
      window.clearTimeout(startupTimerRef.current);
      startupTimerRef.current = null;
    }
    startupUpdateCheckedRef.current = true;
    const seq = ++updateCheckSeqRef.current;
    setUpdateChecking(true);
    try {
      const res = await checkAppUpdate(true);
      if (updateCheckSeqRef.current !== seq) return;
      setUpdateResult(res);
      if (res.checked) {
        markStartupUpdateChecked();
        if (res.update_available && res.latest_version) {
          dismissUpdateVersion(null);
          setDismissedVersion(null);
        }
      }
    } catch (error) {
      if (updateCheckSeqRef.current !== seq) return;
      setUpdateResult({
        current_version: health?.version || "0.1.0",
        latest_version: null,
        update_available: false,
        checked: false,
        release_name: null,
        release_url: "https://github.com/chenhaolove89/portrait-craft/releases",
        published_at: null,
        release_notes: "",
        recommended_asset_name: null,
        recommended_asset_url: null,
        recommended_asset_size_bytes: null,
        checked_at: new Date().toISOString(),
        error: error instanceof Error ? error.message : tr("workbenchPanels.updateCheckFailedCheckNetwork"),
      });
    } finally {
      if (updateCheckSeqRef.current === seq) setUpdateChecking(false);
    }
  }

  function handleToggleAutoUpdate(enabled: boolean) {
    setAutoUpdateState(enabled);
    setAutoUpdateEnabled(enabled);
  }

  function handleDismissUpdateVersion(version: string) {
    dismissUpdateVersion(version);
    setDismissedVersion(version);
  }

  async function handleInstallFoundationModels() {
    setFoundationInstalling(true);
    setFoundationError(null);
    setFoundationNotice(null);
    try {
      const res = await installFoundationModels(false);
      onRefreshHealth();
      if (res.all_installed) {
        const msg = tr("workbenchPanels.bodyAndClothingModelsInstalledApache");
        setFoundationNotice(msg);
        onNotice(msg);
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : tr("workbenchPanels.modelDownloadFailedCheckNetwork");
      setFoundationError(msg);
      onNotice(msg);
    } finally {
      setFoundationInstalling(false);
    }
  }

  const showHeaderUpdateBadge = Boolean(
    updateResult?.update_available &&
    updateResult.latest_version &&
    dismissedVersion !== updateResult.latest_version,
  );

  const localCompute = health?.compute?.local ?? {};
  const missingLocalModels = [
    localCompute.body_pose_model === false ? "pose_landmarker_full.task" : null,
    localCompute.clothing_segmentation === false ? "selfie_multiclass_256x256.tflite" : null,
  ].filter(Boolean) as string[];

  const activeMaterialOption = getGlassMaterialOption(effectiveGlassMaterial);
  const tierCode = acceleration?.hardware.active_profile.tier_code;
  const isAiDownloading = Boolean(aiDownloadSummary && aiDownloadSummary.activeCount > 0);
  const hasAiFailed = Boolean(!isAiDownloading && aiDownloadSummary && aiDownloadSummary.failedCount > 0);
  const aiDownloadPct = isAiDownloading && aiDownloadSummary
    ? Math.round(aiDownloadSummary.overallProgress * 100)
    : 0;
  const { applied: aiAppliedCount, totalTarget: aiTotalTarget } = countAppliedAccelerationSlots(
    acceleration,
    aiModels,
  );
  const aiEngineTitleText = isAiDownloading && aiDownloadSummary
    ? tr("workbenchPanels.aiModelsDownloadingClickForDetails", { activeCount: aiDownloadSummary.activeCount, aiDownloadPct })
    : hasAiFailed && aiDownloadSummary
      ? tr("workbenchPanels.downloadsFailedClickToRetryVia", { failedCount: aiDownloadSummary.failedCount })
      : acceleration
        ? tr("workbenchPanels.aiTierActive", { tierCode, name: acceleration.hardware.gpu.name, aiAppliedCount, aiTotalTarget })
        : tr("workbenchPanels.openEngineAndAiModelManager");
  const engineStarting = !offline && !health;
  const settingsBadgeTone =
    showHeaderUpdateBadge || hasAiFailed || offline
      ? "warn"
      : mobileP2pActive
        ? "online"
        : null;

  return (
    <>
      <header className="workbench-header pc-glass-l2 is-minimal">
        {/* Left: Back to Hub + Minimal Brand/Project + Icon-only Import */}
        <div className="workbench-header-left">
          {onBackToProjectHub && (
            <button
              type="button"
              className="btn btn-glass btn-icon header-back-btn"
              onClick={onBackToProjectHub}
              title={tr("workbenchPanels.saveAndReturnToProjects")}
              aria-label={tr("workbenchPanels.backToProjects")}
            >
              <ArrowLeft size={15} aria-hidden="true" />
            </button>
          )}

          <button
            type="button"
            className="workbench-brand-btn is-compact"
            onClick={() => setHealthDialogOpen(true)}
            title={
              offline
                ? tr("workbenchPanels.portraitCraftOfflineViewDiagnostics")
                : engineStarting
                  ? tr("workbenchPanels.portraitCraftStartingViewStatus")
                  : tr("workbenchPanels.portraitCraftOnlineDiagnosticsAndUpdates")
            }
            aria-label={tr("workbenchPanels.portraitCraftEngineStatus")}
          >
            <span className="workbench-mark">
              <img src="/assets/logo-mark.svg" alt="" width={22} height={22} className="workbench-mark-img" />
            </span>
            <span
              className={`header-dot ${offline ? "offline" : engineStarting ? "starting" : missingLocalModels.length ? "warn" : "online"}`}
              aria-hidden="true"
            />
          </button>

          {activeProjectName && onOpenProjectSettings && (
            <button
              type="button"
              className="workbench-project-pill"
              onClick={onOpenProjectSettings}
              title={tr("workbenchPanels.projectEditSettingsAndFolders", { activeProjectName })}
            >
              <span className="workbench-project-pill-name">{activeProjectName}</span>
            </button>
          )}

          <div className="header-quick-open is-icon-only" role="group" aria-label={tr("workbenchPanels.quickImport")}>
            <button
              type="button"
              className="btn btn-glass btn-icon"
              onClick={() => void handlePickFiles()}
              title={tr("workbenchPanels.openOneOrMorePortraits")}
              aria-label={tr("workbenchPanels.openFiles")}
            >
              <FileImage size={15} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="btn btn-glass btn-icon"
              onClick={() => void handlePickFolder()}
              title={tr("workbenchPanels.openAnEntireShoot")}
              aria-label={tr("workbenchPanels.openFolder")}
            >
              <FolderOpen size={15} aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Center: Clean Symmetrical 3-Stage Mode Switcher */}
        <div className="workbench-header-center">
          <nav className="workbench-nav" aria-label={tr("workbenchPanels.workspaceMode")}>
            {modes().map(([key, label, Icon]) => {
              const count = modeCounts?.[key];
              const showCount = modeCounts && modeCounts.library > 0 && count !== undefined;
              return (
                <button
                  type="button"
                  key={key}
                  aria-current={mode === key ? "page" : undefined}
                  onClick={() => onMode(key)}
                >
                  <Icon size={14} aria-hidden="true" />
                  <span>{label}</span>
                  {showCount && (
                    <span className={`nav-stage-count tnum ${key === "edit" && count === 0 ? "is-zero" : ""}`}>
                      {count}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Right: Minimal Icon-First Tools + Unified Settings Gear Popover + Primary Action */}
        <div className="workbench-header-actions">
          {isAiDownloading && (
            <button
              type="button"
              className="btn btn-glass btn-xs ai-engine-header-btn is-downloading"
              onClick={() => (onOpenModelCenter ? onOpenModelCenter() : setHealthDialogOpen(true))}
              title={aiEngineTitleText}
            >
              <Loader2 size={13} className="ai-spin" aria-hidden="true" />
              <span className="tnum">{tr("workbenchPanels.aiDownloading")} {aiDownloadPct}%</span>
            </button>
          )}

          {offline ? (
            <button
              type="button"
              className="btn btn-glass btn-icon header-warn-icon-btn"
              onClick={() => setHealthDialogOpen(true)}
              title={tr("workbenchPanels.engineOfflineViewDiagnostics")}
              aria-label={tr("workbenchPanels.localEngineOffline")}
            >
              <AlertTriangle size={14} aria-hidden="true" />
            </button>
          ) : engineStarting ? (
            <button
              type="button"
              className="btn btn-glass btn-xs ai-engine-header-btn"
              onClick={() => setHealthDialogOpen(true)}
              title={tr("workbenchPanels.localEngineStartingPleaseWait")}
            >
              <Loader2 size={13} className="ai-spin" aria-hidden="true" />
              <span>{tr("workbenchPanels.startingEngine")}</span>
            </button>
          ) : pendingJobs > 0 && mode !== "delivery" ? (
            <button
              type="button"
              className="btn btn-glass btn-xs job-shortcut"
              onClick={() => onMode("delivery")}
              title={tr("workbenchPanels.exportsRunningView", { pendingJobs })}
              aria-label={tr("workbenchPanels.exportsRunning", { pendingJobs })}
            >
              <Workflow size={13} aria-hidden="true" />
              <span className="tnum">{pendingJobs}</span>
            </button>
          ) : null}

          {mode === "edit" && (
            <div className="header-history-group" role="group" aria-label={tr("workbenchPanels.undoAndRedo")}>
              <button
                type="button"
                className="btn btn-glass btn-icon"
                disabled={!canUndo}
                onClick={onUndo}
                title={tr("workbenchPanels.undoCtrlZ")}
                aria-label={tr("workbenchPanels.undo")}
              >
                <Undo2 size={15} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="btn btn-glass btn-icon"
                disabled={!canRedo}
                onClick={onRedo}
                title={tr("workbenchPanels.redoCtrlY")}
                aria-label={tr("workbenchPanels.redo")}
              >
                <Redo2 size={15} aria-hidden="true" />
              </button>
            </div>
          )}

          {mode === "edit" && onOpenSync && (
            <button
              type="button"
              className={`btn btn-glass btn-icon header-sync-icon-btn ${syncCount > 0 ? "has-targets" : ""}`}
              disabled={syncCount < 1}
              onClick={onOpenSync}
              title={syncCount > 0 ? tr("workbenchPanels.syncSettingsToSelectedPhotos", { syncCount }) : tr("workbenchPanels.selectMultiplePhotosInTheStrip")}
              aria-label={tr("workbenchPanels.syncSettings", { value: syncCount > 0 ? ` (${syncCount})` : "" })}
            >
              <Copy size={14} aria-hidden="true" />
              {syncCount > 0 && <span className="header-icon-badge tnum">{syncCount}</span>}
            </button>
          )}

          <button
            type="button"
            className={`btn btn-glass btn-icon assistant-toggle ${assistantOpen ? "is-active" : ""}`}
            aria-pressed={assistantOpen}
            aria-controls="workbench-assistant"
            aria-label={tr("projectHubView.aiAssistant")}
            title={tr("projectHubView.aiAssistant")}
            onClick={onToggleAssistant}
          >
            <Sparkles size={15} aria-hidden="true" />
          </button>

          {/* Consolidated Settings Gear Popover */}
          <div className="header-settings-anchor" ref={settingsMenuRef}>
            <button
              type="button"
              className={`btn btn-glass btn-icon header-settings-btn ${settingsMenuOpen ? "is-open" : ""}`}
              aria-haspopup="menu"
              aria-expanded={settingsMenuOpen}
              aria-label={tr("workbenchPanels.settingsAndSystemTools")}
              title={tr("appSettingsDialog.settings")}
              onClick={() => setSettingsMenuOpen((open) => !open)}
            >
              <Settings size={15} aria-hidden="true" />
              {settingsBadgeTone && (
                <span className={`header-settings-dot tone-${settingsBadgeTone}`} aria-hidden="true" />
              )}
            </button>

            <div
              className="header-settings-popover pc-glass-l2"
              role="menu"
              aria-label={tr("workbenchPanels.workspaceSettings")}
              hidden={!settingsMenuOpen}
            >
              <div className="settings-menu-section">
                <div className="settings-menu-label">
                  <Droplets size={12} aria-hidden="true" />
                  <span>{tr("workbenchPanels.appearance")} {activeMaterialOption.shortLabel}</span>
                  {reducedTransparency && <small>{tr("workbenchPanels.reducedTransparency")}</small>}
                </div>
                <div className="settings-material-pills" role="group" aria-label={tr("appSettingsDialog.interfaceMaterial")}>
                  {GLASS_MATERIAL_OPTIONS.map((option) => {
                    const selected = glassMaterial === option.mode;
                    const effectiveSelected = effectiveGlassMaterial === option.mode;
                    return (
                      <button
                        key={option.mode}
                        type="button"
                        role="menuitemradio"
                        aria-checked={selected}
                        data-glass-choice={option.mode}
                        className={`settings-material-pill ${effectiveSelected ? "is-active" : ""}`}
                        title={option.description}
                        onClick={() => onChangeGlassMaterial(option.mode)}
                      >
                        {selected && <Check size={11} aria-hidden="true" />}
                        <span>{option.shortLabel}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="settings-menu-divider" />

              {onOpenAppSettings ? (
                <button
                  type="button"
                  role="menuitem"
                  className="settings-menu-row"
                  onClick={() => {
                    setSettingsMenuOpen(false);
                    if (showHeaderUpdateBadge && updateResult?.latest_version) {
                      onOpenAppSettings("updates");
                    } else if (offline) {
                      onOpenAppSettings("engine");
                    } else {
                      onOpenAppSettings("general");
                    }
                  }}
                >
                  <Settings size={14} aria-hidden="true" />
                  <span className="settings-menu-row-text">{tr("workbenchPanels.preferences")}</span>
                  <span className="settings-menu-row-meta">
                    {showHeaderUpdateBadge && updateResult?.latest_version ? (
                      <span className="settings-update-tag">
                        <ArrowUpCircle size={11} aria-hidden="true" /> v{updateResult.latest_version}
                      </span>
                    ) : offline ? (
                      <span className="settings-offline-tag">{tr("workbenchPanels.engineOffline")}</span>
                    ) : null}
                  </span>
                </button>
              ) : (
                <button
                  type="button"
                  role="menuitem"
                  className="settings-menu-row"
                  onClick={() => {
                    setSettingsMenuOpen(false);
                    setHealthDialogOpen(true);
                  }}
                >
                  <Activity size={14} aria-hidden="true" />
                  <span className="settings-menu-row-text">{tr("workbenchPanels.diagnostics")}</span>
                  <span className="settings-menu-row-meta">
                    {offline ? <span className="settings-offline-tag">{tr("communityPlazaView.offline")}</span> : tr("workbenchPanels.ok")}
                  </span>
                </button>
              )}

              <button
                type="button"
                role="menuitem"
                className={`settings-menu-row ${hasAiFailed ? "is-warn" : ""}`}
                title={aiEngineTitleText}
                onClick={() => {
                  setSettingsMenuOpen(false);
                  if (onOpenModelCenter) onOpenModelCenter();
                  else setHealthDialogOpen(true);
                }}
              >
                {isAiDownloading ? (
                  <Loader2 size={14} className="ai-spin" aria-hidden="true" />
                ) : (
                  <Cpu size={14} aria-hidden="true" />
                )}
                <span className="settings-menu-row-text">{tr("aiModelCenterDialog.modelManager")}</span>
                <span className="settings-menu-row-meta tnum">
                  {isAiDownloading
                    ? tr("aiModelCenterDialog.downloading4", { dlPct: aiDownloadPct })
                    : hasAiFailed
                      ? tr("workbenchPanels.downloadIssue")
                      : acceleration
                        ? `AI ${tierCode}${aiAppliedCount > 0 ? ` · ${aiAppliedCount}/${aiTotalTarget}` : ""}`
                        : tr("aiModelCenterDialog.manage")}
                </span>
              </button>

              {onOpenMobileP2p && (
                <button
                  type="button"
                  role="menuitem"
                  className="settings-menu-row"
                  onClick={() => {
                    setSettingsMenuOpen(false);
                    onOpenMobileP2p();
                  }}
                >
                  <Smartphone size={14} aria-hidden="true" />
                  <span className="settings-menu-row-text">{tr("appSettingsDialog.mobileLink")}</span>
                  <span className="settings-menu-row-meta">
                    {mobileP2pActive ? (
                      <>
                        <span className="mobile-p2p-live-dot" aria-hidden="true" />
                        <span>{tr("appSettingsDialog.connected")}</span>
                      </>
                    ) : (
                      <span>{tr("workbenchPanels.pair")}</span>
                    )}
                  </span>
                </button>
              )}

              <button
                type="button"
                role="menuitem"
                className="settings-menu-row"
                onClick={() => {
                  setSettingsMenuOpen(false);
                  onOpenShortcuts();
                }}
              >
                <Keyboard size={14} aria-hidden="true" />
                <span className="settings-menu-row-text">{tr("appSettingsDialog.keyboardShortcuts")}</span>
                <span className="settings-menu-row-meta">?</span>
              </button>

              {activeProjectName && onOpenProjectSettings && (
                <>
                  <div className="settings-menu-divider" />
                  <button
                    type="button"
                    role="menuitem"
                    className="settings-menu-row"
                    onClick={() => {
                      setSettingsMenuOpen(false);
                      onOpenProjectSettings();
                    }}
                  >
                    <Settings2 size={14} aria-hidden="true" />
                    <span className="settings-menu-row-text">{tr("appSettingsDialog.projectSettings")}</span>
                    <span className="settings-menu-row-meta">{activeProjectName}</span>
                  </button>
                </>
              )}

              {currentFileLabel && (
                <>
                  <div className="settings-menu-divider" />
                  <div className="settings-file-footer" title={currentFileLabel}>
                    <strong className="settings-file-name">
                      {mode === "edit" && roiStatusLabel && (
                        <span className={`header-roi-dot tone-${roiStatusTone}`} aria-hidden="true" />
                      )}
                      {currentFileLabel}
                    </strong>
                    <span className="settings-file-specs tnum">
                      {[
                        resolutionLabel,
                        colorSpaceLabel,
                        facesCount > 0 ? tr("workbenchPanels.people", { facesCount }) : null,
                        mode === "edit" ? roiStatusLabel : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </div>
                </>
              )}
            </div>
          </div>

          {action}
        </div>
      </header>

      {healthDialogOpen && (
        <dialog
          ref={healthDialogRef}
          className="health-dialog pc-glass-dialog"
          aria-labelledby="health-dialog-title"
          {...({ closedby: "any" } as Record<string, unknown>)}
          onKeyDown={(event) => event.stopPropagation()}
          onClose={() => setHealthDialogOpen(false)}
          onCancel={(event) => { event.preventDefault(); setHealthDialogOpen(false); }}
        >
          <div className="health-dialog-shell">
            <header className="health-dialog-header">
              <div className="health-dialog-title">
                <Activity size={17} className="accent-icon" aria-hidden="true" />
                <h1 id="health-dialog-title">{tr("workbenchPanels.diagnostics")}</h1>
              </div>
              <button
                type="button"
                className="btn btn-glass btn-icon"
                onClick={() => setHealthDialogOpen(false)}
                aria-label={tr("workbenchPanels.closeDiagnostics")}
              >
                <X size={15} aria-hidden="true" />
              </button>
            </header>

            {healthError ? (
              <div className="health-alert is-error">
                <AlertTriangle size={16} aria-hidden="true" />
                <div>
                  <strong>{tr("workbenchPanels.engineDisconnected")}</strong>
                  <p>{healthError}</p>
                  <code>cd backend && uv run portrait-craft doctor</code>
                </div>
              </div>
            ) : health ? (
              <div className="health-grid">
                <div className="health-summary-row">
                  <span className="health-badge is-ok"><CheckCircle2 size={13} aria-hidden="true" /> API v{health.version} {tr("communityPlazaView.online")}</span>
                  <span className="health-badge">{health.mcp.tool_count} {tr("workbenchPanels.mcpToolsAvailable")}</span>
                </div>

                <div className="health-tool-list">
                  {[
                    ...(health.tools.rawpy ? [health.tools.rawpy] : []),
                    health.tools.photocraft,
                    health.tools.darktable,
                    health.tools.lightcraft,
                  ].map((tool) => (
                    <div key={tool.tool} className="health-tool-row">
                      <span>{tool.tool}</span>
                      <span className={tool.available ? "is-ok" : "is-warn"}>
                        {tool.available ? (tool.version || tr("appSettingsDialog.available2")) : tr("appSettingsDialog.notDetected")}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="health-model-box">
                  <strong>{tr("workbenchPanels.localModelCheck")}</strong>
                  {missingLocalModels.length ? (
                    <div className="health-foundation-missing">
                      <p className="health-hint-warn">
                        {tr("workbenchPanels.missingModels")} {missingLocalModels.join("、")}{tr("workbenchPanels.bodyNeckHeightAndClothingCrease")}
                      </p>
                      <button
                        type="button"
                        className="btn btn-accent btn-xs"
                        disabled={foundationInstalling}
                        onClick={() => void handleInstallFoundationModels()}
                      >
                        {foundationInstalling ? tr("workbenchPanels.downloadingAndVerifyingSha256") : tr("workbenchPanels.installCoreModels25MbApache")}
                      </button>
                      {foundationError && <p className="health-hint-warn" role="alert">{foundationError}</p>}
                    </div>
                  ) : (
                    <p className="health-hint-ok">{tr("workbenchPanels.skinPoseAndClothingModelsReady")}</p>
                  )}
                  {foundationNotice && (
                    <p className="health-hint-ok" role="status" aria-live="polite">{foundationNotice}</p>
                  )}
                </div>

                <UpdateCheckSection
                  currentVersion={health.version}
                  updateResult={updateResult}
                  checking={updateChecking}
                  autoCheckEnabled={autoUpdateEnabled}
                  dismissedVersion={dismissedVersion}
                  onToggleAutoCheck={handleToggleAutoUpdate}
                  onCheckNow={() => void handleManualUpdateCheck()}
                  onDismissVersion={handleDismissUpdateVersion}
                  onNotice={onNotice}
                />
              </div>
            ) : (
              <p className="field-hint">{tr("workbenchPanels.readingEngineDiagnostics")}</p>
            )}

            <footer className="health-dialog-footer">
              {onOpenModelCenter && (
                <button
                  type="button"
                  className="btn btn-glass"
                  onClick={() => {
                    setHealthDialogOpen(false);
                    onOpenModelCenter();
                  }}
                >
                  <Cpu size={14} aria-hidden="true" /> {tr("workbenchPanels.aiEngineAndModelManager")}
                </button>
              )}
              <button type="button" className="btn btn-glass" onClick={onRefreshHealth}>
                <RefreshCw size={14} aria-hidden="true" /> {tr("workbenchPanels.checkAgain")}
              </button>
              <button type="button" className="btn btn-glass-accent" onClick={() => setHealthDialogOpen(false)}>
                {tr("firstRunModelSetupDialog.close")}
              </button>
            </footer>
          </div>
        </dialog>
      )}

      {quickOpenKind && (
        <dialog
          ref={quickDialogRef}
          className="quick-open-dialog pc-glass-dialog"
          aria-labelledby="quick-open-title"
          {...({ closedby: "any" } as Record<string, unknown>)}
          onKeyDown={(event) => event.stopPropagation()}
          onClose={() => setQuickOpenKind(null)}
          onCancel={(event) => { event.preventDefault(); setQuickOpenKind(null); }}
        >
          <form
            className="quick-open-form"
            onSubmit={(event) => {
              event.preventDefault();
              const trimmed = quickInput.trim();
              if (!trimmed) return;
              if (quickOpenKind === "folder") {
                onOpenFolder(trimmed.replace(/^"(.*)"$/, "$1"));
              } else {
                const paths = trimmed
                  .split(/\r?\n/)
                  .map((line) => line.trim().replace(/^"(.*)"$/, "$1"))
                  .filter(Boolean);
                if (paths.length) onOpenFiles(paths);
              }
              setQuickOpenKind(null);
            }}
          >
            <header className="health-dialog-header">
              <h1 id="quick-open-title">
                {quickOpenKind === "folder" ? tr("workbenchPanels.enterFolderPath") : tr("workbenchPanels.enterPhotoPaths")}
              </h1>
              <button
                type="button"
                className="btn btn-glass btn-icon"
                onClick={() => setQuickOpenKind(null)}
                aria-label={tr("workbenchPanels.closeWindow")}
              >
                <X size={15} aria-hidden="true" />
              </button>
            </header>
            <label className="field">
              <span>{quickOpenKind === "folder" ? tr("workbenchPanels.fullLocalFolderPath") : tr("workbenchPanels.localPhotosOnePerLine")}</span>
              {quickOpenKind === "folder" ? (
                <input
                  type="text"
                  value={quickInput}
                  placeholder="D:\Photos\PortraitSession…"
                  onChange={(event) => setQuickInput(event.target.value)}
                  autoFocus
                />
              ) : (
                <textarea
                  rows={4}
                  value={quickInput}
                  placeholder={tr("workbenchPanels.pasteOnePathPerLine")}
                  onChange={(event) => setQuickInput(event.target.value)}
                  autoFocus
                />
              )}
            </label>
            <footer className="health-dialog-footer">
              <button type="button" className="btn btn-glass" onClick={() => setQuickOpenKind(null)}>
                {tr("aiModelCenterDialog.cancel")}
              </button>
              <button type="submit" className="btn btn-primary" disabled={!quickInput.trim()}>
                {tr("workbenchPanels.loadWorkspace")}
              </button>
            </footer>
          </form>
        </dialog>
      )}
    </>
  );
}

interface FolderFieldProps {
  label: string;
  value: string;
  placeholder: string;
  disabled?: boolean;
  onChange: (path: string) => void;
  onNotice: (message: string) => void;
}

function FolderField({ label, value, placeholder, disabled, onChange, onNotice }: FolderFieldProps) {
  const [choosing, setChoosing] = useState(false);

  async function pickFolder() {
    setChoosing(true);
    try {
      const directory = await open({ title: label, directory: true, multiple: false });
      if (directory) onChange(directory);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : tr("workbenchPanels.couldNotOpenFolderPicker"));
    } finally {
      setChoosing(false);
    }
  }

  return (
    <div className="folder-field">
      <label className="field">
        <span>{label}</span>
        <input type="text" value={value} title={value} placeholder={placeholder} disabled={disabled || choosing}
          onChange={(event) => onChange(event.target.value)} />
      </label>
      {isTauri() && <button type="button" className="btn btn-glass btn-icon"
        title={tr("workbenchPanels.browse", { label })} aria-label={tr("workbenchPanels.browse", { label })} disabled={disabled || choosing}
        onClick={() => void pickFolder()}><FolderOpen size={15} aria-hidden="true" /></button>}
    </div>
  );
}

interface GalleryInspectorProps {
  inputDir: string;
  recursive: boolean;
  inspecting: boolean;
  photo?: FolderInspection["images"][number];
  analysis?: PhotoCullAnalysis;
  burstGroup?: BurstGroup;
  aiAnalyzing?: boolean;
  isManualBest?: boolean;
  isAiDismissed?: boolean;
  onRunAiCull?: () => void;
  onSetManualBest?: () => void;
  onDismissAi?: () => void;
  onRestoreAi?: () => void;
  onSplitFromGroup?: () => void;
  outputDir?: string;
  onEyeSwapCreated?: (newPath: string) => void;
  onInspect: (path: string, recursive: boolean) => void;
  onNotice: (message: string) => void;
  children: ReactNode;
}

export function GalleryInspector({
  inputDir,
  recursive,
  inspecting,
  photo,
  analysis,
  burstGroup,
  aiAnalyzing = false,
  isManualBest = false,
  isAiDismissed = false,
  onRunAiCull,
  onSetManualBest,
  onDismissAi,
  onRestoreAi,
  onSplitFromGroup,
  outputDir: _outputDir,
  onEyeSwapCreated,
  onInspect,
  onNotice,
  children,
}: GalleryInspectorProps) {
  const [path, setPath] = useState(inputDir);
  const [subfolders, setSubfolders] = useState(recursive);
  const [swapBusy, setSwapBusy] = useState(false);
  const [swapRegion, setSwapRegion] = useState<"eyes_only" | "full_face">("eyes_only");
  const swapAbortRef = useRef<AbortController | null>(null);
  const latestSwapRef = useRef({ inputDir, photoPath: photo?.path, onNotice, onEyeSwapCreated });
  latestSwapRef.current = { inputDir, photoPath: photo?.path, onNotice, onEyeSwapCreated };
  useEffect(() => setPath(inputDir), [inputDir]);
  useEffect(() => setSubfolders(recursive), [recursive]);

  useEffect(() => {
    return () => {
      swapAbortRef.current?.abort();
      swapAbortRef.current = null;
      setSwapBusy(false);
    };
  }, [inputDir, photo?.path]);

  const MAX_EYE_SWAP_DONORS = 24;
  const donorPaths = burstGroup && photo
    ? Array.from(
        new Set([
          ...(burstGroup.best_path ? [burstGroup.best_path] : []),
          ...(burstGroup.backup_paths ?? []),
          ...burstGroup.photo_paths,
        ]),
      )
        .filter((p) => p !== photo.path)
        .slice(0, MAX_EYE_SWAP_DONORS)
    : [];

  async function handleRunBurstEyeSwap() {
    if (!photo || donorPaths.length === 0 || swapBusy) return;
    const reqDir = inputDir;
    const reqPhotoPath = photo.path;
    swapAbortRef.current?.abort();
    const controller = new AbortController();
    swapAbortRef.current = controller;
    setSwapBusy(true);
    try {
      const res = await swapBurstOpenEyes(
        {
          target_path: reqPhotoPath,
          donor_paths: donorPaths,
          output_dir: null,
          region_mode: swapRegion,
          allow_already_open: !analysis?.has_closed_eye && !analysis?.has_awkward_mouth,
        },
        controller.signal,
      );
      const latest = latestSwapRef.current;
      if (controller.signal.aborted || latest.inputDir !== reqDir) return;
      latest.onNotice(res.message);
      if (res.output_path) {
        latest.onEyeSwapCreated?.(res.output_path);
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      latestSwapRef.current.onNotice(err instanceof Error ? err.message : tr("workbenchPanels.eyeReplacementFailedRetry"));
    } finally {
      if (swapAbortRef.current === controller) {
        swapAbortRef.current = null;
        setSwapBusy(false);
      }
    }
  }

  return (
    <div className="inspector-stack">
      {photo && (
        <div className="panel-section">
          <EyeLoupePanel
            photoPath={photo.path}
            filename={photo.filename}
            analysis={analysis}
            group={burstGroup}
            analyzing={aiAnalyzing}
            isManualBest={isManualBest}
            isAiDismissed={isAiDismissed}
            onRunAiCull={onRunAiCull}
            onSetManualBest={onSetManualBest}
            onDismissAi={onDismissAi}
            onRestoreAi={onRestoreAi}
            onSplitFromGroup={onSplitFromGroup}
          />
          {donorPaths.length > 0 && (
            <div
              className="health-model-box"
              style={{ marginTop: "10px", padding: "10px 12px" }}
              aria-label={tr("workbenchPanels.openEyesInGroupBursts")}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                <strong style={{ fontSize: "12.5px" }}>
                  <Sparkles size={12} style={{ verticalAlign: "-1px", marginRight: "4px" }} />
                  {tr("workbenchPanels.fixBlinksInGroupShots")}
                </strong>
                <select
                  aria-label={tr("workbenchPanels.blendArea")}
                  value={swapRegion}
                  onChange={(e) => setSwapRegion(e.target.value as "eyes_only" | "full_face")}
                  style={{ fontSize: "11.5px", padding: "2px 6px" }}
                >
                  <option value="eyes_only">{tr("workbenchPanels.eyesAndBrowOnly")}</option>
                  <option value="full_face">{tr("workbenchPanels.fullExpressionWithMouth")}</option>
                </select>
              </div>
              <p className="empty-muted" style={{ fontSize: "11.5px", margin: "5px 0 8px" }}>
                {analysis?.has_closed_eye
                  ? tr("workbenchPanels.blinkDetectedMatchThisPersonS", { count: donorPaths.length })
                  : tr("workbenchPanels.createASeparateCopyUsingThis", { count: donorPaths.length })}
              </p>
              <button
                type="button"
                className="btn btn-accent btn-xs"
                disabled={swapBusy}
                onClick={() => void handleRunBurstEyeSwap()}
              >
                {swapBusy ? <Loader2 size={12} className="ai-spin" /> : <Sparkles size={12} />}
                <span>{swapBusy ? tr("workbenchPanels.matchingFacesAndBlending") : tr("workbenchPanels.createOpenEyeCopy")}</span>
              </button>
            </div>
          )}
        </div>
      )}
      {photo && (
        <CollapsibleDetails
          className="panel-section inspector-details gallery-selection"
          autoOpen={!analysis}
          summary={
            <>
              <span>{tr("workbenchPanels.currentPreview")}</span>
              <span className="gallery-selection-summary-name">{photo.filename}</span>
            </>
          }
        >
          <div className="gallery-selection-photo"><PhotoThumbnail path={photo.path} edge={640} /></div>
          <div className="gallery-selection-name" title={photo.path}>{photo.filename}</div>
        </CollapsibleDetails>
      )}
      <CollapsibleDetails
        className="panel-section inspector-details"
        autoOpen={!photo}
        summary={tr("workbenchPanels.importPhotos")}
      >
        <form className="folder-form" onSubmit={(event) => {
          event.preventDefault();
          onInspect(path, subfolders);
        }}>
          <FolderField label={tr("workbenchPanels.photoFolder")} value={path} placeholder={tr("workbenchPanels.enterOrPasteFolderPath")}
            onChange={setPath} onNotice={onNotice} disabled={inspecting} />
          <div className="folder-actions">
            <label className="inline-check">
              <input type="checkbox" checked={subfolders} disabled={inspecting}
                onChange={(event) => setSubfolders(event.target.checked)} /> {tr("tetherPanel.includeSubfolders")}
            </label>
            <button type="submit" className="btn btn-glass-accent" disabled={!path.trim() || inspecting}>
              <FolderOpen size={14} aria-hidden="true" />{inspecting ? tr("workbenchPanels.loading") : tr("workbenchPanels.loadLibrary")}
            </button>
          </div>
        </form>
      </CollapsibleDetails>
      <div className="panel-section inspector-details">{children}</div>
    </div>
  );
}

interface DeliveryInspectorProps {
  outputDir: string;
  onOutputDir: (path: string) => void;
  computeMode: ComputeMode;
  onComputeMode: (mode: ComputeMode) => void;
  recipe: WorkbenchRecipe;
  onRecipe: (recipe: WorkbenchRecipe, label?: HistoryLabel) => void;
  currentPhotoPath?: string;
  previewItems?: readonly FilenamePreviewInput[];
  sessionToneConsistency?: boolean;
  onSessionToneConsistency?: (enabled: boolean) => void;
  sessionExposureWbSync?: boolean;
  onSessionExposureWbSync?: (enabled: boolean) => void;
  canRunBatch: boolean;
  isSubmitting: boolean;
  onRunBatch: () => void;
  onNotice: (message: string) => void;
}

export function DeliveryInspector({
  outputDir, onOutputDir, computeMode, onComputeMode, recipe, onRecipe,
  currentPhotoPath = "",
  previewItems = [],
  sessionToneConsistency = false, onSessionToneConsistency,
  sessionExposureWbSync = false, onSessionExposureWbSync,
  canRunBatch, isSubmitting, onRunBatch, onNotice,
}: DeliveryInspectorProps) {
  return (
    <div className="inspector-stack">
      <section className="panel-section">
        <div className="section-header-row">
          <h2 className="inspector-title">{tr("app.exportSettings")}</h2>
        </div>
        <FolderField label={tr("workbenchPanels.outputFolder")} value={outputDir} placeholder={tr("workbenchPanels.enterOrPasteOutputPath")}
          onChange={onOutputDir} onNotice={onNotice} />
        <ExportSettings recipe={recipe} onChange={onRecipe} />
      </section>

      <DeliveryArtFrameCard
        recipe={recipe}
        onRecipe={onRecipe}
        currentPhotoPath={currentPhotoPath}
        outputDir={outputDir}
        onNotice={onNotice}
      />

      <DeliveryWatermarkNamingCard
        recipe={recipe}
        onRecipe={onRecipe}
        previewItems={previewItems}
        onNotice={onNotice}
      />

      <details className="panel-section inspector-details" open>
        <summary>{tr("workbenchPanels.computeAndBatch")}</summary>
        <div className="compute-toggle" role="group" aria-label={tr("workbenchPanels.processingMode")}>
          <button type="button" className={`compute-btn ${computeMode === "local" ? "active" : ""}`}
            aria-pressed={computeMode === "local"} onClick={() => onComputeMode("local")}><Cpu size={14} aria-hidden="true" /> {tr("workbenchPanels.localEngine")}</button>
          <button type="button" className={`compute-btn ${computeMode === "hybrid" ? "active" : ""}`}
            aria-pressed={computeMode === "hybrid"} onClick={() => onComputeMode("hybrid")}><Sparkles size={14} aria-hidden="true" /> {tr("workbenchPanels.autoHybrid")}</button>
          <button type="button" className={`compute-btn ${computeMode === "cloud" ? "active" : ""}`}
            aria-pressed={computeMode === "cloud"} onClick={() => onComputeMode("cloud")}><Cloud size={14} aria-hidden="true" /> {tr("workbenchPanels.cloudNode")}</button>
        </div>
        {onSessionToneConsistency && (
          <label className="geometry-toggle delivery-consistency-toggle">
            <input
              type="checkbox"
              checked={sessionToneConsistency}
              onChange={(event) => onSessionToneConsistency(event.target.checked)}
            />
            {tr("workbenchPanels.matchSkinTonesPerPersonAcross")}
          </label>
        )}
        {onSessionExposureWbSync && (
          <label className="geometry-toggle delivery-consistency-toggle">
            <input
              type="checkbox"
              checked={sessionExposureWbSync}
              onChange={(event) => onSessionExposureWbSync(event.target.checked)}
            />
            {tr("workbenchPanels.matchExposureAndWhiteBalanceAcross")}
          </label>
        )}
        <button type="button" className="btn btn-primary btn-run" disabled={!canRunBatch || isSubmitting}
          onClick={onRunBatch}><Upload size={14} aria-hidden="true" />{tr("workbenchPanels.batchExport")}</button>
      </details>
    </div>
  );
}

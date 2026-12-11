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
  Settings2,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Undo2,
  Upload,
  Workflow,
  X,
} from "lucide-react";
import { checkAppUpdate, installFoundationModels } from "../services/client";
import { countAppliedAccelerationSlots } from "../services/aiModelStatus";
import type { AIDownloadSummary } from "../services/aiModelStatus";
import {
  GLASS_MATERIAL_OPTIONS,
  getGlassMaterialOption,
} from "../services/glassMaterial";
import type { GlassMaterialMode } from "../services/glassMaterial";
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
import { ExportSettings } from "./EditWorkbench";
import { EyeLoupePanel } from "./EyeLoupePanel";
import { PhotoThumbnail } from "./PhotoLibrary";
import { UpdateCheckSection } from "./UpdateCheckSection";
import type {
  AccelerationStatus,
  BurstGroup,
  ComputeMode,
  FolderInspection,
  HealthReport,
  PhotoCullAnalysis,
  UpdateCheckResult,
  WorkbenchRecipe,
} from "../types/api";

export type WorkbenchMode = "library" | "edit" | "delivery";

const MODES = [
  ["library", "图库", LayoutGrid],
  ["edit", "精修", SlidersHorizontal],
  ["delivery", "交付", PackageCheck],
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
  aiDownloadSummary?: AIDownloadSummary | null;
  onOpenModelCenter?: () => void;
  mobileP2pActive?: boolean;
  onOpenMobileP2p?: () => void;
  activeProjectName?: string;
  onBackToProjectHub?: () => void;
  onOpenProjectSettings?: () => void;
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
  aiDownloadSummary = null,
  onOpenModelCenter,
  mobileP2pActive = false,
  onOpenMobileP2p,
  activeProjectName,
  onBackToProjectHub,
  onOpenProjectSettings,
  action,
}: WorkbenchHeaderProps) {
  const [healthDialogOpen, setHealthDialogOpen] = useState(false);
  const [quickOpenKind, setQuickOpenKind] = useState<"files" | "folder" | null>(null);
  const [quickInput, setQuickInput] = useState("");
  const [materialMenuOpen, setMaterialMenuOpen] = useState(false);
  const [updateResult, setUpdateResult] = useState<UpdateCheckResult | null>(null);
  const [updateChecking, setUpdateChecking] = useState(false);
  const [foundationInstalling, setFoundationInstalling] = useState(false);
  const [foundationError, setFoundationError] = useState<string | null>(null);
  const [autoUpdateEnabled, setAutoUpdateState] = useState<boolean>(
    () => loadUpdatePreferences().autoCheckEnabled,
  );
  const [dismissedVersion, setDismissedVersion] = useState<string | null>(
    () => loadUpdatePreferences().dismissedVersion,
  );
  const startupUpdateCheckedRef = useRef(false);
  const healthDialogRef = useRef<HTMLDialogElement>(null);
  const quickDialogRef = useRef<HTMLDialogElement>(null);
  const materialMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const node = healthDialogRef.current;
    if (!node) return;
    if (healthDialogOpen && !node.open) node.showModal();
    if (!healthDialogOpen && node.open) node.close();
  }, [healthDialogOpen]);

  useEffect(() => {
    const node = quickDialogRef.current;
    if (!node) return;
    if (quickOpenKind && !node.open) node.showModal();
    if (!quickOpenKind && node.open) node.close();
  }, [quickOpenKind]);

  useEffect(() => {
    if (!materialMenuOpen) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (materialMenuRef.current && !materialMenuRef.current.contains(event.target as Node)) {
        setMaterialMenuOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMaterialMenuOpen(false);
    };
    window.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [materialMenuOpen]);

  async function handlePickFiles() {
    if (isTauri()) {
      try {
        const selected = await open({
          title: "选择人像照片",
          directory: false,
          multiple: true,
          filters: [
            {
              name: "人像图像",
              extensions: ["jpg", "jpeg", "png", "webp", "tif", "tiff", "heic", "heif", "dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2"],
            },
          ],
        });
        const list = Array.isArray(selected) ? selected : selected ? [selected] : [];
        if (list.length) onOpenFiles(list);
        return;
      } catch (error) {
        onNotice(error instanceof Error ? error.message : "无法打开文件选择窗口。");
      }
    }
    setQuickInput("");
    setQuickOpenKind("files");
  }

  async function handlePickFolder() {
    if (isTauri()) {
      try {
        const folder = await open({ title: "打开照片文件夹", directory: true, multiple: false });
        if (typeof folder === "string" && folder) {
          onOpenFolder(folder);
          return;
        }
        return;
      } catch (error) {
        onNotice(error instanceof Error ? error.message : "无法打开文件夹选择窗口。");
      }
    }
    setQuickInput("");
    setQuickOpenKind("folder");
  }

  useEffect(() => {
    if (offline || !health?.version || startupUpdateCheckedRef.current) return;
    if (!autoUpdateEnabled || !shouldRunStartupUpdateCheck()) return;
    startupUpdateCheckedRef.current = true;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      setUpdateChecking(true);
      void checkAppUpdate(false)
        .then((res) => {
          if (cancelled) return;
          setUpdateResult(res);
          if (res.checked) markStartupUpdateChecked();
        })
        .catch(() => {
          // Silent failure during automatic background check
        })
        .finally(() => {
          if (!cancelled) setUpdateChecking(false);
        });
    }, 1800);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [autoUpdateEnabled, health?.version, offline]);

  async function handleManualUpdateCheck() {
    setUpdateChecking(true);
    try {
      const res = await checkAppUpdate(true);
      setUpdateResult(res);
      if (res.checked) {
        markStartupUpdateChecked();
        if (res.update_available && res.latest_version) {
          dismissUpdateVersion(null);
          setDismissedVersion(null);
        }
      }
    } catch (error) {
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
        error: error instanceof Error ? error.message : "检查更新失败，请检查网络连接",
      });
    } finally {
      setUpdateChecking(false);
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
    try {
      const res = await installFoundationModels(false);
      onRefreshHealth();
      if (res.all_installed) {
        onNotice("已成功下载安装美体/衣物基础模型（Apache-2.0），全身美体与衣物功能已立即解锁。");
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : "基础模型下载失败，请检查网络连接";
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

  return (
    <>
      <header className="workbench-header pc-glass-l2">
        <div className="workbench-header-left">
          {onBackToProjectHub && (
            <button
              type="button"
              className="workbench-project-pill"
              onClick={onBackToProjectHub}
              title="保存并返回项目中心"
            >
              <ArrowLeft size={13} aria-hidden="true" />
              <span>项目</span>
            </button>
          )}
          {activeProjectName && onOpenProjectSettings && (
            <button
              type="button"
              className="workbench-project-pill"
              onClick={onOpenProjectSettings}
              title={`当前项目：${activeProjectName}（点击编辑项目设置与目录）`}
            >
              <span className="workbench-project-pill-name">{activeProjectName}</span>
              <Settings2 size={12} aria-hidden="true" />
            </button>
          )}
          <button
            type="button"
            className="workbench-brand-btn"
            onClick={() => setHealthDialogOpen(true)}
            title={offline ? "引擎未连接 · 点击查看诊断" : "查看引擎与模型健康状态"}
          >
            <span className="workbench-mark">
              <img src="/assets/logo-mark.svg" alt="" width={24} height={24} className="workbench-mark-img" />
            </span>
            <span className="brand-name" translate="no">Portrait<strong>Craft</strong></span>
            <span className="brand-tier" translate="no">STUDIO</span>
            <span
              className={`header-dot ${offline ? "offline" : missingLocalModels.length ? "warn" : "online"}`}
              aria-hidden="true"
            />
          </button>

          <nav className="workbench-nav" aria-label="工作模式">
            {MODES.map(([key, label, Icon]) => (
              <button
                type="button"
                key={key}
                aria-current={mode === key ? "page" : undefined}
                onClick={() => onMode(key)}
              >
                <Icon size={13} aria-hidden="true" />
                <span>{label}</span>
              </button>
            ))}
          </nav>

          <div className="header-quick-open" role="group" aria-label="快速导入">
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => void handlePickFiles()}
              title="打开单张或多张人像文件"
            >
              <FileImage size={13} aria-hidden="true" /><span>打开文件</span>
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => void handlePickFolder()}
              title="打开整个拍摄文件夹"
            >
              <FolderOpen size={13} aria-hidden="true" /><span>打开文件夹</span>
            </button>
          </div>
        </div>

        <div className="workbench-header-center">
          {currentFileLabel ? (
            <div className="header-file-meta" title={currentFileLabel}>
              <span className="header-file-name">{currentFileLabel}</span>
              {resolutionLabel && <span className="header-meta-sep" aria-hidden="true" />}
              {resolutionLabel && <span className="header-meta-item tnum">{resolutionLabel}</span>}
              {colorSpaceLabel && <span className="header-meta-sep" aria-hidden="true" />}
              {colorSpaceLabel && <span className="header-meta-item">{colorSpaceLabel}</span>}
              {facesCount > 0 && <span className="header-meta-sep header-meta-extra" aria-hidden="true" />}
              {facesCount > 0 && <span className="header-meta-item header-meta-extra tnum">{facesCount} 人</span>}
              {roiStatusLabel && mode === "edit" && (
                <>
                  <span className="header-meta-sep header-meta-extra" aria-hidden="true" />
                  <span className={`header-roi-badge tone-${roiStatusTone}`}>
                    <span className="roi-dot" aria-hidden="true" />
                    {roiStatusLabel}
                  </span>
                </>
              )}
            </div>
          ) : (
            <span className="header-file-empty">拖入照片或文件夹即可开始精修</span>
          )}
        </div>

        <div className="workbench-header-actions">
          {showHeaderUpdateBadge && updateResult?.latest_version && (
            <button
              type="button"
              className="status-chip status-chip-update"
              onClick={() => setHealthDialogOpen(true)}
              title={`发现 Portrait Craft v${updateResult.latest_version}，点击查看更新详情与下载`}
            >
              <ArrowUpCircle size={13} aria-hidden="true" />
              <span>新版本 v{updateResult.latest_version}</span>
            </button>
          )}

          {offline ? (
            <button
              type="button"
              className="status-chip status-chip-warn"
              onClick={() => setHealthDialogOpen(true)}
            >
              后端离线
            </button>
          ) : pendingJobs > 0 && mode !== "delivery" ? (
            <button
              type="button"
              className="btn btn-glass btn-xs job-shortcut"
              onClick={() => onMode("delivery")}
              title="查看导出队列"
            >
              <Workflow size={13} aria-hidden="true" /><span>{pendingJobs} 进行中</span>
            </button>
          ) : null}

          {mode === "edit" && (
            <div className="header-history-group" role="group" aria-label="撤销与重做">
              <button
                type="button"
                className="btn btn-glass btn-icon"
                disabled={!canUndo}
                onClick={onUndo}
                title="撤销 (Ctrl+Z)"
                aria-label="撤销"
              >
                <Undo2 size={14} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="btn btn-glass btn-icon"
                disabled={!canRedo}
                onClick={onRedo}
                title="重做 (Ctrl+Y)"
                aria-label="重做"
              >
                <Redo2 size={14} aria-hidden="true" />
              </button>
            </div>
          )}

          {mode === "edit" && onOpenSync && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={syncCount < 1}
              onClick={onOpenSync}
              title={syncCount > 0 ? `同步当前参数到选中的 ${syncCount} 张照片` : "在胶片带 Ctrl/Shift 多选照片后可同步参数"}
            >
              <Copy size={13} aria-hidden="true" /><span>同步{syncCount > 0 ? ` (${syncCount})` : ""}</span>
            </button>
          )}

          <div className="header-utility-cluster" role="group" aria-label="系统与互联状态">
            <div className="glass-material-picker" ref={materialMenuRef}>
              <button
                type="button"
                className={`btn btn-glass btn-xs material-trigger ${materialMenuOpen ? "is-open" : ""}`}
                aria-haspopup="menu"
                aria-expanded={materialMenuOpen}
                aria-label={`界面材质：${activeMaterialOption.shortLabel}`}
                title={`切换界面材质 · 当前：${activeMaterialOption.label}`}
                onClick={() => setMaterialMenuOpen((open) => !open)}
              >
                <Droplets size={13} aria-hidden="true" />
                <span className="material-trigger-label">{activeMaterialOption.shortLabel}</span>
              </button>

              {materialMenuOpen && (
                <div className="glass-material-menu pc-glass-l2" role="menu" aria-label="界面材质偏好">
                  <div className="glass-material-menu-head">
                    <span>工作台材质质感</span>
                    {reducedTransparency && <small>已跟随系统降透明</small>}
                  </div>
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
                        className={`glass-material-option ${effectiveSelected ? "is-active" : ""}`}
                        onClick={() => {
                          onChangeGlassMaterial(option.mode);
                          setMaterialMenuOpen(false);
                        }}
                      >
                        <span className="glass-material-check" aria-hidden="true">
                          {selected && <Check size={12} />}
                        </span>
                        <span className="glass-material-copy">
                          <strong>{option.label}</strong>
                          <small>{option.description}</small>
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {onOpenMobileP2p && (
              <button
                type="button"
                className={`btn btn-glass btn-xs mobile-p2p-header-btn ${mobileP2pActive ? "is-online" : ""}`}
                onClick={onOpenMobileP2p}
                title={
                  mobileP2pActive
                    ? "手机异地 P2P 打洞互联在线监听中 · 点击查看配对二维码"
                    : "开启手机异地 P2P 打洞互联，户外 5G 直连本机显卡精修"
                }
              >
                <Smartphone size={13} aria-hidden="true" />
                <span>手机互联</span>
                {mobileP2pActive && <span className="mobile-p2p-live-dot" aria-hidden="true" />}
              </button>
            )}

            {(() => {
              const tierCode = acceleration?.hardware.active_profile.tier_code;
              const isDownloading = Boolean(aiDownloadSummary && aiDownloadSummary.activeCount > 0);
              const hasFailed = Boolean(!isDownloading && aiDownloadSummary && aiDownloadSummary.failedCount > 0);
              const dlPct = isDownloading && aiDownloadSummary
                ? Math.round(aiDownloadSummary.overallProgress * 100)
                : 0;
              const { applied, totalTarget } = countAppliedAccelerationSlots(acceleration);
              const titleText = isDownloading && aiDownloadSummary
                ? `正在后台下载 ${aiDownloadSummary.activeCount} 个 AI 模型（总进度 ${dlPct}%），点击查看详情`
                : hasFailed && aiDownloadSummary
                  ? `有 ${aiDownloadSummary.failedCount} 个 AI 模型下载失败，点击切换国内镜像重试`
                  : acceleration
                    ? `AI 引擎档位：${tierCode} (${acceleration.hardware.gpu.name}) · ${applied}/${totalTarget} 项模型已生效`
                    : "打开本地重型 AI 引擎与模型中心";
              return (
                <button
                  type="button"
                  className={`btn btn-glass btn-xs ai-engine-header-btn ${
                    isDownloading ? "is-downloading" : hasFailed ? "is-warn" : ""
                  }`}
                  onClick={() => (onOpenModelCenter ? onOpenModelCenter() : setHealthDialogOpen(true))}
                  title={titleText}
                >
                  {isDownloading ? (
                    <Loader2 size={13} className="ai-spin" aria-hidden="true" />
                  ) : (
                    <Cpu size={13} aria-hidden="true" />
                  )}
                  <span className="tnum">
                    {isDownloading
                      ? `AI 下载中 ${dlPct}%`
                      : hasFailed
                        ? `AI ${tierCode ?? ""} · 下载异常`.trim()
                        : acceleration
                          ? `AI ${tierCode}`
                          : "AI 模型中心"}
                  </span>
                  {!isDownloading && !hasFailed && applied > 0 && (
                    <span className="ai-header-applied-pill tnum" aria-label={`已生效 ${applied} 项`}>
                      {applied}/{totalTarget}
                    </span>
                  )}
                </button>
              );
            })()}

            <button
              type="button"
              className="btn btn-glass btn-icon"
              onClick={onOpenShortcuts}
              title="快捷键速查 (?)"
              aria-label="快捷键速查"
            >
              <Keyboard size={14} aria-hidden="true" />
            </button>
          </div>

          <button
            type="button"
            className="btn btn-glass btn-xs assistant-toggle"
            aria-pressed={assistantOpen}
            aria-controls="workbench-assistant"
            onClick={onToggleAssistant}
          >
            <Sparkles size={13} aria-hidden="true" /><span>AI 助手</span>
          </button>

          {action}
        </div>
      </header>

      {healthDialogOpen && (
        <dialog
          ref={healthDialogRef}
          className="health-dialog pc-glass-dialog"
          aria-labelledby="health-dialog-title"
          {...({ closedby: "any" } as Record<string, unknown>)}
          onCancel={(event) => { event.preventDefault(); setHealthDialogOpen(false); }}
        >
          <div className="health-dialog-shell">
            <header className="health-dialog-header">
              <div className="health-dialog-title">
                <Activity size={17} className="accent-icon" aria-hidden="true" />
                <h1 id="health-dialog-title">本地引擎与模型状态</h1>
              </div>
              <button
                type="button"
                className="btn btn-glass btn-icon"
                onClick={() => setHealthDialogOpen(false)}
                aria-label="关闭诊断窗口"
              >
                <X size={15} aria-hidden="true" />
              </button>
            </header>

            {healthError ? (
              <div className="health-alert is-error">
                <AlertTriangle size={16} aria-hidden="true" />
                <div>
                  <strong>后端服务未连接</strong>
                  <p>{healthError}</p>
                  <code>cd backend && uv run portrait-craft doctor</code>
                </div>
              </div>
            ) : health ? (
              <div className="health-grid">
                <div className="health-summary-row">
                  <span className="health-badge is-ok"><CheckCircle2 size={13} aria-hidden="true" /> API v{health.version} 在线</span>
                  <span className="health-badge">{health.mcp.tool_count} 个 MCP 工具已挂载</span>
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
                        {tool.available ? (tool.version || "可用") : "未检测到"}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="health-model-box">
                  <strong>本地 AI 模型权重检查</strong>
                  {missingLocalModels.length ? (
                    <div className="health-foundation-missing">
                      <p className="health-hint-warn">
                        缺少基础模型：{missingLocalModels.join("、")}（解锁全身美体、天鹅颈、全身增高与衣物去褶）。
                      </p>
                      <button
                        type="button"
                        className="btn btn-accent btn-xs"
                        disabled={foundationInstalling}
                        onClick={() => void handleInstallFoundationModels()}
                      >
                        {foundationInstalling ? "正在下载并校验 SHA-256…" : "一键下载安装基础模型 (25 MB · Apache-2.0)"}
                      </button>
                      {foundationError && <p className="health-hint-warn">{foundationError}</p>}
                    </div>
                  ) : (
                    <p className="health-hint-ok">人像皮肤 / 姿态 / 人体衣物分割模型均已就绪。</p>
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
              <p className="field-hint">正在读取引擎自检信息…</p>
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
                  <Cpu size={14} aria-hidden="true" /> AI 引擎与模型中心
                </button>
              )}
              <button type="button" className="btn btn-glass" onClick={onRefreshHealth}>
                <RefreshCw size={14} aria-hidden="true" /> 重新自检
              </button>
              <button type="button" className="btn btn-glass-accent" onClick={() => setHealthDialogOpen(false)}>
                关闭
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
                {quickOpenKind === "folder" ? "输入照片文件夹路径" : "输入照片文件路径"}
              </h1>
              <button
                type="button"
                className="btn btn-glass btn-icon"
                onClick={() => setQuickOpenKind(null)}
                aria-label="关闭窗口"
              >
                <X size={15} aria-hidden="true" />
              </button>
            </header>
            <label className="field">
              <span>{quickOpenKind === "folder" ? "本机文件夹完整路径" : "本机照片路径（可换行输入多张）"}</span>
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
                  placeholder="每行粘贴一个本机照片路径…"
                  onChange={(event) => setQuickInput(event.target.value)}
                  autoFocus
                />
              )}
            </label>
            <footer className="health-dialog-footer">
              <button type="button" className="btn btn-glass" onClick={() => setQuickOpenKind(null)}>
                取消
              </button>
              <button type="submit" className="btn btn-primary" disabled={!quickInput.trim()}>
                载入工作台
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
      onNotice(error instanceof Error ? error.message : "无法打开文件夹选择窗口。");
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
        title={`浏览${label}`} aria-label={`浏览${label}`} disabled={disabled || choosing}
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
  onInspect,
  onNotice,
  children,
}: GalleryInspectorProps) {
  const [path, setPath] = useState(inputDir);
  const [subfolders, setSubfolders] = useState(recursive);
  useEffect(() => setPath(inputDir), [inputDir]);
  useEffect(() => setSubfolders(recursive), [recursive]);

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
        </div>
      )}
      {photo && (
        <details className="panel-section inspector-details gallery-selection" open={!analysis}>
          <summary>
            <span>当前照片预览</span>
            <span className="gallery-selection-summary-name">{photo.filename}</span>
          </summary>
          <div className="gallery-selection-photo"><PhotoThumbnail path={photo.path} edge={640} /></div>
          <div className="gallery-selection-name" title={photo.path}>{photo.filename}</div>
        </details>
      )}
      <details className="panel-section inspector-details" open={!photo}>
        <summary>导入照片</summary>
        <form className="folder-form" onSubmit={(event) => {
          event.preventDefault();
          onInspect(path, subfolders);
        }}>
          <FolderField label="照片文件夹" value={path} placeholder="输入或粘贴文件夹路径…"
            onChange={setPath} onNotice={onNotice} disabled={inspecting} />
          <div className="folder-actions">
            <label className="inline-check">
              <input type="checkbox" checked={subfolders} disabled={inspecting}
                onChange={(event) => setSubfolders(event.target.checked)} /> 包含子文件夹
            </label>
            <button type="submit" className="btn btn-glass-accent" disabled={!path.trim() || inspecting}>
              <FolderOpen size={14} aria-hidden="true" />{inspecting ? "正在载入…" : "载入图库"}
            </button>
          </div>
        </form>
      </details>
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
  onRecipe: (recipe: WorkbenchRecipe, label?: string) => void;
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
          <h2 className="inspector-title">导出设置</h2>
        </div>
        <FolderField label="导出文件夹" value={outputDir} placeholder="输入或粘贴导出路径…"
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
        <summary>算力与批量处理</summary>
        <div className="compute-toggle" role="group" aria-label="计算方式">
          <button type="button" className={`compute-btn ${computeMode === "local" ? "active" : ""}`}
            aria-pressed={computeMode === "local"} onClick={() => onComputeMode("local")}><Cpu size={14} aria-hidden="true" /> 本机引擎</button>
          <button type="button" className={`compute-btn ${computeMode === "hybrid" ? "active" : ""}`}
            aria-pressed={computeMode === "hybrid"} onClick={() => onComputeMode("hybrid")}><Sparkles size={14} aria-hidden="true" /> 智能混合</button>
          <button type="button" className={`compute-btn ${computeMode === "cloud" ? "active" : ""}`}
            aria-pressed={computeMode === "cloud"} onClick={() => onComputeMode("cloud")}><Cloud size={14} aria-hidden="true" /> 云端节点</button>
        </div>
        {onSessionToneConsistency && (
          <label className="geometry-toggle delivery-consistency-toggle">
            <input
              type="checkbox"
              checked={sessionToneConsistency}
              onChange={(event) => onSessionToneConsistency(event.target.checked)}
            />
            同场次肤色一致（跨图人物肤色对齐）
          </label>
        )}
        {onSessionExposureWbSync && (
          <label className="geometry-toggle delivery-consistency-toggle">
            <input
              type="checkbox"
              checked={sessionExposureWbSync}
              onChange={(event) => onSessionExposureWbSync(event.target.checked)}
            />
            同场次曝光与白平衡自动统一（跨图拉齐明暗色温）
          </label>
        )}
        <button type="button" className="btn btn-primary btn-run" disabled={!canRunBatch || isSubmitting}
          onClick={onRunBatch}><Upload size={14} aria-hidden="true" />批量导出成片</button>
      </details>
    </div>
  );
}

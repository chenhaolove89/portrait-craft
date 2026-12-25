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
} from "../services/updater";
import { BackendServerCard } from "./BackendServerCard";
import { isRemoteOnlyBuild } from "../services/edition";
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
      return "updates";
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
      title: "CPU 推理模式",
      subtitle: "未检测到独立显卡，已自动启用轻量兼容档位",
      hasDedicatedGpu: false,
    };
  }
  const vramText =
    vram >= 1024
      ? `${(vram / 1024).toFixed(1)} GB 显存`
      : vram > 0
        ? `${vram} MB 显存`
        : "共享内存";
  return {
    title: cleanName || "独立显卡加速",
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
    title: "关闭（纯离线）",
    subtitle: "零网络外联，不记录也不上传任何调色参数或图像数据。",
    tag: "默认",
  },
  {
    mode: "anonymous_recipe",
    title: "匿名配方改进",
    subtitle: "仅记录导出的滑杆配方与耗时统计（约 5 KB/张，绝对不含像素），用于优化智能调色。",
  },
  {
    mode: "training_flywheel",
    title: "模型训练共建",
    subtitle: "上传脱敏参考原图（SHA-256 去重）、精修配方及 512×512 局部切片对，用于持续迭代修图模型。",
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
    groupLabel: "精修偏好",
    items: [
      { id: "general", label: "通用", icon: SlidersHorizontal },
      { id: "performance", label: "性能", icon: Cpu },
      { id: "experience", label: "体验改善", icon: Sparkles },
    ],
  },
  {
    groupLabel: "系统",
    items: [
      { id: "engine", label: "引擎状态", icon: Activity },
      { id: "updates", label: "软件更新", icon: ArrowUpCircle },
    ],
  },
];

const SECTION_META: Record<
  CanonicalSettingsSection,
  { title: string; subtitle: string }
> = {
  general: {
    title: "通用",
    subtitle: "界面外观、启动行为与常用工作区入口",
  },
  performance: {
    title: "性能",
    subtitle: "图形加速、AI 能力模型与多端协同",
  },
  experience: {
    title: "体验改善",
    subtitle: "帮助优化智能调色与人像精修质量，默认纯离线关闭",
  },
  engine: {
    title: "引擎状态",
    subtitle: "本地解码管线、处理引擎与安全隔离状态",
  },
  updates: {
    title: "软件更新",
    subtitle: "检查并获取 Portrait Craft 最新离线安装包",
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
          setTelError(err instanceof Error ? err.message : "读取体验改善配置失败");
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
      const msg = err instanceof Error ? err.message : "保存体验改善设置失败";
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
            `服务端正在限流或存储保护冷却中，约 ${res.retry_after_seconds ?? 15} 秒后自动继续同步。`,
          "info",
        );
      } else if (res.throttled) {
        emitNotice(
          res.uploaded > 0
            ? `已同步 ${res.uploaded} 组样本，其余队列将在后台按限流节奏自动继续上传。`
            : `已触发客户端限流保护，剩余样本将在后台排队自动同步。`,
          "info",
        );
      } else {
        emitNotice(
          res.error
            ? `已同步 ${res.uploaded} 组，失败 ${res.failed} 组：${res.error}`
            : `已同步 ${res.uploaded} 组脱敏训练样本。`,
          res.error ? "error" : "info",
        );
      }
    } catch (err) {
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      setTelError(err instanceof Error ? err.message : "同步缓冲队列失败");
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
      emitNotice("已清空本地待传缓冲队列。", "info");
    } catch (err) {
      if (!mountedRef.current || telSeqRef.current !== seq) return;
      setTelError(err instanceof Error ? err.message : "清空缓冲失败");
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
            ? `已自动补全 ${downloadedCount} 项基础组件，全部 ${total}/${total} 项 SHA-256 校验通过。`
            : `全部 ${total}/${total} 项基础组件已内置就绪，SHA-256 完整性校验通过。`;
        setFoundationFeedback({ kind: "ok", text: msg });
        onNotice?.(msg);
      } else {
        const installedCount = res.models.filter((m) => m.installed).length;
        const msg = `当前已就绪 ${installedCount}/${total} 项，仍有缺失组件未能补全。`;
        setFoundationFeedback({ kind: "error", text: msg });
        onNotice?.(msg);
      }
    } catch (err) {
      if (!mountedRef.current || foundationSeqRef.current !== seq) return;
      const msg = err instanceof Error ? err.message : "基础组件补全失败";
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
      emitNotice(err instanceof Error ? err.message : "检查更新失败", "error");
    } finally {
      if (mountedRef.current) {
        setUpdateChecking(false);
      }
    }
  }

  async function handleOpenExternalUrl(url: string, label: string) {
    const ok = await openExternalReleaseUrl(url);
    if (!ok) {
      emitNotice(`无法自动打开${label}，请手动访问：${url}`, "error");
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
            <h1 id="app-settings-dialog-title">设置</h1>
          </div>

          <nav
            className="pc-settings-nav"
            role="tablist"
            aria-orientation="vertical"
            aria-label="设置分类"
          >
            {NAV_GROUPS.map((group) => (
              <div key={group.groupLabel} className="pc-settings-nav-group">
                <div className="pc-settings-nav-label">{group.groupLabel}</div>
                {group.items.map((item) => {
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
                        <span className="pc-settings-nav-dot" aria-label="发现新版本" />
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
                  title="重新探测硬件与本地服务"
                >
                  <RefreshCw size={12} aria-hidden="true" />
                  <span>刷新</span>
                </button>
              )}
              <button
                type="button"
                className="btn btn-glass btn-icon"
                onClick={onClose}
                aria-label="关闭设置"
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
                  aria-label="关闭提示"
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
                  <h3 className="pc-settings-section-title">界面外观</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>界面材质</strong>
                        <span>
                          切换暗房毛玻璃透光层级
                          {resolvedReducedTransp ? "（系统已开启降透明）" : ""}
                        </span>
                      </div>
                      <div
                        className="pc-segmented"
                        role="group"
                        aria-label="界面材质偏好"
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
                  <h3 className="pc-settings-section-title">工作流</h3>
                  <div className="pc-settings-card">
                    <label className="pc-setting-row pc-setting-row-clickable">
                      <div className="pc-setting-copy">
                        <strong>启动恢复上次项目</strong>
                        <span>打开软件时自动进入最近一次编辑的工作区</span>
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
                        <strong>RAW 色彩解码</strong>
                        <span>
                          内置 18+ 主流机身双光源 DCP 矩阵、2-EV 高光色度重建及 AgX 胶片滚降
                        </span>
                      </div>
                      <span className="pc-status-pill is-ok">默认启用</span>
                    </div>
                  </div>
                </section>

                {(onOpenShortcuts || (activeProjectName && onOpenProjectSettings)) && (
                  <section className="pc-settings-section">
                    <h3 className="pc-settings-section-title">快捷入口</h3>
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
                              <strong>快捷键</strong>
                              <span>查看画布比对、选片评级与精修快捷键（按 ? 随时呼出）</span>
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
                              <strong>项目设置</strong>
                              <span>当前项目：{activeProjectName}</span>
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
                {isRemoteOnlyBuild() && (
                  <section className="pc-settings-section">
                    <BackendServerCard
                      onConnected={() => {
                        onRefreshHealth?.();
                        void fetchAccelerationStatus().then(setLocalAccel).catch(() => {});
                      }}
                      onNotice={onNotice}
                    />
                  </section>
                )}
                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">图形处理器</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>{gpuSummary.title}</strong>
                        <span>{gpuSummary.subtitle}</span>
                      </div>
                      <span
                        className={`pc-status-pill ${gpuSummary.hasDedicatedGpu ? "is-ok" : "is-neutral"}`}
                      >
                        {tierCode ? `档位 ${tierCode}` : "自动探测"}
                      </span>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>推理后端</strong>
                        <span>ONNX Runtime 当前激活的执行引擎</span>
                      </div>
                      <code className="pc-inline-code">{activeProvider}</code>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>实时调色预览</strong>
                        <span>WebGL2 60fps 全算子暗房加速引擎</span>
                      </div>
                      <span className="pc-status-pill is-ok">已启用</span>
                    </div>
                  </div>
                </section>

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">扩展能力</h3>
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
                            <strong>模型管理</strong>
                            <span>管理本地 AI 能力模型、下载镜像源、显存调度及云端算力</span>
                          </div>
                        </div>
                        <span className="pc-setting-action-meta">
                          打开 <ChevronRight size={14} aria-hidden="true" />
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
                            <strong>手机互联</strong>
                            <span>局域网快传与跨网异地联机修图通道</span>
                          </div>
                        </div>
                        <span className="pc-setting-action-meta">
                          <span
                            className={`pc-status-pill ${mobileP2pActive ? "is-ok" : "is-neutral"}`}
                          >
                            {mobileP2pActive ? "已连接" : "未开启"}
                          </span>
                          <ChevronRight size={14} aria-hidden="true" />
                        </span>
                      </button>
                    )}

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>基础人像组件</strong>
                        <span>
                          52 维面部表情、3D 头姿、21 点美手、发丝分割及 33 点全身姿态（Apache-2.0）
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
                              ? `${foundationStatus.models.length}/${foundationStatus.models.length} 已就绪`
                              : `缺少 ${
                                  foundationStatus.models.filter((m) => !m.installed).length
                                } 项`}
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
                              ? "校验中…"
                              : foundationStatus?.all_installed
                                ? "重新校验"
                                : foundationStatus
                                  ? "立即补全"
                                  : "校验补全"}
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
                  <h3 className="pc-settings-section-title">数据采集级别</h3>
                  <div className="pc-radio-cards" role="radiogroup" aria-label="体验改善模式">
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
                                `体验改善模式已切换为：${item.title}`,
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
                      {telemetry.mode === "training_flywheel" ? "采集内容" : "同步设置"}
                    </h3>
                    <div className="pc-settings-card">
                      <label className="pc-setting-row pc-setting-row-clickable">
                        <div className="pc-setting-copy">
                          <strong>后台空闲自动同步</strong>
                          <span>导出完成后自动在空闲时段上传队列</span>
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
                      {telemetry.mode === "training_flywheel" && (
                        <>
                          <label className="pc-setting-row pc-setting-row-clickable">
                            <div className="pc-setting-copy">
                              <strong>脱敏参考原图（2048px）</strong>
                              <span>通过 SHA-256 自动去重，不重复上传原图</span>
                            </div>
                            <input
                              type="checkbox"
                              className="pc-switch"
                              {...({ switch: "" } as Record<string, unknown>)}
                              checked={telemetry.include_downsampled_source}
                              disabled={telBusy}
                              onChange={(e) =>
                                void applyTelemetryPatch({
                                  include_downsampled_source: e.target.checked,
                                })
                              }
                            />
                          </label>
                          <label className="pc-setting-row pc-setting-row-clickable">
                            <div className="pc-setting-copy">
                              <strong>局部精修切片对（512×512）</strong>
                              <span>记录皮肤微修及手工修复前后无损切片用于模型微调</span>
                            </div>
                            <input
                              type="checkbox"
                              className="pc-switch"
                              {...({ switch: "" } as Record<string, unknown>)}
                              checked={telemetry.include_roi_patches}
                              disabled={telBusy}
                              onChange={(e) =>
                                void applyTelemetryPatch({ include_roi_patches: e.target.checked })
                              }
                            />
                          </label>
                        </>
                      )}
                    </div>
                  </section>
                )}

                <section className="pc-settings-section">
                  <div className="pc-privacy-banner">
                    <ShieldCheck size={15} aria-hidden="true" />
                    <p>
                      <strong>隐私保护默认锁定：</strong>
                      儿童人像及儿童柔护预设强制跳过一切图像采集；所有上传样本均自动剥离 GPS
                      坐标、机身序列号、作者署名与本机文件路径。
                    </p>
                  </div>
                </section>

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">本地同步队列</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong className="tnum">
                          待传 {telemetry?.queued_bundles ?? 0} 组（
                          {formatBytes(telemetry?.queued_bytes ?? 0)}）
                        </strong>
                        <span className="tnum">
                          累计贡献 {telemetry?.uploaded_total ?? 0} 组 · 儿童保护跳过{" "}
                          {telemetry?.skipped_child_safe_total ?? 0} 次
                        </span>
                      </div>
                      <div className="pc-btn-row">
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={
                            telBusy ||
                            !telemetry?.queued_bundles ||
                            !telemetry?.endpoint_url
                          }
                          onClick={() => void handleFlushQueue()}
                        >
                          {flushBusy ? (
                            <Loader2 size={12} className="ai-spin" aria-hidden="true" />
                          ) : (
                            <CloudUpload size={12} aria-hidden="true" />
                          )}
                          <span>立即同步</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={telBusy || !telemetry?.queued_bundles}
                          onClick={() => void handleClearQueue()}
                        >
                          <Trash2 size={12} aria-hidden="true" />
                          <span>{clearBusy ? "清空中…" : "清空缓存"}</span>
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
                      <strong>本地后端服务未连接</strong>
                      <p>{healthError}</p>
                    </div>
                  </div>
                )}

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">本地服务</h3>
                  <div className="pc-settings-card">
                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>回环服务地址</strong>
                        <span>仅绑定本机回环网卡，拒绝局域网未授权访问</span>
                      </div>
                      <code className="pc-inline-code">{sessionInfo.baseUrl}</code>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>动态端口协商</strong>
                        <span>冲突时自动分配可用本地端口</span>
                      </div>
                      <span className="pc-status-pill is-ok tnum">端口 {sessionInfo.port}</span>
                    </div>

                    <div className="pc-setting-row">
                      <div className="pc-setting-copy">
                        <strong>会话隔离保护</strong>
                        <span>WebView CSP 策略已启用</span>
                      </div>
                      <span className="pc-status-pill is-ok">
                        {sessionInfo.tokenProtected ? "256-bit 会话口令" : "本地开发模式"}
                      </span>
                    </div>

                    {resolvedHealth && (
                      <div className="pc-setting-row">
                        <div className="pc-setting-copy">
                          <strong>MCP 工具服务</strong>
                          <span>可供外部 AI 助手调用的本地修图工具集</span>
                        </div>
                        <span className="pc-status-pill is-neutral tnum">
                          已挂载 {resolvedHealth.mcp.tool_count} 项
                        </span>
                      </div>
                    )}
                  </div>
                </section>

                {resolvedHealth && (
                  <section className="pc-settings-section">
                    <h3 className="pc-settings-section-title">图像处理引擎</h3>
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
                            {tool.available ? tool.version || "可用" : "未检测到"}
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
                        <strong>Portrait Craft 桌面端</strong>
                        <span className="tnum">当前版本 v{currentVersion}</span>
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
                      <span>{updateChecking ? "正在检查…" : "检查更新"}</span>
                    </button>
                  </div>
                </section>

                <section className="pc-settings-section">
                  <h3 className="pc-settings-section-title">更新策略</h3>
                  <div className="pc-settings-card">
                    <label className="pc-setting-row pc-setting-row-clickable">
                      <div className="pc-setting-copy">
                        <strong>启动时自动检查新版本</strong>
                        <span>通过 GitHub Releases 自动探测离线安装包（每 4 小时至多一次）</span>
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
                        <strong>发现新版本 v{updateResult.latest_version}</strong>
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
                          onClick={() => void handleOpenExternalUrl(downloadUrl, "新版本下载链接")}
                        >
                          <Download size={12} aria-hidden="true" />
                          <span>
                            {updateResult.recommended_asset_name
                              ? `下载安装包${assetSize ? ` (${assetSize})` : ""}`
                              : "前往下载新版本"}
                          </span>
                        </button>
                        {updateResult.recommended_asset_url && (
                          <button
                            type="button"
                            className="btn btn-glass btn-xs"
                            onClick={() =>
                              void handleOpenExternalUrl(updateResult.release_url, "版本发布页")
                            }
                          >
                            <ExternalLink size={12} aria-hidden="true" />
                            <span>发布说明</span>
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
                            忽略此版本
                          </button>
                        )}
                      </div>
                    </div>
                  ) : updateResult?.error ? (
                    <p className="health-hint-warn" role="alert">
                      {updateResult.error}
                    </p>
                  ) : updateResult?.checked ? (
                    <div className="pc-settings-status-note is-ok" role="status">
                      <CheckCircle2 size={14} aria-hidden="true" />
                      <span>当前已是最新版本（v{currentVersion}）。</span>
                    </div>
                  ) : (
                    <div className="pc-settings-status-note">
                      <span>点击上方「检查更新」获取 GitHub Releases 最新离线安装包。</span>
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

import { isTauri } from "@tauri-apps/api/core";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Archive,
  ArrowRight,
  ArrowUpRight,
  Camera,
  Check,
  CheckCircle2,
  Clock,
  Cpu,
  FolderKanban,
  FolderOpen,
  FolderPlus,
  Home,
  Image as ImageIcon,
  Loader2,
  MoreHorizontal,
  Palette,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Sun,
  Trash2,
  UserSquare2,
  X,
} from "lucide-react";
import { parseDroppedUriList } from "../services/fileDrop";
import { getProjectCoverUrls } from "../services/projects";
import {
  PROJECT_STATUS_META,
  PROJECT_STATUS_ORDER,
  type ProjectDefaultPresets,
  type ProjectStatus,
  type ProjectSummary,
} from "../types/project";
import type { CreateProjectSeed } from "./CreateProjectDialog";

export type HubSidebarSection = "home" | "local" | "mobile" | "delivered" | "archived";
export type HubSortMode = "opened" | "updated" | "name";

export interface HubQuickFeature {
  id: string;
  title: string;
  subtitle: string;
  image: string;
  icon: "studio" | "backlit" | "idphoto" | "child" | "colormatch";
  seed: CreateProjectSeed;
}

const QUICK_FEATURES: readonly HubQuickFeature[] = [
  {
    id: "studio",
    title: "影棚高定",
    subtitle: "商业原生肌理",
    image: "/assets/hub/feature-studio.jpg",
    icon: "studio",
    seed: {
      titleSuffix: "影棚高定项目",
      defaultPresets: {
        portrait_preset_id: "builtin:portrait:studio_editorial",
        portrait_strength: 1.0,
        scene_preset_id: "builtin:scene:studio_grey",
        scene_strength: 1.0,
      },
    },
  },
  {
    id: "backlit",
    title: "AI 逆光补光",
    subtitle: "暖阳人像提亮",
    image: "/assets/hub/feature-backlit.jpg",
    icon: "backlit",
    seed: {
      titleSuffix: "逆光人像项目",
      defaultPresets: {
        portrait_preset_id: "builtin:portrait:porcelain_glow",
        portrait_strength: 1.0,
        scene_preset_id: "builtin:scene:golden_backlit",
        scene_strength: 1.0,
      },
    },
  },
  {
    id: "idphoto",
    title: "专业证件照",
    subtitle: "300DPI 智能排版",
    image: "/assets/hub/feature-idphoto.jpg",
    icon: "idphoto",
    seed: {
      titleSuffix: "专业证件照",
      defaultPresets: {
        portrait_preset_id: "builtin:portrait:id_clean",
        portrait_strength: 1.0,
        scene_preset_id: "builtin:scene:high_key_pure",
        scene_strength: 1.0,
      },
    },
  },
  {
    id: "child",
    title: "幼童柔护",
    subtitle: "零美型自然保护",
    image: "/assets/hub/feature-child.jpg",
    icon: "child",
    seed: {
      titleSuffix: "亲子童真项目",
      defaultPresets: {
        portrait_preset_id: "builtin:portrait:child_safe",
        portrait_strength: 1.0,
        scene_preset_id: "builtin:scene:japanese_airy",
        scene_strength: 0.85,
      },
    },
  },
  {
    id: "colormatch",
    title: "暗房仿色",
    subtitle: "3D LUT 胶片色调",
    image: "/assets/hub/feature-colormatch.jpg",
    icon: "colormatch",
    seed: {
      titleSuffix: "暗房调色项目",
      defaultPresets: {
        portrait_preset_id: "builtin:portrait:natural_raw",
        portrait_strength: 1.0,
        scene_preset_id: "builtin:scene:fuji_classic_chrome",
        scene_strength: 1.0,
      },
    },
  },
];

const GALLERY_TABS: ReadonlyArray<{ id: "all" | ProjectStatus; label: string }> = [
  { id: "all", label: "最近浏览" },
  { id: "culling", label: "选片中" },
  { id: "retouching", label: "精修中" },
  { id: "delivered", label: "已交付" },
  { id: "draft", label: "待导入" },
];

export interface ProjectHubViewProps {
  projects: ProjectSummary[];
  loading: boolean;
  engineStarting?: boolean;
  openingProjectId: string | null;
  importingDrop?: boolean;
  error: string | null;
  lastProjectId: string | null;
  autoOpenLastProject: boolean;
  mobileP2pActive: boolean;
  onToggleAutoOpenLast: (enabled: boolean) => void;
  onRefresh: () => void;
  onOpenCreate: (seed?: CreateProjectSeed | null) => void;
  onOpenProject: (project: ProjectSummary) => void;
  onOpenSettings: (project: ProjectSummary) => void;
  onChangeStatus: (projectId: string, status: ProjectStatus) => Promise<void>;
  onDeleteProject: (project: ProjectSummary) => Promise<void>;
  onOpenMobileP2p: () => void;
  onOpenAiToolbox?: () => void;
  onOpenModelSetup?: () => void;
  onOpenAppSettings?: () => void;
  onOpenAiAssistant?: () => void;
  onQuickDropImport?: (paths: string[]) => Promise<void>;
  onOpenQuickDraft?: () => void;
  engineStatus?: {
    state: "ready" | "starting" | "offline";
    version?: string | null;
    accelerator?: string | null;
    endpoint?: string | null;
    isRemote?: boolean;
  };
  onRetryEngineStartup?: () => void;
  modelPackProgress?: {
    activeCount: number;
    failedCount: number;
    overallProgress: number;
    installedCount: number;
    totalCount: number;
    speedBytesPerSec: number;
  } | null;
}

function formatUpdatedTimestamp(iso: string): string {
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return "";
  const d = new Date(ts);
  const y = d.getFullYear();
  const m = d.getMonth() + 1;
  const day = d.getDate();
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `更新于 ${y}.${m}.${day} ${hh}:${mm}`;
}

function formatCoverCountBadge(stats: { total_images: number; edited_images: number }): string {
  if (stats.total_images <= 0) return "待导入";
  if (stats.edited_images > 0) {
    return `已修 ${stats.edited_images} 张，共 ${stats.total_images} 张`;
  }
  return `共 ${stats.total_images} 张`;
}

function renderFeatureIcon(kind: HubQuickFeature["icon"]) {
  switch (kind) {
    case "studio":
      return <SlidersHorizontal size={15} aria-hidden="true" />;
    case "backlit":
      return <Sun size={15} aria-hidden="true" />;
    case "idphoto":
      return <UserSquare2 size={15} aria-hidden="true" />;
    case "child":
      return <ShieldCheck size={15} aria-hidden="true" />;
    case "colormatch":
      return <Palette size={15} aria-hidden="true" />;
  }
}

function hasDefaultPresets(defaults?: ProjectDefaultPresets): boolean {
  return Boolean(defaults?.portrait_preset_id || defaults?.scene_preset_id || defaults?.legacy_preset);
}

export function ProjectHubView({
  projects,
  loading,
  engineStarting = false,
  openingProjectId,
  importingDrop = false,
  error,
  lastProjectId,
  autoOpenLastProject,
  mobileP2pActive,
  onToggleAutoOpenLast,
  onRefresh,
  onOpenCreate,
  onOpenProject,
  onOpenSettings,
  onChangeStatus,
  onDeleteProject,
  onOpenMobileP2p,
  onOpenAiToolbox,
  onOpenModelSetup,
  onOpenAppSettings,
  onOpenAiAssistant,
  onQuickDropImport,
  onOpenQuickDraft,
  engineStatus,
  onRetryEngineStartup,
  modelPackProgress = null,
}: ProjectHubViewProps) {
  const [sidebarSection, setSidebarSection] = useState<HubSidebarSection>("home");
  const [statusFilter, setStatusFilter] = useState<"all" | ProjectStatus>("all");
  const [sortMode, setSortMode] = useState<HubSortMode>("opened");
  const [searchQuery, setSearchQuery] = useState("");
  const [menuProjectId, setMenuProjectId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyActionId, setBusyActionId] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [brokenCoverKeys, setBrokenCoverKeys] = useState<Record<string, true>>({});
  const menuContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuProjectId) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (menuContainerRef.current && !menuContainerRef.current.contains(event.target as Node)) {
        setMenuProjectId(null);
        setConfirmDeleteId(null);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMenuProjectId(null);
        setConfirmDeleteId(null);
      }
    };
    window.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [menuProjectId]);

  const lastProject = useMemo(
    () => (lastProjectId ? projects.find((p) => p.project_id === lastProjectId) ?? null : null),
    [projects, lastProjectId],
  );

  const sectionCounts = useMemo(() => {
    let active = 0;
    let local = 0;
    let mobile = 0;
    let delivered = 0;
    let archived = 0;
    for (const p of projects) {
      const st = p.status ?? "retouching";
      if (st === "archived") {
        archived += 1;
        continue;
      }
      active += 1;
      if (p.origin === "mobile_sync") mobile += 1;
      else local += 1;
      if (st === "delivered") delivered += 1;
    }
    return { active, local, mobile, delivered, archived };
  }, [projects]);

  const filteredProjects = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = projects.filter((p) => {
      const st = p.status ?? "retouching";
      if (sidebarSection === "archived") {
        if (st !== "archived") return false;
      } else {
        if (st === "archived") return false;
        if (sidebarSection === "local" && p.origin === "mobile_sync") return false;
        if (sidebarSection === "mobile" && p.origin !== "mobile_sync") return false;
        if (sidebarSection === "delivered" && st !== "delivered") return false;
        if (
          (sidebarSection === "home" || sidebarSection === "local") &&
          statusFilter !== "all" &&
          st !== statusFilter
        ) {
          return false;
        }
      }
      if (!q) return true;
      const hay = `${p.project_name} ${p.client_name ?? ""} ${p.notes ?? ""} ${p.input_dir ?? ""}`.toLowerCase();
      return hay.includes(q);
    });

    const sorted = [...list];
    sorted.sort((a, b) => {
      if (sortMode === "name") {
        return a.project_name.localeCompare(b.project_name, "zh-CN");
      }
      if (sortMode === "updated") {
        return Date.parse(b.updated_at || "") - Date.parse(a.updated_at || "");
      }
      const aTime = Date.parse(a.last_opened_at || a.updated_at || "");
      const bTime = Date.parse(b.last_opened_at || b.updated_at || "");
      return bTime - aTime;
    });
    return sorted;
  }, [projects, sidebarSection, statusFilter, searchQuery, sortMode]);

  const handleDeleteConfirm = async (project: ProjectSummary) => {
    setBusyActionId(project.project_id);
    try {
      await onDeleteProject(project);
      setConfirmDeleteId(null);
      setMenuProjectId(null);
    } catch {
      // Error banner is managed by DesktopProjectShell; keep confirmation open so user sees context.
    } finally {
      setBusyActionId(null);
    }
  };

  const handleStatusPick = async (projectId: string, nextStatus: ProjectStatus) => {
    setBusyActionId(projectId);
    try {
      await onChangeStatus(projectId, nextStatus);
      setMenuProjectId(null);
    } catch {
      // Error banner is managed by DesktopProjectShell.
    } finally {
      setBusyActionId(null);
    }
  };

  const handleDropZoneDrop = (event: React.DragEvent) => {
    event.preventDefault();
    setDragActive(false);
    if (isTauri()) return;
    if (!onQuickDropImport) {
      onOpenCreate();
      return;
    }
    const uriText =
      event.dataTransfer.getData("text/uri-list") || event.dataTransfer.getData("text/plain");
    const droppedPaths = parseDroppedUriList(uriText);
    if (droppedPaths.length > 0) {
      void onQuickDropImport(droppedPaths);
    } else {
      onOpenCreate();
    }
  };

  const showHeroAndFeatures = sidebarSection === "home" && !searchQuery.trim();
  const showStatusTabs = sidebarSection === "home" || sidebarSection === "local";

  const sectionHeading: Record<HubSidebarSection, string> = {
    home: "主页",
    local: "本地项目",
    mobile: "手机同步",
    delivered: "已交付客片",
    archived: "已归档项目",
  };

  return (
    <div className="project-hub-root">
      {/* Left Minimal Atelier Sidebar */}
      <aside className="hub-sidebar" aria-label="项目中心导航">
        <div className="hub-brand">
          <span className="workbench-mark hub-brand-mark">
            <img src="/assets/logo-mark.svg" alt="" width={24} height={24} className="workbench-mark-img" />
          </span>
          <div className="hub-brand-text">
            <span className="brand-name" translate="no">
              Portrait<strong>Craft</strong>
            </span>
          </div>
        </div>

        <nav className="hub-nav">
          <button
            type="button"
            className={`hub-nav-item ${sidebarSection === "home" ? "is-active" : ""}`}
            onClick={() => {
              setSidebarSection("home");
              setStatusFilter("all");
            }}
          >
            <Home size={15} aria-hidden="true" />
            <span>主页</span>
          </button>

          <button
            type="button"
            className="hub-nav-item"
            onClick={() => onOpenAiToolbox?.()}
          >
            <Cpu size={15} aria-hidden="true" />
            <span>AI 工具箱</span>
            <ArrowUpRight size={12} className="hub-nav-trail" aria-hidden="true" />
          </button>

          <button
            type="button"
            className={`hub-nav-item ${sidebarSection === "local" ? "is-active" : ""}`}
            onClick={() => {
              setSidebarSection("local");
              setStatusFilter("all");
            }}
          >
            <FolderKanban size={15} aria-hidden="true" />
            <span>本地项目</span>
            {sectionCounts.local > 0 && <span className="hub-nav-count tnum">{sectionCounts.local}</span>}
          </button>

          <button
            type="button"
            className={`hub-nav-item ${sidebarSection === "mobile" ? "is-active" : ""}`}
            onClick={() => setSidebarSection("mobile")}
          >
            <Smartphone size={15} aria-hidden="true" />
            <span>手机同步</span>
            {mobileP2pActive ? (
              <span className="hub-live-dot" title="手机联机服务在线" aria-hidden="true" />
            ) : sectionCounts.mobile > 0 ? (
              <span className="hub-nav-count tnum">{sectionCounts.mobile}</span>
            ) : null}
          </button>

          <button
            type="button"
            className={`hub-nav-item ${sidebarSection === "delivered" ? "is-active" : ""}`}
            onClick={() => setSidebarSection("delivered")}
          >
            <CheckCircle2 size={15} aria-hidden="true" />
            <span>选片交付</span>
            {sectionCounts.delivered > 0 && (
              <span className="hub-nav-count tnum">{sectionCounts.delivered}</span>
            )}
          </button>

          <button
            type="button"
            className={`hub-nav-item ${sidebarSection === "archived" ? "is-active" : ""}`}
            onClick={() => setSidebarSection("archived")}
          >
            <Archive size={15} aria-hidden="true" />
            <span>已归档</span>
            {sectionCounts.archived > 0 && (
              <span className="hub-nav-count tnum">{sectionCounts.archived}</span>
            )}
          </button>
        </nav>

        <div className="hub-sidebar-footer">
          {onOpenAppSettings && (
            <button
              type="button"
              className="hub-nav-item"
              onClick={onOpenAppSettings}
              style={{ marginBottom: "8px", width: "100%" }}
            >
              <Settings2 size={15} aria-hidden="true" />
              <span>设置</span>
            </button>
          )}
          <label className="hub-pref-toggle">
            <input
              type="checkbox"
              checked={autoOpenLastProject}
              onChange={(e) => onToggleAutoOpenLast(e.target.checked)}
            />
            <span>下次自动进入上次项目</span>
          </label>
        </div>
      </aside>

      {/* Main Content Workspace */}
      <div className="hub-main-shell">
        <header className="hub-topbar">
          <div className="hub-topbar-left">
            {lastProject ? (
              <button
                type="button"
                className="hub-continue-pill"
                disabled={Boolean(openingProjectId)}
                onClick={() => onOpenProject(lastProject)}
                title={`继续修图：${lastProject.project_name}`}
              >
                <Clock size={13} aria-hidden="true" />
                <span className="hub-continue-label">继续：{lastProject.project_name}</span>
                <ArrowRight size={12} aria-hidden="true" />
              </button>
            ) : (
              <span className="hub-topbar-caption" translate="no">
                PROJECT HUB
              </span>
            )}
          </div>

          <div className="hub-topbar-center">
            <label className="hub-search-pill">
              <Search size={13} aria-hidden="true" />
              <input
                type="search"
                value={searchQuery}
                placeholder="搜索所有项目"
                aria-label="搜索项目名、客户或原片路径"
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery && (
                <button
                  type="button"
                  className="hub-search-clear"
                  aria-label="清空搜索"
                  onClick={() => setSearchQuery("")}
                >
                  <X size={12} />
                </button>
              )}
            </label>
          </div>

          <div className="hub-topbar-right">
            {engineStatus && (
              <button
                type="button"
                className={`hub-engine-pill is-${engineStatus.state}`}
                onClick={() => {
                  if (engineStatus.state === "offline" && onRetryEngineStartup) {
                    onRetryEngineStartup();
                  } else if (onOpenAppSettings) {
                    onOpenAppSettings();
                  }
                }}
                title={
                  engineStatus.state === "ready"
                    ? `${engineStatus.isRemote ? "远端" : "本地"} AI 引擎已就绪${engineStatus.version ? ` · v${engineStatus.version}` : ""}${engineStatus.accelerator ? ` · ${engineStatus.accelerator}` : ""}${engineStatus.endpoint ? ` (${engineStatus.endpoint})` : ""}`
                    : engineStatus.state === "starting"
                      ? "本地 AI 引擎正在后台启动中…"
                      : "引擎尚未连接，点击重新启动并检测连接"
                }
                aria-label={
                  engineStatus.state === "ready"
                    ? engineStatus.isRemote
                      ? "远端引擎已就绪"
                      : "本地引擎已就绪"
                    : engineStatus.state === "starting"
                      ? "引擎启动中"
                      : "引擎未连接，点击重试"
                }
              >
                <span className="hub-engine-pill-dot" aria-hidden="true" />
                <span>
                  {engineStatus.state === "ready"
                    ? engineStatus.isRemote
                      ? "远端就绪"
                      : "引擎就绪"
                    : engineStatus.state === "starting"
                      ? "启动中…"
                      : "引擎未连接"}
                </span>
              </button>
            )}

            {modelPackProgress && modelPackProgress.activeCount > 0 && (
              <button
                type="button"
                className="hub-model-progress-pill tnum"
                onClick={onOpenModelSetup ?? onOpenAiToolbox}
                title={`AI 模型后台下载中（已就绪 ${modelPackProgress.installedCount}/${modelPackProgress.totalCount} 项），点击查看进度或暂停`}
                aria-label={`AI 模型下载进度 ${Math.round(modelPackProgress.overallProgress * 100)}%`}
              >
                <Loader2 size={12} className="spin" aria-hidden="true" />
                <span>AI {Math.round(modelPackProgress.overallProgress * 100)}%</span>
                <span className="hub-model-progress-bar" aria-hidden="true">
                  <span style={{ width: `${Math.max(4, Math.round(modelPackProgress.overallProgress * 100))}%` }} />
                </span>
              </button>
            )}

            {modelPackProgress && modelPackProgress.activeCount === 0 && modelPackProgress.failedCount > 0 && (
              <button
                type="button"
                className="hub-model-progress-pill is-failed"
                onClick={onOpenModelSetup ?? onOpenAiToolbox}
                title={`有 ${modelPackProgress.failedCount} 个 AI 模型下载中断，点击重试`}
                aria-label={`AI 模型有 ${modelPackProgress.failedCount} 项下载中断，点击重试`}
              >
                <span>AI 下载中断</span>
              </button>
            )}

            <button
              type="button"
              className={`hub-icon-btn ${mobileP2pActive ? "is-online" : ""}`}
              onClick={onOpenMobileP2p}
              title="手机联机 / 外拍项目同步"
              aria-label="手机联机"
            >
              <Smartphone size={14} aria-hidden="true" />
              {mobileP2pActive && <span className="hub-live-dot" aria-hidden="true" />}
            </button>

            {onOpenAiToolbox && (
              <button
                type="button"
                className="hub-icon-btn"
                onClick={onOpenAiToolbox}
                title="AI 模型加速中心"
                aria-label="AI 模型加速中心"
              >
                <Cpu size={14} aria-hidden="true" />
              </button>
            )}

            <button
              type="button"
              className="btn btn-glass-accent btn-sm hub-new-btn"
              onClick={() => onOpenCreate()}
            >
              <FolderPlus size={14} aria-hidden="true" />
              <span>新建项目</span>
            </button>
          </div>
        </header>

        <main className="hub-stage">
          <div className="hub-stage-inner">
            {error && (
              <div className="project-hub-alert" role="alert">
                <span>{error}</span>
                {onOpenQuickDraft && (
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={Boolean(openingProjectId)}
                    onClick={onOpenQuickDraft}
                  >
                    进入离线临时工作台
                  </button>
                )}
              </div>
            )}

            {showHeroAndFeatures && (
              <>
                <section className="hub-hero-section" aria-label="快捷入口">
                  <h1 className="hub-section-title">主页</h1>
                  <div className="hub-hero-grid">
                    {/* Primary 2x Hero Card: Photo Import / Drag-and-Drop */}
                    <button
                      type="button"
                      className={`hub-hero-card is-primary ${dragActive ? "is-drag-active" : ""}`}
                      disabled={importingDrop}
                      onClick={() => onOpenCreate()}
                      onDragOver={(e) => {
                        e.preventDefault();
                        if (!dragActive) setDragActive(true);
                      }}
                      onDragLeave={() => setDragActive(false)}
                      onDrop={handleDropZoneDrop}
                    >
                      <span className="hub-hero-dotgrid" aria-hidden="true" />
                      <span className="hub-hero-plus-badge" aria-hidden="true">
                        {importingDrop ? <Loader2 size={20} className="spin" /> : <Plus size={22} strokeWidth={2.2} />}
                      </span>
                      <span className="hub-hero-card-title">
                        {importingDrop ? "正在创建并导入…" : dragActive ? "松手即可创建项目并导入" : "照片导入"}
                      </span>
                      <span className="hub-hero-card-desc">拖动文件夹或点击新建项目导入原片</span>
                    </button>

                    {/* Secondary Hero Card 1: Tether / Mobile Sync */}
                    <button type="button" className="hub-hero-card" onClick={onOpenMobileP2p}>
                      <svg
                        className="hub-hero-corner-qr"
                        viewBox="0 0 44 44"
                        width="44"
                        height="44"
                        fill="none"
                        aria-hidden="true"
                      >
                        <path
                          d="M12 4h8v8h-8V4Zm14 0h14v14H26V4Zm4 4v6h6V8h-6ZM18 16h4v4h-4v-4Zm10 6h4v4h-4v-4Zm8 0h4v8h-4v-8Zm-12 6h6v4h-6v-4Zm12 6h4v6h-4v-6Z"
                          fill="currentColor"
                        />
                      </svg>
                      <span className="hub-hero-icon-box">
                        <Camera size={18} aria-hidden="true" />
                        {mobileP2pActive && <span className="hub-live-dot" aria-hidden="true" />}
                      </span>
                      <span className="hub-hero-card-title">联机拍摄</span>
                      <span className="hub-hero-card-desc">
                        {mobileP2pActive ? "手机联机在线 · 实时同步" : "相机与手机实时同步"}
                      </span>
                    </button>

                    {/* Secondary Hero Card 2: AI Model Center */}
                    <button
                      type="button"
                      className="hub-hero-card"
                      onClick={() => (onOpenAiToolbox ? onOpenAiToolbox() : onOpenCreate())}
                    >
                      <span className="hub-hero-icon-box">
                        <Cpu size={18} aria-hidden="true" />
                      </span>
                      <span className="hub-hero-card-title">AI 工具箱</span>
                      <span className="hub-hero-card-desc">28 模型与暗房加速</span>
                    </button>

                    {/* Secondary Hero Card 3: AI Retouch Assistant */}
                    <button
                      type="button"
                      className="hub-hero-card"
                      disabled={Boolean(openingProjectId)}
                      onClick={() => (onOpenAiAssistant ? onOpenAiAssistant() : onOpenCreate())}
                    >
                      <span className="hub-hero-icon-box">
                        <Sparkles size={18} aria-hidden="true" />
                      </span>
                      <span className="hub-hero-card-title">AI 修图助手</span>
                      <span className="hub-hero-card-desc">自然语言智能修图</span>
                    </button>
                  </div>
                </section>

                {/* Quick Features Strip */}
                <section className="hub-feature-section" aria-label="快捷功能">
                  <div className="hub-subsection-head">
                    <h2>快捷功能</h2>
                  </div>
                  <div className="hub-feature-strip">
                    {QUICK_FEATURES.map((feat) => (
                      <button
                        key={feat.id}
                        type="button"
                        className="hub-feature-card"
                        onClick={() => onOpenCreate(feat.seed)}
                      >
                        <div className="hub-feature-copy">
                          <span className="hub-feature-icon">{renderFeatureIcon(feat.icon)}</span>
                          <span className="hub-feature-title">{feat.title}</span>
                          <span className="hub-feature-sub">{feat.subtitle}</span>
                        </div>
                        <div className="hub-feature-visual" aria-hidden="true">
                          <img src={feat.image} alt="" loading="lazy" />
                        </div>
                      </button>
                    ))}
                  </div>
                </section>
              </>
            )}

            {/* Projects Gallery */}
            <section className="hub-gallery-section" aria-label="项目列表">
              <div className="hub-gallery-bar">
                {showStatusTabs ? (
                  <div className="hub-gallery-tabs" role="tablist" aria-label="按项目状态筛选">
                    {GALLERY_TABS.map((tab) => {
                      const active = statusFilter === tab.id;
                      return (
                        <button
                          key={tab.id}
                          type="button"
                          role="tab"
                          aria-selected={active}
                          className={`hub-tab-btn ${active ? "is-active" : ""}`}
                          onClick={() => setStatusFilter(tab.id)}
                        >
                          <span>{tab.label}</span>
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <div className="hub-gallery-heading">
                    <h2>{sectionHeading[sidebarSection]}</h2>
                  </div>
                )}

                <div className="hub-gallery-controls">
                  <span className="hub-control-chip tnum">全部项目 {filteredProjects.length}</span>

                  <label className="hub-sort-select-wrap" aria-label="排序方式">
                    <select
                      className="hub-sort-select"
                      value={sortMode}
                      onChange={(e) => setSortMode(e.target.value as HubSortMode)}
                    >
                      <option value="opened">上次打开时间</option>
                      <option value="updated">最近更新时间</option>
                      <option value="name">按名称排序</option>
                    </select>
                  </label>

                  <button
                    type="button"
                    className="hub-control-btn"
                    disabled={loading}
                    onClick={onRefresh}
                    title="刷新项目列表"
                  >
                    <RefreshCw size={12} className={loading ? "spin" : ""} aria-hidden="true" />
                    <span>刷新</span>
                  </button>
                </div>
              </div>

              {(loading || engineStarting) && projects.length === 0 ? (
                <div className="project-hub-empty">
                  <Loader2 size={22} className="spin accent-icon" />
                  <p>{engineStarting ? "正在静默启动本地修图引擎…" : "正在加载本地项目库…"}</p>
                </div>
              ) : filteredProjects.length === 0 ? (
                <div className="project-hub-empty">
                  <FolderOpen size={28} className="accent-icon" aria-hidden="true" />
                  <h2>{projects.length === 0 ? "还没有修图项目" : "当前筛选条件下没有匹配项目"}</h2>
                  <p>
                    {projects.length === 0
                      ? "点击上方「照片导入」创建第一个客片项目，或直接将原片文件夹拖入导入；也可开启手机联机接收外拍同步项目。"
                      : "尝试切换上方分组标签或清空搜索关键词。"}
                  </p>
                  <div className="project-hub-empty-actions">
                    <button type="button" className="btn btn-glass-accent" onClick={() => onOpenCreate()}>
                      <FolderPlus size={14} />
                      <span>新建第一个修图项目</span>
                    </button>
                    {onOpenQuickDraft && (
                      <button
                        type="button"
                        className="btn btn-glass"
                        disabled={Boolean(openingProjectId)}
                        onClick={onOpenQuickDraft}
                      >
                        临时快速修单张
                      </button>
                    )}
                  </div>
                </div>
              ) : (
                <div className="hub-project-grid">
                  {filteredProjects.map((project) => {
                    const st = project.status ?? "retouching";
                    const stMeta = PROJECT_STATUS_META[st];
                    const rawCovers = getProjectCoverUrls(project);
                    const coverUrls = rawCovers.filter((url) => !brokenCoverKeys[url]);
                    const stats = project.stats ?? {
                      total_images: project.versions[0]?.image_count ?? 0,
                      kept_images: 0,
                      rejected_images: 0,
                      edited_images: 0,
                    };
                    const isOpening = openingProjectId === project.project_id;
                    const isMenuOpen = menuProjectId === project.project_id;
                    const isDeleting = confirmDeleteId === project.project_id;
                    const collageClass =
                      coverUrls.length >= 3
                        ? "is-collage-3"
                        : coverUrls.length === 2
                          ? "is-collage-2"
                          : coverUrls.length === 1
                            ? "is-collage-1"
                            : "is-empty";

                    return (
                      <article
                        key={project.project_id}
                        className={`hub-project-card ${isMenuOpen ? "is-menu-open" : ""} ${
                          project.project_id === lastProjectId ? "is-recent" : ""
                        }`}
                      >
                        <div className="hub-cover-frame">
                          <button
                            type="button"
                            className={`hub-cover-btn ${collageClass}`}
                            disabled={Boolean(openingProjectId)}
                            onClick={() => onOpenProject(project)}
                            aria-label={`打开项目：${project.project_name}`}
                          >
                            {coverUrls.length > 0 ? (
                              coverUrls.slice(0, 3).map((url, idx) => (
                                <img
                                  key={`${project.project_id}-cover-${idx}`}
                                  src={url}
                                  alt={idx === 0 ? project.project_name : ""}
                                  loading="lazy"
                                  className={`hub-collage-img is-slot-${idx}`}
                                  onError={() =>
                                    setBrokenCoverKeys((prev) =>
                                      prev[url] ? prev : { ...prev, [url]: true },
                                    )
                                  }
                                />
                              ))
                            ) : (
                              <div className="hub-cover-empty">
                                <ImageIcon size={22} aria-hidden="true" />
                                <span>{stats.total_images > 0 ? `${stats.total_images} 张原片` : "待导入原片"}</span>
                              </div>
                            )}

                            {/* Top-left subtle badges only when special */}
                            {(project.origin === "mobile_sync" ||
                              project.origin === "migrated_legacy" ||
                              st === "delivered") && (
                              <div className="hub-cover-top-badges">
                                {project.origin === "mobile_sync" && (
                                  <span className="hub-cover-chip is-mobile">
                                    <Smartphone size={10} aria-hidden="true" />
                                    手机同步
                                  </span>
                                )}
                                {project.origin === "migrated_legacy" && (
                                  <span className="hub-cover-chip">历史</span>
                                )}
                                {st === "delivered" && (
                                  <span className="hub-cover-chip is-ok">已交付</span>
                                )}
                              </div>
                            )}

                            {/* Bottom-left frosted count pill (omit when empty placeholder already communicates it) */}
                            {(coverUrls.length > 0 || stats.total_images > 0) && (
                              <span className="hub-cover-count tnum">
                                {formatCoverCountBadge(stats)}
                              </span>
                            )}

                            {isOpening && (
                              <div className="project-card-opening">
                                <Loader2 size={18} className="spin" />
                                <span>正在载入项目…</span>
                              </div>
                            )}
                          </button>

                          {/* Top-right hover-revealed More menu */}
                          <div
                            className="hub-card-menu-anchor"
                            ref={isMenuOpen ? menuContainerRef : null}
                          >
                            <button
                              type="button"
                              className="hub-card-more-btn"
                              aria-label={`更多操作：${project.project_name}`}
                              aria-expanded={isMenuOpen}
                              aria-haspopup="menu"
                              onClick={(e) => {
                                e.stopPropagation();
                                setConfirmDeleteId(null);
                                setMenuProjectId((cur) =>
                                  cur === project.project_id ? null : project.project_id,
                                );
                              }}
                            >
                              <MoreHorizontal size={15} aria-hidden="true" />
                            </button>

                            {isMenuOpen && (
                              <div className="hub-card-popover pc-glass-l2" role="menu">
                                <button
                                  type="button"
                                  className="hub-popover-item"
                                  role="menuitem"
                                  disabled={Boolean(openingProjectId)}
                                  onClick={() => {
                                    setMenuProjectId(null);
                                    onOpenProject(project);
                                  }}
                                >
                                  <FolderOpen size={13} aria-hidden="true" />
                                  <span>打开项目</span>
                                </button>

                                <button
                                  type="button"
                                  className="hub-popover-item"
                                  role="menuitem"
                                  onClick={() => {
                                    setMenuProjectId(null);
                                    onOpenSettings(project);
                                  }}
                                >
                                  <Settings2 size={13} aria-hidden="true" />
                                  <span>项目设置</span>
                                </button>

                                <div className="hub-popover-divider" />
                                <div className="hub-popover-section-label">
                                  状态 · {stMeta.label}
                                </div>
                                <div className="hub-popover-status-grid">
                                  {PROJECT_STATUS_ORDER.map((item) => {
                                    const active = item === st;
                                    return (
                                      <button
                                        key={item}
                                        type="button"
                                        className={`hub-popover-status-btn ${active ? "is-active" : ""}`}
                                        disabled={busyActionId === project.project_id}
                                        onClick={() => void handleStatusPick(project.project_id, item)}
                                      >
                                        {active && <Check size={10} aria-hidden="true" />}
                                        <span>{PROJECT_STATUS_META[item].label}</span>
                                      </button>
                                    );
                                  })}
                                </div>

                                <div className="hub-popover-divider" />

                                {isDeleting ? (
                                  <div className="hub-popover-delete-box">
                                    <span>仅删除项目索引，原片安全保留</span>
                                    <div className="hub-popover-delete-actions">
                                      <button
                                        type="button"
                                        className="btn btn-glass btn-xs"
                                        disabled={busyActionId === project.project_id}
                                        onClick={() => setConfirmDeleteId(null)}
                                      >
                                        取消
                                      </button>
                                      <button
                                        type="button"
                                        className="btn btn-glass btn-xs hub-danger-confirm"
                                        disabled={busyActionId === project.project_id}
                                        onClick={() => void handleDeleteConfirm(project)}
                                      >
                                        确认删除
                                      </button>
                                    </div>
                                  </div>
                                ) : (
                                  <button
                                    type="button"
                                    className="hub-popover-item is-danger"
                                    role="menuitem"
                                    onClick={() => setConfirmDeleteId(project.project_id)}
                                  >
                                    <Trash2 size={13} aria-hidden="true" />
                                    <span>删除项目</span>
                                  </button>
                                )}
                              </div>
                            )}
                          </div>
                        </div>

                        {/* Clean Frameless 2-Line Meta */}
                        <div className="hub-project-meta">
                          <button
                            type="button"
                            className="hub-project-title-btn"
                            disabled={Boolean(openingProjectId)}
                            onClick={() => onOpenProject(project)}
                            title={project.project_name}
                          >
                            <h3>{project.project_name}</h3>
                            {hasDefaultPresets(project.default_presets) && (
                              <Sparkles
                                size={11}
                                className="hub-title-preset-dot"
                                aria-label="已绑定默认预设"
                              />
                            )}
                          </button>
                          <p className="hub-project-sub tnum">
                            <time dateTime={project.updated_at}>
                              {formatUpdatedTimestamp(project.last_opened_at || project.updated_at)}
                            </time>
                            {project.client_name ? ` · ${project.client_name}` : ""}
                          </p>
                        </div>
                      </article>
                    );
                  })}
                </div>
              )}
            </section>
          </div>
        </main>
      </div>
    </div>
  );
}

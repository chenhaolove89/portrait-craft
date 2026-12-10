import { useMemo, useState } from "react";
import {
  ArrowRight,
  Clock,
  FolderOpen,
  FolderPlus,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  Search,
  Settings2,
  Smartphone,
  Sparkles,
  Trash2,
} from "lucide-react";
import { getProjectCoverUrl } from "../services/projects";
import {
  PROJECT_STATUS_META,
  PROJECT_STATUS_ORDER,
  type ProjectStatus,
  type ProjectSummary,
} from "../types/project";

export interface ProjectHubViewProps {
  projects: ProjectSummary[];
  loading: boolean;
  openingProjectId: string | null;
  error: string | null;
  lastProjectId: string | null;
  autoOpenLastProject: boolean;
  mobileP2pActive: boolean;
  onToggleAutoOpenLast: (enabled: boolean) => void;
  onRefresh: () => void;
  onOpenCreate: () => void;
  onOpenProject: (project: ProjectSummary) => void;
  onOpenSettings: (project: ProjectSummary) => void;
  onChangeStatus: (projectId: string, status: ProjectStatus) => Promise<void>;
  onDeleteProject: (project: ProjectSummary) => Promise<void>;
  onOpenMobileP2p: () => void;
  onOpenQuickDraft?: () => void;
}

function formatRelativeTime(iso: string): string {
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return "";
  const diffMin = Math.floor((Date.now() - ts) / 60_000);
  if (diffMin < 1) return "刚刚更新";
  if (diffMin < 60) return `${diffMin} 分钟前`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr} 小时前`;
  const diffDay = Math.floor(diffHr / 24);
  if (diffDay < 7) return `${diffDay} 天前`;
  return new Date(ts).toLocaleDateString("zh-CN");
}

export function ProjectHubView({
  projects,
  loading,
  openingProjectId,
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
  onOpenQuickDraft,
}: ProjectHubViewProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<ProjectStatus | "all">("all");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyActionId, setBusyActionId] = useState<string | null>(null);

  const lastProject = useMemo(
    () => (lastProjectId ? projects.find((p) => p.project_id === lastProjectId) ?? null : null),
    [projects, lastProjectId],
  );

  const statusCounts = useMemo(() => {
    const counts: Record<string, number> = { all: 0 };
    for (const st of PROJECT_STATUS_ORDER) counts[st] = 0;
    for (const p of projects) {
      const st = p.status ?? "retouching";
      counts[st] = (counts[st] ?? 0) + 1;
      if (st !== "archived") counts.all += 1;
    }
    return counts;
  }, [projects]);

  const filteredProjects = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return projects.filter((p) => {
      const st = p.status ?? "retouching";
      if (statusFilter === "all") {
        if (st === "archived") return false;
      } else if (st !== statusFilter) {
        return false;
      }
      if (!q) return true;
      const hay = `${p.project_name} ${p.client_name ?? ""} ${p.notes ?? ""} ${p.input_dir ?? ""}`.toLowerCase();
      return hay.includes(q);
    });
  }, [projects, searchQuery, statusFilter]);

  const handleDeleteConfirm = async (project: ProjectSummary) => {
    setBusyActionId(project.project_id);
    try {
      await onDeleteProject(project);
      setConfirmDeleteId(null);
    } finally {
      setBusyActionId(null);
    }
  };

  return (
    <div className="project-hub-root">
      <header className="project-hub-header pc-glass-l2">
        <div className="project-hub-brand">
          <span className="workbench-mark">
            <img src="/assets/logo-mark.svg" alt="" width={26} height={26} className="workbench-mark-img" />
          </span>
          <div>
            <div className="project-hub-brand-row">
              <span className="brand-name" translate="no">
                Portrait<strong>Craft</strong>
              </span>
              <span className="brand-tier" translate="no">
                PROJECT HUB
              </span>
            </div>
            <p className="project-hub-subtitle">按客片项目独立管理选片、V2 叠加预设、精修历史与手机外拍同步</p>
          </div>
        </div>

        <div className="project-hub-actions">
          {lastProject && (
            <button
              type="button"
              className="btn btn-glass btn-sm"
              disabled={Boolean(openingProjectId)}
              onClick={() => onOpenProject(lastProject)}
            >
              <Clock size={14} aria-hidden="true" />
              <span>继续：{lastProject.project_name}</span>
              <ArrowRight size={13} aria-hidden="true" />
            </button>
          )}
          <button
            type="button"
            className={`btn btn-glass btn-sm mobile-p2p-header-btn ${mobileP2pActive ? "is-online" : ""}`}
            onClick={onOpenMobileP2p}
            title="开启内嵌 Tailscale 接收手机外拍项目与实时联机原片"
          >
            <Smartphone size={14} aria-hidden="true" />
            <span>手机联机</span>
            {mobileP2pActive && <span className="mobile-p2p-live-dot" aria-hidden="true" />}
          </button>
          <button type="button" className="btn btn-glass-accent btn-sm" onClick={onOpenCreate}>
            <FolderPlus size={15} aria-hidden="true" />
            <span>新建项目</span>
          </button>
        </div>
      </header>

      <main className="project-hub-main">
        <div className="project-hub-toolbar">
          <div className="project-hub-filters" role="tablist" aria-label="按项目状态筛选">
            <button
              type="button"
              role="tab"
              aria-selected={statusFilter === "all"}
              className={`project-filter-pill ${statusFilter === "all" ? "is-active" : ""}`}
              onClick={() => setStatusFilter("all")}
            >
              进行中 ({statusCounts.all})
            </button>
            {PROJECT_STATUS_ORDER.map((st) => (
              <button
                key={st}
                type="button"
                role="tab"
                aria-selected={statusFilter === st}
                className={`project-filter-pill ${statusFilter === st ? "is-active" : ""}`}
                onClick={() => setStatusFilter(st)}
              >
                {PROJECT_STATUS_META[st].label} ({statusCounts[st] ?? 0})
              </button>
            ))}
          </div>

          <div className="project-hub-search-row">
            <label className="project-search-box">
              <Search size={14} aria-hidden="true" />
              <input
                type="search"
                value={searchQuery}
                placeholder="搜索项目名、客户或原片路径…"
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </label>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={loading}
              onClick={onRefresh}
              title="刷新项目列表（同步手机刚新建的外拍项目）"
            >
              <RefreshCw size={13} className={loading ? "spin" : ""} />
              <span>刷新</span>
            </button>
            <label className="project-hub-pref-toggle">
              <input
                type="checkbox"
                checked={autoOpenLastProject}
                onChange={(e) => onToggleAutoOpenLast(e.target.checked)}
              />
              <span>下次启动自动进上次项目</span>
            </label>
          </div>
        </div>

        {error && (
          <div className="project-hub-alert" role="alert">
            <span>{error}</span>
            {onOpenQuickDraft && (
              <button type="button" className="btn btn-glass btn-xs" onClick={onOpenQuickDraft}>
                进入离线临时工作台
              </button>
            )}
          </div>
        )}

        {loading && projects.length === 0 ? (
          <div className="project-hub-empty">
            <Loader2 size={24} className="spin" />
            <p>正在加载本地项目库…</p>
          </div>
        ) : filteredProjects.length === 0 ? (
          <div className="project-hub-empty">
            <FolderOpen size={30} className="accent-icon" aria-hidden="true" />
            <h2>{projects.length === 0 ? "还没有修图项目" : "当前筛选条件下没有匹配项目"}</h2>
            <p>
              {projects.length === 0
                ? "先创建一个客片项目，再导入原片文件夹选片精修；也可直接通过右上角「手机联机」接收手机外拍自动建档的项目。"
                : "尝试切换状态筛选或清空搜索关键词。"}
            </p>
            <div className="project-hub-empty-actions">
              <button type="button" className="btn btn-glass-accent" onClick={onOpenCreate}>
                <FolderPlus size={15} />
                <span>新建第一个修图项目</span>
              </button>
              {onOpenQuickDraft && (
                <button type="button" className="btn btn-glass" onClick={onOpenQuickDraft}>
                  临时快速修单张（不建项目）
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="project-hub-grid">
            {filteredProjects.map((project) => {
              const st = project.status ?? "retouching";
              const stMeta = PROJECT_STATUS_META[st];
              const coverUrl = getProjectCoverUrl(project);
              const stats = project.stats ?? {
                total_images: project.versions[0]?.image_count ?? 0,
                kept_images: 0,
                rejected_images: 0,
                edited_images: 0,
              };
              const isOpening = openingProjectId === project.project_id;
              const isDeleting = confirmDeleteId === project.project_id;

              return (
                <article
                  key={project.project_id}
                  className={`project-card ${project.project_id === lastProjectId ? "is-recent" : ""}`}
                >
                  <button
                    type="button"
                    className="project-card-cover"
                    disabled={Boolean(openingProjectId)}
                    onClick={() => onOpenProject(project)}
                  >
                    {coverUrl ? (
                      <img src={coverUrl} alt={project.project_name} loading="lazy" />
                    ) : (
                      <div className="project-card-placeholder">
                        <ImageIcon size={26} aria-hidden="true" />
                        <span>{stats.total_images > 0 ? `${stats.total_images} 张原片` : "待导入原片"}</span>
                      </div>
                    )}
                    <div className="project-card-badges">
                      <span className={`project-status-badge is-${stMeta.tone}`}>{stMeta.label}</span>
                      {project.origin === "mobile_sync" && (
                        <span className="project-origin-badge is-mobile">
                          <Smartphone size={11} /> 手机同步
                        </span>
                      )}
                      {project.origin === "migrated_legacy" && (
                        <span className="project-origin-badge">历史工作区</span>
                      )}
                    </div>
                    {isOpening && (
                      <div className="project-card-opening">
                        <Loader2 size={18} className="spin" />
                        <span>正在载入项目…</span>
                      </div>
                    )}
                  </button>

                  <div className="project-card-body">
                    <div className="project-card-title-row">
                      <button
                        type="button"
                        className="project-card-title-btn"
                        disabled={Boolean(openingProjectId)}
                        onClick={() => onOpenProject(project)}
                      >
                        <h3>{project.project_name}</h3>
                      </button>
                      <button
                        type="button"
                        className="btn btn-glass btn-icon project-card-gear"
                        aria-label={`项目设置：${project.project_name}`}
                        title="项目设置 / 目录重定位"
                        onClick={() => onOpenSettings(project)}
                      >
                        <Settings2 size={13} />
                      </button>
                    </div>

                    {(project.client_name || project.input_dir) && (
                      <p className="project-card-meta-line" title={project.input_dir || project.client_name}>
                        {project.client_name ? `${project.client_name} · ` : ""}
                        {project.input_dir || "尚未绑定源文件夹"}
                      </p>
                    )}

                    <div className="project-card-stats tnum">
                      <span>{stats.total_images} 张</span>
                      <span>保留 {stats.kept_images}</span>
                      <span>已修 {stats.edited_images}</span>
                      {project.versions.length > 0 && <span>{project.versions.length} 快照</span>}
                      {(project.default_presets?.portrait_preset_id ||
                        project.default_presets?.scene_preset_id) && (
                        <span className="project-preset-tag">
                          <Sparkles size={10} /> 默认预设
                        </span>
                      )}
                    </div>

                    {isDeleting ? (
                      <div className="project-card-delete-confirm">
                        <span>仅删除项目索引，原片安全保留</span>
                        <div>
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
                            className="btn btn-glass btn-xs mobile-p2p-stop-btn"
                            disabled={busyActionId === project.project_id}
                            onClick={() => void handleDeleteConfirm(project)}
                          >
                            确认删除
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="project-card-footer">
                        <time className="project-card-time" dateTime={project.updated_at}>
                          {formatRelativeTime(project.last_opened_at || project.updated_at)}
                        </time>
                        <div className="project-card-footer-actions">
                          <select
                            aria-label={`修改 ${project.project_name} 状态`}
                            className="project-card-status-select"
                            value={st}
                            onChange={(e) =>
                              void onChangeStatus(project.project_id, e.target.value as ProjectStatus)
                            }
                          >
                            {PROJECT_STATUS_ORDER.map((item) => (
                              <option key={item} value={item}>
                                {PROJECT_STATUS_META[item].label}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            className="btn btn-glass btn-icon project-card-trash"
                            aria-label={`删除项目 ${project.project_name}`}
                            title="删除项目（不删除原片）"
                            onClick={() => setConfirmDeleteId(project.project_id)}
                          >
                            <Trash2 size={12} />
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </main>
    </div>
  );
}

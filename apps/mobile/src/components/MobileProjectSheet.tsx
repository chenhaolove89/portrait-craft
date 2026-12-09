import React, { useState } from "react";
import {
  CheckCircle2,
  CopyCheck,
  Download,
  FolderOpen,
  FolderPlus,
  Loader2,
  RefreshCw,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type { MobileUpdateCheckResult } from "../services/mobileUpdater";
import type { MobilePreset, MobileProject } from "../types/mobile";

interface MobileProjectSheetProps {
  open: boolean;
  onClose: () => void;
  projects: MobileProject[];
  activeProject: MobileProject | null;
  presets: readonly MobilePreset[];
  onCreateProject: (name: string, autoPresetId: string | null) => Promise<void>;
  onSwitchProject: (projectId: string) => Promise<void>;
  onDeleteProject: (projectId: string) => Promise<void>;
  onUpdateAutoPreset: (presetId: string | null) => Promise<void>;
  onSyncRecipeToAll: () => Promise<void>;
  onBatchExportProject: () => Promise<void>;
  batchExportProgress: string | null;
  appVersion: string;
  updateResult: MobileUpdateCheckResult | null;
  checkingUpdate: boolean;
  autoUpdateEnabled: boolean;
  onToggleAutoUpdate: (enabled: boolean) => void;
  onCheckUpdateNow: () => void;
  onOpenUpdateModal: () => void;
}

export const MobileProjectSheet: React.FC<MobileProjectSheetProps> = ({
  open,
  onClose,
  projects,
  activeProject,
  presets,
  onCreateProject,
  onSwitchProject,
  onDeleteProject,
  onUpdateAutoPreset,
  onSyncRecipeToAll,
  onBatchExportProject,
  batchExportProgress,
  appVersion,
  updateResult,
  checkingUpdate,
  autoUpdateEnabled,
  onToggleAutoUpdate,
  onCheckUpdateNow,
  onOpenUpdateModal,
}) => {
  const [newName, setNewName] = useState("");
  const [newAutoPreset, setNewAutoPreset] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  if (!open) return null;

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim() || busy) return;
    setBusy(true);
    setErrorText(null);
    try {
      await onCreateProject(newName.trim(), newAutoPreset || null);
      setNewName("");
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label="拍摄项目管理与软件更新">
      <div className="pc-sheet">
        <div className="pc-sheet-grabber" aria-hidden="true" />
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <FolderOpen size={18} />
            <h2>拍摄项目</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label="关闭">
            <X size={18} />
          </button>
        </header>

        <div className="pc-sheet-body">
          {/* Block 1: New Shoot Project & Active Project Auto-Preset */}
          <div className="pc-workflow-card">
            <div className="pc-workflow-head">
              <FolderPlus size={16} />
              <strong>新建拍摄项目</strong>
            </div>
            <p>连上相机后按快门拍的照片会默认自动导入当前项目，并自动套用所选预设。</p>
            <form className="pc-form" onSubmit={handleCreate}>
              <div className="pc-inline-form">
                <input
                  type="text"
                  placeholder="例如：周末外景写真 / ZV-E10 客片"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  maxLength={40}
                />
                <button
                  type="submit"
                  className="pc-btn pc-btn-primary"
                  disabled={busy || !newName.trim()}
                >
                  新建
                </button>
              </div>
              <select
                aria-label="新项目默认预设"
                className="pc-monitor-select"
                value={newAutoPreset}
                onChange={(e) => setNewAutoPreset(e.target.value)}
              >
                <option value="">新项目默认预设：跟随当前屏幕调色</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    进图自动套用：{p.name}
                  </option>
                ))}
              </select>
            </form>

            {activeProject && (
              <label className="pc-field">
                <span>当前项目拍照进图自动预设</span>
                <select
                  className="pc-monitor-select"
                  value={activeProject.autoPresetId ?? ""}
                  onChange={(e) => onUpdateAutoPreset(e.target.value || null)}
                >
                  <option value="">跟随当前屏幕调色配方</option>
                  {presets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}（{p.badge}）
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>

          {/* Block 2: Project List & Batch Recipe Sync */}
          <div className="pc-workflow-card">
            <div className="pc-node-head">
              <strong>项目列表 ({projects.length})</strong>
              <div className="pc-inline-actions">
                <button
                  type="button"
                  className="pc-chip-btn"
                  onClick={async () => {
                    await onSyncRecipeToAll();
                    onClose();
                  }}
                  disabled={!activeProject || activeProject.photoCount <= 1}
                >
                  <CopyCheck size={13} />
                  <span>同步全项目</span>
                </button>
                <button
                  type="button"
                  className="pc-chip-btn pc-chip-accent"
                  disabled={Boolean(batchExportProgress) || !activeProject || activeProject.photoCount === 0}
                  onClick={onBatchExportProject}
                >
                  {batchExportProgress ? (
                    <Loader2 size={13} className="pc-spin" />
                  ) : (
                    <Download size={13} />
                  )}
                  <span>{batchExportProgress || "批量导出"}</span>
                </button>
              </div>
            </div>

            <ul className="pc-project-list">
              {projects.map((proj) => {
                const isCurrent = proj.id === activeProject?.id;
                return (
                  <li key={proj.id} className={`pc-project-row ${isCurrent ? "is-current" : ""}`}>
                    <button
                      type="button"
                      className="pc-project-select-btn"
                      onClick={async () => {
                        await onSwitchProject(proj.id);
                        onClose();
                      }}
                    >
                      <div className="pc-project-thumb">
                        {proj.coverThumbUrl ? (
                          <img src={proj.coverThumbUrl} alt={proj.name} />
                        ) : (
                          <FolderOpen size={16} />
                        )}
                      </div>
                      <div className="pc-project-info">
                        <strong>{proj.name}</strong>
                        <span>
                          {proj.photoCount} 张照片{isCurrent ? " · 当前项目" : ""}
                        </span>
                      </div>
                    </button>

                    {projects.length > 1 && (
                      <button
                        type="button"
                        className="pc-icon-btn pc-icon-sm"
                        title="删除项目"
                        aria-label={`删除项目 ${proj.name}`}
                        onClick={() => onDeleteProject(proj.id)}
                      >
                        <Trash2 size={14} />
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          </div>

          {/* Block 3: App Version & Automatic Updates */}
          <div className="pc-workflow-card">
            <div className="pc-node-head">
              <div className="pc-workflow-head">
                <Sparkles size={15} />
                <strong>软件版本与自动更新（v{appVersion}）</strong>
              </div>
              <button
                type="button"
                className="pc-chip-btn"
                disabled={checkingUpdate}
                onClick={onCheckUpdateNow}
              >
                <RefreshCw size={13} className={checkingUpdate ? "pc-spin" : ""} />
                <span>{checkingUpdate ? "检查中…" : "检查更新"}</span>
              </button>
            </div>

            <label className="pc-check-row">
              <input
                type="checkbox"
                checked={autoUpdateEnabled}
                onChange={(e) => onToggleAutoUpdate(e.target.checked)}
              />
              <span>启动时自动检查 GitHub 新版本（支持应用内一键覆盖升级）</span>
            </label>

            {updateResult?.updateAvailable && updateResult.latestVersion ? (
              <button
                type="button"
                className="pc-btn pc-btn-primary pc-btn-sm"
                onClick={() => {
                  onClose();
                  onOpenUpdateModal();
                }}
              >
                <Download size={14} />
                <span>发现新版本 v{updateResult.latestVersion} · 查看并一键升级</span>
              </button>
            ) : updateResult?.error ? (
              <span className="pc-usb-inline-hint">{updateResult.error}</span>
            ) : updateResult?.checked ? (
              <span className="pc-status-online">
                <CheckCircle2 size={13} />
                <span>当前已是最新版本（v{appVersion}）</span>
              </span>
            ) : null}
          </div>

          {errorText && <div className="pc-feedback pc-feedback-error">{errorText}</div>}
        </div>
      </div>
    </div>
  );
};

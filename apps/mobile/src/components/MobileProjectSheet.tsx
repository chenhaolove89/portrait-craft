import React, { useState } from "react";
import {
  CheckCircle2,
  CopyCheck,
  Download,
  FolderOpen,
  FolderPlus,
  Loader2,
  Radio,
  Trash2,
  X,
} from "lucide-react";
import {
  isDirectoryPickerSupported,
  isTauriNativeRuntime,
} from "../services/cameraAutoImport";
import type {
  CameraWatchStatus,
  MobilePreset,
  MobileProject,
} from "../types/mobile";

interface MobileProjectSheetProps {
  open: boolean;
  onClose: () => void;
  projects: MobileProject[];
  activeProject: MobileProject | null;
  presets: readonly MobilePreset[];
  watchStatus: CameraWatchStatus;
  onCreateProject: (name: string, autoPresetId: string | null) => Promise<void>;
  onSwitchProject: (projectId: string) => Promise<void>;
  onDeleteProject: (projectId: string) => Promise<void>;
  onUpdateAutoPreset: (presetId: string | null) => Promise<void>;
  onSyncRecipeToAll: () => Promise<void>;
  onBatchExportProject: () => Promise<void>;
  batchExportProgress: string | null;
  onStartPickerWatch: (importLatest3: boolean) => Promise<void>;
  onStartNativePathWatch: (folderPath: string, importLatest3: boolean) => Promise<void>;
  onStopLocalWatch: () => void;
}

export const MobileProjectSheet: React.FC<MobileProjectSheetProps> = ({
  open,
  onClose,
  projects,
  activeProject,
  presets,
  watchStatus,
  onCreateProject,
  onSwitchProject,
  onDeleteProject,
  onUpdateAutoPreset,
  onSyncRecipeToAll,
  onBatchExportProject,
  batchExportProgress,
  onStartPickerWatch,
  onStartNativePathWatch,
  onStopLocalWatch,
}) => {
  const [newName, setNewName] = useState("");
  const [newAutoPreset, setNewAutoPreset] = useState<string>("");
  const [nativePath, setNativePath] = useState(activeProject?.watchFolderHint || "");
  const [importLatest3, setImportLatest3] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  if (!open) return null;

  const canUsePicker = isDirectoryPickerSupported();
  const isTauri = isTauriNativeRuntime();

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

  const handlePickerWatch = async () => {
    setBusy(true);
    setErrorText(null);
    try {
      await onStartPickerWatch(importLatest3);
      onClose();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!/abort/i.test(msg)) {
        setErrorText(msg);
      }
    } finally {
      setBusy(false);
    }
  };

  const handleNativeWatch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!nativePath.trim() || busy) return;
    setBusy(true);
    setErrorText(null);
    try {
      await onStartNativePathWatch(nativePath.trim(), importLatest3);
      onClose();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label="拍摄项目与相机自动导图">
      <div className="pc-sheet">
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <FolderOpen size={18} />
            <h2>拍摄项目 & 相机自动导图</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label="关闭">
            <X size={18} />
          </button>
        </header>

        <div className="pc-sheet-body">
          {/* Block 1: On-Device Camera Auto-Import into Active Project */}
          <div className="pc-workflow-card">
            <div className="pc-workflow-head">
              <Radio size={16} />
              <strong>相机拍完自动导入本项目（支持 .ARW / RAW）</strong>
            </div>
            <p>
              监听相机 SD 卡 / OTG 目录或索尼 Creators' App 落盘文件夹（自动识别 <code>DCIM/100MSDCF</code>），按快门 1 秒自动进图并套预设。
            </p>

            {watchStatus.active ? (
              <div className="pc-tether-active">
                <span className="pc-status-online">
                  <CheckCircle2 size={14} />
                  <span>
                    监听中：{watchStatus.label}（已自动导入 {watchStatus.importedCount} 张）
                  </span>
                </span>
                <button
                  type="button"
                  className="pc-btn pc-btn-secondary pc-btn-sm"
                  onClick={onStopLocalWatch}
                >
                  停止监听
                </button>
              </div>
            ) : (
              <>
                <label className="pc-check-row">
                  <input
                    type="checkbox"
                    checked={importLatest3}
                    onChange={(e) => setImportLatest3(e.target.checked)}
                  />
                  <span>开启时顺带导入目录里最近拍的 3 张（否则仅导入此后新拍照片）</span>
                </label>

                {canUsePicker && (
                  <button
                    type="button"
                    className="pc-btn pc-btn-primary"
                    disabled={busy}
                    onClick={handlePickerWatch}
                  >
                    <FolderOpen size={16} />
                    <span>选择相机 / SD卡 / 传图文件夹自动跟拍</span>
                  </button>
                )}

                {(isTauri || !canUsePicker) && (
                  <form className="pc-inline-form" onSubmit={handleNativeWatch}>
                    <input
                      type="text"
                      placeholder="输入本机相机目录，如 /storage/.../DCIM/100MSDCF"
                      value={nativePath}
                      onChange={(e) => setNativePath(e.target.value)}
                    />
                    <button
                      type="submit"
                      className="pc-btn pc-btn-accent"
                      disabled={busy || !nativePath.trim()}
                    >
                      监听
                    </button>
                  </form>
                )}
              </>
            )}

            {activeProject && (
              <label className="pc-field">
                <span>本项目新拍进图默认预设</span>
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

          {/* Block 2: Create New Shoot Project */}
          <div className="pc-workflow-card">
            <div className="pc-workflow-head">
              <FolderPlus size={16} />
              <strong>单独开新拍摄项目</strong>
            </div>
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
                <option value="">默认预设：不指定（跟随当前调色）</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    进图自动套用：{p.name}
                  </option>
                ))}
              </select>
            </form>
          </div>

          {/* Block 3: Project List & Batch Recipe Sync */}
          <div className="pc-workflow-card">
            <div className="pc-node-head">
              <strong>已有拍摄项目（{projects.length}）</strong>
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

          {(errorText || watchStatus.lastError) && (
            <div className="pc-feedback pc-feedback-error">
              {errorText || watchStatus.lastError}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

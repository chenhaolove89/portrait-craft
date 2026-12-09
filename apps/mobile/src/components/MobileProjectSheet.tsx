import React, { useState } from "react";
import {
  CheckCircle2,
  CopyCheck,
  Download,
  FolderOpen,
  FolderPlus,
  Loader2,
  Radio,
  RefreshCw,
  Sparkles,
  Trash2,
  Usb,
  X,
} from "lucide-react";
import {
  isDirectoryPickerSupported,
  isTauriNativeRuntime,
} from "../services/cameraAutoImport";
import type { MobileUpdateCheckResult } from "../services/mobileUpdater";
import type { SonyUsbStatus } from "../services/sonyUsbCamera";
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
  sonyUsbStatus: SonyUsbStatus;
  sonyImportedCount: number;
  onConnectSonyUsb: () => void;
  onOpenLiveMonitor: () => void;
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
  watchStatus,
  sonyUsbStatus,
  sonyImportedCount,
  onConnectSonyUsb,
  onOpenLiveMonitor,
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
            <h2>拍摄项目 · 相机联机 · 更新</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label="关闭">
            <X size={18} />
          </button>
        </header>

        <div className="pc-sheet-body">
          {/* Block 0: Sony Native USB PC Remote Direct Capture */}
          <div className="pc-workflow-card">
            <div className="pc-workflow-head">
              <Usb size={16} />
              <strong>索尼相机 USB 直连（PC 遥控 · 拍照档自动进片）</strong>
            </div>
            <p>
              相机保持拍照档，打开 <code>MENU → 网络 → PC 遥控功能</code> 并设保存目的地为
              「电脑+拍摄装置」，插 C 线后按快门即可自动导入 <code>.ARW</code> / <code>.JPG</code> 原片。
            </p>
            {sonyUsbStatus.pcRemoteActive ? (
              <div className="pc-tether-active">
                <span className="pc-status-online">
                  <CheckCircle2 size={14} />
                  <span>
                    已联机：{sonyUsbStatus.model || "Sony 相机"}（已自动进片 {sonyImportedCount} 张）
                  </span>
                </span>
                <button
                  type="button"
                  className="pc-btn pc-btn-primary pc-btn-sm"
                  onClick={() => {
                    onClose();
                    onOpenLiveMonitor();
                  }}
                >
                  打开实时取景
                </button>
              </div>
            ) : (
              <div className="pc-inline-actions">
                <button
                  type="button"
                  className="pc-btn pc-btn-primary pc-btn-sm"
                  onClick={() => {
                    onConnectSonyUsb();
                    onClose();
                    onOpenLiveMonitor();
                  }}
                >
                  <Usb size={14} />
                  <span>连接索尼 USB 相机</span>
                </button>
                {sonyUsbStatus.hintMessage && (
                  <span className="pc-usb-inline-hint">{sonyUsbStatus.hintMessage}</span>
                )}
              </div>
            )}
          </div>

          {/* Block 1: On-Device Camera Auto-Import into Active Project */}
          <div className="pc-workflow-card">
            <div className="pc-workflow-head">
              <Radio size={16} />
              <strong>文件夹自动导图（SD 读卡器 / 无线传图目录）</strong>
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

          {/* Block 4: App Version & Automatic Updates */}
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
              <span>启动时自动检查 GitHub 新版本（每 4 小时至多一次，应用内一键下载更新）</span>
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

import { LanguageSelect } from "./LanguageSelect";
import { t, useLocale } from "../i18n";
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
  useLocale();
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
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label={t("project.manage")}>
      <div className="pc-sheet">
        <div className="pc-sheet-grabber" aria-hidden="true" />
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <FolderOpen size={18} />
            <h2>{t("project.shoots")}</h2>
            <LanguageSelect />
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label={t("common.close")}>
            <X size={18} />
          </button>
        </header>

        <div className="pc-sheet-body">
          {/* Block 1: New Shoot Project & Active Project Auto-Preset */}
          <div className="pc-workflow-card">
            <div className="pc-workflow-head">
              <FolderPlus size={16} />
              <strong>{t("project.new")}</strong>
            </div>
            <p>{t("project.autoImport")}</p>
            <form className="pc-form" onSubmit={handleCreate}>
              <div className="pc-inline-form">
                <input
                  type="text"
                  placeholder={t("project.example")}
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  maxLength={40}
                />
                <button
                  type="submit"
                  className="pc-btn pc-btn-primary"
                  disabled={busy || !newName.trim()}
                >
                  {t("project.createShort")}</button>
              </div>
              <select
                aria-label={t("project.newPreset")}
                className="pc-monitor-select"
                value={newAutoPreset}
                onChange={(e) => setNewAutoPreset(e.target.value)}
              >
                <option value="">{t("project.newFollow")}</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {t("project.autoApply", { name: p.name })}
                  </option>
                ))}
              </select>
            </form>

            {activeProject && (
              <label className="pc-field">
                <span>{t("project.autoPreset")}</span>
                <select
                  className="pc-monitor-select"
                  value={activeProject.autoPresetId ?? ""}
                  onChange={(e) => onUpdateAutoPreset(e.target.value || null)}
                >
                  <option value="">{t("project.follow")}</option>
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
              <strong>{t("project.list", { count: projects.length })}</strong>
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
                  <span>{t("project.sync")}</span>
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
                  <span>{batchExportProgress || t("project.batch")}</span>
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
                          {t("project.count", { count: proj.photoCount })}{isCurrent ? t("project.current") : ""}
                        </span>
                      </div>
                    </button>

                    {projects.length > 1 && (
                      <button
                        type="button"
                        className="pc-icon-btn pc-icon-sm"
                        title={t("project.delete")}
                        aria-label={t("project.deleteNamed", { name: proj.name })}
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
                <strong>{t("update.autoTitle", { version: appVersion })}</strong>
              </div>
              <button
                type="button"
                className="pc-chip-btn"
                disabled={checkingUpdate}
                onClick={onCheckUpdateNow}
              >
                <RefreshCw size={13} className={checkingUpdate ? "pc-spin" : ""} />
                <span>{checkingUpdate ? t("update.checking") : t("update.check")}</span>
              </button>
            </div>

            <label className="pc-check-row">
              <input
                type="checkbox"
                checked={autoUpdateEnabled}
                onChange={(e) => onToggleAutoUpdate(e.target.checked)}
              />
              <span>{t("update.auto")}</span>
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
                <span>{t("update.view", { version: updateResult.latestVersion })}</span>
              </button>
            ) : updateResult?.error ? (
              <span className="pc-usb-inline-hint">{updateResult.error}</span>
            ) : updateResult?.checked ? (
              <span className="pc-status-online">
                <CheckCircle2 size={13} />
                <span>{t("update.upToDate", { version: appVersion })}</span>
              </span>
            ) : null}
          </div>

          {errorText && <div className="pc-feedback pc-feedback-error">{errorText}</div>}
        </div>
      </div>
    </div>
  );
};

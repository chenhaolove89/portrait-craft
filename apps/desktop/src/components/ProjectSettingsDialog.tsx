import { useEffect, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open as openNativeDialog } from "@tauri-apps/plugin-dialog";
import { AlertTriangle, FolderOpen, FolderSync, Loader2, Save, Settings2, X } from "lucide-react";
import {
  PROJECT_STATUS_META,
  PROJECT_STATUS_ORDER,
  type ProjectRelinkRequest,
  type ProjectRelinkResult,
  type ProjectStatus,
  type ProjectSummary,
  type ProjectUpdateRequest,
} from "../types/project";
import type { PresetV2 } from "../types/api";

export interface ProjectSettingsDialogProps {
  open: boolean;
  project: ProjectSummary | null;
  offlinePaths?: string[];
  presetsV2: PresetV2[];
  onClose: () => void;
  onSave: (projectId: string, payload: ProjectUpdateRequest) => Promise<void>;
  onRelink?: (projectId: string, payload: ProjectRelinkRequest) => Promise<ProjectRelinkResult | void>;
}

export function ProjectSettingsDialog({
  open,
  project,
  offlinePaths = [],
  presetsV2,
  onClose,
  onSave,
  onRelink,
}: ProjectSettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [projectName, setProjectName] = useState("");
  const [clientName, setClientName] = useState("");
  const [notes, setNotes] = useState("");
  const [status, setStatus] = useState<ProjectStatus>("culling");
  const [outputDir, setOutputDir] = useState("");
  const [portraitPresetId, setPortraitPresetId] = useState("");
  const [scenePresetId, setScenePresetId] = useState("");
  const [oldPrefix, setOldPrefix] = useState("");
  const [newDir, setNewDir] = useState("");
  const [busy, setBusy] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [relinkNotice, setRelinkNotice] = useState<string | null>(null);

  const portraitPresets = presetsV2.filter((p) => p.kind === "portrait");
  const scenePresets = presetsV2.filter((p) => p.kind === "scene");

  const projectId = project?.project_id ?? null;
  const projectRef = useRef(project);
  projectRef.current = project;

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (open && !node.open) {
      try {
        node.showModal?.();
      } catch {
        node.setAttribute("open", "true");
      }
    } else if (!open && node.open) {
      node.close?.();
    }
  }, [open]);

  useEffect(() => {
    const current = projectRef.current;
    if (!open || !current) return;
    setProjectName(current.project_name);
    setClientName(current.client_name ?? "");
    setNotes(current.notes ?? "");
    setStatus(current.status ?? "culling");
    setOutputDir(current.output_dir ?? "");
    setPortraitPresetId(current.default_presets?.portrait_preset_id ?? "");
    setScenePresetId(current.default_presets?.scene_preset_id ?? "");
    setOldPrefix(current.input_dir || current.source_dirs?.[0] || "");
    setNewDir("");
    setErrorText(null);
    setRelinkNotice(null);
  }, [open, projectId]);

  const pickDirectory = async (setter: (val: string) => void, title: string) => {
    if (!isTauri()) return;
    try {
      const picked = await openNativeDialog({ directory: true, multiple: false, title });
      if (typeof picked === "string" && picked.trim()) setter(picked.trim());
    } catch {
      // Ignore cancel
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!project || !projectName.trim() || busy) return;
    setBusy(true);
    setErrorText(null);
    const prevPortraitId = project.default_presets?.portrait_preset_id ?? "";
    const prevSceneId = project.default_presets?.scene_preset_id ?? "";
    try {
      await onSave(project.project_id, {
        project_name: projectName.trim(),
        client_name: clientName.trim(),
        notes: notes.trim(),
        status,
        output_dir: outputDir.trim(),
        default_presets: {
          portrait_preset_id: portraitPresetId || null,
          portrait_strength:
            portraitPresetId === prevPortraitId
              ? (project.default_presets?.portrait_strength ?? 1.0)
              : 1.0,
          scene_preset_id: scenePresetId || null,
          scene_strength:
            scenePresetId === prevSceneId
              ? (project.default_presets?.scene_strength ?? 1.0)
              : 1.0,
          legacy_preset: project.default_presets?.legacy_preset ?? null,
        },
      });
      onClose();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRelinkClick = async () => {
    if (!project || !onRelink || !oldPrefix.trim() || !newDir.trim() || busy) return;
    setBusy(true);
    setErrorText(null);
    setRelinkNotice(null);
    try {
      const res = await onRelink(project.project_id, {
        old_prefix: oldPrefix.trim(),
        new_dir: newDir.trim(),
      });
      if (res && res.relinked_count === 0) {
        setErrorText("未匹配到任何可恢复的原片，请检查原目录前缀与新目录位置。");
      } else if (res && res.still_missing_count > 0) {
        setRelinkNotice(
          `已重新定位 ${res.relinked_count} 张原片，仍有 ${res.still_missing_count} 张处于离线状态。`,
        );
      } else {
        setRelinkNotice("原片目录已重新定位，离线照片已恢复。");
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  if (!open || !project) return null;

  return (
    <dialog
      ref={dialogRef}
      className="project-modal-dialog pc-glass-dialog"
      aria-labelledby="project-settings-title"
      {...({ closedby: busy ? "none" : "any" } as Record<string, unknown>)}
      onKeyDown={(event) => event.stopPropagation()}
      onCancel={(event) => {
        event.preventDefault();
        if (!busy) onClose();
      }}
      onClose={(event) => {
        if (open && busy) {
          const node = event.currentTarget;
          try {
            node.showModal?.();
          } catch {
            node.setAttribute("open", "true");
          }
          return;
        }
        if (open && !busy) onClose();
      }}
    >
      <form className="project-modal-shell" onSubmit={(e) => void handleSubmit(e)}>
        <header className="shortcuts-header">
          <div className="shortcuts-title-wrap">
            <Settings2 size={18} className="accent-icon" aria-hidden="true" />
            <h1 id="project-settings-title">项目设置</h1>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            aria-label="关闭项目设置"
            disabled={busy}
            onClick={onClose}
          >
            <X size={15} aria-hidden="true" />
          </button>
        </header>

        <div className="project-form-grid">
          <label className="project-field">
            <span>项目名称 *</span>
            <input
              type="text"
              required
              maxLength={120}
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
            />
          </label>

          <label className="project-field">
            <span>项目进度状态</span>
            <select value={status} onChange={(e) => setStatus(e.target.value as ProjectStatus)}>
              {PROJECT_STATUS_ORDER.map((st) => (
                <option key={st} value={st}>
                  {PROJECT_STATUS_META[st].label}
                </option>
              ))}
            </select>
          </label>

          <label className="project-field">
            <span>客户 / 拍摄主题</span>
            <input
              type="text"
              maxLength={120}
              value={clientName}
              onChange={(e) => setClientName(e.target.value)}
            />
          </label>

          <label className="project-field">
            <span>默认导出目录</span>
            <div className="project-path-row">
              <input
                type="text"
                value={outputDir}
                placeholder="例如 D:\Exports\客片"
                onChange={(e) => setOutputDir(e.target.value)}
              />
              {isTauri() && (
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  onClick={() => void pickDirectory(setOutputDir, "选择项目默认导出目录")}
                >
                  <FolderOpen size={13} />
                </button>
              )}
            </div>
          </label>

          <label className="project-field">
            <span>默认人像预设</span>
            <select value={portraitPresetId} onChange={(e) => setPortraitPresetId(e.target.value)}>
              <option value="">不自动套用</option>
              {portraitPresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>

          <label className="project-field">
            <span>默认场景调色预设</span>
            <select value={scenePresetId} onChange={(e) => setScenePresetId(e.target.value)}>
              <option value="">不自动套用</option>
              {scenePresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>

          <label className="project-field project-field-full">
            <span>项目备注</span>
            <textarea
              rows={2}
              maxLength={2000}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
          </label>
        </div>

        {onRelink && (
          <div className="project-relink-box">
            <div className="project-relink-head">
              {offlinePaths.length > 0 ? (
                <AlertTriangle size={14} className="warn-icon" aria-hidden="true" />
              ) : (
                <FolderSync size={14} aria-hidden="true" />
              )}
              <strong>
                {offlinePaths.length > 0
                  ? `检测到 ${offlinePaths.length} 张原片离线，可重新定位源目录`
                  : "原片目录迁移重定位（换盘符或移动文件夹后使用）"}
              </strong>
            </div>
            <div className="project-relink-inputs">
              <input
                type="text"
                placeholder="原目录前缀（如 E:\Shoot01）"
                value={oldPrefix}
                onChange={(e) => setOldPrefix(e.target.value)}
              />
              <div className="project-path-row">
                <input
                  type="text"
                  placeholder="新目录位置（如 D:\Archive\Shoot01）"
                  value={newDir}
                  onChange={(e) => setNewDir(e.target.value)}
                />
                {isTauri() && (
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    onClick={() => void pickDirectory(setNewDir, "选择新的原片文件夹")}
                  >
                    <FolderOpen size={13} />
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={busy || !oldPrefix.trim() || !newDir.trim()}
                  onClick={() => void handleRelinkClick()}
                >
                  重定位
                </button>
              </div>
            </div>
            {relinkNotice && <div className="mobile-p2p-feedback is-info">{relinkNotice}</div>}
          </div>
        )}

        {errorText && (
          <div className="mobile-p2p-feedback is-error" role="alert">
            {errorText}
          </div>
        )}

        <footer className="project-modal-footer">
          <button type="button" className="btn btn-glass btn-sm" disabled={busy} onClick={onClose}>
            取消
          </button>
          <button
            type="submit"
            className="btn btn-glass-accent btn-sm"
            disabled={busy || !projectName.trim()}
          >
            {busy ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
            <span>保存项目设置</span>
          </button>
        </footer>
      </form>
    </dialog>
  );
}

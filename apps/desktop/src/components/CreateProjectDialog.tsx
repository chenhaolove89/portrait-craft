import { presetText } from "../services/presetText";
import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open as openNativeDialog } from "@tauri-apps/plugin-dialog";
import { FolderOpen, FolderPlus, Loader2, Sparkles, X } from "lucide-react";
import { formatDefaultProjectName } from "../services/projects";
import type { PresetV2 } from "../types/api";
import type { ProjectCreateRequest, ProjectDefaultPresets } from "../types/project";

export interface CreateProjectSeed {
  titleSuffix?: string;
  inputDir?: string;
  defaultPresets?: ProjectDefaultPresets;
}

export interface CreateProjectDialogProps {
  open: boolean;
  existingNames: string[];
  presetsV2: PresetV2[];
  seed?: CreateProjectSeed | null;
  onClose: () => void;
  onCreate: (payload: ProjectCreateRequest) => Promise<void>;
}

export function CreateProjectDialog({
  open,
  existingNames,
  presetsV2,
  seed,
  onClose,
  onCreate,
}: CreateProjectDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const initialized = useRef(false);
  const [projectName, setProjectName] = useState("");
  const [clientName, setClientName] = useState("");
  const [notes, setNotes] = useState("");
  const [inputDir, setInputDir] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [recursive, setRecursive] = useState(false);
  const [portraitPresetId, setPortraitPresetId] = useState("");
  const [scenePresetId, setScenePresetId] = useState("");
  const [busy, setBusy] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  const portraitPresets = presetsV2.filter((p) => p.kind === "portrait");
  const scenePresets = presetsV2.filter((p) => p.kind === "scene");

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
    if (!open) {
      initialized.current = false;
      return;
    }
    if (initialized.current) return;
    initialized.current = true;
    const baseName = formatDefaultProjectName(new Date(), existingNames);
    if (seed?.titleSuffix) {
      const today = baseName.slice(0, 10);
      setProjectName(`${today} ${seed.titleSuffix}`);
    } else {
      setProjectName(baseName);
    }
    setClientName("");
    setNotes("");
    setInputDir(seed?.inputDir ?? "");
    setOutputDir("");
    setRecursive(false);
    setPortraitPresetId(seed?.defaultPresets?.portrait_preset_id ?? "");
    setScenePresetId(seed?.defaultPresets?.scene_preset_id ?? "");
    setErrorText(null);
  }, [open, existingNames, seed]);

  const pickDirectory = async (setter: (val: string) => void, title: string) => {
    if (!isTauri()) return;
    try {
      const picked = await openNativeDialog({ directory: true, multiple: false, title });
      if (typeof picked === "string" && picked.trim()) {
        setter(picked.trim());
      }
    } catch {
      // User cancelled or dialog unavailable.
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = projectName.trim();
    if (!cleanName || busy) return;
    setBusy(true);
    setErrorText(null);
    const defaults = seed?.defaultPresets;
    try {
      await onCreate({
        project_name: cleanName,
        client_name: clientName.trim(),
        notes: notes.trim(),
        input_dir: inputDir.trim(),
        output_dir: outputDir.trim(),
        recursive,
        default_presets: {
          portrait_preset_id: portraitPresetId || null,
          portrait_strength: portraitPresetId === defaults?.portrait_preset_id ? (defaults?.portrait_strength ?? 1) : 1,
          scene_preset_id: scenePresetId || null,
          scene_strength: scenePresetId === defaults?.scene_preset_id ? (defaults?.scene_strength ?? 1) : 1,
        },
      });
      onClose();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  if (!open) return null;

  return (
    <dialog
      ref={dialogRef}
      className="project-modal-dialog pc-glass-dialog"
      aria-labelledby="create-project-title"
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
            <FolderPlus size={18} className="accent-icon" aria-hidden="true" />
            <h1 id="create-project-title">{tr("createProjectDialog.newProject")}</h1>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            aria-label={tr("createProjectDialog.closeNewProjectDialog")}
            disabled={busy}
            onClick={onClose}
          >
            <X size={15} aria-hidden="true" />
          </button>
        </header>

        <div className="project-form-grid">
          <label className="project-field">
            <span>{tr("createProjectDialog.projectName")}</span>
            <input
              type="text"
              required
              maxLength={120}
              autoFocus
              value={projectName}
              placeholder={tr("createProjectDialog.eG20261210Outdoor")}
              onChange={(e) => setProjectName(e.target.value)}
            />
          </label>

          <label className="project-field">
            <span>{tr("createProjectDialog.clientOrThemeOptional")}</span>
            <input
              type="text"
              maxLength={120}
              value={clientName}
              placeholder={tr("createProjectDialog.eGAlexSunset")}
              onChange={(e) => setClientName(e.target.value)}
            />
          </label>

          <label className="project-field project-field-full">
            <span>{tr("createProjectDialog.sourceFolderOptionalImportLaterIf")}</span>
            <div className="project-path-row">
              <input
                type="text"
                value={inputDir}
                placeholder={tr("createProjectDialog.dPhotos20261210Link")}
                onChange={(e) => setInputDir(e.target.value)}
              />
              {isTauri() && (
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  onClick={() => void pickDirectory(setInputDir, tr("createProjectDialog.chooseOriginalsFolder"))}
                >
                  <FolderOpen size={13} />
                  <span>{tr("createProjectDialog.browse")}</span>
                </button>
              )}
            </div>
            {inputDir.trim() && (
              <label className="project-inline-check">
                <input
                  type="checkbox"
                  checked={recursive}
                  onChange={(e) => setRecursive(e.target.checked)}
                />
                <span>{tr("createProjectDialog.includeSubfolders")}</span>
              </label>
            )}
          </label>

          <label className="project-field">
            <span>
              <Sparkles size={12} aria-hidden="true" /> {tr("createProjectDialog.defaultPortraitPresetOptional")}
            </span>
            <select value={portraitPresetId} onChange={(e) => setPortraitPresetId(e.target.value)}>
              <option value="">{tr("createProjectDialog.noAutoApply")}</option>
              {portraitPresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {presetText(p).name}
                </option>
              ))}
            </select>
          </label>

          <label className="project-field">
            <span>
              <Sparkles size={12} aria-hidden="true" /> {tr("createProjectDialog.defaultScenePresetOptional")}
            </span>
            <select value={scenePresetId} onChange={(e) => setScenePresetId(e.target.value)}>
              <option value="">{tr("createProjectDialog.noAutoApply")}</option>
              {scenePresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {presetText(p).name}
                </option>
              ))}
            </select>
          </label>

          <label className="project-field project-field-full">
            <span>{tr("createProjectDialog.defaultOutputFolderOptional")}</span>
            <div className="project-path-row">
              <input
                type="text"
                value={outputDir}
                placeholder={tr("createProjectDialog.eGDExports202612")}
                onChange={(e) => setOutputDir(e.target.value)}
              />
              {isTauri() && (
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  onClick={() => void pickDirectory(setOutputDir, tr("createProjectDialog.chooseDefaultOutputFolder"))}
                >
                  <FolderOpen size={13} />
                  <span>{tr("createProjectDialog.browse")}</span>
                </button>
              )}
            </div>
          </label>

          <label className="project-field project-field-full">
            <span>{tr("createProjectDialog.projectNotesOptional")}</span>
            <textarea
              rows={2}
              maxLength={2000}
              value={notes}
              placeholder={tr("createProjectDialog.eG20RetouchedPhotosNatural")}
              onChange={(e) => setNotes(e.target.value)}
            />
          </label>
        </div>

        {errorText && (
          <div className="mobile-p2p-feedback is-error" role="alert">
            {errorText}
          </div>
        )}

        <footer className="project-modal-footer">
          <button type="button" className="btn btn-glass btn-sm" disabled={busy} onClick={onClose}>
            {tr("aiModelCenterDialog.cancel")}
          </button>
          <button
            type="submit"
            className="btn btn-glass-accent btn-sm"
            disabled={busy || !projectName.trim()}
          >
            {busy ? <Loader2 size={14} className="spin" /> : <FolderPlus size={14} />}
            <span>{inputDir.trim() ? tr("createProjectDialog.createAndImport") : tr("createProjectDialog.createAndOpen")}</span>
          </button>
        </footer>
      </form>
    </dialog>
  );
}

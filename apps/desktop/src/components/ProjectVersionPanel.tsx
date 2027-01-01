import { tr } from "../i18n";
import { formatDate, formatNumber } from "../i18n";
import { useCallback, useEffect, useState } from "react";
import { Check, History, RefreshCw, RotateCcw, Save } from "lucide-react";
import { createProjectSnapshot, listProjects, prepareProjectRestore } from "../services/projects";
import { collectProjectImages, projectForFolder } from "../services/projectSnapshots";
import type { CullingState } from "../services/culling";
import type { ImageEditHistory } from "../services/workspace";
import type { ComputeMode, FolderInspection, WorkbenchRecipe } from "../types/api";
import type { ProjectRestoreResult, ProjectSummary } from "../types/project";
import "../styles/project.css";

interface ProjectVersionPanelProps {
  activeProjectId?: string;
  activeProjectName?: string;
  inputDir: string;
  outputDir: string;
  computeMode: ComputeMode;
  images: FolderInspection["images"];
  culling: CullingState;
  histories: Record<string, ImageEditHistory>;
  fallbackRecipe: WorkbenchRecipe;
  previewPath: string;
  onRestore: (result: ProjectRestoreResult) => Promise<void>;
  onProjectUpdated?: (project: ProjectSummary) => void;
  onNotice: (message: string) => void;
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : tr("projectVersionPanel.versionOperationFailedTryAgainLater");
}

export function ProjectVersionPanel(props: ProjectVersionPanelProps) {
  const { activeProjectId, activeProjectName, inputDir, outputDir, computeMode, images, culling, histories, fallbackRecipe, previewPath } = props;
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(activeProjectId ?? null);
  const [name, setName] = useState(activeProjectName || tr("projectVersionPanel.portraitProject"));
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [blocked, setBlocked] = useState<ProjectRestoreResult | null>(null);
  const [pendingRestore, setPendingRestore] = useState<ProjectRestoreResult | null>(null);
  const selected = activeProjectId
    ? (projects.find((project) => project.project_id === activeProjectId) ?? null)
    : (projects.find((project) => project.project_id === selectedId) ?? projectForFolder(projects, inputDir));

  const refresh = useCallback(async () => {
    setBusy("refresh");
    setError(null);
    try {
      setProjects(await listProjects());
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(null);
    }
  }, []);

  useEffect(() => {
    setSelectedId(activeProjectId ?? null);
    setPendingRestore(null);
    setBlocked(null);
  }, [activeProjectId]);

  useEffect(() => {
    if (activeProjectName) {
      setName(activeProjectName);
      if (activeProjectId) {
        setProjects((current) =>
          current.map((project) =>
            project.project_id === activeProjectId && project.project_name !== activeProjectName
              ? { ...project, project_name: activeProjectName }
              : project,
          ),
        );
      }
    }
  }, [activeProjectId, activeProjectName]);

  useEffect(() => { void refresh(); }, [refresh]);

  const save = async () => {
    if (busy) return;
    if (!inputDir.trim()) {
      setError(tr("projectVersionPanel.openAPhotoFolderBeforeSaving"));
      setNotice(null);
      setBlocked(null);
      setPendingRestore(null);
      return;
    }
    if (!outputDir.trim()) {
      setError(tr("projectVersionPanel.chooseAnOutputFolderInDelivery"));
      setNotice(null);
      setBlocked(null);
      setPendingRestore(null);
      return;
    }
    setBusy("create");
    setError(null);
    setNotice(null);
    setBlocked(null);
    setPendingRestore(null);
    try {
      const created = await createProjectSnapshot({
        ...(activeProjectId ? { project_id: activeProjectId } : {}),
        project_name: name,
        note,
        input_dir: inputDir,
        output_dir: outputDir,
        compute_mode: computeMode,
        selected_path: previewPath,
        images: collectProjectImages({ images, previewPath, histories, fallbackRecipe, culling }),
      });
      setProjects((current) => [
        created.project,
        ...current.filter((project) => project.project_id !== created.project.project_id),
      ]);
      setSelectedId(created.project.project_id);
      props.onProjectUpdated?.(created.project);
      const message = tr("projectVersionPanel.savedVersionWithRecipesAndPicks", { version: created.snapshot.version, image_count: created.snapshot.image_count });
      setNotice(message);
      props.onNotice(message);
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(null);
    }
  };

  const restore = async (projectId: string, versionId: string) => {
    if (busy) return;
    if (activeProjectId && projectId !== activeProjectId) {
      setError(tr("app.onlyVersionsOfTheCurrentProject"));
      return;
    }
    setBusy(versionId);
    setError(null);
    setNotice(null);
    setBlocked(null);
    setPendingRestore(null);
    try {
      const result = await prepareProjectRestore(projectId, versionId);
      if (!result.can_restore) {
        setBlocked(result);
        return;
      }
      setPendingRestore(result);
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(null);
    }
  };

  const confirmRestore = async () => {
    if (!pendingRestore || busy) return;
    const result = pendingRestore;
    setBusy(result.snapshot.version_id);
    setError(null);
    try {
      await props.onRestore(result);
      setPendingRestore(null);
      setNotice(tr("projectVersionPanel.restoredVersionDependenciesChecked", { version: result.snapshot.version }));
      setSelectedId(result.project.project_id);
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(null);
    }
  };

  return <details className="project-versions">
    <summary><History size={14} /> {tr("projectVersionPanel.projectVersions")} <span>{selected?.versions.length ?? 0} {tr("projectVersionPanel.snapshots")}</span></summary>
    <div className="project-version-toolbar">
      {!activeProjectId && projects.length > 0 && <select aria-label={tr("projectVersionPanel.savedProjects")} value={selected?.project_id ?? ""}
        onChange={(event) => {
          setSelectedId(event.target.value || null);
          setBlocked(null);
          setPendingRestore(null);
        }}>
        <option value="">{tr("projectVersionPanel.chooseSavedProject")}</option>
        {projects.map((project) => <option value={project.project_id} key={project.project_id}>
          {project.project_name} · {tr("projectVersionPanel.count", { count: formatNumber(project.versions.length) })}
        </option>)}
      </select>}
      {activeProjectId && (
        <span className="project-version-active-label">
          {tr("appSettingsDialog.currentProject")} {selected?.project_name || activeProjectName || tr("projectVersionPanel.currentProject")}
        </span>
      )}
      <button type="button" className="project-version-refresh" aria-label={tr("projectVersionPanel.refreshVersions")}
        title={tr("projectVersionPanel.reloadVersions")} disabled={!!busy} onClick={() => void refresh()}><RefreshCw size={13} /></button>
    </div>
    <label className="field">{tr("projectVersionPanel.projectName")}<input value={name} maxLength={120} onChange={(event) => setName(event.target.value)} /></label>
    <label className="field">{tr("projectVersionPanel.versionNotes")}<textarea value={note} maxLength={500} rows={2}
      placeholder={tr("projectVersionPanel.eGNaturalSkinAfterClient")} onChange={(event) => setNote(event.target.value)} /></label>
    <button type="button" className="btn btn-secondary project-save" disabled={!!busy || (!images.length && !previewPath)}
      onClick={() => void save()}><Save size={13} />{busy === "create" ? tr("collaborationPanel.saving") : tr("projectVersionPanel.saveVersion")}</button>
    <p className="project-version-help">{tr("projectVersionPanel.savesSettingsStrokesRatingsAndComments")}</p>
    {error && <p className="project-version-error" role="alert">{error}</p>}
    {notice && <p className="project-version-notice" role="status"><Check size={13} />{notice}</p>}
    {blocked && <div className="project-version-blocked" role="alert">
      <strong>{tr("projectVersionPanel.version")} {blocked.snapshot.version} {tr("projectVersionPanel.cannotBeRestoredYet")}</strong>
      <p>{tr("projectVersionPanel.recoverMissingOriginalsOrLutsAnd")}</p>
      <ul>{blocked.issues.map((issue) => <li key={issue}>{issue}</li>)}</ul>
    </div>}
    {pendingRestore && <div className="project-version-blocked" role="status">
      <strong>{tr("projectVersionPanel.restoreVersion", { project: pendingRestore.project.project_name, version: pendingRestore.snapshot.version })}</strong>
      <p>
        {tr("projectVersionPanel.dependenciesCheckedReplaceSettingsAndPicks")} {pendingRestore.snapshot.images.length} {tr("projectVersionPanel.photosOriginalsAndOtherProjectHistories")}
      </p>
      <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
        <button type="button" className="btn btn-accent" disabled={!!busy} onClick={() => void confirmRestore()}>
          {tr("projectVersionPanel.confirmRestore")}
        </button>
        <button type="button" className="btn btn-secondary" disabled={!!busy} onClick={() => setPendingRestore(null)}>
          {tr("aiModelCenterDialog.cancel")}
        </button>
      </div>
    </div>}
    <div className="project-version-list">
      {selected?.versions.map((version) => <div className="project-version-row" key={version.version_id}>
        <div><strong>{tr(version.image_count === 1 ? "projectVersionPanel.versionPhoto" : "projectVersionPanel.versionPhotos", { version: version.version, count: formatNumber(version.image_count) })}</strong>
          {version.note && <span>{version.note}</span>}
          <time dateTime={version.created_at}>{formatDate(version.created_at)}</time></div>
        <button type="button" className="btn btn-secondary" disabled={!!busy}
          onClick={() => void restore(selected.project_id, version.version_id)}>
          <RotateCcw size={12} />{busy === version.version_id ? tr("appSettingsDialog.checking") : tr("projectVersionPanel.checkAndRestore")}</button>
      </div>)}
    </div>
    {!projects.length && !error && <p className="project-version-help">{tr("projectVersionPanel.savedVersionsRemainAvailableAfterEngine")}</p>}
  </details>;
}

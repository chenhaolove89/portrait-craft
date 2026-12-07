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
  inputDir: string;
  outputDir: string;
  computeMode: ComputeMode;
  images: FolderInspection["images"];
  culling: CullingState;
  histories: Record<string, ImageEditHistory>;
  fallbackRecipe: WorkbenchRecipe;
  previewPath: string;
  onRestore: (result: ProjectRestoreResult) => Promise<void>;
  onNotice: (message: string) => void;
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : "项目版本操作失败，请稍后重试。";
}

export function ProjectVersionPanel(props: ProjectVersionPanelProps) {
  const { inputDir, outputDir, computeMode, images, culling, histories, fallbackRecipe, previewPath } = props;
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [name, setName] = useState("人像项目");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [blocked, setBlocked] = useState<ProjectRestoreResult | null>(null);
  const selected = projects.find((project) => project.project_id === selectedId) ?? projectForFolder(projects, inputDir);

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

  useEffect(() => { void refresh(); }, [refresh]);

  const save = async () => {
    if (busy) return;
    setBusy("create");
    setError(null);
    setNotice(null);
    setBlocked(null);
    try {
      const created = await createProjectSnapshot({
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
      const message = `已保存第 ${created.snapshot.version} 版，包含 ${created.snapshot.image_count} 张照片的配方与选片。`;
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
    setBusy(versionId);
    setError(null);
    setNotice(null);
    setBlocked(null);
    try {
      const result = await prepareProjectRestore(projectId, versionId);
      if (!result.can_restore) {
        setBlocked(result);
        return;
      }
      const confirmed = window.confirm(
        `恢复“${result.project.project_name}”第 ${result.snapshot.version} 版？\n\n` +
        `将替换这 ${result.snapshot.images.length} 张照片当前的配方和选片状态；原图不会被修改。` +
        "其他项目的本地历史会保留。建议先保存当前版本。",
      );
      if (!confirmed) return;
      await props.onRestore(result);
      setNotice(`已恢复第 ${result.snapshot.version} 版，依赖检查通过。`);
      setSelectedId(projectId);
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(null);
    }
  };

  return <details className="project-versions">
    <summary><History size={14} /> 项目版本 <span>{selected?.versions.length ?? 0} 个快照</span></summary>
    <div className="project-version-toolbar">
      {projects.length > 0 && <select aria-label="已保存项目" value={selected?.project_id ?? ""}
        onChange={(event) => { setSelectedId(event.target.value || null); setBlocked(null); }}>
        <option value="">选择已保存项目</option>
        {projects.map((project) => <option value={project.project_id} key={project.project_id}>
          {project.project_name} · {project.versions.length} 版
        </option>)}
      </select>}
      <button type="button" className="project-version-refresh" aria-label="刷新项目版本"
        title="重新读取项目版本" disabled={!!busy} onClick={() => void refresh()}><RefreshCw size={13} /></button>
    </div>
    <label className="field">项目名称<input value={name} maxLength={120} onChange={(event) => setName(event.target.value)} /></label>
    <label className="field">版本备注<textarea value={note} maxLength={500} rows={2}
      placeholder="例如：客户第一轮意见后的自然肤色版本" onChange={(event) => setNote(event.target.value)} /></label>
    <button type="button" className="btn btn-secondary project-save" disabled={!!busy || (!images.length && !previewPath)}
      onClick={() => void save()}><Save size={13} />{busy === "create" ? "正在保存…" : "保存当前版本"}</button>
    <p className="project-version-help">保存已加载照片的当前配方、局部画笔、评分和意见。快照不复制原图，也不是云端备份。</p>
    {error && <p className="project-version-error" role="alert">{error}</p>}
    {notice && <p className="project-version-notice" role="status"><Check size={13} />{notice}</p>}
    {blocked && <div className="project-version-blocked" role="alert">
      <strong>第 {blocked.snapshot.version} 版暂时不能恢复</strong>
      <p>请先恢复缺失的原图／LUT，或处理已变化的原图。当前工作台没有被替换。</p>
      <ul>{blocked.issues.map((issue) => <li key={issue}>{issue}</li>)}</ul>
    </div>}
    <div className="project-version-list">
      {selected?.versions.map((version) => <div className="project-version-row" key={version.version_id}>
        <div><strong>第 {version.version} 版 · {version.image_count} 张</strong>
          {version.note && <span>{version.note}</span>}
          <time dateTime={version.created_at}>{new Date(version.created_at).toLocaleString("zh-CN")}</time></div>
        <button type="button" className="btn btn-secondary" disabled={!!busy}
          onClick={() => void restore(selected.project_id, version.version_id)}>
          <RotateCcw size={12} />{busy === version.version_id ? "正在检查…" : "检查并恢复"}</button>
      </div>)}
    </div>
    {!projects.length && !error && <p className="project-version-help">保存第一个版本后，即使后端重启也能找回。</p>}
  </details>;
}

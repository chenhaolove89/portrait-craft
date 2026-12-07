import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { Cloud, Cpu, FolderOpen, Layers, PanelRight, Upload, Workflow } from "lucide-react";
import { ExportSettings } from "./EditWorkbench";
import { PhotoThumbnail } from "./PhotoLibrary";
import type { ComputeMode, FolderInspection, WorkbenchRecipe } from "../types/api";

export type WorkbenchMode = "library" | "edit" | "delivery";

const MODES = [
  ["library", "图库"], ["edit", "精修"], ["delivery", "交付"],
] as const;

interface WorkbenchHeaderProps {
  mode: WorkbenchMode;
  onMode: (mode: WorkbenchMode) => void;
  assistantOpen: boolean;
  onToggleAssistant: () => void;
  pendingJobs: number;
  offline: boolean;
  action: ReactNode;
}

export function WorkbenchHeader({
  mode, onMode, assistantOpen, onToggleAssistant, pendingJobs, offline, action,
}: WorkbenchHeaderProps) {
  return (
    <header className="workbench-header">
      <div className="workbench-brand">
        <span className="workbench-mark"><Layers size={19} aria-hidden="true" /></span>
        <span>Portrait <strong>Craft</strong></span>
      </div>
      <nav className="workbench-nav" aria-label="工作区">
        {MODES.map(([key, label]) => (
          <button type="button" key={key} aria-current={mode === key ? "page" : undefined}
            onClick={() => onMode(key)}>{label}</button>
        ))}
      </nav>
      <div className="workbench-header-actions">
        {offline ? (
          <span className="text-warn" role="status">后端离线</span>
        ) : pendingJobs > 0 && mode !== "delivery" && (
          <button type="button" className="btn btn-secondary job-shortcut"
            onClick={() => onMode("delivery")} title="查看导出队列"><Workflow size={15} />{pendingJobs}</button>
        )}
        <button type="button" className="btn btn-secondary assistant-toggle"
          aria-pressed={assistantOpen} aria-controls="workbench-assistant" onClick={onToggleAssistant}>
          <PanelRight size={16} /> 助手
        </button>
        {action}
      </div>
    </header>
  );
}

interface FolderFieldProps {
  label: string;
  value: string;
  placeholder: string;
  disabled?: boolean;
  onChange: (path: string) => void;
  onNotice: (message: string) => void;
}

function FolderField({ label, value, placeholder, disabled, onChange, onNotice }: FolderFieldProps) {
  const [choosing, setChoosing] = useState(false);

  async function pickFolder() {
    setChoosing(true);
    try {
      const directory = await open({ title: label, directory: true, multiple: false });
      if (directory) onChange(directory);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "无法打开文件夹选择窗口。");
    } finally {
      setChoosing(false);
    }
  }

  return (
    <div className="folder-field">
      <label className="field">
        <span>{label}</span>
        <input type="text" value={value} title={value} placeholder={placeholder} disabled={disabled || choosing}
          onChange={(event) => onChange(event.target.value)} />
      </label>
      {isTauri() && <button type="button" className="btn btn-secondary btn-icon"
        title={`浏览${label}`} aria-label={`浏览${label}`} disabled={disabled || choosing}
        onClick={() => void pickFolder()}><FolderOpen size={16} /></button>}
    </div>
  );
}

interface GalleryInspectorProps {
  inputDir: string;
  recursive: boolean;
  inspecting: boolean;
  photo?: FolderInspection["images"][number];
  onInspect: (path: string, recursive: boolean) => void;
  onNotice: (message: string) => void;
  children: ReactNode;
}

export function GalleryInspector({
  inputDir, recursive, inspecting, photo, onInspect, onNotice, children,
}: GalleryInspectorProps) {
  const [path, setPath] = useState(inputDir);
  const [subfolders, setSubfolders] = useState(recursive);
  useEffect(() => setPath(inputDir), [inputDir]);
  useEffect(() => setSubfolders(recursive), [recursive]);

  return (
    <div className="inspector-stack">
      <section className="inspector-card">
        <h2 className="inspector-title">导入照片</h2>
        <form className="folder-form" onSubmit={(event) => {
          event.preventDefault();
          onInspect(path, subfolders);
        }}>
          <FolderField label="照片文件夹" value={path} placeholder="输入或粘贴文件夹路径"
            onChange={setPath} onNotice={onNotice} disabled={inspecting} />
          <div className="folder-actions">
            <label className="inline-check">
              <input type="checkbox" checked={subfolders} disabled={inspecting}
                onChange={(event) => setSubfolders(event.target.checked)} /> 包含子文件夹
            </label>
            <button type="submit" className="btn btn-secondary" disabled={!path.trim() || inspecting}>
              <FolderOpen size={15} />{inspecting ? "正在载入…" : "载入"}
            </button>
          </div>
        </form>
      </section>
      {photo && (
        <section className="inspector-card gallery-selection">
          <div className="gallery-selection-photo"><PhotoThumbnail path={photo.path} edge={640} /></div>
          <div className="gallery-selection-name" title={photo.path}>{photo.filename}</div>
        </section>
      )}
      <div className="inspector-card inspector-details">{children}</div>
    </div>
  );
}

interface DeliveryInspectorProps {
  outputDir: string;
  onOutputDir: (path: string) => void;
  computeMode: ComputeMode;
  onComputeMode: (mode: ComputeMode) => void;
  recipe: WorkbenchRecipe;
  onRecipe: (recipe: WorkbenchRecipe, label?: string) => void;
  canRunBatch: boolean;
  isSubmitting: boolean;
  onRunBatch: () => void;
  onNotice: (message: string) => void;
}

export function DeliveryInspector({
  outputDir, onOutputDir, computeMode, onComputeMode, recipe, onRecipe,
  canRunBatch, isSubmitting, onRunBatch, onNotice,
}: DeliveryInspectorProps) {
  return (
    <div className="inspector-stack">
      <section className="inspector-card">
        <h2 className="inspector-title">导出设置</h2>
        <FolderField label="导出文件夹" value={outputDir} placeholder="输入或粘贴导出路径"
          onChange={onOutputDir} onNotice={onNotice} />
        <ExportSettings recipe={recipe} onChange={onRecipe} />
      </section>

      <details className="inspector-card inspector-details">
        <summary>处理选项</summary>
        <div className="compute-toggle" role="group" aria-label="计算方式">
          <button type="button" className={`compute-btn ${computeMode === "local" ? "active" : ""}`}
            aria-pressed={computeMode === "local"} onClick={() => onComputeMode("local")}><Cpu size={15} /> 本机</button>
          <button type="button" className={`compute-btn ${computeMode === "cloud" ? "active" : ""}`}
            aria-pressed={computeMode === "cloud"} onClick={() => onComputeMode("cloud")}><Cloud size={15} /> 云端</button>
        </div>
        <button type="button" className="btn btn-secondary btn-run" disabled={!canRunBatch || isSubmitting}
          onClick={onRunBatch}><Upload size={15} />批量应用当前参数</button>
      </details>
    </div>
  );
}

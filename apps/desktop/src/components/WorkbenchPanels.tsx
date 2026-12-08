import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cloud,
  Copy,
  Cpu,
  FileImage,
  FolderOpen,
  Keyboard,
  Layers,
  LayoutGrid,
  PackageCheck,
  Redo2,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Undo2,
  Upload,
  Workflow,
  X,
} from "lucide-react";
import { ExportSettings } from "./EditWorkbench";
import { EyeLoupePanel } from "./EyeLoupePanel";
import { PhotoThumbnail } from "./PhotoLibrary";
import type {
  BurstGroup,
  ComputeMode,
  FolderInspection,
  HealthReport,
  PhotoCullAnalysis,
  WorkbenchRecipe,
} from "../types/api";

export type WorkbenchMode = "library" | "edit" | "delivery";

const MODES = [
  ["library", "图库", LayoutGrid],
  ["edit", "精修", SlidersHorizontal],
  ["delivery", "交付", PackageCheck],
] as const;

interface WorkbenchHeaderProps {
  mode: WorkbenchMode;
  onMode: (mode: WorkbenchMode) => void;
  assistantOpen: boolean;
  onToggleAssistant: () => void;
  pendingJobs: number;
  offline: boolean;
  health: HealthReport | null;
  healthError: string | null;
  onRefreshHealth: () => void;
  currentFileLabel?: string;
  resolutionLabel?: string;
  colorSpaceLabel?: string;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  syncCount: number;
  onOpenSync?: () => void;
  onOpenShortcuts: () => void;
  onOpenFiles: (paths: string[]) => void;
  onOpenFolder: (folder: string) => void;
  onNotice: (message: string) => void;
  action: ReactNode;
}

export function WorkbenchHeader({
  mode,
  onMode,
  assistantOpen,
  onToggleAssistant,
  pendingJobs,
  offline,
  health,
  healthError,
  onRefreshHealth,
  currentFileLabel,
  resolutionLabel,
  colorSpaceLabel,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  syncCount,
  onOpenSync,
  onOpenShortcuts,
  onOpenFiles,
  onOpenFolder,
  onNotice,
  action,
}: WorkbenchHeaderProps) {
  const [healthDialogOpen, setHealthDialogOpen] = useState(false);
  const [quickOpenKind, setQuickOpenKind] = useState<"files" | "folder" | null>(null);
  const [quickInput, setQuickInput] = useState("");
  const healthDialogRef = useRef<HTMLDialogElement>(null);
  const quickDialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const node = healthDialogRef.current;
    if (!node) return;
    if (healthDialogOpen && !node.open) node.showModal();
    if (!healthDialogOpen && node.open) node.close();
  }, [healthDialogOpen]);

  useEffect(() => {
    const node = quickDialogRef.current;
    if (!node) return;
    if (quickOpenKind && !node.open) node.showModal();
    if (!quickOpenKind && node.open) node.close();
  }, [quickOpenKind]);

  async function handlePickFiles() {
    if (isTauri()) {
      try {
        const selected = await open({
          title: "选择人像照片",
          directory: false,
          multiple: true,
          filters: [
            {
              name: "人像图像",
              extensions: ["jpg", "jpeg", "png", "webp", "tif", "tiff", "heic", "heif", "dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2"],
            },
          ],
        });
        const list = Array.isArray(selected) ? selected : selected ? [selected] : [];
        if (list.length) onOpenFiles(list);
        return;
      } catch (error) {
        onNotice(error instanceof Error ? error.message : "无法打开文件选择窗口。");
      }
    }
    setQuickInput("");
    setQuickOpenKind("files");
  }

  async function handlePickFolder() {
    if (isTauri()) {
      try {
        const folder = await open({ title: "打开照片文件夹", directory: true, multiple: false });
        if (typeof folder === "string" && folder) {
          onOpenFolder(folder);
          return;
        }
        return;
      } catch (error) {
        onNotice(error instanceof Error ? error.message : "无法打开文件夹选择窗口。");
      }
    }
    setQuickInput("");
    setQuickOpenKind("folder");
  }

  const localCompute = health?.compute?.local ?? {};
  const missingLocalModels = [
    localCompute.body_pose_model === false ? "pose_landmarker_full.task" : null,
    localCompute.clothing_segmentation === false ? "selfie_multiclass_256x256.tflite" : null,
  ].filter(Boolean) as string[];

  return (
    <>
      <header className="workbench-header">
        <div className="workbench-header-left">
          <button
            type="button"
            className="workbench-brand-btn"
            onClick={() => setHealthDialogOpen(true)}
            title={offline ? "引擎未连接 · 点击查看诊断" : "查看引擎与模型健康状态"}
          >
            <span className="workbench-mark"><Layers size={16} aria-hidden="true" /></span>
            <span className="brand-name">Portrait <strong>Craft</strong></span>
            <span className="brand-tier">STUDIO</span>
            <span
              className={`header-dot ${offline ? "offline" : missingLocalModels.length ? "warn" : "online"}`}
              aria-hidden="true"
            />
          </button>

          <nav className="workbench-nav" aria-label="工作区">
            {MODES.map(([key, label, Icon]) => (
              <button
                type="button"
                key={key}
                aria-current={mode === key ? "page" : undefined}
                onClick={() => onMode(key)}
              >
                <Icon size={14} aria-hidden="true" />
                <span>{label}</span>
              </button>
            ))}
          </nav>

          <div className="header-quick-open" role="group" aria-label="快速导入">
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              onClick={() => void handlePickFiles()}
              title="打开单张或多张人像文件"
            >
              <FileImage size={13} /><span>打开文件</span>
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              onClick={() => void handlePickFolder()}
              title="打开整个拍摄文件夹"
            >
              <FolderOpen size={13} /><span>打开文件夹</span>
            </button>
          </div>
        </div>

        <div className="workbench-header-center">
          {currentFileLabel ? (
            <div className="header-file-meta" title={currentFileLabel}>
              <span className="header-file-name">{currentFileLabel}</span>
              {resolutionLabel && <span className="header-meta-badge">{resolutionLabel}</span>}
              {colorSpaceLabel && <span className="header-meta-badge subtle">{colorSpaceLabel}</span>}
            </div>
          ) : (
            <span className="header-file-empty">拖入照片或文件夹即可开始精修</span>
          )}
        </div>

        <div className="workbench-header-actions">
          {offline ? (
            <button
              type="button"
              className="status-chip status-chip-warn"
              onClick={() => setHealthDialogOpen(true)}
            >
              后端离线
            </button>
          ) : pendingJobs > 0 && mode !== "delivery" ? (
            <button
              type="button"
              className="btn btn-secondary btn-xs job-shortcut"
              onClick={() => onMode("delivery")}
              title="查看导出队列"
            >
              <Workflow size={13} /><span>{pendingJobs} 进行中</span>
            </button>
          ) : null}

          {mode === "edit" && (
            <div className="header-history-group" role="group" aria-label="撤销与重做">
              <button
                type="button"
                className="btn btn-secondary btn-icon"
                disabled={!canUndo}
                onClick={onUndo}
                title="撤销 (Ctrl+Z)"
                aria-label="撤销"
              >
                <Undo2 size={14} />
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-icon"
                disabled={!canRedo}
                onClick={onRedo}
                title="重做 (Ctrl+Y)"
                aria-label="重做"
              >
                <Redo2 size={14} />
              </button>
            </div>
          )}

          {mode === "edit" && onOpenSync && (
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              disabled={syncCount < 1}
              onClick={onOpenSync}
              title={syncCount > 0 ? `同步当前参数到选中的 ${syncCount} 张照片` : "在胶片带 Ctrl/Shift 多选照片后可同步参数"}
            >
              <Copy size={13} /><span>同步{syncCount > 0 ? ` (${syncCount})` : ""}</span>
            </button>
          )}

          <button
            type="button"
            className="btn btn-secondary btn-icon"
            onClick={onOpenShortcuts}
            title="快捷键速查 (?)"
            aria-label="快捷键速查"
          >
            <Keyboard size={14} />
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-xs assistant-toggle"
            aria-pressed={assistantOpen}
            aria-controls="workbench-assistant"
            onClick={onToggleAssistant}
          >
            <Sparkles size={13} /><span>AI 助手</span>
          </button>

          {action}
        </div>
      </header>

      {healthDialogOpen && (
        <dialog
          ref={healthDialogRef}
          className="health-dialog"
          aria-labelledby="health-dialog-title"
          {...({ closedby: "any" } as Record<string, unknown>)}
          onCancel={(event) => { event.preventDefault(); setHealthDialogOpen(false); }}
        >
          <div className="health-dialog-shell">
            <header className="health-dialog-header">
              <div className="health-dialog-title">
                <Activity size={17} className="accent-icon" aria-hidden="true" />
                <h1 id="health-dialog-title">本地引擎与模型状态</h1>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-icon"
                onClick={() => setHealthDialogOpen(false)}
                aria-label="关闭诊断窗口"
              >
                <X size={15} />
              </button>
            </header>

            {healthError ? (
              <div className="health-alert is-error">
                <AlertTriangle size={16} aria-hidden="true" />
                <div>
                  <strong>后端服务未连接</strong>
                  <p>{healthError}</p>
                  <code>cd backend && uv run portrait-craft doctor</code>
                </div>
              </div>
            ) : health ? (
              <div className="health-grid">
                <div className="health-summary-row">
                  <span className="health-badge is-ok"><CheckCircle2 size={13} /> API v{health.version} 在线</span>
                  <span className="health-badge">{health.mcp.tool_count} 个 MCP 工具已挂载</span>
                </div>

                <div className="health-tool-list">
                  {[health.tools.photocraft, health.tools.darktable, health.tools.lightcraft].map((tool) => (
                    <div key={tool.tool} className="health-tool-row">
                      <span>{tool.tool}</span>
                      <span className={tool.available ? "is-ok" : "is-warn"}>
                        {tool.available ? (tool.version || "可用") : "未检测到"}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="health-model-box">
                  <strong>本地 AI 模型权重检查</strong>
                  {missingLocalModels.length ? (
                    <p className="health-hint-warn">
                      缺少权重：{missingLocalModels.join("、")}。请放到 <code>backend/src/portrait_craft/models/</code> 后重试。
                    </p>
                  ) : (
                    <p className="health-hint-ok">人像皮肤 / 姿态 / 人体分割模型均已就绪。</p>
                  )}
                </div>
              </div>
            ) : (
              <p className="field-hint">正在读取引擎自检信息…</p>
            )}

            <footer className="health-dialog-footer">
              <button type="button" className="btn btn-secondary" onClick={onRefreshHealth}>
                <RefreshCw size={14} /> 重新自检
              </button>
              <button type="button" className="btn btn-primary" onClick={() => setHealthDialogOpen(false)}>
                关闭
              </button>
            </footer>
          </div>
        </dialog>
      )}

      {quickOpenKind && (
        <dialog
          ref={quickDialogRef}
          className="quick-open-dialog"
          aria-labelledby="quick-open-title"
          {...({ closedby: "any" } as Record<string, unknown>)}
          onCancel={(event) => { event.preventDefault(); setQuickOpenKind(null); }}
        >
          <form
            className="quick-open-form"
            onSubmit={(event) => {
              event.preventDefault();
              const trimmed = quickInput.trim();
              if (!trimmed) return;
              if (quickOpenKind === "folder") {
                onOpenFolder(trimmed.replace(/^"(.*)"$/, "$1"));
              } else {
                const paths = trimmed
                  .split(/\r?\n/)
                  .map((line) => line.trim().replace(/^"(.*)"$/, "$1"))
                  .filter(Boolean);
                if (paths.length) onOpenFiles(paths);
              }
              setQuickOpenKind(null);
            }}
          >
            <header className="health-dialog-header">
              <h1 id="quick-open-title">
                {quickOpenKind === "folder" ? "输入照片文件夹路径" : "输入照片文件路径"}
              </h1>
              <button
                type="button"
                className="btn btn-secondary btn-icon"
                onClick={() => setQuickOpenKind(null)}
                aria-label="关闭窗口"
              >
                <X size={15} />
              </button>
            </header>
            <label className="field">
              <span>{quickOpenKind === "folder" ? "本机文件夹完整路径" : "本机照片路径（可换行输入多张）"}</span>
              {quickOpenKind === "folder" ? (
                <input
                  type="text"
                  value={quickInput}
                  placeholder="例如：D:\Photos\PortraitSession"
                  onChange={(event) => setQuickInput(event.target.value)}
                  autoFocus
                />
              ) : (
                <textarea
                  rows={4}
                  value={quickInput}
                  placeholder="每行粘贴一个本机照片路径"
                  onChange={(event) => setQuickInput(event.target.value)}
                  autoFocus
                />
              )}
            </label>
            <footer className="health-dialog-footer">
              <button type="button" className="btn btn-secondary" onClick={() => setQuickOpenKind(null)}>
                取消
              </button>
              <button type="submit" className="btn btn-primary" disabled={!quickInput.trim()}>
                载入工作台
              </button>
            </footer>
          </form>
        </dialog>
      )}
    </>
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
        onClick={() => void pickFolder()}><FolderOpen size={15} /></button>}
    </div>
  );
}

interface GalleryInspectorProps {
  inputDir: string;
  recursive: boolean;
  inspecting: boolean;
  photo?: FolderInspection["images"][number];
  analysis?: PhotoCullAnalysis;
  burstGroup?: BurstGroup;
  aiAnalyzing?: boolean;
  isManualBest?: boolean;
  isAiDismissed?: boolean;
  onRunAiCull?: () => void;
  onSetManualBest?: () => void;
  onDismissAi?: () => void;
  onRestoreAi?: () => void;
  onSplitFromGroup?: () => void;
  onInspect: (path: string, recursive: boolean) => void;
  onNotice: (message: string) => void;
  children: ReactNode;
}

export function GalleryInspector({
  inputDir,
  recursive,
  inspecting,
  photo,
  analysis,
  burstGroup,
  aiAnalyzing = false,
  isManualBest = false,
  isAiDismissed = false,
  onRunAiCull,
  onSetManualBest,
  onDismissAi,
  onRestoreAi,
  onSplitFromGroup,
  onInspect,
  onNotice,
  children,
}: GalleryInspectorProps) {
  const [path, setPath] = useState(inputDir);
  const [subfolders, setSubfolders] = useState(recursive);
  useEffect(() => setPath(inputDir), [inputDir]);
  useEffect(() => setSubfolders(recursive), [recursive]);

  return (
    <div className="inspector-stack">
      {photo && (
        <EyeLoupePanel
          photoPath={photo.path}
          filename={photo.filename}
          analysis={analysis}
          group={burstGroup}
          analyzing={aiAnalyzing}
          isManualBest={isManualBest}
          isAiDismissed={isAiDismissed}
          onRunAiCull={onRunAiCull}
          onSetManualBest={onSetManualBest}
          onDismissAi={onDismissAi}
          onRestoreAi={onRestoreAi}
          onSplitFromGroup={onSplitFromGroup}
        />
      )}
      {photo && (
        <details className="inspector-card inspector-details gallery-selection" open={!analysis}>
          <summary>
            <span>当前照片预览</span>
            <span className="gallery-selection-summary-name">{photo.filename}</span>
          </summary>
          <div className="gallery-selection-photo"><PhotoThumbnail path={photo.path} edge={640} /></div>
          <div className="gallery-selection-name" title={photo.path}>{photo.filename}</div>
        </details>
      )}
      <details className="inspector-card inspector-details" open={!photo}>
        <summary>导入照片</summary>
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
            <button type="submit" className="btn btn-accent" disabled={!path.trim() || inspecting}>
              <FolderOpen size={14} />{inspecting ? "正在载入…" : "载入图库"}
            </button>
          </div>
        </form>
      </details>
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
  sessionToneConsistency?: boolean;
  onSessionToneConsistency?: (enabled: boolean) => void;
  canRunBatch: boolean;
  isSubmitting: boolean;
  onRunBatch: () => void;
  onNotice: (message: string) => void;
}

export function DeliveryInspector({
  outputDir, onOutputDir, computeMode, onComputeMode, recipe, onRecipe,
  sessionToneConsistency = false, onSessionToneConsistency,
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

      <details className="inspector-card inspector-details" open>
        <summary>算力与批量处理</summary>
        <div className="compute-toggle" role="group" aria-label="计算方式">
          <button type="button" className={`compute-btn ${computeMode === "local" ? "active" : ""}`}
            aria-pressed={computeMode === "local"} onClick={() => onComputeMode("local")}><Cpu size={14} /> 本机引擎</button>
          <button type="button" className={`compute-btn ${computeMode === "cloud" ? "active" : ""}`}
            aria-pressed={computeMode === "cloud"} onClick={() => onComputeMode("cloud")}><Cloud size={14} /> 云端节点</button>
        </div>
        {onSessionToneConsistency && (
          <label className="geometry-toggle delivery-consistency-toggle">
            <input
              type="checkbox"
              checked={sessionToneConsistency}
              onChange={(event) => onSessionToneConsistency(event.target.checked)}
            />
            同场次肤色一致（跨图人物肤色对齐）
          </label>
        )}
        <button type="button" className="btn btn-secondary btn-run" disabled={!canRunBatch || isSubmitting}
          onClick={onRunBatch}><Upload size={14} />批量应用当前参数</button>
      </details>
    </div>
  );
}

import { Cpu, Cloud, FolderSearch, Play, ShieldCheck, Layers } from "lucide-react";
import { ColorMatchPanel } from "./ColorMatchPanel";
import { EditWorkbench } from "./EditWorkbench";
import { PresetLibrary } from "./PresetLibrary";
import { ProjectVersionPanel } from "./ProjectVersionPanel";
import { CollaborationPanel } from "./CollaborationPanel";
import type { SharedWorkspaceController } from "../services/useSharedWorkspace";
import type { CullingState } from "../services/culling";
import type { EditHistoryEntry, ImageEditHistory } from "../services/workspace";
import type { ProjectRestoreResult } from "../types/project";
import type { LocalEditorState } from "./LocalBrushControls";
import type {
  BatchJobStatus,
  ComputeMode,
  EditSettings,
  FaceRegion,
  FolderInspection,
  PresetConfig,
  WorkbenchRecipe,
} from "../types/api";

interface LeftControlPanelProps {
  inputDir: string;
  outputDir: string;
  recursive: boolean;
  selectedPreset: string;
  computeMode: ComputeMode;
  presets: PresetConfig[];
  inspection: FolderInspection | null;
  culling: CullingState;
  histories: Record<string, ImageEditHistory>;
  collaboration: SharedWorkspaceController;
  onRestoreProject: (result: ProjectRestoreResult) => Promise<void>;
  onNotice: (message: string) => void;
  jobs: BatchJobStatus[];
  activeJobId: string | null;
  isSubmitting: boolean;
  recipe: WorkbenchRecipe;
  previewImage?: string;
  localEditorState: LocalEditorState;
  onLocalEditorState: (patch: Partial<LocalEditorState>) => void;
  onLocalSettings: (settings: EditSettings, label?: string) => void;
  previewReady: boolean;
  previewPath: string;
  previewBusy: boolean;
  faceRegions: FaceRegion[];
  bodyFaceIndices: Array<number | null>;
  selectedFace: number | null;
  clothingCoverage: number | null;
  clothingMaskAvailable: boolean;
  showClothingMask: boolean;
  onShowClothingMask: (visible: boolean) => void;
  onSelectFace: (faceIndex: number | null) => void;
  onChangeInputDir: (value: string) => void;
  onChangeOutputDir: (value: string) => void;
  onChangeRecursive: (value: boolean) => void;
  onChangePreset: (value: string) => void;
  onChangeComputeMode: (mode: ComputeMode) => void;
  onInspect: () => void;
  onRunBatch: () => void;
  onSelectJob: (jobId: string) => void;
  onRecipe: (value: WorkbenchRecipe, label?: string) => void;
  onResetRecipe: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  historyEntries: EditHistoryEntry[];
  historyIndex: number;
  onHistorySelect: (index: number) => void;
  onPreviewPath: (path: string) => void;
  onPreview: () => void;
}

export function LeftControlPanel({
  inputDir,
  outputDir,
  recursive,
  selectedPreset,
  computeMode,
  presets,
  inspection,
  culling,
  histories,
  collaboration,
  onRestoreProject,
  onNotice,
  jobs,
  activeJobId,
  isSubmitting,
  recipe,
  previewImage,
  localEditorState,
  onLocalEditorState,
  onLocalSettings,
  previewReady,
  previewPath,
  previewBusy,
  faceRegions,
  bodyFaceIndices,
  selectedFace,
  clothingCoverage,
  clothingMaskAvailable,
  showClothingMask,
  onShowClothingMask,
  onSelectFace,
  onChangeInputDir,
  onChangeOutputDir,
  onChangeRecursive,
  onChangePreset,
  onChangeComputeMode,
  onInspect,
  onRunBatch,
  onSelectJob,
  onRecipe,
  onResetRecipe,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  historyEntries,
  historyIndex,
  onHistorySelect,
  onPreviewPath,
  onPreview,
}: LeftControlPanelProps) {
  return (
    <aside className="panel panel-left">
      <div className="panel-header">
        <div className="brand-title">
          <Layers size={18} className="accent-icon" />
          <span>Portrait Craft</span>
        </div>
        <span className="badge badge-safe">
          <ShieldCheck size={12} /> Non-destructive
        </span>
      </div>

      <section className="section-card">
        <div className="section-label">Batch Source & Output</div>
        <label className="field">
          <span>Input Folder (Read-only)</span>
          <div className="input-row">
            <input
              type="text"
              value={inputDir}
              onChange={(e) => onChangeInputDir(e.target.value)}
              placeholder="D:\Photos\2026\FamilyShoot"
            />
            <button
              type="button"
              className="btn btn-secondary btn-icon"
              onClick={onInspect}
              title="Inspect folder"
            >
              <FolderSearch size={15} />
            </button>
          </div>
        </label>

        <label className="field">
          <span>Output Folder (Separate directory)</span>
          <input
            type="text"
            value={outputDir}
            onChange={(e) => onChangeOutputDir(e.target.value)}
            placeholder="D:\Exports\FamilyShoot_Retouched"
          />
        </label>

        <div className="edit-checks">
          <label>
            <input type="checkbox" checked={recursive}
              onChange={(event) => onChangeRecursive(event.target.checked)} />
            Include subfolders
          </label>
        </div>

        {inspection && (
          <div className="inspection-pill">
            {inspection.exists ? (
              <>
                <strong>{inspection.supported_images}</strong> images ({inspection.raw_count} RAW,{" "}
                {inspection.raster_count} raster)
              </>
            ) : (
              <span className="text-warn">Folder not found</span>
            )}
          </div>
        )}
      </section>

      <section className="section-card">
        <ProjectVersionPanel inputDir={inputDir} outputDir={outputDir} computeMode={computeMode}
          images={inspection?.images ?? []} culling={culling} histories={histories}
          fallbackRecipe={recipe} previewPath={previewPath}
          onRestore={onRestoreProject} onNotice={onNotice} />
      </section>

      <section className="section-card">
        <CollaborationPanel workspace={collaboration} />
      </section>

      <section className="section-card">
        <label className="field">
          <span>Preset</span>
          <select aria-label="Preset" value={selectedPreset} onChange={(event) => onChangePreset(event.target.value)}>
            {presets.map((preset) => <option key={preset.name} value={preset.name}>{preset.display_name}</option>)}
          </select>
        </label>
        <PresetLibrary recipe={recipe} onApply={onRecipe} previewImage={previewImage} />
      </section>

      <ColorMatchPanel recipe={recipe} onChange={onRecipe} />

      <EditWorkbench recipe={recipe} onChange={onRecipe} onReset={onResetRecipe}
        canUndo={canUndo} canRedo={canRedo} onUndo={onUndo} onRedo={onRedo}
        historyEntries={historyEntries} historyIndex={historyIndex} onHistorySelect={onHistorySelect}
        inspection={inspection} previewPath={previewPath} onPreviewPath={onPreviewPath}
        previewBusy={previewBusy} faceRegions={faceRegions} bodyFaceIndices={bodyFaceIndices}
        selectedFace={selectedFace}
        geometryAvailable={presets.find((preset) => preset.name === recipe.preset)?.child_safe === false}
        onSelectFace={onSelectFace} onPreview={onPreview}
        localEditorState={localEditorState} onLocalEditorState={onLocalEditorState}
        onLocalSettings={onLocalSettings} previewReady={previewReady}
        clothingCoverage={clothingCoverage} clothingMaskAvailable={clothingMaskAvailable}
        showClothingMask={showClothingMask} onShowClothingMask={onShowClothingMask} />

      <section className="section-card">
        <div className="section-label">Compute Provider</div>
        <div className="compute-toggle">
          <button
            type="button"
            className={`compute-btn ${computeMode === "local" ? "active" : ""}`}
            onClick={() => onChangeComputeMode("local")}
          >
            <Cpu size={14} />
            <span>Local</span>
          </button>
          <button
            type="button"
            className={`compute-btn ${computeMode === "cloud" ? "active" : ""}`}
            onClick={() => onChangeComputeMode("cloud")}
          >
            <Cloud size={14} />
            <span>Cloud API</span>
          </button>
        </div>
        <button
          type="button"
          className="btn btn-primary btn-run"
          disabled={isSubmitting || !inputDir.trim() || !outputDir.trim()}
          onClick={onRunBatch}
        >
          <Play size={15} />
          <span>{isSubmitting ? "Submitting..." : "Run Batch"}</span>
        </button>
      </section>

      <section className="section-card job-queue-card">
        <div className="section-label">Live Job Queue ({jobs.length})</div>
        {jobs.length === 0 ? (
          <div className="empty-muted">No batch jobs yet.</div>
        ) : (
          <div className="job-list">
            {jobs.map((job) => {
              const pct =
                job.total_images > 0
                  ? Math.round((job.completed_images / job.total_images) * 100)
                  : 0;
              return (
                <button
                  key={job.job_id}
                  type="button"
                  className={`job-item ${activeJobId === job.job_id ? "active" : ""}`}
                  onClick={() => onSelectJob(job.job_id)}
                >
                  <div className="job-item-top">
                    <span className="mono">{job.job_id}</span>
                    <span className={`status-pill status-${job.status}`}>{job.status}</span>
                  </div>
                  <div className="job-item-meta">
                    <span>{job.preset}</span>
                    <span>
                      {job.completed_images}/{job.total_images}
                    </span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${pct}%` }} />
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>
    </aside>
  );
}

import { useState } from "react";
import { Cpu, Cloud, FolderSearch, Play, ShieldCheck, Layers } from "lucide-react";
import type {
  BatchJobStatus,
  ComputeMode,
  FolderInspection,
  PresetConfig,
} from "../types/api";

interface LeftControlPanelProps {
  inputDir: string;
  outputDir: string;
  selectedPreset: string;
  computeMode: ComputeMode;
  presets: PresetConfig[];
  inspection: FolderInspection | null;
  jobs: BatchJobStatus[];
  activeJobId: string | null;
  isSubmitting: boolean;
  onChangeInputDir: (value: string) => void;
  onChangeOutputDir: (value: string) => void;
  onChangePreset: (value: string) => void;
  onChangeComputeMode: (mode: ComputeMode) => void;
  onInspect: () => void;
  onRunBatch: () => void;
  onSelectJob: (jobId: string) => void;
}

export function LeftControlPanel({
  inputDir,
  outputDir,
  selectedPreset,
  computeMode,
  presets,
  inspection,
  jobs,
  activeJobId,
  isSubmitting,
  onChangeInputDir,
  onChangeOutputDir,
  onChangePreset,
  onChangeComputeMode,
  onInspect,
  onRunBatch,
  onSelectJob,
}: LeftControlPanelProps) {
  const [showPresetDetails, setShowPresetDetails] = useState(true);
  const currentPreset = presets.find((p) => p.name === selectedPreset);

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
        <div className="section-header-row">
          <div className="section-label">Preset</div>
          <button
            type="button"
            className="link-btn"
            onClick={() => setShowPresetDetails((prev) => !prev)}
          >
            {showPresetDetails ? "Hide details" : "Details"}
          </button>
        </div>

        <div className="preset-list">
          {presets.map((preset) => (
            <button
              key={preset.name}
              type="button"
              className={`preset-chip ${selectedPreset === preset.name ? "active" : ""}`}
              onClick={() => onChangePreset(preset.name)}
            >
              <div className="preset-chip-title">
                <span>{preset.display_name}</span>
                {preset.child_safe && <span className="mini-tag">Child-Safe</span>}
              </div>
              {showPresetDetails && (
                <p className="preset-chip-desc">{preset.description}</p>
              )}
            </button>
          ))}
        </div>

        {currentPreset && (
          <div className="strength-summary">
            <span>Smoothing {Math.round(currentPreset.strengths.skin_smoothing * 100)}%</span>
            <span>Texture {Math.round(currentPreset.strengths.preserve_texture * 100)}%</span>
            <span>Liquify Off</span>
          </div>
        )}
      </section>

      <section className="section-card">
        <div className="section-label">Compute Provider</div>
        <div className="compute-toggle">
          <button
            type="button"
            className={`compute-btn ${computeMode === "local" ? "active" : ""}`}
            onClick={() => onChangeComputeMode("local")}
          >
            <Cpu size={14} />
            <span>Local RTX 2080</span>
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

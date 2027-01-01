import { tr } from "../i18n";
import { useState } from "react";
import { ExternalLink, RotateCw, Square, Workflow } from "lucide-react";
import { getPreviewUrl } from "../services/client";
import type { BatchJobStatus, ImageTaskResult, JobState } from "../types/api";

const JOB_LABELS: Record<JobState, string> = {
  get queued() { return tr("deliveryJobs.queued"); }, get running() { return tr("deliveryJobs.processing"); }, get completed() { return tr("deliveryJobs.complete"); },
  get partial_failed() { return tr("deliveryJobs.partialFailure"); }, get failed() { return tr("deliveryJobs.failed"); }, get cancelled() { return tr("deliveryJobs.canceled"); },
};
const RESULT_LABELS: Record<ImageTaskResult["status"], string> = {
  get pending() { return tr("deliveryJobs.waiting"); }, get running() { return tr("deliveryJobs.processing"); }, get succeeded() { return tr("deliveryJobs.success"); }, get failed() { return tr("deliveryJobs.failed"); },
};

function name(path: string) {
  return path.split(/[\\/]/).pop() || path;
}

interface DeliveryJobsProps {
  jobs: BatchJobStatus[];
  activeJob: BatchJobStatus | null;
  onSelectJob: (id: string) => void;
  onOpenInPhotoCraft: (path: string) => void;
  onEdit: (path: string) => void;
  onCancelJob?: (id: string) => void;
  onRetryJob?: (id: string) => void;
}

export function DeliveryJobs({
  jobs, activeJob, onSelectJob, onOpenInPhotoCraft, onEdit, onCancelJob, onRetryJob,
}: DeliveryJobsProps) {
  return (
    <div className="delivery-jobs">
      <section className="inspector-card delivery-queue">
        <h2 className="inspector-title">{tr("deliveryJobs.exportQueue")} <small>{jobs.length}</small></h2>
        {!jobs.length && <div className="empty-muted"><Workflow size={19} /> {tr("deliveryJobs.noExportJobs")}</div>}
        <div className="job-list">
          {jobs.map((job) => {
            const count = job.total_images;
            const pct = count ? Math.round((job.completed_images / count) * 100) : 0;
            return (
              <button type="button" className={`job-item ${activeJob?.job_id === job.job_id ? "active" : ""}`}
                key={job.job_id} aria-pressed={activeJob?.job_id === job.job_id} onClick={() => onSelectJob(job.job_id)}>
                <span className="job-item-top">
                  <strong>{job.kind === "batch" ? tr("deliveryJobs.batch") : job.total_images === 1 ? tr("deliveryJobs.singleExport") : tr("deliveryJobs.deliverPicks")}</strong>
                  <span className={`status-pill status-${job.status}`}>{JOB_LABELS[job.status]}</span>
                </span>
                <span className="job-item-meta">
                  <span title={job.output_dir}>{name(job.output_dir)}</span>
                  <span>{job.completed_images}/{count}</span>
                </span>
                <span className="progress-track"><span className="progress-fill" style={{ width: `${pct}%` }} /></span>
              </button>
            );
          })}
        </div>
      </section>
      {activeJob && (
        <JobResults
          key={activeJob.job_id}
          job={activeJob}
          onEdit={onEdit}
          onOpenInPhotoCraft={onOpenInPhotoCraft}
          onCancelJob={onCancelJob}
          onRetryJob={onRetryJob}
        />
      )}
    </div>
  );
}

function JobResults({ job, onEdit, onOpenInPhotoCraft, onCancelJob, onRetryJob }: {
  job: BatchJobStatus;
  onEdit: (path: string) => void;
  onOpenInPhotoCraft: (path: string) => void;
  onCancelJob?: (id: string) => void;
  onRetryJob?: (id: string) => void;
}) {
  const [selectedPath, setSelectedPath] = useState("");
  const [view, setView] = useState("proof");
  const result = job.results.find((item) => item.source_path === selectedPath)
    ?? job.results.find((item) => item.status === "succeeded") ?? job.results[0];
  const options = result ? [
    ["proof", tr("deliveryJobs.beforeAfter"), result.output_proof_path],
    ["face", tr("deliveryJobs.faceDetail"), result.output_detail_proof_path],
    ["after", tr("deliveryJobs.final"), result.output_export_path],
    ["before", tr("centerViewport.original2"), result.source_path],
  ] as const : [];
  const selectedView = options.find(([key, , path]) => key === view && path)
    ?? options.find(([, , path]) => path);
  const previewPath = selectedView?.[2];
  const target = result?.output_psd_path || result?.output_export_path;
  const canCancel = Boolean(onCancelJob) && (job.status === "queued" || job.status === "running");
  const pendingManifest = job.kind === "selection" && Boolean(job.delivery_manifest_path)
    && job.total_images > 0 && job.succeeded_images === job.total_images
    && (job.status === "failed" || job.status === "partial_failed");
  const canRetry = Boolean(onRetryJob) && (pendingManifest || job.succeeded_images < job.total_images) && (
    job.status === "partial_failed" || job.status === "failed" || job.status === "cancelled"
  );

  return (
    <section className="inspector-card delivery-results">
      <div className="section-header-row">
        <h2 className="inspector-title">{tr("deliveryJobs.results")}</h2>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {canCancel && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => onCancelJob?.(job.job_id)}
              title={tr("deliveryJobs.cancelQueuedOrRunningExport")}
            >
              <Square size={11} aria-hidden="true" /> {tr("deliveryJobs.cancelJob")}
            </button>
          )}
          {canRetry && (
            <button
              type="button"
              className="btn btn-accent btn-xs"
              onClick={() => onRetryJob?.(job.job_id)}
              title={pendingManifest ? tr("deliveryJobs.verifyExportedFilesAndRecoverDelivery") : tr("deliveryJobs.resubmitFailedAndUnfinishedPhotos")}
            >
              <RotateCw size={11} aria-hidden="true" /> {pendingManifest ? tr("deliveryJobs.restoreList") : tr("aiModelCenterDialog.retryFailed2")}
            </button>
          )}
          <span className={`status-pill status-${job.status}`}>{JOB_LABELS[job.status]}</span>
        </div>
      </div>
      {job.error && <p className="text-warn" role="status">{job.error}</p>}
      {!result ? <p className="empty-muted">{job.current_file ? name(job.current_file) : tr("deliveryJobs.pending")}</p> : (
        <>
          <div className="job-result-tools">
            <select aria-label={tr("deliveryJobs.viewExportedPhotos")} value={result.source_path} onChange={(event) => setSelectedPath(event.target.value)}>
              {job.results.map((item) => <option value={item.source_path} key={item.source_path}>
                {name(item.source_path)} · {RESULT_LABELS[item.status]}
              </option>)}
            </select>
            <button type="button" className="btn btn-secondary" onClick={() => onEdit(result.source_path)}>{tr("deliveryJobs.retouchSource")}</button>
          </div>
          {selectedView && previewPath && (
            <>
              <div className="workbench-segments job-result-view" role="group" aria-label={tr("deliveryJobs.deliveryImageView")}>
                {options.map(([key, label, path]) => path && (
                  <button type="button" key={key} aria-pressed={key === selectedView[0]}
                    onClick={() => setView(key)}>{label}</button>
                ))}
              </div>
              <img src={getPreviewUrl(previewPath, 960)} alt={selectedView[1]} className="job-result-preview" />
            </>
          )}
          {result.error && <p className="text-warn" role="status">{result.error}</p>}
          {target && <button type="button" className="btn btn-secondary" onClick={() => onOpenInPhotoCraft(target)}>
            <ExternalLink size={14} /> {tr("deliveryJobs.openInPhotocraft")}
          </button>}
          <details className="inspector-details job-artifacts">
            <summary>{tr("deliveryJobs.filesAndLayers")}</summary>
            <dl>
              <dt>{tr("deliveryJobs.outputFolder")}</dt><dd className="mono">{job.output_dir}</dd>
              {result.output_export_path && <><dt>{tr("deliveryJobs.final")}</dt><dd className="mono">{result.output_export_path}</dd></>}
              {result.output_psd_path && <><dt>PSD</dt><dd className="mono">{result.output_psd_path}</dd></>}
              {result.compute_provider && <><dt>{tr("deliveryJobs.computeBackend")}</dt><dd>{result.compute_provider}</dd></>}
              {result.color_match_method && <><dt>{tr("deliveryJobs.colorMatchMethod")}</dt><dd>{result.color_match_method}</dd></>}
            </dl>
            {result.layers.length > 0 && <ul className="layer-list">
              {result.layers.map((layer) => <li key={layer.name} className="layer-row">
                <span className="layer-name">{layer.name}</span>
                <span className="layer-meta">{layer.blend_mode} · {Math.round(layer.opacity * 100)}%</span>
              </li>)}
            </ul>}
            {result.warnings.map((message, index) => <p key={index} className="text-warn">{message}</p>)}
          </details>
        </>
      )}
    </section>
  );
}

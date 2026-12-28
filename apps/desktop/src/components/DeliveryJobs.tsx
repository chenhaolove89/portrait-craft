import { useState } from "react";
import { ExternalLink, RotateCw, Square, Workflow } from "lucide-react";
import { getPreviewUrl } from "../services/client";
import type { BatchJobStatus, ImageTaskResult, JobState } from "../types/api";

const JOB_LABELS: Record<JobState, string> = {
  queued: "排队", running: "处理中", completed: "已完成",
  partial_failed: "部分失败", failed: "失败", cancelled: "已取消",
};
const RESULT_LABELS: Record<ImageTaskResult["status"], string> = {
  pending: "等待", running: "处理中", succeeded: "成功", failed: "失败",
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
        <h2 className="inspector-title">导出队列 <small>{jobs.length}</small></h2>
        {!jobs.length && <div className="empty-muted"><Workflow size={19} /> 暂无导出任务</div>}
        <div className="job-list">
          {jobs.map((job) => {
            const count = job.total_images;
            const pct = count ? Math.round((job.completed_images / count) * 100) : 0;
            return (
              <button type="button" className={`job-item ${activeJob?.job_id === job.job_id ? "active" : ""}`}
                key={job.job_id} aria-pressed={activeJob?.job_id === job.job_id} onClick={() => onSelectJob(job.job_id)}>
                <span className="job-item-top">
                  <strong>{job.kind === "batch" ? "批量处理" : job.total_images === 1 ? "单张导出" : "选片交付"}</strong>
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
    ["proof", "前后对照", result.output_proof_path],
    ["face", "脸部细节", result.output_detail_proof_path],
    ["after", "成片", result.output_export_path],
    ["before", "原图", result.source_path],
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
        <h2 className="inspector-title">导出结果</h2>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {canCancel && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => onCancelJob?.(job.job_id)}
              title="取消排队或处理中的导出任务"
            >
              <Square size={11} aria-hidden="true" /> 取消任务
            </button>
          )}
          {canRetry && (
            <button
              type="button"
              className="btn btn-accent btn-xs"
              onClick={() => onRetryJob?.(job.job_id)}
              title={pendingManifest ? "校验已导出文件并恢复交付清单" : "重新提交该任务中的失败与未完成照片"}
            >
              <RotateCw size={11} aria-hidden="true" /> {pendingManifest ? "恢复清单" : "重试失败项"}
            </button>
          )}
          <span className={`status-pill status-${job.status}`}>{JOB_LABELS[job.status]}</span>
        </div>
      </div>
      {job.error && <p className="text-warn" role="status">{job.error}</p>}
      {!result ? <p className="empty-muted">{job.current_file ? name(job.current_file) : "等待处理"}</p> : (
        <>
          <div className="job-result-tools">
            <select aria-label="查看导出照片" value={result.source_path} onChange={(event) => setSelectedPath(event.target.value)}>
              {job.results.map((item) => <option value={item.source_path} key={item.source_path}>
                {name(item.source_path)} · {RESULT_LABELS[item.status]}
              </option>)}
            </select>
            <button type="button" className="btn btn-secondary" onClick={() => onEdit(result.source_path)}>精修原图</button>
          </div>
          {selectedView && previewPath && (
            <>
              <div className="workbench-segments job-result-view" role="group" aria-label="交付图像视图">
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
            <ExternalLink size={14} /> 在 PhotoCraft 打开
          </button>}
          <details className="inspector-details job-artifacts">
            <summary>文件与图层</summary>
            <dl>
              <dt>输出目录</dt><dd className="mono">{job.output_dir}</dd>
              {result.output_export_path && <><dt>成片</dt><dd className="mono">{result.output_export_path}</dd></>}
              {result.output_psd_path && <><dt>PSD</dt><dd className="mono">{result.output_psd_path}</dd></>}
              {result.compute_provider && <><dt>计算后端</dt><dd>{result.compute_provider}</dd></>}
              {result.color_match_method && <><dt>仿色方式</dt><dd>{result.color_match_method}</dd></>}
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

import { useEffect, useMemo, useRef } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  Loader2,
  Pause,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import {
  ACTIVE_DOWNLOAD_STATUSES,
  getExcludedHeavyRecommendedModels,
  modelTotalBytes,
  resolveRecommendedPackStats,
} from "../services/aiModelStatus";
import type {
  AccelerationStatus,
  AIModelSpec,
  CapabilitySlot,
  DownloadMirrorMode,
  HardwareTier,
} from "../types/api";

export interface FirstRunModelSetupDialogProps {
  open: boolean;
  models: AIModelSpec[];
  acceleration: AccelerationStatus | null;
  selectedMirror: DownloadMirrorMode;
  busy?: boolean;
  error?: string | null;
  onChangeMirror: (mirror: DownloadMirrorMode) => void;
  onStartDownload: () => void;
  onPauseDownload: () => void;
  onRetryFailed: (switchToMirror?: boolean) => void;
  onContinueInBackground: () => void;
  onSkip: () => void;
  onCompleteClose: () => void;
  onOpenModelCenter: () => void;
}

const SLOT_SHORT_LABELS: Partial<Record<CapabilitySlot, string>> = {
  matte: "发丝抠图",
  human_parsing: "全身人体解析",
  face_detector: "小脸补检",
  demographics: "年龄性别保护",
  scene_parsing: "场景与天空分割",
  depth: "3D 景深虚化",
  inpaint: "杂物消除",
  relight: "3D 法线重打光",
  restore: "降噪去模糊",
  interactive_seg: "智能点选抠图",
  culling_iq: "语义选片聚类",
  body_pose: "骨骼精修",
  face_embed: "身份一致性",
  face_parsing: "五官发际线",
  face_restore: "人脸清晰恢复",
  vlm_agent: "视觉助手",
  generative_edit: "生成式编辑",
};

const TIER_SHORT_LABELS: Record<HardwareTier, string> = {
  lite: "T0 · 轻量兼容档",
  standard: "T1 · 均衡标准档",
  pro: "T2 · 专业 8GB 档",
  pro_max: "T3 · 进阶 12GB 档",
  ultra: "T4 · 旗舰满血档",
  cloud_studio: "T5 · 云端影棚档",
  cloud_flagship: "T6 · 云端旗舰档",
};

const BACKEND_LABELS: Record<string, string> = {
  cuda: "NVIDIA CUDA",
  directml: "DirectML GPU",
  coreml: "Apple Silicon",
  cpu: "CPU 推理",
};

const MIRROR_OPTIONS: ReadonlyArray<{
  value: DownloadMirrorMode;
  label: string;
  hint: string;
}> = [
  { value: "hf_mirror", label: "国内镜像", hint: "hf-mirror.com 加速" },
  { value: "auto", label: "智能回退", hint: "自动切换更快源" },
  { value: "official", label: "官方源", hint: "HuggingFace 直连" },
];

const DISK_WARN_BUFFER_BYTES = 512 * 1024 * 1024;

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  if (mb < 1) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  if (mb >= 1024) return `${(mb / 1024).toFixed(mb >= 10240 ? 1 : 2)} GB`;
  return `${Math.round(mb)} MB`;
}

function formatSpeed(bps: number): string | null {
  if (!Number.isFinite(bps) || bps <= 0) return null;
  if (bps >= 1024 * 1024) return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`;
  return `${Math.max(1, Math.round(bps / 1024))} KB/s`;
}

function formatEta(seconds: number | null): string | null {
  if (!seconds || !Number.isFinite(seconds) || seconds <= 0) return null;
  const rounded = Math.max(1, Math.round(seconds));
  if (rounded < 60) return `约剩余 ${rounded} 秒`;
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins < 60) {
    return secs > 0 ? `约剩余 ${mins} 分 ${secs} 秒` : `约剩余 ${mins} 分钟`;
  }
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? `约剩余 ${hrs} 小时 ${remMins} 分` : `约剩余 ${hrs} 小时`;
}

function formatGpuSummary(acceleration: AccelerationStatus | null): string {
  if (!acceleration) return "正在检测硬件…";
  const { gpu } = acceleration.hardware;
  if (gpu.vendor === "cpu" || gpu.vram_total_mb <= 0) {
    return `${gpu.name || "CPU 模式"}（未检测到独立显卡）`;
  }
  const vramGb = (gpu.vram_total_mb / 1024).toFixed(gpu.vram_total_mb >= 10240 ? 0 : 1);
  const memLabel = gpu.vendor === "apple"
    ? `统一内存 ${Math.round(acceleration.hardware.ram_total_mb / 1024)} GB`
    : `${vramGb} GB 显存`;
  return `${gpu.name} · ${memLabel}`;
}

export function FirstRunModelSetupDialog({
  open,
  models,
  acceleration,
  selectedMirror,
  busy = false,
  error = null,
  onChangeMirror,
  onStartDownload,
  onPauseDownload,
  onRetryFailed,
  onContinueInBackground,
  onSkip,
  onCompleteClose,
  onOpenModelCenter,
}: FirstRunModelSetupDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const primaryBtnRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (open) {
      if (!node.open && typeof node.showModal === "function") {
        try {
          node.showModal();
          if (primaryBtnRef.current && !primaryBtnRef.current.disabled) {
            primaryBtnRef.current.focus();
          }
        } catch {
          node.setAttribute("open", "");
        }
      }
    } else if (node.open && typeof node.close === "function") {
      node.close();
    }
  }, [open]);

  const effectiveTier = acceleration?.hardware.effective_tier;
  const pack = useMemo(
    () => resolveRecommendedPackStats(models, effectiveTier),
    [models, effectiveTier],
  );
  const excludedHeavy = useMemo(
    () => getExcludedHeavyRecommendedModels(models),
    [models],
  );

  if (!open) return null;

  const isDownloading = pack.activeCount > 0;
  const isCompleted = pack.allInstalled;
  const hasFailed = !isDownloading && pack.failedModels.length > 0;
  const hasPaused =
    !isDownloading &&
    !hasFailed &&
    !isCompleted &&
    (pack.cancelledModels.length > 0 || pack.downloadedBytes > pack.installedBytes);

  const diskFreeBytes = acceleration?.disk_free_bytes ?? null;
  const remainingNeededBytes = Math.max(
    0,
    pack.totalBytes - pack.downloadedBytes,
  );
  const diskInsufficient =
    !isCompleted &&
    diskFreeBytes !== null &&
    remainingNeededBytes > 0 &&
    diskFreeBytes < remainingNeededBytes;
  const diskTight =
    !isCompleted &&
    !diskInsufficient &&
    diskFreeBytes !== null &&
    remainingNeededBytes > 0 &&
    diskFreeBytes < remainingNeededBytes + DISK_WARN_BUFFER_BYTES;

  const overallPct = Math.round(pack.overallProgress * 100);
  const speedText = formatSpeed(pack.totalSpeedBytesPerSec);
  const etaText = formatEta(pack.etaSeconds);
  const tierLabel = acceleration?.hardware.gpu.vendor === "apple"
    ? acceleration.hardware.active_profile.label
    : effectiveTier ? TIER_SHORT_LABELS[effectiveTier] : "自动匹配档位";
  const backendLabel = acceleration
    ? BACKEND_LABELS[acceleration.hardware.gpu.backend] ?? acceleration.hardware.gpu.backend
    : "检测中";
  const excludedHeavyBytes = excludedHeavy.reduce(
    (sum, item) => sum + modelTotalBytes(item),
    0,
  );

  const activeItems = pack.pendingModels
    .filter((m) => m.download && ACTIVE_DOWNLOAD_STATUSES.has(m.download.status))
    .sort((a, b) => {
      const rank = (s?: string) => (s === "verifying" ? 0 : s === "downloading" ? 1 : 2);
      const diff = rank(a.download?.status) - rank(b.download?.status);
      if (diff !== 0) return diff;
      return (b.download?.progress ?? 0) - (a.download?.progress ?? 0);
    })
    .slice(0, 2);

  const capabilityChips = pack.models.map((model) => ({
    id: model.id,
    label: SLOT_SHORT_LABELS[model.slot] ?? model.name,
    installed: model.installed,
    active: Boolean(model.download && ACTIVE_DOWNLOAD_STATUSES.has(model.download.status)),
  }));

  const handleCloseButton = () => {
    if (isCompleted) {
      onCompleteClose();
    } else if (isDownloading) {
      onContinueInBackground();
    } else {
      onSkip();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="pc-glass-dialog first-run-model-dialog"
      aria-labelledby="first-run-model-title"
      onCancel={(event) => {
        event.preventDefault();
        handleCloseButton();
      }}
    >
      <div className="first-run-shell">
        <header className="first-run-header">
          <div className="first-run-title-row">
            <span className="first-run-icon-badge" aria-hidden="true">
              {isCompleted ? <CheckCircle2 size={18} /> : <Sparkles size={18} />}
            </span>
            <div>
              <h2 id="first-run-model-title">
                {isCompleted
                  ? "AI 修图引擎已就绪"
                  : isDownloading
                    ? "正在按显卡配置下载 AI 模型"
                    : "首次使用 · 准备本地 AI 引擎"}
              </h2>
              <p className="first-run-subtitle">
                {isCompleted
                  ? "整套推荐模型已全部下载并校验通过，所有 AI 功能可离线使用。"
                  : isDownloading
                    ? "小模型会优先完成并立即生效，你可以转到后台继续创建项目或浏览。"
                    : "已根据你的显卡自动匹配整套本地推荐模型，只需下载一次即可离线运行。"}
              </p>
            </div>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-xs first-run-close-btn"
            aria-label={isDownloading ? "转到后台继续" : "关闭"}
            onClick={handleCloseButton}
          >
            <X size={14} aria-hidden="true" />
          </button>
        </header>

        {/* Hardware & Tier Summary Card */}
        <section className="first-run-hw-card" aria-label="硬件匹配结果">
          <div className="first-run-hw-main">
            <div className="first-run-hw-device">
              <Cpu size={14} aria-hidden="true" />
              <span className="first-run-hw-gpu">{formatGpuSummary(acceleration)}</span>
            </div>
            <div className="first-run-hw-badges">
              <span className="first-run-tier-pill">{tierLabel}</span>
              <span className="first-run-backend-pill">{backendLabel}</span>
              {acceleration && (
                <span className="first-run-backend-pill">
                  {acceleration.runtime_config.commercial_only ? "仅商用权重" : "完整扩展权重"}
                </span>
              )}
            </div>
          </div>

          <div className="first-run-meta-grid">
            <div className="first-run-meta-item">
              <span className="first-run-meta-label">推荐模型包</span>
              <strong className="first-run-meta-value tnum">
                {isCompleted
                  ? `${pack.models.length} 项 · ${formatBytes(pack.totalBytes)}`
                  : `待下 ${pack.pendingModels.length}/${pack.models.length} 项 · ${formatBytes(remainingNeededBytes)}`}
              </strong>
            </div>
            <div className="first-run-meta-item">
              <span className="first-run-meta-label">
                <HardDrive size={12} aria-hidden="true" /> 磁盘可用空间
              </span>
              <strong
                className={`first-run-meta-value tnum ${
                  diskInsufficient ? "is-danger" : diskTight ? "is-warn" : ""
                }`}
              >
                {diskFreeBytes !== null ? formatBytes(diskFreeBytes) : "未知"}
              </strong>
            </div>
          </div>

          {acceleration?.models_dir && (
            <div className="first-run-dir-line" title={acceleration.models_dir}>
              <span>存放目录：</span>
              <code>{acceleration.models_dir}</code>
            </div>
          )}
        </section>

        {diskInsufficient && (
          <div className="first-run-alert is-danger" role="alert">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>
              目标磁盘可用空间不足（需要至少 {formatBytes(remainingNeededBytes)}，当前剩余{" "}
              {formatBytes(diskFreeBytes ?? 0)}），请先清理磁盘后再下载。
            </span>
          </div>
        )}

        {diskTight && (
          <div className="first-run-alert is-warn" role="status">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>磁盘剩余空间偏紧，下载完成后建议保留 500 MB 以上缓冲空间。</span>
          </div>
        )}

        {error && (
          <div className="first-run-alert is-danger" role="alert">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>{error}</span>
          </div>
        )}

        {/* Mirror selector */}
        {!isCompleted && (
          <div className="first-run-mirror-row">
            <span className="first-run-mirror-label">下载线路</span>
            <div className="first-run-mirror-pills" role="radiogroup" aria-label="下载线路">
              {MIRROR_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  role="radio"
                  aria-checked={selectedMirror === opt.value}
                  className={`first-run-mirror-btn ${selectedMirror === opt.value ? "is-active" : ""}`}
                  title={opt.hint}
                  disabled={busy}
                  onClick={() => onChangeMirror(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Progress Panel (downloading / paused / failed / completed) */}
        {(isDownloading || hasFailed || hasPaused || isCompleted) && (
          <section className="first-run-progress-panel" aria-live="polite">
            <div className="first-run-progress-head">
              <div className="first-run-progress-status">
                {isCompleted ? (
                  <CheckCircle2 size={14} className="is-ok" aria-hidden="true" />
                ) : isDownloading ? (
                  <Loader2 size={14} className="ai-spin" aria-hidden="true" />
                ) : hasFailed ? (
                  <AlertTriangle size={14} className="is-danger" aria-hidden="true" />
                ) : (
                  <Pause size={14} aria-hidden="true" />
                )}
                <span>
                  {isCompleted
                    ? `已完成全部 ${pack.models.length} 项模型下载`
                    : isDownloading
                      ? `已就绪 ${pack.installedModels.length}/${pack.models.length} 项 · 正在下载 ${pack.activeCount} 项`
                      : hasFailed
                        ? `有 ${pack.failedModels.length} 项下载中断，支持断点续传重试`
                        : `已暂停（已就绪 ${pack.installedModels.length}/${pack.models.length} 项）`}
                </span>
              </div>
              <span className="first-run-progress-pct tnum">{overallPct}%</span>
            </div>

            <div
              className="first-run-progress-track"
              role="progressbar"
              aria-valuenow={overallPct}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className={`first-run-progress-fill ${
                  isCompleted ? "is-ok" : hasFailed ? "is-danger" : ""
                }`}
                style={{ width: `${Math.max(isDownloading ? 2 : 0, overallPct)}%` }}
              />
            </div>

            <div className="first-run-progress-meta tnum">
              <span>
                {formatBytes(pack.downloadedBytes)} / {formatBytes(pack.totalBytes)}
              </span>
              <span>
                {isDownloading
                  ? [speedText, etaText].filter(Boolean).join(" · ") || "正在建立连接…"
                  : isCompleted
                    ? "SHA-256 校验通过"
                    : "已保留下载分片，可随时继续"}
              </span>
            </div>

            {activeItems.length > 0 && (
              <div className="first-run-active-list">
                {activeItems.map((item) => {
                  const pct = Math.round((item.download?.progress ?? 0) * 100);
                  const verifying = item.download?.status === "verifying";
                  return (
                    <div key={item.id} className="first-run-active-item">
                      <span className="first-run-active-name">
                        {SLOT_SHORT_LABELS[item.slot] ?? item.name}
                      </span>
                      <span className="first-run-active-state tnum">
                        {verifying ? "校验中…" : `${pct}%`}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        )}

        {/* Compact Capability Chips */}
        {!isDownloading && !isCompleted && capabilityChips.length > 0 && (
          <div className="first-run-chip-wrap" aria-label="包含能力">
            {capabilityChips.map((chip) => (
              <span
                key={chip.id}
                className={`first-run-chip ${chip.installed ? "is-installed" : ""}`}
              >
                {chip.installed && <CheckCircle2 size={11} aria-hidden="true" />}
                {chip.label}
              </span>
            ))}
          </div>
        )}

        {excludedHeavy.length > 0 && !isCompleted && (
          <p className="first-run-heavy-note">
            已默认跳过 {formatBytes(excludedHeavyBytes)} 超大生成式编辑模型（
            {excludedHeavy[0].name}），如需使用可在「AI 模型中心」按需另行下载。
          </p>
        )}

        <footer className="first-run-footer">
          <div className="first-run-footer-left">
            {!isDownloading && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                onClick={onOpenModelCenter}
              >
                查看模型详情
              </button>
            )}
            {isDownloading && (
              <button
                type="button"
                className="btn btn-glass btn-sm"
                disabled={busy}
                onClick={onPauseDownload}
              >
                <Pause size={13} aria-hidden="true" />
                <span>暂停下载</span>
              </button>
            )}
          </div>

          <div className="first-run-footer-right">
            {isCompleted ? (
              <button
                ref={primaryBtnRef}
                type="button"
                className="btn btn-glass-accent btn-sm"
                onClick={onCompleteClose}
              >
                开始使用
              </button>
            ) : isDownloading ? (
              <button
                ref={primaryBtnRef}
                type="button"
                className="btn btn-glass-accent btn-sm"
                onClick={onContinueInBackground}
              >
                转到后台继续
              </button>
            ) : hasFailed ? (
              <>
                <button
                  type="button"
                  className="btn btn-glass btn-sm"
                  onClick={onSkip}
                >
                  稍后再说
                </button>
                {selectedMirror !== "hf_mirror" && (
                  <button
                    type="button"
                    className="btn btn-glass btn-sm"
                    disabled={busy}
                    onClick={() => onRetryFailed(true)}
                  >
                    切国内镜像重试
                  </button>
                )}
                <button
                  ref={primaryBtnRef}
                  type="button"
                  className="btn btn-glass-accent btn-sm"
                  disabled={busy || diskInsufficient}
                  onClick={() => onRetryFailed(false)}
                >
                  <RefreshCw size={13} aria-hidden="true" />
                  <span>重试下载</span>
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="btn btn-glass btn-sm"
                  onClick={onSkip}
                >
                  暂不下载，先体验
                </button>
                <button
                  ref={primaryBtnRef}
                  type="button"
                  className="btn btn-glass-accent btn-sm"
                  disabled={busy || diskInsufficient || pack.pendingModels.length === 0}
                  onClick={onStartDownload}
                >
                  {busy ? (
                    <Loader2 size={13} className="ai-spin" aria-hidden="true" />
                  ) : (
                    <Download size={13} aria-hidden="true" />
                  )}
                  <span>
                    {hasPaused ? "继续下载整套模型" : "一键下载整套推荐模型"}
                  </span>
                </button>
              </>
            )}
          </div>
        </footer>
      </div>
    </dialog>
  );
}

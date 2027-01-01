import { tr } from "../i18n";
import { appleTierNames, modelName } from "../services/modelText";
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
  get matte() { return tr("aiModelCenterDialog.hairMatting"); },
  get human_parsing() { return tr("firstRunModelSetupDialog.bodyParsing"); },
  get face_detector() { return tr("firstRunModelSetupDialog.smallFaces"); },
  get demographics() { return tr("firstRunModelSetupDialog.ageAndGenderProtection"); },
  get scene_parsing() { return tr("firstRunModelSetupDialog.sceneAndSky"); },
  get depth() { return tr("firstRunModelSetupDialog.3dBokeh"); },
  get inpaint() { return tr("firstRunModelSetupDialog.objectRemoval"); },
  get relight() { return tr("firstRunModelSetupDialog.3dNormalLighting"); },
  get restore() { return tr("aiModelCenterDialog.denoiseAndDeblur"); },
  get interactive_seg() { return tr("firstRunModelSetupDialog.smartSelection"); },
  get culling_iq() { return tr("firstRunModelSetupDialog.semanticClustering"); },
  get body_pose() { return tr("firstRunModelSetupDialog.poseRetouch"); },
  get face_embed() { return tr("firstRunModelSetupDialog.identity"); },
  get face_parsing() { return tr("aiModelCenterDialog.faceAndHairline"); },
  get face_restore() { return tr("firstRunModelSetupDialog.faceRecovery"); },
  get vlm_agent() { return tr("firstRunModelSetupDialog.visionAssistant"); },
  get generative_edit() { return tr("firstRunModelSetupDialog.generativeEdit"); },
};

const TIER_SHORT_LABELS: Record<HardwareTier, string> = {
  get lite() { return tr("firstRunModelSetupDialog.t0Light"); },
  get standard() { return tr("firstRunModelSetupDialog.t1Standard"); },
  get pro() { return tr("firstRunModelSetupDialog.t2Pro8Gb"); },
  get pro_max() { return tr("firstRunModelSetupDialog.t3Plus12Gb"); },
  get ultra() { return tr("firstRunModelSetupDialog.t4Ultra"); },
  get cloud_studio() { return tr("firstRunModelSetupDialog.t5CloudStudio"); },
  get cloud_flagship() { return tr("firstRunModelSetupDialog.t6CloudUltra"); },
};

const BACKEND_LABELS: Record<string, string> = {
  cuda: "NVIDIA CUDA",
  directml: "DirectML GPU",
  coreml: "Apple Silicon",
  get cpu() { return tr("aiModelCenterDialog.cpuInference"); },
};

const MIRROR_OPTIONS: ReadonlyArray<{
  value: DownloadMirrorMode;
  label: string;
  hint: string;
}> = [
  { value: "hf_mirror", get label() { return tr("aiModelCenterDialog.chinaMirror"); }, get hint() { return tr("firstRunModelSetupDialog.viaHfMirrorCom"); } },
  { value: "auto", get label() { return tr("aiModelCenterDialog.autoFallback"); }, get hint() { return tr("firstRunModelSetupDialog.useFasterSource"); } },
  { value: "official", get label() { return tr("aiModelCenterDialog.official"); }, get hint() { return tr("firstRunModelSetupDialog.directHuggingFace"); } },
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
  if (rounded < 60) return tr("firstRunModelSetupDialog.aboutSLeft", { rounded });
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins < 60) {
    return secs > 0 ? tr("firstRunModelSetupDialog.aboutMinSLeft", { mins, secs }) : tr("firstRunModelSetupDialog.aboutMinLeft", { mins });
  }
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? tr("firstRunModelSetupDialog.aboutHMinLeft", { hrs, remMins }) : tr("firstRunModelSetupDialog.aboutHLeft", { hrs });
}

function formatGpuSummary(acceleration: AccelerationStatus | null): string {
  if (!acceleration) return tr("firstRunModelSetupDialog.detectingHardware");
  const { gpu } = acceleration.hardware;
  if (gpu.vendor === "cpu" || gpu.vram_total_mb <= 0) {
    return tr("firstRunModelSetupDialog.noDedicatedGpu", { value: gpu.name || tr("aiModelCenterDialog.cpuMode") });
  }
  const vramGb = (gpu.vram_total_mb / 1024).toFixed(gpu.vram_total_mb >= 10240 ? 0 : 1);
  const memLabel = gpu.vendor === "apple"
    ? tr("firstRunModelSetupDialog.gbUnifiedMemory", { value: Math.round(acceleration.hardware.ram_total_mb / 1024) })
    : tr("appSettingsDialog.gbVram", { value: vramGb });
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
  const profile = acceleration?.hardware.active_profile;
  const tierLabel = acceleration?.hardware.gpu.vendor === "apple" && profile && appleTierNames[profile.tier]
    ? tr("aiModelCenterDialog.localTier", { code: profile.tier_code, title: appleTierNames[profile.tier] })
    : effectiveTier ? TIER_SHORT_LABELS[effectiveTier] : tr("firstRunModelSetupDialog.autoTier");
  const backendLabel = acceleration
    ? BACKEND_LABELS[acceleration.hardware.gpu.backend] ?? acceleration.hardware.gpu.backend
    : tr("firstRunModelSetupDialog.detecting");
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
    label: SLOT_SHORT_LABELS[model.slot] ?? modelName(model),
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
                  ? tr("firstRunModelSetupDialog.aiEngineReady")
                  : isDownloading
                    ? tr("firstRunModelSetupDialog.downloadingRecommendedAiModels")
                    : tr("firstRunModelSetupDialog.firstLaunchSetUpLocalAi")}
              </h2>
              <p className="first-run-subtitle">
                {isCompleted
                  ? tr("firstRunModelSetupDialog.modelsVerifiedReadyForOfflineEditing")
                  : isDownloading
                    ? tr("firstRunModelSetupDialog.smallModelsActivateFirstContinueIn")
                    : tr("firstRunModelSetupDialog.modelsSelectedForYourHardwareDownload")}
              </p>
            </div>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-xs first-run-close-btn"
            aria-label={isDownloading ? tr("firstRunModelSetupDialog.runInBackground") : tr("firstRunModelSetupDialog.close")}
            onClick={handleCloseButton}
          >
            <X size={14} aria-hidden="true" />
          </button>
        </header>

        {/* Hardware & Tier Summary Card */}
        <section className="first-run-hw-card" aria-label={tr("firstRunModelSetupDialog.hardwareMatch")}>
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
                  {acceleration.runtime_config.commercial_only ? tr("firstRunModelSetupDialog.commercialWeightsOnly") : tr("firstRunModelSetupDialog.extendedWeights")}
                </span>
              )}
            </div>
          </div>

          <div className="first-run-meta-grid">
            <div className="first-run-meta-item">
              <span className="first-run-meta-label">{tr("firstRunModelSetupDialog.recommendedPack")}</span>
              <strong className="first-run-meta-value tnum">
                {isCompleted
                  ? tr("firstRunModelSetupDialog.items", { count: pack.models.length, formatBytes: formatBytes(pack.totalBytes) })
                  : tr("firstRunModelSetupDialog.pending", { count: pack.pendingModels.length, count2: pack.models.length, formatBytes: formatBytes(remainingNeededBytes) })}
              </strong>
            </div>
            <div className="first-run-meta-item">
              <span className="first-run-meta-label">
                <HardDrive size={12} aria-hidden="true" /> {tr("firstRunModelSetupDialog.freeDiskSpace")}
              </span>
              <strong
                className={`first-run-meta-value tnum ${
                  diskInsufficient ? "is-danger" : diskTight ? "is-warn" : ""
                }`}
              >
                {diskFreeBytes !== null ? formatBytes(diskFreeBytes) : tr("firstRunModelSetupDialog.unknown")}
              </strong>
            </div>
          </div>

          {acceleration?.models_dir && (
            <div className="first-run-dir-line" title={acceleration.models_dir}>
              <span>{tr("firstRunModelSetupDialog.folder")}</span>
              <code>{acceleration.models_dir}</code>
            </div>
          )}
        </section>

        {diskInsufficient && (
          <div className="first-run-alert is-danger" role="alert">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>
              {tr("firstRunModelSetupDialog.notEnoughSpaceRequired")} {formatBytes(remainingNeededBytes)}{tr("firstRunModelSetupDialog.available")}{" "}
              {formatBytes(diskFreeBytes ?? 0)}{tr("firstRunModelSetupDialog.freeSpaceBeforeDownloading")}
            </span>
          </div>
        )}

        {diskTight && (
          <div className="first-run-alert is-warn" role="status">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>{tr("firstRunModelSetupDialog.spaceIsLowLeaveAtLeast")}</span>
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
            <span className="first-run-mirror-label">{tr("firstRunModelSetupDialog.downloadSource")}</span>
            <div className="first-run-mirror-pills" role="radiogroup" aria-label={tr("firstRunModelSetupDialog.downloadSource")}>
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
                    ? tr("firstRunModelSetupDialog.allDownloadsComplete", { count: pack.models.length })
                    : isDownloading
                      ? tr("firstRunModelSetupDialog.readyDownloading", { count: pack.installedModels.length, count2: pack.models.length, activeCount: pack.activeCount })
                      : hasFailed
                        ? tr("firstRunModelSetupDialog.interruptedRetryToResume", { count: pack.failedModels.length })
                        : tr("firstRunModelSetupDialog.pausedReady", { count: pack.installedModels.length, count2: pack.models.length })}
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
                  ? [speedText, etaText].filter(Boolean).join(" · ") || tr("firstRunModelSetupDialog.connecting")
                  : isCompleted
                    ? tr("firstRunModelSetupDialog.sha256Verified")
                    : tr("firstRunModelSetupDialog.partialDownloadsSavedResumeAnytime")}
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
                        {SLOT_SHORT_LABELS[item.slot] ?? modelName(item)}
                      </span>
                      <span className="first-run-active-state tnum">
                        {verifying ? tr("appSettingsDialog.verifying") : `${pct}%`}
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
          <div className="first-run-chip-wrap" aria-label={tr("firstRunModelSetupDialog.features")}>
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
            {tr("firstRunModelSetupDialog.skipped")} {formatBytes(excludedHeavyBytes)} {tr("firstRunModelSetupDialog.largeGenerativeModels")}
            {modelName(excludedHeavy[0])}{tr("firstRunModelSetupDialog.downloadSeparatelyInAiModelCenter")}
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
                {tr("firstRunModelSetupDialog.modelDetails")}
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
                <span>{tr("firstRunModelSetupDialog.pause")}</span>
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
                {tr("firstRunModelSetupDialog.getStarted")}
              </button>
            ) : isDownloading ? (
              <button
                ref={primaryBtnRef}
                type="button"
                className="btn btn-glass-accent btn-sm"
                onClick={onContinueInBackground}
              >
                {tr("firstRunModelSetupDialog.runInBackground")}
              </button>
            ) : hasFailed ? (
              <>
                <button
                  type="button"
                  className="btn btn-glass btn-sm"
                  onClick={onSkip}
                >
                  {tr("firstRunModelSetupDialog.later")}
                </button>
                {selectedMirror !== "hf_mirror" && (
                  <button
                    type="button"
                    className="btn btn-glass btn-sm"
                    disabled={busy}
                    onClick={() => onRetryFailed(true)}
                  >
                    {tr("firstRunModelSetupDialog.retryViaChinaMirror")}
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
                  <span>{tr("firstRunModelSetupDialog.retryDownload")}</span>
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="btn btn-glass btn-sm"
                  onClick={onSkip}
                >
                  {tr("firstRunModelSetupDialog.skipForNow")}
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
                    {hasPaused ? tr("firstRunModelSetupDialog.resumeFullPack") : tr("firstRunModelSetupDialog.downloadRecommendedPack")}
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

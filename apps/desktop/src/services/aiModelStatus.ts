import type {
  AccelerationStatus,
  AIModelSpec,
  CapabilitySlot,
  HardwareTier,
  SlotStatus,
} from "../types/api";

export const ACTIVE_DOWNLOAD_STATUSES = new Set([
  "queued",
  "downloading",
  "verifying",
]);

export interface AIDownloadSummary {
  activeCount: number;
  downloadingCount: number;
  queuedCount: number;
  verifyingCount: number;
  failedCount: number;
  downloadedBytes: number;
  totalBytes: number;
  overallProgress: number;
  totalSpeedBytesPerSec: number;
  etaSeconds: number | null;
  activeModels: AIModelSpec[];
  failedModels: AIModelSpec[];
}

export interface AISlotReadinessSummary {
  coreSlots: CapabilitySlot[];
  builtinSlots: CapabilitySlot[];
  appliedCount: number;
  totalCoreCount: number;
  downloadingCoreCount: number;
  missingCoreCount: number;
}

export const EDITOR_CAPABILITY_SLOTS: readonly CapabilitySlot[] = [
  "matte",
  "human_parsing",
  "face_detector",
  "demographics",
  "scene_parsing",
  "depth",
  "inpaint",
  "relight",
  "restore",
  "interactive_seg",
  "culling_iq",
  "vlm_agent",
  "face_parsing",
  "face_embed",
  "body_pose",
  "neural_color_match",
];

const CLOUD_ONLY_FALLBACK_SLOTS = new Set<CapabilitySlot>(["vlm_agent"]);

export function isModelAvailableInEditor(model: AIModelSpec): boolean {
  return (
    EDITOR_CAPABILITY_SLOTS.includes(model.slot) &&
    (!["restore", "inpaint"].includes(model.slot) || model.runtime === "onnx")
  );
}

export function isCloudHardwareTier(tier?: HardwareTier | null): boolean {
  return tier === "cloud_studio" || tier === "cloud_flagship";
}

export function modelTotalBytes(model: AIModelSpec): number {
  const auxBytes = (model.auxiliary_files ?? []).reduce(
    (sum, item) => sum + (item.size_bytes || 0),
    0,
  );
  return (model.size_bytes || 0) + auxBytes;
}

export function isModelDownloadableForTier(
  model: AIModelSpec,
  _tier?: HardwareTier | null,
): boolean {
  // Remote cloud_slot weights run exclusively on Cloud GPU workers and must never be queued onto local SSD.
  if (model.runtime === "cloud_slot") {
    return false;
  }
  return true;
}

export function isModelDownloadActive(model: AIModelSpec): boolean {
  return Boolean(
    model.download && ACTIVE_DOWNLOAD_STATUSES.has(model.download.status),
  );
}

export function summarizeModelDownloads(
  models: readonly AIModelSpec[],
): AIDownloadSummary {
  const activeModels: AIModelSpec[] = [];
  const failedModels: AIModelSpec[] = [];
  let downloadingCount = 0;
  let queuedCount = 0;
  let verifyingCount = 0;
  let downloadedBytes = 0;
  let totalBytes = 0;
  let totalSpeedBytesPerSec = 0;

  for (const model of models) {
    const dl = model.download;
    if (!dl) continue;
    if (ACTIVE_DOWNLOAD_STATUSES.has(dl.status)) {
      activeModels.push(model);
      if (dl.status === "queued") queuedCount += 1;
      else if (dl.status === "verifying") verifyingCount += 1;
      else {
        downloadingCount += 1;
        if ((dl.speed_bytes_per_sec ?? 0) > 0) {
          totalSpeedBytesPerSec += dl.speed_bytes_per_sec ?? 0;
        }
      }

      const expected = Math.max(dl.total_bytes || 0, modelTotalBytes(model));
      const written =
        dl.status === "verifying"
          ? expected
          : Math.min(expected, dl.downloaded_bytes || 0);
      downloadedBytes += written;
      totalBytes += expected;
    } else if (dl.status === "failed" && !model.installed) {
      failedModels.push(model);
    }
  }

  // Sort active list: verifying -> downloading -> queued so users see moving bars at top.
  activeModels.sort((a, b) => {
    const rank = (s?: string) =>
      s === "verifying" ? 0 : s === "downloading" ? 1 : 2;
    const diff = rank(a.download?.status) - rank(b.download?.status);
    if (diff !== 0) return diff;
    return (b.download?.progress ?? 0) - (a.download?.progress ?? 0);
  });

  const overallProgress =
    totalBytes > 0
      ? Math.min(0.99, downloadedBytes / totalBytes)
      : activeModels.length > 0
        ? activeModels.reduce((sum, m) => sum + (m.download?.progress ?? 0), 0) /
          activeModels.length
        : 0;

  const remainingBytes = Math.max(0, totalBytes - downloadedBytes);
  const etaSeconds =
    totalSpeedBytesPerSec > 1024 ? Math.max(1, Math.round(remainingBytes / totalSpeedBytesPerSec)) : null;

  return {
    activeCount: activeModels.length,
    downloadingCount,
    queuedCount,
    verifyingCount,
    failedCount: failedModels.length,
    downloadedBytes,
    totalBytes,
    overallProgress,
    totalSpeedBytesPerSec,
    etaSeconds,
    activeModels,
    failedModels,
  };
}

export function getDownloadableRecommendedModels(
  models: readonly AIModelSpec[],
  tier?: HardwareTier | null,
): AIModelSpec[] {
  return models.filter(
    (m) =>
      m.recommended_for_current_tier && isModelDownloadableForTier(m, tier),
  );
}

export function summarizeSlotReadiness(
  slotOrder: readonly CapabilitySlot[],
  slots: Record<CapabilitySlot, SlotStatus> | undefined,
  models: readonly AIModelSpec[],
  tier?: HardwareTier | null,
): AISlotReadinessSummary {
  const coreSlots: CapabilitySlot[] = [];
  const builtinSlots: CapabilitySlot[] = [];

  if (!slots) {
    return {
      coreSlots,
      builtinSlots,
      appliedCount: 0,
      totalCoreCount: 0,
      downloadingCoreCount: 0,
      missingCoreCount: 0,
    };
  }

  const byId = new Map<string, AIModelSpec>();
  const downloadableBySlot = new Map<CapabilitySlot, AIModelSpec[]>();
  for (const model of models) {
    byId.set(model.id, model);
    if (isModelDownloadableForTier(model, tier)) {
      const list = downloadableBySlot.get(model.slot) ?? [];
      list.push(model);
      downloadableBySlot.set(model.slot, list);
    }
  }

  let appliedCount = 0;
  let downloadingCoreCount = 0;
  let missingCoreCount = 0;

  for (const slot of slotOrder) {
    const state = slots[slot];
    if (!state) continue;
    const targetSpec = state.target_model_id
      ? byId.get(state.target_model_id)
      : undefined;
    const hasDownloadableTarget = Boolean(
      state.target_model_id &&
        (!targetSpec || isModelDownloadableForTier(targetSpec, tier)),
    );
    const hasLocalVariant = (downloadableBySlot.get(slot)?.length ?? 0) > 0;
    const isCore = state.installed || hasDownloadableTarget || hasLocalVariant;

    if (!isCore) {
      builtinSlots.push(slot);
      continue;
    }

    coreSlots.push(slot);
    const slotModels = models.filter((m) => m.slot === slot);
    const slotDownloading = slotModels.some(isModelDownloadActive);

    if (state.installed) {
      appliedCount += 1;
    }
    if (slotDownloading) {
      downloadingCoreCount += 1;
    } else if (!state.installed && (hasDownloadableTarget || hasLocalVariant)) {
      missingCoreCount += 1;
    }
  }

  return {
    coreSlots,
    builtinSlots,
    appliedCount,
    totalCoreCount: coreSlots.length,
    downloadingCoreCount,
    missingCoreCount,
  };
}

export function countAppliedAccelerationSlots(
  acceleration?: AccelerationStatus | null,
  models?: readonly AIModelSpec[] | null,
): { applied: number; totalTarget: number } {
  if (!acceleration?.slots) return { applied: 0, totalTarget: 0 };
  if (models && models.length > 0) {
    const summary = summarizeSlotReadiness(
      EDITOR_CAPABILITY_SLOTS,
      acceleration.slots,
      models.filter(isModelAvailableInEditor),
      acceleration.hardware.effective_tier,
    );
    return { applied: summary.appliedCount, totalTarget: summary.totalCoreCount };
  }
  let applied = 0;
  let totalTarget = 0;
  for (const slot of EDITOR_CAPABILITY_SLOTS) {
    const state = acceleration.slots[slot];
    if (!state) continue;
    if (state.installed) {
      applied += 1;
      totalTarget += 1;
    } else if (state.target_model_id && !CLOUD_ONLY_FALLBACK_SLOTS.has(slot)) {
      totalTarget += 1;
    }
  }
  return { applied, totalTarget };
}

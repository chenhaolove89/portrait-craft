import { tr } from "../i18n";
import { hasIssue, manualTags, singletonLabel, wasManual } from "../i18n/cullLegacy";
import type { BurstGroup, CullingDecisionSnapshot, FaceCullMetrics, PhotoCullAnalysis } from "../types/api";

export type CullFlag = "none" | "keep" | "reject";
export type CullRating = 0 | 1 | 2 | 3 | 4 | 5;
export type CullColorLabel = "none" | "red" | "yellow" | "green" | "blue" | "purple";
export type CullFilter =
  | "all"
  | "unrated"
  | "keep"
  | "reject"
  | "fourPlus"
  | "five"
  | "ai_keep"
  | "ai_closed_eye"
  | "ai_blurry"
  | "ai_reject"
  | "color_red"
  | "color_yellow"
  | "color_green"
  | "color_blue"
  | "color_purple";
export type LibraryViewMode = "burst" | "grid" | "compare" | "eye_matrix";

export const CULL_COLOR_LABELS: ReadonlyArray<{
  value: Exclude<CullColorLabel, "none">;
  label: string;
  hex: string;
  shortcut: string;
}> = [
  { value: "red", get label() { return tr("photoLibrary.redLabel"); }, hex: "#ef4444", shortcut: "6" },
  { value: "yellow", get label() { return tr("photoLibrary.yellowLabel"); }, hex: "#eab308", shortcut: "7" },
  { value: "green", get label() { return tr("photoLibrary.greenLabel"); }, hex: "#22c55e", shortcut: "8" },
  { value: "blue", get label() { return tr("photoLibrary.blueLabel"); }, hex: "#3b82f6", shortcut: "9" },
  { value: "purple", get label() { return tr("photoLibrary.purpleLabel"); }, hex: "#a855f7", shortcut: "0" },
];

export interface ImageCulling {
  rating: CullRating;
  flag: CullFlag;
  color_label?: CullColorLabel;
  comment?: string;
  updated_at: string;
}

export type CullingState = Record<string, ImageCulling>;
export type CullingPatch = Partial<Pick<ImageCulling, "rating" | "flag" | "color_label" | "comment">>;

export interface ManualCullOverrides {
  forcedBestByGroup: Record<string, string>;
  dismissedAiPaths: Record<string, boolean>;
  customGroups: BurstGroup[] | null;
}

export const EMPTY_MANUAL_OVERRIDES: ManualCullOverrides = {
  forcedBestByGroup: {},
  dismissedAiPaths: {},
  customGroups: null,
};

const STORAGE_KEY = "portrait-craft.culling.v1";
const EMPTY_ENTRY: ImageCulling = { rating: 0, flag: "none", updated_at: "" };
const VALID_COLOR_LABELS = new Set<CullColorLabel>(["none", "red", "yellow", "green", "blue", "purple"]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

export function getCulling(state: CullingState, path: string): ImageCulling {
  return state[path] ?? EMPTY_ENTRY;
}

function applyPatchToTarget(
  target: CullingState,
  path: string,
  patch: CullingPatch,
  now: string,
): void {
  if (!path) return;
  const current = getCulling(target, path);
  const rating = patch.rating ?? current.rating;
  const flag = patch.flag ?? current.flag;
  const rawColor = patch.color_label ?? current.color_label ?? "none";
  const colorLabel: CullColorLabel = VALID_COLOR_LABELS.has(rawColor) ? rawColor : "none";
  const comment = (patch.comment ?? current.comment ?? "").trim().slice(0, 2000);
  if (rating === 0 && flag === "none" && colorLabel === "none" && !comment) {
    delete target[path];
    return;
  }
  target[path] = {
    rating,
    flag,
    ...(colorLabel !== "none" ? { color_label: colorLabel } : {}),
    ...(comment ? { comment } : {}),
    updated_at: now,
  };
}

export function updateCulling(
  state: CullingState,
  path: string,
  patch: CullingPatch,
  now = new Date().toISOString(),
): CullingState {
  if (!path) return state;
  const next = { ...state };
  applyPatchToTarget(next, path, patch, now);
  return next;
}

export function matchesCullFilter(
  path: string,
  state: CullingState,
  filter: CullFilter,
  aiByPath?: Record<string, PhotoCullAnalysis>,
): boolean {
  const entry = getCulling(state, path);
  const ai = aiByPath?.[path];
  switch (filter) {
    case "unrated": return entry.rating === 0;
    case "keep": return entry.flag === "keep";
    case "reject": return entry.flag === "reject";
    case "fourPlus": return entry.rating >= 4;
    case "five": return entry.rating === 5;
    case "ai_keep": return ai?.recommended_flag === "keep";
    case "ai_closed_eye": return !!ai && hasIssue(ai, "closed_eye");
    case "ai_blurry": return !!ai && hasIssue(ai, "blurry_eye");
    case "ai_reject": return ai?.burst_role === "reject_candidate" || ai?.recommended_flag === "reject";
    case "color_red": return entry.color_label === "red";
    case "color_yellow": return entry.color_label === "yellow";
    case "color_green": return entry.color_label === "green";
    case "color_blue": return entry.color_label === "blue";
    case "color_purple": return entry.color_label === "purple";
    default: return true;
  }
}

export function filterLibrary<T extends { path: string }>(
  images: readonly T[],
  state: CullingState,
  filter: CullFilter,
  aiByPath?: Record<string, PhotoCullAnalysis>,
): T[] {
  return images.filter((image) => matchesCullFilter(image.path, state, filter, aiByPath));
}

export function loadCulling(): CullingState {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (!isRecord(stored) || stored.version !== 1 || !isRecord(stored.images)) return {};
    return Object.fromEntries(Object.entries(stored.images).flatMap(([path, value]) => {
      if (!path || !isRecord(value)) return [];
      const { rating, flag, color_label: colorLabel, comment, updated_at: updatedAt } = value;
      if (!Number.isInteger(rating) || (rating as number) < 0 || (rating as number) > 5) return [];
      if (flag !== "none" && flag !== "keep" && flag !== "reject") return [];
      const parsedColor =
        typeof colorLabel === "string" && VALID_COLOR_LABELS.has(colorLabel as CullColorLabel)
          ? (colorLabel as CullColorLabel)
          : "none";
      const trimmedComment = typeof comment === "string" ? comment.trim().slice(0, 2000) : "";
      if (rating === 0 && flag === "none" && parsedColor === "none" && !trimmedComment) return [];
      return [[path, {
        rating: rating as CullRating,
        flag,
        ...(parsedColor !== "none" ? { color_label: parsedColor } : {}),
        ...(trimmedComment ? { comment: trimmedComment } : {}),
        updated_at: typeof updatedAt === "string" ? updatedAt : "",
      }]];
    }));
  } catch {
    return {};
  }
}

export function storeCulling(state: CullingState): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, images: state }));
}

export function toCullingDecisionSnapshots(
  state: CullingState,
  paths: readonly string[],
): Record<string, CullingDecisionSnapshot> {
  const snapshot: Record<string, CullingDecisionSnapshot> = {};
  for (const path of paths) {
    const entry = getCulling(state, path);
    snapshot[path] = { flag: entry.flag, rating: entry.rating };
  }
  return snapshot;
}

export function applyAiDecisions(
  state: CullingState,
  updates: Record<string, CullingDecisionSnapshot>,
  now = new Date().toISOString(),
): CullingState {
  const next = { ...state };
  for (const [path, patch] of Object.entries(updates)) {
    if (!path) continue;
    const clampedRating = Math.max(0, Math.min(5, Math.round(patch.rating))) as CullRating;
    applyPatchToTarget(next, path, { flag: patch.flag, rating: clampedRating }, now);
  }
  return next;
}

export function restoreCullingSnapshot(
  state: CullingState,
  snapshot: Record<string, CullingDecisionSnapshot>,
  now = new Date().toISOString(),
): CullingState {
  return applyAiDecisions(state, snapshot, now);
}

/**
 * Preserve the earliest undo snapshot across repeated/incremental AI strategy applies.
 * Empty `incoming` never clears an existing undo snapshot.
 */
export function mergeUndoSnapshot(
  existing: Record<string, CullingDecisionSnapshot> | null,
  incoming: Record<string, CullingDecisionSnapshot>,
): Record<string, CullingDecisionSnapshot> | null {
  const incomingEntries = Object.entries(incoming);
  if (incomingEntries.length === 0) {
    return existing;
  }
  if (!existing) {
    return { ...incoming };
  }
  const merged: Record<string, CullingDecisionSnapshot> = { ...existing };
  for (const [path, snap] of incomingEntries) {
    if (!(path in merged)) {
      merged[path] = snap;
    }
  }
  return merged;
}

/**
 * Filter AI strategy updates against the latest client culling state so manual
 * flag/rating edits made while the request was in flight are never overwritten.
 */
export function reconcilePendingAiDecisions(
  latestCulling: CullingState,
  submittedSnapshots: Record<string, CullingDecisionSnapshot>,
  appliedUpdated: Record<string, CullingDecisionSnapshot>,
  appliedPrevious: Record<string, CullingDecisionSnapshot>,
): {
  safeUpdates: Record<string, CullingDecisionSnapshot>;
  safePrevious: Record<string, CullingDecisionSnapshot>;
  skippedConcurrentCount: number;
} {
  const safeUpdates: Record<string, CullingDecisionSnapshot> = {};
  const safePrevious: Record<string, CullingDecisionSnapshot> = {};
  let skippedConcurrentCount = 0;

  for (const [path, nextDecision] of Object.entries(appliedUpdated)) {
    const current = getCulling(latestCulling, path);
    const submitted = submittedSnapshots[path] ?? { flag: "none", rating: 0 };
    if (current.flag !== submitted.flag || current.rating !== submitted.rating) {
      skippedConcurrentCount += 1;
      continue;
    }
    safeUpdates[path] = nextDecision;
    safePrevious[path] = appliedPrevious[path] ?? submitted;
  }

  return { safeUpdates, safePrevious, skippedConcurrentCount };
}

export function resolveVisibleLibraryTarget(
  previewSource: string,
  visiblePaths: readonly string[],
): string {
  if (!visiblePaths.length) return "";
  return visiblePaths.includes(previewSource) ? previewSource : visiblePaths[0];
}

export function resolveBurstCompareSelection(
  groupBestPath: string,
  visibleGroupPaths: readonly string[],
): string {
  if (!visibleGroupPaths.length) return "";
  return visibleGroupPaths.includes(groupBestPath) ? groupBestPath : visibleGroupPaths[0];
}

export function resolveCullAnalyzeTarget(params: {
  importScope: "folder" | "paths";
  inspectionFolder?: string | null;
  inputDir?: string;
  recursive: boolean;
  paths: readonly string[];
  constrainToPaths?: boolean;
}): { folder: string; recursive: boolean } | { paths: string[] } {
  const folder = params.inspectionFolder || params.inputDir || "";
  if (!params.constrainToPaths && params.importScope === "folder" && folder) {
    return { folder, recursive: params.recursive };
  }
  return { paths: [...params.paths] };
}

function sliceWindowContaining<T extends { path: string }>(
  items: readonly T[],
  targetPath: string,
  maxItems: number,
): T[] {
  if (items.length <= maxItems) {
    return [...items];
  }
  const idx = items.findIndex((item) => item.path === targetPath);
  if (idx < 0) {
    return items.slice(0, maxItems);
  }
  const start = idx < maxItems ? 0 : Math.min(idx - maxItems + 1, items.length - maxItems);
  return items.slice(start, start + maxItems);
}

export function resolveBurstCompareCandidates<T extends { path: string }>(
  visibleImages: readonly T[],
  currentPath: string,
  groups: readonly BurstGroup[],
  aiByPath: Record<string, PhotoCullAnalysis>,
  maxCandidates = 4,
): T[] {
  if (!visibleImages.length) return [];
  const byPath = new Map(visibleImages.map((img) => [img.path, img]));
  const currentGroup = groups.find((g) => g.photo_paths.includes(currentPath))
    ?? (aiByPath[currentPath] ? groups.find((g) => g.group_id === aiByPath[currentPath].burst_group_id) : undefined);
  if (currentGroup && currentGroup.photo_paths.length > 1) {
    const inGroup = currentGroup.photo_paths
      .map((p) => byPath.get(p))
      .filter((item): item is T => Boolean(item));
    if (inGroup.length > 1) {
      return sliceWindowContaining(inGroup, currentPath, maxCandidates);
    }
  }
  const firstMultiGroup = groups.find(
    (g) => g.photo_paths.length > 1 && g.photo_paths.some((p) => byPath.has(p)),
  );
  if (firstMultiGroup && !currentPath) {
    return firstMultiGroup.photo_paths
      .map((p) => byPath.get(p))
      .filter((item): item is T => Boolean(item))
      .slice(0, maxCandidates);
  }

  return sliceWindowContaining(visibleImages, currentPath, maxCandidates);
}

export interface BurstEyeMatrixColumn<T extends { path: string; filename: string } = { path: string; filename: string }> {
  image: T;
  analysis?: PhotoCullAnalysis;
  culling: ImageCulling;
  isBest: boolean;
  isManualBest: boolean;
  allClear: boolean;
  closedEyeCount: number;
  blurryEyeCount: number;
  awkwardMouthCount: number;
  avgSharpness: number;
  avgSmile: number;
}

export interface BurstEyeMatrixRow {
  slotIndex: number;
  personLabel: string;
  cells: Array<{
    photoPath: string;
    face: FaceCullMetrics | null;
    isRowBest: boolean;
  }>;
  closedCount: number;
  sharpCount: number;
}

export interface BurstEyeMatrixModel<T extends { path: string; filename: string } = { path: string; filename: string }> {
  activeGroup: BurstGroup | null;
  availableGroups: BurstGroup[];
  columns: BurstEyeMatrixColumn<T>[];
  rows: BurstEyeMatrixRow[];
}

function personSlotLetter(slotIndex: number): string {
  const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  return slotIndex < letters.length ? tr("portraitRetouchSections.person2", { value: letters[slotIndex] }) : tr("culling.person", { value: slotIndex + 1 });
}

export function normalizeSmilePercent(score: number): number {
  if (!Number.isFinite(score) || score <= 0) return 0;
  const pct = score <= 1 ? score * 100 : score;
  return Math.max(0, Math.min(100, Math.round(pct)));
}

function faceQualityRank(face: FaceCullMetrics): number {
  const openBonus = face.eye_status === "open" ? 100 : face.eye_status === "squint" ? 40 : -120;
  const focusBonus = face.focus_status === "sharp" ? 60 : face.focus_status === "soft" ? 15 : -80;
  const mouthPenalty = face.awkward_mouth ? -25 : 0;
  return openBonus + focusBonus + mouthPenalty + face.eye_sharpness * 0.45 + normalizeSmilePercent(face.smile_score) * 0.2;
}

/**
 * Build a Photo-column × Person-row 100% eye/expression matrix for a burst group.
 */
export function buildBurstEyeMatrix<T extends { path: string; filename: string }>(
  visibleImages: readonly T[],
  currentPath: string,
  groups: readonly BurstGroup[],
  aiByPath: Record<string, PhotoCullAnalysis>,
  culling: CullingState,
  options?: {
    groupId?: string | null;
    maxColumns?: number;
    manualBestPaths?: ReadonlySet<string>;
  },
): BurstEyeMatrixModel<T> {
  const maxCols = Math.max(2, Math.min(8, options?.maxColumns ?? 6));
  const byPath = new Map(visibleImages.map((img) => [img.path, img]));
  const availableGroups = groups.filter(
    (g) => g.photo_paths.some((p) => byPath.has(p)),
  );

  let activeGroup: BurstGroup | null = null;
  if (options?.groupId) {
    activeGroup = availableGroups.find((g) => g.group_id === options.groupId) ?? null;
  }
  if (!activeGroup && currentPath) {
    activeGroup = availableGroups.find((g) => g.photo_paths.includes(currentPath)) ?? null;
  }
  if (!activeGroup) {
    activeGroup = availableGroups.find((g) => g.photo_paths.length > 1) ?? availableGroups[0] ?? null;
  }

  let candidateImages: T[];
  if (activeGroup) {
    const inGroup = activeGroup.photo_paths
      .map((p) => byPath.get(p))
      .filter((item): item is T => Boolean(item));
    candidateImages = inGroup.length > 0
      ? sliceWindowContaining(inGroup, currentPath, maxCols)
      : sliceWindowContaining(visibleImages, currentPath, maxCols);
  } else {
    candidateImages = sliceWindowContaining(visibleImages, currentPath, maxCols);
  }

  const columns: BurstEyeMatrixColumn<T>[] = candidateImages.map((image) => {
    const analysis = aiByPath[image.path];
    const faces = analysis?.faces ?? [];
    const closedEyeCount = faces.filter((f) => f.eye_status === "closed").length;
    const blurryEyeCount = faces.filter((f) => f.focus_status === "blurry").length;
    const awkwardMouthCount = faces.filter((f) => f.awkward_mouth).length;
    const avgSharpness = faces.length > 0
      ? faces.reduce((sum, f) => sum + f.eye_sharpness, 0) / faces.length
      : (analysis?.focus_score ?? 0);
    const avgSmile = faces.length > 0
      ? faces.reduce((sum, f) => sum + normalizeSmilePercent(f.smile_score), 0) / faces.length
      : 0;
    const isManualBest = Boolean(options?.manualBestPaths?.has(image.path));
    const isPreAiGroupBest = Boolean(
      !analysis &&
        activeGroup &&
        activeGroup.group_id !== "ungrouped" &&
        activeGroup.photo_paths.length > 1 &&
        activeGroup.best_path === image.path,
    );
    const isBest = Boolean(
      isManualBest || analysis?.burst_role === "recommended_best" || isPreAiGroupBest,
    );
    return {
      image,
      analysis,
      culling: getCulling(culling, image.path),
      isBest,
      isManualBest,
      allClear: faces.length > 0 && closedEyeCount === 0 && blurryEyeCount === 0,
      closedEyeCount,
      blurryEyeCount,
      awkwardMouthCount,
      avgSharpness: Math.round(avgSharpness),
      avgSmile: Math.round(avgSmile),
    };
  });

  // Sort faces within each photo left-to-right so multi-person slots align across burst frames.
  const alignedFacesByPath = new Map<string, FaceCullMetrics[]>();
  let maxFaceSlots = 0;
  for (const col of columns) {
    const sortedFaces = [...(col.analysis?.faces ?? [])].sort((a, b) => {
      const ax = a.face_box?.[0] ?? a.eye_crop_box?.[0] ?? a.face_index;
      const bx = b.face_box?.[0] ?? b.eye_crop_box?.[0] ?? b.face_index;
      return ax - bx;
    });
    alignedFacesByPath.set(col.image.path, sortedFaces);
    if (sortedFaces.length > maxFaceSlots) {
      maxFaceSlots = sortedFaces.length;
    }
  }

  const rows: BurstEyeMatrixRow[] = [];
  for (let slot = 0; slot < maxFaceSlots; slot += 1) {
    let bestPath: string | null = null;
    let bestRank = -Infinity;
    let closedCount = 0;
    let sharpCount = 0;
    let detectedLabel: string | null = null;

    const rawCells = columns.map((col) => {
      const face = alignedFacesByPath.get(col.image.path)?.[slot] ?? null;
      if (face) {
        if (!detectedLabel && face.label) detectedLabel = face.label;
        if (face.eye_status === "closed") closedCount += 1;
        if (face.focus_status === "sharp") sharpCount += 1;
        const rank = faceQualityRank(face);
        if (rank > bestRank) {
          bestRank = rank;
          bestPath = col.image.path;
        }
      }
      return { photoPath: col.image.path, face };
    });

    rows.push({
      slotIndex: slot,
      personLabel: maxFaceSlots > 1 ? personSlotLetter(slot) : (detectedLabel || tr("culling.personA")),
      cells: rawCells.map((cell) => ({
        ...cell,
        isRowBest: Boolean(cell.face && bestPath === cell.photoPath && cell.face.eye_status !== "closed"),
      })),
      closedCount,
      sharpCount,
    });
  }

  return {
    activeGroup,
    availableGroups,
    columns,
    rows,
  };
}

function pickBestPhotoPath(
  photoPaths: readonly string[],
  aiByPath: Record<string, PhotoCullAnalysis>,
  dismissedPaths?: ReadonlySet<string>,
): string {
  const rankTier = (p: string): number => {
    if (dismissedPaths?.has(p)) return 0;
    const entry = aiByPath[p];
    if (!entry) return 1;
    return !hasIssue(entry, "closed_eye") && !hasIssue(entry, "blurry_eye") ? 2 : 0;
  };
  return [...photoPaths].sort((a, b) => {
    const tierDiff = rankTier(b) - rankTier(a);
    if (tierDiff !== 0) return tierDiff;
    return (aiByPath[b]?.overall_score ?? 0) - (aiByPath[a]?.overall_score ?? 0);
  })[0];
}

function computeGroupAvgScore(
  photoPaths: readonly string[],
  aiByPath: Record<string, PhotoCullAnalysis>,
): number {
  const scored = photoPaths
    .map((p) => aiByPath[p]?.overall_score)
    .filter((s): s is number => typeof s === "number" && Number.isFinite(s));
  if (!scored.length) return 0;
  const mean = scored.reduce((acc, s) => acc + s, 0) / scored.length;
  return Math.round(mean * 10) / 10;
}

export function buildEffectiveCullView(
  images: readonly { path: string; filename: string }[],
  baseGroups: readonly BurstGroup[],
  baseAiByPath: Record<string, PhotoCullAnalysis>,
  overrides: ManualCullOverrides,
): {
  groups: BurstGroup[];
  aiByPath: Record<string, PhotoCullAnalysis>;
  manualBestPaths: Set<string>;
  dismissedPaths: Set<string>;
} {
  const imagePathSet = new Set(images.map((img) => img.path));
  const rawGroups = overrides.customGroups ?? baseGroups;
  const prunedGroupIds = new Set<string>();
  const sourceGroups: BurstGroup[] = rawGroups
    .map((g) => {
      const filtered = g.photo_paths.filter((p) => imagePathSet.has(p));
      if (filtered.length < g.photo_paths.length) {
        prunedGroupIds.add(g.group_id);
      }
      return { ...g, photo_paths: filtered };
    })
    .filter((g) => g.photo_paths.length > 0);

  const nextAiByPath: Record<string, PhotoCullAnalysis> = {};
  for (const [p, analysis] of Object.entries(baseAiByPath)) {
    if (!imagePathSet.has(p)) continue;
    nextAiByPath[p] = { ...analysis };
  }

  const manualBestPaths = new Set<string>();
  const dismissedPaths = new Set<string>();

  for (const [p, dismissed] of Object.entries(overrides.dismissedAiPaths)) {
    if (!dismissed || !imagePathSet.has(p)) continue;
    dismissedPaths.add(p);
    if (nextAiByPath[p]) {
      nextAiByPath[p] = {
        ...nextAiByPath[p],
        has_closed_eye: false,
        has_blurry_eye: false,
        has_awkward_mouth: false,
        manual_best: false,
        closed_eye_faces: [],
        blurry_eye_faces: [],
        awkward_mouth_faces: [],
        burst_role: "backup",
        recommended_flag: "none",
        recommended_rating: 0,
        tags: [],
        reason_codes: [],
        recommendation_code: "dismissed",
        recommendation_reason: tr("photoLibrary.aiTagsDismissedManually"),
      };
    }
  }

  const effectiveGroups: BurstGroup[] = sourceGroups.map((group) => {
    const isUngrouped = group.group_id === "ungrouped";
    const forced = overrides.forcedBestByGroup[group.group_id];
    const isManualBest = Boolean(
      !isUngrouped &&
        group.photo_paths.length > 1 &&
        forced &&
        group.photo_paths.includes(forced),
    );
    const originalBestVisible =
      !isUngrouped &&
      group.photo_paths.includes(group.best_path) &&
      !dismissedPaths.has(group.best_path);
    const nonDismissedPaths = group.photo_paths.filter((p) => !dismissedPaths.has(p));
    const bestPath = isUngrouped
      ? ""
      : isManualBest
        ? forced!
        : originalBestVisible
          ? group.best_path
          : nonDismissedPaths.length > 0
            ? pickBestPhotoPath(nonDismissedPaths, nextAiByPath, dismissedPaths)
            : "";
    const needsChampionReconcile =
      !isUngrouped &&
      Boolean(
        overrides.customGroups || !group.photo_paths.includes(group.best_path) || !originalBestVisible,
      );
    if (isManualBest && bestPath) {
      manualBestPaths.add(bestPath);
    }

    const others = group.photo_paths.filter((p) => p !== bestPath);
    others.sort((a, b) => (nextAiByPath[b]?.overall_score ?? 0) - (nextAiByPath[a]?.overall_score ?? 0));
    const orderedPaths = bestPath ? [bestPath, ...others] : others;

    const backupPaths: string[] = [];
    const rejectPaths: string[] = [];

    orderedPaths.forEach((p, idx) => {
      const rank = idx + 1;
      const existing = nextAiByPath[p];
      if (!existing) {
        if (p !== bestPath) {
          backupPaths.push(p);
        }
        return;
      }

      if (isUngrouped) {
        const finalRole = existing.burst_role;
        if (finalRole === "reject_candidate") rejectPaths.push(p);
        else backupPaths.push(p);
        return;
      }

      const isDismissed = dismissedPaths.has(p);
      if (p === bestPath && isManualBest) {
        nextAiByPath[p] = {
          ...existing,
          manual_best: true,
          burst_group_id: group.group_id,
          burst_rank: 1,
          burst_role: "recommended_best",
          recommended_flag: "keep",
          recommendation_code: "manual_best",
          recommendation_reason: tr("photoLibrary.manuallySelectedAsBest"),
          ...manualTags(existing, true),
        };
      } else if (
        p === bestPath
        && needsChampionReconcile
        && !isDismissed
        && !hasIssue(existing, "closed_eye")
        && !hasIssue(existing, "blurry_eye")
      ) {
        nextAiByPath[p] = {
          ...existing,
          manual_best: false,
          burst_group_id: group.group_id,
          burst_rank: 1,
          burst_role: "recommended_best",
          recommended_flag: "keep",
          recommendation_code: "reselected",
          recommendation_reason:
            group.photo_paths.length > 1
              ? tr("culling.mergedGroupBestScore", { value: Math.round(existing.overall_score) })
              : tr("culling.singleBestScore", { value: Math.round(existing.overall_score) }),
        };
      } else if (p !== bestPath && existing.burst_role === "recommended_best") {
        nextAiByPath[p] = {
          ...existing,
          manual_best: false,
          burst_group_id: group.group_id,
          burst_rank: rank,
          burst_role: "backup",
          recommended_flag: "none",
          recommendation_code: "alternate",
          recommendation_reason: isManualBest ? tr("culling.alternateAnotherPhotoChosenManually") : tr("culling.alternateRank", { rank }),
          ...manualTags(existing, false),
        };
      } else if (p === bestPath && isDismissed && !isManualBest) {
        nextAiByPath[p] = {
          ...existing,
          manual_best: false,
          burst_group_id: group.group_id,
          burst_rank: rank,
          burst_role: "backup",
          recommended_flag: "none",
        };
      } else {
        nextAiByPath[p] = {
          ...existing,
          manual_best: false,
          burst_group_id: group.group_id,
          burst_rank: rank,
        };
      }

      const finalRole = nextAiByPath[p].burst_role;
      if (finalRole === "reject_candidate") {
        rejectPaths.push(p);
      } else if (p !== bestPath) {
        backupPaths.push(p);
      }
    });

    const bestName = bestPath.split(/[\\/]/).pop() ?? bestPath;
    const wasPruned = prunedGroupIds.has(group.group_id);
    const prunedToSingleton = wasPruned && group.photo_paths.length <= 1;
    const resolvedLabel =
      !isUngrouped && prunedToSingleton
        ? singletonLabel(group.label)
        : group.label;
    const bestRole = bestPath ? nextAiByPath[bestPath]?.burst_role : undefined;
    const resolvedReason = isUngrouped
      ? group.reason
      : isManualBest
        ? tr("cullPresentation.manualBest2", { match: bestName })
        : !bestPath
          ? tr("photoLibrary.aiTagsDismissedManually")
          : wasPruned
            ? recomputeShrunkGroupReason(group.photo_paths.length)
            : bestPath !== group.best_path || wasManual(group)
              ? (group.photo_paths.length > 1
                  ? (bestRole === "reject_candidate"
                      ? tr("culling.checkRemainingPhotosForBlinksOr")
                      : tr("culling.bestReselectedAutomatically"))
                  : tr("culling.singleShot"))
              : group.reason;
    return {
      ...group,
      label: resolvedLabel,
      best_path: bestPath,
      backup_paths: backupPaths,
      reject_paths: rejectPaths,
      is_burst: !isUngrouped && group.photo_paths.length > 1,
      ...(wasPruned
        ? { avg_score: computeGroupAvgScore(group.photo_paths, nextAiByPath) }
        : {}),
      reason: resolvedReason,
      reason_code: isManualBest ? "manual_best"
        : isUngrouped || (bestPath && !wasPruned && bestPath === group.best_path && !wasManual(group))
          ? group.reason_code : undefined,
    };
  });

  return { groups: effectiveGroups, aiByPath: nextAiByPath, manualBestPaths, dismissedPaths };
}

function recomputeShrunkGroupReason(remainingCount: number): string {
  if (remainingCount <= 1) return tr("culling.singleShot");
  return tr("culling.burstShots", { remainingCount });
}

function seedBaselineGroups(
  images: readonly { path: string; filename: string }[],
  existingGroups: readonly BurstGroup[],
  aiByPath: Record<string, PhotoCullAnalysis>,
): BurstGroup[] {
  if (existingGroups.length > 0) {
    return existingGroups.map((g) => ({ ...g, photo_paths: [...g.photo_paths] }));
  }
  return images.map((img, index) => {
    const score = aiByPath[img.path]?.overall_score ?? 0;
    return {
      group_id: `manual_init_${index + 1}`,
      label: tr("culling.single", { value: index + 1 }),
      photo_paths: [img.path],
      best_path: img.path,
      backup_paths: [],
      reject_paths: [],
      reason: tr("culling.singleShot"),
      avg_score: score,
      is_burst: false,
    };
  });
}

export function mergePathsIntoBurstGroup(
  images: readonly { path: string; filename: string }[],
  existingGroups: readonly BurstGroup[],
  aiByPath: Record<string, PhotoCullAnalysis>,
  selectedPaths: ReadonlySet<string>,
): BurstGroup[] {
  const orderedSelected = images.map((img) => img.path).filter((p) => selectedPaths.has(p));
  if (orderedSelected.length < 2) {
    return existingGroups.map((g) => ({ ...g, photo_paths: [...g.photo_paths] }));
  }

  const base = seedBaselineGroups(images, existingGroups, aiByPath);
  const selectedSet = new Set(orderedSelected);
  const remainingGroups: BurstGroup[] = [];
  for (const g of base) {
    const kept = g.photo_paths.filter((p) => !selectedSet.has(p));
    if (!kept.length) continue;
    const best = kept.includes(g.best_path) ? g.best_path : pickBestPhotoPath(kept, aiByPath);
    const shrank = kept.length !== g.photo_paths.length;
    remainingGroups.push({
      ...g,
      photo_paths: kept,
      best_path: best,
      is_burst: kept.length > 1,
      avg_score: shrank ? computeGroupAvgScore(kept, aiByPath) : g.avg_score,
      label: kept.length > 1 ? g.label : singletonLabel(g.label),
      reason: shrank ? recomputeShrunkGroupReason(kept.length) : g.reason,
    });
  }

  const bestCandidate = pickBestPhotoPath(orderedSelected, aiByPath);
  const newGroup: BurstGroup = {
    group_id: `manual_burst_${Date.now().toString(36)}`,
    label: tr("culling.manualBurst", { value: remainingGroups.length + 1 }),
    photo_paths: orderedSelected,
    best_path: bestCandidate,
    backup_paths: orderedSelected.filter((p) => p !== bestCandidate),
    reject_paths: [],
    reason: tr("culling.manuallyGroupedPhotos", { count: orderedSelected.length }),
    avg_score: computeGroupAvgScore(orderedSelected, aiByPath),
    is_burst: true,
  };

  return [newGroup, ...remainingGroups];
}

export function splitPathFromBurstGroup(
  images: readonly { path: string; filename: string }[],
  existingGroups: readonly BurstGroup[],
  aiByPath: Record<string, PhotoCullAnalysis>,
  targetPath: string,
): BurstGroup[] {
  const base = seedBaselineGroups(images, existingGroups, aiByPath);
  const targetGroup = base.find((g) => g.photo_paths.includes(targetPath));
  if (!targetGroup || targetGroup.photo_paths.length <= 1) {
    return base;
  }

  const result: BurstGroup[] = [];
  for (const g of base) {
    if (g.group_id !== targetGroup.group_id) {
      result.push(g);
      continue;
    }
    const rest = g.photo_paths.filter((p) => p !== targetPath);
    const restBest = rest.includes(g.best_path) ? g.best_path : pickBestPhotoPath(rest, aiByPath);
    result.push({
      ...g,
      photo_paths: rest,
      best_path: restBest,
      is_burst: rest.length > 1,
      avg_score: computeGroupAvgScore(rest, aiByPath),
      label: rest.length > 1 ? g.label : tr("culling.single2", { value: rest[0].split(/[\\/]/).pop() ?? "" }),
      reason: recomputeShrunkGroupReason(rest.length),
    });
    result.push({
      group_id: `manual_split_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      label: tr("culling.manualSingle", { value: targetPath.split(/[\\/]/).pop() ?? tr("eyeLoupePanel.single") }),
      photo_paths: [targetPath],
      best_path: targetPath,
      backup_paths: [],
      reject_paths: [],
      reason: tr("culling.manuallySplitFromBurst"),
      avg_score: aiByPath[targetPath]?.overall_score ?? 0,
      is_burst: false,
    });
  }
  return result;
}

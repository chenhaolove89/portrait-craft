import { getCulling, updateCulling } from "./culling";
import type { CullingState } from "./culling";
import { normalizeFraming } from "./framing";
import { withoutManualEdits } from "./manualRepair";
import type { ImageEditHistory } from "./workspace";
import type { WorkbenchRecipe } from "../types/api";

/** A look can change the grade, but never supplies a different photo's local repair. */
export function withPhotoCleanup(look: WorkbenchRecipe, photo: WorkbenchRecipe): WorkbenchRecipe {
  return { ...look, adjustments: { ...look.adjustments, cleanup_id: photo.adjustments.cleanup_id, ai_color: photo.adjustments.ai_color } };
}

/** Keep shared grading and export settings, never another composition's coordinates or face IDs. */
export function recipeForNewPhoto(source: WorkbenchRecipe): WorkbenchRecipe {
  return {
    ...source,
    face_edits: [],
    adjustments: withoutManualEdits({
      ...source.adjustments,
      ai_color: undefined,
      framing: normalizeFraming(null),
      local_adjustments: [],
    }),
  };
}

export interface WorkflowStageCounts {
  total: number;
  kept: number;
  rejected: number;
  nonRejected: number;
  editedInPool: number;
  uneditedInPool: number;
  editedTotal: number;
}

export function isPhotoEdited(histories: Record<string, ImageEditHistory>, path: string): boolean {
  return isHistoryEdited(histories[path]);
}

function adjustmentSignature({ ai_skin, ai_color, restore, cleanup_id, ...rest }: WorkbenchRecipe["adjustments"]) {
  const activeRestore = restore && (restore.mode === "off" || restore.strength === 0)
    ? { ...restore, mode: "off", strength: 0 } : restore;
  return JSON.stringify({
    ...rest, restore: activeRestore, cleanup_id: cleanup_id ?? undefined,
    ai_skin: ai_skin || undefined, ai_color: ai_color?.strength ? ai_color : undefined,
  });
}

export function isHistoryEdited(history?: ImageEditHistory): boolean {
  if (!history?.entries[history.index]) return false;
  if (history.initial_edited || history.entries[history.index].recipe.adjustments.cleanup_id) return true;
  if (history.index <= 0) return false;
  const initial = history.entries[0]?.recipe;
  const current = history.entries[history.index]?.recipe;
  if (!initial || !current) return true;
  // Pure export-panel changes (format/quality/watermark/frame) should not falsely mark an untouched raw as retouched.
  if (
    initial.preset === current.preset &&
    JSON.stringify(initial.color_match ?? null) === JSON.stringify(current.color_match ?? null) &&
    JSON.stringify(initial.strength_overrides) === JSON.stringify(current.strength_overrides) &&
    adjustmentSignature(initial.adjustments) === adjustmentSignature(current.adjustments) &&
    JSON.stringify(initial.face_edits) === JSON.stringify(current.face_edits)
  ) {
    return false;
  }
  return true;
}

/**
 * Selects the curated Edit Pool strictly from photos flagged as "keep" in Library.
 * Unselected or rejected raw shots are never dumped into the Edit filmstrip by default.
 */
export function selectEditPoolImages<T extends { path: string }>(
  images: readonly T[],
  culling: CullingState,
): T[] {
  return images.filter((image) => getCulling(culling, image.path).flag === "keep");
}

/** Computes unified funnel counters for Library -> Edit Pool -> Delivery. */
export function resolveWorkflowCounts<T extends { path: string }>(
  images: readonly T[],
  culling: CullingState,
  histories: Record<string, ImageEditHistory>,
): WorkflowStageCounts {
  let kept = 0;
  let rejected = 0;
  let editedInPool = 0;
  let editedTotal = 0;

  for (const image of images) {
    const flag = getCulling(culling, image.path).flag;
    const edited = isPhotoEdited(histories, image.path);
    if (flag === "reject") {
      rejected += 1;
      continue;
    }
    if (edited) editedTotal += 1;
    if (flag === "keep") {
      kept += 1;
      if (edited) editedInPool += 1;
    }
  }

  return {
    total: images.length,
    kept,
    rejected,
    nonRejected: images.length - rejected,
    editedInPool,
    uneditedInPool: kept - editedInPool,
    editedTotal,
  };
}

/** Marks a list of paths as kept ("keep") in a single immutable update. */
export function batchFlagPhotos(
  state: CullingState,
  paths: Iterable<string>,
  flag: "keep" | "reject" | "none",
  now = new Date().toISOString(),
): CullingState {
  let next = state;
  for (const path of paths) {
    if (!path) continue;
    if (getCulling(next, path).flag === flag) continue;
    next = updateCulling(next, path, { flag }, now);
  }
  return next;
}

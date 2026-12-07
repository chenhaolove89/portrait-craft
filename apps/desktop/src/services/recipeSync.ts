import type { ColorAdjustments, RetouchStrengths, WorkbenchRecipe } from "../types/api";

export const SYNC_FIELDS = [
  ["exposure", "曝光"],
  ["tone", "对比度与影调"],
  ["color", "色温与色彩"],
  ["skin", "肤色"],
  ["portrait", "人像精修"],
  ["portraitDetails", "碎发、牙齿与眼神光"],
  ["subject", "主体调色"],
  ["background", "背景调色与虚化"],
  ["clothing", "衣物调色"],
  ["detail", "画质细节"],
] as const;

export type SyncField = typeof SYNC_FIELDS[number][0];

export interface RecipeSyncBatch {
  sourcePath: string;
  fields: SyncField[];
  entries: Array<{ path: string; beforeId: string; afterId: string }>;
}

const TONE_KEYS = [
  "contrast", "highlights", "shadows", "whites", "blacks", "black_point", "white_point", "gamma", "curve",
] as const satisfies readonly (keyof ColorAdjustments)[];
const COLOR_KEYS = [
  "temperature", "tint", "vibrance", "saturation", "hsl",
] as const satisfies readonly (keyof ColorAdjustments)[];
const SKIN_KEYS = ["warmth_shift", "shadow_lift", "skin_whitening", "skin_tone_unify", "body_skin_tone"] as const satisfies readonly (keyof RetouchStrengths)[];
const PORTRAIT_KEYS = [
  "blemish_removal", "shine_removal", "eye_bag_removal", "nasolabial_fold",
  "fine_wrinkle_removal", "smile_line_sculpt",
  "neutral_gray", "skin_smoothing", "preserve_texture", "under_eye_cleanup", "dodge_burn",
  "eye_white", "teeth_whitening", "lip_color", "eyebrow_detail", "body_skin_smoothing", "body_skin_evenness",
] as const satisfies readonly (keyof RetouchStrengths)[];

function equalValue(left: unknown, right: unknown): boolean {
  if (left === right) return true;
  if (typeof left !== "object" || typeof right !== "object" || left === null || right === null) return false;
  const entries = Object.entries(left);
  const other = right as Record<string, unknown>;
  return entries.length === Object.keys(other).length &&
    entries.every(([key, value]) => Object.hasOwn(other, key) && equalValue(value, other[key]));
}

function copyValues<T extends object>(
  target: T, source: T, keys: readonly (keyof T)[], expected?: T,
): T {
  let next = target;
  for (const key of keys) {
    if (equalValue(target[key], source[key]) || (expected && !equalValue(target[key], expected[key]))) continue;
    if (next === target) next = { ...target };
    next[key] = source[key];
  }
  return next;
}

/** Copy chosen portable fields. An expected recipe limits an undo to values still set by the sync. */
export function syncRecipeFields(
  target: WorkbenchRecipe, source: WorkbenchRecipe, fields: readonly SyncField[], expected?: WorkbenchRecipe,
): WorkbenchRecipe {
  const from = source.adjustments;
  const before = target.adjustments;
  const expectedAdjustments = expected?.adjustments;
  let color = before.color;
  let strength_overrides = target.strength_overrides;
  const patches: Partial<typeof before> = {};

  for (const field of fields) {
    switch (field) {
      case "exposure":
        color = copyValues(color, from.color, ["exposure"], expectedAdjustments?.color);
        break;
      case "tone":
        color = copyValues(color, from.color, TONE_KEYS, expectedAdjustments?.color);
        break;
      case "color":
        color = copyValues(color, from.color, COLOR_KEYS, expectedAdjustments?.color);
        break;
      case "skin":
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, SKIN_KEYS, expected?.strength_overrides);
        break;
      case "portrait":
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, PORTRAIT_KEYS, expected?.strength_overrides);
        break;
      case "portraitDetails": {
        const facial_details = { ...before.facial_details };
        for (const key of ["flyaway_removal", "teeth_whitening", "catchlight"] as const) {
          facial_details[key] = copyValues(facial_details[key], from.facial_details[key],
            ["enabled", "strength"], expectedAdjustments?.facial_details[key]);
        }
        patches.facial_details = facial_details;
        break;
      }
      case "subject":
      case "background":
      case "clothing":
        patches[field] = copyValues(before[field], from[field], Object.keys(from[field]) as (keyof ColorAdjustments)[],
          expectedAdjustments?.[field]);
        if (field === "background" && (!expectedAdjustments || before.background_blur === expectedAdjustments.background_blur)) {
          patches.background_blur = from.background_blur;
        }
        break;
      case "detail":
        patches.detail = copyValues(before.detail, from.detail, ["clarity", "sharpening", "noise_reduction", "grain"],
          expectedAdjustments?.detail);
        break;
    }
  }

  const adjustments = { ...before, ...patches, color };
  return strength_overrides === target.strength_overrides && equalValue(adjustments, before)
    ? target : { ...target, strength_overrides, adjustments };
}

export function parseRecipeSyncBatch(value: unknown): RecipeSyncBatch | null {
  if (!value || typeof value !== "object") return null;
  const batch = value as Partial<RecipeSyncBatch>;
  if (typeof batch.sourcePath !== "string" || !Array.isArray(batch.fields) ||
    !Array.isArray(batch.entries) || !batch.fields.length || !batch.entries.length) return null;
  if (!batch.fields.every((field) => SYNC_FIELDS.some(([key]) => field === key))) return null;
  if (!batch.entries.every((entry) => entry && typeof entry.path === "string" &&
    typeof entry.beforeId === "string" && typeof entry.afterId === "string")) return null;
  return { sourcePath: batch.sourcePath, fields: batch.fields, entries: batch.entries };
}

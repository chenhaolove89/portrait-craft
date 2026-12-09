import type {
  ColorAdjustments,
  FaceEdit,
  FaceRetouchOverrides,
  RetouchStrengths,
  SessionFaceIdentity,
  WorkbenchRecipe,
} from "../types/api";

const CHILD_SAFE_MAX_SKIN_SMOOTHING = 0.35;
const CHILD_SAFE_MAX_WRINKLE_SCULPT = 0.45;
const CHILD_SAFE_MAX_WHITENING = 0.25;
const CHILD_SAFE_STRENGTH_KEYS = [
  "allow_liquify",
  "allow_face_reshape",
  "allow_body_reshape",
  "smooth_face_contour",
  "skin_smoothing",
  "fine_wrinkle_removal",
  "smile_line_sculpt",
  "skin_whitening",
] as const satisfies readonly (keyof RetouchStrengths)[];
const CHILD_SAFE_FACE_OVERRIDE_KEYS = [
  "skin_smoothing",
  "fine_wrinkle_removal",
  "smile_line_sculpt",
  "skin_whitening",
] as const satisfies readonly (keyof FaceRetouchOverrides)[];
const DEFAULT_CHILD_SAFE_PRESETS = new Set([
  "natural_family",
  "natural_portrait",
  "child_safe",
  "backlit_warm",
]);

export interface SyncRecipeOptions {
  childSafePresets?: ReadonlySet<string>;
  matchFaceByIdentity?: boolean;
  sourceFaceIdentities?: readonly Pick<SessionFaceIdentity, "face_index" | "person_id">[];
  targetFaceIdentities?: readonly Pick<SessionFaceIdentity, "face_index" | "person_id">[];
}

export function remapFaceEditsByIdentity(
  sourceFaces: readonly Pick<SessionFaceIdentity, "face_index" | "person_id">[],
  sourceFaceEdits: readonly FaceEdit[],
  targetFaces: readonly Pick<SessionFaceIdentity, "face_index" | "person_id">[],
): FaceEdit[] {
  if (!sourceFaceEdits.length) return [];
  const sourceByIndex = new Map<number, string>();
  for (const face of sourceFaces) {
    sourceByIndex.set(face.face_index, face.person_id);
  }
  const targetByPerson = new Map<string, number>();
  for (const face of targetFaces) {
    targetByPerson.set(face.person_id, face.face_index);
  }
  const mapped = new Map<number, FaceEdit>();
  for (const edit of sourceFaceEdits) {
    const personId = sourceByIndex.get(edit.face_index);
    if (!personId) continue;
    const targetIndex = targetByPerson.get(personId);
    if (targetIndex === undefined) continue;
    mapped.set(targetIndex, {
      face_index: targetIndex,
      overrides: { ...edit.overrides },
    });
  }
  return [...mapped.values()].sort((left, right) => left.face_index - right.face_index);
}

function enforceChildSafeConstraints(
  presetName: string,
  strengthOverrides: RetouchStrengths,
  faceEdits: FaceEdit[],
  childSafePresets?: ReadonlySet<string>,
): { strengthOverrides: RetouchStrengths; faceEdits: FaceEdit[] } {
  const isChildSafe = childSafePresets
    ? childSafePresets.has(presetName)
    : DEFAULT_CHILD_SAFE_PRESETS.has(presetName);
  if (!isChildSafe) {
    return { strengthOverrides, faceEdits };
  }

  let nextStrengths = strengthOverrides;
  const clampedSmoothing = Math.min(strengthOverrides.skin_smoothing, CHILD_SAFE_MAX_SKIN_SMOOTHING);
  const clampedWrinkle = Math.min(strengthOverrides.fine_wrinkle_removal, CHILD_SAFE_MAX_WRINKLE_SCULPT);
  const clampedSmile = Math.min(strengthOverrides.smile_line_sculpt, CHILD_SAFE_MAX_WRINKLE_SCULPT);
  const clampedWhitening = Math.min(strengthOverrides.skin_whitening, CHILD_SAFE_MAX_WHITENING);
  if (
    strengthOverrides.allow_liquify ||
    strengthOverrides.allow_face_reshape ||
    strengthOverrides.allow_body_reshape ||
    (strengthOverrides.smooth_face_contour ?? 0) !== 0 ||
    clampedSmoothing !== strengthOverrides.skin_smoothing ||
    clampedWrinkle !== strengthOverrides.fine_wrinkle_removal ||
    clampedSmile !== strengthOverrides.smile_line_sculpt ||
    clampedWhitening !== strengthOverrides.skin_whitening
  ) {
    nextStrengths = {
      ...strengthOverrides,
      allow_liquify: false,
      allow_face_reshape: false,
      allow_body_reshape: false,
      smooth_face_contour: 0,
      skin_smoothing: clampedSmoothing,
      fine_wrinkle_removal: clampedWrinkle,
      smile_line_sculpt: clampedSmile,
      skin_whitening: clampedWhitening,
    };
  }

  let faceEditsChanged = false;
  const nextFaceEdits = faceEdits.map((edit) => {
    const o = edit.overrides;
    const nextOverrides: FaceRetouchOverrides = { ...o };
    let changed = false;
    if (o.skin_smoothing !== undefined && o.skin_smoothing > CHILD_SAFE_MAX_SKIN_SMOOTHING) {
      nextOverrides.skin_smoothing = CHILD_SAFE_MAX_SKIN_SMOOTHING;
      changed = true;
    }
    if (o.fine_wrinkle_removal !== undefined && o.fine_wrinkle_removal > CHILD_SAFE_MAX_WRINKLE_SCULPT) {
      nextOverrides.fine_wrinkle_removal = CHILD_SAFE_MAX_WRINKLE_SCULPT;
      changed = true;
    }
    if (o.smile_line_sculpt !== undefined && o.smile_line_sculpt > CHILD_SAFE_MAX_WRINKLE_SCULPT) {
      nextOverrides.smile_line_sculpt = CHILD_SAFE_MAX_WRINKLE_SCULPT;
      changed = true;
    }
    if (o.skin_whitening !== undefined && o.skin_whitening > CHILD_SAFE_MAX_WHITENING) {
      nextOverrides.skin_whitening = CHILD_SAFE_MAX_WHITENING;
      changed = true;
    }
    if (!changed) return edit;
    faceEditsChanged = true;
    return { ...edit, overrides: nextOverrides };
  });

  return {
    strengthOverrides: nextStrengths,
    faceEdits: faceEditsChanged ? nextFaceEdits : faceEdits,
  };
}

export const SYNC_FIELDS = [
  ["presetBase", "预设基底"],
  ["skinAndWhitening", "皮肤与美白"],
  ["wrinklesAndDetails", "祛纹与细节"],
  ["reshape", "五官美型"],
  ["colorAndRegions", "调色与分区"],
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

export const SYNC_CATEGORIES = [
  ["presetBase", "预设基底", "基础预设方案与安全档位"],
  ["skinAndWhitening", "皮肤与美白", "ITA 美白、肤色统一、中性灰、磨皮、祛瑕疵"],
  ["wrinklesAndDetails", "祛纹与细节", "眼袋、细纹、法令纹、祛油光、碎发与眼神光"],
  ["reshape", "五官美型", "成人脸部与身形微塑比例（受护童锁保护）"],
  ["colorAndRegions", "调色与分区", "曝光影调、主体/背景/衣物 HSL、LUT 与仿色"],
] as const;

export type SyncField = typeof SYNC_FIELDS[number][0];

export interface RecipeSyncBatch {
  sourcePath: string;
  fields: SyncField[];
  matchFaceByIdentity?: boolean;
  entries: Array<{ path: string; beforeId: string; afterId: string }>;
}

const TONE_KEYS = [
  "contrast", "highlights", "shadows", "whites", "blacks", "black_point", "white_point", "gamma",
  "curve", "curve_red", "curve_green", "curve_blue",
] as const satisfies readonly (keyof ColorAdjustments)[];
const COLOR_KEYS = [
  "temperature", "tint", "vibrance", "saturation", "hsl",
] as const satisfies readonly (keyof ColorAdjustments)[];
const ALL_COLOR_KEYS = ["exposure", ...TONE_KEYS, ...COLOR_KEYS] as const satisfies readonly (keyof ColorAdjustments)[];
const SKIN_KEYS = ["warmth_shift", "highlight_recovery", "shadow_lift", "skin_whitening", "skin_tone_unify", "body_skin_tone"] as const satisfies readonly (keyof RetouchStrengths)[];
const SKIN_WHITENING_GROUP_KEYS = [
  ...SKIN_KEYS, "neutral_gray", "blemish_removal", "skin_smoothing", "preserve_texture",
  "body_skin_smoothing", "body_skin_evenness",
] as const satisfies readonly (keyof RetouchStrengths)[];
const WRINKLE_DETAIL_GROUP_KEYS = [
  "shine_removal", "eyeglass_glare_removal", "eye_bag_removal", "nasolabial_fold",
  "fine_wrinkle_removal", "smile_line_sculpt", "double_chin_removal", "neck_wrinkle_removal",
  "under_eye_cleanup", "dodge_burn", "eye_white", "teeth_whitening", "lip_color", "eyebrow_detail",
  "hair_part_fill", "hair_shine",
  "lipstick", "lipstick_shade", "lipstick_finish", "blush", "blush_shade", "eyeshadow", "aegyo_sal", "contour",
  "underarm_cleanup", "clothing_dewrinkle", "auto_subject_adaptation",
] as const satisfies readonly (keyof RetouchStrengths)[];
const RESHAPE_GROUP_KEYS = [
  "allow_face_reshape", "eye_size", "nose_width", "mouth_width", "jaw_slim",
  "cheekbone_slim", "smooth_face_contour", "chin_length", "face_scale", "smile_lift",
  "hairline_height", "hair_volume", "eye_distance",
  "allow_body_reshape", "head_scale", "shoulder_width", "waist_slim", "arm_slim", "hip_width", "leg_slim", "leg_length",
] as const satisfies readonly (keyof RetouchStrengths)[];
const PORTRAIT_KEYS = [
  "blemish_removal", "shine_removal", "eyeglass_glare_removal", "eye_bag_removal", "nasolabial_fold",
  "fine_wrinkle_removal", "smile_line_sculpt", "double_chin_removal", "neck_wrinkle_removal",
  "neutral_gray", "skin_smoothing", "preserve_texture", "under_eye_cleanup", "dodge_burn",
  "eye_white", "teeth_whitening", "lip_color", "eyebrow_detail",
  "hair_part_fill", "hair_shine", "hair_volume",
  "lipstick", "lipstick_shade", "lipstick_finish", "blush", "blush_shade", "eyeshadow", "aegyo_sal", "contour",
  "body_skin_smoothing", "body_skin_evenness",
  "underarm_cleanup", "clothing_dewrinkle", "auto_subject_adaptation",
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
  target: WorkbenchRecipe,
  source: WorkbenchRecipe,
  fields: readonly SyncField[],
  expected?: WorkbenchRecipe,
  options?: SyncRecipeOptions,
): WorkbenchRecipe {
  const from = source.adjustments;
  const before = target.adjustments;
  const expectedAdjustments = expected?.adjustments;
  let presetName = target.preset;
  let colorMatch = target.color_match;
  let color = before.color;
  let strength_overrides = target.strength_overrides;
  const patches: Partial<typeof before> = {};

  for (const field of fields) {
    switch (field) {
      case "presetBase":
        if (!expected || target.preset === expected.preset) {
          presetName = source.preset;
        }
        break;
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
      case "skinAndWhitening":
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, SKIN_WHITENING_GROUP_KEYS, expected?.strength_overrides);
        break;
      case "portrait":
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, PORTRAIT_KEYS, expected?.strength_overrides);
        break;
      case "wrinklesAndDetails": {
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, WRINKLE_DETAIL_GROUP_KEYS, expected?.strength_overrides);
        const facial_details = { ...before.facial_details };
        for (const key of ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const) {
          facial_details[key] = copyValues(facial_details[key], from.facial_details[key],
            ["enabled", "strength"], expectedAdjustments?.facial_details[key]);
        }
        patches.facial_details = facial_details;
        break;
      }
      case "reshape":
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, RESHAPE_GROUP_KEYS, expected?.strength_overrides);
        break;
      case "portraitDetails": {
        const facial_details = { ...before.facial_details };
        for (const key of ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const) {
          facial_details[key] = copyValues(facial_details[key], from.facial_details[key],
            ["enabled", "strength"], expectedAdjustments?.facial_details[key]);
        }
        patches.facial_details = facial_details;
        break;
      }
      case "subject":
      case "background":
      case "clothing":
        patches[field] = copyValues(before[field], from[field], ALL_COLOR_KEYS, expectedAdjustments?.[field]);
        if (field === "background" && (!expectedAdjustments || before.background_blur === expectedAdjustments.background_blur)) {
          patches.background_blur = from.background_blur;
          patches.background_blur_mode = from.background_blur_mode;
          patches.depth_focal_plane = from.depth_focal_plane;
          patches.depth_auto_focus = from.depth_auto_focus;
          patches.depth_aperture = from.depth_aperture;
        }
        if (field === "background" && (!expectedAdjustments || equalValue(before.backdrop, expectedAdjustments.backdrop))) {
          if (from.backdrop) patches.backdrop = structuredClone(from.backdrop);
        }
        break;
      case "detail":
        patches.detail = copyValues(before.detail, from.detail, ["clarity", "sharpening", "noise_reduction", "grain"],
          expectedAdjustments?.detail);
        break;
      case "colorAndRegions":
        color = copyValues(color, from.color, ALL_COLOR_KEYS, expectedAdjustments?.color);
        for (const scope of ["subject", "background", "clothing"] as const) {
          patches[scope] = copyValues(before[scope], from[scope], ALL_COLOR_KEYS, expectedAdjustments?.[scope]);
        }
        if (!expectedAdjustments || before.background_blur === expectedAdjustments.background_blur) {
          patches.background_blur = from.background_blur;
          patches.background_blur_mode = from.background_blur_mode;
          patches.depth_focal_plane = from.depth_focal_plane;
          patches.depth_auto_focus = from.depth_auto_focus;
          patches.depth_aperture = from.depth_aperture;
        }
        if (!expectedAdjustments || equalValue(before.lut, expectedAdjustments.lut)) {
          patches.lut = from.lut ? { ...from.lut } : null;
        }
        patches.detail = copyValues(before.detail, from.detail, ["clarity", "sharpening", "noise_reduction", "grain"],
          expectedAdjustments?.detail);
        for (const extraKey of ["dehaze", "vignette_amount", "vignette_midpoint", "vignette_feather"] as const) {
          if (!expectedAdjustments || before[extraKey] === expectedAdjustments[extraKey]) {
            if (from[extraKey] !== undefined) patches[extraKey] = from[extraKey];
          }
        }
        if (!expectedAdjustments || equalValue(before.color_grading, expectedAdjustments.color_grading)) {
          if (from.color_grading) patches.color_grading = structuredClone(from.color_grading);
        }
        if (!expectedAdjustments || equalValue(before.camera_calibration, expectedAdjustments.camera_calibration)) {
          if (from.camera_calibration) patches.camera_calibration = structuredClone(from.camera_calibration);
        }
        if (!expectedAdjustments || equalValue(before.defringe, expectedAdjustments.defringe)) {
          if (from.defringe) patches.defringe = structuredClone(from.defringe);
        }
        if (!expectedAdjustments || equalValue(before.relight, expectedAdjustments.relight)) {
          if (from.relight) patches.relight = structuredClone(from.relight);
        }
        if (!expectedAdjustments || equalValue(before.restore, expectedAdjustments.restore)) {
          if (from.restore) patches.restore = structuredClone(from.restore);
        }
        if (!expectedAdjustments || equalValue(before.backdrop, expectedAdjustments.backdrop)) {
          if (from.backdrop) patches.backdrop = structuredClone(from.backdrop);
        }
        if (
          from.framing?.lens_distortion !== undefined &&
          (!expectedAdjustments || before.framing?.lens_distortion === expectedAdjustments.framing?.lens_distortion)
        ) {
          patches.framing = { ...before.framing, lens_distortion: from.framing.lens_distortion };
        }
        if (!expected || equalValue(target.color_match, expected.color_match)) {
          colorMatch = source.color_match ? { ...source.color_match } : null;
        }
        break;
    }
  }

  let rawFaceEdits = target.face_edits;
  if (
    !expected &&
    options?.matchFaceByIdentity &&
    source.face_edits.length > 0 &&
    options.sourceFaceIdentities &&
    options.targetFaceIdentities
  ) {
    const remapped = remapFaceEditsByIdentity(
      options.sourceFaceIdentities,
      source.face_edits,
      options.targetFaceIdentities,
    );
    if (remapped.length > 0) {
      const merged = new Map<number, FaceEdit>();
      for (const existing of target.face_edits) {
        merged.set(existing.face_index, existing);
      }
      for (const item of remapped) {
        merged.set(item.face_index, item);
      }
      rawFaceEdits = [...merged.values()].sort((left, right) => left.face_index - right.face_index);
    }
  } else if (expected && options?.matchFaceByIdentity && equalValue(target.face_edits, expected.face_edits)) {
    rawFaceEdits = source.face_edits;
  }

  const reconciled = enforceChildSafeConstraints(
    presetName, strength_overrides, rawFaceEdits, options?.childSafePresets,
  );
  strength_overrides = reconciled.strengthOverrides;
  const face_edits = reconciled.faceEdits;

  const adjustments = { ...before, ...patches, color };
  return (
    presetName === target.preset &&
    equalValue(colorMatch, target.color_match) &&
    equalValue(strength_overrides, target.strength_overrides) &&
    equalValue(face_edits, target.face_edits) &&
    equalValue(adjustments, before)
  )
    ? target
    : { ...target, preset: presetName, color_match: colorMatch, strength_overrides, face_edits, adjustments };
}

/**
 * Selectively revert synced fields and any collateral child-safe reconciliation adjustments,
 * preserving subsequent manual edits made by the user after the batch sync.
 */
export function undoSelectiveRecipeSync(
  active: WorkbenchRecipe,
  before: WorkbenchRecipe,
  fields: readonly SyncField[],
  applied: WorkbenchRecipe,
  options?: SyncRecipeOptions,
): WorkbenchRecipe {
  let restored = syncRecipeFields(active, before, fields, applied, options);

  let nextStrengths = restored.strength_overrides;
  for (const key of CHILD_SAFE_STRENGTH_KEYS) {
    if (
      !equalValue(before.strength_overrides[key], applied.strength_overrides[key]) &&
      equalValue(active.strength_overrides[key], applied.strength_overrides[key]) &&
      !equalValue(nextStrengths[key], before.strength_overrides[key])
    ) {
      if (nextStrengths === restored.strength_overrides) nextStrengths = { ...nextStrengths };
      nextStrengths = { ...nextStrengths, [key]: before.strength_overrides[key] };
    }
  }

  let nextFaceEdits = restored.face_edits;
  for (const beforeEdit of before.face_edits) {
    const appliedEdit = applied.face_edits.find((item) => item.face_index === beforeEdit.face_index);
    const activeEdit = active.face_edits.find((item) => item.face_index === beforeEdit.face_index);
    if (!appliedEdit || !activeEdit) continue;

    const restoredIndex = nextFaceEdits.findIndex((item) => item.face_index === beforeEdit.face_index);
    if (restoredIndex < 0) continue;

    let updatedOverrides = nextFaceEdits[restoredIndex].overrides;
    let faceChanged = false;
    for (const key of CHILD_SAFE_FACE_OVERRIDE_KEYS) {
      if (
        !equalValue(beforeEdit.overrides[key], appliedEdit.overrides[key]) &&
        equalValue(activeEdit.overrides[key], appliedEdit.overrides[key]) &&
        !equalValue(updatedOverrides[key], beforeEdit.overrides[key])
      ) {
        if (!faceChanged) updatedOverrides = { ...updatedOverrides };
        if (beforeEdit.overrides[key] === undefined) {
          delete updatedOverrides[key];
        } else {
          updatedOverrides[key] = beforeEdit.overrides[key];
        }
        faceChanged = true;
      }
    }
    if (faceChanged) {
      if (nextFaceEdits === restored.face_edits) nextFaceEdits = [...nextFaceEdits];
      nextFaceEdits[restoredIndex] = { ...nextFaceEdits[restoredIndex], overrides: updatedOverrides };
    }
  }

  const reconciled = enforceChildSafeConstraints(
    restored.preset,
    nextStrengths,
    nextFaceEdits,
    options?.childSafePresets,
  );
  nextStrengths = reconciled.strengthOverrides;
  nextFaceEdits = reconciled.faceEdits;

  if (
    equalValue(nextStrengths, restored.strength_overrides) &&
    equalValue(nextFaceEdits, restored.face_edits)
  ) {
    return restored;
  }
  restored = { ...restored, strength_overrides: nextStrengths, face_edits: nextFaceEdits };
  return (
    restored.preset === active.preset &&
    equalValue(restored.color_match, active.color_match) &&
    equalValue(restored.strength_overrides, active.strength_overrides) &&
    equalValue(restored.face_edits, active.face_edits) &&
    equalValue(restored.adjustments, active.adjustments)
  )
    ? active
    : restored;
}

export function parseRecipeSyncBatch(value: unknown): RecipeSyncBatch | null {
  if (!value || typeof value !== "object") return null;
  const batch = value as Partial<RecipeSyncBatch>;
  if (typeof batch.sourcePath !== "string" || !Array.isArray(batch.fields) ||
    !Array.isArray(batch.entries) || !batch.fields.length || !batch.entries.length) return null;
  if (!batch.fields.every((field) => SYNC_FIELDS.some(([key]) => field === key))) return null;
  if (!batch.entries.every((entry) => entry && typeof entry.path === "string" &&
    typeof entry.beforeId === "string" && typeof entry.afterId === "string")) return null;
  return {
    sourcePath: batch.sourcePath,
    fields: batch.fields,
    ...(batch.matchFaceByIdentity ? { matchFaceByIdentity: true } : {}),
    entries: batch.entries,
  };
}

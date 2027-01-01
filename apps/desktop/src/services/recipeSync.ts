import {
  CHILD_SAFE_CAPPED_FIELDS,
  CHILD_SAFE_LOCKED_FIELDS,
  CHILD_SAFE_MAX_BY_FIELD,
  CHILD_SAFE_MAX_OUTER_FLYAWAY,
  PORTRAIT_KEYS,
  RESHAPE_GROUP_KEYS,
  SKIN_KEYS,
  SKIN_WHITENING_GROUP_KEYS,
  WRINKLE_DETAIL_GROUP_KEYS,
} from "./parameterRegistry";
import { uniqueFaces } from "./sessionFaces";
import type {
  ColorAdjustments,
  FaceEdit,
  FaceRetouchOverrides,
  RetouchStrengths,
  SessionFaceIdentity,
  WorkbenchRecipe,
} from "../types/api";

const CHILD_SAFE_STRENGTH_KEYS = [
  "allow_liquify",
  "allow_face_reshape",
  "allow_body_reshape",
  ...CHILD_SAFE_LOCKED_FIELDS,
  ...CHILD_SAFE_CAPPED_FIELDS,
] as const satisfies readonly (keyof RetouchStrengths)[];
const CHILD_SAFE_FACE_OVERRIDE_KEYS = [
  ...CHILD_SAFE_LOCKED_FIELDS,
  ...CHILD_SAFE_CAPPED_FIELDS,
] as const satisfies readonly (keyof FaceRetouchOverrides)[];
const DEFAULT_CHILD_SAFE_PRESETS = new Set(["child_safe"]);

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
  for (const face of uniqueFaces(sourceFaces)) {
    sourceByIndex.set(face.face_index, face.person_id);
  }
  const targetByPerson = new Map<string, number>();
  for (const face of uniqueFaces(targetFaces)) {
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
): { strengthOverrides: RetouchStrengths; faceEdits: FaceEdit[]; isChildSafe: boolean } {
  const isChildSafe = childSafePresets
    ? childSafePresets.has(presetName)
    : DEFAULT_CHILD_SAFE_PRESETS.has(presetName);
  if (!isChildSafe) {
    return { strengthOverrides, faceEdits, isChildSafe: false };
  }

  let nextStrengths = strengthOverrides;
  const hasNonZeroLocked = CHILD_SAFE_LOCKED_FIELDS.some(
    (field) => (strengthOverrides[field] ?? 0) !== 0,
  );
  const hasUncappedField = CHILD_SAFE_CAPPED_FIELDS.some((field) => {
    const cap = CHILD_SAFE_MAX_BY_FIELD[field];
    return cap !== undefined && (strengthOverrides[field] ?? 0) > cap;
  });
  if (
    strengthOverrides.allow_liquify ||
    strengthOverrides.allow_face_reshape ||
    strengthOverrides.allow_body_reshape ||
    hasNonZeroLocked ||
    hasUncappedField
  ) {
    nextStrengths = {
      ...strengthOverrides,
      allow_liquify: false,
      allow_face_reshape: false,
      allow_body_reshape: false,
    };
    const nextRec = nextStrengths as unknown as Record<string, unknown>;
    for (const field of CHILD_SAFE_LOCKED_FIELDS) {
      nextRec[field] = 0;
    }
    for (const field of CHILD_SAFE_CAPPED_FIELDS) {
      const cap = CHILD_SAFE_MAX_BY_FIELD[field];
      const cur = nextRec[field];
      if (cap !== undefined && typeof cur === "number" && cur > cap) {
        nextRec[field] = cap;
      }
    }
  }

  let faceEditsChanged = false;
  const nextFaceEdits = faceEdits.map((edit) => {
    const o = edit.overrides;
    const nextOverrides: FaceRetouchOverrides = { ...o };
    const nextRec = nextOverrides as unknown as Record<string, unknown>;
    let changed = false;
    for (const field of CHILD_SAFE_CAPPED_FIELDS) {
      const cap = CHILD_SAFE_MAX_BY_FIELD[field];
      const value = (o as unknown as Record<string, unknown>)[field];
      if (cap !== undefined && typeof value === "number" && value > cap) {
        nextRec[field] = cap;
        changed = true;
      }
    }
    for (const field of CHILD_SAFE_LOCKED_FIELDS) {
      const value = (o as unknown as Record<string, unknown>)[field];
      if (value !== undefined && value !== 0) {
        nextRec[field] = 0;
        changed = true;
      }
    }
    if (!changed) return edit;
    faceEditsChanged = true;
    return { ...edit, overrides: nextOverrides };
  });

  return {
    strengthOverrides: nextStrengths,
    faceEdits: faceEditsChanged ? nextFaceEdits : faceEdits,
    isChildSafe: true,
  };
}

export { CHILD_SAFE_MAX_OUTER_FLYAWAY };

export const SYNC_FIELDS = [
  ["presetBase", "recipeSync.presetBase"],
  ["skinAndWhitening", "presetStack.skinAndBrightening"],
  ["wrinklesAndDetails", "recipeSync.linesAndDetails"],
  ["reshape", "recipeSync.faceShape"],
  ["colorAndRegions", "recipeSync.colorAndRegions"],
  ["exposure", "recipeSync.exposure"],
  ["tone", "recipeSync.contrastAndTone"],
  ["color", "recipeSync.temperatureAndColor"],
  ["skin", "recipeSync.skinTone"],
  ["portrait", "recipeSync.portraitRetouch"],
  ["portraitDetails", "recipeSync.flyawaysTeethAndCatchlights"],
  ["subject", "recipeSync.subjectColor"],
  ["background", "recipeSync.backgroundColorAndBlur"],
  ["clothing", "recipeSync.clothingColor"],
  ["detail", "recipeSync.imageDetail"],
] as const;

export const SYNC_CATEGORIES = [
  ["presetBase", "recipeSync.presetBase", "recipeSync.basePresetAndSafetyLevel"],
  ["skinAndWhitening", "presetStack.skinAndBrightening", "recipeSync.itaBrighteningEvenSkinToneDodge"],
  ["wrinklesAndDetails", "recipeSync.linesAndDetails", "recipeSync.eyeBagsFineLinesSmileLines"],
  ["reshape", "recipeSync.faceShape", "recipeSync.subtleFaceAndBodyAdjustmentsFor"],
  ["colorAndRegions", "recipeSync.colorAndRegions", "recipeSync.exposureToneSubjectBackgroundAndClothing"],
] as const;

export type SyncField = typeof SYNC_FIELDS[number][0];

const FACE_SYNC_KEYS: Partial<Record<SyncField, readonly string[]>> = {
  skin: SKIN_KEYS,
  skinAndWhitening: SKIN_WHITENING_GROUP_KEYS,
  wrinklesAndDetails: WRINKLE_DETAIL_GROUP_KEYS,
  reshape: RESHAPE_GROUP_KEYS,
  portraitDetails: ["teeth_whitening"],
};

/** With no categories selected, the identity checkbox explicitly requests per-person edits alone. */
export function selectFaceEditsForSync(edits: readonly FaceEdit[], fields: readonly SyncField[]): FaceEdit[] {
  const all = fields.length === 0 || fields.includes("portrait");
  const keys = new Set(fields.flatMap((field) => FACE_SYNC_KEYS[field] ?? []));
  if (!all && !keys.size) return [];
  const selected: FaceEdit[] = [];
  for (const { face_index, overrides } of edits) {
    const entries = Object.entries(overrides).filter(([key, value]) =>
      value != null && (all || keys.has(key)));
    if (entries.length) selected.push({ face_index, overrides: Object.fromEntries(entries) });
  }
  return selected;
}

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

function equalValue(left: unknown, right: unknown): boolean {
  if (left === right) return true;
  if (typeof left !== "object" || typeof right !== "object" || left === null || right === null) return false;
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left) && Array.isArray(right) &&
      left.length === right.length &&
      left.every((item, idx) => equalValue(item, right[idx]));
  }
  const leftEntries = Object.entries(left).filter(([, value]) => value !== undefined);
  const other = right as Record<string, unknown>;
  const rightCount = Object.values(other).filter((value) => value !== undefined).length;
  return leftEntries.length === rightCount &&
    leftEntries.every(([key, value]) => equalValue(value, other[key]));
}

function canonicalOptionalBlockValue(key: string, value: unknown): unknown {
  if (key === "relight" && value && typeof value === "object" && !Array.isArray(value)) {
    const rec = value as Record<string, unknown>;
    if (rec.preset !== "custom" && (rec.key_light == null || rec.rim_light == null)) {
      const cleaned: Record<string, unknown> = { ...rec };
      if (cleaned.key_light == null) delete cleaned.key_light;
      if (cleaned.rim_light == null) delete cleaned.rim_light;
      return cleaned;
    }
  }
  return value;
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
  const deletions = new Set<keyof typeof before>();
  const syncOptionalBlock = <K extends "color_grading" | "camera_calibration" | "defringe" | "relight" | "restore" | "backdrop">(key: K) => {
    if (
      !expectedAdjustments ||
      equalValue(
        canonicalOptionalBlockValue(key, before[key]),
        canonicalOptionalBlockValue(key, expectedAdjustments[key]),
      )
    ) {
      if (from[key] !== undefined) {
        patches[key] = structuredClone(from[key]);
      } else if (key in before) {
        deletions.add(key);
      }
    }
  };
  const syncDepthFields = () => {
    const depthKeys = [
      "background_blur",
      "background_blur_mode",
      "depth_focal_plane",
      "depth_auto_focus",
      "depth_aperture",
    ] as const;
    for (const key of depthKeys) {
      if (!expectedAdjustments || before[key] === expectedAdjustments[key]) {
        if (from[key] !== undefined) {
          (patches as Record<string, unknown>)[key] = from[key];
        } else if (key in before) {
          deletions.add(key);
        }
      }
    }
  };

  const syncAiSkin = () => {
    if (!expectedAdjustments || equalValue(before.ai_skin ?? undefined, expectedAdjustments.ai_skin ?? undefined)) {
      if (from.ai_skin !== undefined && from.ai_skin !== null) {
        patches.ai_skin = structuredClone(from.ai_skin);
      } else if ("ai_skin" in before) {
        deletions.add("ai_skin");
      }
    }
  };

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
        syncAiSkin();
        break;
      case "skinAndWhitening":
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, SKIN_WHITENING_GROUP_KEYS, expected?.strength_overrides);
        syncAiSkin();
        break;
      case "portrait":
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, PORTRAIT_KEYS, expected?.strength_overrides);
        syncAiSkin();
        break;
      case "wrinklesAndDetails": {
        strength_overrides = copyValues(strength_overrides, source.strength_overrides, WRINKLE_DETAIL_GROUP_KEYS, expected?.strength_overrides);
        const facial_details = { ...before.facial_details };
        for (const key of ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const) {
          facial_details[key] = copyValues(facial_details[key], from.facial_details[key],
            ["enabled", "strength"], expectedAdjustments?.facial_details[key]);
        }
        if (
          !expectedAdjustments ||
          before.facial_details.catchlight_style === expectedAdjustments.facial_details.catchlight_style
        ) {
          if (from.facial_details.catchlight_style !== undefined) {
            facial_details.catchlight_style = from.facial_details.catchlight_style;
          } else {
            delete facial_details.catchlight_style;
          }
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
        if (
          !expectedAdjustments ||
          before.facial_details.catchlight_style === expectedAdjustments.facial_details.catchlight_style
        ) {
          if (from.facial_details.catchlight_style !== undefined) {
            facial_details.catchlight_style = from.facial_details.catchlight_style;
          } else {
            delete facial_details.catchlight_style;
          }
        }
        patches.facial_details = facial_details;
        break;
      }
      case "subject":
      case "background":
      case "clothing":
        patches[field] = copyValues(before[field], from[field], ALL_COLOR_KEYS, expectedAdjustments?.[field]);
        if (field === "background") {
          syncDepthFields();
          syncOptionalBlock("backdrop");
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
        syncDepthFields();
        if (!expectedAdjustments || equalValue(before.lut, expectedAdjustments.lut)) {
          patches.lut = from.lut ? { ...from.lut } : null;
        }
        patches.detail = copyValues(before.detail, from.detail, ["clarity", "sharpening", "noise_reduction", "grain"],
          expectedAdjustments?.detail);
        for (const extraKey of ["dehaze", "vignette_amount", "vignette_midpoint", "vignette_feather"] as const) {
          if (!expectedAdjustments || before[extraKey] === expectedAdjustments[extraKey]) {
            if (from[extraKey] !== undefined) {
              patches[extraKey] = from[extraKey];
            } else if (extraKey in before) {
              deletions.add(extraKey);
            }
          }
        }
        syncOptionalBlock("color_grading");
        syncOptionalBlock("camera_calibration");
        syncOptionalBlock("defringe");
        syncOptionalBlock("relight");
        syncOptionalBlock("restore");
        syncOptionalBlock("backdrop");
        if (!expectedAdjustments || before.framing?.lens_distortion === expectedAdjustments.framing?.lens_distortion) {
          if (from.framing?.lens_distortion !== undefined) {
            patches.framing = { ...before.framing, lens_distortion: from.framing.lens_distortion };
          } else if (before.framing && "lens_distortion" in before.framing) {
            const { lens_distortion: _removedLensDistortion, ...restFraming } = before.framing;
            patches.framing = restFraming;
          }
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
      selectFaceEditsForSync(source.face_edits, fields),
      options.targetFaceIdentities,
    );
    if (remapped.length > 0) {
      const merged = new Map<number, FaceEdit>();
      for (const existing of target.face_edits) {
        merged.set(existing.face_index, existing);
      }
      for (const item of remapped) {
        const previous = merged.get(item.face_index);
        merged.set(item.face_index, {
          face_index: item.face_index,
          overrides: { ...previous?.overrides, ...item.overrides },
        });
      }
      rawFaceEdits = [...merged.values()].sort((left, right) => left.face_index - right.face_index);
    }
  } else if (expected && options?.matchFaceByIdentity) {
    const faceIndices = new Set<number>();
    for (const item of target.face_edits) faceIndices.add(item.face_index);
    for (const item of expected.face_edits) faceIndices.add(item.face_index);
    for (const item of source.face_edits) faceIndices.add(item.face_index);

    const targetByFace = new Map(target.face_edits.map((item) => [item.face_index, item.overrides]));
    const expectedByFace = new Map(expected.face_edits.map((item) => [item.face_index, item.overrides]));
    const sourceByFace = new Map(source.face_edits.map((item) => [item.face_index, item.overrides]));

    const nextFaceEdits: FaceEdit[] = [];
    for (const faceIndex of [...faceIndices].sort((a, b) => a - b)) {
      const tOv = targetByFace.get(faceIndex) ?? {};
      const eOv = expectedByFace.get(faceIndex) ?? {};
      const sOv = sourceByFace.get(faceIndex) ?? {};
      const keys = new Set([
        ...Object.keys(tOv),
        ...Object.keys(eOv),
        ...Object.keys(sOv),
      ]) as Set<keyof FaceRetouchOverrides>;
      const merged: FaceRetouchOverrides = { ...tOv };
      for (const key of keys) {
        if (!equalValue(sOv[key], eOv[key]) && equalValue(tOv[key], eOv[key])) {
          if (sOv[key] === undefined) {
            delete merged[key];
          } else {
            (merged as Record<string, unknown>)[key] = sOv[key];
          }
        }
      }
      if (Object.keys(merged).length > 0) {
        nextFaceEdits.push({ face_index: faceIndex, overrides: merged });
      }
    }
    rawFaceEdits = nextFaceEdits;
  }

  const reconciled = enforceChildSafeConstraints(
    presetName, strength_overrides, rawFaceEdits, options?.childSafePresets,
  );
  strength_overrides = reconciled.strengthOverrides;
  const face_edits = reconciled.faceEdits;

  const adjustments = { ...before, ...patches, color };
  for (const key of deletions) {
    delete (adjustments as Record<string, unknown>)[key];
  }
  if (reconciled.isChildSafe) {
    if (
      adjustments.facial_details?.outer_flyaway_removal &&
      adjustments.facial_details.outer_flyaway_removal.strength > CHILD_SAFE_MAX_OUTER_FLYAWAY
    ) {
      adjustments.facial_details = {
        ...adjustments.facial_details,
        outer_flyaway_removal: {
          ...adjustments.facial_details.outer_flyaway_removal,
          strength: CHILD_SAFE_MAX_OUTER_FLYAWAY,
        },
      };
    }
    if (adjustments.ai_skin !== undefined) {
      delete adjustments.ai_skin;
    }
  }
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

  let nextAdjustments = restored.adjustments;
  const beforeOuter = before.adjustments.facial_details?.outer_flyaway_removal?.strength;
  const appliedOuter = applied.adjustments.facial_details?.outer_flyaway_removal?.strength;
  const activeOuter = active.adjustments.facial_details?.outer_flyaway_removal?.strength;
  const restoredOuter = nextAdjustments.facial_details?.outer_flyaway_removal?.strength;
  if (
    beforeOuter !== undefined &&
    beforeOuter !== appliedOuter &&
    activeOuter === appliedOuter &&
    restoredOuter !== beforeOuter
  ) {
    nextAdjustments = {
      ...nextAdjustments,
      facial_details: {
        ...nextAdjustments.facial_details,
        outer_flyaway_removal: {
          ...nextAdjustments.facial_details.outer_flyaway_removal,
          strength: beforeOuter,
        },
      },
    };
  }
  const beforeAiSkin = before.adjustments.ai_skin;
  const appliedAiSkin = applied.adjustments.ai_skin;
  const activeAiSkin = active.adjustments.ai_skin;
  const restoredAiSkin = nextAdjustments.ai_skin;
  if (
    beforeAiSkin !== undefined &&
    beforeAiSkin !== null &&
    !equalValue(beforeAiSkin, appliedAiSkin) &&
    equalValue(activeAiSkin, appliedAiSkin) &&
    !equalValue(restoredAiSkin, beforeAiSkin)
  ) {
    nextAdjustments = {
      ...nextAdjustments,
      ai_skin: structuredClone(beforeAiSkin),
    };
  }

  const reconciled = enforceChildSafeConstraints(
    restored.preset,
    nextStrengths,
    nextFaceEdits,
    options?.childSafePresets,
  );
  nextStrengths = reconciled.strengthOverrides;
  nextFaceEdits = reconciled.faceEdits;
  if (reconciled.isChildSafe) {
    if (
      nextAdjustments.facial_details?.outer_flyaway_removal &&
      nextAdjustments.facial_details.outer_flyaway_removal.strength > CHILD_SAFE_MAX_OUTER_FLYAWAY
    ) {
      nextAdjustments = {
        ...nextAdjustments,
        facial_details: {
          ...nextAdjustments.facial_details,
          outer_flyaway_removal: {
            ...nextAdjustments.facial_details.outer_flyaway_removal,
            strength: CHILD_SAFE_MAX_OUTER_FLYAWAY,
          },
        },
      };
    }
    if (nextAdjustments.ai_skin !== undefined) {
      nextAdjustments = { ...nextAdjustments };
      delete nextAdjustments.ai_skin;
    }
  }

  if (
    equalValue(nextStrengths, restored.strength_overrides) &&
    equalValue(nextFaceEdits, restored.face_edits) &&
    equalValue(nextAdjustments, restored.adjustments)
  ) {
    return restored;
  }
  restored = {
    ...restored,
    strength_overrides: nextStrengths,
    face_edits: nextFaceEdits,
    adjustments: nextAdjustments,
  };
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
  if (
    typeof batch.sourcePath !== "string" ||
    !Array.isArray(batch.fields) ||
    !Array.isArray(batch.entries) ||
    (!batch.fields.length && !batch.matchFaceByIdentity) ||
    !batch.entries.length
  ) {
    return null;
  }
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

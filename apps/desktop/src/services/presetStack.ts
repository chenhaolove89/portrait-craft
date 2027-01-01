import { historyMessage, type HistoryMessage } from "../i18n/history";
import { presetDefaults } from "../i18n/protocol";
import { tr } from "../i18n";
import { presetText } from "./presetText";
/**
 * White-box composable Preset v2 slot engine (Phase 1).
 *
 * Enforces:
 * 1. Strict orthogonality between `portrait` and `scene` slots (zero cross-domain overwrite).
 * 2. White-box apply-to-sliders: applying a preset writes real values into `WorkbenchRecipe`.
 * 3. Non-destructive coexistence of slot strength (0%–150%) and user manual tweaks:
 *    V_k = clamp(N_k + (B_k - N_k) * s + delta_k, min_k, max_k)
 * 4. Child-safe invariants whenever a child-safe portrait preset is active.
 */

import {
  BODY_GEOMETRY_FIELDS,
  CHILD_SAFE_LOCKED_FIELDS,
  CHILD_SAFE_LOCKED_FIELD_SET,
  CHILD_SAFE_MAX_BY_FIELD,
  CHILD_SAFE_MAX_OUTER_FLYAWAY,
  FACE_GEOMETRY_FIELDS,
  hasAnyEffectiveFaceEdits,
  isRelightEffective,
  normalizeRetouchStrengths,
} from "./parameterRegistry";
import {
  defaultBackdropSettings,
  defaultCameraCalibration,
  defaultColorGrading,
  defaultDefringe,
  defaultRelightSettings,
  defaultRestoreSettings,
  effectiveColorMatchStrength,
  neutralFacialDetails,
  normalizeRecipe,
} from "./recipes";
import type {
  ActivePresetSlot,
  CatchlightStyle,
  ColorAdjustments,
  EditSettings,
  FacialDetailSettings,
  Hue,
  HueBand,
  PresetKind,
  PresetPayload,
  PresetScope,
  PresetStackState,
  PresetV2,
  RelightSettings,
  RetouchStrengths,
  ToneCurve,
  VirtualLightSource,
  WorkbenchRecipe,
} from "../types/api";

export interface PresetScopeDescriptor {
  scope: PresetScope;
  slot: "portrait" | "scene";
  label: string;
  hint: string;
}

export const PORTRAIT_SCOPES: readonly PresetScope[] = [
  "portrait.skin",
  "portrait.wrinkle_detail",
  "portrait.makeup",
  "portrait.face_reshape",
  "portrait.body_reshape",
  "portrait.clothing",
];

export const SCENE_SCOPES: readonly PresetScope[] = [
  "scene.tone_color",
  "scene.hsl_grading",
  "scene.regions",
  "scene.lighting_backdrop",
  "scene.lut",
  "scene.detail_effects",
];

export const PRESET_SCOPE_META: readonly PresetScopeDescriptor[] = [
  { scope: "portrait.skin", slot: "portrait", get label() { return tr("presetStack.skinAndBrightening"); }, get hint() { return tr("presetStack.dodgeAndBurnSmoothingBrighteningTone"); } },
  { scope: "portrait.wrinkle_detail", slot: "portrait", get label() { return tr("presetStack.linesAndFacialDetails"); }, get hint() { return tr("presetStack.eyeBagsSmileLinesShineNeck"); } },
  { scope: "portrait.makeup", slot: "portrait", get label() { return tr("presetStack.makeup"); }, get hint() { return tr("presetStack.lipstickBlushEyeshadowLowerLidsContour"); } },
  { scope: "portrait.face_reshape", slot: "portrait", get label() { return tr("presetStack.faceAndFeatures"); }, get hint() { return tr("presetStack.16ControlsForTheJawlineFace"); } },
  { scope: "portrait.body_reshape", slot: "portrait", get label() { return tr("presetStack.postureAndBody"); }, get hint() { return tr("presetStack.12ControlsForHeadSizeNeck"); } },
  { scope: "portrait.clothing", slot: "portrait", get label() { return tr("presetStack.clothing"); }, get hint() { return tr("presetStack.smoothWrinklesAndRemoveLint"); } },
  { scope: "scene.tone_color", slot: "scene", get label() { return tr("presetStack.exposureAndCurves"); }, get hint() { return tr("presetStack.exposureContrastHighlightsShadowsWhiteBalance"); } },
  { scope: "scene.hsl_grading", slot: "scene", get label() { return tr("presetStack.hslWheelsAndCalibration"); }, get hint() { return tr("presetStack.8ColorHslThreeWayGrading"); } },
  { scope: "scene.regions", slot: "scene", get label() { return tr("presetStack.colorByRegion"); }, get hint() { return tr("presetStack.separateColorAndHslAdjustmentsFor"); } },
  { scope: "scene.lighting_backdrop", slot: "scene", get label() { return tr("presetStack.relightingAndBackground"); }, get hint() { return tr("presetStack.virtualLightingBackdropCleanupOrReplacement"); } },
  { scope: "scene.lut", slot: "scene", get label() { return tr("presetStack.3dLutFilter"); }, get hint() { return tr("presetStack.linkA3dCubeLutAnd"); } },
  { scope: "scene.detail_effects", slot: "scene", get label() { return tr("presetStack.qualityVignetteAndGrain"); }, get hint() { return tr("presetStack.claritySharpeningDenoiseFilmGrainDehaze"); } },
];

const HUES: readonly Hue[] = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"];
const IDENTITY_CURVE: ToneCurve = [0, 0.25, 0.5, 0.75, 1];
const EPSILON = 1e-4;

const SIGNED_STRENGTH_FIELDS = new Set<string>([
  "warmth_shift",
  "eye_size",
  "nose_width",
  "mouth_width",
  "chin_length",
  "face_scale",
  "hairline_height",
  "eye_distance",
  "head_scale",
  "shoulder_width",
  "hip_width",
  "leg_length",
]);

const ENUM_STRENGTH_FIELDS = new Set<string>([
  "lipstick_shade",
  "lipstick_finish",
  "blush_shade",
  "contact_lens_shade",
]);

const BOOL_STRENGTH_FIELDS = new Set<string>([
  "allow_liquify",
  "allow_face_reshape",
  "allow_body_reshape",
  "auto_subject_adaptation",
]);

export const SCOPE_STRENGTH_FIELDS: Record<PresetScope, readonly (keyof RetouchStrengths)[]> = {
  "portrait.skin": [
    "skin_smoothing",
    "neutral_gray",
    "skin_whitening",
    "skin_tone_unify",
    "body_skin_tone",
    "body_skin_smoothing",
    "body_skin_evenness",
    "hand_beautify",
    "blemish_removal",
    "freckle_reduction",
    "mole_removal",
    "preserve_texture",
    "warmth_shift",
    "highlight_recovery",
    "shadow_lift",
    "auto_subject_adaptation",
  ],
  "portrait.wrinkle_detail": [
    "shine_removal",
    "eyeglass_glare_removal",
    "eye_bag_removal",
    "nasolabial_fold",
    "fine_wrinkle_removal",
    "smile_line_sculpt",
    "double_chin_removal",
    "neck_wrinkle_removal",
    "under_eye_cleanup",
    "dodge_burn",
    "eye_white",
    "eye_redness_removal",
    "teeth_whitening",
    "teeth_neatness",
    "gummy_smile_reduce",
    "lip_color",
    "lip_wrinkle_smooth",
    "eyebrow_detail",
    "hair_part_fill",
    "hairline_fluff_fill",
    "hair_shine",
    "white_hair_darken",
    "hair_root_touchup",
    "underarm_cleanup",
  ],
  "portrait.makeup": [
    "lipstick",
    "lipstick_shade",
    "lipstick_finish",
    "blush",
    "blush_shade",
    "eyeshadow",
    "aegyo_sal",
    "contour",
    "eyebrow_fill",
    "iris_clarity",
    "contact_lens_tint",
    "contact_lens_shade",
    "dewy_skin_highlight",
  ],
  "portrait.face_reshape": [
    "allow_face_reshape",
    "allow_liquify",
    ...FACE_GEOMETRY_FIELDS.filter((field) => field !== "double_chin_removal"),
  ],
  "portrait.body_reshape": [
    "allow_body_reshape",
    ...BODY_GEOMETRY_FIELDS,
  ],
  "portrait.clothing": [
    "clothing_dewrinkle",
    "clothing_lint_removal",
  ],
  "scene.tone_color": [],
  "scene.hsl_grading": [],
  "scene.regions": [],
  "scene.lighting_backdrop": [],
  "scene.lut": [],
  "scene.detail_effects": [],
};

const COLOR_SCALAR_BOUNDS: ReadonlyArray<{
  key: keyof Omit<ColorAdjustments, "curve" | "curve_red" | "curve_green" | "curve_blue" | "hsl">;
  min: number;
  max: number;
  neutral: number;
}> = [
  { key: "exposure", min: -4, max: 4, neutral: 0 },
  { key: "contrast", min: -1, max: 1, neutral: 0 },
  { key: "highlights", min: -1, max: 1, neutral: 0 },
  { key: "shadows", min: -1, max: 1, neutral: 0 },
  { key: "whites", min: -1, max: 1, neutral: 0 },
  { key: "blacks", min: -1, max: 1, neutral: 0 },
  { key: "temperature", min: -1, max: 1, neutral: 0 },
  { key: "tint", min: -1, max: 1, neutral: 0 },
  { key: "vibrance", min: -1, max: 1, neutral: 0 },
  { key: "saturation", min: -1, max: 1, neutral: 0 },
  { key: "black_point", min: 0, max: 0.45, neutral: 0 },
  { key: "white_point", min: 0.55, max: 1, neutral: 1 },
  { key: "gamma", min: 0.5, max: 2, neutral: 1 },
];

const CURVE_KEYS = ["curve", "curve_red", "curve_green", "curve_blue"] as const;

type DeltaValue = number | boolean | string | number[] | VirtualLightSource | null;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

export function isRecipeUnretouched(recipe: WorkbenchRecipe): boolean {
  if (VIVID_LEGACY_PRESETS.has(recipe.preset)) return false;
  if (hasAnyEffectiveFaceEdits(recipe)) return false;
  if (effectiveColorMatchStrength(recipe.color_match) > EPSILON) return false;
  const adj = recipe.adjustments;
  if ((adj.local_adjustments?.length ?? 0) > 0) return false;
  if (adj.ai_skin || adj.ai_color?.strength) return false;
  if (adj.cleanup_id || (adj.repairs?.length ?? 0) > 0) return false;
  if (
    (adj.mask_corrections?.skin?.length ?? 0) > 0 ||
    (adj.mask_corrections?.hairline?.length ?? 0) > 0 ||
    (adj.mask_corrections?.protect?.length ?? 0) > 0
  ) {
    return false;
  }
  if ((adj.dodge_burn_strokes?.length ?? 0) > 0) return false;
  if ((adj.liquify_strokes?.length ?? 0) > 0) return false;
  if ((adj.liquify_freeze_strokes?.length ?? 0) > 0) return false;
  if (
    adj.frequency_separation &&
    ((adj.frequency_separation.low_strokes?.length ?? 0) > 0 ||
      (adj.frequency_separation.high_strokes?.length ?? 0) > 0)
  ) {
    return false;
  }
  const fr = adj.framing;
  const cropBoxModified =
    Array.isArray(fr?.crop_box) &&
    fr.crop_box.length === 4 &&
    [0, 0, 1, 1].some((defVal, idx) => Math.abs((fr.crop_box?.[idx] ?? defVal) - defVal) > 0.002);
  if (
    fr &&
    (Math.abs(fr.straighten_angle ?? 0) > EPSILON ||
      fr.rotation !== 0 ||
      fr.flip_horizontal ||
      Boolean(fr.flip_vertical) ||
      Math.abs(fr.perspective_horizontal ?? 0) > EPSILON ||
      Math.abs(fr.perspective_vertical ?? 0) > EPSILON ||
      Math.abs(fr.lens_distortion ?? 0) > EPSILON ||
      (Boolean(fr.aspect_ratio) && fr.aspect_ratio !== "original" && fr.aspect_ratio !== "free") ||
      cropBoxModified)
  ) {
    return false;
  }
  return detectChangedScopes(recipe).length === 0;
}

export function isPortraitDomainNeutral(recipe: WorkbenchRecipe): boolean {
  if (hasAnyEffectiveFaceEdits(recipe)) return false;
  if (recipe.adjustments.ai_skin) return false;
  return !detectChangedScopes(recipe).some((sc) => sc.startsWith("portrait."));
}

export function isSceneDomainNeutral(recipe: WorkbenchRecipe): boolean {
  if (VIVID_LEGACY_PRESETS.has(recipe.preset)) return false;
  if (effectiveColorMatchStrength(recipe.color_match) > EPSILON) return false;
  if (recipe.adjustments.ai_color?.strength) return false;
  return !detectChangedScopes(recipe).some((sc) => sc.startsWith("scene."));
}

export function neutralizeUntouchedPortraitScopes(
  baseline: WorkbenchRecipe,
  currentRecipe: WorkbenchRecipe,
): WorkbenchRecipe {
  const neutralS = neutralRetouchStrengths();
  const faceGeomSet = new Set<keyof RetouchStrengths>(FACE_GEOMETRY_FIELDS);
  const bodyWarpSet = new Set<keyof RetouchStrengths>(
    BODY_GEOMETRY_FIELDS.filter((f) => f !== "accessory_breast_removal"),
  );
  const isFieldNonNeutral = (
    rec: WorkbenchRecipe,
    scope: PresetScope,
    key: keyof RetouchStrengths,
  ): boolean => {
    const isChildSafe = rec.preset === "child_safe";
    if (
      isChildSafe &&
      (CHILD_SAFE_LOCKED_FIELD_SET.has(key) ||
        key === "contact_lens_shade" ||
        key === "allow_face_reshape" ||
        key === "allow_body_reshape" ||
        key === "allow_liquify")
    ) {
      return false;
    }
    if (
      scope === "portrait.face_reshape" &&
      faceGeomSet.has(key) &&
      !rec.strength_overrides.allow_face_reshape
    ) {
      return false;
    }
    if (
      scope === "portrait.body_reshape" &&
      bodyWarpSet.has(key) &&
      !rec.strength_overrides.allow_body_reshape
    ) {
      return false;
    }
    const gateField = MAKEUP_SHADE_GATE[key];
    if (gateField) {
      const gateVal = rec.strength_overrides[gateField];
      if (typeof gateVal === "number" && gateVal <= EPSILON) return false;
    }
    const cur = rec.strength_overrides[key];
    const def = neutralS[key];
    if (typeof cur === "number" && typeof def === "number") {
      const maxCap = isChildSafe ? CHILD_SAFE_MAX_BY_FIELD[key as keyof typeof CHILD_SAFE_MAX_BY_FIELD] : undefined;
      const effCur = maxCap !== undefined ? Math.min(cur, maxCap) : cur;
      const effDef = maxCap !== undefined ? Math.min(def, maxCap) : def;
      return Math.abs(effCur - effDef) > EPSILON;
    }
    return cur !== def;
  };
  const fdKeys = ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const;

  const toNeutralize: PresetScope[] = [];
  for (const scope of PORTRAIT_SCOPES) {
    let baseCount = 0;
    let matchedCount = 0;
    for (const key of SCOPE_STRENGTH_FIELDS[scope]) {
      if (isFieldNonNeutral(baseline, scope, key)) {
        baseCount += 1;
        if (isFieldNonNeutral(currentRecipe, scope, key)) {
          matchedCount += 1;
        }
      }
    }
    if (scope === "portrait.skin") {
      const baseAiSkin = baseline.preset === "child_safe" ? 0 : (baseline.adjustments.ai_skin ?? 0);
      const curAiSkin = currentRecipe.preset === "child_safe" ? 0 : (currentRecipe.adjustments.ai_skin ?? 0);
      if (baseAiSkin > EPSILON) {
        baseCount += 1;
        if (curAiSkin > EPSILON) {
          matchedCount += 1;
        }
      }
    }
    if (scope === "portrait.wrinkle_detail") {
      for (const fdKey of fdKeys) {
        const baseMod = baseline.adjustments.facial_details[fdKey];
        const curMod = currentRecipe.adjustments.facial_details[fdKey];
        const baseStr =
          fdKey === "outer_flyaway_removal" && baseline.preset === "child_safe"
            ? Math.min(baseMod.strength, CHILD_SAFE_MAX_OUTER_FLYAWAY)
            : baseMod.strength;
        const curStr =
          fdKey === "outer_flyaway_removal" && currentRecipe.preset === "child_safe"
            ? Math.min(curMod.strength, CHILD_SAFE_MAX_OUTER_FLYAWAY)
            : curMod.strength;
        if (baseMod.enabled && baseStr > EPSILON) {
          baseCount += 1;
          if (curMod.enabled && curStr > EPSILON) {
            matchedCount += 1;
          }
        }
      }
    }
    if (baseCount === 0) continue;
    const minMatches = baseCount === 1 ? 1 : Math.ceil(baseCount * 0.6);
    if (matchedCount < minMatches) {
      toNeutralize.push(scope);
    }
  }
  if (toNeutralize.length === 0) return baseline;
  return resetScopesToNeutral(baseline, toNeutralize);
}

export function createEmptyPresetStack(): PresetStackState {
  return { portrait: null, scene: null };
}

export function neutralRetouchStrengths(): RetouchStrengths {
  return normalizeRetouchStrengths({
    skin_smoothing: 0,
    blemish_removal: 0,
    under_eye_cleanup: 0,
    dodge_burn: 0,
    warmth_shift: 0,
    highlight_recovery: 0,
    shadow_lift: 0,
    preserve_texture: 0.92,
  });
}

function neutralColorBlock(): ColorAdjustments {
  return {
    exposure: 0,
    contrast: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    temperature: 0,
    tint: 0,
    vibrance: 0,
    saturation: 0,
    black_point: 0,
    white_point: 1,
    gamma: 1,
    curve: [...IDENTITY_CURVE],
    curve_red: [...IDENTITY_CURVE],
    curve_green: [...IDENTITY_CURVE],
    curve_blue: [...IDENTITY_CURVE],
    hsl: {},
  };
}

function neutralFacialDetailsBlock(): FacialDetailSettings {
  return {
    flyaway_removal: { enabled: false, strength: 0 },
    outer_flyaway_removal: { enabled: false, strength: 0 },
    teeth_whitening: { enabled: false, strength: 0 },
    catchlight: { enabled: false, strength: 0 },
    catchlight_style: "natural" as CatchlightStyle,
  };
}

function strengthBounds(key: keyof RetouchStrengths): { min: number; max: number; neutral: number } {
  if (key === "preserve_texture") return { min: 0.72, max: 1, neutral: 0.92 };
  if (SIGNED_STRENGTH_FIELDS.has(key)) return { min: -1, max: 1, neutral: 0 };
  return { min: 0, max: 1, neutral: 0 };
}

function scaleScalar(neutral: number, baseline: number, s: number, delta: number, min: number, max: number): number {
  const safeNeutral = typeof neutral === "number" && Number.isFinite(neutral) ? neutral : 0;
  const safeBase = typeof baseline === "number" && Number.isFinite(baseline) ? baseline : safeNeutral;
  const safeS = typeof s === "number" && Number.isFinite(s) ? s : 0;
  const safeDelta = typeof delta === "number" && Number.isFinite(delta) ? delta : 0;
  const scaledBase = clamp(safeNeutral + (safeBase - safeNeutral) * safeS, min, max);
  return round4(clamp(scaledBase + safeDelta, min, max));
}

function scaleCurve(baseline: ToneCurve | undefined, s: number, delta: number[] | undefined): ToneCurve {
  const b = Array.isArray(baseline) && baseline.length >= 5 ? baseline : IDENTITY_CURVE;
  const d = Array.isArray(delta) ? delta : [0, 0, 0, 0, 0];
  const safeS = typeof s === "number" && Number.isFinite(s) ? s : 0;
  const pt = (i: number): number => {
    const bi = typeof b[i] === "number" && Number.isFinite(b[i]) ? b[i] : IDENTITY_CURVE[i];
    const di = typeof d[i] === "number" && Number.isFinite(d[i]) ? d[i] : 0;
    const scaledBase = clamp(IDENTITY_CURVE[i] + (bi - IDENTITY_CURVE[i]) * safeS, 0, 1);
    return round4(clamp(scaledBase + di, 0, 1));
  };
  return [pt(0), pt(1), pt(2), pt(3), pt(4)];
}

function applyHslBlock(
  baseHsl: Partial<Record<Hue, HueBand>> | undefined,
  s: number,
  prefix: string,
  deltas: Record<string, DeltaValue>,
): Partial<Record<Hue, HueBand>> {
  const out: Partial<Record<Hue, HueBand>> = {};
  for (const hue of HUES) {
    const b = baseHsl?.[hue];
    const dh = typeof deltas[`${prefix}.hsl.${hue}.hue`] === "number" ? (deltas[`${prefix}.hsl.${hue}.hue`] as number) : 0;
    const ds = typeof deltas[`${prefix}.hsl.${hue}.saturation`] === "number" ? (deltas[`${prefix}.hsl.${hue}.saturation`] as number) : 0;
    const dl = typeof deltas[`${prefix}.hsl.${hue}.lightness`] === "number" ? (deltas[`${prefix}.hsl.${hue}.lightness`] as number) : 0;
    const dlim = typeof deltas[`${prefix}.hsl.${hue}.saturation_limit`] === "number" ? (deltas[`${prefix}.hsl.${hue}.saturation_limit`] as number) : 0;

    if (!b && dh === 0 && ds === 0 && dl === 0 && dlim === 0) continue;
    const hVal = scaleScalar(0, b?.hue ?? 0, s, dh, -45, 45);
    const sVal = scaleScalar(0, b?.saturation ?? 0, s, ds, -1, 1);
    const lVal = scaleScalar(0, b?.lightness ?? 0, s, dl, -1, 1);
    const limVal = scaleScalar(1, b?.saturation_limit ?? 1, s, dlim, 0, 1);
    if (
      Math.abs(hVal) > EPSILON ||
      Math.abs(sVal) > EPSILON ||
      Math.abs(lVal) > EPSILON ||
      Math.abs(limVal - 1) > EPSILON
    ) {
      out[hue] = {
        hue: hVal,
        saturation: sVal,
        lightness: lVal,
        saturation_limit: limVal,
      };
    }
  }
  return out;
}

function applyColorBlock(
  baseColor: Partial<ColorAdjustments> | undefined,
  s: number,
  prefix: string,
  deltas: Record<string, DeltaValue>,
  includeTone: boolean,
  includeHsl: boolean,
  existing: ColorAdjustments,
): ColorAdjustments {
  const next: ColorAdjustments = {
    ...existing,
    hsl: { ...(existing.hsl ?? {}) },
  };
  if (includeTone) {
    for (const { key, min, max, neutral } of COLOR_SCALAR_BOUNDS) {
      const bVal = typeof baseColor?.[key] === "number" ? (baseColor[key] as number) : neutral;
      const dVal = typeof deltas[`${prefix}.${key}`] === "number" ? (deltas[`${prefix}.${key}`] as number) : 0;
      next[key] = scaleScalar(neutral, bVal, s, dVal, min, max);
    }
    for (const curveKey of CURVE_KEYS) {
      const bCurve = baseColor?.[curveKey] as ToneCurve | undefined;
      const rawDelta = deltas[`${prefix}.${curveKey}`];
      const dCurve = Array.isArray(rawDelta) ? rawDelta : undefined;
      next[curveKey] = scaleCurve(bCurve, s, dCurve);
    }
  }
  if (includeHsl) {
    next.hsl = applyHslBlock(baseColor?.hsl, s, prefix, deltas);
  }
  return next;
}

export function enforceChildSafeOnRecipe(recipe: WorkbenchRecipe, childSafe: boolean): WorkbenchRecipe {
  if (!childSafe && recipe.preset !== "child_safe") return recipe;
  const s = recipe.strength_overrides;
  const clamped: RetouchStrengths = {
    ...s,
    allow_liquify: false,
    allow_face_reshape: false,
    allow_body_reshape: false,
  };
  const clampedRec = clamped as unknown as Record<string, unknown>;
  for (const field of CHILD_SAFE_LOCKED_FIELDS) {
    clampedRec[field] = 0;
  }
  for (const [field, cap] of Object.entries(CHILD_SAFE_MAX_BY_FIELD)) {
    const cur = clampedRec[field];
    if (typeof cap === "number" && typeof cur === "number" && cur > cap) {
      clampedRec[field] = cap;
    }
  }
  const clampedFaceEdits = recipe.face_edits.map((edit) => {
    const nextOverrides = { ...edit.overrides };
    const nextRec = nextOverrides as unknown as Record<string, unknown>;
    for (const [field, cap] of Object.entries(CHILD_SAFE_MAX_BY_FIELD)) {
      const cur = nextRec[field];
      if (typeof cap === "number" && typeof cur === "number" && cur > cap) {
        nextRec[field] = cap;
      }
    }
    for (const field of CHILD_SAFE_LOCKED_FIELDS) {
      if (field in nextOverrides) {
        nextRec[field] = 0;
      }
    }
    return { ...edit, overrides: nextOverrides };
  });
  let nextAdjustments = recipe.adjustments;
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
  return {
    ...recipe,
    strength_overrides: clamped,
    face_edits: clampedFaceEdits,
    adjustments: nextAdjustments,
  };
}

/** Reset only the fields owned by `scopes` to neutral values (leaving all other scopes untouched). */
export function resetScopesToNeutral(
  recipe: WorkbenchRecipe,
  scopes: readonly PresetScope[],
): WorkbenchRecipe {
  const neutralS = neutralRetouchStrengths();
  const nextStrengths: RetouchStrengths = { ...recipe.strength_overrides };
  const nextAdj: EditSettings = structuredClone(recipe.adjustments);

  for (const scope of scopes) {
    for (const field of SCOPE_STRENGTH_FIELDS[scope]) {
      (nextStrengths as unknown as Record<string, unknown>)[field] = neutralS[field];
    }
    switch (scope) {
      case "portrait.skin":
        delete nextAdj.ai_skin;
        break;
      case "portrait.wrinkle_detail":
        nextAdj.facial_details = neutralFacialDetails();
        break;
      case "scene.tone_color":
        nextAdj.color = {
          ...neutralColorBlock(),
          hsl: nextAdj.color.hsl ?? {},
        };
        break;
      case "scene.hsl_grading":
        nextAdj.color = { ...nextAdj.color, hsl: {} };
        nextAdj.color_grading = defaultColorGrading();
        nextAdj.camera_calibration = defaultCameraCalibration();
        nextAdj.defringe = defaultDefringe();
        break;
      case "scene.regions":
        nextAdj.subject = neutralColorBlock();
        nextAdj.background = neutralColorBlock();
        nextAdj.clothing = neutralColorBlock();
        break;
      case "scene.lighting_backdrop":
        nextAdj.relight = defaultRelightSettings();
        nextAdj.backdrop = defaultBackdropSettings();
        nextAdj.background_blur = 0;
        nextAdj.background_blur_mode = "depth_3d";
        nextAdj.depth_focal_plane = 0.78;
        nextAdj.depth_auto_focus = true;
        nextAdj.depth_aperture = 0.65;
        break;
      case "scene.lut":
        nextAdj.lut = null;
        break;
      case "scene.detail_effects":
        nextAdj.detail = { clarity: 0, sharpening: 0, noise_reduction: 0, grain: 0 };
        nextAdj.dehaze = 0;
        nextAdj.vignette_amount = 0;
        nextAdj.vignette_midpoint = 50;
        nextAdj.vignette_feather = 50;
        nextAdj.restore = defaultRestoreSettings();
        break;
      default:
        break;
    }
  }

  return normalizeRecipe({
    ...recipe,
    strength_overrides: nextStrengths,
    adjustments: nextAdj,
  });
}

/** Materialize one active slot (baseline * strength + manualDelta) into the white-box recipe. */
export function materializeSlotIntoRecipe(
  recipe: WorkbenchRecipe,
  slot: ActivePresetSlot,
): WorkbenchRecipe {
  const s = slot.enabled ? clamp(slot.strength, 0, 1.5) : 0;
  const deltas = slot.manualDelta;
  const baseStrengths = slot.baseline.strengths ?? {};
  const baseAdj = slot.baseline.adjustments ?? {};
  const neutralS = neutralRetouchStrengths();

  const nextStrengths: RetouchStrengths = { ...recipe.strength_overrides };
  const nextAdj: EditSettings = structuredClone(recipe.adjustments);
  const scopeSet = new Set(slot.scopes);
  const slotChildSafe = Boolean(
    slot.childSafe || (slot.kind !== "portrait" && recipe.preset === "child_safe"),
  );

  // 1) Portrait RetouchStrengths fields inside declared scopes
  for (const scope of slot.scopes) {
    for (const field of SCOPE_STRENGTH_FIELDS[scope]) {
      const deltaKey = `s.${field}`;
      const baseVal = baseStrengths[field];
      const neutralVal = neutralS[field];

      if (BOOL_STRENGTH_FIELDS.has(field)) {
        const delta = deltas[deltaKey];
        if (typeof delta === "boolean") {
          (nextStrengths as unknown as Record<string, unknown>)[field] = delta;
        } else {
          const bBool = typeof baseVal === "boolean" ? baseVal : Boolean(neutralVal);
          (nextStrengths as unknown as Record<string, unknown>)[field] = s > 0 ? bBool : false;
        }
      } else if (ENUM_STRENGTH_FIELDS.has(field)) {
        const delta = deltas[deltaKey];
        if (typeof delta === "string") {
          (nextStrengths as unknown as Record<string, unknown>)[field] = delta;
        } else {
          (nextStrengths as unknown as Record<string, unknown>)[field] =
            typeof baseVal === "string" ? baseVal : neutralVal;
        }
      } else {
        if (slotChildSafe && CHILD_SAFE_LOCKED_FIELD_SET.has(field)) {
          (nextStrengths as unknown as Record<string, unknown>)[field] = 0;
        } else {
          const { min, max, neutral } = strengthBounds(field);
          const childSafeCap = slotChildSafe
            ? CHILD_SAFE_MAX_BY_FIELD[field as keyof typeof CHILD_SAFE_MAX_BY_FIELD]
            : undefined;
          const effMax = childSafeCap !== undefined ? Math.min(max, childSafeCap) : max;
          const bNum = typeof baseVal === "number" ? baseVal : neutral;
          const dNum = typeof deltas[deltaKey] === "number" ? (deltas[deltaKey] as number) : 0;
          (nextStrengths as unknown as Record<string, unknown>)[field] = scaleScalar(
            neutral,
            bNum,
            s,
            dNum,
            min,
            effMax,
          );
        }
      }
    }
  }

  // 1b) Portrait AI skin optimization
  if (scopeSet.has("portrait.skin")) {
    if (slotChildSafe) {
      delete nextAdj.ai_skin;
    } else {
      const hasBaseAiSkin = typeof baseAdj.ai_skin === "number" && Number.isFinite(baseAdj.ai_skin);
      const baseAiSkin = hasBaseAiSkin ? clamp(baseAdj.ai_skin as number, 0, 100) : 0;
      const rawDelta = deltas["a.ai_skin"];
      if (rawDelta === null) {
        delete nextAdj.ai_skin;
      } else {
        const dAiSkin = typeof rawDelta === "number" ? rawDelta : 0;
        const effAiSkin = scaleScalar(0, baseAiSkin, s, dAiSkin, 0, 100);
        const enabled = (hasBaseAiSkin && s > 0) || typeof rawDelta === "number";
        if (enabled && (effAiSkin > EPSILON || (hasBaseAiSkin && baseAiSkin === 0 && s > 0) || typeof rawDelta === "number")) {
          nextAdj.ai_skin = effAiSkin;
        } else {
          delete nextAdj.ai_skin;
        }
      }
    }
  }

  // 2) Portrait facial details
  if (scopeSet.has("portrait.wrinkle_detail")) {
    const baseFd = baseAdj.facial_details ?? neutralFacialDetailsBlock();
    const nextFd = neutralFacialDetailsBlock();
    for (const key of ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const) {
      const mod = baseFd[key] ?? { enabled: false, strength: 0 };
      const dEn = deltas[`a.facial_details.${key}.enabled`];
      const dStr = typeof deltas[`a.facial_details.${key}.strength`] === "number"
        ? (deltas[`a.facial_details.${key}.strength`] as number)
        : 0;
      const baseStr = mod.enabled ? mod.strength : 0;
      const effMax = slotChildSafe && key === "outer_flyaway_removal" ? CHILD_SAFE_MAX_OUTER_FLYAWAY : 1;
      const effStr = scaleScalar(0, baseStr, s, dStr, 0, effMax);
      const effEn = typeof dEn === "boolean" ? dEn : (mod.enabled && s > 0) || effStr > EPSILON;
      nextFd[key] = { enabled: effEn, strength: effStr };
    }
    const dStyle = deltas["a.facial_details.catchlight_style"];
    nextFd.catchlight_style = typeof dStyle === "string"
      ? (dStyle as typeof nextFd.catchlight_style)
      : (baseFd.catchlight_style ?? "natural");
    nextAdj.facial_details = nextFd;
  }

  // 3) Scene tone_color & hsl_grading
  if (scopeSet.has("scene.tone_color") || scopeSet.has("scene.hsl_grading")) {
    nextAdj.color = applyColorBlock(
      baseAdj.color,
      s,
      "a.color",
      deltas,
      scopeSet.has("scene.tone_color"),
      scopeSet.has("scene.hsl_grading"),
      nextAdj.color,
    );
  }

  if (scopeSet.has("scene.hsl_grading")) {
    const defCg = defaultColorGrading();
    const baseCg = baseAdj.color_grading ?? defCg;
    const nextCg = defaultColorGrading();
    for (const wheel of ["shadows", "midtones", "highlights"] as const) {
      const bw = baseCg[wheel] ?? defCg[wheel];
      const dh = deltas[`a.color_grading.${wheel}.hue`];
      const ds = typeof deltas[`a.color_grading.${wheel}.saturation`] === "number"
        ? (deltas[`a.color_grading.${wheel}.saturation`] as number)
        : 0;
      const dl = typeof deltas[`a.color_grading.${wheel}.luminance`] === "number"
        ? (deltas[`a.color_grading.${wheel}.luminance`] as number)
        : 0;
      nextCg[wheel] = {
        hue: typeof dh === "number" ? clamp(dh, 0, 360) : (bw.hue ?? 0),
        saturation: scaleScalar(0, bw.saturation ?? 0, s, ds, 0, 100),
        luminance: scaleScalar(0, bw.luminance ?? 0, s, dl, -100, 100),
      };
    }
    nextCg.blending = scaleScalar(
      50,
      baseCg.blending ?? 50,
      s,
      typeof deltas["a.color_grading.blending"] === "number" ? (deltas["a.color_grading.blending"] as number) : 0,
      0,
      100,
    );
    nextCg.balance = scaleScalar(
      0,
      baseCg.balance ?? 0,
      s,
      typeof deltas["a.color_grading.balance"] === "number" ? (deltas["a.color_grading.balance"] as number) : 0,
      -100,
      100,
    );
    nextAdj.color_grading = nextCg;

    const baseCal = baseAdj.camera_calibration ?? defaultCameraCalibration();
    const nextCal = defaultCameraCalibration();
    for (const calKey of [
      "shadow_tint",
      "red_hue",
      "red_saturation",
      "green_hue",
      "green_saturation",
      "blue_hue",
      "blue_saturation",
    ] as const) {
      const dCal = typeof deltas[`a.camera_calibration.${calKey}`] === "number"
        ? (deltas[`a.camera_calibration.${calKey}`] as number)
        : 0;
      nextCal[calKey] = scaleScalar(0, baseCal[calKey] ?? 0, s, dCal, -100, 100);
    }
    nextAdj.camera_calibration = nextCal;

    const defDef = defaultDefringe();
    const baseDef = baseAdj.defringe ?? defDef;
    nextAdj.defringe = {
      ...defDef,
      ...baseDef,
      purple_amount: scaleScalar(
        0,
        baseDef.purple_amount ?? 0,
        s,
        typeof deltas["a.defringe.purple_amount"] === "number" ? (deltas["a.defringe.purple_amount"] as number) : 0,
        0,
        100,
      ),
      purple_hue_low: scaleScalar(
        defDef.purple_hue_low,
        baseDef.purple_hue_low ?? defDef.purple_hue_low,
        s,
        typeof deltas["a.defringe.purple_hue_low"] === "number" ? (deltas["a.defringe.purple_hue_low"] as number) : 0,
        0,
        360,
      ),
      purple_hue_high: scaleScalar(
        defDef.purple_hue_high,
        baseDef.purple_hue_high ?? defDef.purple_hue_high,
        s,
        typeof deltas["a.defringe.purple_hue_high"] === "number" ? (deltas["a.defringe.purple_hue_high"] as number) : 0,
        0,
        360,
      ),
      green_amount: scaleScalar(
        0,
        baseDef.green_amount ?? 0,
        s,
        typeof deltas["a.defringe.green_amount"] === "number" ? (deltas["a.defringe.green_amount"] as number) : 0,
        0,
        100,
      ),
      green_hue_low: scaleScalar(
        defDef.green_hue_low,
        baseDef.green_hue_low ?? defDef.green_hue_low,
        s,
        typeof deltas["a.defringe.green_hue_low"] === "number" ? (deltas["a.defringe.green_hue_low"] as number) : 0,
        0,
        360,
      ),
      green_hue_high: scaleScalar(
        defDef.green_hue_high,
        baseDef.green_hue_high ?? defDef.green_hue_high,
        s,
        typeof deltas["a.defringe.green_hue_high"] === "number" ? (deltas["a.defringe.green_hue_high"] as number) : 0,
        0,
        360,
      ),
    };
  }

  // 4) Scene regions
  if (scopeSet.has("scene.regions")) {
    for (const region of ["subject", "background", "clothing"] as const) {
      nextAdj[region] = applyColorBlock(
        baseAdj[region],
        s,
        `a.${region}`,
        deltas,
        true,
        true,
        nextAdj[region],
      );
    }
  }

  // 5) Scene lighting & backdrop
  if (scopeSet.has("scene.lighting_backdrop")) {
    const defRelight = defaultRelightSettings();
    const baseRelight = baseAdj.relight ?? defRelight;
    const baseRelightPreset = baseRelight.preset ?? "none";
    const dPreset = deltas["a.relight.preset"];
    const dRelightStr = typeof deltas["a.relight.strength"] === "number" ? (deltas["a.relight.strength"] as number) : 0;
    const dWarmth = typeof deltas["a.relight.warmth"] === "number" ? (deltas["a.relight.warmth"] as number) : 0;
    const dShadowLift = typeof deltas["a.relight.shadow_lift"] === "number" ? (deltas["a.relight.shadow_lift"] as number) : 0;
    const dAmbientDim = typeof deltas["a.relight.ambient_dim"] === "number" ? (deltas["a.relight.ambient_dim"] as number) : 0;
    const hasManualRelightEffect =
      dRelightStr > EPSILON ||
      Math.abs(dWarmth) > EPSILON ||
      dShadowLift > EPSILON ||
      dAmbientDim > EPSILON;
    const presetMode = typeof dPreset === "string"
      ? (dPreset as typeof defRelight.preset)
      : (s > 0 || hasManualRelightEffect ? baseRelightPreset : "none");
    const sameRelightPreset = presetMode === baseRelightPreset;
    const effBaseRelight = sameRelightPreset ? baseRelight : defRelight;
    const effRelightStrength = scaleScalar(
      0,
      effBaseRelight.strength ?? 0,
      s,
      dRelightStr,
      0,
      100,
    );
    const resolveLight = (lightKey: "key_light" | "rim_light"): VirtualLightSource | undefined => {
      if (presetMode === "none") return undefined;
      const deltaKey = `a.relight.${lightKey}`;
      if (deltaKey in deltas) {
        const dLight = deltas[deltaKey];
        if (dLight === null) return undefined;
        if (dLight && typeof dLight === "object" && !Array.isArray(dLight)) {
          return structuredClone(dLight as VirtualLightSource);
        }
      }
      if (sameRelightPreset && baseRelight[lightKey]) {
        return structuredClone(baseRelight[lightKey]!);
      }
      return undefined;
    };
    const resolvedKeyLight = resolveLight("key_light");
    const resolvedRimLight = resolveLight("rim_light");
    const hasAmbientDim =
      (sameRelightPreset && typeof baseRelight.ambient_dim === "number") ||
      typeof deltas["a.relight.ambient_dim"] === "number";
    const hasShadowContrast =
      (sameRelightPreset && typeof baseRelight.shadow_contrast === "number") ||
      typeof deltas["a.relight.shadow_contrast"] === "number";
    nextAdj.relight = {
      ...defRelight,
      preset: presetMode,
      strength: effRelightStrength,
      warmth: scaleScalar(
        0,
        effBaseRelight.warmth ?? 0,
        s,
        typeof deltas["a.relight.warmth"] === "number" ? (deltas["a.relight.warmth"] as number) : 0,
        -100,
        100,
      ),
      shadow_lift: scaleScalar(
        0,
        effBaseRelight.shadow_lift ?? 0,
        s,
        typeof deltas["a.relight.shadow_lift"] === "number" ? (deltas["a.relight.shadow_lift"] as number) : 0,
        0,
        100,
      ),
      preserve_background: scaleScalar(
        85,
        effBaseRelight.preserve_background ?? 85,
        s,
        typeof deltas["a.relight.preserve_background"] === "number"
          ? (deltas["a.relight.preserve_background"] as number)
          : 0,
        0,
        100,
      ),
      ...(hasAmbientDim
        ? {
            ambient_dim: scaleScalar(
              0,
              effBaseRelight.ambient_dim ?? 0,
              s,
              typeof deltas["a.relight.ambient_dim"] === "number"
                ? (deltas["a.relight.ambient_dim"] as number)
                : 0,
              0,
              100,
            ),
          }
        : {}),
      ...(hasShadowContrast
        ? {
            shadow_contrast: scaleScalar(
              35,
              effBaseRelight.shadow_contrast ?? 35,
              s,
              typeof deltas["a.relight.shadow_contrast"] === "number"
                ? (deltas["a.relight.shadow_contrast"] as number)
                : 0,
              0,
              100,
            ),
          }
        : {}),
      ...(resolvedKeyLight ? { key_light: resolvedKeyLight } : {}),
      ...(resolvedRimLight ? { rim_light: resolvedRimLight } : {}),
    };

    const defBd = defaultBackdropSettings();
    const baseBd = baseAdj.backdrop ?? defBd;
    nextAdj.backdrop = {
      ...defBd,
      ...baseBd,
      cleanup_strength: scaleScalar(
        0,
        baseBd.cleanup_strength ?? 0,
        s,
        typeof deltas["a.backdrop.cleanup_strength"] === "number" ? (deltas["a.backdrop.cleanup_strength"] as number) : 0,
        0,
        1,
      ),
      edge_extend: scaleScalar(
        0,
        baseBd.edge_extend ?? 0,
        s,
        typeof deltas["a.backdrop.edge_extend"] === "number" ? (deltas["a.backdrop.edge_extend"] as number) : 0,
        0,
        1,
      ),
      replace_mode: typeof deltas["a.backdrop.replace_mode"] === "string"
        ? (deltas["a.backdrop.replace_mode"] as typeof defBd.replace_mode)
        : (s > 0 ? (baseBd.replace_mode ?? "none") : "none"),
      replace_color: typeof deltas["a.backdrop.replace_color"] === "string"
        ? (deltas["a.backdrop.replace_color"] as string)
        : (baseBd.replace_color ?? defBd.replace_color),
      gradient_edge_darken: scaleScalar(
        defBd.gradient_edge_darken,
        baseBd.gradient_edge_darken ?? defBd.gradient_edge_darken,
        s,
        typeof deltas["a.backdrop.gradient_edge_darken"] === "number"
          ? (deltas["a.backdrop.gradient_edge_darken"] as number)
          : 0,
        0,
        1,
      ),
      decontaminate_edges: scaleScalar(
        defBd.decontaminate_edges,
        baseBd.decontaminate_edges ?? defBd.decontaminate_edges,
        s,
        typeof deltas["a.backdrop.decontaminate_edges"] === "number"
          ? (deltas["a.backdrop.decontaminate_edges"] as number)
          : 0,
        0,
        1,
      ),
      edge_match_strength: scaleScalar(
        defBd.edge_match_strength,
        baseBd.edge_match_strength ?? defBd.edge_match_strength,
        s,
        typeof deltas["a.backdrop.edge_match_strength"] === "number"
          ? (deltas["a.backdrop.edge_match_strength"] as number)
          : 0,
        0,
        1,
      ),
    };

    nextAdj.background_blur = scaleScalar(
      0,
      baseAdj.background_blur ?? 0,
      s,
      typeof deltas["a.background_blur"] === "number" ? (deltas["a.background_blur"] as number) : 0,
      0,
      1,
    );
    nextAdj.background_blur_mode = typeof deltas["a.background_blur_mode"] === "string"
      ? (deltas["a.background_blur_mode"] as "gaussian_2d" | "depth_3d")
      : (baseAdj.background_blur_mode ?? "depth_3d");
    nextAdj.depth_focal_plane = scaleScalar(
      0.78,
      baseAdj.depth_focal_plane ?? 0.78,
      s,
      typeof deltas["a.depth_focal_plane"] === "number" ? (deltas["a.depth_focal_plane"] as number) : 0,
      0,
      1,
    );
    nextAdj.depth_auto_focus = typeof deltas["a.depth_auto_focus"] === "boolean"
      ? (deltas["a.depth_auto_focus"] as boolean)
      : (baseAdj.depth_auto_focus ?? true);
    nextAdj.depth_aperture = scaleScalar(
      0.65,
      baseAdj.depth_aperture ?? 0.65,
      s,
      typeof deltas["a.depth_aperture"] === "number" ? (deltas["a.depth_aperture"] as number) : 0,
      0,
      1,
    );
  }

  // 6) Scene LUT
  if (scopeSet.has("scene.lut")) {
    const baseLut = baseAdj.lut ?? (slot.baseline.lut_bundle
      ? { asset_id: slot.baseline.lut_bundle.asset_id, strength: slot.baseline.lut_bundle.strength }
      : null);
    const dLutId = deltas["a.lut.asset_id"];
    const dLutStr = typeof deltas["a.lut.strength"] === "number" ? (deltas["a.lut.strength"] as number) : 0;
    const effId = dLutId === null
      ? null
      : (typeof dLutId === "string" ? dLutId : baseLut?.asset_id ?? null);
    if (effId) {
      const effBaseStr = effId === (baseLut?.asset_id ?? null) ? (baseLut?.strength ?? 0) : 0;
      const effStr = scaleScalar(0, effBaseStr, s, dLutStr, 0, 1);
      nextAdj.lut = effStr > EPSILON ? { asset_id: effId, strength: effStr } : null;
    } else {
      nextAdj.lut = null;
    }
  }

  // 7) Scene detail & effects
  if (scopeSet.has("scene.detail_effects")) {
    const baseDet = baseAdj.detail ?? { clarity: 0, sharpening: 0, noise_reduction: 0, grain: 0 };
    nextAdj.detail = {
      clarity: scaleScalar(
        0,
        baseDet.clarity ?? 0,
        s,
        typeof deltas["a.detail.clarity"] === "number" ? (deltas["a.detail.clarity"] as number) : 0,
        -1,
        1,
      ),
      sharpening: scaleScalar(
        0,
        baseDet.sharpening ?? 0,
        s,
        typeof deltas["a.detail.sharpening"] === "number" ? (deltas["a.detail.sharpening"] as number) : 0,
        0,
        1,
      ),
      noise_reduction: scaleScalar(
        0,
        baseDet.noise_reduction ?? 0,
        s,
        typeof deltas["a.detail.noise_reduction"] === "number" ? (deltas["a.detail.noise_reduction"] as number) : 0,
        0,
        1,
      ),
      grain: scaleScalar(
        0,
        baseDet.grain ?? 0,
        s,
        typeof deltas["a.detail.grain"] === "number" ? (deltas["a.detail.grain"] as number) : 0,
        0,
        1,
      ),
    };
    nextAdj.dehaze = scaleScalar(
      0,
      baseAdj.dehaze ?? 0,
      s,
      typeof deltas["a.dehaze"] === "number" ? (deltas["a.dehaze"] as number) : 0,
      -100,
      100,
    );
    nextAdj.vignette_amount = scaleScalar(
      0,
      baseAdj.vignette_amount ?? 0,
      s,
      typeof deltas["a.vignette_amount"] === "number" ? (deltas["a.vignette_amount"] as number) : 0,
      -100,
      100,
    );
    nextAdj.vignette_midpoint = scaleScalar(
      50,
      baseAdj.vignette_midpoint ?? 50,
      s,
      typeof deltas["a.vignette_midpoint"] === "number" ? (deltas["a.vignette_midpoint"] as number) : 0,
      0,
      100,
    );
    nextAdj.vignette_feather = scaleScalar(
      50,
      baseAdj.vignette_feather ?? 50,
      s,
      typeof deltas["a.vignette_feather"] === "number" ? (deltas["a.vignette_feather"] as number) : 0,
      0,
      100,
    );
    const defRes = defaultRestoreSettings();
    const baseRes = baseAdj.restore ?? defRes;
    const baseRestoreMode = baseRes.mode ?? "off";
    const dRestoreStr = typeof deltas["a.restore.strength"] === "number" ? (deltas["a.restore.strength"] as number) : 0;
    const restoreMode = typeof deltas["a.restore.mode"] === "string"
      ? (deltas["a.restore.mode"] as typeof defRes.mode)
      : (s > 0 || dRestoreStr > EPSILON ? baseRestoreMode : "off");
    const sameRestoreMode = restoreMode === baseRestoreMode;
    const effBaseRes = sameRestoreMode ? baseRes : defRes;
    const dFaceEn = deltas["a.restore.face_restore_enabled"];
    const baseFaceRestoreEnabled = Boolean(baseRes.face_restore_enabled);
    const dFaceRestoreStr =
      typeof deltas["a.restore.face_restore_strength"] === "number"
        ? (deltas["a.restore.face_restore_strength"] as number)
        : 0;
    const faceRestoreEnabled = typeof dFaceEn === "boolean"
      ? dFaceEn
      : (s > 0 || dFaceRestoreStr > EPSILON ? baseFaceRestoreEnabled : false);
    const effBaseFaceRestoreStrength = baseFaceRestoreEnabled
      ? (baseRes.face_restore_strength ?? defRes.face_restore_strength)
      : 0;
    nextAdj.restore = {
      ...defRes,
      ...baseRes,
      mode: restoreMode,
      strength: scaleScalar(
        0,
        effBaseRes.strength ?? 0,
        s,
        dRestoreStr,
        0,
        100,
      ),
      detail_preserve: scaleScalar(
        defRes.detail_preserve,
        effBaseRes.detail_preserve ?? defRes.detail_preserve,
        s,
        typeof deltas["a.restore.detail_preserve"] === "number" ? (deltas["a.restore.detail_preserve"] as number) : 0,
        0,
        100,
      ),
      face_restore_enabled: faceRestoreEnabled,
      face_restore_fidelity: scaleScalar(
        defRes.face_restore_fidelity,
        baseRes.face_restore_fidelity ?? defRes.face_restore_fidelity,
        s,
        typeof deltas["a.restore.face_restore_fidelity"] === "number"
          ? (deltas["a.restore.face_restore_fidelity"] as number)
          : 0,
        0.65,
        0.95,
      ),
      face_restore_strength: scaleScalar(
        0,
        effBaseFaceRestoreStrength,
        s,
        dFaceRestoreStr,
        0,
        100,
      ),
    };
  }

  const nextPresetName = slot.kind === "portrait"
    ? (slot.childSafe ? "child_safe" : (recipe.preset === "child_safe" ? "natural_portrait" : recipe.preset))
    : (slot.childSafe ? "child_safe" : recipe.preset);

  const normalized = normalizeRecipe({
    ...recipe,
    preset: nextPresetName,
    strength_overrides: nextStrengths,
    adjustments: nextAdj,
  });

  return enforceChildSafeOnRecipe(
    normalized,
    slot.childSafe || (slot.kind !== "portrait" && recipe.preset === "child_safe"),
  );
}

function buildSlot(preset: PresetV2, slotKind: "portrait" | "scene", strengthOverride?: number): ActivePresetSlot {
  const allowedSet = new Set(slotKind === "portrait" ? PORTRAIT_SCOPES : SCENE_SCOPES);
  const scopes = preset.scopes.filter((sc) => allowedSet.has(sc));
  const finalScopes = scopes.length ? scopes : (slotKind === "portrait" ? ["portrait.skin"] : ["scene.tone_color"]);
  return {
    presetId: preset.id,
    name: preset.name,
    kind: slotKind,
    scopes: finalScopes as PresetScope[],
    strength: clamp(strengthOverride ?? preset.default_strength ?? 1.0, 0, 1.5),
    enabled: true,
    childSafe: slotKind === "portrait" ? preset.child_safe : false,
    baseline: structuredClone(preset.payload),
    manualDelta: {},
    modified: false,
  };
}

const VIVID_LEGACY_PRESETS = new Set([
  "cool_glow_portrait",
  "vivid_portrait",
  "vintage_hk",
  "night_neon_portrait",
]);

function presetAction(
  key: "presetStack.portraitPreset" | "presetStack.scenePreset" | "presetStack.combinedPreset" | "presetStack.fineAdjustment",
  preset: PresetV2,
) {
  const history = historyMessage(key, { name: presetText(preset).name });
  if (preset.builtin) history.label_params = { ...history.label_params, presetId: preset.id };
  return { label: history.label, history };
}

export function applyPresetV2ToRecipe(
  recipe: WorkbenchRecipe,
  stack: PresetStackState,
  preset: PresetV2,
  presetLookup?: ReadonlyMap<string, PresetV2> | Record<string, PresetV2>,
): { recipe: WorkbenchRecipe; stack: PresetStackState; label: string; history: HistoryMessage } {
  const findById = (id?: string | null): PresetV2 | undefined => {
    if (!id || !presetLookup) return undefined;
    if (presetLookup instanceof Map) return presetLookup.get(id);
    return (presetLookup as Record<string, PresetV2>)[id];
  };

  if (preset.kind === "portrait") {
    // Always clear the entire portrait domain first so legacy presets never bleed into the new portrait slot.
    // Only strip scene/background grading when entering from a non-default legacy full-package classic preset
    // (never wipe user's manual scene edits on a neutral or cleared-slot "natural_portrait" recipe).
    const enteringFromLegacyClassic =
      !stack.portrait && !stack.scene && recipe.preset !== "natural_portrait";
    let nextRecipe = enteringFromLegacyClassic
      ? resetScopesToNeutral(recipe, [...PORTRAIT_SCOPES, ...SCENE_SCOPES])
      : resetScopesToNeutral(recipe, PORTRAIT_SCOPES);
    if (enteringFromLegacyClassic || (VIVID_LEGACY_PRESETS.has(nextRecipe.preset) && !stack.scene)) {
      nextRecipe = { ...nextRecipe, preset: "natural_portrait" };
    }
    const nextSlot = buildSlot(preset, "portrait");
    nextRecipe = materializeSlotIntoRecipe(nextRecipe, nextSlot);
    return {
      recipe: nextRecipe,
      stack: { ...stack, portrait: nextSlot },
      ...presetAction("presetStack.portraitPreset", preset),
    };
  }

  if (preset.kind === "scene") {
    // Always clear the entire scene domain first (and strip stale classic preset identity unless child_safe)
    // so switching from legacy full-package presets or another scene preset never leaves stale grading,
    // while keeping the entire portrait domain 100% untouched.
    let nextRecipe = resetScopesToNeutral(recipe, SCENE_SCOPES);
    if (nextRecipe.preset !== "child_safe") {
      nextRecipe = { ...nextRecipe, preset: "natural_portrait" };
    }
    const nextSlot = buildSlot(preset, "scene");
    nextRecipe = materializeSlotIntoRecipe(nextRecipe, nextSlot);
    return {
      recipe: nextRecipe,
      stack: { ...stack, scene: nextSlot },
      ...presetAction("presetStack.scenePreset", preset),
    };
  }

  if (preset.kind === "combo") {
    const pRef = findById(preset.combo_refs?.portrait_id);
    const sRef = findById(preset.combo_refs?.scene_id);

    let nextRecipe = recipe;
    let nextStack: PresetStackState = { ...stack };

    if (pRef || preset.scopes.some((sc) => sc.startsWith("portrait."))) {
      nextRecipe = resetScopesToNeutral(nextRecipe, PORTRAIT_SCOPES);
      const pSlotBase = pRef
        ? buildSlot(pRef, "portrait", preset.combo_refs?.portrait_strength ?? 1.0)
        : buildSlot(preset, "portrait", preset.default_strength);
      const pSlot = preset.child_safe ? { ...pSlotBase, childSafe: true } : pSlotBase;
      nextRecipe = materializeSlotIntoRecipe(nextRecipe, pSlot);
      nextStack = { ...nextStack, portrait: pSlot };
    }

    if (sRef || preset.scopes.some((sc) => sc.startsWith("scene."))) {
      nextRecipe = resetScopesToNeutral(nextRecipe, SCENE_SCOPES);
      if (nextRecipe.preset !== "child_safe") {
        nextRecipe = { ...nextRecipe, preset: "natural_portrait" };
      }
      const sSlot = sRef
        ? buildSlot(sRef, "scene", preset.combo_refs?.scene_strength ?? 1.0)
        : buildSlot(preset, "scene", preset.default_strength);
      nextRecipe = materializeSlotIntoRecipe(nextRecipe, sSlot);
      nextStack = { ...nextStack, scene: sSlot };
    }

    return {
      recipe: nextRecipe,
      stack: nextStack,
      ...presetAction("presetStack.combinedPreset", preset),
    };
  }

  // kind === "modifier": patch only keys explicitly present in preset.payload without resetting omitted keys in the same scope
  const effectiveChildSafe = Boolean(
    preset.child_safe || stack.portrait?.childSafe || recipe.preset === "child_safe",
  );
  const isPlain = (v: unknown): v is Record<string, unknown> =>
    Boolean(v && typeof v === "object" && !Array.isArray(v));

  const pa = (preset.payload.adjustments ?? {}) as Record<string, unknown>;
  const seededBaseline = structuredClone(preset.payload);
  const seededAdj = ((seededBaseline.adjustments ?? {}) as Record<string, unknown>);
  if (isPlain(pa.restore)) {
    const seededRestore = { ...pa.restore };
    if ("strength" in pa.restore && !("mode" in pa.restore) && recipe.adjustments.restore?.mode) {
      seededRestore.mode = recipe.adjustments.restore.mode;
    }
    if ("face_restore_strength" in pa.restore && !("face_restore_enabled" in pa.restore)) {
      seededRestore.face_restore_enabled = true;
    }
    seededAdj.restore = seededRestore;
    seededBaseline.adjustments = seededAdj as PresetPayload["adjustments"];
  }
  if (isPlain(pa.facial_details)) {
    const seededFd = { ...pa.facial_details };
    for (const modKey of ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const) {
      const pMod = pa.facial_details[modKey];
      if (!isPlain(pMod)) continue;
      const targetMod = recipe.adjustments.facial_details?.[modKey] ?? { enabled: false, strength: 0 };
      seededFd[modKey] = {
        ...pMod,
        ...(!("enabled" in pMod)
          ? { enabled: "strength" in pMod ? true : targetMod.enabled }
          : {}),
        ...(!("strength" in pMod) ? { strength: targetMod.strength } : {}),
      };
    }
    seededAdj.facial_details = seededFd;
    seededBaseline.adjustments = seededAdj as PresetPayload["adjustments"];
  }
  if (isPlain(pa.relight) && !("preset" in pa.relight)) {
    const targetPreset = recipe.adjustments.relight?.preset;
    seededAdj.relight = {
      ...pa.relight,
      preset: targetPreset && targetPreset !== "none" ? targetPreset : "custom",
    };
    seededBaseline.adjustments = seededAdj as PresetPayload["adjustments"];
  }

  const tempSlot: ActivePresetSlot = {
    presetId: preset.id,
    name: preset.name,
    kind: preset.scopes.some((sc) => sc.startsWith("scene.")) ? "scene" : "portrait",
    scopes: preset.scopes,
    strength: clamp(preset.default_strength ?? 1.0, 0, 1.5),
    enabled: true,
    childSafe: effectiveChildSafe,
    baseline: seededBaseline,
    manualDelta: {},
    modified: false,
  };
  const candidate = materializeSlotIntoRecipe(recipe, tempSlot);

  const mergedStrengths: RetouchStrengths = { ...recipe.strength_overrides };
  const payloadStrengths = preset.payload.strengths ?? {};
  for (const key of Object.keys(payloadStrengths) as Array<keyof RetouchStrengths>) {
    if (payloadStrengths[key] !== undefined) {
      (mergedStrengths as unknown as Record<string, unknown>)[key] =
        (candidate.strength_overrides as unknown as Record<string, unknown>)[key];
    }
  }

  const mergedAdj: EditSettings = structuredClone(recipe.adjustments);
  const candAdj = candidate.adjustments as unknown as Record<string, unknown>;
  const mergedAdjRec = mergedAdj as unknown as Record<string, unknown>;
  const scopeSet = new Set(preset.scopes);

  for (const colorBlock of ["color", "subject", "background", "clothing"] as const) {
    const patchBlock = pa[colorBlock];
    if (!isPlain(patchBlock)) continue;
    const targetBlock = (mergedAdj[colorBlock] ? { ...mergedAdj[colorBlock] } : {}) as unknown as Record<string, unknown>;
    const candBlock = candAdj[colorBlock] as Record<string, unknown> | undefined;
    if (!candBlock) continue;
    const hslAllowed = colorBlock === "color" ? scopeSet.has("scene.hsl_grading") : scopeSet.has("scene.regions");
    for (const k of Object.keys(patchBlock)) {
      if (patchBlock[k] === undefined) continue;
      if (k === "hsl" && isPlain(patchBlock.hsl)) {
        if (!hslAllowed) continue;
        const nextHsl = { ...(mergedAdj[colorBlock].hsl ?? {}) } as Record<string, HueBand>;
        for (const hueKey of Object.keys(patchBlock.hsl)) {
          const patchBand = patchBlock.hsl[hueKey];
          if (!isPlain(patchBand)) continue;
          const prevBand = nextHsl[hueKey] ?? { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1 };
          const nextBand: HueBand = {
            hue: prevBand.hue ?? 0,
            saturation: prevBand.saturation ?? 0,
            lightness: prevBand.lightness ?? 0,
            saturation_limit: prevBand.saturation_limit ?? 1,
          };
          const s = tempSlot.strength;
          if (typeof patchBand.hue === "number") {
            nextBand.hue = scaleScalar(0, patchBand.hue, s, 0, -45, 45);
          }
          if (typeof patchBand.saturation === "number") {
            nextBand.saturation = scaleScalar(0, patchBand.saturation, s, 0, -1, 1);
          }
          if (typeof patchBand.lightness === "number") {
            nextBand.lightness = scaleScalar(0, patchBand.lightness, s, 0, -1, 1);
          }
          if (typeof patchBand.saturation_limit === "number") {
            nextBand.saturation_limit = scaleScalar(1, patchBand.saturation_limit, s, 0, 0, 1);
          }
          if (
            Math.abs(nextBand.hue) <= EPSILON &&
            Math.abs(nextBand.saturation) <= EPSILON &&
            Math.abs(nextBand.lightness) <= EPSILON &&
            Math.abs((nextBand.saturation_limit ?? 1) - 1) <= EPSILON
          ) {
            delete nextHsl[hueKey];
          } else {
            nextHsl[hueKey] = nextBand;
          }
        }
        targetBlock.hsl = nextHsl;
      } else if (candBlock[k] !== undefined) {
        targetBlock[k] = structuredClone(candBlock[k]);
      }
    }
    mergedAdjRec[colorBlock] = targetBlock;
  }

  for (const nestedBlock of [
    "color_grading",
    "camera_calibration",
    "defringe",
    "relight",
    "backdrop",
    "detail",
    "restore",
    "facial_details",
  ] as const) {
    const patchBlock = pa[nestedBlock];
    if (!isPlain(patchBlock)) continue;
    const candBlock = candAdj[nestedBlock];
    if (!isPlain(candBlock)) continue;
    const targetBlock = isPlain(mergedAdjRec[nestedBlock])
      ? { ...(mergedAdjRec[nestedBlock] as Record<string, unknown>) }
      : {};
    for (const k of Object.keys(patchBlock)) {
      if (patchBlock[k] === undefined) continue;
      if (
        nestedBlock === "color_grading" &&
        (k === "shadows" || k === "midtones" || k === "highlights") &&
        isPlain(patchBlock[k]) &&
        isPlain(candBlock[k])
      ) {
        const targetWheel = isPlain(targetBlock[k]) ? { ...(targetBlock[k] as Record<string, unknown>) } : {};
        for (const wk of Object.keys(patchBlock[k] as Record<string, unknown>)) {
          if ((patchBlock[k] as Record<string, unknown>)[wk] !== undefined) {
            targetWheel[wk] = (candBlock[k] as Record<string, unknown>)[wk];
          }
        }
        targetBlock[k] = targetWheel;
      } else if (
        nestedBlock === "facial_details" &&
        (k === "flyaway_removal" || k === "outer_flyaway_removal" || k === "teeth_whitening" || k === "catchlight") &&
        isPlain(patchBlock[k]) &&
        isPlain(candBlock[k])
      ) {
        const pMod = patchBlock[k] as Record<string, unknown>;
        const cMod = candBlock[k] as Record<string, unknown>;
        const targetMod: Record<string, unknown> = isPlain(targetBlock[k])
          ? { ...(targetBlock[k] as Record<string, unknown>) }
          : { enabled: false, strength: 0 };
        for (const mk of Object.keys(pMod)) {
          if (pMod[mk] !== undefined) {
            targetMod[mk] = cMod[mk];
          }
        }
        if (
          !("enabled" in pMod) &&
          "strength" in pMod &&
          scopeSet.has("portrait.wrinkle_detail") &&
          Number(cMod.strength ?? 0) > EPSILON
        ) {
          targetMod.enabled = Boolean(cMod.enabled);
        }
        targetBlock[k] = targetMod;
      } else if (candBlock[k] !== undefined) {
        targetBlock[k] = structuredClone(candBlock[k]);
      }
    }
    if (
      nestedBlock === "restore" &&
      !("face_restore_enabled" in patchBlock) &&
      "face_restore_strength" in patchBlock &&
      scopeSet.has("scene.detail_effects") &&
      Number(candBlock.face_restore_strength ?? 0) > EPSILON
    ) {
      targetBlock.face_restore_enabled = Boolean(candBlock.face_restore_enabled);
    }
    if (nestedBlock === "relight" && scopeSet.has("scene.lighting_backdrop")) {
      if (
        !("preset" in patchBlock) &&
        (!targetBlock.preset || targetBlock.preset === "none") &&
        isRelightEffective(candBlock as unknown as RelightSettings, EPSILON)
      ) {
        targetBlock.preset = candBlock.preset;
      }
      if ("preset" in patchBlock && candBlock.preset !== "custom") {
        if (!("key_light" in patchBlock)) {
          delete targetBlock.key_light;
        }
        if (!("rim_light" in patchBlock)) {
          delete targetBlock.rim_light;
        }
      }
    }
    mergedAdjRec[nestedBlock] = targetBlock;
  }

  if ("ai_skin" in pa) {
    if (candAdj.ai_skin !== undefined) {
      mergedAdj.ai_skin = candAdj.ai_skin as number;
    } else {
      delete mergedAdj.ai_skin;
    }
  }

  for (const scalarKey of [
    "background_blur",
    "background_blur_mode",
    "depth_focal_plane",
    "depth_auto_focus",
    "depth_aperture",
    "dehaze",
    "vignette_amount",
    "vignette_midpoint",
    "vignette_feather",
  ] as const) {
    if (scalarKey in pa && pa[scalarKey] !== undefined && candAdj[scalarKey] !== undefined) {
      mergedAdjRec[scalarKey] = candAdj[scalarKey];
    }
  }

  if (("lut" in pa && pa.lut !== undefined) || preset.payload.lut_bundle !== undefined) {
    mergedAdj.lut = candidate.adjustments.lut ? structuredClone(candidate.adjustments.lut) : null;
  }

  const patched = enforceChildSafeOnRecipe(
    normalizeRecipe({
      ...recipe,
      preset: effectiveChildSafe ? "child_safe" : recipe.preset,
      strength_overrides: mergedStrengths,
      adjustments: mergedAdj,
    }),
    effectiveChildSafe,
  );
  const reconciledStack = reconcileManualEdit(recipe, patched, stack);
  const finalStack =
    effectiveChildSafe && reconciledStack.portrait && !reconciledStack.portrait.childSafe
      ? { ...reconciledStack, portrait: { ...reconciledStack.portrait, childSafe: true } }
      : reconciledStack;
  return {
    recipe: patched,
    stack: finalStack,
    ...presetAction("presetStack.fineAdjustment", preset),
  };
}

function pruneRedundantSlotDeltas(slot: ActivePresetSlot): ActivePresetSlot {
  const s = slot.enabled ? clamp(slot.strength, 0, 1.5) : 0;
  if (s <= 0 || Object.keys(slot.manualDelta).length === 0) return slot;
  const deltas: Record<string, DeltaValue> = { ...slot.manualDelta };
  const baseStrengths = slot.baseline.strengths ?? {};
  const baseAdj = slot.baseline.adjustments ?? {};
  const neutralS = neutralRetouchStrengths();
  const scopeSet = new Set(slot.scopes);
  let pruned = false;

  for (const scope of slot.scopes) {
    for (const field of SCOPE_STRENGTH_FIELDS[scope]) {
      const key = `s.${field}`;
      if (!(key in deltas)) continue;
      if (BOOL_STRENGTH_FIELDS.has(field)) {
        const bBool = typeof baseStrengths[field] === "boolean"
          ? baseStrengths[field]
          : Boolean(neutralS[field]);
        if (deltas[key] === bBool) {
          delete deltas[key];
          pruned = true;
        }
      } else if (ENUM_STRENGTH_FIELDS.has(field)) {
        const bEnum = typeof baseStrengths[field] === "string"
          ? baseStrengths[field]
          : String(neutralS[field]);
        if (deltas[key] === bEnum) {
          delete deltas[key];
          pruned = true;
        }
      }
    }
  }

  if (scopeSet.has("portrait.skin") && "a.ai_skin" in deltas) {
    const hasBaseAiSkin = typeof baseAdj.ai_skin === "number" && Number.isFinite(baseAdj.ai_skin);
    if (
      (deltas["a.ai_skin"] === null && !hasBaseAiSkin) ||
      (typeof deltas["a.ai_skin"] === "number" && Math.abs(deltas["a.ai_skin"]) <= EPSILON && hasBaseAiSkin)
    ) {
      delete deltas["a.ai_skin"];
      pruned = true;
    }
  }

  if (scopeSet.has("portrait.wrinkle_detail")) {
    const bFd = baseAdj.facial_details ?? neutralFacialDetailsBlock();
    for (const key of ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const) {
      const enKey = `a.facial_details.${key}.enabled`;
      if (!(enKey in deltas)) continue;
      const bMod = bFd[key] ?? { enabled: false, strength: 0 };
      const bStr = bMod.enabled ? bMod.strength : 0;
      const dStr = typeof deltas[`a.facial_details.${key}.strength`] === "number"
        ? (deltas[`a.facial_details.${key}.strength`] as number)
        : 0;
      const effStr = scaleScalar(0, bStr, s, dStr, 0, 1);
      const autoEn = (bMod.enabled && s > 0) || effStr > EPSILON;
      if (deltas[enKey] === autoEn) {
        delete deltas[enKey];
        pruned = true;
      }
    }
  }

  if (scopeSet.has("scene.lut") && "a.lut.asset_id" in deltas) {
    const bLut = baseAdj.lut ?? (slot.baseline.lut_bundle
      ? { asset_id: slot.baseline.lut_bundle.asset_id, strength: slot.baseline.lut_bundle.strength }
      : null);
    if (deltas["a.lut.asset_id"] === (bLut?.asset_id ?? null)) {
      delete deltas["a.lut.asset_id"];
      pruned = true;
    }
  }

  if (scopeSet.has("scene.lighting_backdrop")) {
    const bRelPreset = baseAdj.relight?.preset ?? "none";
    if ("a.relight.preset" in deltas && deltas["a.relight.preset"] === bRelPreset) {
      delete deltas["a.relight.preset"];
      pruned = true;
    }
    const effRelPreset = typeof deltas["a.relight.preset"] === "string"
      ? deltas["a.relight.preset"]
      : bRelPreset;
    if (effRelPreset === bRelPreset) {
      for (const lightKey of ["key_light", "rim_light"] as const) {
        const key = `a.relight.${lightKey}`;
        if (key in deltas && JSON.stringify(deltas[key]) === JSON.stringify(baseAdj.relight?.[lightKey] ?? null)) {
          delete deltas[key];
          pruned = true;
        }
      }
    }
    const bBdMode = baseAdj.backdrop?.replace_mode ?? "none";
    if ("a.backdrop.replace_mode" in deltas && deltas["a.backdrop.replace_mode"] === bBdMode) {
      delete deltas["a.backdrop.replace_mode"];
      pruned = true;
    }
  }

  if (scopeSet.has("scene.detail_effects")) {
    const bResMode = baseAdj.restore?.mode ?? "off";
    if ("a.restore.mode" in deltas && deltas["a.restore.mode"] === bResMode) {
      delete deltas["a.restore.mode"];
      pruned = true;
    }
    const bFaceRestoreEn = Boolean(baseAdj.restore?.face_restore_enabled);
    if ("a.restore.face_restore_enabled" in deltas && deltas["a.restore.face_restore_enabled"] === bFaceRestoreEn) {
      delete deltas["a.restore.face_restore_enabled"];
      pruned = true;
    }
  }

  if (!pruned) return slot;
  return {
    ...slot,
    manualDelta: deltas,
    modified: Object.keys(deltas).length > 0,
  };
}

export function setPresetSlotStrength(
  recipe: WorkbenchRecipe,
  stack: PresetStackState,
  slotKind: "portrait" | "scene",
  strength: number,
): { recipe: WorkbenchRecipe; stack: PresetStackState } {
  const existing = stack[slotKind];
  if (!existing) return { recipe, stack };
  const clamped = round4(clamp(strength, 0, 1.5));
  const updatedSlot = pruneRedundantSlotDeltas({ ...existing, strength: clamped });
  const nextRecipe = materializeSlotIntoRecipe(recipe, updatedSlot);
  return {
    recipe: nextRecipe,
    stack: { ...stack, [slotKind]: updatedSlot },
  };
}

export function togglePresetSlotEnabled(
  recipe: WorkbenchRecipe,
  stack: PresetStackState,
  slotKind: "portrait" | "scene",
  enabled: boolean,
): { recipe: WorkbenchRecipe; stack: PresetStackState } {
  const existing = stack[slotKind];
  if (!existing || existing.enabled === enabled) return { recipe, stack };
  const updatedSlot = pruneRedundantSlotDeltas({ ...existing, enabled });
  const nextRecipe = materializeSlotIntoRecipe(recipe, updatedSlot);
  return {
    recipe: nextRecipe,
    stack: { ...stack, [slotKind]: updatedSlot },
  };
}

export function resetPresetSlotToBaseline(
  recipe: WorkbenchRecipe,
  stack: PresetStackState,
  slotKind: "portrait" | "scene",
): { recipe: WorkbenchRecipe; stack: PresetStackState } {
  const existing = stack[slotKind];
  if (!existing) return { recipe, stack };
  const clearedSlot: ActivePresetSlot = {
    ...existing,
    manualDelta: {},
    modified: false,
  };
  const nextRecipe = materializeSlotIntoRecipe(recipe, clearedSlot);
  return {
    recipe: nextRecipe,
    stack: { ...stack, [slotKind]: clearedSlot },
  };
}

export function clearPresetSlot(
  recipe: WorkbenchRecipe,
  stack: PresetStackState,
  slotKind: "portrait" | "scene",
): { recipe: WorkbenchRecipe; stack: PresetStackState } {
  const existing = stack[slotKind];
  if (!existing) return { recipe, stack };
  let nextRecipe = resetScopesToNeutral(recipe, existing.scopes);
  if (slotKind === "portrait" && nextRecipe.preset === "child_safe") {
    nextRecipe = { ...nextRecipe, preset: "natural_portrait" };
  }
  return {
    recipe: nextRecipe,
    stack: { ...stack, [slotKind]: null },
  };
}

function updateScalarDelta(
  deltas: Record<string, DeltaValue>,
  key: string,
  prevVal: number,
  nextVal: number,
  neutral: number,
  baseline: number,
  s: number,
  min: number,
  max: number,
): boolean {
  if (Math.abs(prevVal - nextVal) <= EPSILON) return false;
  const baseEffective = clamp(neutral + (baseline - neutral) * s, min, max);
  const d = round4(nextVal - baseEffective);
  if (Math.abs(d) <= EPSILON) {
    delete deltas[key];
  } else {
    deltas[key] = d;
  }
  return true;
}

function reconcileColorBlockDeltas(
  prevColor: ColorAdjustments,
  nextColor: ColorAdjustments,
  baseColor: Partial<ColorAdjustments> | undefined,
  s: number,
  prefix: string,
  includeTone: boolean,
  includeHsl: boolean,
  deltas: Record<string, DeltaValue>,
): boolean {
  let changed = false;
  if (includeTone) {
    for (const { key, min, max, neutral } of COLOR_SCALAR_BOUNDS) {
      const bVal = typeof baseColor?.[key] === "number" ? (baseColor[key] as number) : neutral;
      if (updateScalarDelta(deltas, `${prefix}.${key}`, prevColor[key], nextColor[key], neutral, bVal, s, min, max)) {
        changed = true;
      }
    }
    for (const curveKey of CURVE_KEYS) {
      const pc = prevColor[curveKey] ?? IDENTITY_CURVE;
      const nc = nextColor[curveKey] ?? IDENTITY_CURVE;
      const diff = pc.some((v, idx) => Math.abs(v - nc[idx]) > EPSILON);
      if (!diff) continue;
      changed = true;
      const bc = (baseColor?.[curveKey] as ToneCurve | undefined) ?? IDENTITY_CURVE;
      const dCurve = nc.map((v, idx) =>
        round4(v - clamp(IDENTITY_CURVE[idx] + (bc[idx] - IDENTITY_CURVE[idx]) * s, 0, 1)),
      );
      if (dCurve.every((v) => Math.abs(v) <= EPSILON)) {
        delete deltas[`${prefix}.${curveKey}`];
      } else {
        deltas[`${prefix}.${curveKey}`] = dCurve;
      }
    }
  }
  if (includeHsl) {
    for (const hue of HUES) {
      const ph = prevColor.hsl?.[hue];
      const nh = nextColor.hsl?.[hue];
      const bh = baseColor?.hsl?.[hue];
      const fields: ReadonlyArray<{ k: keyof HueBand; neutral: number; min: number; max: number }> = [
        { k: "hue", neutral: 0, min: -45, max: 45 },
        { k: "saturation", neutral: 0, min: -1, max: 1 },
        { k: "lightness", neutral: 0, min: -1, max: 1 },
        { k: "saturation_limit", neutral: 1, min: 0, max: 1 },
      ];
      for (const { k, neutral, min, max } of fields) {
        const pv = ph?.[k] ?? neutral;
        const nv = nh?.[k] ?? neutral;
        const bv = bh?.[k] ?? neutral;
        if (updateScalarDelta(deltas, `${prefix}.hsl.${hue}.${k}`, pv, nv, neutral, bv, s, min, max)) {
          changed = true;
        }
      }
    }
  }
  return changed;
}

function reconcileSlotManualEdit(
  prevRecipe: WorkbenchRecipe,
  nextRecipe: WorkbenchRecipe,
  slot: ActivePresetSlot,
): ActivePresetSlot {
  const s = slot.enabled ? clamp(slot.strength, 0, 1.5) : 0;
  const deltas: Record<string, DeltaValue> = { ...slot.manualDelta };
  const baseStrengths = slot.baseline.strengths ?? {};
  const baseAdj = slot.baseline.adjustments ?? {};
  const neutralS = neutralRetouchStrengths();
  const scopeSet = new Set(slot.scopes);
  let changed = false;

  const childSafeActive = Boolean(slot.childSafe || nextRecipe.preset === "child_safe");

  const syncScalarWithReset = (
    key: string,
    prevVal: number,
    nextVal: number,
    neutralVal: number,
    baseVal: number,
    forceRecompute: boolean,
    min: number,
    max: number,
  ): boolean => {
    if (!forceRecompute) {
      return updateScalarDelta(deltas, key, prevVal, nextVal, neutralVal, baseVal, s, min, max);
    }
    const expected = clamp(neutralVal + (baseVal - neutralVal) * s, min, max);
    const delta = round4(nextVal - expected);
    if (Math.abs(delta) <= EPSILON) {
      if (key in deltas) {
        delete deltas[key];
        return true;
      }
      return false;
    }
    if (deltas[key] === delta) return false;
    deltas[key] = delta;
    return true;
  };

  for (const scope of slot.scopes) {
    for (const field of SCOPE_STRENGTH_FIELDS[scope]) {
      const deltaKey = `s.${field}`;
      if (
        childSafeActive &&
        (field === "allow_liquify" ||
          field === "allow_face_reshape" ||
          field === "allow_body_reshape" ||
          field === "contact_lens_shade" ||
          CHILD_SAFE_LOCKED_FIELD_SET.has(field))
      ) {
        if (deltaKey in deltas) {
          delete deltas[deltaKey];
          changed = true;
        }
        continue;
      }
      const pv = prevRecipe.strength_overrides[field];
      const rawNv = nextRecipe.strength_overrides[field];
      const childSafeCap = childSafeActive
        ? CHILD_SAFE_MAX_BY_FIELD[field as keyof typeof CHILD_SAFE_MAX_BY_FIELD]
        : undefined;
      const nv =
        typeof rawNv === "number" && childSafeCap !== undefined
          ? Math.min(rawNv, childSafeCap)
          : rawNv;
      if (pv === nv) continue;
      const baseVal = baseStrengths[field];
      const neutralVal = neutralS[field];

      if (BOOL_STRENGTH_FIELDS.has(field)) {
        changed = true;
        const effBase = s > 0 ? (typeof baseVal === "boolean" ? baseVal : Boolean(neutralVal)) : false;
        if (nv === effBase) delete deltas[deltaKey];
        else deltas[deltaKey] = Boolean(nv);
      } else if (ENUM_STRENGTH_FIELDS.has(field)) {
        changed = true;
        const effBase = typeof baseVal === "string" ? baseVal : String(neutralVal);
        if (nv === effBase) delete deltas[deltaKey];
        else deltas[deltaKey] = String(nv);
      } else if (typeof pv === "number" && typeof nv === "number") {
        const { min, max, neutral } = strengthBounds(field);
        const effMax = childSafeCap !== undefined ? Math.min(max, childSafeCap) : max;
        const bNum = typeof baseVal === "number" ? baseVal : neutral;
        if (updateScalarDelta(deltas, deltaKey, pv, nv, neutral, bNum, s, min, effMax)) {
          changed = true;
        }
      }
    }
  }

  if (scopeSet.has("portrait.skin")) {
    if (childSafeActive) {
      if ("a.ai_skin" in deltas) {
        delete deltas["a.ai_skin"];
        changed = true;
      }
    } else {
      const pHas = typeof prevRecipe.adjustments.ai_skin === "number" && Number.isFinite(prevRecipe.adjustments.ai_skin);
      const nHas = typeof nextRecipe.adjustments.ai_skin === "number" && Number.isFinite(nextRecipe.adjustments.ai_skin);
      const pVal = pHas ? clamp(prevRecipe.adjustments.ai_skin as number, 0, 100) : 0;
      const nVal = nHas ? clamp(nextRecipe.adjustments.ai_skin as number, 0, 100) : 0;
      const bHas = typeof baseAdj.ai_skin === "number" && Number.isFinite(baseAdj.ai_skin);
      const bVal = bHas ? clamp(baseAdj.ai_skin as number, 0, 100) : 0;
      if (pHas !== nHas || Math.abs(pVal - nVal) > EPSILON) {
        changed = true;
        const effBaseActive = bHas && s > 0;
        if (!nHas) {
          if (effBaseActive) {
            deltas["a.ai_skin"] = null;
          } else {
            delete deltas["a.ai_skin"];
          }
        } else {
          const expected = clamp(bVal * s, 0, 100);
          const d = round4(nVal - expected);
          if (Math.abs(d) <= EPSILON && effBaseActive) {
            delete deltas["a.ai_skin"];
          } else {
            deltas["a.ai_skin"] = d;
          }
        }
      }
    }
  }

  if (scopeSet.has("portrait.wrinkle_detail")) {
    const pFd = prevRecipe.adjustments.facial_details;
    const nFd = nextRecipe.adjustments.facial_details;
    const bFd = baseAdj.facial_details ?? neutralFacialDetailsBlock();
    for (const key of ["flyaway_removal", "outer_flyaway_removal", "teeth_whitening", "catchlight"] as const) {
      const effMax = childSafeActive && key === "outer_flyaway_removal" ? CHILD_SAFE_MAX_OUTER_FLYAWAY : 1;
      const bMod = bFd[key] ?? { enabled: false, strength: 0 };
      const bStr = bMod.enabled ? bMod.strength : 0;
      const strKey = `a.facial_details.${key}.strength`;
      const enKey = `a.facial_details.${key}.enabled`;
      const prevStr = Math.min(pFd[key].strength, effMax);
      const nextStr = Math.min(nFd[key].strength, effMax);
      const enChanged = pFd[key].enabled !== nFd[key].enabled;
      const strDiff = Math.abs(prevStr - nextStr) > EPSILON;
      if (!enChanged && !strDiff) continue;
      changed = true;
      if (!nFd[key].enabled && !(bMod.enabled && s > 0)) {
        delete deltas[strKey];
        delete deltas[enKey];
        continue;
      }
      const nextDeltaStr = round4(nextStr - clamp(bStr * s, 0, effMax));
      if (Math.abs(nextDeltaStr) <= EPSILON) delete deltas[strKey];
      else deltas[strKey] = nextDeltaStr;
      const nextDStr = typeof deltas[strKey] === "number" ? (deltas[strKey] as number) : 0;
      const nextEffStr = scaleScalar(0, bStr, s, nextDStr, 0, effMax);
      const autoEn = (bMod.enabled && s > 0) || nextEffStr > EPSILON;
      if (nFd[key].enabled === autoEn) delete deltas[enKey];
      else deltas[enKey] = nFd[key].enabled;
    }
    const catchlightEnChanged = pFd.catchlight.enabled !== nFd.catchlight.enabled;
    const catchlightStyleChanged = pFd.catchlight_style !== nFd.catchlight_style;
    if (catchlightEnChanged || catchlightStyleChanged) {
      const catchlightActive = nFd.catchlight.enabled || Boolean(bFd.catchlight?.enabled && s > 0);
      if (!catchlightActive) {
        if ("a.facial_details.catchlight_style" in deltas) {
          delete deltas["a.facial_details.catchlight_style"];
          changed = true;
        }
      } else {
        const bStyle = bFd.catchlight_style ?? "natural";
        const nextStyle = nFd.catchlight_style ?? "natural";
        if (nextStyle === bStyle) {
          if ("a.facial_details.catchlight_style" in deltas) {
            delete deltas["a.facial_details.catchlight_style"];
            changed = true;
          }
        } else if (deltas["a.facial_details.catchlight_style"] !== nextStyle) {
          deltas["a.facial_details.catchlight_style"] = nextStyle;
          changed = true;
        }
      }
    }
  }

  if (scopeSet.has("scene.tone_color") || scopeSet.has("scene.hsl_grading")) {
    if (
      reconcileColorBlockDeltas(
        prevRecipe.adjustments.color,
        nextRecipe.adjustments.color,
        baseAdj.color,
        s,
        "a.color",
        scopeSet.has("scene.tone_color"),
        scopeSet.has("scene.hsl_grading"),
        deltas,
      )
    ) {
      changed = true;
    }
  }

  if (scopeSet.has("scene.hsl_grading")) {
    const pCg = prevRecipe.adjustments.color_grading ?? defaultColorGrading();
    const nCg = nextRecipe.adjustments.color_grading ?? defaultColorGrading();
    const bCg = baseAdj.color_grading ?? defaultColorGrading();
    const normalizeHueDeg = (h: number) => ((round4(h) % 360) + 360) % 360;
    const hueAngleDiff = (a: number, b: number) => {
      const d = Math.abs(normalizeHueDeg(a) - normalizeHueDeg(b));
      return Math.min(d, 360 - d);
    };
    for (const wheel of ["shadows", "midtones", "highlights"] as const) {
      const bw = { ...defaultColorGrading()[wheel], ...(bCg[wheel] ?? {}) };
      const satChanged = Math.abs(pCg[wheel].saturation - nCg[wheel].saturation) > EPSILON;
      const hueChanged = hueAngleDiff(pCg[wheel].hue, nCg[wheel].hue) > EPSILON;
      if (satChanged || hueChanged) {
        const wheelNeutralSat = nCg[wheel].saturation <= EPSILON;
        if (wheelNeutralSat) {
          if (`a.color_grading.${wheel}.hue` in deltas) {
            delete deltas[`a.color_grading.${wheel}.hue`];
            changed = true;
          }
        } else {
          const nextHue = normalizeHueDeg(nCg[wheel].hue);
          if (hueAngleDiff(nextHue, bw.hue) <= EPSILON) {
            if (`a.color_grading.${wheel}.hue` in deltas) {
              delete deltas[`a.color_grading.${wheel}.hue`];
              changed = true;
            }
          } else if (deltas[`a.color_grading.${wheel}.hue`] !== nextHue) {
            deltas[`a.color_grading.${wheel}.hue`] = nextHue;
            changed = true;
          }
        }
      }
      if (updateScalarDelta(deltas, `a.color_grading.${wheel}.saturation`, pCg[wheel].saturation, nCg[wheel].saturation, 0, bw.saturation, s, 0, 100)) {
        changed = true;
      }
      if (updateScalarDelta(deltas, `a.color_grading.${wheel}.luminance`, pCg[wheel].luminance, nCg[wheel].luminance, 0, bw.luminance, s, -100, 100)) {
        changed = true;
      }
    }
    if (updateScalarDelta(deltas, "a.color_grading.blending", pCg.blending, nCg.blending, 50, bCg.blending ?? 50, s, 0, 100)) changed = true;
    if (updateScalarDelta(deltas, "a.color_grading.balance", pCg.balance, nCg.balance, 0, bCg.balance ?? 0, s, -100, 100)) changed = true;

    const pCal = prevRecipe.adjustments.camera_calibration ?? defaultCameraCalibration();
    const nCal = nextRecipe.adjustments.camera_calibration ?? defaultCameraCalibration();
    const bCal = { ...defaultCameraCalibration(), ...(baseAdj.camera_calibration ?? {}) };
    for (const calKey of [
      "shadow_tint",
      "red_hue",
      "red_saturation",
      "green_hue",
      "green_saturation",
      "blue_hue",
      "blue_saturation",
    ] as const) {
      if (updateScalarDelta(deltas, `a.camera_calibration.${calKey}`, pCal[calKey], nCal[calKey], 0, bCal[calKey], s, -100, 100)) {
        changed = true;
      }
    }

    const defDef = defaultDefringe();
    const pDef = prevRecipe.adjustments.defringe ?? defDef;
    const nDef = nextRecipe.adjustments.defringe ?? defDef;
    const bDef = { ...defDef, ...(baseAdj.defringe ?? {}) };
    const purpleAmtChanged = updateScalarDelta(deltas, "a.defringe.purple_amount", pDef.purple_amount, nDef.purple_amount, 0, bDef.purple_amount, s, 0, 100);
    if (purpleAmtChanged) changed = true;
    const purpleHueChanged =
      Math.abs(pDef.purple_hue_low - nDef.purple_hue_low) > EPSILON ||
      Math.abs(pDef.purple_hue_high - nDef.purple_hue_high) > EPSILON;
    if (purpleAmtChanged || purpleHueChanged) {
      if (nDef.purple_amount <= EPSILON && bDef.purple_amount * s <= EPSILON) {
        if ("a.defringe.purple_hue_low" in deltas) {
          delete deltas["a.defringe.purple_hue_low"];
          changed = true;
        }
        if ("a.defringe.purple_hue_high" in deltas) {
          delete deltas["a.defringe.purple_hue_high"];
          changed = true;
        }
      } else {
        if (syncScalarWithReset("a.defringe.purple_hue_low", pDef.purple_hue_low, nDef.purple_hue_low, defDef.purple_hue_low, bDef.purple_hue_low, purpleAmtChanged, 0, 360)) changed = true;
        if (syncScalarWithReset("a.defringe.purple_hue_high", pDef.purple_hue_high, nDef.purple_hue_high, defDef.purple_hue_high, bDef.purple_hue_high, purpleAmtChanged, 0, 360)) changed = true;
      }
    }
    const greenAmtChanged = updateScalarDelta(deltas, "a.defringe.green_amount", pDef.green_amount, nDef.green_amount, 0, bDef.green_amount, s, 0, 100);
    if (greenAmtChanged) changed = true;
    const greenHueChanged =
      Math.abs(pDef.green_hue_low - nDef.green_hue_low) > EPSILON ||
      Math.abs(pDef.green_hue_high - nDef.green_hue_high) > EPSILON;
    if (greenAmtChanged || greenHueChanged) {
      if (nDef.green_amount <= EPSILON && bDef.green_amount * s <= EPSILON) {
        if ("a.defringe.green_hue_low" in deltas) {
          delete deltas["a.defringe.green_hue_low"];
          changed = true;
        }
        if ("a.defringe.green_hue_high" in deltas) {
          delete deltas["a.defringe.green_hue_high"];
          changed = true;
        }
      } else {
        if (syncScalarWithReset("a.defringe.green_hue_low", pDef.green_hue_low, nDef.green_hue_low, defDef.green_hue_low, bDef.green_hue_low, greenAmtChanged, 0, 360)) changed = true;
        if (syncScalarWithReset("a.defringe.green_hue_high", pDef.green_hue_high, nDef.green_hue_high, defDef.green_hue_high, bDef.green_hue_high, greenAmtChanged, 0, 360)) changed = true;
      }
    }
  }

  if (scopeSet.has("scene.regions")) {
    for (const region of ["subject", "background", "clothing"] as const) {
      if (
        reconcileColorBlockDeltas(
          prevRecipe.adjustments[region],
          nextRecipe.adjustments[region],
          baseAdj[region],
          s,
          `a.${region}`,
          true,
          true,
          deltas,
        )
      ) {
        changed = true;
      }
    }
  }

  if (scopeSet.has("scene.lighting_backdrop")) {
    const defRel = defaultRelightSettings();
    const pRel = prevRecipe.adjustments.relight ?? defRel;
    const nRel = nextRecipe.adjustments.relight ?? defRel;
    const bRel = { ...defRel, ...(baseAdj.relight ?? {}) };
    const baseRelPreset = bRel.preset ?? "none";
    const presetChanged = pRel.preset !== nRel.preset;
    const relightTouched =
      presetChanged ||
      Math.abs(pRel.strength - nRel.strength) > EPSILON ||
      Math.abs(pRel.warmth - nRel.warmth) > EPSILON ||
      Math.abs(pRel.shadow_lift - nRel.shadow_lift) > EPSILON ||
      Math.abs(pRel.preserve_background - nRel.preserve_background) > EPSILON ||
      Math.abs((pRel.ambient_dim ?? 0) - (nRel.ambient_dim ?? 0)) > EPSILON ||
      Math.abs((pRel.shadow_contrast ?? 35) - (nRel.shadow_contrast ?? 35)) > EPSILON ||
      JSON.stringify(pRel.key_light ?? null) !== JSON.stringify(nRel.key_light ?? null) ||
      JSON.stringify(pRel.rim_light ?? null) !== JSON.stringify(nRel.rim_light ?? null);
    if (relightTouched) {
      const relightInactive = nRel.preset === "none" && (baseRelPreset === "none" || s === 0);
      if (relightInactive) {
        for (const relKey of [
          "a.relight.preset",
          "a.relight.strength",
          "a.relight.warmth",
          "a.relight.shadow_lift",
          "a.relight.preserve_background",
          "a.relight.ambient_dim",
          "a.relight.shadow_contrast",
          "a.relight.key_light",
          "a.relight.rim_light",
        ]) {
          if (relKey in deltas) {
            delete deltas[relKey];
            changed = true;
          }
        }
      } else {
        if (presetChanged) {
          changed = true;
          const effPreset = s > 0 ? baseRelPreset : "none";
          if (nRel.preset === effPreset) delete deltas["a.relight.preset"];
          else deltas["a.relight.preset"] = nRel.preset;
        }
        const sameRelPreset = nRel.preset === baseRelPreset;
        const effBaseRel = sameRelPreset ? bRel : defRel;
        if (syncScalarWithReset("a.relight.strength", pRel.strength, nRel.strength, 0, effBaseRel.strength, presetChanged, 0, 100)) changed = true;
        if (syncScalarWithReset("a.relight.warmth", pRel.warmth, nRel.warmth, 0, effBaseRel.warmth, presetChanged, -100, 100)) changed = true;
        if (syncScalarWithReset("a.relight.shadow_lift", pRel.shadow_lift, nRel.shadow_lift, 0, effBaseRel.shadow_lift, presetChanged, 0, 100)) changed = true;
        if (syncScalarWithReset("a.relight.preserve_background", pRel.preserve_background, nRel.preserve_background, 85, effBaseRel.preserve_background, presetChanged, 0, 100)) changed = true;
        if (syncScalarWithReset("a.relight.ambient_dim", pRel.ambient_dim ?? 0, nRel.ambient_dim ?? 0, 0, effBaseRel.ambient_dim ?? 0, presetChanged, 0, 100)) changed = true;
        if (syncScalarWithReset("a.relight.shadow_contrast", pRel.shadow_contrast ?? 35, nRel.shadow_contrast ?? 35, 35, effBaseRel.shadow_contrast ?? 35, presetChanged, 0, 100)) changed = true;
        for (const lightKey of ["key_light", "rim_light"] as const) {
          const prevLight = pRel[lightKey] ?? null;
          const nextLight = nRel[lightKey] ?? null;
          const effBaseLight = sameRelPreset && nRel.preset !== "none" ? (bRel[lightKey] ?? null) : null;
          if (presetChanged || JSON.stringify(prevLight) !== JSON.stringify(nextLight)) {
            changed = true;
            if (JSON.stringify(nextLight) === JSON.stringify(effBaseLight)) {
              delete deltas[`a.relight.${lightKey}`];
            } else {
              deltas[`a.relight.${lightKey}`] = nextLight ? structuredClone(nextLight) : null;
            }
          }
        }
      }
    }

    const pBd = prevRecipe.adjustments.backdrop ?? defaultBackdropSettings();
    const nBd = nextRecipe.adjustments.backdrop ?? defaultBackdropSettings();
    const bBd = { ...defaultBackdropSettings(), ...(baseAdj.backdrop ?? {}) };
    if (updateScalarDelta(deltas, "a.backdrop.cleanup_strength", pBd.cleanup_strength, nBd.cleanup_strength, 0, bBd.cleanup_strength, s, 0, 1)) changed = true;
    if (updateScalarDelta(deltas, "a.backdrop.edge_extend", pBd.edge_extend ?? 0, nBd.edge_extend ?? 0, 0, bBd.edge_extend ?? 0, s, 0, 1)) changed = true;
    const replaceModeChanged = pBd.replace_mode !== nBd.replace_mode;
    const replaceTouched =
      replaceModeChanged ||
      pBd.replace_color !== nBd.replace_color ||
      Math.abs(pBd.gradient_edge_darken - nBd.gradient_edge_darken) > EPSILON ||
      Math.abs(pBd.decontaminate_edges - nBd.decontaminate_edges) > EPSILON ||
      Math.abs(pBd.edge_match_strength - nBd.edge_match_strength) > EPSILON;
    if (replaceTouched) {
      const replaceInactive = nBd.replace_mode === "none" && (bBd.replace_mode === "none" || s === 0);
      if (replaceInactive) {
        for (const bdKey of [
          "a.backdrop.replace_mode",
          "a.backdrop.replace_color",
          "a.backdrop.gradient_edge_darken",
          "a.backdrop.decontaminate_edges",
          "a.backdrop.edge_match_strength",
        ]) {
          if (bdKey in deltas) {
            delete deltas[bdKey];
            changed = true;
          }
        }
      } else {
        if (replaceModeChanged) {
          changed = true;
          if (nBd.replace_mode === (s > 0 ? bBd.replace_mode : "none")) delete deltas["a.backdrop.replace_mode"];
          else deltas["a.backdrop.replace_mode"] = nBd.replace_mode;
        }
        if (replaceModeChanged || pBd.replace_color !== nBd.replace_color) {
          if (nBd.replace_color === bBd.replace_color) {
            if ("a.backdrop.replace_color" in deltas) {
              delete deltas["a.backdrop.replace_color"];
              changed = true;
            }
          } else if (deltas["a.backdrop.replace_color"] !== nBd.replace_color) {
            deltas["a.backdrop.replace_color"] = nBd.replace_color;
            changed = true;
          }
        }
        if (syncScalarWithReset("a.backdrop.gradient_edge_darken", pBd.gradient_edge_darken, nBd.gradient_edge_darken, 0.25, bBd.gradient_edge_darken, replaceModeChanged, 0, 1)) changed = true;
        if (syncScalarWithReset("a.backdrop.decontaminate_edges", pBd.decontaminate_edges, nBd.decontaminate_edges, 0.65, bBd.decontaminate_edges, replaceModeChanged, 0, 1)) changed = true;
        if (syncScalarWithReset("a.backdrop.edge_match_strength", pBd.edge_match_strength, nBd.edge_match_strength, 0.3, bBd.edge_match_strength, replaceModeChanged, 0, 1)) changed = true;
      }
    }
    if (updateScalarDelta(deltas, "a.background_blur", prevRecipe.adjustments.background_blur, nextRecipe.adjustments.background_blur, 0, baseAdj.background_blur ?? 0, s, 0, 1)) {
      changed = true;
    }
    if (prevRecipe.adjustments.background_blur_mode !== nextRecipe.adjustments.background_blur_mode) {
      changed = true;
      const bMode = baseAdj.background_blur_mode ?? "depth_3d";
      if (nextRecipe.adjustments.background_blur_mode === bMode) delete deltas["a.background_blur_mode"];
      else if (nextRecipe.adjustments.background_blur_mode) deltas["a.background_blur_mode"] = nextRecipe.adjustments.background_blur_mode;
    }
    if (updateScalarDelta(deltas, "a.depth_focal_plane", prevRecipe.adjustments.depth_focal_plane ?? 0.78, nextRecipe.adjustments.depth_focal_plane ?? 0.78, 0.78, baseAdj.depth_focal_plane ?? 0.78, s, 0, 1)) changed = true;
    if ((prevRecipe.adjustments.depth_auto_focus ?? true) !== (nextRecipe.adjustments.depth_auto_focus ?? true)) {
      changed = true;
      const bAuto = baseAdj.depth_auto_focus ?? true;
      if ((nextRecipe.adjustments.depth_auto_focus ?? true) === bAuto) delete deltas["a.depth_auto_focus"];
      else deltas["a.depth_auto_focus"] = nextRecipe.adjustments.depth_auto_focus ?? true;
    }
    if (updateScalarDelta(deltas, "a.depth_aperture", prevRecipe.adjustments.depth_aperture ?? 0.65, nextRecipe.adjustments.depth_aperture ?? 0.65, 0.65, baseAdj.depth_aperture ?? 0.65, s, 0, 1)) changed = true;
  }

  if (scopeSet.has("scene.lut")) {
    const pLut = prevRecipe.adjustments.lut;
    const nLut = nextRecipe.adjustments.lut;
    const bLut = baseAdj.lut ?? (slot.baseline.lut_bundle
      ? { asset_id: slot.baseline.lut_bundle.asset_id, strength: slot.baseline.lut_bundle.strength }
      : null);
    const baseLutId = bLut?.asset_id ?? null;
    const effBaseLutId = s > 0 ? baseLutId : null;
    const prevStrength = pLut?.strength ?? 0;
    const nextStrength = nLut?.strength ?? 0;
    const prevLutId =
      pLut?.asset_id && prevStrength <= EPSILON && (s === 0 || !baseLutId)
        ? null
        : (pLut?.asset_id ?? null);
    const rawNextLutId = nLut?.asset_id ?? null;
    const nextLutId =
      rawNextLutId && nextStrength <= EPSILON && (s === 0 || !baseLutId)
        ? null
        : rawNextLutId;
    const lutIdChanged = prevLutId !== nextLutId;
    const lutStrengthChanged = Math.abs(prevStrength - nextStrength) > EPSILON;
    if (lutIdChanged || lutStrengthChanged) {
      if (lutIdChanged) {
        changed = true;
        if (nextLutId === effBaseLutId) delete deltas["a.lut.asset_id"];
        else deltas["a.lut.asset_id"] = nextLutId;
      } else if (nextLutId !== null && nextLutId !== effBaseLutId && deltas["a.lut.asset_id"] !== nextLutId) {
        deltas["a.lut.asset_id"] = nextLutId;
        changed = true;
      } else if (s > 0 && "a.lut.asset_id" in deltas && deltas["a.lut.asset_id"] === effBaseLutId) {
        delete deltas["a.lut.asset_id"];
        changed = true;
      }
      const effBaseLutStr = nextLutId && nextLutId === baseLutId ? (bLut?.strength ?? 0) : 0;
      if (syncScalarWithReset("a.lut.strength", prevStrength, nextStrength, 0, effBaseLutStr, lutIdChanged, 0, 1)) {
        changed = true;
      }
    }
  }

  if (scopeSet.has("scene.detail_effects")) {
    const pDet = prevRecipe.adjustments.detail;
    const nDet = nextRecipe.adjustments.detail;
    const bDet = { clarity: 0, sharpening: 0, noise_reduction: 0, grain: 0, ...(baseAdj.detail ?? {}) };
    if (updateScalarDelta(deltas, "a.detail.clarity", pDet.clarity, nDet.clarity, 0, bDet.clarity, s, -1, 1)) changed = true;
    if (updateScalarDelta(deltas, "a.detail.sharpening", pDet.sharpening, nDet.sharpening, 0, bDet.sharpening, s, 0, 1)) changed = true;
    if (updateScalarDelta(deltas, "a.detail.noise_reduction", pDet.noise_reduction, nDet.noise_reduction, 0, bDet.noise_reduction, s, 0, 1)) changed = true;
    if (updateScalarDelta(deltas, "a.detail.grain", pDet.grain, nDet.grain, 0, bDet.grain, s, 0, 1)) changed = true;
    if (updateScalarDelta(deltas, "a.dehaze", prevRecipe.adjustments.dehaze ?? 0, nextRecipe.adjustments.dehaze ?? 0, 0, baseAdj.dehaze ?? 0, s, -100, 100)) changed = true;
    if (updateScalarDelta(deltas, "a.vignette_amount", prevRecipe.adjustments.vignette_amount ?? 0, nextRecipe.adjustments.vignette_amount ?? 0, 0, baseAdj.vignette_amount ?? 0, s, -100, 100)) changed = true;
    if (updateScalarDelta(deltas, "a.vignette_midpoint", prevRecipe.adjustments.vignette_midpoint ?? 50, nextRecipe.adjustments.vignette_midpoint ?? 50, 50, baseAdj.vignette_midpoint ?? 50, s, 0, 100)) changed = true;
    if (updateScalarDelta(deltas, "a.vignette_feather", prevRecipe.adjustments.vignette_feather ?? 50, nextRecipe.adjustments.vignette_feather ?? 50, 50, baseAdj.vignette_feather ?? 50, s, 0, 100)) changed = true;
    const defRes = defaultRestoreSettings();
    const pRes = prevRecipe.adjustments.restore ?? defRes;
    const nRes = nextRecipe.adjustments.restore ?? defRes;
    const bRes = { ...defRes, ...(baseAdj.restore ?? {}) };
    const baseRestoreMode = bRes.mode ?? "off";
    const restoreModeChanged = pRes.mode !== nRes.mode;
    const restoreTouched =
      restoreModeChanged ||
      Math.abs(pRes.strength - nRes.strength) > EPSILON ||
      Math.abs(pRes.detail_preserve - nRes.detail_preserve) > EPSILON;
    if (restoreTouched) {
      const restoreInactive = nRes.mode === "off" && (baseRestoreMode === "off" || s === 0);
      if (restoreInactive) {
        for (const resKey of ["a.restore.mode", "a.restore.strength", "a.restore.detail_preserve"]) {
          if (resKey in deltas) {
            delete deltas[resKey];
            changed = true;
          }
        }
      } else {
        if (restoreModeChanged) {
          changed = true;
          const effMode = s > 0 ? baseRestoreMode : "off";
          if (nRes.mode === effMode) delete deltas["a.restore.mode"];
          else deltas["a.restore.mode"] = nRes.mode;
        }
        const sameRestoreMode = nRes.mode === baseRestoreMode;
        const effBaseRes = sameRestoreMode ? bRes : defRes;
        if (syncScalarWithReset("a.restore.strength", pRes.strength, nRes.strength, 0, effBaseRes.strength, restoreModeChanged, 0, 100)) changed = true;
        if (syncScalarWithReset("a.restore.detail_preserve", pRes.detail_preserve, nRes.detail_preserve, defRes.detail_preserve, effBaseRes.detail_preserve, restoreModeChanged, 0, 100)) changed = true;
      }
    }
    const faceRestoreEnChanged = pRes.face_restore_enabled !== nRes.face_restore_enabled;
    const faceRestoreTouched =
      faceRestoreEnChanged ||
      Math.abs(pRes.face_restore_fidelity - nRes.face_restore_fidelity) > EPSILON ||
      Math.abs(pRes.face_restore_strength - nRes.face_restore_strength) > EPSILON;
    if (faceRestoreTouched) {
      const faceRestoreInactive = !nRes.face_restore_enabled && !(bRes.face_restore_enabled && s > 0);
      if (faceRestoreInactive) {
        for (const frKey of [
          "a.restore.face_restore_enabled",
          "a.restore.face_restore_fidelity",
          "a.restore.face_restore_strength",
        ]) {
          if (frKey in deltas) {
            delete deltas[frKey];
            changed = true;
          }
        }
      } else {
        if (faceRestoreEnChanged) {
          changed = true;
          const effFaceEn = s > 0 ? Boolean(bRes.face_restore_enabled) : false;
          if (nRes.face_restore_enabled === effFaceEn) delete deltas["a.restore.face_restore_enabled"];
          else deltas["a.restore.face_restore_enabled"] = nRes.face_restore_enabled;
        }
        if (syncScalarWithReset("a.restore.face_restore_fidelity", pRes.face_restore_fidelity, nRes.face_restore_fidelity, defRes.face_restore_fidelity, bRes.face_restore_fidelity, faceRestoreEnChanged, 0.65, 0.95)) changed = true;
        const effBaseFaceRestoreStrength = bRes.face_restore_enabled
          ? (bRes.face_restore_strength ?? defRes.face_restore_strength)
          : 0;
        if (syncScalarWithReset("a.restore.face_restore_strength", pRes.face_restore_strength, nRes.face_restore_strength, 0, effBaseFaceRestoreStrength, faceRestoreEnChanged, 0, 100)) changed = true;
      }
    }
  }

  if (!changed) return slot;
  return {
    ...slot,
    manualDelta: deltas,
    modified: Object.keys(deltas).length > 0,
  };
}

/**
 * Compute the current active slot baseline recipe (with manualDelta cleared)
 * so double-clicking any slider resets to the active v2 slot baseline instead of a stale v1 preset.
 */
export function computeSlotBaselineRecipe(
  fallbackDefault: WorkbenchRecipe,
  stack: PresetStackState,
  currentRecipe?: WorkbenchRecipe,
): WorkbenchRecipe {
  if (!stack.portrait && !stack.scene) {
    if (!currentRecipe) return fallbackDefault;
    let result = neutralizeUntouchedPortraitScopes(fallbackDefault, currentRecipe);
    if (isSceneDomainNeutral(currentRecipe)) {
      result = resetScopesToNeutral(result, SCENE_SCOPES);
    }
    return result;
  }
  let result = fallbackDefault;
  if (stack.portrait) {
    result = resetScopesToNeutral(
      result,
      stack.scene ? PORTRAIT_SCOPES : [...PORTRAIT_SCOPES, ...SCENE_SCOPES],
    );
    result = materializeSlotIntoRecipe(result, {
      ...stack.portrait,
      manualDelta: {},
      modified: false,
    });
  } else if (!currentRecipe) {
    result = resetScopesToNeutral(result, PORTRAIT_SCOPES);
  } else {
    result = neutralizeUntouchedPortraitScopes(result, currentRecipe);
  }
  if (stack.scene) {
    result = resetScopesToNeutral(result, SCENE_SCOPES);
    result = materializeSlotIntoRecipe(result, {
      ...stack.scene,
      manualDelta: {},
      modified: false,
    });
  } else if (currentRecipe && isSceneDomainNeutral(currentRecipe)) {
    result = resetScopesToNeutral(result, SCENE_SCOPES);
  }
  return result;
}

/** Reconcile manual slider edits into active slot manualDelta maps without losing slot bindings. */
export function reconcileManualEdit(
  prevRecipe: WorkbenchRecipe,
  nextRecipe: WorkbenchRecipe,
  stack: PresetStackState,
): PresetStackState {
  const nextPortrait = stack.portrait
    ? reconcileSlotManualEdit(prevRecipe, nextRecipe, stack.portrait)
    : null;
  const nextScene = stack.scene
    ? reconcileSlotManualEdit(prevRecipe, nextRecipe, stack.scene)
    : null;
  if (nextPortrait === stack.portrait && nextScene === stack.scene) return stack;
  return { portrait: nextPortrait, scene: nextScene };
}

/**
 * Reconcile a preset stack across arbitrary recipe transitions (sync, paste, AI edit, undo).
 * Detaches `stack.portrait` whenever `recipe.preset` changes so `childSafe` / preset base never desyncs.
 */
export function reconcileStackForRecipeChange(
  prevRecipe: WorkbenchRecipe,
  nextRecipe: WorkbenchRecipe,
  stack: PresetStackState,
): PresetStackState {
  if (prevRecipe.preset !== nextRecipe.preset && stack.portrait) {
    const nextScene = stack.scene
      ? reconcileSlotManualEdit(prevRecipe, nextRecipe, stack.scene)
      : null;
    return { portrait: null, scene: nextScene };
  }
  return reconcileManualEdit(prevRecipe, nextRecipe, stack);
}

function isColorToneNonNeutral(color: ColorAdjustments): boolean {
  for (const { key, neutral } of COLOR_SCALAR_BOUNDS) {
    if (Math.abs(color[key] - neutral) > EPSILON) return true;
  }
  for (const ck of CURVE_KEYS) {
    const curveVal = color[ck] ?? IDENTITY_CURVE;
    if (curveVal.some((v, idx) => Math.abs(v - IDENTITY_CURVE[idx]) > EPSILON)) return true;
  }
  return false;
}

function isHslNonNeutral(hsl?: Partial<Record<Hue, HueBand>>): boolean {
  if (!hsl) return false;
  return Object.values(hsl).some(
    (b) =>
      b &&
      (Math.abs(b.hue) > EPSILON ||
        Math.abs(b.saturation) > EPSILON ||
        Math.abs(b.lightness) > EPSILON ||
        Math.abs((b.saturation_limit ?? 1) - 1) > EPSILON),
  );
}

const MAKEUP_SHADE_GATE: Partial<Record<keyof RetouchStrengths, keyof RetouchStrengths>> = {
  lipstick_shade: "lipstick",
  lipstick_finish: "lipstick",
  blush_shade: "blush",
  contact_lens_shade: "contact_lens_tint",
};

/** Automatically detect which scopes have non-neutral edits in the current recipe (for Save dialog defaults). */
export function detectChangedScopes(recipe: WorkbenchRecipe): PresetScope[] {
  const neutralS = neutralRetouchStrengths();
  const scopes: PresetScope[] = [];
  const faceGeomSet = new Set<keyof RetouchStrengths>(FACE_GEOMETRY_FIELDS);
  const bodyWarpSet = new Set<keyof RetouchStrengths>(
    BODY_GEOMETRY_FIELDS.filter((f) => f !== "accessory_breast_removal"),
  );

  const isChildSafe = recipe.preset === "child_safe";
  for (const scope of PORTRAIT_SCOPES) {
    let changed = SCOPE_STRENGTH_FIELDS[scope].some((key) => {
      if (
        isChildSafe &&
        (CHILD_SAFE_LOCKED_FIELD_SET.has(key) ||
          key === "contact_lens_shade" ||
          key === "allow_face_reshape" ||
          key === "allow_body_reshape" ||
          key === "allow_liquify")
      ) {
        return false;
      }
      if (
        scope === "portrait.face_reshape" &&
        faceGeomSet.has(key) &&
        !recipe.strength_overrides.allow_face_reshape
      ) {
        return false;
      }
      if (
        scope === "portrait.body_reshape" &&
        bodyWarpSet.has(key) &&
        !recipe.strength_overrides.allow_body_reshape
      ) {
        return false;
      }
      const gateField = MAKEUP_SHADE_GATE[key];
      if (gateField) {
        const gateVal = recipe.strength_overrides[gateField];
        if (typeof gateVal === "number" && gateVal <= EPSILON) return false;
      }
      const cur = recipe.strength_overrides[key];
      const def = neutralS[key];
      if (typeof cur === "number" && typeof def === "number") {
        const maxCap = isChildSafe ? CHILD_SAFE_MAX_BY_FIELD[key as keyof typeof CHILD_SAFE_MAX_BY_FIELD] : undefined;
        const effCur = maxCap !== undefined ? Math.min(cur, maxCap) : cur;
        const effDef = maxCap !== undefined ? Math.min(def, maxCap) : def;
        return Math.abs(effCur - effDef) > EPSILON;
      }
      return cur !== def;
    });
    if (!changed && scope === "portrait.skin" && !isChildSafe) {
      changed = (recipe.adjustments.ai_skin ?? 0) > EPSILON;
    }
    if (!changed && scope === "portrait.wrinkle_detail") {
      const fd = recipe.adjustments.facial_details;
      const outerFlyawayStrength = isChildSafe
        ? Math.min(fd.outer_flyaway_removal.strength, CHILD_SAFE_MAX_OUTER_FLYAWAY)
        : fd.outer_flyaway_removal.strength;
      changed =
        (fd.flyaway_removal.enabled && fd.flyaway_removal.strength > EPSILON) ||
        (fd.outer_flyaway_removal.enabled && outerFlyawayStrength > EPSILON) ||
        (fd.teeth_whitening.enabled && fd.teeth_whitening.strength > EPSILON) ||
        (fd.catchlight.enabled && fd.catchlight.strength > EPSILON);
    }
    if (changed) scopes.push(scope);
  }

  const adj = recipe.adjustments;
  if (isColorToneNonNeutral(adj.color)) scopes.push("scene.tone_color");

  const cg = adj.color_grading ?? defaultColorGrading();
  const cal = adj.camera_calibration ?? defaultCameraCalibration();
  const def = adj.defringe ?? defaultDefringe();
  const hasHslGrading =
    isHslNonNeutral(adj.color.hsl) ||
    (["shadows", "midtones", "highlights"] as const).some(
      (w) => Math.abs(cg[w].saturation) > EPSILON || Math.abs(cg[w].luminance) > EPSILON,
    ) ||
    Object.values(cal).some((v) => Math.abs(v) > EPSILON) ||
    def.purple_amount > EPSILON ||
    def.green_amount > EPSILON;
  if (hasHslGrading) scopes.push("scene.hsl_grading");

  if (
    isColorToneNonNeutral(adj.subject) ||
    isHslNonNeutral(adj.subject.hsl) ||
    isColorToneNonNeutral(adj.background) ||
    isHslNonNeutral(adj.background.hsl) ||
    isColorToneNonNeutral(adj.clothing) ||
    isHslNonNeutral(adj.clothing.hsl)
  ) {
    scopes.push("scene.regions");
  }

  const rel = adj.relight ?? defaultRelightSettings();
  const bd = adj.backdrop ?? defaultBackdropSettings();
  if (
    isRelightEffective(rel, EPSILON) ||
    bd.cleanup_strength > EPSILON ||
    (bd.edge_extend ?? 0) > EPSILON ||
    bd.replace_mode !== "none" ||
    adj.background_blur > EPSILON
  ) {
    scopes.push("scene.lighting_backdrop");
  }

  if (adj.lut && adj.lut.strength > EPSILON) {
    scopes.push("scene.lut");
  }

  const det = adj.detail;
  const res = adj.restore ?? defaultRestoreSettings();
  if (
    Math.abs(det.clarity) > EPSILON ||
    det.sharpening > EPSILON ||
    det.noise_reduction > EPSILON ||
    det.grain > EPSILON ||
    Math.abs(adj.dehaze ?? 0) > EPSILON ||
    Math.abs(adj.vignette_amount ?? 0) > EPSILON ||
    (res.mode !== "off" && res.strength > EPSILON) ||
    (Boolean(res.face_restore_enabled) && res.face_restore_strength > EPSILON)
  ) {
    scopes.push("scene.detail_effects");
  }

  return scopes;
}

/** Extract a clean, portable white-box PresetPayload for the selected scopes (strips single-photo masks/framing). */
export function extractPresetPayloadFromRecipe(
  recipe: WorkbenchRecipe,
  scopes: readonly PresetScope[],
): PresetPayload {
  const scopeSet = new Set(scopes);
  const strengths: Partial<RetouchStrengths> = {};
  const adjustments: Partial<EditSettings> = {};

  for (const scope of scopes) {
    for (const field of SCOPE_STRENGTH_FIELDS[scope]) {
      (strengths as Record<string, unknown>)[field] = recipe.strength_overrides[field];
    }
  }

  if (
    scopeSet.has("portrait.skin") &&
    recipe.preset !== "child_safe" &&
    typeof recipe.adjustments.ai_skin === "number" &&
    Number.isFinite(recipe.adjustments.ai_skin) &&
    recipe.adjustments.ai_skin > EPSILON
  ) {
    adjustments.ai_skin = clamp(recipe.adjustments.ai_skin, 0, 100);
  }

  if (scopeSet.has("portrait.wrinkle_detail")) {
    adjustments.facial_details = structuredClone(recipe.adjustments.facial_details);
  }

  if (scopeSet.has("scene.tone_color") || scopeSet.has("scene.hsl_grading")) {
    const colorOut = neutralColorBlock();
    if (scopeSet.has("scene.tone_color")) {
      for (const { key } of COLOR_SCALAR_BOUNDS) {
        colorOut[key] = recipe.adjustments.color[key];
      }
      for (const ck of CURVE_KEYS) {
        const cVal = recipe.adjustments.color[ck] ?? IDENTITY_CURVE;
        colorOut[ck] = [...cVal] as ToneCurve;
      }
    }
    if (scopeSet.has("scene.hsl_grading")) {
      colorOut.hsl = structuredClone(recipe.adjustments.color.hsl ?? {});
    }
    adjustments.color = colorOut;
  }

  if (scopeSet.has("scene.hsl_grading")) {
    if (recipe.adjustments.color_grading) {
      adjustments.color_grading = structuredClone(recipe.adjustments.color_grading);
    }
    if (recipe.adjustments.camera_calibration) {
      adjustments.camera_calibration = structuredClone(recipe.adjustments.camera_calibration);
    }
    if (recipe.adjustments.defringe) {
      adjustments.defringe = structuredClone(recipe.adjustments.defringe);
    }
  }

  if (scopeSet.has("scene.regions")) {
    adjustments.subject = structuredClone(recipe.adjustments.subject);
    adjustments.background = structuredClone(recipe.adjustments.background);
    adjustments.clothing = structuredClone(recipe.adjustments.clothing);
  }

  if (scopeSet.has("scene.lighting_backdrop")) {
    if (recipe.adjustments.relight) adjustments.relight = structuredClone(recipe.adjustments.relight);
    if (recipe.adjustments.backdrop) adjustments.backdrop = structuredClone(recipe.adjustments.backdrop);
    adjustments.background_blur = recipe.adjustments.background_blur;
    adjustments.background_blur_mode = recipe.adjustments.background_blur_mode;
    adjustments.depth_focal_plane = recipe.adjustments.depth_focal_plane;
    adjustments.depth_auto_focus = recipe.adjustments.depth_auto_focus;
    adjustments.depth_aperture = recipe.adjustments.depth_aperture;
  }

  if (scopeSet.has("scene.lut")) {
    adjustments.lut = recipe.adjustments.lut ? { ...recipe.adjustments.lut } : null;
  }

  if (scopeSet.has("scene.detail_effects")) {
    adjustments.detail = { ...recipe.adjustments.detail };
    adjustments.dehaze = recipe.adjustments.dehaze ?? 0;
    adjustments.vignette_amount = recipe.adjustments.vignette_amount ?? 0;
    adjustments.vignette_midpoint = recipe.adjustments.vignette_midpoint ?? 50;
    adjustments.vignette_feather = recipe.adjustments.vignette_feather ?? 50;
    if (recipe.adjustments.restore) adjustments.restore = { ...recipe.adjustments.restore };
  }

  return { strengths, adjustments };
}

export function inferPresetKindFromScopes(scopes: readonly PresetScope[]): PresetKind {
  const hasPortrait = scopes.some((s) => s.startsWith("portrait."));
  const hasScene = scopes.some((s) => s.startsWith("scene."));
  if (hasPortrait && hasScene) return "combo";
  if (hasScene) return "scene";
  return "portrait";
}

export function isLikelyPresetV2File(text: string, filename = ""): boolean {
  if (filename.trim().toLowerCase().endsWith(".pcpreset")) return true;
  const trimmed = text.trimStart();
  if (!trimmed.startsWith("{")) return false;
  return trimmed.includes('"portrait-craft.preset"');
}

const VALID_PRESET_KINDS = new Set<PresetKind>(["portrait", "scene", "combo", "modifier"]);
const VALID_PRESET_SCOPES = new Set<PresetScope>([...PORTRAIT_SCOPES, ...SCENE_SCOPES]);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

export function parsePresetV2Json(text: string): PresetV2 {
  const raw = JSON.parse(text) as unknown;
  if (!isPlainRecord(raw)) {
    throw new Error(tr("presetStack.invalidPortraitCraftV2PresetFile"));
  }
  const parsed = raw as Partial<PresetV2>;
  if (
    parsed.schema !== "portrait-craft.preset" ||
    parsed.version !== 2 ||
    typeof parsed.name !== "string" ||
    !parsed.name.trim() ||
    !Array.isArray(parsed.scopes)
  ) {
    throw new Error(tr("presetStack.invalidPortraitCraftV2PresetFile"));
  }

  const validScopes = Array.from(
    new Set(
      parsed.scopes.filter(
        (sc): sc is PresetScope =>
          typeof sc === "string" && VALID_PRESET_SCOPES.has(sc as PresetScope),
      ),
    ),
  );
  if (validScopes.length === 0) {
    throw new Error(tr("presetStack.thePresetHasNoValidParameter"));
  }

  if (parsed.kind !== undefined && (typeof parsed.kind !== "string" || !VALID_PRESET_KINDS.has(parsed.kind as PresetKind))) {
    throw new Error(tr("presetStack.unsupportedPresetTypeKind"));
  }
  const kind: PresetKind =
    parsed.kind && VALID_PRESET_KINDS.has(parsed.kind)
      ? parsed.kind
      : inferPresetKindFromScopes(validScopes);
  if (kind === "portrait" && validScopes.some((sc) => !sc.startsWith("portrait."))) {
    throw new Error(tr("presetStack.portraitPresetsMayOnlyDeclarePortrait"));
  }
  if (kind === "scene" && validScopes.some((sc) => !sc.startsWith("scene."))) {
    throw new Error(tr("presetStack.scenePresetsMayOnlyDeclareScene"));
  }

  if (!isPlainRecord(parsed.payload)) {
    throw new Error(tr("presetStack.thePresetHasNoValidParameter2"));
  }
  const rawStrengths = parsed.payload.strengths;
  const rawAdjustments = parsed.payload.adjustments;
  if (
    (rawStrengths !== undefined && !isPlainRecord(rawStrengths)) ||
    (rawAdjustments !== undefined && !isPlainRecord(rawAdjustments))
  ) {
    throw new Error(tr("presetStack.thePresetParameterStructureIsDamaged"));
  }

  const now = new Date().toISOString();
  const originRecord = isPlainRecord(parsed.origin) ? parsed.origin : null;
  const authorRecord = isPlainRecord(parsed.author) ? parsed.author : null;
  const defaultStrength =
    typeof parsed.default_strength === "number" && Number.isFinite(parsed.default_strength)
      ? clamp(parsed.default_strength, 0, 1.5)
      : 1.0;

  return {
    ...(parsed as PresetV2),
    schema: "portrait-craft.preset",
    version: 2,
    id: typeof parsed.id === "string" && parsed.id.trim() ? parsed.id.trim() : `imported:${Date.now()}`,
    kind,
    name: parsed.name.trim(),
    category: typeof parsed.category === "string" && parsed.category.trim() ? parsed.category.trim() : presetDefaults.imported,
    tags: Array.isArray(parsed.tags)
      ? parsed.tags.filter((tag): tag is string => typeof tag === "string" && tag.trim().length > 0)
      : [],
    description: typeof parsed.description === "string" ? parsed.description : "",
    builtin: Boolean(parsed.builtin),
    favorite: Boolean(parsed.favorite),
    author: {
      name: typeof authorRecord?.name === "string" && authorRecord.name.trim() ? authorRecord.name.trim() : "Unknown",
      ...(typeof authorRecord?.url === "string" ? { url: authorRecord.url } : {}),
      ...(typeof authorRecord?.license === "string" ? { license: authorRecord.license } : {}),
    },
    origin: {
      source: typeof originRecord?.source === "string" ? (originRecord.source as PresetV2["origin"]["source"]) : "native",
      ...(typeof originRecord?.imported_at === "string" ? { imported_at: originRecord.imported_at } : {}),
      ...(typeof originRecord?.fidelity_note === "string" ? { fidelity_note: originRecord.fidelity_note } : {}),
      ...(typeof originRecord?.source_filename === "string" ? { source_filename: originRecord.source_filename } : {}),
    },
    scopes: validScopes,
    default_strength: defaultStrength,
    child_safe: Boolean(parsed.child_safe),
    payload: {
      strengths: isPlainRecord(rawStrengths) ? (rawStrengths as PresetPayload["strengths"]) : {},
      adjustments: isPlainRecord(rawAdjustments) ? (rawAdjustments as PresetPayload["adjustments"]) : {},
      ...(isPlainRecord(parsed.payload.lut_bundle)
        ? { lut_bundle: parsed.payload.lut_bundle as PresetPayload["lut_bundle"] }
        : {}),
    },
    created_at: typeof parsed.created_at === "string" ? parsed.created_at : now,
    updated_at: typeof parsed.updated_at === "string" ? parsed.updated_at : now,
  };
}

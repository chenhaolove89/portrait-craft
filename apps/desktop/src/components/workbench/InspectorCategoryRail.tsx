import { tr } from "../../i18n";
import {
  Brush,
  Cpu,
  Crop,
  Layers,
  Shirt,
  SlidersHorizontal,
  Sparkles,
  UserRound,
  Wand2,
} from "lucide-react";
import {
  BODY_RESHAPE_SPECS,
  CHILD_SAFE_LOCKED_FIELD_SET,
  CHILD_SAFE_MAX_BY_FIELD,
  CHILD_SAFE_MAX_OUTER_FLYAWAY,
  CLOTHING_RETOUCH_SPECS,
  FACE_RESHAPE_SPECS,
  FACIAL_DETAILS,
  MAKEUP_STRENGTH_SPECS,
  SKIN_GLOBAL_TONE_SPECS,
  SKIN_WHITENING_SPECS,
  WRINKLE_MAKEUP_SPECS,
  isFaceOverrideEffective,
  isRelightDual3DMode,
  isRelightEffective,
} from "../../services/parameterRegistry";
import type { PortraitField } from "../../services/parameterRegistry";
import {
  defaultBackdropSettings,
  defaultCameraCalibration,
  defaultColorGrading,
  defaultDefringe,
  defaultRelightSettings,
  defaultRestoreSettings,
  effectiveColorMatchStrength,
} from "../../services/recipes";
import type { ColorWheelSettings, FaceRetouchOverrides, WorkbenchRecipe } from "../../types/api";

const MAKEUP_FACE_OVERRIDE_FIELDS = new Set<string>([
  ...MAKEUP_STRENGTH_SPECS.map((spec) => spec.field),
  "lipstick_shade",
  "lipstick_finish",
  "blush_shade",
  "contact_lens_shade",
]);

const CLOTHING_FACE_OVERRIDE_FIELDS = new Set<string>(
  CLOTHING_RETOUCH_SPECS.map((spec) => spec.field),
);

export type InspectorCategoryKey =
  | "presets"
  | "portrait"
  | "makeup"
  | "color"
  | "clothing"
  | "local"
  | "crop"
  | "generative";

export interface InspectorCategoryDef {
  key: InspectorCategoryKey;
  shortLabel: string;
  title: string;
  description: string;
}

/**
 * Extensible right-edge vertical category rail configuration.
 * Adding a new top-level editing domain only requires appending one entry here
 * and rendering its corresponding category pane, without disturbing existing categories.
 */
export const INSPECTOR_CATEGORIES: readonly InspectorCategoryDef[] = [
  { key: "presets", get shortLabel() { return tr("inspectorCategoryRail.presets"); }, get title() { return tr("inspectorCategoryRail.stylePresets"); }, get description() { return tr("inspectorCategoryRail.v2StacksAndPersonalPresets"); } },
  { key: "portrait", get shortLabel() { return tr("inspectorCategoryRail.portrait"); }, get title() { return tr("inspectorCategoryRail.portraitRetouch"); }, get description() { return tr("inspectorCategoryRail.perPersonSkinBlemishFaceAnd"); } },
  { key: "makeup", get shortLabel() { return tr("inspectorCategoryRail.makeup"); }, get title() { return tr("inspectorCategoryRail.makeupDetails"); }, get description() { return tr("inspectorCategoryRail.lipstickBlushShadowContourAndContacts"); } },
  { key: "color", get shortLabel() { return tr("inspectorCategoryRail.color"); }, get title() { return tr("inspectorCategoryRail.colorGrading"); }, get description() { return tr("inspectorCategoryRail.curvesHslWheelsLutAndAi"); } },
  { key: "clothing", get shortLabel() { return tr("inspectorCategoryRail.clothes"); }, get title() { return tr("inspectorCategoryRail.clothingRetouch"); }, get description() { return tr("inspectorCategoryRail.creaseAndLintRemovalClothingMasks"); } },
  { key: "local", get shortLabel() { return tr("inspectorCategoryRail.local"); }, get title() { return tr("inspectorCategoryRail.localRetouch"); }, get description() { return tr("inspectorCategoryRail.masksLiquifyFrequenciesDodgeAndBurn"); } },
  { key: "crop", get shortLabel() { return tr("inspectorCategoryRail.frame"); }, get title() { return tr("inspectorCategoryRail.cropAndId"); }, get description() { return tr("inspectorCategoryRail.cropPerspectiveAnd300DpiId"); } },
  { key: "generative", get shortLabel() { return tr("inspectorCategoryRail.aiTools"); }, get title() { return tr("inspectorCategoryRail.aiTools"); }, get description() { return tr("inspectorCategoryRail.denoiseRefineSkinGradeAndRemove"); } },
];

function renderCategoryIcon(key: InspectorCategoryKey) {
  switch (key) {
    case "presets":
      return <Layers size={18} aria-hidden="true" />;
    case "portrait":
      return <UserRound size={18} aria-hidden="true" />;
    case "makeup":
      return <Wand2 size={18} aria-hidden="true" />;
    case "color":
      return <SlidersHorizontal size={18} aria-hidden="true" />;
    case "clothing":
      return <Shirt size={18} aria-hidden="true" />;
    case "local":
      return <Brush size={18} aria-hidden="true" />;
    case "crop":
      return <Crop size={18} aria-hidden="true" />;
    case "generative":
      return <Sparkles size={18} aria-hidden="true" />;
  }
}

export function computeCategoryDirtyMap(
  recipe: WorkbenchRecipe,
  presetDefaults: WorkbenchRecipe,
  opts: { activeSlotSummary?: string; showClothingMask?: boolean; generativeActive?: boolean },
): Record<InspectorCategoryKey, boolean> {
  const s = recipe.strength_overrides;
  const ds = presetDefaults.strength_overrides;
  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;

  const isChildSafe = recipe.preset === "child_safe";
  const diffAny = (specs: ReadonlyArray<{ field: keyof typeof s; step?: number }>) =>
    specs.some(({ field, step }) => {
      if (isChildSafe && CHILD_SAFE_LOCKED_FIELD_SET.has(field)) return false;
      const cap = isChildSafe ? CHILD_SAFE_MAX_BY_FIELD[field as PortraitField] : undefined;
      const rawA = Number(s[field] ?? 0);
      const rawB = Number(ds[field] ?? 0);
      const a = cap !== undefined ? Math.min(rawA, cap) : rawA;
      const b = cap !== undefined ? Math.min(rawB, cap) : rawB;
      return Math.abs(a - b) > (step ?? 0.01) * 0.45;
    });

  const colorScopeDirty = (key: "color" | "subject" | "background" | "clothing"): boolean => {
    const cur = settings[key];
    const def = defaultSettings[key];
    const numFields = [
      "exposure",
      "contrast",
      "highlights",
      "shadows",
      "whites",
      "blacks",
      "temperature",
      "tint",
      "vibrance",
      "saturation",
      "black_point",
      "white_point",
      "gamma",
    ] as const;
    if (numFields.some((f) => Math.abs((cur[f] ?? 0) - (def[f] ?? 0)) > 0.005)) {
      return true;
    }
    const curveFields = ["curve", "curve_red", "curve_green", "curve_blue"] as const;
    const defaultCurve = [0, 0.25, 0.5, 0.75, 1];
    for (const cf of curveFields) {
      const a = cur[cf] ?? defaultCurve;
      const b = def[cf] ?? defaultCurve;
      if (a.some((v, idx) => Math.abs(v - (b[idx] ?? defaultCurve[idx])) > 0.002)) {
        return true;
      }
    }
    const hues = new Set([...Object.keys(cur.hsl ?? {}), ...Object.keys(def.hsl ?? {})]);
    for (const h of hues) {
      const a = cur.hsl?.[h as keyof typeof cur.hsl];
      const b = def.hsl?.[h as keyof typeof def.hsl];
      if (
        Math.abs((a?.hue ?? 0) - (b?.hue ?? 0)) > 0.01 ||
        Math.abs((a?.saturation ?? 0) - (b?.saturation ?? 0)) > 0.005 ||
        Math.abs((a?.lightness ?? 0) - (b?.lightness ?? 0)) > 0.005 ||
        Math.abs((a?.saturation_limit ?? 1) - (b?.saturation_limit ?? 1)) > 0.005
      ) {
        return true;
      }
    }
    return false;
  };

  const detailDirty =
    Math.abs((settings.detail.clarity ?? 0) - (defaultSettings.detail.clarity ?? 0)) > 0.005 ||
    Math.abs((settings.detail.sharpening ?? 0) - (defaultSettings.detail.sharpening ?? 0)) > 0.005 ||
    Math.abs((settings.detail.noise_reduction ?? 0) - (defaultSettings.detail.noise_reduction ?? 0)) > 0.005 ||
    Math.abs((settings.detail.grain ?? 0) - (defaultSettings.detail.grain ?? 0)) > 0.005;

  const hueDelta = (h1: number, h2: number) => {
    const d = Math.abs((((h1 - h2) % 360) + 360) % 360);
    return Math.min(d, 360 - d);
  };

  const wheelDiffers = (a: ColorWheelSettings, b: ColorWheelSettings) =>
    ((a.saturation > 0 || b.saturation > 0) && hueDelta(a.hue, b.hue) > 0.5) ||
    Math.abs(a.saturation - b.saturation) > 0.5 ||
    Math.abs(a.luminance - b.luminance) > 0.5;

  const curGrading = settings.color_grading ?? defaultColorGrading();
  const defGrading = defaultSettings.color_grading ?? defaultColorGrading();
  const gradingActive = (["shadows", "midtones", "highlights"] as const).some(
    (w) =>
      curGrading[w].saturation > 0.5 ||
      Math.abs(curGrading[w].luminance) > 0.5 ||
      defGrading[w].saturation > 0.5 ||
      Math.abs(defGrading[w].luminance) > 0.5,
  );
  const gradingDirty =
    wheelDiffers(curGrading.shadows, defGrading.shadows) ||
    wheelDiffers(curGrading.midtones, defGrading.midtones) ||
    wheelDiffers(curGrading.highlights, defGrading.highlights) ||
    (gradingActive && (
      Math.abs(curGrading.blending - defGrading.blending) > 0.5 ||
      Math.abs(curGrading.balance - defGrading.balance) > 0.5
    ));

  const curCal = settings.camera_calibration ?? defaultCameraCalibration();
  const defCal = defaultSettings.camera_calibration ?? defaultCameraCalibration();
  const calibrationDirty = (Object.keys(defCal) as Array<keyof typeof defCal>).some(
    (k) => Math.abs((curCal[k] ?? 0) - (defCal[k] ?? 0)) > 0.5,
  );

  const curDefringe = { ...defaultDefringe(), ...(settings.defringe ?? {}) };
  const defDefringe = { ...defaultDefringe(), ...(defaultSettings.defringe ?? {}) };
  const defringeDirty =
    Math.abs(curDefringe.purple_amount - defDefringe.purple_amount) > 0.5 ||
    Math.abs(curDefringe.green_amount - defDefringe.green_amount) > 0.5 ||
    (curDefringe.purple_amount > 0 && (
      Math.abs(curDefringe.purple_hue_low - defDefringe.purple_hue_low) > 0.5 ||
      Math.abs(curDefringe.purple_hue_high - defDefringe.purple_hue_high) > 0.5
    )) ||
    (curDefringe.green_amount > 0 && (
      Math.abs(curDefringe.green_hue_low - defDefringe.green_hue_low) > 0.5 ||
      Math.abs(curDefringe.green_hue_high - defDefringe.green_hue_high) > 0.5
    ));

  const curRelight = { ...defaultRelightSettings(), ...(settings.relight ?? {}) };
  const defRelight = { ...defaultRelightSettings(), ...(defaultSettings.relight ?? {}) };
  const curRelightActive = isRelightEffective(curRelight, 0.5);
  const defRelightActive = isRelightEffective(defRelight, 0.5);
  const relightDirty =
    curRelightActive !== defRelightActive ||
    (curRelightActive && (
      curRelight.preset !== defRelight.preset ||
      Math.abs(curRelight.strength - defRelight.strength) > 0.5 ||
      Math.abs(curRelight.warmth - defRelight.warmth) > 0.5 ||
      Math.abs(curRelight.shadow_lift - defRelight.shadow_lift) > 0.5 ||
      Math.abs(curRelight.preserve_background - defRelight.preserve_background) > 0.5 ||
      Math.abs((curRelight.ambient_dim ?? 0) - (defRelight.ambient_dim ?? 0)) > 0.5 ||
      (isRelightDual3DMode(curRelight) &&
        Math.abs((curRelight.shadow_contrast ?? 35) - (defRelight.shadow_contrast ?? 35)) > 0.5) ||
      JSON.stringify(curRelight.key_light ?? null) !== JSON.stringify(defRelight.key_light ?? null) ||
      JSON.stringify(curRelight.rim_light ?? null) !== JSON.stringify(defRelight.rim_light ?? null)
    ));

  const curBackdrop = { ...defaultBackdropSettings(), ...(settings.backdrop ?? {}) };
  const defBackdrop = { ...defaultBackdropSettings(), ...(defaultSettings.backdrop ?? {}) };
  const backdropDirty =
    curBackdrop.replace_mode !== defBackdrop.replace_mode ||
    (curBackdrop.replace_mode === "none" && (
      Math.abs(curBackdrop.cleanup_strength - defBackdrop.cleanup_strength) > 0.005 ||
      Math.abs((curBackdrop.edge_extend ?? 0) - (defBackdrop.edge_extend ?? 0)) > 0.005
    )) ||
    (curBackdrop.replace_mode !== "none" && (
      curBackdrop.replace_color.toUpperCase() !== defBackdrop.replace_color.toUpperCase() ||
      (curBackdrop.replace_mode === "studio_gradient" &&
        Math.abs(curBackdrop.gradient_edge_darken - defBackdrop.gradient_edge_darken) > 0.005) ||
      Math.abs(curBackdrop.decontaminate_edges - defBackdrop.decontaminate_edges) > 0.005 ||
      Math.abs(curBackdrop.edge_match_strength - defBackdrop.edge_match_strength) > 0.005
    ));

  const curRestore = { ...defaultRestoreSettings(), ...(settings.restore ?? {}) };
  const defRestore = { ...defaultRestoreSettings(), ...(defaultSettings.restore ?? {}) };
  const curRestoreActive = curRestore.mode !== "off" && curRestore.strength > 0.5;
  const defRestoreActive = defRestore.mode !== "off" && defRestore.strength > 0.5;
  const curFaceRestoreActive =
    Boolean(curRestore.face_restore_enabled) && curRestore.face_restore_strength > 0.5;
  const defFaceRestoreActive =
    Boolean(defRestore.face_restore_enabled) && defRestore.face_restore_strength > 0.5;
  const restoreDirty =
    curRestoreActive !== defRestoreActive ||
    curFaceRestoreActive !== defFaceRestoreActive ||
    (curRestoreActive && (
      curRestore.mode !== defRestore.mode ||
      Math.abs(curRestore.strength - defRestore.strength) > 0.5 ||
      (curRestore.mode === "denoise" &&
        Math.abs(curRestore.detail_preserve - defRestore.detail_preserve) > 0.5)
    )) ||
    (curFaceRestoreActive && (
      Math.abs(curRestore.face_restore_strength - defRestore.face_restore_strength) > 0.5 ||
      Math.abs(curRestore.face_restore_fidelity - defRestore.face_restore_fidelity) > 0.005
    ));

  const curLutId = settings.lut?.asset_id ?? "";
  const defLutId = defaultSettings.lut?.asset_id ?? "";
  const curLutStrength = settings.lut?.strength ?? 0;
  const defLutStrength = defaultSettings.lut?.strength ?? 0;
  const curLutEffId = curLutId && curLutStrength > 0.005 ? curLutId : "";
  const defLutEffId = defLutId && defLutStrength > 0.005 ? defLutId : "";
  const lutDirty =
    curLutEffId !== defLutEffId ||
    (Boolean(curLutEffId) && Math.abs(curLutStrength - defLutStrength) > 0.005);

  const blurActive =
    (settings.background_blur ?? 0) > 0.005 || (defaultSettings.background_blur ?? 0) > 0.005;
  const curBlurMode = settings.background_blur_mode ?? "depth_3d";
  const defBlurMode = defaultSettings.background_blur_mode ?? "depth_3d";
  const curAutoFocus = settings.depth_auto_focus ?? true;
  const defAutoFocus = defaultSettings.depth_auto_focus ?? true;
  const depthBlurDirty =
    blurActive && (
      curBlurMode !== defBlurMode ||
      (curBlurMode === "depth_3d" && (
        curAutoFocus !== defAutoFocus ||
        (!curAutoFocus &&
          Math.abs((settings.depth_focal_plane ?? 0.78) - (defaultSettings.depth_focal_plane ?? 0.78)) > 0.005) ||
        Math.abs((settings.depth_aperture ?? 0.65) - (defaultSettings.depth_aperture ?? 0.65)) > 0.005
      ))
    );

  const vignetteActive =
    Math.abs(settings.vignette_amount ?? 0) > 0.5 ||
    Math.abs(defaultSettings.vignette_amount ?? 0) > 0.5;
  const vignetteDirty =
    Math.abs((settings.vignette_amount ?? 0) - (defaultSettings.vignette_amount ?? 0)) > 0.5 ||
    (vignetteActive && (
      Math.abs((settings.vignette_midpoint ?? 50) - (defaultSettings.vignette_midpoint ?? 50)) > 0.5 ||
      Math.abs((settings.vignette_feather ?? 50) - (defaultSettings.vignette_feather ?? 50)) > 0.5
    ));

  const facialDetailsDirty =
    FACIAL_DETAILS.some(({ field }) => {
      const curMod = settings.facial_details[field];
      const defMod = defaultSettings.facial_details[field];
      const cap = isChildSafe && field === "outer_flyaway_removal" ? CHILD_SAFE_MAX_OUTER_FLYAWAY : 1;
      const curStr = Math.min(curMod.strength, cap);
      const defStr = Math.min(defMod.strength, cap);
      const curActive = curMod.enabled && curStr > 0.0045;
      const defActive = defMod.enabled && defStr > 0.0045;
      return (
        curActive !== defActive ||
        (curActive && Math.abs(curStr - defStr) > 0.0045)
      );
    }) ||
    (settings.facial_details.catchlight.enabled &&
      settings.facial_details.catchlight.strength > 0.0045 &&
      (settings.facial_details.catchlight_style ?? "natural") !==
        (defaultSettings.facial_details.catchlight_style ?? "natural"));

  const portraitTogglesDirty =
    (!isChildSafe &&
      (Boolean(s.allow_liquify) !== Boolean(ds.allow_liquify) ||
        Boolean(s.allow_face_reshape) !== Boolean(ds.allow_face_reshape) ||
        Boolean(s.allow_body_reshape) !== Boolean(ds.allow_body_reshape))) ||
    Boolean(s.auto_subject_adaptation) !== Boolean(ds.auto_subject_adaptation);

  const lipstickActive = (s.lipstick ?? 0) > 1e-4 || (ds.lipstick ?? 0) > 1e-4;
  const blushActive = (s.blush ?? 0) > 1e-4 || (ds.blush ?? 0) > 1e-4;
  const lensActive = !isChildSafe && ((s.contact_lens_tint ?? 0) > 1e-4 || (ds.contact_lens_tint ?? 0) > 1e-4);
  const makeupShadesDirty =
    (lipstickActive &&
      ((s.lipstick_shade ?? "bean_paste") !== (ds.lipstick_shade ?? "bean_paste") ||
        (s.lipstick_finish ?? "satin") !== (ds.lipstick_finish ?? "satin"))) ||
    (blushActive && (s.blush_shade ?? "peach") !== (ds.blush_shade ?? "peach")) ||
    (lensActive && (s.contact_lens_shade ?? "natural") !== (ds.contact_lens_shade ?? "natural"));

  let faceEditPortraitDirty = false;
  let faceEditMakeupDirty = false;
  let faceEditClothingDirty = false;
  for (const edit of recipe.face_edits) {
    for (const field of Object.keys(edit.overrides) as Array<keyof FaceRetouchOverrides>) {
      if (!isFaceOverrideEffective(recipe, edit, field)) continue;
      if (MAKEUP_FACE_OVERRIDE_FIELDS.has(field)) {
        faceEditMakeupDirty = true;
      } else if (CLOTHING_FACE_OVERRIDE_FIELDS.has(field)) {
        faceEditClothingDirty = true;
      } else {
        faceEditPortraitDirty = true;
      }
    }
  }

  const curCrop = settings.framing.crop_box ?? [0, 0, 1, 1];
  const defCrop = defaultSettings.framing.crop_box ?? [0, 0, 1, 1];
  const isFullFrameBox = (box: readonly number[]) =>
    [0, 0, 1, 1].every((defVal, idx) => Math.abs((box[idx] ?? defVal) - defVal) <= 0.002);
  const normAspectRatio = (ratio: string | undefined, box: readonly number[]) => {
    const r = ratio || "original";
    return r === "free" && isFullFrameBox(box) ? "original" : r;
  };
  const cropBoxDirty = curCrop.some((v, idx) => Math.abs(v - (defCrop[idx] ?? 0)) > 0.002);
  const lensDistortionDirty =
    Math.abs((settings.framing.lens_distortion ?? 0) - (defaultSettings.framing.lens_distortion ?? 0)) > 0.05;
  const curDenoiseActive = curRestore.mode === "denoise" && curRestore.strength > 0.5;
  const defDenoiseActive = defRestore.mode === "denoise" && defRestore.strength > 0.5;
  const bodyWarpSpecs = BODY_RESHAPE_SPECS.filter((spec) => spec.field !== "accessory_breast_removal");
  const bodyCleanupSpecs = BODY_RESHAPE_SPECS.filter((spec) => spec.field === "accessory_breast_removal");

  return {
    presets: Boolean(opts.activeSlotSummary),
    portrait:
      diffAny(SKIN_WHITENING_SPECS) ||
      diffAny(SKIN_GLOBAL_TONE_SPECS) ||
      diffAny(WRINKLE_MAKEUP_SPECS) ||
      (Boolean(s.allow_face_reshape) && diffAny(FACE_RESHAPE_SPECS)) ||
      (Boolean(s.allow_body_reshape) && diffAny(bodyWarpSpecs)) ||
      diffAny(bodyCleanupSpecs) ||
      facialDetailsDirty ||
      portraitTogglesDirty ||
      faceEditPortraitDirty,
    makeup: diffAny(MAKEUP_STRENGTH_SPECS) || makeupShadesDirty || faceEditMakeupDirty,
    clothing: diffAny(CLOTHING_RETOUCH_SPECS) || faceEditClothingDirty || Boolean(opts.showClothingMask),
    color:
      colorScopeDirty("color") ||
      colorScopeDirty("subject") ||
      colorScopeDirty("background") ||
      colorScopeDirty("clothing") ||
      detailDirty ||
      gradingDirty ||
      calibrationDirty ||
      defringeDirty ||
      relightDirty ||
      backdropDirty ||
      restoreDirty ||
      depthBlurDirty ||
      vignetteDirty ||
      lensDistortionDirty ||
      Math.abs((settings.background_blur ?? 0) - (defaultSettings.background_blur ?? 0)) > 0.005 ||
      Math.abs((settings.dehaze ?? 0) - (defaultSettings.dehaze ?? 0)) > 0.5 ||
      lutDirty ||
      effectiveColorMatchStrength(recipe.color_match) > 1e-4,
    local:
      settings.local_adjustments.length > 0 ||
      settings.repairs.length > 0 ||
      Object.values(settings.mask_corrections ?? {}).some((strokes) => strokes.length > 0) ||
      (settings.liquify_strokes?.length ?? 0) > 0 ||
      (settings.liquify_freeze_strokes?.length ?? 0) > 0 ||
      (settings.dodge_burn_strokes?.length ?? 0) > 0 ||
      (settings.frequency_separation?.low_strokes?.length ?? 0) > 0 ||
      (settings.frequency_separation?.high_strokes?.length ?? 0) > 0,
    crop:
      normAspectRatio(settings.framing.aspect_ratio, curCrop) !==
        normAspectRatio(defaultSettings.framing.aspect_ratio, defCrop) ||
      settings.framing.rotation !== defaultSettings.framing.rotation ||
      Boolean(settings.framing.flip_horizontal) !== Boolean(defaultSettings.framing.flip_horizontal) ||
      Boolean(settings.framing.flip_vertical) !== Boolean(defaultSettings.framing.flip_vertical) ||
      Math.abs((settings.framing.straighten_angle ?? 0) - (defaultSettings.framing.straighten_angle ?? 0)) > 0.05 ||
      Math.abs((settings.framing.perspective_horizontal ?? 0) - (defaultSettings.framing.perspective_horizontal ?? 0)) > 0.05 ||
      Math.abs((settings.framing.perspective_vertical ?? 0) - (defaultSettings.framing.perspective_vertical ?? 0)) > 0.05 ||
      cropBoxDirty,
    generative: Boolean(
      settings.cleanup_id ||
      opts.generativeActive ||
      settings.ai_color?.strength ||
      settings.ai_skin ||
      curDenoiseActive !== defDenoiseActive ||
      (curDenoiseActive && Math.abs(curRestore.strength - defRestore.strength) > 0.5),
    ),
  };
}

export interface InspectorCategoryRailProps {
  activeCategory: InspectorCategoryKey;
  dirtyMap: Record<InspectorCategoryKey, boolean>;
  onSelectCategory: (category: InspectorCategoryKey) => void;
  onOpenModelCenter?: () => void;
}

export function InspectorCategoryRail({
  activeCategory,
  dirtyMap,
  onSelectCategory,
  onOpenModelCenter,
}: InspectorCategoryRailProps) {
  return (
    <nav className="atelier-icon-rail" aria-label={tr("inspectorCategoryRail.retouchCategories")} role="tablist" aria-orientation="vertical">
      <div className="atelier-icon-rail-top">
        {INSPECTOR_CATEGORIES.map((cat) => {
          const active = activeCategory === cat.key;
          const dirty = dirtyMap[cat.key];
          return (
            <button
              key={cat.key}
              type="button"
              role="tab"
              aria-selected={active}
              aria-label={cat.title}
              title={`${cat.title} · ${cat.description}`}
              className={`atelier-rail-btn ${active ? "is-active" : ""} ${dirty ? "has-changes" : ""}`}
              onClick={() => onSelectCategory(cat.key)}
            >
              <span className="atelier-rail-icon">{renderCategoryIcon(cat.key)}</span>
              <span className="atelier-rail-label">{cat.shortLabel}</span>
              {dirty && <span className="atelier-rail-dot" aria-hidden="true" />}
            </button>
          );
        })}
      </div>

      {onOpenModelCenter && (
        <div className="atelier-icon-rail-bottom">
          <button
            type="button"
            className="atelier-rail-btn is-utility"
            aria-label={tr("projectHubView.aiModelCenter")}
            title={tr("inspectorCategoryRail.aiModelCenterManage28Local")}
            onClick={onOpenModelCenter}
          >
            <span className="atelier-rail-icon"><Cpu size={17} aria-hidden="true" /></span>
            <span className="atelier-rail-label">{tr("inspectorCategoryRail.models")}</span>
          </button>
        </div>
      )}
    </nav>
  );
}

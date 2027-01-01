import { historyMessage, type HistoryLabel } from "../../i18n/history";
import { tr } from "../../i18n";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { Lock, SlidersHorizontal, Sparkles, Unlock } from "lucide-react";
import {
  BODY_DEPENDENT_PORTRAIT_FIELDS,
  BODY_RESHAPE_SPECS,
  BLUSH_SHADE_OPTIONS,
  CATCHLIGHT_STYLE_OPTIONS,
  CHILD_SAFE_LOCKED_FIELD_SET,
  CHILD_SAFE_MAX_BY_FIELD,
  CHILD_SAFE_MAX_OUTER_FLYAWAY,
  CLOTHING_RETOUCH_SPECS,
  CONTACT_LENS_SHADE_OPTIONS,
  FACE_RESHAPE_SPECS,
  FACIAL_DETAILS,
  hasEffectiveFaceOverride,
  LIPSTICK_FINISH_OPTIONS,
  LIPSTICK_SHADE_OPTIONS,
  MAKEUP_STRENGTH_SPECS,
  SKIN_GLOBAL_TONE_SPECS,
  SKIN_WHITENING_SPECS,
  SUBJECT_ROLE_OPTIONS,
  WRINKLE_MAKEUP_SPECS,
} from "../../services/parameterRegistry";
import type { PortraitField, PortraitRangeSpec } from "../../services/parameterRegistry";
import {
  clearFaceStrengthField,
  clearFaceStrengths,
  DEFAULT_FACIAL_DETAIL_STRENGTHS,
  setFaceStrength,
} from "../../services/recipes";
import { OpticalSlider } from "../OpticalSlider";
import { CollapsibleDetails } from "./CollapsibleDetails";
import type {
  BlushShade,
  CatchlightStyle,
  ContactLensShade,
  FaceDiagnostic,
  FaceRegion,
  FaceRetouchOverrides,
  FacialDetailModule,
  FacialDetailModuleKey,
  LipstickFinish,
  LipstickShade,
  SubjectRoleOverride,
  WorkbenchRecipe,
} from "../../types/api";

export type PortraitSubTab = "skin" | "detail" | "face" | "body";

function FaceAvatar({
  previewSrc,
  box,
  index,
}: {
  previewSrc?: string;
  box: FaceRegion;
  index: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [drawn, setDrawn] = useState(false);

  useEffect(() => {
    setDrawn(false);
    if (!previewSrc || !canvasRef.current) return;
    let active = true;
    const img = new Image();
    img.onload = () => {
      if (!active || !canvasRef.current) return;
      const ctx = canvasRef.current.getContext("2d");
      if (!ctx) return;
      const iw = img.naturalWidth;
      const ih = img.naturalHeight;
      if (iw <= 0 || ih <= 0) return;
      const cx = (box.x + box.width * 0.5) * iw;
      const cy = (box.y + box.height * 0.48) * ih;
      const side = Math.max(16, Math.max(box.width * iw, box.height * ih) * 1.45);
      const sx = Math.max(0, Math.min(iw - side, cx - side * 0.5));
      const sy = Math.max(0, Math.min(ih - side, cy - side * 0.5));
      const sw = Math.min(iw - sx, side);
      const sh = Math.min(ih - sy, side);
      ctx.clearRect(0, 0, 72, 72);
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, 72, 72);
      setDrawn(true);
    };
    img.src = previewSrc;
    return () => { active = false; };
  }, [box.height, box.width, box.x, box.y, previewSrc]);

  return (
    <span className="face-avatar-box">
      <canvas ref={canvasRef} width={72} height={72} className={drawn ? "is-ready" : ""} aria-hidden="true" />
      {!drawn && <span className="face-avatar-fallback">{index + 1}</span>}
    </span>
  );
}

export interface PortraitRetouchSectionsProps {
  activeCategory?: "all" | "portrait" | "makeup" | "clothing" | "none";
  recipe: WorkbenchRecipe;
  presetDefaults: WorkbenchRecipe;
  onSelectPreset: (name: string) => void;
  onChange: (recipe: WorkbenchRecipe, label?: HistoryLabel) => void;
  previewImage?: string;
  previewReady: boolean;
  faceRegions: FaceRegion[];
  faceDiagnostics: FaceDiagnostic[];
  bodyFaceIndices: Array<number | null>;
  bodyToneAvailable: boolean;
  selectedFace: number | null;
  geometryAvailable: boolean;
  onSelectFace: (faceIndex: number | null) => void;
  clothingCoverage?: number | null;
  clothingMaskAvailable?: boolean;
  clothingModelAvailable?: boolean;
  showClothingMask?: boolean;
  onShowClothingMask?: (visible: boolean) => void;
  onJumpClothingColor?: () => void;
}

export function PortraitRetouchSections({
  activeCategory = "all",
  recipe,
  presetDefaults,
  onSelectPreset,
  onChange,
  previewImage,
  previewReady,
  faceRegions,
  faceDiagnostics,
  bodyFaceIndices,
  bodyToneAvailable,
  selectedFace,
  geometryAvailable,
  onSelectFace,
  clothingCoverage = null,
  clothingMaskAvailable = false,
  clothingModelAvailable = true,
  showClothingMask = false,
  onShowClothingMask,
  onJumpClothingColor,
}: PortraitRetouchSectionsProps) {
  const [portraitSubTab, setPortraitSubTab] = useState<PortraitSubTab>("skin");
  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;

  const updateFacial = (field: FacialDetailModuleKey, partial: Partial<FacialDetailModule>) =>
    onChange({
      ...recipe,
      adjustments: {
        ...settings,
        facial_details: {
          ...settings.facial_details,
          [field]: { ...settings.facial_details[field], ...partial },
        },
      },
    }, tr("portraitRetouchSections.portraitDetails"));

  const currentCatchlightStyle: CatchlightStyle = settings.facial_details.catchlight_style ?? "natural";
  const updateCatchlightStyle = (style: CatchlightStyle, label: string) =>
    onChange({
      ...recipe,
      adjustments: {
        ...settings,
        facial_details: {
          ...settings.facial_details,
          catchlight_style: style,
        },
      },
    }, tr("portraitRetouchSections.catchlightShape", { label }));

  const currentFaceEdit = selectedFace === null
    ? undefined
    : recipe.face_edits.find((edit) => edit.face_index === selectedFace);
  const geometryEnabled = geometryAvailable && recipe.strength_overrides.allow_face_reshape;
  const bodyGeometryEnabled = geometryAvailable && recipe.strength_overrides.allow_body_reshape;
  const hasBodyPoseSubject = selectedFace === null
    ? bodyFaceIndices.length > 0
    : bodyFaceIndices.includes(selectedFace);
  const bodyUnavailable = !bodyToneAvailable || (previewReady && !hasBodyPoseSubject);
  const hasBodyToneSubject = selectedFace === null
    ? bodyFaceIndices.some((index) => index !== null)
    : bodyFaceIndices.includes(selectedFace);
  const bodyToneDisabled = !bodyToneAvailable || (previewReady && !hasBodyToneSubject);
  const clothingUnavailable =
    !clothingModelAvailable || (previewReady && clothingCoverage !== null && clothingCoverage < 0.001);

  const isGlobalOnlyPortraitField = (field: PortraitField): field is "warmth_shift" | "highlight_recovery" | "shadow_lift" =>
    field === "warmth_shift" || field === "highlight_recovery" || field === "shadow_lift";

  const portraitValue = (field: PortraitField): number => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      return currentFaceEdit?.overrides[field] ?? recipe.strength_overrides[field] ?? 0;
    }
    return recipe.strength_overrides[field] ?? 0;
  };

  const hasSmoothingActive =
    portraitValue("skin_smoothing") > 1e-4 || portraitValue("fine_wrinkle_removal") > 1e-4;
  const teethTakenOverByDetail =
    selectedFace === null && settings.facial_details.teeth_whitening.enabled;

  const portraitDefault = (field: PortraitField): number => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      return recipe.strength_overrides[field] ?? 0;
    }
    return presetDefaults.strength_overrides[field] ?? 0;
  };

  const currentLipstickShade: LipstickShade =
    (selectedFace !== null ? currentFaceEdit?.overrides.lipstick_shade : undefined)
    ?? recipe.strength_overrides.lipstick_shade
    ?? "bean_paste";

  const currentLipstickFinish: LipstickFinish =
    (selectedFace !== null ? currentFaceEdit?.overrides.lipstick_finish : undefined)
    ?? recipe.strength_overrides.lipstick_finish
    ?? "satin";

  const currentBlushShade: BlushShade =
    (selectedFace !== null ? currentFaceEdit?.overrides.blush_shade : undefined)
    ?? recipe.strength_overrides.blush_shade
    ?? "peach";

  const currentContactLensShade: ContactLensShade =
    (selectedFace !== null ? currentFaceEdit?.overrides.contact_lens_shade : undefined)
    ?? recipe.strength_overrides.contact_lens_shade
    ?? "natural";

  const updateShade = <K extends "lipstick_shade" | "lipstick_finish" | "blush_shade" | "contact_lens_shade">(
    field: K,
    value: NonNullable<FaceRetouchOverrides[K]>,
    label: HistoryLabel,
  ) => {
    if (selectedFace !== null) {
      const globalDefault =
        field === "lipstick_shade"
          ? (recipe.strength_overrides.lipstick_shade ?? "bean_paste")
          : field === "lipstick_finish"
            ? (recipe.strength_overrides.lipstick_finish ?? "satin")
            : field === "blush_shade"
              ? (recipe.strength_overrides.blush_shade ?? "peach")
              : (recipe.strength_overrides.contact_lens_shade ?? "natural");
      if (value === globalDefault) {
        onChange(clearFaceStrengthField(recipe, selectedFace, field), historyMessage("portraitRetouchSections.resetPerson", { value: selectedFace + 1, label: typeof label === "string" ? label : label.label }));
      } else {
        onChange(setFaceStrength(recipe, selectedFace, field, value), historyMessage("portraitRetouchSections.person", { value: selectedFace + 1, label: typeof label === "string" ? label : label.label }));
      }
    } else {
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: value } }, label);
    }
  };

  const updatePortrait = (field: PortraitField, value: number, label: string) => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      const globalVal = recipe.strength_overrides[field] ?? 0;
      if (Math.abs(value - globalVal) <= 1e-6) {
        onChange(clearFaceStrengthField(recipe, selectedFace, field), historyMessage("portraitRetouchSections.resetPerson", { value: selectedFace + 1, label }));
      } else {
        onChange(setFaceStrength(recipe, selectedFace, field, value), historyMessage("portraitRetouchSections.person", { value: selectedFace + 1, label }));
      }
    } else {
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: value } }, label);
    }
  };

  const resetPortraitField = (field: PortraitField, label: string) => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      const currentFace = recipe.face_edits.find((item) => item.face_index === selectedFace);
      if (!currentFace || currentFace.overrides[field] === undefined) return;
      onChange(clearFaceStrengthField(recipe, selectedFace, field), historyMessage("portraitRetouchSections.resetPerson", { value: selectedFace + 1, label }));
    } else {
      const def = presetDefaults.strength_overrides[field];
      const cur = recipe.strength_overrides[field];
      if (cur === def || (typeof cur === "number" && typeof def === "number" && Math.abs(cur - def) <= 1e-6)) {
        return;
      }
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: def } }, historyMessage("portraitRetouchSections.reset", { label }));
    }
  };

  const renderPortraitSpecs = (specs: ReadonlyArray<PortraitRangeSpec<PortraitField>>) =>
    specs.map(({ field, max, ...range }) => {
      const lockedByChildSafe = !geometryAvailable && CHILD_SAFE_LOCKED_FIELD_SET.has(field);
      const childSafeCap = !geometryAvailable && !lockedByChildSafe ? CHILD_SAFE_MAX_BY_FIELD[field] : undefined;
      const boundedMax = childSafeCap !== undefined ? Math.min(max, childSafeCap) : max;
      const cappedByChildSafe = childSafeCap !== undefined && childSafeCap < max;
      const isBodyDep = BODY_DEPENDENT_PORTRAIT_FIELDS.has(field);
      const isClothingDep = field === "clothing_dewrinkle" || field === "clothing_lint_removal";
      const isTeethOverridden = field === "teeth_whitening" && teethTakenOverByDetail;
      const isPreserveTextureIdle = field === "preserve_texture" && !hasSmoothingActive;
      const disabled =
        lockedByChildSafe
          ? true
          : field === "body_skin_tone" ? bodyToneDisabled
            : isBodyDep ? bodyUnavailable
              : isClothingDep ? clothingUnavailable
                : isTeethOverridden ? true
                  : isPreserveTextureIdle ? true
                    : false;
      const defaultVal = lockedByChildSafe ? 0 : Math.min(boundedMax, portraitDefault(field));
      const val = lockedByChildSafe ? 0 : Math.min(boundedMax, portraitValue(field));
      const displayScale = range.scale ?? 100;
      const reasonLabel =
        lockedByChildSafe
          ? tr("portraitRetouchSections.childLock")
          : cappedByChildSafe
            ? tr("portraitRetouchSections.childLimit", { value: Math.round(boundedMax * displayScale) })
            : isBodyDep && bodyUnavailable
              ? (!bodyToneAvailable ? tr("portraitRetouchSections.poseModelNeeded") : tr("portraitRetouchSections.noPoseFound"))
              : field === "body_skin_tone" && bodyToneDisabled
                ? (!bodyToneAvailable ? tr("portraitRetouchSections.poseModelNeeded") : tr("portraitRetouchSections.noPoseFound"))
                : isClothingDep && clothingUnavailable
                  ? (clothingModelAvailable ? tr("editWorkbench.noClothing") : tr("editWorkbench.clothingModelNeeded"))
                  : isTeethOverridden
                    ? tr("portraitRetouchSections.controlledByWhiteningBoost")
                    : isPreserveTextureIdle
                      ? tr("portraitRetouchSections.enableSmoothingFirst")
                      : undefined;
      const reasonTitle =
        lockedByChildSafe
          ? tr("portraitRetouchSections.lockedByTheChildPresetSwitch")
          : cappedByChildSafe
            ? tr("portraitRetouchSections.childPresetCapStandardPresetsAllow")
            : isBodyDep && bodyUnavailable
              ? (!bodyToneAvailable ? tr("portraitRetouchSections.requiresTheBodyPoseModel") : tr("portraitRetouchSections.noReliablePoseDetectedThisSlider"))
              : field === "body_skin_tone" && bodyToneDisabled
                ? (!bodyToneAvailable ? tr("portraitRetouchSections.requiresTheBodyPoseModel") : tr("portraitRetouchSections.noReliablePoseDetectedThisSlider"))
                : isClothingDep && clothingUnavailable
                  ? (clothingModelAvailable ? tr("editWorkbench.noClothingRegion") : tr("editWorkbench.clothingModelUnavailable"))
                  : isTeethOverridden
                    ? tr("portraitRetouchSections.enhancedTeethWhiteningControlsThisStrength")
                    : isPreserveTextureIdle
                      ? tr("portraitRetouchSections.increaseSkinSmoothingToEnableTexture")
                      : undefined;
      return (
        <OpticalSlider
          key={field}
          {...range}
          max={boundedMax}
          capLabel={reasonLabel}
          capTitle={reasonTitle}
          defaultValue={defaultVal}
          value={val}
          disabled={disabled}
          onChange={(value) => updatePortrait(field, value, range.label)}
          onResetDefault={() => resetPortraitField(field, range.label)}
        />
      );
    });

  const countModified = (specs: ReadonlyArray<{ field: PortraitField; step?: number }>) => {
    let modified = 0;
    for (const spec of specs) {
      if (!geometryAvailable && CHILD_SAFE_LOCKED_FIELD_SET.has(spec.field)) continue;
      const cap = !geometryAvailable ? CHILD_SAFE_MAX_BY_FIELD[spec.field] : undefined;
      const rawVal = portraitValue(spec.field);
      const rawDef = portraitDefault(spec.field);
      const val = cap !== undefined ? Math.min(rawVal, cap) : rawVal;
      const def = cap !== undefined ? Math.min(rawDef, cap) : rawDef;
      const tol = (spec.step ?? 0.01) * 0.45;
      if (Math.abs(val - def) > tol) {
        modified += 1;
      }
    }
    return modified;
  };

  const defaultLipstickShade: LipstickShade =
    (selectedFace !== null ? recipe.strength_overrides.lipstick_shade : presetDefaults.strength_overrides.lipstick_shade)
    ?? "bean_paste";
  const defaultLipstickFinish: LipstickFinish =
    (selectedFace !== null ? recipe.strength_overrides.lipstick_finish : presetDefaults.strength_overrides.lipstick_finish)
    ?? "satin";
  const defaultBlushShade: BlushShade =
    (selectedFace !== null ? recipe.strength_overrides.blush_shade : presetDefaults.strength_overrides.blush_shade)
    ?? "peach";
  const defaultContactLensShade: ContactLensShade =
    (selectedFace !== null ? recipe.strength_overrides.contact_lens_shade : presetDefaults.strength_overrides.contact_lens_shade)
    ?? "natural";

  const facialDetailModCount =
    FACIAL_DETAILS.reduce((acc, { field }) => {
      const curMod = settings.facial_details[field];
      const defMod = defaultSettings.facial_details[field];
      const cap = !geometryAvailable && field === "outer_flyaway_removal" ? CHILD_SAFE_MAX_OUTER_FLYAWAY : 1;
      const curStr = Math.min(curMod.strength, cap);
      const defStr = Math.min(defMod.strength, cap);
      const curActive = curMod.enabled && curStr > 0.0045;
      const defActive = defMod.enabled && defStr > 0.0045;
      const changed =
        curActive !== defActive ||
        (curActive && Math.abs(curStr - defStr) > 0.0045);
      return acc + (changed ? 1 : 0);
    }, 0) +
    (settings.facial_details.catchlight.enabled &&
    settings.facial_details.catchlight.strength > 0.0045 &&
    (settings.facial_details.catchlight_style ?? "natural") !==
      (defaultSettings.facial_details.catchlight_style ?? "natural")
      ? 1
      : 0);

  const lipstickShadeActive = portraitValue("lipstick") > 1e-4 || portraitDefault("lipstick") > 1e-4;
  const blushShadeActive = portraitValue("blush") > 1e-4 || portraitDefault("blush") > 1e-4;
  const lensShadeActive =
    geometryAvailable &&
    (portraitValue("contact_lens_tint") > 1e-4 || portraitDefault("contact_lens_tint") > 1e-4);
  const makeupShadeModCount =
    (lipstickShadeActive && currentLipstickShade !== defaultLipstickShade ? 1 : 0) +
    (lipstickShadeActive && currentLipstickFinish !== defaultLipstickFinish ? 1 : 0) +
    (blushShadeActive && currentBlushShade !== defaultBlushShade ? 1 : 0) +
    (lensShadeActive && currentContactLensShade !== defaultContactLensShade ? 1 : 0);

  const skinModCount =
    countModified(SKIN_WHITENING_SPECS) +
    (selectedFace === null ? countModified(SKIN_GLOBAL_TONE_SPECS) : 0);
  const detailModCount = countModified(WRINKLE_MAKEUP_SPECS) + facialDetailModCount;
  const makeupModCount = countModified(MAKEUP_STRENGTH_SPECS) + makeupShadeModCount;
  const clothingModCount = countModified(CLOTHING_RETOUCH_SPECS);
  const faceReshapeModCount =
    (geometryEnabled ? countModified(FACE_RESHAPE_SPECS) : 0) +
    (geometryEnabled !== (geometryAvailable && Boolean(presetDefaults.strength_overrides.allow_face_reshape))
      ? 1
      : 0);
  const bodyWarpSpecs = BODY_RESHAPE_SPECS.filter((spec) => spec.field !== "accessory_breast_removal");
  const bodyCleanupSpecs = BODY_RESHAPE_SPECS.filter((spec) => spec.field === "accessory_breast_removal");
  const bodyReshapeModCount =
    (bodyGeometryEnabled ? countModified(bodyWarpSpecs) : 0) +
    countModified(bodyCleanupSpecs) +
    (bodyGeometryEnabled !== (geometryAvailable && Boolean(presetDefaults.strength_overrides.allow_body_reshape))
      ? 1
      : 0);

  const diagMap = useMemo(() => {
    const map = new Map<number, FaceDiagnostic>();
    for (const item of faceDiagnostics) map.set(item.face_index, item);
    return map;
  }, [faceDiagnostics]);

  const activeDiagnostic = selectedFace !== null ? diagMap.get(selectedFace) : faceDiagnostics[0];
  const skinTierShortLabel = (tier?: string): string => {
    switch (tier) {
      case "very_light":
      case "fair":
        return tr("portraitRetouchSections.porcelain");
      case "light":
      case "light_medium":
        return tr("portraitRetouchSections.light");
      case "intermediate":
        return tr("portraitRetouchSections.warm");
      case "tan":
        return tr("portraitRetouchSections.tan");
      case "brown":
      case "deep":
      case "dark":
        return tr("portraitRetouchSections.bronze");
      default:
        return tr("portraitRetouchSections.skinDetected");
    }
  };
  const faceSummaryText = faceRegions.length
    ? tr("portraitRetouchSections.people", { count: faceRegions.length, value: activeDiagnostic ? ` · ${skinTierShortLabel(activeDiagnostic.skin_tone_tier)}` : "" })
    : tr("portraitRetouchSections.pending");

  const showPortraitPane = activeCategory === "all" || activeCategory === "portrait";
  const showMakeupPane = activeCategory === "all" || activeCategory === "makeup";
  const showClothingPane = activeCategory === "all" || activeCategory === "clothing";

  const renderFaceQuickBar = () => (
    <div className="face-card-strip" role="group" aria-label={tr("portraitRetouchSections.chooseRetouchSubject")}>
      <button
        type="button"
        className={`face-card face-card-all ${selectedFace === null ? "active" : ""}`}
        aria-pressed={selectedFace === null}
        onClick={() => onSelectFace(null)}
      >
        <span className="face-avatar-box face-avatar-all"><Sparkles size={15} aria-hidden="true" /></span>
        <span className="face-card-meta">
          <strong>{tr("portraitRetouchSections.everyone")}</strong>
          <small>{tr("portraitRetouchSections.adjustEveryone")}</small>
        </span>
        <span className="face-scope-tag">{tr("portraitRetouchSections.global")}</span>
      </button>

      {faceRegions.map((region) => {
        const diag = diagMap.get(region.face_index);
        const faceEdit = recipe.face_edits.find((edit) => edit.face_index === region.face_index);
        const hasOverride = Boolean(faceEdit && hasEffectiveFaceOverride(recipe, faceEdit));
        return (
          <button
            type="button"
            key={region.face_index}
            className={`face-card ${selectedFace === region.face_index ? "active" : ""}`}
            aria-pressed={selectedFace === region.face_index}
            onClick={() => onSelectFace(region.face_index)}
          >
            <FaceAvatar previewSrc={previewImage} box={region} index={region.face_index} />
            <span className="face-card-meta">
              <strong>{tr("communityPlazaView.portrait")} {region.face_index + 1}{hasOverride ? " " + tr("portraitRetouchSections.individual") : ""}</strong>
              <small>{diag ? skinTierShortLabel(diag.skin_tone_tier) : tr("portraitRetouchSections.individualEditing")}</small>
            </span>
          </button>
        );
      })}
    </div>
  );

  return (
    <>
      {/* ================= 大类：人像美化（分人 + 肤质 / 祛瑕 / 面部 / 美型） ================= */}
      <div className="inspector-category-pane" hidden={!showPortraitPane}>
        {/* 人脸识别与分人精修 */}
        <CollapsibleDetails
          className="edit-details panel-section face-switcher-card"
          autoOpen={faceRegions.length > 0 || selectedFace !== null}
          summary={
            <>
              <span className="summary-title-text">{tr("portraitRetouchSections.subjectsAndDetection")}</span>
              <small className="tnum">{faceSummaryText}</small>
            </>
          }
        >

          {renderFaceQuickBar()}

          {activeDiagnostic && (
            <details className="ita-diagnostic-details">
              <summary className="ita-diagnostic-summary">
                <span className="ita-banner-main">
                  <span className={`ita-tier-dot tier-${activeDiagnostic.skin_tone_tier}`} aria-hidden="true" />
                  <strong>{activeDiagnostic.whitening_hint}</strong>
                </span>
                <span className="ita-details-toggle-hint">{tr("portraitRetouchSections.details")}</span>
              </summary>
              <div className="ita-diagnostic-banner" role="status">
                <span className="ita-banner-metrics tnum">
                  ITA {activeDiagnostic.ita_deg}° · L* {activeDiagnostic.l_med} {tr("portraitRetouchSections.gain")} {Math.round(activeDiagnostic.effective_whitening_gain * 100)}%
                </span>
              </div>
            </details>
          )}

          <label
            className="geometry-toggle atelier-switch-row"
            title={tr("portraitRetouchSections.ageAndGenderDetectionAppliesGentle")}
          >
            <span>{tr("portraitRetouchSections.adaptiveGroupRetouch")}</span>
            <input
              type="checkbox"
              checked={recipe.strength_overrides.auto_subject_adaptation === true}
              onChange={(event) => onChange({
                ...recipe,
                strength_overrides: {
                  ...recipe.strength_overrides,
                  auto_subject_adaptation: event.target.checked,
                },
              }, event.target.checked ? tr("portraitRetouchSections.enableGroupRetouch") : tr("portraitRetouchSections.disableGroupRetouch"))}
            />
          </label>

          {selectedFace !== null && (
            <label className="field">
              <span>{tr("communityPlazaView.portrait")} {selectedFace + 1} {tr("portraitRetouchSections.profile")}</span>
              <select
                aria-label={tr("portraitRetouchSections.personProfile", { value: selectedFace + 1 })}
                value={currentFaceEdit?.overrides.subject_role_override ?? "auto"}
                onChange={(event) => {
                  const role = event.target.value as SubjectRoleOverride;
                  if (role === "auto") {
                    onChange(
                      clearFaceStrengthField(recipe, selectedFace, "subject_role_override"),
                      tr("portraitRetouchSections.detectPersonAutomatically", { value: selectedFace + 1 }),
                    );
                  } else {
                    onChange(
                      setFaceStrength(recipe, selectedFace, "subject_role_override", role),
                      tr("portraitRetouchSections.setPersonTo", { value: selectedFace + 1, role: SUBJECT_ROLE_OPTIONS.find((o) => o.id === role)?.label ?? role }),
                    );
                  }
                }}
              >
                {SUBJECT_ROLE_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>{opt.label}</option>
                ))}
              </select>
            </label>
          )}

          {selectedFace !== null && currentFaceEdit && hasEffectiveFaceOverride(recipe, currentFaceEdit) && (
            <div className="face-override-actions">
              <span className="person-hint">{tr("portraitRetouchSections.editingPerson")} {selectedFace + 1} {tr("portraitRetouchSections.only")}</span>
              <button
                type="button"
                className="btn btn-glass btn-xs"
                onClick={() => onChange(clearFaceStrengths(recipe, selectedFace), historyMessage("portraitRetouchSections.resetPerson2", { value: selectedFace + 1 }))}
              >
                {tr("portraitRetouchSections.useGlobalSettings")}
              </button>
            </div>
          )}
        </CollapsibleDetails>

        {/* 人像美化 4 项清晰子分类标签 */}
        <div className="atelier-subtabs" role="tablist" aria-label={tr("portraitRetouchSections.portraitSections")}>
          {([
            { id: "skin", label: tr("portraitRetouchSections.skin"), count: skinModCount },
            { id: "detail", label: tr("portraitRetouchSections.details2"), count: detailModCount },
            { id: "face", label: tr("portraitRetouchSections.reshape"), count: faceReshapeModCount },
            { id: "body", label: tr("portraitRetouchSections.body"), count: bodyReshapeModCount },
          ] as const).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={portraitSubTab === tab.id}
              className={`atelier-subtab-btn ${portraitSubTab === tab.id ? "is-active" : ""}`}
              onClick={() => setPortraitSubTab(tab.id)}
            >
              <span>{tab.label}</span>
              {tab.count > 0 && <span className="subtab-mod-dot" aria-hidden="true" />}
            </button>
          ))}
        </div>

        {/* 子类 1：磨皮与肤色调整 */}
        <div className="atelier-subpane" hidden={activeCategory !== "all" && portraitSubTab !== "skin"}>
          <div className="atelier-group-head">
            <span className="atelier-group-title">{tr("portraitRetouchSections.skinAndTone")}</span>
            {skinModCount > 0 ? (
              <small className="section-mod-count tnum">{tr("portraitRetouchSections.edited")} {skinModCount} {tr("appSettingsDialog.items")}</small>
            ) : (
              <small>{tr("portraitRetouchSections.clickToEnterDoubleClickTo")}</small>
            )}
          </div>
          <div className="slider-stack">
            {renderPortraitSpecs(SKIN_WHITENING_SPECS)}
            {selectedFace === null && renderPortraitSpecs(SKIN_GLOBAL_TONE_SPECS)}
            {!bodyToneAvailable && (
              <div role="status" className="person-hint text-warn">
                {tr("portraitRetouchSections.bodyToneMatchingRequiresPoseAnd")}
              </div>
            )}
          </div>
        </div>

        {/* 子类 2：面部瑕疵与细节 */}
        <div className="atelier-subpane" hidden={activeCategory !== "all" && portraitSubTab !== "detail"}>
          <div className="atelier-group-head">
            <span className="atelier-group-title">{tr("portraitRetouchSections.blemishesAndDetails")}</span>
            {detailModCount > 0 ? (
              <small className="section-mod-count tnum">{tr("portraitRetouchSections.edited")} {detailModCount} {tr("appSettingsDialog.items")}</small>
            ) : (
              <small>{tr("portraitRetouchSections.darkCirclesSmileLinesCatchlights")}</small>
            )}
          </div>
          <div className="slider-stack">
            {renderPortraitSpecs(WRINKLE_MAKEUP_SPECS)}
            <div className="edit-subdivider">{tr("portraitRetouchSections.facialDetailAndCatchlightToggles")}</div>
            <div className="facial-detail-pack">
              {FACIAL_DETAILS.map(({ field, label }) => {
                const outerCap = !geometryAvailable && field === "outer_flyaway_removal" ? CHILD_SAFE_MAX_OUTER_FLYAWAY : 1;
                const rawFallback =
                  defaultSettings.facial_details[field].strength > 1e-4
                    ? defaultSettings.facial_details[field].strength
                    : DEFAULT_FACIAL_DETAIL_STRENGTHS[field];
                const fallbackStrength = Math.min(outerCap, rawFallback);
                const curStrength = Math.min(outerCap, settings.facial_details[field].strength);
                return (
                  <div className="facial-detail-control" key={field}>
                    <label className="detail-toggle atelier-switch-row">
                      <span>{label}</span>
                      <input
                        type="checkbox"
                        checked={settings.facial_details[field].enabled}
                        onChange={(event) => {
                          const enabled = event.target.checked;
                          const needsStrengthSeed =
                            enabled && settings.facial_details[field].strength <= 1e-4;
                          updateFacial(
                            field,
                            needsStrengthSeed
                              ? { enabled: true, strength: fallbackStrength }
                              : { enabled },
                          );
                        }}
                      />
                    </label>
                    <OpticalSlider
                      label={tr("presetStackPanel.strength", { label })}
                      min={0}
                      max={outerCap}
                      capLabel={outerCap < 1 ? tr("portraitRetouchSections.childLimit", { value: Math.round(outerCap * 100) }) : undefined}
                      capTitle={outerCap < 1 ? tr("portraitRetouchSections.childPresetCapStandardPresetsAllow") : undefined}
                      defaultValue={
                        settings.facial_details[field].enabled
                          ? fallbackStrength
                          : curStrength
                      }
                      value={curStrength}
                      disabled={!settings.facial_details[field].enabled}
                      onChange={(value) => updateFacial(field, { strength: Math.min(outerCap, value) })}
                    />
                  {field === "catchlight" && settings.facial_details.catchlight.enabled && (
                    <div className="makeup-shade-row" role="group" aria-label={tr("portraitRetouchSections.catchlightShape2")}>
                      <span className="makeup-shade-label">{tr("portraitRetouchSections.catchlightShape2")}</span>
                      <div className="makeup-shade-chips">
                        {CATCHLIGHT_STYLE_OPTIONS.map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            className={`makeup-shade-chip ${currentCatchlightStyle === opt.id ? "active" : ""}`}
                            aria-pressed={currentCatchlightStyle === opt.id}
                            onClick={() => updateCatchlightStyle(opt.id, opt.label)}
                          >
                            <span>{opt.label}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* 子类 3：面部重塑 */}
        <div className="atelier-subpane" hidden={activeCategory !== "all" && portraitSubTab !== "face"}>
          <div className="atelier-group-head">
            <span className="atelier-group-title">{tr("portraitRetouchSections.reshape")}</span>
            <small className={geometryAvailable ? (faceReshapeModCount > 0 ? "section-mod-count tnum" : "tag-unlocked") : "tag-locked"}>
              {geometryAvailable
                ? faceReshapeModCount > 0
                  ? tr("portraitRetouchSections.adjusted", { faceReshapeModCount })
                  : <><Unlock size={11} aria-hidden="true" /> {tr("portraitRetouchSections.unlocked")}</>
                : <><Lock size={11} aria-hidden="true" /> {tr("portraitRetouchSections.childLock")}</>}
            </small>
          </div>
          <div className="slider-stack">
            {!geometryAvailable && (
              <div className="child-safe-guard-box">
                <p className="person-hint">{tr("portraitRetouchSections.reshapingIsLockedForChildrenUse")}</p>
                <div className="guard-switch-btns">
                  <button type="button" className="btn btn-glass btn-xs" onClick={() => onSelectPreset("studio_portrait")}>
                    {tr("portraitRetouchSections.switchToCoutureStudio")}
                  </button>
                  <button type="button" className="btn btn-glass btn-xs" onClick={() => onSelectPreset("commercial_portrait")}>
                    {tr("portraitRetouchSections.switchToCommercialPro")}
                  </button>
                </div>
              </div>
            )}
            <label className="geometry-toggle atelier-switch-row" title={tr("portraitRetouchSections.availableInStandardPresetsLockedFor")}>
              <span>{tr("portraitRetouchSections.enableReshaping")}</span>
              <input
                type="checkbox"
                disabled={!geometryAvailable}
                checked={geometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: { ...recipe.strength_overrides, allow_face_reshape: event.target.checked },
                }, tr("portraitRetouchSections.enableReshaping"))}
              />
            </label>
            {geometryEnabled && (
              <div className="slider-stack">
                {renderPortraitSpecs(FACE_RESHAPE_SPECS)}
              </div>
            )}
          </div>
        </div>

        {/* 子类 4：全身美型 */}
        <div className="atelier-subpane" hidden={activeCategory !== "all" && portraitSubTab !== "body"}>
          <div className="atelier-group-head">
            <span className="atelier-group-title">{tr("portraitRetouchSections.bodyShapingAndPosture")}</span>
            <small className={geometryAvailable ? (bodyReshapeModCount > 0 ? "section-mod-count tnum" : "tag-unlocked") : "tag-locked"}>
              {geometryAvailable
                ? bodyReshapeModCount > 0
                  ? tr("portraitRetouchSections.adjusted", { faceReshapeModCount: bodyReshapeModCount })
                  : <><Unlock size={11} aria-hidden="true" /> {tr("portraitRetouchSections.unlocked")}</>
                : <><Lock size={11} aria-hidden="true" /> {tr("portraitRetouchSections.childLock")}</>}
            </small>
          </div>
          <div className="slider-stack">
            {!geometryAvailable && (
              <div className="child-safe-guard-box">
                <p className="person-hint">{tr("portraitRetouchSections.childPresetDisablesBodyWarpingAnd")}</p>
                <div className="guard-switch-btns">
                  <button type="button" className="btn btn-glass btn-xs" onClick={() => onSelectPreset("commercial_portrait")}>
                    {tr("portraitRetouchSections.switchToCommercialPro")}
                  </button>
                </div>
              </div>
            )}
            {bodyUnavailable && (
              <div role="status" className="person-hint text-warn">
                {!bodyToneAvailable
                  ? tr("portraitRetouchSections.bodyHandAndUnderarmAdjustmentsRequire")
                  : tr("portraitRetouchSections.poseUnreliableOftenDueToA")}
              </div>
            )}
            {renderPortraitSpecs(bodyCleanupSpecs)}
            <label className="geometry-toggle atelier-switch-row" title={tr("portraitRetouchSections.availableInStandardPresetsLockedFor")}>
              <span>{tr("portraitRetouchSections.enableBodyShaping")}</span>
              <input
                type="checkbox"
                disabled={!geometryAvailable || bodyUnavailable}
                checked={bodyGeometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: { ...recipe.strength_overrides, allow_body_reshape: event.target.checked },
                }, tr("portraitRetouchSections.enableBodyShaping"))}
              />
            </label>
            {bodyGeometryEnabled && (
              <div className="slider-stack">
                {renderPortraitSpecs(bodyWarpSpecs)}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* ================= 大类：精致妆容 ================= */}
      <div className="inspector-category-pane makeup-section" hidden={!showMakeupPane}>
        {faceRegions.length > 1 && (
          <div className="atelier-compact-faces">{renderFaceQuickBar()}</div>
        )}
        <div className="atelier-group-head">
          <span className="atelier-group-title">{tr("portraitRetouchSections.makeupAdjustments")}</span>
          {makeupModCount > 0 ? (
            <small className="section-mod-count tnum">{tr("portraitRetouchSections.edited")} {makeupModCount} {tr("appSettingsDialog.items")}</small>
          ) : (
            <small>{selectedFace !== null ? tr("portraitRetouchSections.person2", { value: selectedFace + 1 }) : tr("portraitRetouchSections.lipsBlushContourLenses")}</small>
          )}
        </div>
        <div className="slider-stack">
          {MAKEUP_STRENGTH_SPECS.map((spec) => {
            const historyLabel = spec.historyLabel ?? spec.label;
            const lockedByChildSafe = !geometryAvailable && CHILD_SAFE_LOCKED_FIELD_SET.has(spec.field);
            const childSafeCap = !geometryAvailable && !lockedByChildSafe ? CHILD_SAFE_MAX_BY_FIELD[spec.field] : undefined;
            const boundedMax = childSafeCap !== undefined ? Math.min(spec.max, childSafeCap) : spec.max;
            const cappedByChildSafe = childSafeCap !== undefined && childSafeCap < spec.max;
            const defaultVal = lockedByChildSafe ? 0 : Math.min(boundedMax, portraitDefault(spec.field));
            const val = lockedByChildSafe ? 0 : Math.min(boundedMax, portraitValue(spec.field));
            return (
              <Fragment key={spec.field}>
                <OpticalSlider
                  label={spec.label}
                  hint={spec.hint}
                  min={spec.min}
                  max={boundedMax}
                  capLabel={
                    lockedByChildSafe
                      ? tr("portraitRetouchSections.childLock")
                      : cappedByChildSafe
                        ? tr("portraitRetouchSections.childLimit", { value: Math.round(boundedMax * 100) })
                        : undefined
                  }
                  capTitle={
                    lockedByChildSafe
                      ? tr("portraitRetouchSections.lockedByTheChildPresetSwitch")
                      : cappedByChildSafe
                        ? tr("portraitRetouchSections.childPresetCapStandardPresetsAllow")
                        : undefined
                  }
                  defaultValue={defaultVal}
                  value={val}
                  disabled={lockedByChildSafe}
                  onChange={(nextVal) => updatePortrait(spec.field, nextVal, historyLabel)}
                  onResetDefault={() => resetPortraitField(spec.field, historyLabel)}
                />
                {spec.field === "lipstick" && (
                  <>
                    <div className="makeup-shade-row" role="group" aria-label={tr("portraitRetouchSections.lipColors")}>
                      <span className="makeup-shade-label">{tr("portraitRetouchSections.lipColors")}</span>
                      <div className="makeup-shade-chips">
                        {LIPSTICK_SHADE_OPTIONS.map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            className={`makeup-shade-chip ${currentLipstickShade === opt.id ? "active" : ""}`}
                            aria-pressed={currentLipstickShade === opt.id}
                            onClick={() => updateShade("lipstick_shade", opt.id, historyMessage("portraitRetouchSections.lipColor", { label: opt.label }))}
                          >
                            <span className="shade-swatch-dot" style={{ backgroundColor: opt.color }} aria-hidden="true" />
                            <span>{opt.label}</span>
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="makeup-shade-row" role="group" aria-label={tr("portraitRetouchSections.lipFinish")}>
                      <span className="makeup-shade-label">{tr("portraitRetouchSections.lipFinish")}</span>
                      <div className="makeup-shade-chips">
                        {LIPSTICK_FINISH_OPTIONS.map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            className={`makeup-shade-chip ${currentLipstickFinish === opt.id ? "active" : ""}`}
                            aria-pressed={currentLipstickFinish === opt.id}
                            onClick={() => updateShade("lipstick_finish", opt.id, historyMessage("portraitRetouchSections.lipFinish2", { label: opt.label }))}
                          >
                            <span>{opt.label}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  </>
                )}
                {spec.field === "blush" && (
                  <div className="makeup-shade-row" role="group" aria-label={tr("portraitRetouchSections.blushShades")}>
                    <span className="makeup-shade-label">{tr("portraitRetouchSections.blushShades")}</span>
                    <div className="makeup-shade-chips">
                      {BLUSH_SHADE_OPTIONS.map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          className={`makeup-shade-chip ${currentBlushShade === opt.id ? "active" : ""}`}
                          aria-pressed={currentBlushShade === opt.id}
                          onClick={() => updateShade("blush_shade", opt.id, historyMessage("portraitRetouchSections.blush", { label: opt.label }))}
                        >
                          <span className="shade-swatch-dot" style={{ backgroundColor: opt.color }} aria-hidden="true" />
                          <span>{opt.label}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {spec.field === "contact_lens_tint" && (
                  <div className="makeup-shade-row" role="group" aria-label={tr("portraitRetouchSections.lensColors")}>
                    <span className="makeup-shade-label">{tr("portraitRetouchSections.lensColors")}</span>
                    <div className="makeup-shade-chips">
                      {CONTACT_LENS_SHADE_OPTIONS.map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          disabled={lockedByChildSafe}
                          className={`makeup-shade-chip ${currentContactLensShade === opt.id ? "active" : ""}`}
                          aria-pressed={currentContactLensShade === opt.id}
                          onClick={() => updateShade("contact_lens_shade", opt.id, historyMessage("portraitRetouchSections.lens", { label: opt.label }))}
                        >
                          <span className="shade-swatch-dot" style={{ backgroundColor: opt.color }} aria-hidden="true" />
                          <span>{opt.label}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </Fragment>
            );
          })}
        </div>
      </div>

      {/* ================= 大类：服饰美化 ================= */}
      <div className="inspector-category-pane clothing-section" hidden={!showClothingPane}>
        <div className="atelier-group-head">
          <span className="atelier-group-title">{tr("inspectorCategoryRail.clothingRetouch")}</span>
          {clothingModCount > 0 ? (
            <small className="section-mod-count tnum">{tr("portraitRetouchSections.edited")} {clothingModCount} {tr("appSettingsDialog.items")}</small>
          ) : (
            <small>{selectedFace !== null ? tr("portraitRetouchSections.person2", { value: selectedFace + 1 }) : tr("portraitRetouchSections.creasesAndLint")}</small>
          )}
        </div>
        <div className="slider-stack">
          {renderPortraitSpecs(CLOTHING_RETOUCH_SPECS)}

          {onShowClothingMask && (
            <>
              <div className="edit-subdivider">{tr("portraitRetouchSections.clothingDetection")}</div>
              <div className="semantic-clothing-controls">
                <div className={`person-hint ${clothingCoverage !== null && clothingCoverage < 0.001 ? "text-warn" : ""}`} role="status">
                  {!clothingModelAvailable ? tr("editWorkbench.clothingModelUnavailable") : clothingCoverage === null
                    ? (previewReady ? tr("editWorkbench.clothingMaskUnavailable") : tr("editWorkbench.detectingClothing"))
                    : clothingCoverage < 0.001
                      ? tr("editWorkbench.noReliableClothingRegionDetected")
                      : tr("portraitRetouchSections.clothingDetectedOfFrame", { value: (clothingCoverage * 100).toFixed(1) })}
                </div>
                <label className="geometry-toggle atelier-switch-row">
                  <span>{tr("editWorkbench.overlayClothingMask")}</span>
                  <input
                    type="checkbox"
                    aria-label={tr("editWorkbench.overlayClothingMask")}
                    disabled={!clothingMaskAvailable || clothingUnavailable}
                    checked={showClothingMask}
                    onChange={(event) => onShowClothingMask(event.target.checked)}
                  />
                </label>
                {onJumpClothingColor && (
                  <button
                    type="button"
                    className="btn btn-glass btn-sm"
                    onClick={onJumpClothingColor}
                  >
                    <SlidersHorizontal size={13} aria-hidden="true" />
                    <span>{tr("portraitRetouchSections.goToColorClothing")}</span>
                  </button>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </>
  );
}

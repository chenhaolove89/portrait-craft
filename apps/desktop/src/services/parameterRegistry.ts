import { tr } from "../i18n";
/**
 * Single source of truth for Portrait Craft desktop retouch parameters:
 * slider metadata, enum swatches, child-safe bounds, sync field groups,
 * geometry field alignment with backend `core/models.py`, and defaults normalization.
 */

import type {
  BlushShade,
  CatchlightStyle,
  ContactLensShade,
  FaceEdit,
  FaceRetouchOverrides,
  FacialDetailModuleKey,
  LipstickFinish,
  LipstickShade,
  RelightPreset,
  RelightSettings,
  RestoreMode,
  RetouchStrengths,
  SubjectRoleOverride,
  VirtualLightSource,
  WorkbenchRecipe,
} from "../types/api";

export type NumericFaceField = {
  [K in keyof FaceRetouchOverrides]-?: Exclude<FaceRetouchOverrides[K], undefined> extends number ? K : never;
}[keyof FaceRetouchOverrides];

export type PortraitField = NumericFaceField | "warmth_shift" | "highlight_recovery" | "shadow_lift";

export interface PortraitRangeSpec<K = PortraitField> {
  field: K;
  label: string;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  suffix?: string;
  defaultValue?: number;
  hint?: string;
}

/** 16 facial warp fields matching backend `portrait_craft.core.models.FACE_GEOMETRY_FIELDS`. */
export const FACE_GEOMETRY_FIELDS = [
  "eye_size", "nose_width", "mouth_width", "jaw_slim",
  "cheekbone_slim", "smooth_face_contour", "chin_length", "face_scale",
  "smile_lift", "hairline_height", "hair_volume", "double_chin_removal",
  "eye_distance", "eye_symmetry", "brow_symmetry", "head_tilt_correct",
] as const satisfies readonly NumericFaceField[];

/** 12 body warp fields matching backend `portrait_craft.core.models.BODY_GEOMETRY_FIELDS`. */
export const BODY_GEOMETRY_FIELDS = [
  "head_scale", "shoulder_width", "waist_slim", "arm_slim",
  "hip_width", "leg_slim", "leg_length",
  "swan_neck", "trapezius_slim", "accessory_breast_removal", "shoulder_balance", "full_body_height",
] as const satisfies readonly NumericFaceField[];

export const ALL_GEOMETRY_STRENGTH_FIELDS = [
  ...FACE_GEOMETRY_FIELDS,
  ...BODY_GEOMETRY_FIELDS,
] as const satisfies readonly NumericFaceField[];

export const BODY_DEPENDENT_PORTRAIT_FIELDS: ReadonlySet<PortraitField> = new Set<PortraitField>([
  "body_skin_smoothing",
  "body_skin_evenness",
  "hand_beautify",
  "underarm_cleanup",
  ...BODY_GEOMETRY_FIELDS,
]);

export const CHILD_SAFE_MAX_SKIN_SMOOTHING = 0.35;
export const CHILD_SAFE_MAX_WRINKLE_SCULPT = 0.45;
export const CHILD_SAFE_MAX_WHITENING = 0.25;
export const CHILD_SAFE_MAX_SKIN_TONE_UNIFY = 0.35;
export const CHILD_SAFE_MAX_TEETH_NEATNESS = 0.35;
export const CHILD_SAFE_MAX_NECK_WRINKLE = 0.25;
export const CHILD_SAFE_MAX_HAIR_SHINE = 0.2;
export const CHILD_SAFE_MAX_LIP_WRINKLE = 0.25;
export const CHILD_SAFE_MAX_IRIS_CLARITY = 0.25;
export const CHILD_SAFE_MAX_OUTER_FLYAWAY = 0.45;

/** Non-geometry strength fields unconditionally zeroed by backend `engine.py`/`skin.py`/`makeup.py` when `child_safe=True`. */
export const CHILD_SAFE_ZEROED_NON_GEOMETRY_FIELDS = [
  "mole_removal",
  "gummy_smile_reduce",
  "hair_part_fill",
  "hairline_fluff_fill",
  "white_hair_darken",
  "hair_root_touchup",
  "aegyo_sal",
  "eyebrow_fill",
  "contact_lens_tint",
  "dewy_skin_highlight",
] as const satisfies readonly NumericFaceField[];

/** All strength fields (geometry + non-geometry) locked to 0 when `child_safe=True`. */
export const CHILD_SAFE_LOCKED_FIELDS = [
  ...ALL_GEOMETRY_STRENGTH_FIELDS,
  ...CHILD_SAFE_ZEROED_NON_GEOMETRY_FIELDS,
] as const satisfies readonly NumericFaceField[];

export const CHILD_SAFE_LOCKED_FIELD_SET: ReadonlySet<string> = new Set(CHILD_SAFE_LOCKED_FIELDS);

export const CHILD_SAFE_CAPPED_FIELDS = [
  "skin_smoothing",
  "fine_wrinkle_removal",
  "smile_line_sculpt",
  "skin_whitening",
  "skin_tone_unify",
  "teeth_neatness",
  "neck_wrinkle_removal",
  "hair_shine",
  "lip_wrinkle_smooth",
  "iris_clarity",
] as const satisfies readonly NumericFaceField[];

export const CHILD_SAFE_MAX_BY_FIELD: Readonly<Partial<Record<PortraitField, number>>> = {
  skin_smoothing: CHILD_SAFE_MAX_SKIN_SMOOTHING,
  fine_wrinkle_removal: CHILD_SAFE_MAX_WRINKLE_SCULPT,
  smile_line_sculpt: CHILD_SAFE_MAX_WRINKLE_SCULPT,
  skin_whitening: CHILD_SAFE_MAX_WHITENING,
  skin_tone_unify: CHILD_SAFE_MAX_SKIN_TONE_UNIFY,
  teeth_neatness: CHILD_SAFE_MAX_TEETH_NEATNESS,
  neck_wrinkle_removal: CHILD_SAFE_MAX_NECK_WRINKLE,
  hair_shine: CHILD_SAFE_MAX_HAIR_SHINE,
  lip_wrinkle_smooth: CHILD_SAFE_MAX_LIP_WRINKLE,
  iris_clarity: CHILD_SAFE_MAX_IRIS_CLARITY,
};

export const SKIN_WHITENING_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "skin_whitening", get label() { return tr("parameterRegistry.skinBrightening"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.detectUndertonesAndBrightenSkinNaturally"); } },
  { field: "skin_tone_unify", get label() { return tr("parameterRegistry.evenSkinTone"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.evenOutDullAreasTanLines"); } },
  { field: "neutral_gray", get label() { return tr("parameterRegistry.dodgeAndBurn"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.balanceLightAndShadeWithTwo"); } },
  { field: "body_skin_tone", get label() { return tr("parameterRegistry.matchBodySkinTone"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.blendSkinTonesAcrossTheFace"); } },
  { field: "blemish_removal", get label() { return tr("parameterRegistry.clearAcneAndMarks"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.removePimplesAndRedMarksWhile"); } },
  { field: "freckle_reduction", get label() { return tr("parameterRegistry.fadeSpots"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.reduceFrecklesAndSunSpotsWhile"); } },
  { field: "mole_removal", get label() { return tr("parameterRegistry.removeMoles"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.raiseTheSliderToRemoveMoles"); } },
  { field: "skin_smoothing", get label() { return tr("parameterRegistry.dewySmoothing"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.softenRoughPatchesForAClear"); } },
  { field: "preserve_texture", get label() { return tr("parameterRegistry.keepSkinTexture"); }, min: 0.72, max: 1, suffix: "%", defaultValue: 0.92, get hint() { return tr("parameterRegistry.controlHowMuchNaturalPoreAnd"); } },
  { field: "body_skin_smoothing", get label() { return tr("parameterRegistry.smoothBodySkin"); }, min: 0, max: 1 },
  { field: "body_skin_evenness", get label() { return tr("parameterRegistry.evenBodySkinTone"); }, min: 0, max: 1 },
  { field: "hand_beautify", get label() { return tr("parameterRegistry.retouchHands"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.lightenDarkKnucklesAndLinesWhile"); } },
];

export const SKIN_GLOBAL_TONE_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "warmth_shift", get label() { return tr("parameterRegistry.skinWarmth"); }, min: -1, max: 1 },
  { field: "highlight_recovery", get label() { return tr("parameterRegistry.facialHighlights"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.gentlyToneDownBrightSpotsOn"); } },
  { field: "shadow_lift", get label() { return tr("parameterRegistry.liftShadows"); }, min: 0, max: 1 },
];

export const WRINKLE_MAKEUP_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "eye_bag_removal", get label() { return tr("parameterRegistry.reduceDarkCirclesAndBags"); }, min: 0, max: 1 },
  { field: "fine_wrinkle_removal", get label() { return tr("parameterRegistry.softenEyeLines"); }, min: 0, max: 1 },
  { field: "nasolabial_fold", get label() { return tr("parameterRegistry.softenSmileLines"); }, min: 0, max: 1 },
  { field: "smile_line_sculpt", get label() { return tr("parameterRegistry.softenMouthLines"); }, min: 0, max: 1 },
  { field: "double_chin_removal", get label() { return tr("parameterRegistry.reduceDoubleChin"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.defineTheJawlineAndSoftenShadows"); } },
  { field: "neck_wrinkle_removal", get label() { return tr("parameterRegistry.softenNeckLines"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.fadeNeckCreasesWhileKeepingCollarbone"); } },
  { field: "shine_removal", get label() { return tr("parameterRegistry.reduceShine"); }, min: 0, max: 1 },
  { field: "eyeglass_glare_removal", get label() { return tr("parameterRegistry.removeLensGlare"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.clearLensReflectionsWhileKeepingFrames"); } },
  { field: "under_eye_cleanup", get label() { return tr("parameterRegistry.brightenTearTroughs"); }, min: 0, max: 1 },
  { field: "dodge_burn", get label() { return tr("parameterRegistry.defineFeatures"); }, min: 0, max: 1 },
  { field: "eye_white", get label() { return tr("parameterRegistry.brightenEyes"); }, min: 0, max: 1 },
  { field: "eye_redness_removal", get label() { return tr("parameterRegistry.reduceEyeRedness"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.clearRednessInTheWhitesWithout"); } },
  { field: "teeth_whitening", get label() { return tr("parameterRegistry.whitenTeeth"); }, min: 0, max: 1 },
  { field: "teeth_neatness", get label() { return tr("parameterRegistry.repairTeeth"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.fillDarkGapsForAMore"); } },
  { field: "gummy_smile_reduce", get label() { return tr("parameterRegistry.reduceGumExposure"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.adjustTheUpperLipCurveTo"); } },
  { field: "lip_color", get label() { return tr("parameterRegistry.refreshLipColor"); }, min: 0, max: 1 },
  { field: "lip_wrinkle_smooth", get label() { return tr("parameterRegistry.smoothLipLines"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.softenDryLinesAndFlakesWhile"); } },
  { field: "eyebrow_detail", get label() { return tr("parameterRegistry.defineBrows"); }, min: 0, max: 1 },
  { field: "hair_part_fill", get label() { return tr("parameterRegistry.fillHairPart"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.narrowThePartForAFuller"); } },
  { field: "hairline_fluff_fill", get label() { return tr("parameterRegistry.fillHairline"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.addFineHairsFollowingTheNatural"); } },
  { field: "hair_shine", get label() { return tr("parameterRegistry.hairShine"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.bringOutSmoothHighlightsAndDepth"); } },
  { field: "white_hair_darken", get label() { return tr("parameterRegistry.darkenGrayHair"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.darkenSilverStrandsWhileKeepingTheir"); } },
  { field: "hair_root_touchup", get label() { return tr("parameterRegistry.touchUpRoots"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.blendDarkRootsIntoDyedHair"); } },
  { field: "underarm_cleanup", get label() { return tr("parameterRegistry.lightenUnderarms"); }, min: 0, max: 1 },
];

export const CLOTHING_RETOUCH_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "clothing_dewrinkle", get label() { return tr("parameterRegistry.smoothClothing"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.smoothSuitsShirtsAndDressesWhile"); } },
  { field: "clothing_lint_removal", get label() { return tr("parameterRegistry.removeLint"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.clearDustAndLintFromDark"); } },
];

export const MAKEUP_STRENGTH_SPECS: ReadonlyArray<PortraitRangeSpec<PortraitField> & { historyLabel?: string }> = [
  { field: "lipstick", get label() { return tr("parameterRegistry.lipstick"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.applySheerColorThatFollowsNatural"); } },
  { field: "blush", get label() { return tr("parameterRegistry.blush"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.blendAHealthyFlushOverThe"); } },
  { field: "eyeshadow", get label() { return tr("parameterRegistry.eyeshadow"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.addDepthToTheCreaseWhile"); } },
  { field: "aegyo_sal", get label() { return tr("parameterRegistry.underEyeHighlight"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.gentlyHighlightTheLowerLidsTo"); } },
  { field: "contour", get label() { return tr("parameterRegistry.contourAndHighlight"); }, get historyLabel() { return tr("parameterRegistry.contourAndHighlight"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.highlightTheTZoneAndDefine"); } },
  { field: "eyebrow_fill", get label() { return tr("parameterRegistry.fillBrows"); }, get historyLabel() { return tr("parameterRegistry.fillBrows"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.fillGapsAndSparseTailsIn"); } },
  { field: "iris_clarity", get label() { return tr("parameterRegistry.irisClarity"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.clarifyIrisDetailWhilePreservingColor"); } },
  { field: "contact_lens_tint", get label() { return tr("parameterRegistry.coloredContacts"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.blendColorIntoTheIrisFor"); } },
  { field: "dewy_skin_highlight", get label() { return tr("parameterRegistry.dewyGlow"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.addSubtleShineToTheNose"); } },
];

export const FACIAL_DETAILS: { field: FacialDetailModuleKey; label: string }[] = [
  { field: "flyaway_removal", get label() { return tr("parameterRegistry.clearForeheadFlyaways"); } },
  { field: "outer_flyaway_removal", get label() { return tr("parameterRegistry.clearStrayHairs"); } },
  { field: "teeth_whitening", get label() { return tr("parameterRegistry.extraTeethWhitening"); } },
  { field: "catchlight", get label() { return tr("parameterRegistry.catchlight"); } },
];

export const CATCHLIGHT_STYLE_OPTIONS: ReadonlyArray<{ id: CatchlightStyle; label: string }> = [
  { id: "natural", get label() { return tr("parameterRegistry.naturalClarity"); } },
  { id: "crescent", get label() { return tr("parameterRegistry.softCrescent"); } },
  { id: "octabox", get label() { return tr("parameterRegistry.octagonalSoftbox"); } },
  { id: "ring", get label() { return tr("parameterRegistry.beautyRingLight"); } },
  { id: "window", get label() { return tr("parameterRegistry.windowLight"); } },
  { id: "dual_dot", get label() { return tr("parameterRegistry.twinHighlights"); } },
];
export const VALID_CATCHLIGHT_STYLES: readonly CatchlightStyle[] = CATCHLIGHT_STYLE_OPTIONS.map((o) => o.id);

export const FACE_RESHAPE_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "eye_size", get label() { return tr("parameterRegistry.enlargeEyes"); }, min: -1, max: 1 },
  { field: "eye_symmetry", get label() { return tr("parameterRegistry.balanceEyeSize"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.balanceEyeOpeningWhileKeepingPerspective"); } },
  { field: "brow_symmetry", get label() { return tr("parameterRegistry.levelBrows"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.alignTheBrowsWithoutStretchingSkin"); } },
  { field: "eye_distance", get label() { return tr("parameterRegistry.eyeSpacing"); }, min: -1, max: 1, get hint() { return tr("parameterRegistry.adjustTheDistanceBetweenTheEyes"); } },
  { field: "head_tilt_correct", get label() { return tr("parameterRegistry.straightenHead"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.correctHeadTiltWhileKeepingBackground"); } },
  { field: "nose_width", get label() { return tr("parameterRegistry.slimNose"); }, min: -1, max: 1 },
  { field: "mouth_width", get label() { return tr("parameterRegistry.mouthSize"); }, min: -1, max: 1 },
  { field: "smile_lift", get label() { return tr("parameterRegistry.liftSmile"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.gentlyLiftTheCornersOfThe"); } },
  { field: "smooth_face_contour", get label() { return tr("parameterRegistry.smoothFaceContour"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.softenProminentCheekbonesAndJawAngles"); } },
  { field: "jaw_slim", get label() { return tr("parameterRegistry.narrowJaw"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.taperTheJawlineWhilePreservingFront"); } },
  { field: "cheekbone_slim", get label() { return tr("parameterRegistry.narrowCheekbones"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.softenProminentCheekbonesForSmootherContours"); } },
  { field: "chin_length", get label() { return tr("parameterRegistry.chinLength"); }, min: -1, max: 1 },
  { field: "face_scale", get label() { return tr("parameterRegistry.smallerFace"); }, min: -1, max: 1, get hint() { return tr("parameterRegistry.adjustFaceSizeInProportionTo"); } },
  { field: "hairline_height", get label() { return tr("parameterRegistry.hairlineHeight"); }, min: -1, max: 1, get hint() { return tr("parameterRegistry.moveLeftSlightlyToLowerA"); } },
  { field: "hair_volume", get label() { return tr("parameterRegistry.crownVolume"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.addVolumeAtTheCrownTo"); } },
];

export const BODY_RESHAPE_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "head_scale", get label() { return tr("parameterRegistry.smallerHead"); }, min: -1, max: 1 },
  { field: "swan_neck", get label() { return tr("parameterRegistry.lengthenNeck"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.lengthenTheNecklineWhileKeepingThe"); } },
  { field: "trapezius_slim", get label() { return tr("parameterRegistry.softenTrapezius"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.smoothTheNecklineForAMore"); } },
  { field: "shoulder_balance", get label() { return tr("parameterRegistry.levelShoulders"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.evenOutShoulderHeightForStraighter"); } },
  { field: "shoulder_width", get label() { return tr("parameterRegistry.shoulderWidth"); }, min: -1, max: 1 },
  { field: "accessory_breast_removal", get label() { return tr("parameterRegistry.smoothUnderarmFolds"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.tightenTheFrontOfTheUnderarms"); } },
  { field: "waist_slim", get label() { return tr("parameterRegistry.slimWaist"); }, min: 0, max: 1 },
  { field: "arm_slim", get label() { return tr("parameterRegistry.slimArms"); }, min: 0, max: 1 },
  { field: "hip_width", get label() { return tr("parameterRegistry.shapeHips"); }, min: -1, max: 1 },
  { field: "leg_slim", get label() { return tr("parameterRegistry.slimLegs"); }, min: 0, max: 1 },
  { field: "leg_length", get label() { return tr("parameterRegistry.lengthenLegs"); }, min: -1, max: 1 },
  { field: "full_body_height", get label() { return tr("parameterRegistry.increaseHeight"); }, min: 0, max: 1, get hint() { return tr("parameterRegistry.lengthenLegsAndWaistProportionallyWhile"); } },
];

export const LIPSTICK_SHADE_OPTIONS: ReadonlyArray<{ id: LipstickShade; label: string; color: string }> = [
  { id: "bean_paste", get label() { return tr("parameterRegistry.dustyRose"); }, color: "#bd575e" },
  { id: "peach", get label() { return tr("parameterRegistry.sheerPeach"); }, color: "#de7366" },
  { id: "crimson", get label() { return tr("parameterRegistry.vintageRed"); }, color: "#ba212e" },
  { id: "brick_red", get label() { return tr("parameterRegistry.burntBrick"); }, color: "#ab3629" },
];

export const VALID_LIPSTICK_SHADES: readonly LipstickShade[] = LIPSTICK_SHADE_OPTIONS.map((item) => item.id);

export const LIPSTICK_FINISH_OPTIONS: ReadonlyArray<{ id: LipstickFinish; label: string }> = [
  { id: "satin", get label() { return tr("parameterRegistry.softSatin"); } },
  { id: "matte", get label() { return tr("parameterRegistry.velvetMatte"); } },
  { id: "gloss", get label() { return tr("parameterRegistry.glassGloss"); } },
];

export const VALID_LIPSTICK_FINISHES: readonly LipstickFinish[] = LIPSTICK_FINISH_OPTIONS.map((item) => item.id);

export const BLUSH_SHADE_OPTIONS: ReadonlyArray<{ id: BlushShade; label: string; color: string }> = [
  { id: "peach", get label() { return tr("parameterRegistry.freshPeach"); }, color: "#ed8f7d" },
  { id: "rose", get label() { return tr("parameterRegistry.rosePink"); }, color: "#e37591" },
  { id: "apricot", get label() { return tr("parameterRegistry.warmApricot"); }, color: "#f09e6e" },
  { id: "berry", get label() { return tr("parameterRegistry.flushedBerry"); }, color: "#c2597a" },
];

export const VALID_BLUSH_SHADES: readonly BlushShade[] = BLUSH_SHADE_OPTIONS.map((item) => item.id);

export const CONTACT_LENS_SHADE_OPTIONS: ReadonlyArray<{ id: ContactLensShade; label: string; color: string }> = [
  { id: "natural", get label() { return tr("parameterRegistry.naturalClarity"); }, color: "#544137" },
  { id: "amber_brown", get label() { return tr("parameterRegistry.warmAmber"); }, color: "#9c622b" },
  { id: "cool_ash", get label() { return tr("parameterRegistry.coolTaupe"); }, color: "#616a73" },
  { id: "black_tea", get label() { return tr("parameterRegistry.smokyBrown"); }, color: "#3b2c25" },
];

export const VALID_CONTACT_LENS_SHADES: readonly ContactLensShade[] = CONTACT_LENS_SHADE_OPTIONS.map((item) => item.id);

export const SUBJECT_ROLE_OPTIONS: ReadonlyArray<{ id: SubjectRoleOverride; label: string }> = [
  { id: "auto", get label() { return tr("parameterRegistry.autoDetect"); } },
  { id: "child", get label() { return tr("parameterRegistry.childGentleSkinCareReshapingLocked"); } },
  { id: "female", get label() { return tr("parameterRegistry.womanStudioPortraitRetouching"); } },
  { id: "male", get label() { return tr("parameterRegistry.manKeepStubbleSkipFeminineMakeup"); } },
  { id: "senior", get label() { return tr("parameterRegistry.seniorPreserveNaturalAgeDetail"); } },
];

export const BACKDROP_SWATCHES: ReadonlyArray<{ label: string; color: string }> = [
  { get label() { return tr("parameterRegistry.studioGray"); }, color: "#E6E9EE" },
  { get label() { return tr("parameterRegistry.idWhite"); }, color: "#F6F7F9" },
  { get label() { return tr("parameterRegistry.idSkyBlue"); }, color: "#4378B8" },
  { get label() { return tr("parameterRegistry.vintageCoffee"); }, color: "#8C7462" },
  { get label() { return tr("parameterRegistry.charcoalBlack"); }, color: "#23262B" },
];

export const RELIGHT_MODIFIERS: ReadonlyArray<{ id: NonNullable<VirtualLightSource["modifier"]>; label: string; hint: string }> = [
  { id: "direct_flash", get label() { return tr("parameterRegistry.directFlash"); }, get hint() { return tr("parameterRegistry.hardXenonFlashWithContrastyInverse"); } },
  { id: "softbox", get label() { return tr("parameterRegistry.squareSoftbox"); }, get hint() { return tr("parameterRegistry.broadWrappingLightWithWarmTonal"); } },
  { id: "octabox", get label() { return tr("parameterRegistry.octagonalLight"); }, get hint() { return tr("parameterRegistry.roundBeautyKeyLightWithSmooth"); } },
  { id: "strip_rim", get label() { return tr("parameterRegistry.stripRimLight"); }, get hint() { return tr("parameterRegistry.aNarrowVerticalBeamThatOutlines"); } },
  { id: "ring_light", get label() { return tr("parameterRegistry.ringFill"); }, get hint() { return tr("parameterRegistry.onAxisFillThatSoftensNose"); } },
  { id: "point", get label() { return tr("parameterRegistry.bareBulb"); }, get hint() { return tr("parameterRegistry.aSmallHardPointSourceFor"); } },
];

export const RELIGHT_PRESETS: ReadonlyArray<{ id: RelightPreset; label: string; hint: string }> = [
  { id: "none", get label() { return tr("firstRunModelSetupDialog.close"); }, get hint() { return tr("parameterRegistry.keepTheOriginalLightAndShade"); } },
  { id: "direct_flash", get label() { return tr("parameterRegistry.directFlash"); }, get hint() { return tr("parameterRegistry.directFlashBrightensTheForegroundWith"); } },
  { id: "softbox_key", get label() { return tr("parameterRegistry.squareSoftbox"); }, get hint() { return tr("parameterRegistry.softboxKeyAt45LeftAnd"); } },
  { id: "octabox_beauty", get label() { return tr("parameterRegistry.octagonalBeautyLight"); }, get hint() { return tr("parameterRegistry.highOctagonalButterflyKeyWithSoft"); } },
  { id: "rim_contour", get label() { return tr("parameterRegistry.dualRimLights"); }, get hint() { return tr("parameterRegistry.warmAndCoolStripLightsOutline"); } },
  { id: "ring_fill", get label() { return tr("parameterRegistry.shadowlessRingLight"); }, get hint() { return tr("parameterRegistry.softFrontalRingLightIlluminatesThe"); } },
  { id: "studio_left", get label() { return tr("parameterRegistry.studioLeft"); }, get hint() { return tr("parameterRegistry.classicStudioKeyAt45Left"); } },
  { id: "studio_right", get label() { return tr("parameterRegistry.studioRight"); }, get hint() { return tr("parameterRegistry.classicStudioKeyAt45Right"); } },
  { id: "top_rim", get label() { return tr("parameterRegistry.highBacklight"); }, get hint() { return tr("parameterRegistry.overheadRimLightOutlinesTheHair"); } },
  { id: "warm_sunset", get label() { return tr("parameterRegistry.goldenSunset"); }, get hint() { return tr("parameterRegistry.goldenBacklightFromTheSideWith"); } },
  { id: "soft_fill", get label() { return tr("parameterRegistry.softFaceFill"); }, get hint() { return tr("parameterRegistry.gentlyLiftBroadFacialShadowsIn"); } },
  { id: "custom", get label() { return tr("parameterRegistry.dual3dSpotlights"); }, get hint() { return tr("parameterRegistry.dragThe3dKeyAndRim"); } },
];

export const RELIGHT_GEL_SWATCHES: ReadonlyArray<{ label: string; color: string | null; preview: string }> = [
  { get label() { return tr("parameterRegistry.naturalWhite"); }, color: null, preview: "#F8FAFC" },
  { get label() { return tr("parameterRegistry.goldenSunset"); }, color: "#FFB36B", preview: "#FFB36B" },
  { get label() { return tr("parameterRegistry.vintageTungsten"); }, color: "#FFD29D", preview: "#FFD29D" },
  { get label() { return tr("parameterRegistry.studioIceBlue"); }, color: "#79C2FF", preview: "#79C2FF" },
  { get label() { return tr("parameterRegistry.cyanRim"); }, color: "#5EEAD4", preview: "#5EEAD4" },
  { get label() { return tr("parameterRegistry.neonPink"); }, color: "#FF85B3", preview: "#FF85B3" },
];

export function presetVirtualLights(preset: RelightPreset): {
  key: VirtualLightSource;
  rim: VirtualLightSource;
} {
  if (preset === "direct_flash") {
    return {
      key: { enabled: true, modifier: "direct_flash", x: 0.50, y: 0.36, z: 0.92, intensity: 84, cone_angle: 76, falloff: 68, softness: 14, specular: 52, warmth: -4, tint: 0, color_hex: null },
      rim: { enabled: false, modifier: "strip_rim", x: 0.84, y: 0.30, z: 0.26, intensity: 20, cone_angle: 56, falloff: 50, softness: 42, specular: 26, warmth: 0, tint: 0, color_hex: null },
    };
  }
  if (preset === "softbox_key") {
    return {
      key: { enabled: true, modifier: "softbox", x: 0.16, y: 0.26, z: 0.64, intensity: 74, cone_angle: 74, falloff: 36, softness: 72, specular: 26, warmth: 8, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "strip_rim", x: 0.86, y: 0.30, z: 0.24, intensity: 30, cone_angle: 52, falloff: 48, softness: 45, specular: 34, warmth: -6, tint: 0, color_hex: null },
    };
  }
  if (preset === "octabox_beauty") {
    return {
      key: { enabled: true, modifier: "octabox", x: 0.50, y: 0.14, z: 0.72, intensity: 74, cone_angle: 82, falloff: 30, softness: 84, specular: 34, warmth: 6, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "softbox", x: 0.50, y: 0.86, z: 0.82, intensity: 26, cone_angle: 92, falloff: 28, softness: 90, specular: 12, warmth: 4, tint: 0, color_hex: null },
    };
  }
  if (preset === "rim_contour") {
    return {
      key: { enabled: true, modifier: "strip_rim", x: 0.08, y: 0.26, z: 0.26, intensity: 68, cone_angle: 48, falloff: 44, softness: 38, specular: 42, warmth: 10, tint: 0, color_hex: "#FFD8B0" },
      rim: { enabled: true, modifier: "strip_rim", x: 0.92, y: 0.26, z: 0.24, intensity: 64, cone_angle: 48, falloff: 44, softness: 38, specular: 42, warmth: -18, tint: 0, color_hex: "#8CC8FF" },
    };
  }
  if (preset === "ring_fill") {
    return {
      key: { enabled: true, modifier: "ring_light", x: 0.50, y: 0.44, z: 1.08, intensity: 66, cone_angle: 102, falloff: 24, softness: 88, specular: 38, warmth: 4, tint: 0, color_hex: null },
      rim: { enabled: false, modifier: "strip_rim", x: 0.84, y: 0.30, z: 0.26, intensity: 20, cone_angle: 58, falloff: 50, softness: 45, specular: 24, warmth: 0, tint: 0, color_hex: null },
    };
  }
  if (preset === "studio_right") {
    return {
      key: { enabled: true, modifier: "octabox", x: 0.82, y: 0.28, z: 0.62, intensity: 65, cone_angle: 68, falloff: 42, softness: 55, specular: 28, warmth: 4, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "strip_rim", x: 0.16, y: 0.34, z: 0.26, intensity: 24, cone_angle: 58, falloff: 52, softness: 55, specular: 28, warmth: -8, tint: 0, color_hex: null },
    };
  }
  if (preset === "top_rim") {
    return {
      key: { enabled: true, modifier: "softbox", x: 0.50, y: 0.10, z: 0.54, intensity: 42, cone_angle: 74, falloff: 48, softness: 55, specular: 28, warmth: 4, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "strip_rim", x: 0.50, y: 0.05, z: 0.18, intensity: 74, cone_angle: 56, falloff: 40, softness: 55, specular: 28, warmth: 8, tint: 0, color_hex: null },
    };
  }
  if (preset === "warm_sunset") {
    return {
      key: { enabled: true, modifier: "softbox", x: 0.86, y: 0.24, z: 0.50, intensity: 72, cone_angle: 70, falloff: 38, softness: 55, specular: 28, warmth: 58, tint: 0, color_hex: "#FFB36B" },
      rim: { enabled: true, modifier: "strip_rim", x: 0.18, y: 0.22, z: 0.24, intensity: 48, cone_angle: 62, falloff: 45, softness: 55, specular: 28, warmth: 32, tint: 0, color_hex: "#FFD29D" },
    };
  }
  if (preset === "soft_fill") {
    return {
      key: { enabled: true, modifier: "ring_light", x: 0.50, y: 0.38, z: 1.10, intensity: 52, cone_angle: 96, falloff: 20, softness: 55, specular: 28, warmth: 6, tint: 0, color_hex: null },
      rim: { enabled: false, modifier: "strip_rim", x: 0.82, y: 0.26, z: 0.30, intensity: 20, cone_angle: 65, falloff: 50, softness: 55, specular: 28, warmth: 0, tint: 0, color_hex: null },
    };
  }
  return {
    key: { enabled: true, modifier: "octabox", x: 0.18, y: 0.28, z: 0.62, intensity: 65, cone_angle: 68, falloff: 42, softness: 55, specular: 28, warmth: 4, tint: 0, color_hex: null },
    rim: { enabled: true, modifier: "strip_rim", x: 0.84, y: 0.34, z: 0.26, intensity: 24, cone_angle: 58, falloff: 52, softness: 55, specular: 28, warmth: -8, tint: 0, color_hex: null },
  };
}

const PHYSICAL_STUDIO_RELIGHT_PRESETS = new Set<RelightPreset>([
  "direct_flash",
  "softbox_key",
  "octabox_beauty",
  "rim_contour",
  "ring_fill",
]);

/** Mirrors backend `relight.py:_uses_dual_3d_lights`. */
export function isRelightDual3DMode(rel: RelightSettings | null | undefined): boolean {
  if (!rel || rel.preset === "none") return false;
  return (
    rel.preset === "custom" ||
    PHYSICAL_STUDIO_RELIGHT_PRESETS.has(rel.preset) ||
    rel.key_light != null ||
    rel.rim_light != null
  );
}

/** Mirrors backend `relight.py:relight_is_active` including dual 3D virtual light gating. */
export function isRelightEffective(
  rel: RelightSettings | null | undefined,
  eps = 1e-3,
): boolean {
  if (!rel || rel.preset === "none") return false;
  const usesDual = isRelightDual3DMode(rel);
  if (usesDual) {
    const defaults = presetVirtualLights(rel.preset);
    const key = rel.key_light ?? defaults.key;
    const rim = rel.rim_light ?? defaults.rim;
    const anyLightOn =
      (key.enabled && key.intensity > eps) || (rim.enabled && rim.intensity > eps);
    if (rel.strength > eps && anyLightOn) return true;
    return (
      rel.shadow_lift > eps ||
      Math.abs(rel.warmth) > eps ||
      (rel.ambient_dim ?? 0) > eps
    );
  }
  return (
    rel.strength > eps ||
    rel.shadow_lift > eps ||
    Math.abs(rel.warmth) > eps ||
    (rel.ambient_dim ?? 0) > eps
  );
}

export const RESTORE_MODES: ReadonlyArray<{ id: RestoreMode; label: string }> = [
  { id: "off", get label() { return tr("firstRunModelSetupDialog.close"); } },
  { id: "denoise", get label() { return tr("parameterRegistry.highFidelityAiDenoise"); } },
  { id: "deblur", get label() { return tr("parameterRegistry.mildAiDeblur"); } },
];

export const SKIN_KEYS = [
  "warmth_shift",
  "highlight_recovery",
  "shadow_lift",
  "skin_whitening",
  "skin_tone_unify",
  "body_skin_tone",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const SKIN_WHITENING_GROUP_KEYS = [
  ...SKIN_KEYS, "neutral_gray", "blemish_removal", "freckle_reduction", "mole_removal",
  "skin_smoothing", "preserve_texture", "body_skin_smoothing", "body_skin_evenness", "hand_beautify",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const WRINKLE_DETAIL_GROUP_KEYS = [
  "shine_removal", "eyeglass_glare_removal", "eye_bag_removal", "nasolabial_fold",
  "fine_wrinkle_removal", "smile_line_sculpt", "double_chin_removal", "neck_wrinkle_removal",
  "under_eye_cleanup", "dodge_burn", "eye_white", "eye_redness_removal",
  "teeth_whitening", "teeth_neatness", "gummy_smile_reduce", "lip_color", "lip_wrinkle_smooth", "eyebrow_detail",
  "hair_part_fill", "hairline_fluff_fill", "hair_shine", "white_hair_darken", "hair_root_touchup",
  "lipstick", "lipstick_shade", "lipstick_finish",
  "blush", "blush_shade", "eyeshadow", "aegyo_sal", "contour",
  "eyebrow_fill", "iris_clarity", "contact_lens_tint", "contact_lens_shade", "dewy_skin_highlight",
  "underarm_cleanup", "clothing_dewrinkle", "clothing_lint_removal", "auto_subject_adaptation",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const RESHAPE_GROUP_KEYS = [
  "allow_face_reshape", ...FACE_GEOMETRY_FIELDS, "allow_body_reshape", ...BODY_GEOMETRY_FIELDS,
] as const satisfies readonly (keyof RetouchStrengths)[];

export const PORTRAIT_KEYS = [
  "blemish_removal", "freckle_reduction", "mole_removal", "shine_removal", "eyeglass_glare_removal",
  "eye_bag_removal", "nasolabial_fold", "fine_wrinkle_removal", "smile_line_sculpt",
  "double_chin_removal", "neck_wrinkle_removal", "neutral_gray", "skin_smoothing", "preserve_texture",
  "under_eye_cleanup", "dodge_burn", "eye_white", "eye_redness_removal",
  "teeth_whitening", "teeth_neatness", "gummy_smile_reduce", "lip_color", "lip_wrinkle_smooth", "eyebrow_detail",
  "hair_part_fill", "hairline_fluff_fill", "hair_shine", "white_hair_darken", "hair_root_touchup", "hair_volume", "lipstick", "lipstick_shade", "lipstick_finish",
  "blush", "blush_shade", "eyeshadow", "aegyo_sal", "contour",
  "eyebrow_fill", "iris_clarity", "contact_lens_tint", "contact_lens_shade", "dewy_skin_highlight",
  "body_skin_smoothing", "body_skin_evenness", "hand_beautify", "underarm_cleanup", "clothing_dewrinkle", "clothing_lint_removal",
  "auto_subject_adaptation",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const ZERO_EXTENDED_STRENGTHS = {
  neutral_gray: 0,
  skin_whitening: 0,
  skin_tone_unify: 0,
  body_skin_tone: 0,
  freckle_reduction: 0,
  mole_removal: 0,
  shine_removal: 0,
  eyeglass_glare_removal: 0,
  eye_bag_removal: 0,
  nasolabial_fold: 0,
  fine_wrinkle_removal: 0,
  smile_line_sculpt: 0,
  double_chin_removal: 0,
  neck_wrinkle_removal: 0,
  eye_white: 0,
  eye_redness_removal: 0,
  teeth_whitening: 0,
  teeth_neatness: 0,
  gummy_smile_reduce: 0,
  lip_color: 0,
  lip_wrinkle_smooth: 0,
  eyebrow_detail: 0,
  eye_size: 0,
  nose_width: 0,
  mouth_width: 0,
  jaw_slim: 0,
  cheekbone_slim: 0,
  smooth_face_contour: 0,
  chin_length: 0,
  face_scale: 0,
  smile_lift: 0,
  hairline_height: 0,
  hair_part_fill: 0,
  hairline_fluff_fill: 0,
  hair_shine: 0,
  white_hair_darken: 0,
  hair_root_touchup: 0,
  hair_volume: 0,
  eye_distance: 0,
  eye_symmetry: 0,
  brow_symmetry: 0,
  head_tilt_correct: 0,
  lipstick: 0,
  lipstick_shade: "bean_paste" as LipstickShade,
  lipstick_finish: "satin" as LipstickFinish,
  blush: 0,
  blush_shade: "peach" as BlushShade,
  eyeshadow: 0,
  aegyo_sal: 0,
  contour: 0,
  eyebrow_fill: 0,
  iris_clarity: 0,
  contact_lens_tint: 0,
  contact_lens_shade: "natural" as ContactLensShade,
  dewy_skin_highlight: 0,
  body_skin_smoothing: 0,
  body_skin_evenness: 0,
  hand_beautify: 0,
  underarm_cleanup: 0,
  clothing_dewrinkle: 0,
  clothing_lint_removal: 0,
  head_scale: 0,
  shoulder_width: 0,
  waist_slim: 0,
  arm_slim: 0,
  hip_width: 0,
  leg_slim: 0,
  leg_length: 0,
  swan_neck: 0,
  trapezius_slim: 0,
  accessory_breast_removal: 0,
  shoulder_balance: 0,
  full_body_height: 0,
  allow_face_reshape: false,
  allow_body_reshape: false,
  auto_subject_adaptation: false,
} satisfies Omit<
  Required<RetouchStrengths>,
  | "skin_smoothing"
  | "blemish_removal"
  | "under_eye_cleanup"
  | "dodge_burn"
  | "warmth_shift"
  | "highlight_recovery"
  | "shadow_lift"
  | "preserve_texture"
  | "allow_liquify"
>;

const BASE_ZERO_STRENGTHS: RetouchStrengths = {
  skin_smoothing: 0,
  blemish_removal: 0,
  under_eye_cleanup: 0,
  dodge_burn: 0,
  warmth_shift: 0,
  highlight_recovery: 0,
  shadow_lift: 0,
  preserve_texture: 0.88,
  allow_liquify: false,
  ...ZERO_EXTENDED_STRENGTHS,
};

function clampUnit(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.max(0, Math.min(1, value))
    : fallback;
}

function clampSigned(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.max(-1, Math.min(1, value))
    : fallback;
}

const VALID_SUBJECT_ROLE_OVERRIDES: readonly SubjectRoleOverride[] = [
  "auto",
  "child",
  "female",
  "male",
  "senior",
];

const SIGNED_FACE_OVERRIDE_KEYS: ReadonlySet<string> = new Set([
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

const UNIT_FACE_OVERRIDE_KEYS: readonly string[] = [
  "skin_smoothing",
  "neutral_gray",
  "skin_whitening",
  "skin_tone_unify",
  "body_skin_tone",
  "blemish_removal",
  "freckle_reduction",
  "mole_removal",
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
  "preserve_texture",
  "eye_white",
  "eye_redness_removal",
  "teeth_whitening",
  "teeth_neatness",
  "gummy_smile_reduce",
  "lip_color",
  "lip_wrinkle_smooth",
  "eyebrow_detail",
  "jaw_slim",
  "cheekbone_slim",
  "smooth_face_contour",
  "smile_lift",
  "hair_part_fill",
  "hairline_fluff_fill",
  "hair_shine",
  "white_hair_darken",
  "hair_root_touchup",
  "hair_volume",
  "eye_symmetry",
  "brow_symmetry",
  "head_tilt_correct",
  "lipstick",
  "blush",
  "eyeshadow",
  "aegyo_sal",
  "contour",
  "eyebrow_fill",
  "iris_clarity",
  "contact_lens_tint",
  "dewy_skin_highlight",
  "body_skin_smoothing",
  "body_skin_evenness",
  "hand_beautify",
  "underarm_cleanup",
  "clothing_dewrinkle",
  "clothing_lint_removal",
  "waist_slim",
  "arm_slim",
  "leg_slim",
  "swan_neck",
  "trapezius_slim",
  "accessory_breast_removal",
  "shoulder_balance",
  "full_body_height",
];

export function normalizeFaceRetouchOverrides(raw: unknown): FaceRetouchOverrides {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const input = raw as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  for (const key of UNIT_FACE_OVERRIDE_KEYS) {
    const val = input[key];
    if (typeof val === "number" && Number.isFinite(val)) {
      out[key] = Math.max(0, Math.min(1, val));
    }
  }
  for (const key of SIGNED_FACE_OVERRIDE_KEYS) {
    const val = input[key];
    if (typeof val === "number" && Number.isFinite(val)) {
      out[key] = Math.max(-1, Math.min(1, val));
    }
  }
  if ((VALID_LIPSTICK_SHADES as readonly string[]).includes(String(input.lipstick_shade ?? ""))) {
    out.lipstick_shade = input.lipstick_shade as LipstickShade;
  }
  if ((VALID_LIPSTICK_FINISHES as readonly string[]).includes(String(input.lipstick_finish ?? ""))) {
    out.lipstick_finish = input.lipstick_finish as LipstickFinish;
  }
  if ((VALID_BLUSH_SHADES as readonly string[]).includes(String(input.blush_shade ?? ""))) {
    out.blush_shade = input.blush_shade as BlushShade;
  }
  if ((VALID_CONTACT_LENS_SHADES as readonly string[]).includes(String(input.contact_lens_shade ?? ""))) {
    out.contact_lens_shade = input.contact_lens_shade as ContactLensShade;
  }
  if ((VALID_SUBJECT_ROLE_OVERRIDES as readonly string[]).includes(String(input.subject_role_override ?? ""))) {
    out.subject_role_override = input.subject_role_override as SubjectRoleOverride;
  }
  return out as FaceRetouchOverrides;
}

const FACE_WARP_ONLY_FIELD_SET: ReadonlySet<string> = new Set(
  FACE_GEOMETRY_FIELDS.filter((field) => field !== "double_chin_removal"),
);
const BODY_WARP_ONLY_FIELD_SET: ReadonlySet<string> = new Set(
  BODY_GEOMETRY_FIELDS.filter((field) => field !== "accessory_breast_removal"),
);

/**
 * Returns true iff a per-face override field actually alters rendering under the recipe's
 * current global gates (child_safe, allow_face_reshape, allow_body_reshape, makeup gates)
 * and differs from the effective global value.
 */
export function isFaceOverrideEffective(
  recipe: Pick<WorkbenchRecipe, "preset" | "strength_overrides">,
  edit: FaceEdit,
  field: keyof FaceRetouchOverrides,
): boolean {
  const val = edit.overrides[field];
  if (val === undefined) return false;
  const s = recipe.strength_overrides;

  if (recipe.preset === "child_safe" && CHILD_SAFE_LOCKED_FIELD_SET.has(field)) {
    return false;
  }
  if (FACE_WARP_ONLY_FIELD_SET.has(field) && !s.allow_face_reshape) {
    return false;
  }
  if (BODY_WARP_ONLY_FIELD_SET.has(field) && !s.allow_body_reshape) {
    return false;
  }
  if (field === "lipstick_shade" || field === "lipstick_finish") {
    const effLip = edit.overrides.lipstick ?? s.lipstick ?? 0;
    if (effLip <= 1e-4) return false;
    const globalVal =
      field === "lipstick_shade"
        ? (s.lipstick_shade ?? "bean_paste")
        : (s.lipstick_finish ?? "satin");
    return val !== globalVal;
  }
  if (field === "blush_shade") {
    const effBlush = edit.overrides.blush ?? s.blush ?? 0;
    if (effBlush <= 1e-4) return false;
    return val !== (s.blush_shade ?? "peach");
  }
  if (field === "contact_lens_shade") {
    if (recipe.preset === "child_safe") return false;
    const effLens = edit.overrides.contact_lens_tint ?? s.contact_lens_tint ?? 0;
    if (effLens <= 1e-4) return false;
    return val !== (s.contact_lens_shade ?? "natural");
  }
  if (field === "subject_role_override") {
    return val !== "auto";
  }

  const globalVal = (s as unknown as Record<string, unknown>)[field];
  if (typeof val === "number" && typeof globalVal === "number") {
    const cap =
      recipe.preset === "child_safe"
        ? CHILD_SAFE_MAX_BY_FIELD[field as PortraitField]
        : undefined;
    const effVal = cap !== undefined ? Math.min(val, cap) : val;
    const effGlobal = cap !== undefined ? Math.min(globalVal, cap) : globalVal;
    return Math.abs(effVal - effGlobal) > 1e-4;
  }
  return val !== globalVal;
}

export function hasEffectiveFaceOverride(
  recipe: Pick<WorkbenchRecipe, "preset" | "strength_overrides">,
  edit: FaceEdit,
): boolean {
  for (const field of Object.keys(edit.overrides) as Array<keyof FaceRetouchOverrides>) {
    if (isFaceOverrideEffective(recipe, edit, field)) return true;
  }
  return false;
}

export function hasAnyEffectiveFaceEdits(
  recipe: Pick<WorkbenchRecipe, "preset" | "strength_overrides" | "face_edits">,
): boolean {
  return recipe.face_edits.some((edit) => hasEffectiveFaceOverride(recipe, edit));
}

export function normalizeRetouchStrengths(raw?: Partial<RetouchStrengths> | null): RetouchStrengths {
  const input = raw ?? {};
  return {
    skin_smoothing: clampUnit(input.skin_smoothing, BASE_ZERO_STRENGTHS.skin_smoothing),
    blemish_removal: clampUnit(input.blemish_removal, BASE_ZERO_STRENGTHS.blemish_removal),
    under_eye_cleanup: clampUnit(input.under_eye_cleanup, BASE_ZERO_STRENGTHS.under_eye_cleanup),
    dodge_burn: clampUnit(input.dodge_burn, BASE_ZERO_STRENGTHS.dodge_burn),
    warmth_shift: clampSigned(input.warmth_shift, BASE_ZERO_STRENGTHS.warmth_shift),
    highlight_recovery: clampUnit(input.highlight_recovery, BASE_ZERO_STRENGTHS.highlight_recovery),
    shadow_lift: clampUnit(input.shadow_lift, BASE_ZERO_STRENGTHS.shadow_lift),
    preserve_texture: clampUnit(input.preserve_texture, BASE_ZERO_STRENGTHS.preserve_texture),
    neutral_gray: clampUnit(input.neutral_gray, 0),
    skin_whitening: clampUnit(input.skin_whitening, 0),
    skin_tone_unify: clampUnit(input.skin_tone_unify, 0),
    body_skin_tone: clampUnit(input.body_skin_tone, 0),
    freckle_reduction: clampUnit(input.freckle_reduction, 0),
    mole_removal: clampUnit(input.mole_removal, 0),
    shine_removal: clampUnit(input.shine_removal, 0),
    eyeglass_glare_removal: clampUnit(input.eyeglass_glare_removal, 0),
    eye_bag_removal: clampUnit(input.eye_bag_removal, 0),
    nasolabial_fold: clampUnit(input.nasolabial_fold, 0),
    fine_wrinkle_removal: clampUnit(input.fine_wrinkle_removal, 0),
    smile_line_sculpt: clampUnit(input.smile_line_sculpt, 0),
    double_chin_removal: clampUnit(input.double_chin_removal, 0),
    neck_wrinkle_removal: clampUnit(input.neck_wrinkle_removal, 0),
    eye_white: clampUnit(input.eye_white, 0),
    eye_redness_removal: clampUnit(input.eye_redness_removal, 0),
    teeth_whitening: clampUnit(input.teeth_whitening, 0),
    teeth_neatness: clampUnit(input.teeth_neatness, 0),
    gummy_smile_reduce: clampUnit(input.gummy_smile_reduce, 0),
    lip_color: clampUnit(input.lip_color, 0),
    lip_wrinkle_smooth: clampUnit(input.lip_wrinkle_smooth, 0),
    eyebrow_detail: clampUnit(input.eyebrow_detail, 0),
    eye_size: clampSigned(input.eye_size, 0),
    nose_width: clampSigned(input.nose_width, 0),
    mouth_width: clampSigned(input.mouth_width, 0),
    jaw_slim: clampUnit(input.jaw_slim, 0),
    cheekbone_slim: clampUnit(input.cheekbone_slim, 0),
    smooth_face_contour: clampUnit(input.smooth_face_contour, 0),
    chin_length: clampSigned(input.chin_length, 0),
    face_scale: clampSigned(input.face_scale, 0),
    smile_lift: clampUnit(input.smile_lift, 0),
    hairline_height: clampSigned(input.hairline_height, 0),
    hair_part_fill: clampUnit(input.hair_part_fill, 0),
    hairline_fluff_fill: clampUnit(input.hairline_fluff_fill, 0),
    hair_shine: clampUnit(input.hair_shine, 0),
    white_hair_darken: clampUnit(input.white_hair_darken, 0),
    hair_root_touchup: clampUnit(input.hair_root_touchup, 0),
    hair_volume: clampUnit(input.hair_volume, 0),
    eye_distance: clampSigned(input.eye_distance, 0),
    eye_symmetry: clampUnit(input.eye_symmetry, 0),
    brow_symmetry: clampUnit(input.brow_symmetry, 0),
    head_tilt_correct: clampUnit(input.head_tilt_correct, 0),
    lipstick: clampUnit(input.lipstick, 0),
    lipstick_shade: (VALID_LIPSTICK_SHADES as readonly string[]).includes(String(input.lipstick_shade ?? ""))
      ? (input.lipstick_shade as LipstickShade)
      : "bean_paste",
    lipstick_finish: (VALID_LIPSTICK_FINISHES as readonly string[]).includes(String(input.lipstick_finish ?? ""))
      ? (input.lipstick_finish as LipstickFinish)
      : "satin",
    blush: clampUnit(input.blush, 0),
    blush_shade: (VALID_BLUSH_SHADES as readonly string[]).includes(String(input.blush_shade ?? ""))
      ? (input.blush_shade as BlushShade)
      : "peach",
    eyeshadow: clampUnit(input.eyeshadow, 0),
    aegyo_sal: clampUnit(input.aegyo_sal, 0),
    contour: clampUnit(input.contour, 0),
    eyebrow_fill: clampUnit(input.eyebrow_fill, 0),
    iris_clarity: clampUnit(input.iris_clarity, 0),
    contact_lens_tint: clampUnit(input.contact_lens_tint, 0),
    contact_lens_shade: (VALID_CONTACT_LENS_SHADES as readonly string[]).includes(String(input.contact_lens_shade ?? ""))
      ? (input.contact_lens_shade as ContactLensShade)
      : "natural",
    dewy_skin_highlight: clampUnit(input.dewy_skin_highlight, 0),
    body_skin_smoothing: clampUnit(input.body_skin_smoothing, 0),
    body_skin_evenness: clampUnit(input.body_skin_evenness, 0),
    hand_beautify: clampUnit(input.hand_beautify, 0),
    underarm_cleanup: clampUnit(input.underarm_cleanup, 0),
    clothing_dewrinkle: clampUnit(input.clothing_dewrinkle, 0),
    clothing_lint_removal: clampUnit(input.clothing_lint_removal, 0),
    head_scale: clampSigned(input.head_scale, 0),
    shoulder_width: clampSigned(input.shoulder_width, 0),
    waist_slim: clampUnit(input.waist_slim, 0),
    arm_slim: clampUnit(input.arm_slim, 0),
    hip_width: clampSigned(input.hip_width, 0),
    leg_slim: clampUnit(input.leg_slim, 0),
    leg_length: clampSigned(input.leg_length, 0),
    swan_neck: clampUnit(input.swan_neck, 0),
    trapezius_slim: clampUnit(input.trapezius_slim, 0),
    accessory_breast_removal: clampUnit(input.accessory_breast_removal, 0),
    shoulder_balance: clampUnit(input.shoulder_balance, 0),
    full_body_height: clampUnit(input.full_body_height, 0),
    allow_liquify: input.allow_liquify === true,
    allow_face_reshape: input.allow_face_reshape === true,
    allow_body_reshape: input.allow_body_reshape === true,
    auto_subject_adaptation: input.auto_subject_adaptation === true,
  };
}

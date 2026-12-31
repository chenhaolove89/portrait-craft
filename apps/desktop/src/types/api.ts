export type ComputeMode = "local" | "cloud" | "hybrid";

export type LipstickShade = "bean_paste" | "peach" | "crimson" | "brick_red";
export type LipstickFinish = "satin" | "matte" | "gloss";
export type BlushShade = "peach" | "rose" | "apricot" | "berry";
export type ContactLensShade = "natural" | "amber_brown" | "cool_ash" | "black_tea";
export type SubjectRoleOverride = "auto" | "child" | "female" | "male" | "senior";
export type ExportColorSpace = "srgb" | "display_p3" | "adobe_rgb";
export type ExportFormat = "jpg" | "png" | "tiff" | "webp";
export type ArtFrameStyle = "none" | "gallery_white" | "dark_minimal" | "film_strip";
export type BeforeAfterLayout = "split_vertical" | "side_by_side";
export type BackdropReplaceMode = "none" | "solid" | "studio_gradient";
export type WatermarkPosition =
  | "top_left"
  | "top_center"
  | "top_right"
  | "middle_left"
  | "center"
  | "middle_right"
  | "bottom_left"
  | "bottom_center"
  | "bottom_right"
  | "tile";

export interface WatermarkSettings {
  enabled: boolean;
  kind: "text" | "logo";
  text: string;
  logo_path: string | null;
  font_scale: number;
  color: string;
  opacity: number;
  position: WatermarkPosition;
  margin_ratio: number;
  rotation: number;
}

export interface FilenameTemplate {
  enabled: boolean;
  pattern: string;
  seq_start: number;
  date_str?: string | null;
}

export interface ArtFrameSettings {
  enabled: boolean;
  style: ArtFrameStyle;
  show_camera: boolean;
  show_lens: boolean;
  show_exif_params: boolean;
  show_date: boolean;
  custom_title: string;
  custom_subtitle: string;
  signature: string;
  border_scale: number;
}

export interface RetouchStrengths {
  skin_smoothing: number;
  neutral_gray: number;
  skin_whitening: number;
  skin_tone_unify: number;
  body_skin_tone: number;
  blemish_removal: number;
  freckle_reduction?: number;
  mole_removal?: number;
  shine_removal: number;
  eyeglass_glare_removal?: number;
  eye_bag_removal: number;
  nasolabial_fold: number;
  fine_wrinkle_removal: number;
  smile_line_sculpt: number;
  double_chin_removal?: number;
  neck_wrinkle_removal?: number;
  under_eye_cleanup: number;
  dodge_burn: number;
  warmth_shift: number;
  highlight_recovery: number;
  shadow_lift: number;
  preserve_texture: number;
  eye_white: number;
  eye_redness_removal?: number;
  teeth_whitening: number;
  teeth_neatness?: number;
  gummy_smile_reduce?: number;
  lip_color: number;
  lip_wrinkle_smooth?: number;
  eyebrow_detail: number;
  eye_size: number;
  nose_width: number;
  mouth_width: number;
  jaw_slim: number;
  cheekbone_slim?: number;
  smooth_face_contour?: number;
  chin_length?: number;
  face_scale?: number;
  smile_lift?: number;
  hairline_height?: number;
  hair_part_fill?: number;
  hairline_fluff_fill?: number;
  hair_shine?: number;
  white_hair_darken?: number;
  hair_root_touchup?: number;
  hair_volume?: number;
  eye_distance?: number;
  eye_symmetry?: number;
  brow_symmetry?: number;
  head_tilt_correct?: number;
  lipstick?: number;
  lipstick_shade?: LipstickShade;
  lipstick_finish?: LipstickFinish;
  blush?: number;
  blush_shade?: BlushShade;
  eyeshadow?: number;
  aegyo_sal?: number;
  contour?: number;
  eyebrow_fill?: number;
  iris_clarity?: number;
  contact_lens_tint?: number;
  contact_lens_shade?: ContactLensShade;
  dewy_skin_highlight?: number;
  body_skin_smoothing: number;
  body_skin_evenness: number;
  hand_beautify?: number;
  underarm_cleanup: number;
  clothing_dewrinkle: number;
  clothing_lint_removal?: number;
  head_scale: number;
  shoulder_width: number;
  waist_slim: number;
  arm_slim: number;
  hip_width: number;
  leg_slim: number;
  leg_length: number;
  swan_neck?: number;
  trapezius_slim?: number;
  accessory_breast_removal?: number;
  shoulder_balance?: number;
  full_body_height?: number;
  allow_liquify: boolean;
  allow_face_reshape: boolean;
  allow_body_reshape: boolean;
  auto_subject_adaptation?: boolean;
}

export type Hue = "red" | "orange" | "yellow" | "green" | "aqua" | "blue" | "purple" | "magenta";
export type ToneCurve = [number, number, number, number, number];
export interface HueBand {
  hue: number;
  saturation: number;
  lightness: number;
  saturation_limit: number;
}

export type AspectRatio = "free" | "original" | "1:1" | "3:2" | "2:3" | "4:3" | "3:4" | "4:5" | "16:9";

export interface ColorAdjustments {
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  temperature: number;
  tint: number;
  vibrance: number;
  saturation: number;
  black_point: number;
  white_point: number;
  gamma: number;
  curve: ToneCurve;
  curve_red?: ToneCurve;
  curve_green?: ToneCurve;
  curve_blue?: ToneCurve;
  hsl: Partial<Record<Hue, HueBand>>;
}

export interface ColorWheelSettings {
  hue: number;
  saturation: number;
  luminance: number;
}

export interface ColorGradingSettings {
  shadows: ColorWheelSettings;
  midtones: ColorWheelSettings;
  highlights: ColorWheelSettings;
  blending: number;
  balance: number;
}

export interface CameraCalibrationSettings {
  shadow_tint: number;
  red_hue: number;
  red_saturation: number;
  green_hue: number;
  green_saturation: number;
  blue_hue: number;
  blue_saturation: number;
}

export interface DefringeSettings {
  purple_amount: number;
  purple_hue_low: number;
  purple_hue_high: number;
  green_amount: number;
  green_hue_low: number;
  green_hue_high: number;
}

export interface DetailAdjustments {
  clarity: number;
  sharpening: number;
  noise_reduction: number;
  grain: number;
}

export type LightModifier =
  | "softbox"
  | "octabox"
  | "direct_flash"
  | "strip_rim"
  | "ring_light"
  | "point";

export type RelightPreset =
  | "none"
  | "studio_left"
  | "studio_right"
  | "top_rim"
  | "warm_sunset"
  | "soft_fill"
  | "direct_flash"
  | "softbox_key"
  | "octabox_beauty"
  | "rim_contour"
  | "ring_fill"
  | "custom";

export interface VirtualLightSource {
  enabled: boolean;
  modifier?: LightModifier;
  x: number;
  y: number;
  z: number;
  intensity: number;
  cone_angle: number;
  falloff: number;
  softness?: number;
  specular?: number;
  warmth: number;
  tint: number;
  color_hex?: string | null;
}

export interface RelightSettings {
  preset: RelightPreset;
  strength: number;
  warmth: number;
  shadow_lift: number;
  preserve_background: number;
  ambient_dim?: number;
  shadow_contrast?: number;
  key_light?: VirtualLightSource | null;
  rim_light?: VirtualLightSource | null;
}

export type RestoreMode = "off" | "denoise" | "deblur";

export interface RestoreSettings {
  mode: RestoreMode;
  strength: number;
  detail_preserve: number;
  face_restore_enabled: boolean;
  face_restore_fidelity: number;
  face_restore_strength: number;
}

export interface BackdropSettings {
  cleanup_strength: number;
  edge_extend?: number;
  replace_mode: BackdropReplaceMode;
  replace_color: string;
  gradient_edge_darken: number;
  decontaminate_edges: number;
  edge_match_strength: number;
}

export type CatchlightStyle = "natural" | "crescent" | "octabox" | "ring" | "window" | "dual_dot";

export type FacialDetailModuleKey =
  | "flyaway_removal"
  | "outer_flyaway_removal"
  | "teeth_whitening"
  | "catchlight";

export interface FacialDetailModule {
  enabled: boolean;
  strength: number;
}

export interface FacialDetailSettings {
  flyaway_removal: FacialDetailModule;
  outer_flyaway_removal: FacialDetailModule;
  teeth_whitening: FacialDetailModule;
  catchlight: FacialDetailModule;
  catchlight_style?: CatchlightStyle;
}

export interface Framing {
  rotation: 0 | 90 | 180 | 270;
  flip_horizontal: boolean;
  flip_vertical?: boolean;
  straighten_angle?: number;
  perspective_horizontal?: number;
  perspective_vertical?: number;
  lens_distortion?: number;
  aspect_ratio: AspectRatio;
  crop_box?: [number, number, number, number] | null;
}

export interface LocalToneAdjustments {
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites?: number;
  blacks?: number;
  temperature: number;
  tint: number;
  saturation: number;
  hue_shift?: number;
  clarity?: number;
  sharpness?: number;
  dehaze?: number;
}

export type SourcePoint = [number, number];
export interface BrushStroke {
  mode: "paint" | "erase";
  size: number;
  feather: number;
  flow: number;
  points: SourcePoint[];
  pressures?: number[];
}

export type BrushSettings = Omit<BrushStroke, "points" | "pressures">;

export interface RepairStroke extends Omit<BrushStroke, "mode"> {
  kind: "heal" | "clone";
  source?: SourcePoint | null;
  engine?: "auto" | "ai" | "cv";
}

export type PortraitMask = "skin" | "hairline" | "protect";

export type SemanticLocalMaskType =
  | "face_skin"
  | "body_skin"
  | "hair"
  | "lips"
  | "eyes"
  | "eyebrows"
  | "clothing"
  | "sky";

export interface InteractiveMaskPrompt {
  points: SourcePoint[];
  labels: Array<0 | 1>;
  box?: [number, number, number, number] | null;
}

export interface InteractiveMaskRequest extends InteractiveMaskPrompt {
  input_path: string;
  semantic_mask_key?: string | null;
  cleanup_id?: string | null;
  opacity?: number;
  framing?: Framing | null;
  invert?: boolean;
  feather?: number;
}

export interface InteractiveMaskResponse {
  mask_png: string;
  iou_score: number;
  model_id: string;
  source_size: [number, number];
  coverage_ratio: number;
}

export type LocalMaskType =
  | "brush"
  | "linear_gradient"
  | "radial_gradient"
  | "interactive_ai"
  | "subject"
  | "background"
  | SemanticLocalMaskType;

export type LocalMaskBoolOp = "add" | "subtract" | "intersect";

export interface LocalMaskModifier {
  op: LocalMaskBoolOp;
  kind: Exclude<LocalMaskType, "brush">;
  invert?: boolean;
  feather?: number;
  linear_gradient?: LinearGradientMask | null;
  radial_gradient?: RadialGradientMask | null;
  interactive_prompt?: InteractiveMaskPrompt | null;
}

export type RangeMaskMode = "none" | "luminance" | "color";

export interface RangeMaskSettings {
  mode: RangeMaskMode;
  min_luma: number;
  max_luma: number;
  target_rgb: [number, number, number];
  tolerance: number;
  smoothness: number;
}

export interface LinearGradientMask {
  start: SourcePoint;
  end: SourcePoint;
}

export interface RadialGradientMask {
  center: SourcePoint;
  radii: [number, number];
  angle: number;
  feather: number;
}

export interface LocalAdjustment {
  id: string;
  name: string;
  visible: boolean;
  opacity: number;
  mask_type?: LocalMaskType;
  feather?: number;
  invert?: boolean;
  adjustments: LocalToneAdjustments;
  strokes: BrushStroke[];
  linear_gradient?: LinearGradientMask | null;
  radial_gradient?: RadialGradientMask | null;
  interactive_prompt?: InteractiveMaskPrompt | null;
  modifiers?: LocalMaskModifier[];
  range_mask?: RangeMaskSettings;
}

export type ManualLiquifyMode = "push" | "reconstruct";

export interface ManualLiquifyStroke {
  mode: ManualLiquifyMode;
  radius: number;
  strength: number;
  points: SourcePoint[];
}

export type DodgeBurnMode = "dodge" | "burn";
export type DodgeBurnRange = "midtones" | "shadows" | "highlights";

export interface DodgeBurnStroke {
  mode: DodgeBurnMode;
  radius: number;
  feather: number;
  flow: number;
  range: DodgeBurnRange;
  points: SourcePoint[];
  pressures?: number[];
}

export type FreqSepMethod = "median_bilateral" | "gaussian";
export type FreqSepLowMode = "mixer_smooth" | "low_sample_paint";
export type FreqSepHighMode = "high_clone" | "high_heal";
export type FreqSepToolMode = FreqSepLowMode | FreqSepHighMode;
export type FreqSepSoloView = "composite" | "low" | "high";

export interface FreqSepLowStroke {
  mode: FreqSepLowMode;
  radius: number;
  feather: number;
  flow: number;
  sample_point?: SourcePoint | null;
  points: SourcePoint[];
  pressures?: number[];
}

export interface FreqSepHighStroke {
  mode: FreqSepHighMode;
  radius: number;
  feather: number;
  flow: number;
  source?: SourcePoint | null;
  points: SourcePoint[];
  pressures?: number[];
}

export interface FrequencySeparationSettings {
  method: FreqSepMethod;
  split_radius: number;
  radius_px?: number | null;
  low_strokes: FreqSepLowStroke[];
  high_strokes: FreqSepHighStroke[];
}

export interface WhiteBalanceSampleResponse {
  temperature: number;
  tint: number;
  source_point: SourcePoint;
  sample_rgb: [number, number, number];
}

export interface LutSettings {
  asset_id: string;
  strength: number;
}

export interface LutAsset {
  id: string;
  name: string;
  size: number;
  title: string | null;
  domain_min: [number, number, number];
  domain_max: [number, number, number];
  created_at: string;
}

export type AutoColorMix = Pick<ColorAdjustments,
  "exposure" | "contrast" | "highlights" | "shadows" | "whites" | "blacks" | "temperature" | "tint"
> & { strength: number };

export interface EditSettings {
  ai_skin?: number | null;
  ai_color?: AutoColorMix | null;
  color: ColorAdjustments;
  color_grading?: ColorGradingSettings;
  camera_calibration?: CameraCalibrationSettings;
  defringe?: DefringeSettings;
  subject: ColorAdjustments;
  background: ColorAdjustments;
  backdrop?: BackdropSettings;
  background_blur: number;
  background_blur_mode?: "gaussian_2d" | "depth_3d";
  depth_focal_plane?: number;
  depth_auto_focus?: boolean;
  depth_aperture?: number;
  clothing: ColorAdjustments;
  lut: LutSettings | null;
  detail: DetailAdjustments;
  relight?: RelightSettings;
  restore?: RestoreSettings;
  dehaze?: number;
  vignette_amount?: number;
  vignette_midpoint?: number;
  vignette_feather?: number;
  facial_details: FacialDetailSettings;
  framing: Framing;
  local_adjustments: LocalAdjustment[];
  cleanup_id?: string | null;
  repairs: RepairStroke[];
  mask_corrections: Record<PortraitMask, BrushStroke[]>;
  dodge_burn_strokes?: DodgeBurnStroke[];
  frequency_separation?: FrequencySeparationSettings;
  liquify_strokes?: ManualLiquifyStroke[];
  liquify_freeze_strokes?: BrushStroke[];
}

export interface FaceRetouchOverrides {
  skin_smoothing?: number;
  neutral_gray?: number;
  skin_whitening?: number;
  skin_tone_unify?: number;
  body_skin_tone?: number;
  blemish_removal?: number;
  freckle_reduction?: number;
  mole_removal?: number;
  shine_removal?: number;
  eyeglass_glare_removal?: number;
  eye_bag_removal?: number;
  nasolabial_fold?: number;
  fine_wrinkle_removal?: number;
  smile_line_sculpt?: number;
  double_chin_removal?: number;
  neck_wrinkle_removal?: number;
  under_eye_cleanup?: number;
  dodge_burn?: number;
  preserve_texture?: number;
  eye_white?: number;
  eye_redness_removal?: number;
  teeth_whitening?: number;
  teeth_neatness?: number;
  gummy_smile_reduce?: number;
  lip_color?: number;
  lip_wrinkle_smooth?: number;
  eyebrow_detail?: number;
  eye_size?: number;
  nose_width?: number;
  mouth_width?: number;
  jaw_slim?: number;
  cheekbone_slim?: number;
  smooth_face_contour?: number;
  chin_length?: number;
  face_scale?: number;
  smile_lift?: number;
  hairline_height?: number;
  hair_part_fill?: number;
  hairline_fluff_fill?: number;
  hair_shine?: number;
  white_hair_darken?: number;
  hair_root_touchup?: number;
  hair_volume?: number;
  eye_distance?: number;
  eye_symmetry?: number;
  brow_symmetry?: number;
  head_tilt_correct?: number;
  lipstick?: number;
  lipstick_shade?: LipstickShade;
  lipstick_finish?: LipstickFinish;
  blush?: number;
  blush_shade?: BlushShade;
  eyeshadow?: number;
  aegyo_sal?: number;
  contour?: number;
  eyebrow_fill?: number;
  iris_clarity?: number;
  contact_lens_tint?: number;
  contact_lens_shade?: ContactLensShade;
  dewy_skin_highlight?: number;
  body_skin_smoothing?: number;
  body_skin_evenness?: number;
  hand_beautify?: number;
  underarm_cleanup?: number;
  clothing_dewrinkle?: number;
  clothing_lint_removal?: number;
  head_scale?: number;
  shoulder_width?: number;
  waist_slim?: number;
  arm_slim?: number;
  hip_width?: number;
  leg_slim?: number;
  leg_length?: number;
  swan_neck?: number;
  trapezius_slim?: number;
  accessory_breast_removal?: number;
  shoulder_balance?: number;
  full_body_height?: number;
  subject_role_override?: SubjectRoleOverride;
}

export interface FaceEdit {
  face_index: number;
  overrides: FaceRetouchOverrides;
}

export interface FaceRegion {
  face_index: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PreviewCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type SkinToneTier = "very_light" | "light" | "intermediate" | "tan" | "brown" | "dark";

export interface FaceDiagnostic {
  face_index: number;
  box: FaceRegion;
  l_med: number;
  ita_deg: number;
  skin_tone_tier: SkinToneTier;
  whitening_hint: string;
  effective_whitening_gain: number;
  /** Signed RGB levels at 25, 50, 75 and 100 percent relative to zero. */
  whitening_curve?: [number, number, number][] | null;
  /** Extra RGB per unit of cooperative lift on an eligible darker face. */
  whitening_group_lift?: [number, number, number] | null;
  child_safe?: boolean;
  /** One base64 R8 tile of unit-strength soft-light offsets, in face-box coordinates. */
  neutral_gray_map?: string | null;
  vivid_face_light?: boolean;
  person_id?: string | null;
  person_label?: string | null;
}

export interface PresetThumbnailsResponse {
  input_path: string;
  thumbnails: Record<string, string>;
}

export interface SessionFaceIdentity {
  face_index: number;
  person_id: string;
  person_label: string;
  similarity: number;
  l_med: number;
  ita_deg: number;
  box: FaceRegion | null;
}

export interface SessionPhotoIdentities {
  input_path?: string;
  path: string;
  faces: SessionFaceIdentity[];
}

export interface SessionIdentityCluster {
  person_id: string;
  person_label: string;
  occurrences: number;
  target_l_med: number;
  target_a_med: number;
  target_b_med: number;
  target_ita_deg: number;
}

export interface SessionIdentitiesResponse {
  photos: SessionPhotoIdentities[];
  clusters: SessionIdentityCluster[];
}

export type ColorMatchMethod = "reinhard" | "lut_3d" | "neural_lut";

export interface ColorMatchSettings {
  reference_path: string;
  strength: number;
  tone_strength?: number | null;
  color_strength?: number | null;
  histogram_match: boolean;
  protect_skin: boolean;
  region_match?: boolean;
  match_area?: "all" | "subject" | "background";
  method: ColorMatchMethod;
}

export type AutoPilotSceneKind =
  | "backlit"
  | "overexposed"
  | "underexposed"
  | "warm_indoor"
  | "cool_shade"
  | "balanced";

export interface AutoPilotResponse {
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  temperature: number;
  tint: number;
  recommended_preset: string;
  auto_subject_adaptation: boolean;
  scene_kind: AutoPilotSceneKind;
  scene_diagnosis: string;
  faces_detected: number;
  face_luma_median: number | null;
  background_luma_median: number | null;
}

export interface ExportColorMatchLutResponse {
  filename: string;
  cube_content: string;
  asset: LutAsset | null;
}

export interface WorkbenchRecipe {
  preset: string;
  strength_overrides: RetouchStrengths;
  adjustments: EditSettings;
  face_edits: FaceEdit[];
  export_format: ExportFormat;
  export_bit_depth: 8 | 16;
  export_color_space?: ExportColorSpace;
  preserve_exif?: boolean;
  tiff_compression: "none" | "lzw" | "deflate";
  export_quality: number;
  webp_lossless?: boolean;
  export_max_edge: number | null;
  create_psd: boolean;
  create_proof: boolean;
  color_match: ColorMatchSettings | null;
  watermark?: WatermarkSettings;
  filename_template?: FilenameTemplate;
  art_frame?: ArtFrameSettings;
  export_before_after?: boolean;
  before_after_layout?: BeforeAfterLayout;
}

export interface PhotoExifSummary {
  camera_make: string | null;
  camera_model: string | null;
  lens_model: string | null;
  focal_length_mm: number | null;
  focal_length_35mm: number | null;
  aperture_f: number | null;
  shutter_display: string | null;
  iso: number | null;
  captured_at: string | null;
  display_line: string;
}

export interface RgbHistogram256 {
  r: number[];
  g: number[];
  b: number[];
  l: number[];
  highlight_clip_pct: number;
  shadow_clip_pct: number;
  skin_luma_pct: number | null;
  skin_hue_deg: number | null;
}

export interface LensProfileMatch {
  matched: boolean;
  profile_name: string;
  match_kind: "exact" | "focal_heuristic" | "none";
  lens_distortion: number;
  vignette_amount: number;
  vignette_midpoint: number;
  vignette_feather: number;
  purple_defringe: number;
  green_defringe: number;
}

export interface EditPreview {
  before: string;
  after: string;
  histogram: number[];
  histogram_rgb?: RgbHistogram256 | null;
  exif?: PhotoExifSummary | null;
  auto_lens_profile?: LensProfileMatch | null;
  semantic_mask?: string | null;
  semantic_mask_key?: string | null;
  faces: number;
  face_regions: FaceRegion[];
  face_diagnostics?: FaceDiagnostic[];
  bodies: number;
  body_face_indices: Array<number | null>;
  source_size: [number, number];
  framed_size?: [number, number];
  roi_box?: [number, number, number, number] | null;
  full_resolution_roi?: boolean;
  clothing_coverage: number | null;
  clothing_mask: string | null;
  portrait_mask?: string | null;
  portrait_mask_target?: PortraitMask | null;
  local_mask?: string | null;
  local_mask_layer_id?: string | null;
  /** After merging a loupe tile, local_mask stays in full-frame coordinates. */
  roi_local_mask?: { layerId: string; src: string } | null;
  active_lut_3d_b64?: string | null;
  active_lut_asset_id?: string | null;
  active_color_match_lut_b64?: string | null;
  active_color_match_key?: string | null;
  active_color_match_mask?: string | null;
}

export interface PresetConfig {
  name: string;
  display_name: string;
  description: string;
  strengths: RetouchStrengths;
  look?: "natural" | "vivid";
  adjustments?: EditSettings;
  face_edits?: FaceEdit[];
  child_safe: boolean;
  export_format: ExportFormat;
  export_bit_depth?: 8 | 16;
  export_color_space?: ExportColorSpace;
  preserve_exif?: boolean;
  tiff_compression?: "none" | "lzw" | "deflate";
  export_quality: number;
  webp_lossless?: boolean;
  export_max_edge?: number | null;
  create_psd: boolean;
  create_proof: boolean;
  watermark?: WatermarkSettings;
  filename_template?: FilenameTemplate;
  art_frame?: ArtFrameSettings;
  export_before_after?: boolean;
  before_after_layout?: BeforeAfterLayout;
  recommended_compute: ComputeMode;
}

export interface LayerPlan {
  name: string;
  kind:
    | "base"
    | "raw_developed"
    | "retouch_blemish"
    | "retouch_specials"
    | "retouch_skin"
    | "neutral_gray"
    | "body_skin_tone"
    | "retouch_detail"
    | "dodge_burn"
    | "frequency_separation"
    | "facial_features"
    | "face_reshape"
    | "body_skin"
    | "body_reshape"
    | "color_grade"
    | "clothing_color"
    | "creative_lut"
    | "background_blur"
    | "relight"
    | "restore"
    | "face_restore"
    | "local_adjustment";
  blend_mode: string;
  opacity: number;
  visible: boolean;
  notes: string;
}

export interface FaceDetectionSummary {
  faces_detected: number;
  subject_regions: Array<Record<string, number>>;
  provider: string;
  notes: string;
  bodies_detected?: number;
  body_face_indices?: Array<number | null>;
}

export interface ImageTaskResult {
  source_path: string;
  status: "pending" | "running" | "succeeded" | "failed";
  output_export_path: string | null;
  output_psd_path: string | null;
  output_proof_path: string | null;
  output_detail_proof_path: string | null;
  output_before_after_path?: string | null;
  intermediate_tiff_path: string | null;
  compute_provider: string | null;
  color_match_method: string | null;
  layers: LayerPlan[];
  face_summary: FaceDetectionSummary | null;
  warnings: string[];
  duration_ms: number | null;
  error: string | null;
}

export type JobState =
  | "queued"
  | "running"
  | "completed"
  | "partial_failed"
  | "failed"
  | "cancelled";

export interface DeliveryItem {
  input_path: string;
  seq_offset?: number;
  recipe: WorkbenchRecipe;
  rating: number;
  flag: "none" | "keep" | "reject";
}

export interface DeliveryVerification {
  job_id: string;
  manifest_path: string;
  valid: boolean;
  checked_files: number;
  issues: string[];
}

export interface BatchJobStatus {
  job_id: string;
  kind: "batch" | "single" | "selection";
  status: JobState;
  preset: string;
  compute_mode: ComputeMode;
  color_match: ColorMatchSettings | null;
  input_target: string;
  output_dir: string;
  total_images: number;
  completed_images: number;
  succeeded_images: number;
  failed_images: number;
  current_file: string | null;
  results: ImageTaskResult[];
  error: string | null;
  delivery_manifest_path: string | null;
  created_at: string;
  updated_at: string;
}

export interface FolderInspection {
  folder: string;
  exists: boolean;
  total_files: number;
  supported_images: number;
  raw_count: number;
  raster_count: number;
  images: Array<{ filename: string; path: string; is_raw: boolean }>;
  warnings: string[];
}

export interface TetherCapture {
  capture_id: string;
  filename: string;
  source_path: string;
  imported_path: string;
  size_bytes: number;
  sha256: string;
  is_raw: boolean;
  captured_at: string;
  auto_graded?: boolean;
  grade_preset?: string | null;
  preview_warmed?: boolean;
}

export interface TetherSession {
  session_id: string;
  status: "watching" | "stopped" | "error";
  watch_dir: string;
  session_dir: string;
  recursive: boolean;
  auto_grade?: boolean;
  auto_advance?: boolean;
  live_preset?: string | null;
  captured_count: number;
  failed_count: number;
  last_error: string | null;
  created_at: string;
}

export interface PreviewPrefetchResponse {
  input_path: string;
  warmed: boolean;
  cached: boolean;
  cancelled: boolean;
  faces: number;
  duration_ms: number;
}

export interface SocialCardExportResponse {
  preview_data_url: string;
  output_path?: string | null;
  width: number;
  height: number;
  format: ExportFormat;
  color_space: ExportColorSpace;
  has_icc: boolean;
}

export interface TetherUpdate {
  event_type: "session" | "capture" | "error" | "stopped";
  session: TetherSession;
  capture: TetherCapture | null;
  message: string;
}

export interface FtpTetherStatus {
  running: boolean;
  port: number;
  host_ips: string[];
  username: string;
  password: string;
  target_dir: string;
  project_id: string | null;
  received_count: number;
  last_filename: string;
  last_saved_path: string;
  last_error: string;
}

export interface ToolDoctorStatus {
  tool: string;
  available: boolean;
  cli_path?: string | null;
  gui_path?: string | null;
  version: string | null;
  libraw_version?: string | null;
  highlight_reconstruction?: boolean;
  error: string | null;
}

export interface HealthReport {
  status: string;
  version: string;
  tools: {
    photocraft: ToolDoctorStatus;
    darktable: ToolDoctorStatus;
    rawpy?: ToolDoctorStatus;
    lightcraft: ToolDoctorStatus;
  };
  compute: {
    local: Record<string, unknown>;
    cloud: Record<string, unknown>;
  };
  mcp: {
    server_name: string;
    transports: string[];
    tool_count: number;
  };
}

export interface AgentEvent {
  event_type: "assistant_delta" | "tool_call" | "tool_result" | "done" | "error";
  content: string;
  tool_name: string | null;
  tool_args: Record<string, unknown> | null;
  tool_result: unknown;
  session_id: string | null;
  timestamp: string;
}

export type EyeStatus = "open" | "squint" | "closed";
export type FocusStatus = "sharp" | "soft" | "blurry";
export type BurstRole = "recommended_best" | "backup" | "reject_candidate";
export type CullStrategy =
  | "best_per_burst"
  | "reject_blinks_and_blur"
  | "keep_above_score"
  | "balanced"
  | "strict";

export interface FaceCullMetrics {
  face_index: number;
  label: string;
  face_box: [number, number, number, number];
  eye_crop_box: [number, number, number, number];
  left_eye_box: [number, number, number, number];
  right_eye_box: [number, number, number, number];
  ear_left: number;
  ear_right: number;
  ear_effective: number;
  eye_status: EyeStatus;
  pupil_contrast: number;
  eye_sharpness: number;
  focus_status: FocusStatus;
  smile_score: number;
  mouth_open_ratio: number;
  awkward_mouth: boolean;
  gaze_score: number;
  overexposed_ratio: number;
  underexposed_ratio: number;
  edge_clipped: boolean;
  yaw_deg: number;
  pitch_deg: number;
  face_score: number;
  issues: string[];
}

export interface PhotoCullAnalysis {
  path: string;
  filename: string;
  is_raw: boolean;
  width: number;
  height: number;
  captured_at: string | null;
  overall_score: number;
  eye_open_score: number;
  focus_score: number;
  expression_score: number;
  exposure_composition_score: number;
  face_count: number;
  closed_eye_faces: number[];
  blurry_eye_faces: number[];
  awkward_mouth_faces: number[];
  has_closed_eye: boolean;
  has_blurry_eye: boolean;
  has_awkward_mouth: boolean;
  manual_best?: boolean;
  burst_group_id: string;
  burst_rank: number;
  burst_role: BurstRole;
  recommended_flag: "keep" | "reject" | "none";
  recommended_rating: number;
  recommendation_reason: string;
  tags: string[];
  faces: FaceCullMetrics[];
  cached: boolean;
  duration_ms: number;
}

export interface BurstGroup {
  group_id: string;
  label: string;
  photo_paths: string[];
  best_path: string;
  backup_paths: string[];
  reject_paths: string[];
  reason: string;
  avg_score: number;
  is_burst: boolean;
}

export interface CullReportSummary {
  total_photos: number;
  burst_groups: number;
  recommended_keep: number;
  recommended_reject: number;
  closed_eye_count: number;
  blurry_count: number;
  avg_score: number;
}

export interface CullAnalyzeReport {
  target: string;
  photos: PhotoCullAnalysis[];
  groups: BurstGroup[];
  summary: CullReportSummary;
  duration_ms: number;
}

export interface CullAnalyzeJobStatus {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  completed: number;
  total: number;
  current_file: string | null;
  error: string | null;
  report: CullAnalyzeReport | null;
}

export interface CullingDecisionSnapshot {
  flag: "none" | "keep" | "reject";
  rating: number;
}

export interface CullApplyResponse {
  strategy: string;
  updated: Record<string, CullingDecisionSnapshot>;
  previous_snapshot: Record<string, CullingDecisionSnapshot>;
  applied_count: number;
  kept_count: number;
  rejected_count: number;
}

export type HardwareTier =
  | "lite"
  | "standard"
  | "pro"
  | "pro_max"
  | "ultra"
  | "cloud_studio"
  | "cloud_flagship";
export type TierMode = "auto" | HardwareTier;
export type TierCode = "T0" | "T1" | "T2" | "T3" | "T4" | "T5" | "T6";
export type UltraMemoryClass = "16gb" | "24gb_plus";
export type LicenseTier =
  | "commercial_safe"
  | "conditional_community"
  | "personal_non_commercial";
export type ModelRuntime = "onnx" | "sdcpp_gguf" | "cloud_slot" | "torch_local";
export type ModelPrecision =
  | "fp16"
  | "fp32"
  | "bf16"
  | "int8"
  | "fp8"
  | "q8_0"
  | "q6_k"
  | "q4_k_m"
  | "q4f16";
export type CapabilitySlot =
  | "matte"
  | "face_parsing"
  | "human_parsing"
  | "face_detector"
  | "demographics"
  | "scene_parsing"
  | "depth"
  | "inpaint"
  | "relight"
  | "restore"
  | "face_restore"
  | "face_embed"
  | "body_pose"
  | "interactive_seg"
  | "generative_retouch"
  | "generative_edit"
  | "generative_relight"
  | "neural_color_match"
  | "culling_iq"
  | "vlm_agent";

export interface GPUDeviceInfo {
  name: string;
  vendor: "nvidia" | "amd" | "intel" | "apple" | "cpu" | "unknown";
  vram_total_mb: number;
  vram_free_mb: number;
  discrete: boolean;
  compute_capability: string | null;
  fp16_supported: boolean;
  bf16_supported: boolean;
  backend: "cuda" | "directml" | "coreml" | "cpu";
}

export interface TierProfile {
  tier: HardwareTier;
  tier_code: TierCode;
  label: string;
  summary: string;
  vram_budget_mb: number;
  max_loaded_models: number;
  keep_resident: boolean;
  tile_size: number;
  ultra_memory_class?: UltraMemoryClass | null;
  is_cloud?: boolean;
  recommended_models: Record<CapabilitySlot, string | null>;
}

export interface HardwareSnapshot {
  os_name: string;
  arch: string;
  cpu_count: number;
  ram_total_mb: number;
  ram_available_mb: number;
  gpu: GPUDeviceInfo;
  ort_available: boolean;
  ort_version: string | null;
  available_providers: string[];
  selected_provider: string;
  recommended_tier: HardwareTier;
  effective_tier: HardwareTier;
  tier_override: TierMode;
  ultra_memory_class?: UltraMemoryClass | null;
  active_profile: TierProfile;
  profiles: Record<HardwareTier, TierProfile>;
}

export interface SlotStatus {
  slot: CapabilitySlot;
  target_model_id: string | null;
  override_model_id: string | null;
  active_model_id: string | null;
  active_model_name: string | null;
  installed: boolean;
  loaded_in_vram: boolean;
  fallback_engine: string;
}

export interface PoolStats {
  vram_budget_mb: number;
  used_vram_mb: number;
  max_loaded_models: number;
  keep_resident: boolean;
  serial_mode?: boolean;
  idle_unload_seconds: number;
  loaded_count: number;
  loaded_models: Array<{
    model_id: string;
    slot: CapabilitySlot;
    tier: HardwareTier;
    est_vram_mb: number;
    provider: string;
    use_count: number;
    idle_seconds: number;
  }>;
  oom_events: number;
  evictions: number;
  last_fallback_reason: string | null;
}

export interface DownloadProgress {
  model_id: string;
  status: string;
  downloaded_bytes: number;
  total_bytes: number;
  progress: number;
  speed_bytes_per_sec?: number;
  eta_seconds?: number | null;
  active_source?: string | null;
  error: string | null;
  verified_sha256: string | null;
}

export interface AuxiliaryWeightFile {
  filename: string;
  url: string;
  sha256: string;
  size_bytes: number;
  role: string;
}

export interface AIModelSpec {
  id: string;
  name: string;
  slot: CapabilitySlot;
  tier: HardwareTier;
  recommended_tiers: HardwareTier[];
  min_vram_gb: number;
  est_vram_mb: number;
  size_mb: number;
  size_bytes: number;
  license: string;
  license_tier?: LicenseTier;
  license_url?: string;
  upstream_repo?: string;
  attribution_notice?: string;
  commercial_ok: boolean;
  sha256: string;
  url: string;
  filename: string;
  auxiliary_files?: AuxiliaryWeightFile[];
  runtime: ModelRuntime;
  input_size: number;
  precision: ModelPrecision;
  description: string;
  installed: boolean;
  disk_bytes: number;
  local_path: string | null;
  loaded_in_vram: boolean;
  recommended_for_current_tier: boolean;
  active_for_slot: boolean;
  download: DownloadProgress | null;
}

export type DownloadMirrorMode = "auto" | "official" | "hf_mirror";
export type ModelPreference = "quality" | "efficiency";
export type ExecutionMode = "serial" | "auto" | "resident";

export interface RuntimeAccelerationConfig {
  tier_override: TierMode;
  model_preference?: ModelPreference;
  execution_mode?: ExecutionMode;
  slot_overrides: Partial<Record<CapabilitySlot, string | null>>;
  idle_unload_seconds: number;
  download_mirror?: DownloadMirrorMode;
  commercial_only?: boolean;
}

export type EditionKind = "commercial" | "personal";
export type BackendServerMode = "local" | "all-in-one" | "api" | "worker";

export interface EditionPolicy {
  edition: EditionKind;
  locked_by_build: boolean;
  server_mode: BackendServerMode;
  commercial_only_locked: boolean;
  allow_personal_routes: boolean;
  allow_personal_manifests: boolean;
  allow_fivek_micro_models: boolean;
  allow_experimental_generative: boolean;
  require_commercial_cloud_worker: boolean;
  data_provenance_strict: boolean;
}

export interface EditionInfoResponse {
  edition: EditionKind;
  locked_by_build: boolean;
  server_mode: BackendServerMode;
  version: string;
  policy: EditionPolicy;
}

export interface ComplianceAudit {
  edition?: EditionKind;
  commercial_only: boolean;
  commercial_only_locked?: boolean;
  catalog_commercial_compliant: boolean;
  active_policy_compliant: boolean;
  catalog_model_count: number;
  commercial_safe_count: number;
  counts_by_license_tier: Record<LicenseTier, number>;
  violations: string[];
}

export interface AccelerationStatus {
  hardware: HardwareSnapshot;
  runtime_config: RuntimeAccelerationConfig;
  models_dir: string;
  disk_free_bytes?: number | null;
  disk_total_bytes?: number | null;
  slots: Record<CapabilitySlot, SlotStatus>;
  pool: PoolStats;
  compliance?: ComplianceAudit;
  map_cache: {
    entries: number;
    max_entries: number;
    disk_bytes: number;
    max_disk_bytes: number;
    cache_dir: string;
  };
}

export interface ModelsListResponse {
  models: AIModelSpec[];
  acceleration: AccelerationStatus;
  personal_beautygrpo?: PersonalBeautyGRPOStatus;
}

export interface PersonalBeautyGRPOStatus {
  state: "needs_bundle" | "ready" | "unsupported";
  bundle_path: string | null;
}

export interface PersonalBeautyGRPOComparison {
  applied: boolean;
  message: string | null;
  baseline: string | null;
  evaluated: string | null;
}

export interface SdCppHardwarePlan {
  backend: "cuda0" | "vulkan" | "metal" | "cpu";
  params_backend: "vram" | "cpu" | "disk";
  max_vram: string | null;
  max_ram: string | null;
  use_mmap: boolean;
  vae_tiling: boolean;
  attention_arg: string;
  turing_guard_active: boolean;
}

export interface SdCppRecipeStatus {
  model_id: string;
  recipe_id: string;
  name: string;
  slot: string;
  license: string;
  license_tier: LicenseTier;
  commercial_ok: boolean;
  fusion_mode: string;
  runtime_ready: boolean;
  weights_ready: boolean;
  ready: boolean;
  missing_weights: string[];
  default_size: number;
  supports_ref_images: number;
  supports_rgba_output: boolean;
  turing_notes: string;
}

export interface SdCppEngineStatus {
  state: "needs_runtime" | "ready";
  runtime_dir: string | null;
  weights_dir: string | null;
  cli_path: string | null;
  hardware_plan: SdCppHardwarePlan;
  recipes: SdCppRecipeStatus[];
}

export interface CloudSlotModelInfo {
  slot: string;
  model_id: string;
  name: string;
  precision: string;
  license: string;
  license_tier: LicenseTier;
  commercial_ok: boolean;
  loaded_in_vram: boolean;
  max_input_size: number;
}

export interface CloudCapabilities {
  status: string;
  gpu_name: string;
  vram_total_mb: number;
  vram_free_mb: number;
  cloud_tier: HardwareTier;
  tier_code: TierCode;
  commercial_only: boolean;
  resident_mode: boolean;
  worker_version: string;
  slots: CloudSlotModelInfo[];
}

export interface PersonalCloudStatus {
  configured: boolean;
  base_url: string;
  has_token: boolean;
  status: "unconfigured" | "ready" | "unreachable";
  capabilities: CloudCapabilities | null;
  error: string | null;
}

export interface PersonalCloudUnloadResult {
  ok: boolean;
  unloaded: string[];
  vram_free_mb: number;
  vram_total_mb: number;
  message: string | null;
}

export interface PersonalCloudPreviewResult {
  applied: boolean;
  slot: string;
  model_id: string;
  fusion_mode: string;
  elapsed_ms: number;
  message: string | null;
  baseline: string | null;
  evaluated: string | null;
}

export interface CleanupSource {
  input_path: string;
  cleanup_id?: string | null;
}

export interface CleanupBase {
  source_sha256: string;
  baseline: string;
  model_id: string | null;
}

export type CleanupOutline = SourcePoint[][];

export interface CleanupSelection {
  model_id: string;
  outlines: CleanupOutline[];
}

export interface PersonalGenerativeRunRequest extends CleanupSource {
  outline?: CleanupOutline;
  expand?: number;
  source_sha256: string;
  strokes: BrushStroke[];
  target: "object" | "bystander";
}

export interface PersonalGenerativeRunResult {
  result_id: string;
  evaluated: string;
  model_id: string;
  fraction: number;
}

export interface PersonalSaveLayerRequest {
  source_path: string;
  result_id: string;
  output_dir?: string | null;
  suffix?: string;
}

export interface PersonalSaveLayerResult {
  saved: boolean;
  path: string;
  width: number;
  height: number;
  has_alpha: boolean;
  size_bytes: number;
}

export interface PersonalExportPsdRequest {
  source_path: string;
  result_id: string;
  output_dir?: string | null;
  layer_name?: string;
  blend_mode?: string;
  opacity?: number;
  suffix?: string;
}

export interface PersonalExportPsdResult {
  exported: boolean;
  format: "psd" | "png_fallback";
  path: string;
  layer_png_path: string | null;
  placed_layers: number;
  size_bytes: number;
  message: string | null;
}

export interface PersonalWeightCheck {
  role: string;
  relative_path: string;
  optional: boolean;
  exists: boolean;
  size_mb: number | null;
  sha256_checked: boolean;
  sha256_ok: boolean | null;
  error: string | null;
}

export interface PersonalRecipeCheck {
  recipe_id: string;
  model_id: string;
  name: string;
  slot: string;
  license: string;
  license_tier: LicenseTier;
  ready: boolean;
  missing_count: number;
  supports_rgba_output: boolean;
  supports_ref_images: number;
  weights: PersonalWeightCheck[];
}

export interface ArcFaceCheck {
  ready: boolean;
  model_path: string | null;
  searched_paths: string[];
}

export interface PersonalDoctorReport {
  gpu_name: string;
  vram_total_mb: number;
  compute_capability: string | null;
  local_tier: HardwareTier;
  local_tier_code: string;
  turing_guard_active: boolean;
  hardware_plan: SdCppHardwarePlan;
  sdcpp_runtime_dir: string | null;
  sdcpp_weights_dir: string | null;
  sdcpp_cli_path: string | null;
  sdcpp_runtime_ready: boolean;
  runtime_manifest_present: boolean;
  runtime_manifest_ok: boolean | null;
  runtime_error: string | null;
  arcface: ArcFaceCheck;
  cloud_configured: boolean;
  cloud_base_url: string;
  cloud_status: "unconfigured" | "ready" | "unreachable";
  cloud_tier_code: string | null;
  cloud_gpu_name: string | null;
  cloud_error: string | null;
  recipes: PersonalRecipeCheck[];
  recommendations: string[];
}

export interface PersonalCatalogModel {
  id: string;
  name: string;
  slot: string;
  min_tier: HardwareTier;
  recommended_tiers: HardwareTier[];
  min_vram_gb: number;
  est_vram_mb: number;
  runtime: "onnx" | "sdcpp_gguf" | "cloud_slot" | "torch_local";
  precision: string;
  input_size: number;
  license: string;
  license_tier: LicenseTier;
  commercial_ok: boolean;
  conditional_commercial?: boolean;
  license_notice: string;
  fusion_mode: string;
  turing_compatible: boolean;
  turing_notes: string;
  cloud_preferred: boolean;
  description: string;
}

export interface PersonalCatalogResponse {
  version: number;
  local_tier: HardwareTier;
  local_tier_code: TierCode;
  local_gpu: GPUDeviceInfo;
  turing_guard_active: boolean;
  cloud_tier: HardwareTier | null;
  license_summary: Record<LicenseTier, number>;
  recommended_matrix: Record<string, {
    model_id: string;
    name: string;
    runtime: string;
    precision: string;
    license: string;
    license_tier: LicenseTier;
    commercial_ok: boolean;
    conditional_commercial?: boolean;
    fusion_mode: string;
    execution_target: "local" | "cloud";
    turing_notes: string;
  }>;
  models: PersonalCatalogModel[];
}

export interface UnloadVramResponse {
  unloaded: number;
  pool: PoolStats;
}

export interface PrecomputeResponse {
  input_path: string;
  precomputed: Record<string, unknown>;
  pool: PoolStats;
}

export type CloudProviderKind = "gcp_cloud_run" | "gcp_gce_tunnel" | "gcp_vertex" | "custom";

export interface CloudComputeStatus {
  enabled: boolean;
  configured: boolean;
  provider_kind: CloudProviderKind;
  base_url: string;
  has_token: boolean;
  timeout_seconds: number;
  fallback_to_local: boolean;
}

export interface CloudComputeTestResult {
  ok: boolean;
  status: string;
  latency_ms: number;
  remote: Record<string, unknown> | null;
  error: string | null;
}

export type IdPhotoCategory = "id_card" | "visa_passport" | "portrait_profile";
export type IdPhotoExportFormat = "jpg" | "png";

export interface IdPhotoSpec {
  id: string;
  name: string;
  category: IdPhotoCategory;
  width_mm: number;
  height_mm: number;
  width_px: number;
  height_px: number;
  dpi: number;
  head_top_margin_ratio: number;
  eye_line_ratio: number;
  head_height_ratio: number;
  recommended_backdrops: string[];
  notes: string;
}

export interface PrintSheetSpec {
  id: string;
  name: string;
  width_mm: number;
  height_mm: number;
  width_px: number;
  height_px: number;
  dpi: number;
  margin_px: number;
  gap_px: number;
}

export interface IdBackdropPreset {
  id: string;
  name: string;
  hex: string;
}

export interface IdPhotoSpecsCatalog {
  specs: IdPhotoSpec[];
  sheets: PrintSheetSpec[];
  backdrops: IdBackdropPreset[];
}

export interface IdPhotoAutoFrameResult {
  spec: IdPhotoSpec;
  framing: Framing;
  backdrop: BackdropSettings | null;
  face_detected: boolean;
  straighten_angle: number;
  eye_center_norm: [number, number] | null;
  notes: string;
}

export interface AutoUprightResponse {
  straighten_angle: number;
  perspective_vertical: number;
  perspective_horizontal: number;
  confidence: number;
  ai_models_used: string[];
}

export interface PrintSheetLayout {
  sheet_id: string;
  sheet_name: string;
  canvas_width_px: number;
  canvas_height_px: number;
  columns: number;
  rows: number;
  photo_count: number;
  dpi: number;
}

export interface IdPhotoExportResult {
  spec: IdPhotoSpec;
  layout: PrintSheetLayout;
  single_output_path: string;
  sheet_output_path: string;
  sheet_preview: string;
  warnings: string[];
}

export interface UpdateCheckResult {
  current_version: string;
  latest_version: string | null;
  update_available: boolean;
  checked: boolean;
  release_name: string | null;
  release_url: string;
  published_at: string | null;
  release_notes: string;
  recommended_asset_name: string | null;
  recommended_asset_url: string | null;
  recommended_asset_size_bytes: number | null;
  checked_at: string;
  error: string | null;
}

export type PresetKind = "portrait" | "scene" | "combo" | "modifier";

export type PresetScope =
  | "portrait.skin"
  | "portrait.wrinkle_detail"
  | "portrait.makeup"
  | "portrait.face_reshape"
  | "portrait.body_reshape"
  | "portrait.clothing"
  | "scene.tone_color"
  | "scene.hsl_grading"
  | "scene.regions"
  | "scene.lighting_backdrop"
  | "scene.lut"
  | "scene.detail_effects";

export type PresetOriginSource =
  | "native"
  | "lightroom_xmp"
  | "lightroom_lrtemplate"
  | "lightroom_dng"
  | "capture_one"
  | "photoshop_acv"
  | "davinci_lut"
  | "davinci_drx"
  | "hald_clut"
  | "image_pair_infer"
  | "screenshot_ocr"
  | "legacy_v1"
  | "community";

export type SubjectRoleKey = "female" | "male" | "child" | "senior";

export interface PresetAuthor {
  name: string;
  url?: string | null;
  license?: string | null;
}

export interface PresetOrigin {
  source: PresetOriginSource;
  imported_at?: string | null;
  fidelity_note?: string | null;
  source_filename?: string | null;
}

export interface RoleProfileConfig {
  auto_adapt: boolean;
  multipliers: Partial<Record<SubjectRoleKey, number>>;
  role_overrides: Partial<Record<SubjectRoleKey, Record<string, number | boolean | string>>>;
}

export interface PresetLutBundle {
  asset_id: string;
  name: string;
  strength: number;
  embedded_cube_relpath?: string | null;
}

export interface ComboRefs {
  portrait_id?: string | null;
  portrait_strength: number;
  scene_id?: string | null;
  scene_strength: number;
}

export interface PresetPartialColorGrading {
  shadows?: Partial<ColorWheelSettings>;
  midtones?: Partial<ColorWheelSettings>;
  highlights?: Partial<ColorWheelSettings>;
  blending?: number;
  balance?: number;
}

export interface PresetPartialAdjustments {
  ai_skin?: number | null;
  color?: Partial<ColorAdjustments>;
  color_grading?: PresetPartialColorGrading;
  camera_calibration?: Partial<CameraCalibrationSettings>;
  defringe?: Partial<DefringeSettings>;
  subject?: Partial<ColorAdjustments>;
  background?: Partial<ColorAdjustments>;
  backdrop?: Partial<BackdropSettings>;
  background_blur?: number;
  background_blur_mode?: "gaussian_2d" | "depth_3d";
  depth_focal_plane?: number;
  depth_auto_focus?: boolean;
  depth_aperture?: number;
  clothing?: Partial<ColorAdjustments>;
  lut?: LutSettings | null;
  detail?: Partial<DetailAdjustments>;
  relight?: Partial<RelightSettings>;
  restore?: Partial<RestoreSettings>;
  dehaze?: number;
  vignette_amount?: number;
  vignette_midpoint?: number;
  vignette_feather?: number;
  facial_details?: Partial<FacialDetailSettings>;
}

export interface PresetPayload {
  strengths: Partial<RetouchStrengths>;
  adjustments: PresetPartialAdjustments;
  lut_bundle?: PresetLutBundle | null;
}

export interface PresetV2 {
  schema: "portrait-craft.preset";
  version: 2;
  id: string;
  kind: PresetKind;
  name: string;
  category: string;
  tags: string[];
  description: string;
  builtin: boolean;
  favorite: boolean;
  swatch?: string | null;
  author: PresetAuthor;
  origin: PresetOrigin;
  scopes: PresetScope[];
  default_strength: number;
  child_safe: boolean;
  look?: "natural" | "vivid" | null;
  role_profiles?: RoleProfileConfig | null;
  payload: PresetPayload;
  combo_refs?: ComboRefs | null;
  thumbnail?: string | null;
  created_at: string;
  updated_at: string;
}

export interface PresetV2ListResponse {
  count: number;
  library_root: string;
  presets: PresetV2[];
}

export interface PresetV2CreatePayload {
  id?: string | null;
  kind: PresetKind;
  name: string;
  category?: string;
  tags?: string[];
  description?: string;
  favorite?: boolean;
  swatch?: string | null;
  author?: PresetAuthor;
  origin?: PresetOrigin;
  scopes: PresetScope[];
  default_strength?: number;
  child_safe?: boolean;
  look?: "natural" | "vivid" | null;
  role_profiles?: RoleProfileConfig | null;
  payload: PresetPayload;
  combo_refs?: ComboRefs | null;
  thumbnail?: string | null;
}

export interface PresetV2UpdatePayload {
  name?: string;
  category?: string;
  tags?: string[];
  description?: string;
  favorite?: boolean;
  scopes?: PresetScope[];
  default_strength?: number;
  child_safe?: boolean;
  role_profiles?: RoleProfileConfig | null;
  payload?: PresetPayload;
  combo_refs?: ComboRefs | null;
  thumbnail?: string | null;
}

export interface LegacyMigrationResponse {
  migrated_count: number;
  skipped_count: number;
  errors: string[];
  presets: PresetV2[];
}

export interface PresetPackImportResponse {
  imported_count: number;
  imported_luts: number;
  errors: string[];
  presets: PresetV2[];
}

export type ImportFieldStatus = "mapped" | "approximate" | "skipped";

export interface ImportFieldDiagnostic {
  source_key: string;
  target_field?: string | null;
  status: ImportFieldStatus;
  note?: string | null;
}

export interface PresetImportReport {
  filename: string;
  detected_format: string;
  preset_id?: string | null;
  preset_name?: string | null;
  kind?: PresetKind | null;
  mapped_count: number;
  approximate_count: number;
  skipped_count: number;
  mapped_fields: string[];
  approximate_fields: string[];
  skipped_fields: string[];
  warnings: string[];
  fidelity_summary: string;
  lut_asset_id?: string | null;
  diagnostics: ImportFieldDiagnostic[];
}

export interface PresetImportFileError {
  filename: string;
  error: string;
}

export interface PresetBatchImportResponse {
  imported_count: number;
  imported_luts: number;
  failed_count: number;
  presets: PresetV2[];
  reports: PresetImportReport[];
  errors: PresetImportFileError[];
}

export interface CommunityFeedEntry {
  id: string;
  name: string;
  kind: PresetKind;
  category: string;
  tags: string[];
  description: string;
  author: PresetAuthor;
  scopes: PresetScope[];
  child_safe: boolean;
  preview_image?: string | null;
  swatch?: string | null;
  share_code?: string | null;
  preset_url?: string | null;
  sha256?: string | null;
  has_external_lut: boolean;
  feed_id?: string | null;
  feed_name?: string | null;
  preview_preset?: PresetV2 | null;
}

export interface CommunityFeedSubscription {
  id: string;
  name: string;
  url: string;
  description: string;
  official: boolean;
  added_at: string;
  last_synced_at?: string | null;
}

export interface CommunitySourceStatus {
  id: string;
  name: string;
  url: string;
  official: boolean;
  status: "live" | "cached" | "offline" | "offline_fallback";
  count: number;
}

export interface CommunityCatalogResponse {
  count: number;
  offline_degraded: boolean;
  sources: CommunitySourceStatus[];
  feeds: CommunityFeedSubscription[];
  entries: CommunityFeedEntry[];
}

export interface CommunityInstallPreview {
  source_type: "pc2" | "pc1" | "remote_url" | "feed_entry";
  source_label: string;
  source_url?: string | null;
  has_external_lut: boolean;
  warnings: string[];
  preset: PresetV2CreatePayload;
  share_code?: string | null;
}

export interface CommunityInstallResponse {
  installed: boolean;
  preset: PresetV2;
  warnings: string[];
  has_external_lut: boolean;
}

export interface CommunityPublishBundle {
  preset_id?: string | null;
  preset_name: string;
  kind: PresetKind;
  scopes: PresetScope[];
  share_code: string;
  code_length: number;
  deep_link: string;
  github_submit_url?: string;
  sanitized: boolean;
}

export interface ActivePresetSlot {
  presetId: string;
  name: string;
  kind: "portrait" | "scene";
  scopes: PresetScope[];
  strength: number;
  enabled: boolean;
  childSafe: boolean;
  baseline: PresetPayload;
  manualDelta: Record<string, number | boolean | string | number[] | VirtualLightSource | null>;
  modified: boolean;
}

export interface PresetStackState {
  portrait: ActivePresetSlot | null;
  scene: ActivePresetSlot | null;
}

export interface LutDecompositionMetrics {
  whitebox_delta_e: number;
  whitebox_r2: number;
  combined_delta_e: number;
  combined_r2: number;
  residual_energy: number;
  mapped_summary: string[];
}

export interface HaldExtractResponse {
  saved: boolean;
  preset: PresetV2 | null;
  draft_preset: PresetV2CreatePayload;
  lut_asset_id: string | null;
  detected_level: number;
  marker_detected: boolean;
  compression_noise: number;
  warnings: string[];
  decomposition: LutDecompositionMetrics | null;
}

export interface LutDecomposeResponse {
  saved: boolean;
  preset: PresetV2 | null;
  draft_preset: PresetV2CreatePayload;
  residual_lut_asset_id: string | null;
  decomposition: LutDecompositionMetrics;
}

export type PairInferMode = "both" | "portrait" | "scene";

export type PairInferMetricLeaf = number | boolean | string | null;

export interface PairInferMetrics {
  portrait?: Record<string, PairInferMetricLeaf>;
  scene?: Record<string, PairInferMetricLeaf>;
  [key: string]: PairInferMetricLeaf | Record<string, PairInferMetricLeaf> | undefined;
}

export interface PairInferResponse {
  saved: boolean;
  face_detected_before: boolean;
  face_detected_after: boolean;
  portrait_preset: PresetV2 | null;
  scene_preset: PresetV2 | null;
  portrait_draft: PresetV2CreatePayload | null;
  scene_draft: PresetV2CreatePayload | null;
  metrics: PairInferMetrics;
  warnings: string[];
}

export type CommercialSoftwareProfile = "pixcake" | "meitu" | "xingtu" | "generic";

export interface PanelMappedRow {
  source_label: string;
  source_value: number;
  target_domain: string;
  target_field: string;
  target_label: string;
  scope: PresetScope;
  mapped_value: number;
  child_safe_clamped: boolean;
  note?: string | null;
}

export interface PanelUnmatchedItem {
  source_label?: string;
  source_value?: number;
  label?: string;
  value?: number;
  reason?: string;
}

export interface PanelParseResponse {
  software: CommercialSoftwareProfile;
  ocr_engine: string;
  extracted_text: string;
  mapped_rows: PanelMappedRow[];
  unmatched_items: PanelUnmatchedItem[];
  detected_slider_bars: number;
  warnings: string[];
  draft_preset: PresetV2CreatePayload | null;
  saved: boolean;
  preset: PresetV2 | null;
}

export interface CommercialParamRule {
  id?: string;
  software?: CommercialSoftwareProfile[];
  aliases: string[];
  target_domain: string;
  target_field: string;
  target_label: string;
  scope: PresetScope;
  source_range: [number, number];
  target_range: [number, number];
  gamma: number;
  child_safe_sensitive?: boolean;
  note?: string;
}

export interface CommercialParamMap {
  schema: string;
  version: number | string;
  description: string;
  rules: CommercialParamRule[];
}

export type TelemetryMode = "off" | "anonymous_recipe" | "training_flywheel";

export interface TelemetryStatusResponse {
  mode: TelemetryMode;
  endpoint_url: string;
  has_api_key: boolean;
  api_key_preview: string;
  auto_upload: boolean;
  max_source_edge: number;
  include_downsampled_source: boolean;
  include_roi_patches: boolean;
  strip_sensitive_exif: boolean;
  exclude_children: boolean;
  queued_bundles: number;
  queued_bytes: number;
  uploaded_total: number;
  skipped_child_safe_total: number;
  last_upload_at: string | null;
  last_error: string | null;
  backoff_remaining_seconds?: number;
}

export interface TelemetryConfigUpdate {
  mode?: TelemetryMode;
  endpoint_url?: string;
  api_key?: string;
  clear_api_key?: boolean;
  auto_upload?: boolean;
  max_source_edge?: number;
  include_downsampled_source?: boolean;
  include_roi_patches?: boolean;
}

export interface TelemetryConnectionTestResponse {
  ok: boolean;
  endpoint_url: string;
  latency_ms: number;
  server_version?: string | null;
  stored_bundles?: number | null;
  message: string;
}

export type SwapRegionMode = "eyes_only" | "full_face";

export interface BurstEyeSwapRequest {
  target_path: string;
  donor_paths: string[];
  output_dir?: string | null;
  target_face_indices?: number[] | null;
  region_mode?: SwapRegionMode;
  allow_already_open?: boolean;
}

export interface RescuedFaceItem {
  target_face_index: number;
  donor_path: string;
  donor_filename: string;
  donor_face_index: number;
  identity_similarity: number;
  before_eye_status: string;
  after_eye_status: string;
  donor_sharpness: number;
  region_mode: SwapRegionMode;
}

export interface BurstEyeSwapResponse {
  rescued_count: number;
  output_path: string | null;
  rescued_faces: RescuedFaceItem[];
  skipped_reasons: string[];
  models_used?: string[];
  message: string;
}

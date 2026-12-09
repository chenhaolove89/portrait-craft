import { normalizeFraming } from "./framing";
import { normalizeLocalLayers } from "./local";
import { withoutManualEdits } from "./manualRepair";
import type {
  BackdropReplaceMode,
  BackdropSettings,
  BlushShade,
  BrushStroke,
  CameraCalibrationSettings,
  ColorAdjustments,
  ColorGradingSettings,
  ColorWheelSettings,
  DefringeSettings,
  DodgeBurnStroke,
  EditSettings,
  ExportColorSpace,
  FaceRetouchOverrides,
  FacialDetailSettings,
  FilenameTemplate,
  FreqSepHighStroke,
  FreqSepLowStroke,
  FrequencySeparationSettings,
  LipstickFinish,
  LipstickShade,
  ManualLiquifyStroke,
  PresetConfig,
  RelightPreset,
  RelightSettings,
  RestoreMode,
  RestoreSettings,
  SourcePoint,
  ToneCurve,
  WatermarkPosition,
  WatermarkSettings,
  WorkbenchRecipe,
} from "../types/api";

const STORAGE_KEY = "portrait-craft.recipes.v1";

export const PRESET_ZH_LABELS: Record<string, string> = {
  commercial_portrait: "商业旗舰",
  studio_portrait: "影棚高定",
  vivid_portrait: "通透鲜活",
  cool_glow_portrait: "清透冷白",
  natural_portrait: "原生质感",
  natural_family: "自然居家",
  child_safe: "幼童柔护",
  backlit_warm: "暖阳逆光",
};

export function localizePresetName(name?: string | null, displayName?: string | null): string {
  if (name && PRESET_ZH_LABELS[name]) return PRESET_ZH_LABELS[name];
  if (displayName && PRESET_ZH_LABELS[displayName]) return PRESET_ZH_LABELS[displayName];
  return displayName || name || "";
}
const FALLBACK_FLYAWAY: Record<string, number | undefined> = {
  backlit_warm: 0.16,
  child_safe: 0.1,
  cool_glow_portrait: 0.16,
  natural_family: 0.18,
  natural_portrait: 0.16,
  vivid_portrait: 0.18,
};

export interface SavedRecipe {
  id: string;
  name: string;
  category: string;
  favorite: boolean;
  created_at: string;
  updated_at: string;
  thumbnail?: string;
  recipe: WorkbenchRecipe;
}

export interface ImportedRecipe {
  name: string;
  category: string;
  favorite: boolean;
  thumbnail?: string;
  recipe: unknown;
}

export type PresetExportEntry = Pick<
  SavedRecipe, "name" | "category" | "favorite" | "thumbnail" | "recipe"
>;

const DEFAULT_CURVE: ToneCurve = [0, 0.25, 0.5, 0.75, 1];

function normalizeCurve(curve?: unknown): ToneCurve {
  if (
    Array.isArray(curve) &&
    curve.length === 5 &&
    curve.every((v) => typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 1)
  ) {
    return [curve[0], curve[1], curve[2], curve[3], curve[4]];
  }
  return [...DEFAULT_CURVE];
}

function normalizeColor(color?: Partial<ColorAdjustments> | null): ColorAdjustments {
  const base = neutralColor();
  if (!color) return base;
  return {
    ...base,
    ...color,
    curve: normalizeCurve(color.curve),
    curve_red: normalizeCurve(color.curve_red),
    curve_green: normalizeCurve(color.curve_green),
    curve_blue: normalizeCurve(color.curve_blue),
    hsl: color.hsl ?? {},
  };
}

function normalizeManualLiquifyStrokes(value: unknown): ManualLiquifyStroke[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item): ManualLiquifyStroke[] => {
    const rec = record(item);
    if (!rec || !Array.isArray(rec.points) || rec.points.length < 1 || rec.points.length > 256) return [];
    const points = rec.points.filter(
      (pt): pt is SourcePoint =>
        Array.isArray(pt) &&
        pt.length === 2 &&
        typeof pt[0] === "number" &&
        Number.isFinite(pt[0]) &&
        pt[0] >= 0 &&
        pt[0] <= 1 &&
        typeof pt[1] === "number" &&
        Number.isFinite(pt[1]) &&
        pt[1] >= 0 &&
        pt[1] <= 1,
    );
    if (!points.length || points.length !== rec.points.length) return [];
    const radius = typeof rec.radius === "number" && Number.isFinite(rec.radius)
      ? Math.max(0.004, Math.min(0.35, rec.radius))
      : 0.06;
    const strength = typeof rec.strength === "number" && Number.isFinite(rec.strength)
      ? Math.max(0.001, Math.min(1, rec.strength))
      : 0.45;
    return [{
      mode: rec.mode === "reconstruct" ? "reconstruct" : "push",
      radius,
      strength,
      points: points.map((p): SourcePoint => [p[0], p[1]]),
    }];
  }).slice(0, 128);
}

const VALID_LIPSTICK_SHADES: readonly LipstickShade[] = ["bean_paste", "peach", "crimson", "brick_red"];
const VALID_LIPSTICK_FINISHES: readonly LipstickFinish[] = ["satin", "matte", "gloss"];
const VALID_BLUSH_SHADES: readonly BlushShade[] = ["peach", "rose", "apricot", "berry"];
const VALID_EXPORT_COLOR_SPACES: readonly ExportColorSpace[] = ["srgb", "display_p3", "adobe_rgb"];
const VALID_BACKDROP_MODES: readonly BackdropReplaceMode[] = ["none", "solid", "studio_gradient"];
const VALID_WATERMARK_POSITIONS: readonly WatermarkPosition[] = [
  "top_left", "top_center", "top_right",
  "middle_left", "center", "middle_right",
  "bottom_left", "bottom_center", "bottom_right",
  "tile",
];

export function defaultWatermarkSettings(): WatermarkSettings {
  return {
    enabled: false,
    kind: "text",
    text: "© PortraitCraft Studio",
    logo_path: null,
    font_scale: 0.036,
    color: "#FFFFFF",
    opacity: 0.45,
    position: "bottom_right",
    margin_ratio: 0.04,
    rotation: 0,
  };
}

export function defaultFilenameTemplate(): FilenameTemplate {
  return {
    enabled: false,
    pattern: "{orig}",
    seq_start: 1,
    date_str: null,
  };
}

function normalizeWatermark(value: unknown): WatermarkSettings {
  const base = defaultWatermarkSettings();
  const rec = record(value);
  if (!rec) return base;
  const color = typeof rec.color === "string" && /^#[0-9A-Fa-f]{6}$/.test(rec.color)
    ? rec.color.toUpperCase()
    : base.color;
  const position = typeof rec.position === "string" &&
    (VALID_WATERMARK_POSITIONS as readonly string[]).includes(rec.position)
    ? (rec.position as WatermarkPosition)
    : base.position;
  const rawLogo = typeof rec.logo_path === "string" ? rec.logo_path.trim() : "";
  const logo_path = rawLogo && !isNetworkOrDevicePath(rawLogo) ? rawLogo.slice(0, 4096) : null;
  return {
    enabled: rec.enabled === true,
    kind: rec.kind === "logo" ? "logo" : "text",
    text: typeof rec.text === "string" ? rec.text.slice(0, 120) : base.text,
    logo_path,
    font_scale: typeof rec.font_scale === "number" && Number.isFinite(rec.font_scale)
      ? Math.max(0.01, Math.min(0.18, rec.font_scale))
      : base.font_scale,
    color,
    opacity: typeof rec.opacity === "number" && Number.isFinite(rec.opacity)
      ? Math.max(0, Math.min(1, rec.opacity))
      : base.opacity,
    position,
    margin_ratio: typeof rec.margin_ratio === "number" && Number.isFinite(rec.margin_ratio)
      ? Math.max(0, Math.min(0.25, rec.margin_ratio))
      : base.margin_ratio,
    rotation: typeof rec.rotation === "number" && Number.isFinite(rec.rotation)
      ? Math.max(-180, Math.min(180, rec.rotation))
      : base.rotation,
  };
}

function normalizeFilenameTemplate(value: unknown): FilenameTemplate {
  const base = defaultFilenameTemplate();
  const rec = record(value);
  if (!rec) return base;
  const pattern = typeof rec.pattern === "string" && rec.pattern.trim()
    ? rec.pattern.slice(0, 160)
    : base.pattern;
  const seq_start = typeof rec.seq_start === "number" && Number.isFinite(rec.seq_start)
    ? Math.max(0, Math.min(999999, Math.floor(rec.seq_start)))
    : base.seq_start;
  const date_str = typeof rec.date_str === "string" && /^\d{8}$/.test(rec.date_str)
    ? rec.date_str
    : null;
  return {
    enabled: rec.enabled === true,
    pattern,
    seq_start,
    date_str,
  };
}

function normalizeDodgeBurnStrokes(value: unknown): DodgeBurnStroke[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item): DodgeBurnStroke[] => {
    const rec = record(item);
    if (!rec || !Array.isArray(rec.points) || rec.points.length < 1 || rec.points.length > 256) return [];
    const points = rec.points.filter(
      (pt): pt is SourcePoint =>
        Array.isArray(pt) &&
        pt.length === 2 &&
        typeof pt[0] === "number" &&
        Number.isFinite(pt[0]) &&
        pt[0] >= 0 &&
        pt[0] <= 1 &&
        typeof pt[1] === "number" &&
        Number.isFinite(pt[1]) &&
        pt[1] >= 0 &&
        pt[1] <= 1,
    );
    if (!points.length || points.length !== rec.points.length) return [];
    const radius = typeof rec.radius === "number" && Number.isFinite(rec.radius)
      ? Math.max(0.002, Math.min(0.35, rec.radius))
      : 0.04;
    const feather = typeof rec.feather === "number" && Number.isFinite(rec.feather)
      ? Math.max(0, Math.min(1, rec.feather))
      : 0.65;
    const flow = typeof rec.flow === "number" && Number.isFinite(rec.flow)
      ? Math.max(0.001, Math.min(1, rec.flow))
      : 0.35;
    const range = rec.range === "shadows" || rec.range === "highlights" ? rec.range : "midtones";
    return [{
      mode: rec.mode === "burn" ? "burn" : "dodge",
      radius,
      feather,
      flow,
      range,
      points: points.map((p): SourcePoint => [p[0], p[1]]),
    }];
  }).slice(0, 128);
}

function isUnitPoint(pt: unknown): pt is SourcePoint {
  return (
    Array.isArray(pt) &&
    pt.length === 2 &&
    typeof pt[0] === "number" &&
    Number.isFinite(pt[0]) &&
    pt[0] >= 0 &&
    pt[0] <= 1 &&
    typeof pt[1] === "number" &&
    Number.isFinite(pt[1]) &&
    pt[1] >= 0 &&
    pt[1] <= 1
  );
}

export function defaultFrequencySeparation(): FrequencySeparationSettings {
  return {
    method: "median_bilateral",
    split_radius: 0.008,
    radius_px: null,
    low_strokes: [],
    high_strokes: [],
  };
}

function normalizeFrequencySeparation(value: unknown): FrequencySeparationSettings {
  const base = defaultFrequencySeparation();
  const rec = record(value);
  if (!rec) return base;
  const method = rec.method === "gaussian" ? "gaussian" : "median_bilateral";
  const split_radius = typeof rec.split_radius === "number" && Number.isFinite(rec.split_radius)
    ? Math.max(0.002, Math.min(0.025, rec.split_radius))
    : base.split_radius;
  const radius_px = typeof rec.radius_px === "number" && Number.isFinite(rec.radius_px)
    ? Math.max(2, Math.min(24, rec.radius_px))
    : null;
  const low_strokes: FreqSepLowStroke[] = Array.isArray(rec.low_strokes)
    ? rec.low_strokes.flatMap((item): FreqSepLowStroke[] => {
      const s = record(item);
      if (!s || !Array.isArray(s.points) || s.points.length < 1 || s.points.length > 256) return [];
      const points = s.points.filter(isUnitPoint);
      if (!points.length || points.length !== s.points.length) return [];
      const radius = typeof s.radius === "number" && Number.isFinite(s.radius)
        ? Math.max(0.002, Math.min(0.35, s.radius))
        : 0.045;
      const feather = typeof s.feather === "number" && Number.isFinite(s.feather)
        ? Math.max(0, Math.min(1, s.feather))
        : 0.72;
      const flow = typeof s.flow === "number" && Number.isFinite(s.flow)
        ? Math.max(0.001, Math.min(1, s.flow))
        : 0.45;
      const sample_point = isUnitPoint(s.sample_point)
        ? ([s.sample_point[0], s.sample_point[1]] as SourcePoint)
        : null;
      return [{
        mode: s.mode === "low_sample_paint" ? "low_sample_paint" : "mixer_smooth",
        radius,
        feather,
        flow,
        sample_point,
        points: points.map((p): SourcePoint => [p[0], p[1]]),
      }];
    }).slice(0, 128)
    : [];
  const high_strokes: FreqSepHighStroke[] = Array.isArray(rec.high_strokes)
    ? rec.high_strokes.flatMap((item): FreqSepHighStroke[] => {
      const s = record(item);
      if (!s || !Array.isArray(s.points) || s.points.length < 1 || s.points.length > 256) return [];
      const points = s.points.filter(isUnitPoint);
      if (!points.length || points.length !== s.points.length) return [];
      const mode = s.mode === "high_clone" ? "high_clone" : "high_heal";
      const source = isUnitPoint(s.source) ? ([s.source[0], s.source[1]] as SourcePoint) : null;
      if (mode === "high_clone" && !source) return [];
      const radius = typeof s.radius === "number" && Number.isFinite(s.radius)
        ? Math.max(0.002, Math.min(0.25, s.radius))
        : 0.018;
      const feather = typeof s.feather === "number" && Number.isFinite(s.feather)
        ? Math.max(0, Math.min(1, s.feather))
        : 0.45;
      const flow = typeof s.flow === "number" && Number.isFinite(s.flow)
        ? Math.max(0.001, Math.min(1, s.flow))
        : 0.85;
      return [{
        mode,
        radius,
        feather,
        flow,
        source,
        points: points.map((p): SourcePoint => [p[0], p[1]]),
      }];
    }).slice(0, 128)
    : [];
  return { method, split_radius, radius_px, low_strokes, high_strokes };
}

function normalizeFreezeStrokes(value: unknown): BrushStroke[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item): BrushStroke[] => {
    const rec = record(item);
    if (!rec || !Array.isArray(rec.points) || rec.points.length < 1 || rec.points.length > 1024) return [];
    const points = rec.points.filter(
      (pt): pt is SourcePoint =>
        Array.isArray(pt) &&
        pt.length === 2 &&
        typeof pt[0] === "number" &&
        Number.isFinite(pt[0]) &&
        pt[0] >= 0 &&
        pt[0] <= 1 &&
        typeof pt[1] === "number" &&
        Number.isFinite(pt[1]) &&
        pt[1] >= 0 &&
        pt[1] <= 1,
    );
    if (!points.length || points.length !== rec.points.length) return [];
    const size = typeof rec.size === "number" && Number.isFinite(rec.size)
      ? Math.max(0.002, Math.min(0.5, rec.size))
      : 0.06;
    const feather = typeof rec.feather === "number" && Number.isFinite(rec.feather)
      ? Math.max(0, Math.min(1, rec.feather))
      : 0.4;
    const flow = typeof rec.flow === "number" && Number.isFinite(rec.flow)
      ? Math.max(0.001, Math.min(1, rec.flow))
      : 0.85;
    return [{
      mode: rec.mode === "erase" ? "erase" : "paint",
      size,
      feather,
      flow,
      points: points.map((p): SourcePoint => [p[0], p[1]]),
    }];
  }).slice(0, 64);
}

function neutralColor(): ColorAdjustments {
  return {
    exposure: 0, contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0,
    temperature: 0, tint: 0, vibrance: 0, saturation: 0,
    black_point: 0, white_point: 1, gamma: 1,
    curve: [...DEFAULT_CURVE],
    curve_red: [...DEFAULT_CURVE],
    curve_green: [...DEFAULT_CURVE],
    curve_blue: [...DEFAULT_CURVE],
    hsl: {},
  };
}

function neutralFacialDetails(): FacialDetailSettings {
  return {
    flyaway_removal: { enabled: false, strength: 0.15 },
    outer_flyaway_removal: { enabled: false, strength: 0.16 },
    teeth_whitening: { enabled: false, strength: 0.16 },
    catchlight: { enabled: false, strength: 0.12 },
  };
}

const VALID_RELIGHT_PRESETS: readonly RelightPreset[] = [
  "none",
  "studio_left",
  "studio_right",
  "top_rim",
  "warm_sunset",
  "soft_fill",
];
const VALID_RESTORE_MODES: readonly RestoreMode[] = ["off", "denoise", "deblur"];

export function defaultRelightSettings(): RelightSettings {
  return {
    preset: "none",
    strength: 0,
    warmth: 0,
    shadow_lift: 0,
    preserve_background: 85,
  };
}

export function defaultRestoreSettings(): RestoreSettings {
  return {
    mode: "off",
    strength: 0,
    detail_preserve: 35,
    face_restore_enabled: false,
    face_restore_fidelity: 0.8,
    face_restore_strength: 65,
  };
}

export function defaultBackdropSettings(): BackdropSettings {
  return {
    cleanup_strength: 0,
    replace_mode: "none",
    replace_color: "#E6E9EE",
    gradient_edge_darken: 0.25,
    decontaminate_edges: 0.65,
    edge_match_strength: 0.3,
  };
}

function normalizeBackdrop(value: unknown): BackdropSettings {
  const base = defaultBackdropSettings();
  const rec = record(value);
  if (!rec) return base;
  const replace_mode = typeof rec.replace_mode === "string"
    && (VALID_BACKDROP_MODES as readonly string[]).includes(rec.replace_mode)
    ? (rec.replace_mode as BackdropReplaceMode)
    : base.replace_mode;
  const replace_color = typeof rec.replace_color === "string" && /^#[0-9A-Fa-f]{6}$/.test(rec.replace_color)
    ? rec.replace_color.toUpperCase()
    : base.replace_color;
  const clamp01 = (v: unknown, fallback: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : fallback;
  return {
    cleanup_strength: clamp01(rec.cleanup_strength, base.cleanup_strength),
    replace_mode,
    replace_color,
    gradient_edge_darken: clamp01(rec.gradient_edge_darken, base.gradient_edge_darken),
    decontaminate_edges: clamp01(rec.decontaminate_edges, base.decontaminate_edges),
    edge_match_strength: clamp01(rec.edge_match_strength, base.edge_match_strength),
  };
}

function normalizeRelight(value: unknown): RelightSettings {
  const base = defaultRelightSettings();
  const rec = record(value);
  if (!rec) return base;
  const preset = typeof rec.preset === "string" && (VALID_RELIGHT_PRESETS as readonly string[]).includes(rec.preset)
    ? (rec.preset as RelightPreset)
    : base.preset;
  const clampPct = (v: unknown, fallback: number, min = 0, max = 100) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  return {
    preset,
    strength: clampPct(rec.strength, base.strength, 0, 100),
    warmth: clampPct(rec.warmth, base.warmth, -100, 100),
    shadow_lift: clampPct(rec.shadow_lift, base.shadow_lift, 0, 100),
    preserve_background: clampPct(rec.preserve_background, base.preserve_background, 0, 100),
  };
}

function normalizeRestore(value: unknown): RestoreSettings {
  const base = defaultRestoreSettings();
  const rec = record(value);
  if (!rec) return base;
  const mode = typeof rec.mode === "string" && (VALID_RESTORE_MODES as readonly string[]).includes(rec.mode)
    ? (rec.mode as RestoreMode)
    : base.mode;
  const clamp = (v: unknown, fallback: number, min: number, max: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  return {
    mode,
    strength: clamp(rec.strength, base.strength, 0, 100),
    detail_preserve: clamp(rec.detail_preserve, base.detail_preserve, 0, 100),
    face_restore_enabled: rec.face_restore_enabled === true,
    face_restore_fidelity: Math.round(clamp(rec.face_restore_fidelity, base.face_restore_fidelity, 0.65, 0.95) * 100) / 100,
    face_restore_strength: clamp(rec.face_restore_strength, base.face_restore_strength, 0, 100),
  };
}

export function defaultColorWheel(): ColorWheelSettings {
  return { hue: 0, saturation: 0, luminance: 0 };
}

export function defaultColorGrading(): ColorGradingSettings {
  return {
    shadows: defaultColorWheel(),
    midtones: defaultColorWheel(),
    highlights: defaultColorWheel(),
    blending: 50,
    balance: 0,
  };
}

export function defaultCameraCalibration(): CameraCalibrationSettings {
  return {
    shadow_tint: 0,
    red_hue: 0,
    red_saturation: 0,
    green_hue: 0,
    green_saturation: 0,
    blue_hue: 0,
    blue_saturation: 0,
  };
}

export function defaultDefringe(): DefringeSettings {
  return {
    purple_amount: 0,
    purple_hue_low: 265,
    purple_hue_high: 335,
    green_amount: 0,
    green_hue_low: 85,
    green_hue_high: 165,
  };
}

function normalizeColorWheel(value: unknown): ColorWheelSettings {
  const base = defaultColorWheel();
  const rec = record(value);
  if (!rec) return base;
  const clamp = (v: unknown, fallback: number, min: number, max: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  return {
    hue: clamp(rec.hue, base.hue, 0, 360),
    saturation: clamp(rec.saturation, base.saturation, 0, 100),
    luminance: clamp(rec.luminance, base.luminance, -100, 100),
  };
}

function normalizeColorGrading(value: unknown): ColorGradingSettings {
  const base = defaultColorGrading();
  const rec = record(value);
  if (!rec) return base;
  const clamp = (v: unknown, fallback: number, min: number, max: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  return {
    shadows: normalizeColorWheel(rec.shadows),
    midtones: normalizeColorWheel(rec.midtones),
    highlights: normalizeColorWheel(rec.highlights),
    blending: clamp(rec.blending, base.blending, 0, 100),
    balance: clamp(rec.balance, base.balance, -100, 100),
  };
}

function normalizeCameraCalibration(value: unknown): CameraCalibrationSettings {
  const base = defaultCameraCalibration();
  const rec = record(value);
  if (!rec) return base;
  const clamp = (v: unknown, fallback: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(-100, Math.min(100, v)) : fallback;
  return {
    shadow_tint: clamp(rec.shadow_tint, base.shadow_tint),
    red_hue: clamp(rec.red_hue, base.red_hue),
    red_saturation: clamp(rec.red_saturation, base.red_saturation),
    green_hue: clamp(rec.green_hue, base.green_hue),
    green_saturation: clamp(rec.green_saturation, base.green_saturation),
    blue_hue: clamp(rec.blue_hue, base.blue_hue),
    blue_saturation: clamp(rec.blue_saturation, base.blue_saturation),
  };
}

function normalizeDefringe(value: unknown): DefringeSettings {
  const base = defaultDefringe();
  const rec = record(value);
  if (!rec) return base;
  const clamp = (v: unknown, fallback: number, min: number, max: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  const pLow = clamp(rec.purple_hue_low, base.purple_hue_low, 0, 360);
  const pHigh = Math.max(pLow, clamp(rec.purple_hue_high, base.purple_hue_high, 0, 360));
  const gLow = clamp(rec.green_hue_low, base.green_hue_low, 0, 360);
  const gHigh = Math.max(gLow, clamp(rec.green_hue_high, base.green_hue_high, 0, 360));
  return {
    purple_amount: clamp(rec.purple_amount, base.purple_amount, 0, 100),
    purple_hue_low: pLow,
    purple_hue_high: pHigh,
    green_amount: clamp(rec.green_amount, base.green_amount, 0, 100),
    green_hue_low: gLow,
    green_hue_high: gHigh,
  };
}

function neutralEdits(): EditSettings {
  return {
    color: neutralColor(),
    color_grading: defaultColorGrading(),
    camera_calibration: defaultCameraCalibration(),
    defringe: defaultDefringe(),
    subject: neutralColor(), background: neutralColor(),
    backdrop: defaultBackdropSettings(),
    background_blur: 0,
    background_blur_mode: "depth_3d",
    depth_focal_plane: 0.78,
    depth_auto_focus: true,
    depth_aperture: 0.65,
    clothing: neutralColor(), lut: null,
    detail: { clarity: 0, sharpening: 0, noise_reduction: 0, grain: 0 },
    relight: defaultRelightSettings(),
    restore: defaultRestoreSettings(),
    dehaze: 0,
    vignette_amount: 0,
    vignette_midpoint: 50,
    vignette_feather: 50,
    facial_details: neutralFacialDetails(),
    framing: normalizeFraming(null),
    local_adjustments: [],
    repairs: [],
    mask_corrections: { skin: [], hairline: [], protect: [] },
    dodge_burn_strokes: [],
    frequency_separation: defaultFrequencySeparation(),
    liquify_strokes: [],
    liquify_freeze_strokes: [],
  };
}

export function fromPreset(preset: PresetConfig): WorkbenchRecipe {
  const adjustments = preset.adjustments ? structuredClone(preset.adjustments) : neutralEdits();
  const flyawayStrength = FALLBACK_FLYAWAY[preset.name];
  if (!preset.adjustments && flyawayStrength !== undefined) {
    adjustments.facial_details.flyaway_removal = { enabled: true, strength: flyawayStrength };
  }
  return normalizeRecipe({
    preset: preset.name,
    strength_overrides: { ...preset.strengths },
    adjustments,
    face_edits: [],
    export_format: preset.export_format,
    export_bit_depth: preset.export_bit_depth ?? 8,
    export_color_space: preset.export_color_space ?? "srgb",
    preserve_exif: preset.preserve_exif ?? true,
    tiff_compression: preset.tiff_compression ?? "none",
    export_quality: preset.export_quality,
    export_max_edge: preset.export_max_edge ?? null,
    create_psd: preset.create_psd,
    create_proof: preset.create_proof,
    color_match: null,
    watermark: preset.watermark ? structuredClone(preset.watermark) : defaultWatermarkSettings(),
    filename_template: preset.filename_template ? structuredClone(preset.filename_template) : defaultFilenameTemplate(),
  });
}

export function normalizeRecipe(recipe: WorkbenchRecipe): WorkbenchRecipe {
  return {
    ...recipe,
    strength_overrides: {
      ...recipe.strength_overrides,
      neutral_gray: recipe.strength_overrides.neutral_gray ?? 0,
      skin_whitening: recipe.strength_overrides.skin_whitening ?? 0,
      skin_tone_unify: recipe.strength_overrides.skin_tone_unify ?? 0,
      body_skin_tone: recipe.strength_overrides.body_skin_tone ?? 0,
      shine_removal: recipe.strength_overrides.shine_removal ?? 0,
      eyeglass_glare_removal: recipe.strength_overrides.eyeglass_glare_removal ?? 0,
      eye_bag_removal: recipe.strength_overrides.eye_bag_removal ?? 0,
      nasolabial_fold: recipe.strength_overrides.nasolabial_fold ?? 0,
      fine_wrinkle_removal: recipe.strength_overrides.fine_wrinkle_removal ?? 0,
      smile_line_sculpt: recipe.strength_overrides.smile_line_sculpt ?? 0,
      double_chin_removal: recipe.strength_overrides.double_chin_removal ?? 0,
      neck_wrinkle_removal: recipe.strength_overrides.neck_wrinkle_removal ?? 0,
      eye_white: recipe.strength_overrides.eye_white ?? 0,
      teeth_whitening: recipe.strength_overrides.teeth_whitening ?? 0,
      lip_color: recipe.strength_overrides.lip_color ?? 0,
      eyebrow_detail: recipe.strength_overrides.eyebrow_detail ?? 0,
      eye_size: recipe.strength_overrides.eye_size ?? 0,
      nose_width: recipe.strength_overrides.nose_width ?? 0,
      mouth_width: recipe.strength_overrides.mouth_width ?? 0,
      jaw_slim: recipe.strength_overrides.jaw_slim ?? 0,
      cheekbone_slim: recipe.strength_overrides.cheekbone_slim ?? 0,
      smooth_face_contour: recipe.strength_overrides.smooth_face_contour ?? 0,
      chin_length: recipe.strength_overrides.chin_length ?? 0,
      face_scale: recipe.strength_overrides.face_scale ?? 0,
      smile_lift: recipe.strength_overrides.smile_lift ?? 0,
      hairline_height: recipe.strength_overrides.hairline_height ?? 0,
      hair_part_fill: recipe.strength_overrides.hair_part_fill ?? 0,
      hair_shine: recipe.strength_overrides.hair_shine ?? 0,
      hair_volume: recipe.strength_overrides.hair_volume ?? 0,
      eye_distance: recipe.strength_overrides.eye_distance ?? 0,
      lipstick: recipe.strength_overrides.lipstick ?? 0,
      lipstick_shade: (VALID_LIPSTICK_SHADES as readonly string[]).includes(
        String(recipe.strength_overrides.lipstick_shade ?? ""),
      )
        ? recipe.strength_overrides.lipstick_shade
        : "bean_paste",
      lipstick_finish: (VALID_LIPSTICK_FINISHES as readonly string[]).includes(
        String(recipe.strength_overrides.lipstick_finish ?? ""),
      )
        ? recipe.strength_overrides.lipstick_finish
        : "satin",
      blush: recipe.strength_overrides.blush ?? 0,
      blush_shade: (VALID_BLUSH_SHADES as readonly string[]).includes(
        String(recipe.strength_overrides.blush_shade ?? ""),
      )
        ? recipe.strength_overrides.blush_shade
        : "peach",
      eyeshadow: recipe.strength_overrides.eyeshadow ?? 0,
      aegyo_sal: recipe.strength_overrides.aegyo_sal ?? 0,
      contour: recipe.strength_overrides.contour ?? 0,
      body_skin_smoothing: recipe.strength_overrides.body_skin_smoothing ?? 0,
      body_skin_evenness: recipe.strength_overrides.body_skin_evenness ?? 0,
      underarm_cleanup: recipe.strength_overrides.underarm_cleanup ?? 0,
      clothing_dewrinkle: recipe.strength_overrides.clothing_dewrinkle ?? 0,
      head_scale: recipe.strength_overrides.head_scale ?? 0,
      shoulder_width: recipe.strength_overrides.shoulder_width ?? 0,
      waist_slim: recipe.strength_overrides.waist_slim ?? 0,
      arm_slim: recipe.strength_overrides.arm_slim ?? 0,
      hip_width: recipe.strength_overrides.hip_width ?? 0,
      leg_slim: recipe.strength_overrides.leg_slim ?? 0,
      leg_length: recipe.strength_overrides.leg_length ?? 0,
      allow_face_reshape: recipe.strength_overrides.allow_face_reshape ?? false,
      allow_body_reshape: recipe.strength_overrides.allow_body_reshape ?? false,
      auto_subject_adaptation: recipe.strength_overrides.auto_subject_adaptation ?? false,
    },
    face_edits: recipe.face_edits ?? [],
    adjustments: {
      ...recipe.adjustments,
      color: normalizeColor(recipe.adjustments.color),
      color_grading: normalizeColorGrading(recipe.adjustments.color_grading),
      camera_calibration: normalizeCameraCalibration(recipe.adjustments.camera_calibration),
      defringe: normalizeDefringe(recipe.adjustments.defringe),
      subject: normalizeColor(recipe.adjustments.subject),
      background: normalizeColor(recipe.adjustments.background),
      backdrop: normalizeBackdrop(recipe.adjustments.backdrop),
      background_blur: recipe.adjustments.background_blur ?? 0,
      background_blur_mode:
        recipe.adjustments.background_blur_mode === "gaussian_2d" ? "gaussian_2d" : "depth_3d",
      depth_focal_plane:
        typeof recipe.adjustments.depth_focal_plane === "number"
        && Number.isFinite(recipe.adjustments.depth_focal_plane)
          ? Math.max(0, Math.min(1, recipe.adjustments.depth_focal_plane))
          : 0.78,
      depth_auto_focus:
        typeof recipe.adjustments.depth_auto_focus === "boolean"
          ? recipe.adjustments.depth_auto_focus
          : true,
      depth_aperture:
        typeof recipe.adjustments.depth_aperture === "number"
        && Number.isFinite(recipe.adjustments.depth_aperture)
          ? Math.max(0, Math.min(1, recipe.adjustments.depth_aperture))
          : 0.65,
      clothing: normalizeColor(recipe.adjustments.clothing),
      lut: recipe.adjustments.lut ?? null,
      relight: normalizeRelight(recipe.adjustments.relight),
      restore: normalizeRestore(recipe.adjustments.restore),
      dehaze: typeof recipe.adjustments.dehaze === "number" && Number.isFinite(recipe.adjustments.dehaze)
        ? Math.max(-100, Math.min(100, recipe.adjustments.dehaze))
        : 0,
      vignette_amount: typeof recipe.adjustments.vignette_amount === "number" && Number.isFinite(recipe.adjustments.vignette_amount)
        ? Math.max(-100, Math.min(100, recipe.adjustments.vignette_amount))
        : 0,
      vignette_midpoint: typeof recipe.adjustments.vignette_midpoint === "number" && Number.isFinite(recipe.adjustments.vignette_midpoint)
        ? Math.max(0, Math.min(100, recipe.adjustments.vignette_midpoint))
        : 50,
      vignette_feather: typeof recipe.adjustments.vignette_feather === "number" && Number.isFinite(recipe.adjustments.vignette_feather)
        ? Math.max(0, Math.min(100, recipe.adjustments.vignette_feather))
        : 50,
      facial_details: {
        ...neutralFacialDetails(),
        ...recipe.adjustments.facial_details,
      },
      framing: normalizeFraming(recipe.adjustments.framing),
      local_adjustments: normalizeLocalLayers(recipe.adjustments.local_adjustments),
      repairs: recipe.adjustments.repairs ?? [],
      mask_corrections: {
        skin: recipe.adjustments.mask_corrections?.skin ?? [],
        hairline: recipe.adjustments.mask_corrections?.hairline ?? [],
        protect: normalizeFreezeStrokes(recipe.adjustments.mask_corrections?.protect),
      },
      dodge_burn_strokes: normalizeDodgeBurnStrokes(recipe.adjustments.dodge_burn_strokes),
      frequency_separation: normalizeFrequencySeparation(recipe.adjustments.frequency_separation),
      liquify_strokes: normalizeManualLiquifyStrokes(recipe.adjustments.liquify_strokes),
      liquify_freeze_strokes: normalizeFreezeStrokes(recipe.adjustments.liquify_freeze_strokes),
    },
    export_bit_depth: recipe.export_bit_depth ?? 8,
    export_color_space: (VALID_EXPORT_COLOR_SPACES as readonly string[]).includes(
      String(recipe.export_color_space ?? ""),
    )
      ? recipe.export_color_space
      : "srgb",
    preserve_exif: recipe.preserve_exif ?? true,
    tiff_compression: recipe.tiff_compression ?? "none",
    color_match:
      recipe.color_match && !isNetworkOrDevicePath(recipe.color_match.reference_path)
        ? recipe.color_match
        : null,
    watermark: normalizeWatermark(recipe.watermark),
    filename_template: normalizeFilenameTemplate(recipe.filename_template),
  };
}

export function setFaceStrength<K extends keyof FaceRetouchOverrides>(
  recipe: WorkbenchRecipe,
  faceIndex: number,
  field: K,
  value: NonNullable<FaceRetouchOverrides[K]>,
): WorkbenchRecipe {
  const current = recipe.face_edits.find((edit) => edit.face_index === faceIndex)?.overrides ?? {};
  const faceEdits = recipe.face_edits.filter((edit) => edit.face_index !== faceIndex);
  faceEdits.push({ face_index: faceIndex, overrides: { ...current, [field]: value } });
  faceEdits.sort((left, right) => left.face_index - right.face_index);
  return { ...recipe, face_edits: faceEdits };
}

export function clearFaceStrengths(recipe: WorkbenchRecipe, faceIndex: number): WorkbenchRecipe {
  return {
    ...recipe,
    face_edits: recipe.face_edits.filter((edit) => edit.face_index !== faceIndex),
  };
}

export function clearFaceStrengthField(
  recipe: WorkbenchRecipe,
  faceIndex: number,
  field: keyof FaceRetouchOverrides,
): WorkbenchRecipe {
  const existing = recipe.face_edits.find((edit) => edit.face_index === faceIndex);
  if (!existing || existing.overrides[field] === undefined) return recipe;
  const { [field]: _removed, ...rest } = existing.overrides;
  const remaining = recipe.face_edits.filter((edit) => edit.face_index !== faceIndex);
  if (Object.keys(rest).length > 0) {
    remaining.push({ face_index: faceIndex, overrides: rest });
    remaining.sort((left, right) => left.face_index - right.face_index);
  }
  return { ...recipe, face_edits: remaining };
}

export function isNetworkOrDevicePath(rawPath: string): boolean {
  const text = rawPath.trim();
  if (!text) return false;
  if (/^[a-zA-Z][a-zA-Z0-9+.-]{1,}:/.test(text)) return true;
  const normalized = text.replace(/\//g, "\\");
  return normalized.startsWith("\\\\") || normalized.startsWith("\\??\\");
}
function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : null;
}

function label(value: unknown, fallback: string, maxLength = 60): string {
  return (typeof value === "string" ? value.trim() : "").slice(0, maxLength) || fallback;
}

function thumbnail(value: unknown): string | undefined {
  return typeof value === "string" && value.length <= 80_000 &&
    /^data:image\/jpeg;base64,[a-zA-Z0-9+/]+={0,2}$/.test(value) ? value : undefined;
}

export function createSavedRecipe(
  name: string,
  recipe: WorkbenchRecipe,
  metadata: Partial<Pick<SavedRecipe, "category" | "favorite" | "thumbnail">> = {},
): SavedRecipe {
  const now = new Date().toISOString();
  return {
    id: globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`,
    name: label(name, recipe.preset),
    category: label(metadata.category, "Uncategorized", 40),
    favorite: metadata.favorite === true,
    created_at: now,
    updated_at: now,
    thumbnail: thumbnail(metadata.thumbnail),
    recipe: structuredClone({ ...recipe, adjustments: withoutManualEdits(recipe.adjustments) }),
  };
}

export function uniquePresetName(value: string, recipes: SavedRecipe[]): string {
  const base = label(value, "Untitled preset");
  const names = new Set(recipes.map((item) => item.name.toLocaleLowerCase()));
  if (!names.has(base.toLocaleLowerCase())) return base;
  for (let index = 2; ; index += 1) {
    const suffix = ` (${index})`;
    const candidate = `${base.slice(0, 60 - suffix.length)}${suffix}`;
    if (!names.has(candidate.toLocaleLowerCase())) return candidate;
  }
}

export function loadRecipes(): SavedRecipe[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    if (!Array.isArray(stored)) return [];
    return stored.flatMap((value): SavedRecipe[] => {
      const entry = record(value);
      const recipe = record(entry?.recipe);
      if (!entry || !recipe || typeof recipe.preset !== "string" ||
        !record(recipe.strength_overrides) || !record(recipe.adjustments)) return [];
      const saved = createSavedRecipe(
        label(entry.name, recipe.preset),
        normalizeRecipe(recipe as unknown as WorkbenchRecipe),
        entry,
      );
      // Keep stable IDs and timestamps when reading existing libraries.
      saved.id = label(entry.id, saved.id, 100);
      saved.created_at = label(entry.created_at, saved.created_at, 40);
      saved.updated_at = label(entry.updated_at, saved.updated_at, 40);
      return [saved];
    });
  } catch {
    return [];
  }
}

export function storeRecipes(recipes: SavedRecipe[]): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(recipes));
}

export function parseRecipeBundle(text: string): ImportedRecipe[] {
  const root = record(JSON.parse(text) as unknown);
  if (!root) throw new Error("Choose a Portrait Craft recipe or preset-library JSON file.");
  const bundled = root.kind === "portrait-craft.preset-library";
  if (root.version !== 1 || (bundled && !Array.isArray(root.presets)) ||
    (!bundled && typeof root.preset !== "string")) {
    throw new Error("Unsupported preset file; expected a version 1 recipe or preset library.");
  }
  const entries = bundled ? root.presets as unknown[] : [root];
  if (entries.length < 1 || entries.length > 64) {
    throw new Error("A preset library must contain between 1 and 64 presets.");
  }
  return entries.map((value, index) => {
    const entry = record(value);
    const recipe = bundled ? entry?.recipe : entry;
    const recipeObj = record(recipe);
    if (!entry || !recipeObj) throw new Error(`Preset ${index + 1} has no valid recipe.`);
    const colorMatch = record(recipeObj.color_match);
    if (colorMatch && typeof colorMatch.reference_path === "string" &&
      isNetworkOrDevicePath(colorMatch.reference_path)) {
      throw new Error(`Preset ${index + 1} references an unsupported network or device path.`);
    }
    return {
      name: label(entry.name, `Imported preset ${index + 1}`),
      category: label(entry.category, "Imported", 40),
      favorite: entry.favorite === true,
      thumbnail: thumbnail(entry.thumbnail),
      recipe,
    };
  });
}

export function createRecipeBundle(
  entries: PresetExportEntry[], includeLocalMasks = false,
): string {
  return JSON.stringify({
    kind: "portrait-craft.preset-library",
    version: 1,
    includes_local_masks: includeLocalMasks,
    presets: entries.map((entry) => ({
      name: entry.name,
      category: entry.category,
      favorite: entry.favorite,
      thumbnail: thumbnail(entry.thumbnail),
      recipe: {
        ...entry.recipe,
        adjustments: {
          ...withoutManualEdits(entry.recipe.adjustments),
          local_adjustments: includeLocalMasks ? entry.recipe.adjustments.local_adjustments : [],
        },
      },
    })),
  }, null, 2);
}

export async function createPresetThumbnail(dataUrl: string): Promise<string | undefined> {
  if (!dataUrl.startsWith("data:image/")) return undefined;
  const image = await new Promise<HTMLImageElement>((resolve, reject) => {
    const candidate = new Image();
    const timeout = globalThis.setTimeout(() => reject(new Error("Thumbnail decoding timed out.")), 2500);
    candidate.onload = () => {
      globalThis.clearTimeout(timeout);
      resolve(candidate);
    };
    candidate.onerror = () => {
      globalThis.clearTimeout(timeout);
      reject(new Error("Could not decode the preview thumbnail."));
    };
    candidate.src = dataUrl;
  });
  const canvas = document.createElement("canvas");
  canvas.width = 160;
  canvas.height = 100;
  const context = canvas.getContext("2d");
  if (!context) return undefined;
  const scale = Math.min(canvas.width / image.naturalWidth, canvas.height / image.naturalHeight);
  const width = Math.max(1, Math.round(image.naturalWidth * scale));
  const height = Math.max(1, Math.round(image.naturalHeight * scale));
  context.fillStyle = "#141821";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, (canvas.width - width) / 2, (canvas.height - height) / 2, width, height);
  return canvas.toDataURL("image/jpeg", 0.76);
}

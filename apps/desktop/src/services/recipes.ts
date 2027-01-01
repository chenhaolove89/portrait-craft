import { presetDefaults } from "../i18n/protocol";
import { tr } from "../i18n";
import { normalizeFraming } from "./framing";
import { normalizeLocalLayers } from "./local";
import { withoutManualEdits } from "./manualRepair";
import { normalizeFaceRetouchOverrides, normalizeRetouchStrengths, presetVirtualLights, VALID_CATCHLIGHT_STYLES } from "./parameterRegistry";
import type {
  ArtFrameSettings,
  ArtFrameStyle,
  BackdropReplaceMode,
  BackdropSettings,
  BeforeAfterLayout,
  BrushStroke,
  CameraCalibrationSettings,
  CatchlightStyle,
  ColorAdjustments,
  ColorGradingSettings,
  ColorMatchSettings,
  ColorWheelSettings,
  DefringeSettings,
  DodgeBurnStroke,
  EditSettings,
  ExportColorSpace,
  ExportFormat,
  FaceEdit,
  FaceRetouchOverrides,
  FacialDetailSettings,
  FilenameTemplate,
  FreqSepHighStroke,
  FreqSepLowStroke,
  FrequencySeparationSettings,
  ManualLiquifyStroke,
  PresetConfig,
  RelightPreset,
  RelightSettings,
  RepairStroke,
  RestoreMode,
  RestoreSettings,
  SourcePoint,
  ToneCurve,
  VirtualLightSource,
  WatermarkPosition,
  WatermarkSettings,
  WorkbenchRecipe,
} from "../types/api";

const STORAGE_KEY = "portrait-craft.recipes.v1";

export const CLASSIC_PRESET_NAMES: Record<string, string> = {
  get commercial_portrait() { return tr("presetText.signatureEditorial"); },
  get studio_portrait() { return tr("projectHubView.coutureStudio"); },
  get vivid_portrait() { return tr("presetText.clearAndVivid"); },
  get cool_glow_portrait() { return tr("recipes.coolAndClear"); },
  get natural_portrait() { return tr("presetText.trueTexture"); },
  get natural_family() { return tr("presetText.atHome"); },
  get child_safe() { return tr("projectHubView.gentleForChildren"); },
  get backlit_warm() { return tr("presetText.goldenBacklight"); },
  get bridal_luminous() { return tr("recipes.luminousBridal"); },
  get korean_studio() { return tr("recipes.koreanStudio"); },
  get japanese_airy() { return tr("recipes.airyJapaneseLight"); },
  get forest_fresh() { return tr("recipes.outdoorWoodland"); },
  get film_editorial() { return tr("recipes.vintageFilm"); },
  get vintage_hk() { return tr("recipes.hongKongCinema"); },
  get night_neon_portrait() { return tr("presetText.nightAtmosphere"); },
  get monochrome_editorial() { return tr("recipes.fineArtMonochrome"); },
};

export function localizePresetName(name?: string | null, displayName?: string | null): string {
  if (name && CLASSIC_PRESET_NAMES[name]) return CLASSIC_PRESET_NAMES[name];
  if (displayName && CLASSIC_PRESET_NAMES[displayName]) return CLASSIC_PRESET_NAMES[displayName];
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

function finiteNumber(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function clampNum(value: unknown, fallback: number, min: number, max: number): number {
  const n = finiteNumber(value, fallback);
  return Math.max(min, Math.min(max, n));
}

const VALID_HSL_HUES = [
  "red",
  "orange",
  "yellow",
  "green",
  "aqua",
  "blue",
  "purple",
  "magenta",
] as const;

function normalizeColor(color?: Partial<ColorAdjustments> | null): ColorAdjustments {
  const base = neutralColor();
  const rec = record(color);
  if (!rec) return base;
  const rawHsl = record(rec.hsl);
  const hsl: ColorAdjustments["hsl"] = {};
  if (rawHsl) {
    for (const hueKey of VALID_HSL_HUES) {
      const band = record(rawHsl[hueKey]);
      if (!band) continue;
      hsl[hueKey] = {
        hue: clampNum(band.hue, 0, -45, 45),
        saturation: clampNum(band.saturation, 0, -1, 1),
        lightness: clampNum(band.lightness, 0, -1, 1),
        saturation_limit: clampNum(band.saturation_limit, 1, 0, 1),
      };
    }
  }
  return {
    exposure: clampNum(rec.exposure, base.exposure, -4, 4),
    contrast: clampNum(rec.contrast, base.contrast, -1, 1),
    highlights: clampNum(rec.highlights, base.highlights, -1, 1),
    shadows: clampNum(rec.shadows, base.shadows, -1, 1),
    whites: clampNum(rec.whites, base.whites, -1, 1),
    blacks: clampNum(rec.blacks, base.blacks, -1, 1),
    temperature: clampNum(rec.temperature, base.temperature, -1, 1),
    tint: clampNum(rec.tint, base.tint, -1, 1),
    vibrance: clampNum(rec.vibrance, base.vibrance, -1, 1),
    saturation: clampNum(rec.saturation, base.saturation, -1, 1),
    black_point: clampNum(rec.black_point, base.black_point, 0, 0.45),
    white_point: clampNum(rec.white_point, base.white_point, 0.55, 1),
    gamma: clampNum(rec.gamma, base.gamma, 0.5, 2),
    curve: normalizeCurve(rec.curve),
    curve_red: normalizeCurve(rec.curve_red),
    curve_green: normalizeCurve(rec.curve_green),
    curve_blue: normalizeCurve(rec.curve_blue),
    hsl,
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

const VALID_EXPORT_COLOR_SPACES: readonly ExportColorSpace[] = ["srgb", "display_p3", "adobe_rgb"];
const VALID_EXPORT_FORMATS: readonly ExportFormat[] = ["jpg", "png", "tiff", "webp"];
const VALID_ART_FRAME_STYLES: readonly ArtFrameStyle[] = ["none", "gallery_white", "dark_minimal", "film_strip"];
const VALID_BEFORE_AFTER_LAYOUTS: readonly BeforeAfterLayout[] = ["split_vertical", "side_by_side"];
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

export function defaultArtFrameSettings(): ArtFrameSettings {
  return {
    enabled: false,
    style: "gallery_white",
    show_camera: true,
    show_lens: true,
    show_exif_params: true,
    show_date: false,
    custom_title: "",
    custom_subtitle: "",
    signature: "",
    border_scale: 1.0,
  };
}

function normalizeArtFrame(value: unknown): ArtFrameSettings {
  const base = defaultArtFrameSettings();
  const rec = record(value);
  if (!rec) return base;
  const style = typeof rec.style === "string"
    && (VALID_ART_FRAME_STYLES as readonly string[]).includes(rec.style)
    ? (rec.style as ArtFrameStyle)
    : base.style;
  return {
    enabled: rec.enabled === true,
    style,
    show_camera: rec.show_camera !== false,
    show_lens: rec.show_lens !== false,
    show_exif_params: rec.show_exif_params !== false,
    show_date: rec.show_date === true,
    custom_title: typeof rec.custom_title === "string" ? rec.custom_title.slice(0, 80) : base.custom_title,
    custom_subtitle: typeof rec.custom_subtitle === "string" ? rec.custom_subtitle.slice(0, 120) : base.custom_subtitle,
    signature: typeof rec.signature === "string" ? rec.signature.slice(0, 60) : base.signature,
    border_scale: typeof rec.border_scale === "number" && Number.isFinite(rec.border_scale)
      ? Math.max(0.6, Math.min(1.6, rec.border_scale))
      : base.border_scale,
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
  const rawLogo = typeof rec.logo_path === "string"
    ? rec.logo_path.trim().replace(/^"(.*)"$/, "$1").trim()
    : "";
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

function normalizePressures(raw: unknown, expectedLength: number): number[] | undefined {
  if (!Array.isArray(raw) || raw.length !== expectedLength) return undefined;
  const list = raw.map((v) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(0.05, Math.min(1, v)) : 1,
  );
  return list.some((v) => v < 0.995) ? list : undefined;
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
    const pressures = normalizePressures(rec.pressures, points.length);
    return [{
      mode: rec.mode === "burn" ? "burn" : "dodge",
      radius,
      feather,
      flow,
      range,
      points: points.map((p): SourcePoint => [p[0], p[1]]),
      ...(pressures ? { pressures } : {}),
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
      const pressures = normalizePressures(s.pressures, points.length);
      return [{
        mode: s.mode === "low_sample_paint" ? "low_sample_paint" : "mixer_smooth",
        radius,
        feather,
        flow,
        sample_point,
        points: points.map((p): SourcePoint => [p[0], p[1]]),
        ...(pressures ? { pressures } : {}),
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
      const pressures = normalizePressures(s.pressures, points.length);
      return [{
        mode,
        radius,
        feather,
        flow,
        source,
        points: points.map((p): SourcePoint => [p[0], p[1]]),
        ...(pressures ? { pressures } : {}),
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
    const pressures = normalizePressures(rec.pressures, points.length);
    return [{
      mode: rec.mode === "erase" ? "erase" : "paint",
      size,
      feather,
      flow,
      points: points.map((p): SourcePoint => [p[0], p[1]]),
      ...(pressures ? { pressures } : {}),
    }];
  }).slice(0, 64);
}

function normalizeRepairStrokes(value: unknown): RepairStroke[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item): RepairStroke[] => {
    const rec = record(item);
    if (!rec || (rec.kind !== "heal" && rec.kind !== "clone")) return [];
    if (!Array.isArray(rec.points) || rec.points.length < 1 || rec.points.length > 1024) return [];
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
    let source: SourcePoint | null = null;
    if (
      Array.isArray(rec.source) &&
      rec.source.length === 2 &&
      typeof rec.source[0] === "number" &&
      Number.isFinite(rec.source[0]) &&
      rec.source[0] >= 0 &&
      rec.source[0] <= 1 &&
      typeof rec.source[1] === "number" &&
      Number.isFinite(rec.source[1]) &&
      rec.source[1] >= 0 &&
      rec.source[1] <= 1
    ) {
      source = [rec.source[0], rec.source[1]];
    }
    if (rec.kind === "clone" && !source) return [];
    const size = typeof rec.size === "number" && Number.isFinite(rec.size)
      ? Math.max(0.002, Math.min(0.5, rec.size))
      : 0.08;
    const feather = typeof rec.feather === "number" && Number.isFinite(rec.feather)
      ? Math.max(0, Math.min(1, rec.feather))
      : 0.5;
    const flow = typeof rec.flow === "number" && Number.isFinite(rec.flow)
      ? Math.max(0.001, Math.min(1, rec.flow))
      : 0.7;
    const engine = rec.engine === "ai" || rec.engine === "cv" ? rec.engine : "auto";
    const pressures = normalizePressures(rec.pressures, points.length);
    return [{
      kind: rec.kind,
      source,
      engine,
      size,
      feather,
      flow,
      points: points.map((p): SourcePoint => [p[0], p[1]]),
      ...(pressures ? { pressures } : {}),
    }];
  }).slice(0, 64);
}

function normalizeFaceEdits(value: unknown): FaceEdit[] {
  if (!Array.isArray(value)) return [];
  const seen = new Set<number>();
  const result: FaceEdit[] = [];
  for (const item of value) {
    const rec = record(item);
    if (!rec || typeof rec.face_index !== "number" || !Number.isInteger(rec.face_index)) continue;
    if (rec.face_index < 0 || rec.face_index > 31 || seen.has(rec.face_index)) continue;
    seen.add(rec.face_index);
    result.push({
      face_index: rec.face_index,
      overrides: normalizeFaceRetouchOverrides(rec.overrides),
    });
    if (result.length >= 32) break;
  }
  return result;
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

export const DEFAULT_FACIAL_DETAIL_STRENGTHS = {
  flyaway_removal: 0.15,
  outer_flyaway_removal: 0.16,
  teeth_whitening: 0.16,
  catchlight: 0.12,
} as const;

export function neutralFacialDetails(): FacialDetailSettings {
  return {
    flyaway_removal: { enabled: false, strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.flyaway_removal },
    outer_flyaway_removal: { enabled: false, strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.outer_flyaway_removal },
    teeth_whitening: { enabled: false, strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.teeth_whitening },
    catchlight: { enabled: false, strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.catchlight },
    catchlight_style: "natural",
  };
}

const VALID_RELIGHT_PRESETS: readonly RelightPreset[] = [
  "none",
  "studio_left",
  "studio_right",
  "top_rim",
  "warm_sunset",
  "soft_fill",
  "direct_flash",
  "softbox_key",
  "octabox_beauty",
  "rim_contour",
  "ring_fill",
  "custom",
];
const VALID_LIGHT_MODIFIERS = [
  "softbox",
  "octabox",
  "direct_flash",
  "strip_rim",
  "ring_light",
  "point",
] as const;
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
    edge_extend: 0,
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
    edge_extend: clamp01(rec.edge_extend, base.edge_extend ?? 0),
    replace_mode,
    replace_color,
    gradient_edge_darken: clamp01(rec.gradient_edge_darken, base.gradient_edge_darken),
    decontaminate_edges: clamp01(rec.decontaminate_edges, base.decontaminate_edges),
    edge_match_strength: clamp01(rec.edge_match_strength, base.edge_match_strength),
  };
}

function normalizeVirtualLight(value: unknown, fallback: VirtualLightSource): VirtualLightSource {
  const rec = record(value);
  if (!rec) return { ...fallback };
  const clamp = (v: unknown, fb: number, min: number, max: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fb;
  const color_hex =
    typeof rec.color_hex === "string" && /^#[0-9A-Fa-f]{6}$/.test(rec.color_hex)
      ? rec.color_hex.toUpperCase()
      : null;
  const modifier =
    typeof rec.modifier === "string" && (VALID_LIGHT_MODIFIERS as readonly string[]).includes(rec.modifier)
      ? (rec.modifier as NonNullable<VirtualLightSource["modifier"]>)
      : fallback.modifier ?? "softbox";
  return {
    enabled: typeof rec.enabled === "boolean" ? rec.enabled : fallback.enabled,
    modifier,
    x: Math.round(clamp(rec.x, fallback.x, -0.25, 1.25) * 1000) / 1000,
    y: Math.round(clamp(rec.y, fallback.y, -0.25, 1.25) * 1000) / 1000,
    z: Math.round(clamp(rec.z, fallback.z, 0.05, 1.5) * 1000) / 1000,
    intensity: clamp(rec.intensity, fallback.intensity, 0, 100),
    cone_angle: clamp(rec.cone_angle, fallback.cone_angle, 15, 120),
    falloff: clamp(rec.falloff, fallback.falloff, 0, 100),
    softness: clamp(rec.softness, fallback.softness ?? 55, 0, 100),
    specular: clamp(rec.specular, fallback.specular ?? 28, 0, 100),
    warmth: clamp(rec.warmth, fallback.warmth, -100, 100),
    tint: clamp(rec.tint, fallback.tint, -100, 100),
    color_hex,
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
  const normalized: RelightSettings = {
    preset,
    strength: clampPct(rec.strength, base.strength, 0, 100),
    warmth: clampPct(rec.warmth, base.warmth, -100, 100),
    shadow_lift: clampPct(rec.shadow_lift, base.shadow_lift, 0, 100),
    preserve_background: clampPct(rec.preserve_background, base.preserve_background, 0, 100),
  };
  if (typeof rec.ambient_dim === "number" && Number.isFinite(rec.ambient_dim)) {
    normalized.ambient_dim = clampPct(rec.ambient_dim, 0, 0, 100);
  }
  if (typeof rec.shadow_contrast === "number" && Number.isFinite(rec.shadow_contrast)) {
    normalized.shadow_contrast = clampPct(rec.shadow_contrast, 35, 0, 100);
  }
  const defaults = presetVirtualLights(preset);
  if (preset !== "none" && (preset === "custom" || rec.key_light != null || rec.rim_light != null)) {
    normalized.key_light = normalizeVirtualLight(rec.key_light, defaults.key);
    normalized.rim_light = normalizeVirtualLight(rec.rim_light, defaults.rim);
  }
  return normalized;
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

export function neutralEdits(): EditSettings {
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

export function createNeutralRecipe(recipe: WorkbenchRecipe): WorkbenchRecipe {
  return normalizeRecipe({
    ...recipe,
    preset: "natural_portrait",
    strength_overrides: normalizeRetouchStrengths({
      preserve_texture: 0.92,
      allow_liquify: false,
      allow_face_reshape: false,
      allow_body_reshape: false,
      auto_subject_adaptation: false,
    }),
    adjustments: neutralEdits(),
    face_edits: [],
    color_match: null,
  });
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
    webp_lossless: preset.webp_lossless ?? false,
    export_max_edge: preset.export_max_edge ?? null,
    create_psd: preset.create_psd,
    create_proof: preset.create_proof,
    color_match: null,
    watermark: preset.watermark ? structuredClone(preset.watermark) : defaultWatermarkSettings(),
    filename_template: preset.filename_template ? structuredClone(preset.filename_template) : defaultFilenameTemplate(),
    art_frame: preset.art_frame ? structuredClone(preset.art_frame) : defaultArtFrameSettings(),
    export_before_after: preset.export_before_after ?? false,
    before_after_layout: preset.before_after_layout ?? "split_vertical",
  });
}

function normalizeDetail(value: unknown): EditSettings["detail"] {
  const rec = record(value);
  const clamp = (v: unknown, fallback: number, min: number, max: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  return {
    clarity: clamp(rec?.clarity, 0, -1, 1),
    sharpening: clamp(rec?.sharpening, 0, 0, 1),
    noise_reduction: clamp(rec?.noise_reduction, 0, 0, 1),
    grain: clamp(rec?.grain, 0, 0, 1),
  };
}

function normalizeFacialDetailModule(
  value: unknown,
  fallback: { enabled: boolean; strength: number },
): { enabled: boolean; strength: number } {
  const rec = record(value);
  if (!rec) return { ...fallback };
  const strength =
    typeof rec.strength === "number" && Number.isFinite(rec.strength)
      ? Math.max(0, Math.min(1, rec.strength))
      : fallback.strength;
  return {
    enabled: rec.enabled === true,
    strength,
  };
}

function normalizeFacialDetails(value: unknown): FacialDetailSettings {
  const base = neutralFacialDetails();
  const rec = record(value);
  if (!rec) return base;
  return {
    flyaway_removal: normalizeFacialDetailModule(rec.flyaway_removal, base.flyaway_removal),
    outer_flyaway_removal: normalizeFacialDetailModule(rec.outer_flyaway_removal, base.outer_flyaway_removal),
    teeth_whitening: normalizeFacialDetailModule(rec.teeth_whitening, base.teeth_whitening),
    catchlight: normalizeFacialDetailModule(rec.catchlight, base.catchlight),
    catchlight_style: (VALID_CATCHLIGHT_STYLES as readonly string[]).includes(
      String(rec.catchlight_style ?? ""),
    )
      ? (rec.catchlight_style as CatchlightStyle)
      : base.catchlight_style,
  };
}

const HEX64_RE = /^[0-9a-f]{64}$/;

function normalizeLut(value: unknown): EditSettings["lut"] {
  const rec = record(value);
  if (!rec || typeof rec.asset_id !== "string" || !HEX64_RE.test(rec.asset_id)) return null;
  return {
    asset_id: rec.asset_id,
    strength: clampNum(rec.strength, 1, 0, 1),
  };
}

function normalizeAutoColorMix(value: unknown): EditSettings["ai_color"] {
  const rec = record(value);
  if (!rec) return null;
  return {
    strength: clampNum(rec.strength, 0, 0, 100),
    exposure: clampNum(rec.exposure, 0, -4, 4),
    contrast: clampNum(rec.contrast, 0, -1, 1),
    highlights: clampNum(rec.highlights, 0, -1, 1),
    shadows: clampNum(rec.shadows, 0, -1, 1),
    whites: clampNum(rec.whites, 0, -1, 1),
    blacks: clampNum(rec.blacks, 0, -1, 1),
    temperature: clampNum(rec.temperature, 0, -1, 1),
    tint: clampNum(rec.tint, 0, -1, 1),
  };
}

export function effectiveColorMatchStrength(match: ColorMatchSettings | null | undefined): number {
  if (!match?.reference_path.trim()) return 0;
  return Math.max(match.tone_strength ?? match.strength, match.color_strength ?? match.strength);
}

export function setColorMatchStrengths(
  match: ColorMatchSettings,
  { tone, color, split }: { tone: number; color: number; split: boolean },
): ColorMatchSettings {
  // Keep a linked value for older readers. Equal axes must round-trip exactly.
  const average = (tone + color) / 2;
  const strength = tone === color || average < 0.005 ? average : Math.round((average + Number.EPSILON) * 100) / 100;
  if (split) return { ...match, strength, tone_strength: tone, color_strength: color };
  const linked = { ...match, strength };
  delete linked.tone_strength;
  delete linked.color_strength;
  return linked;
}

export function normalizeRecipe(recipe: WorkbenchRecipe): WorkbenchRecipe {
  const rawAdj = (record(recipe.adjustments) ? recipe.adjustments : neutralEdits()) as Partial<EditSettings>;
  const exportFormat: ExportFormat = (VALID_EXPORT_FORMATS as readonly string[]).includes(
    String(recipe.export_format ?? ""),
  )
    ? recipe.export_format
    : "jpg";
  const normalizedAiSkin =
    typeof rawAdj.ai_skin === "number" && Number.isFinite(rawAdj.ai_skin)
      ? Math.max(0, Math.min(100, rawAdj.ai_skin))
      : undefined;
  const normalizedAiColor =
    rawAdj.ai_color != null ? normalizeAutoColorMix(rawAdj.ai_color) : undefined;
  const normalizedCleanupId =
    typeof rawAdj.cleanup_id === "string" && HEX64_RE.test(rawAdj.cleanup_id)
      ? rawAdj.cleanup_id
      : undefined;
  const normalizedExportQuality =
    typeof recipe.export_quality === "number" && Number.isFinite(recipe.export_quality)
      ? Math.round(Math.max(1, Math.min(100, recipe.export_quality)))
      : 95;
  const normalizedExportMaxEdge =
    recipe.export_max_edge === null
      ? null
      : typeof recipe.export_max_edge === "number" && Number.isFinite(recipe.export_max_edge)
        ? Math.round(Math.max(160, Math.min(12000, recipe.export_max_edge)))
        : null;
  const normalizedTiffCompression: WorkbenchRecipe["tiff_compression"] =
    recipe.tiff_compression === "lzw" || recipe.tiff_compression === "deflate"
      ? recipe.tiff_compression
      : "none";
  return {
    ...recipe,
    strength_overrides: normalizeRetouchStrengths(recipe.strength_overrides),
    face_edits: normalizeFaceEdits(recipe.face_edits),
    adjustments: {
      color: normalizeColor(rawAdj.color),
      color_grading: normalizeColorGrading(rawAdj.color_grading),
      camera_calibration: normalizeCameraCalibration(rawAdj.camera_calibration),
      defringe: normalizeDefringe(rawAdj.defringe),
      subject: normalizeColor(rawAdj.subject),
      background: normalizeColor(rawAdj.background),
      backdrop: normalizeBackdrop(rawAdj.backdrop),
      background_blur: clampNum(rawAdj.background_blur, 0, 0, 1),
      background_blur_mode:
        rawAdj.background_blur_mode === "gaussian_2d" ? "gaussian_2d" : "depth_3d",
      depth_focal_plane: clampNum(rawAdj.depth_focal_plane, 0.78, 0, 1),
      depth_auto_focus:
        typeof rawAdj.depth_auto_focus === "boolean"
          ? rawAdj.depth_auto_focus
          : true,
      depth_aperture: clampNum(rawAdj.depth_aperture, 0.65, 0, 1),
      clothing: normalizeColor(rawAdj.clothing),
      lut: normalizeLut(rawAdj.lut),
      detail: normalizeDetail(rawAdj.detail),
      relight: normalizeRelight(rawAdj.relight),
      restore: normalizeRestore(rawAdj.restore),
      dehaze: clampNum(rawAdj.dehaze, 0, -100, 100),
      vignette_amount: clampNum(rawAdj.vignette_amount, 0, -100, 100),
      vignette_midpoint: clampNum(rawAdj.vignette_midpoint, 50, 0, 100),
      vignette_feather: clampNum(rawAdj.vignette_feather, 50, 0, 100),
      facial_details: normalizeFacialDetails(rawAdj.facial_details),
      framing: normalizeFraming(rawAdj.framing),
      local_adjustments: normalizeLocalLayers(rawAdj.local_adjustments),
      ...(normalizedAiSkin !== undefined ? { ai_skin: normalizedAiSkin } : {}),
      ...(normalizedAiColor ? { ai_color: normalizedAiColor } : {}),
      ...(normalizedCleanupId !== undefined ? { cleanup_id: normalizedCleanupId } : {}),
      repairs: normalizeRepairStrokes(rawAdj.repairs),
      mask_corrections: {
        skin: normalizeFreezeStrokes(rawAdj.mask_corrections?.skin),
        hairline: normalizeFreezeStrokes(rawAdj.mask_corrections?.hairline),
        protect: normalizeFreezeStrokes(rawAdj.mask_corrections?.protect),
      },
      dodge_burn_strokes: normalizeDodgeBurnStrokes(rawAdj.dodge_burn_strokes),
      frequency_separation: normalizeFrequencySeparation(rawAdj.frequency_separation),
      liquify_strokes: normalizeManualLiquifyStrokes(rawAdj.liquify_strokes),
      liquify_freeze_strokes: normalizeFreezeStrokes(rawAdj.liquify_freeze_strokes),
    },
    export_format: exportFormat,
    export_bit_depth:
      exportFormat === "jpg" || exportFormat === "webp"
        ? 8
        : recipe.export_bit_depth === 16
          ? 16
          : 8,
    export_color_space: (VALID_EXPORT_COLOR_SPACES as readonly string[]).includes(
      String(recipe.export_color_space ?? ""),
    )
      ? recipe.export_color_space
      : "srgb",
    preserve_exif: recipe.preserve_exif ?? true,
    tiff_compression: normalizedTiffCompression,
    export_quality: normalizedExportQuality,
    export_max_edge: normalizedExportMaxEdge,
    webp_lossless: recipe.webp_lossless === true,
    color_match: (() => {
      const cm = record(recipe.color_match);
      if (!cm || typeof cm.reference_path !== "string") return null;
      const refPath = cm.reference_path.trim().replace(/^"(.*)"$/, "$1").trim();
      if (!refPath || isNetworkOrDevicePath(refPath)) return null;
      const area = cm.match_area;
      // Never expand an unsupported local scope to a whole-photo transfer.
      if (area != null && area !== "all" && area !== "subject" && area !== "background") return null;
      return {
        reference_path: refPath,
        strength: clampNum(cm.strength, 0.75, 0, 1),
        ...(Number.isFinite(cm.tone_strength) ? { tone_strength: clampNum(cm.tone_strength, 0, 0, 1) } : {}),
        ...(Number.isFinite(cm.color_strength) ? { color_strength: clampNum(cm.color_strength, 0, 0, 1) } : {}),
        histogram_match: cm.histogram_match === true,
        protect_skin: cm.protect_skin !== false,
        ...(area === "subject" || area === "background"
          ? { region_match: true, match_area: area }
          : typeof cm.region_match === "boolean" ? { region_match: cm.region_match } : {}),
        method:
          cm.method === "lut_3d" || cm.method === "neural_lut"
            ? cm.method
            : "reinhard",
      };
    })(),
    watermark: normalizeWatermark(recipe.watermark),
    filename_template: normalizeFilenameTemplate(recipe.filename_template),
    art_frame: normalizeArtFrame(recipe.art_frame),
    export_before_after: recipe.export_before_after === true,
    before_after_layout: (VALID_BEFORE_AFTER_LAYOUTS as readonly string[]).includes(
      String(recipe.before_after_layout ?? ""),
    )
      ? recipe.before_after_layout
      : "split_vertical",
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
  const text = rawPath.trim().replace(/^"(.*)"$/, "$1").trim();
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
  const base = label(value, tr("recipes.untitledPreset"));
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
  if (!root) throw new Error(tr("recipes.chooseAPortraitCraftRecipeOr"));
  const bundled = root.kind === "portrait-craft.preset-library";
  if (root.version !== 1 || (bundled && !Array.isArray(root.presets)) ||
    (!bundled && typeof root.preset !== "string")) {
    throw new Error(tr("recipes.unsupportedVersion"));
  }
  const entries = bundled ? root.presets as unknown[] : [root];
  if (entries.length < 1 || entries.length > 64) {
    throw new Error(tr("recipes.aPresetLibraryMustContainBetween"));
  }
  return entries.map((value, index) => {
    const entry = record(value);
    const recipe = bundled ? entry?.recipe : entry;
    const recipeObj = record(recipe);
    if (!entry || !recipeObj) throw new Error(tr("recipes.presetHasNoValidRecipe", { value: index + 1 }));
    const colorMatch = record(recipeObj.color_match);
    if (colorMatch && typeof colorMatch.reference_path === "string" &&
      isNetworkOrDevicePath(colorMatch.reference_path)) {
      throw new Error(tr("recipes.presetReferencesAnUnsupportedNetworkOr", { value: index + 1 }));
    }
    return {
      name: label(entry.name, tr("recipes.importedPreset", { value: index + 1 })),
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
    const timeout = globalThis.setTimeout(() => reject(new Error(tr("recipes.thumbnailDecodingTimedOut"))), 2500);
    candidate.onload = () => {
      globalThis.clearTimeout(timeout);
      resolve(candidate);
    };
    candidate.onerror = () => {
      globalThis.clearTimeout(timeout);
      reject(new Error(tr("recipes.couldNotDecodeThePreviewThumbnail")));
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

const SHARE_CODE_PREFIX = "PC1-";
const MAX_SHARE_CODE_LENGTH = 65_536;

function utf8ToBase64Url(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function base64UrlToUtf8(encoded: string): string {
  let base64 = encoded.replace(/-/g, "+").replace(/_/g, "/");
  while (base64.length % 4 !== 0) base64 += "=";
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new TextDecoder().decode(bytes);
}

/** Encode a preset entry into a compact `PC1-...` share code compatible with the Portrait Craft website. */
export function encodePresetShareCode(entry: {
  name: string;
  category?: string;
  description?: string;
  recipe: WorkbenchRecipe;
}): string {
  const portableAdjustments = entry.recipe.adjustments
    ? {
        ...withoutManualEdits(entry.recipe.adjustments),
        local_adjustments: [],
      }
    : undefined;
  const payload: Record<string, unknown> = {
    v: 1,
    n: label(entry.name, "Shared Preset", 48),
    c: label(entry.category, presetDefaults.retouch, 24),
    d: String(entry.description ?? "").trim().slice(0, 140),
    p: entry.recipe.preset || "commercial_portrait",
    s: entry.recipe.strength_overrides ?? {},
  };
  if (portableAdjustments) {
    payload.a = portableAdjustments;
  }
  return `${SHARE_CODE_PREFIX}${utf8ToBase64Url(JSON.stringify(payload))}`;
}

/** Decode a `PC1-...` share code or website share URL (`?preset=PC1-...`) into an ImportedRecipe. */
export function parsePresetShareCode(input: string): ImportedRecipe {
  const trimmed = String(input || "").trim();
  if (!trimmed) throw new Error(tr("recipes.enterAPc1CodeOrAn"));
  if (trimmed.length > MAX_SHARE_CODE_LENGTH) {
    throw new Error(tr("recipes.codeTooLongCheckForExtra"));
  }

  let token = "";
  if (/^https?:\/\//i.test(trimmed)) {
    try {
      const parsedUrl = new URL(trimmed);
      const fromQuery = parsedUrl.searchParams.get("preset")?.trim() ?? "";
      if (fromQuery.startsWith(SHARE_CODE_PREFIX)) token = fromQuery;
    } catch {
      // Fall through to regex extraction below
    }
  }
  if (!token) {
    const match = trimmed.match(/PC1-[A-Za-z0-9_-]{12,}/);
    if (match) token = match[0];
  }
  if (!token) {
    throw new Error(tr("recipes.noValidPc1CodeFound"));
  }

  let decoded: unknown;
  try {
    decoded = JSON.parse(base64UrlToUtf8(token.slice(SHARE_CODE_PREFIX.length)));
  } catch {
    throw new Error(tr("recipes.codeDamagedOrUnreadableCheckThat"));
  }

  const root = record(decoded);
  if (!root || root.v !== 1 || typeof root.p !== "string" || !root.p.trim()) {
    throw new Error(tr("recipes.unsupportedCodeVersionOrMissingBase"));
  }

  const recipeObj: Record<string, unknown> = {
    version: 1,
    preset: root.p.trim(),
    strength_overrides: record(root.s) ?? {},
  };
  const adjustments = record(root.a);
  if (adjustments) {
    recipeObj.adjustments = adjustments;
  }
  const colorMatch = record(recipeObj.color_match);
  if (colorMatch && typeof colorMatch.reference_path === "string" &&
    isNetworkOrDevicePath(colorMatch.reference_path)) {
    throw new Error(tr("recipes.thisCodeIncludesAnUnsupportedNetwork"));
  }

  return {
    name: label(root.n, presetDefaults.shared, 48),
    category: label(root.c, presetDefaults.community, 40),
    favorite: false,
    recipe: recipeObj,
  };
}


import { tr } from "../i18n";
import type {
  CameraCalibrationSettings,
  ColorAdjustments,
  ColorGradingSettings,
  ColorWheelSettings,
  DetailAdjustments,
  Hue,
  HueBand,
  PresetScope,
  PresetV2CreatePayload,
  ToneCurve,
  WorkbenchRecipe,
} from "../types/api";
import { kelvinToRelativeTemp } from "./kelvinScale";
import { defaultCameraCalibration, defaultColorGrading, normalizeRecipe } from "./recipes";

export interface ParsedXmpPreset {
  name: string;
  category: string;
  recipe: WorkbenchRecipe;
  mappedFields: string[];
}

export interface ParsedXmpPresetV2 {
  payload: PresetV2CreatePayload;
  mappedFields: string[];
}

const HSL_COLOR_MAP: ReadonlyArray<{ xmp: string; hue: Hue }> = [
  { xmp: "Red", hue: "red" },
  { xmp: "Orange", hue: "orange" },
  { xmp: "Yellow", hue: "yellow" },
  { xmp: "Green", hue: "green" },
  { xmp: "Aqua", hue: "aqua" },
  { xmp: "Blue", hue: "blue" },
  { xmp: "Purple", hue: "purple" },
  { xmp: "Magenta", hue: "magenta" },
];

const CURVE_SAMPLE_XS: readonly [number, number, number, number, number] = [
  0,
  63.75,
  127.5,
  191.25,
  255,
];

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

function decodeXmlEntities(text: string): string {
  const toCodePoint = (cp: number): string =>
    Number.isInteger(cp) && cp >= 0 && cp <= 0x10ffff && (cp < 0xd800 || cp > 0xdfff)
      ? String.fromCodePoint(cp)
      : "";
  return text
    .replace(/&#x([0-9a-fA-F]+);/g, (_m, hex: string) => toCodePoint(Number.parseInt(hex, 16)))
    .replace(/&#([0-9]+);/g, (_m, dec: string) => toCodePoint(Number.parseInt(dec, 10)))
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, "&");
}

function stripNestedCrsBlocks(xmlText: string): string {
  return xmlText
    .replace(/<crs:Look\b[\s\S]*?<\/crs:Look>/gi, "")
    .replace(/<crs:Look\b[^>]*\/>/gi, "")
    .replace(/<crs:MaskGroupBasedCorrections\b[\s\S]*?<\/crs:MaskGroupBasedCorrections>/gi, "")
    .replace(/<crs:RetouchAreas\b[\s\S]*?<\/crs:RetouchAreas>/gi, "")
    .replace(/<crs:CircularGradientBasedCorrections\b[\s\S]*?<\/crs:CircularGradientBasedCorrections>/gi, "")
    .replace(/<crs:GradientBasedCorrections\b[\s\S]*?<\/crs:GradientBasedCorrections>/gi, "")
    .replace(/<crs:PaintBasedCorrections\b[\s\S]*?<\/crs:PaintBasedCorrections>/gi, "");
}

/**
 * Extract all `crs:*` scalar fields from both XML attribute syntax (`crs:Exposure2012="+0.5"`)
 * and child element syntax (`<crs:Exposure2012>+0.5</crs:Exposure2012>`).
 */
function extractCrsScalars(xmlText: string): Record<string, string> {
  const fields: Record<string, string> = {};

  // 1) Attribute syntax: crs:Key="value" or crs:Key='value'
  const attrRegex = /\bcrs:([A-Za-z0-9_]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let match: RegExpExecArray | null;
  while ((match = attrRegex.exec(xmlText)) !== null) {
    const key = match[1];
    const value = decodeXmlEntities((match[2] ?? match[3] ?? "").trim());
    if (value !== "") {
      fields[key] = value;
    }
  }

  // 2) Element syntax: <crs:Key>value</crs:Key> (ignoring nested rdf containers)
  const elemRegex = /<crs:([A-Za-z0-9_]+)(?:\s[^>]*)?>([^<]+)<\/crs:\1>/g;
  while ((match = elemRegex.exec(xmlText)) !== null) {
    const key = match[1];
    const value = decodeXmlEntities(match[2].trim());
    if (value !== "" && !(key in fields)) {
      fields[key] = value;
    }
  }

  return fields;
}

function extractLocalizedContainerValue(xmlText: string, tagName: string): string | null {
  const blockRegex = new RegExp(`<crs:${tagName}\\b[^>]*>([\\s\\S]*?)<\\/crs:${tagName}>`, "i");
  const block = blockRegex.exec(xmlText);
  if (!block) return null;
  const liMatch = /<rdf:li\b[^>]*>([^<]+)<\/rdf:li>/i.exec(block[1]);
  if (!liMatch) return null;
  const cleaned = decodeXmlEntities(liMatch[1].trim());
  return cleaned || null;
}

function extractCurvePoints(xmlText: string, tagName: string): Array<[number, number]> | null {
  const blockRegex = new RegExp(`<crs:${tagName}\\b[^>]*>([\\s\\S]*?)<\\/crs:${tagName}>`, "i");
  const block = blockRegex.exec(xmlText);
  if (!block) return null;
  const points: Array<[number, number]> = [];
  const liRegex = /<rdf:li\b[^>]*>\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*<\/rdf:li>/gi;
  let match: RegExpExecArray | null;
  while ((match = liRegex.exec(block[1])) !== null) {
    const x = Number(match[1]);
    const y = Number(match[2]);
    if (Number.isFinite(x) && Number.isFinite(y)) {
      points.push([clamp(x, 0, 255), clamp(y, 0, 255)]);
    }
  }
  if (points.length < 2) return null;
  points.sort((a, b) => a[0] - b[0]);
  return points;
}

function resampleCurveToFivePoints(points: Array<[number, number]>): ToneCurve {
  const sampleAt = (targetX: number): number => {
    if (targetX <= points[0][0]) return points[0][1] / 255;
    const last = points[points.length - 1];
    if (targetX >= last[0]) return last[1] / 255;
    for (let i = 0; i < points.length - 1; i += 1) {
      const [x0, y0] = points[i];
      const [x1, y1] = points[i + 1];
      if (targetX >= x0 && targetX <= x1) {
        const span = x1 - x0;
        const t = span > 1e-6 ? (targetX - x0) / span : 0;
        return clamp((y0 + (y1 - y0) * t) / 255, 0, 1);
      }
    }
    return targetX / 255;
  };
  return [
    round4(sampleAt(CURVE_SAMPLE_XS[0])),
    round4(sampleAt(CURVE_SAMPLE_XS[1])),
    round4(sampleAt(CURVE_SAMPLE_XS[2])),
    round4(sampleAt(CURVE_SAMPLE_XS[3])),
    round4(sampleAt(CURVE_SAMPLE_XS[4])),
  ];
}

function readNum(scalars: Record<string, string>, key: string): number | null {
  const raw = scalars[key];
  if (raw === undefined) return null;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : null;
}

export function isLikelyXmpPreset(text: string, filename = ""): boolean {
  if (filename.trim().toLowerCase().endsWith(".xmp")) return true;
  const head = text.trimStart().slice(0, 1024);
  return head.includes("<x:xmpmeta") || head.includes("http://ns.adobe.com/camera-raw-settings");
}

function cleanFallbackName(filename?: string): string {
  if (!filename) return tr("xmpPresetImporter.lightroomPreset");
  const base = filename.split(/[\\/]/).pop() || filename;
  return base.replace(/\.xmp$/i, "").trim() || tr("xmpPresetImporter.lightroomPreset");
}

/**
 * Parse an Adobe Lightroom / Camera Raw `.xmp` preset into a Portrait Craft `WorkbenchRecipe`.
 * Keeps the user's current portrait retouch baseline while mapping all color/tone/curve/HSL/grading fields.
 */
export function parseXmpPresetToRecipe(
  xmlText: string,
  baseRecipe: WorkbenchRecipe,
  fallbackFilename?: string,
): ParsedXmpPreset {
  if (!xmlText || !xmlText.trim()) {
    throw new Error(tr("xmpPresetImporter.theXmpPresetFileIsEmpty"));
  }

  const topLevelXml = stripNestedCrsBlocks(xmlText);
  const scalars = extractCrsScalars(topLevelXml);
  const curveLuma = extractCurvePoints(topLevelXml, "ToneCurvePV2012");
  const curveRed = extractCurvePoints(topLevelXml, "ToneCurvePV2012Red");
  const curveGreen = extractCurvePoints(topLevelXml, "ToneCurvePV2012Green");
  const curveBlue = extractCurvePoints(topLevelXml, "ToneCurvePV2012Blue");

  const mappedFields: string[] = [];
  const color: ColorAdjustments = {
    ...baseRecipe.adjustments.color,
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
    curve: [0, 0.25, 0.5, 0.75, 1],
    curve_red: [0, 0.25, 0.5, 0.75, 1],
    curve_green: [0, 0.25, 0.5, 0.75, 1],
    curve_blue: [0, 0.25, 0.5, 0.75, 1],
    hsl: {},
  };

  // 1) Basic tone
  const exp = readNum(scalars, "Exposure2012") ?? readNum(scalars, "Exposure");
  if (exp !== null) {
    color.exposure = round4(clamp(exp, -4, 4));
    mappedFields.push("exposure");
  }
  const contrast = readNum(scalars, "Contrast2012") ?? readNum(scalars, "Contrast");
  if (contrast !== null) {
    color.contrast = round4(clamp(contrast / 100, -1, 1));
    mappedFields.push("contrast");
  }
  const highlights = readNum(scalars, "Highlights2012");
  if (highlights !== null) {
    color.highlights = round4(clamp(highlights / 100, -1, 1));
    mappedFields.push("highlights");
  }
  const shadows = readNum(scalars, "Shadows2012");
  if (shadows !== null) {
    color.shadows = round4(clamp(shadows / 100, -1, 1));
    mappedFields.push("shadows");
  }
  const whites = readNum(scalars, "Whites2012");
  if (whites !== null) {
    color.whites = round4(clamp(whites / 100, -1, 1));
    mappedFields.push("whites");
  }
  const blacks = readNum(scalars, "Blacks2012");
  if (blacks !== null) {
    color.blacks = round4(clamp(blacks / 100, -1, 1));
    mappedFields.push("blacks");
  }

  // 2) White balance & saturation
  const incTemp = readNum(scalars, "IncrementalTemperature");
  const absTemp = readNum(scalars, "Temperature");
  if (incTemp !== null) {
    color.temperature = round4(clamp(incTemp / 100, -1, 1));
    mappedFields.push("temperature");
  } else if (absTemp !== null) {
    color.temperature = absTemp >= 1500 ? kelvinToRelativeTemp(absTemp) : round4(clamp(absTemp / 100, -1, 1));
    mappedFields.push("temperature");
  }

  const incTint = readNum(scalars, "IncrementalTint");
  const absTint = readNum(scalars, "Tint");
  if (incTint !== null) {
    color.tint = round4(clamp(incTint / 100, -1, 1));
    mappedFields.push("tint");
  } else if (absTint !== null) {
    color.tint = round4(clamp(absTint / 100, -1, 1));
    mappedFields.push("tint");
  }

  const vibrance = readNum(scalars, "Vibrance");
  if (vibrance !== null) {
    color.vibrance = round4(clamp(vibrance / 100, -1, 1));
    mappedFields.push("vibrance");
  }
  const saturation = readNum(scalars, "Saturation");
  if (saturation !== null) {
    color.saturation = round4(clamp(saturation / 100, -1, 1));
    mappedFields.push("saturation");
  }

  // 3) Tone curve & RGB curves + optional parametric curve offsets
  if (curveLuma) {
    color.curve = resampleCurveToFivePoints(curveLuma);
    mappedFields.push("curve");
  }
  const pShadows = readNum(scalars, "ParametricShadows") ?? 0;
  const pDarks = readNum(scalars, "ParametricDarks") ?? 0;
  const pLights = readNum(scalars, "ParametricLights") ?? 0;
  const pHighlights = readNum(scalars, "ParametricHighlights") ?? 0;
  if (pShadows || pDarks || pLights || pHighlights) {
    color.curve = [
      round4(clamp(color.curve[0] + (pShadows / 100) * 0.08, 0, 1)),
      round4(clamp(color.curve[1] + (pDarks / 100) * 0.14 + (pShadows / 100) * 0.05, 0, 1)),
      color.curve[2],
      round4(clamp(color.curve[3] + (pLights / 100) * 0.14 + (pHighlights / 100) * 0.05, 0, 1)),
      round4(clamp(color.curve[4] + (pHighlights / 100) * 0.08, 0, 1)),
    ];
    mappedFields.push("parametric_curve");
  }
  if (curveRed) {
    color.curve_red = resampleCurveToFivePoints(curveRed);
    mappedFields.push("curve_red");
  }
  if (curveGreen) {
    color.curve_green = resampleCurveToFivePoints(curveGreen);
    mappedFields.push("curve_green");
  }
  if (curveBlue) {
    color.curve_blue = resampleCurveToFivePoints(curveBlue);
    mappedFields.push("curve_blue");
  }

  // 4) 8-band HSL
  const hsl: Partial<Record<Hue, HueBand>> = {};
  for (const { xmp, hue } of HSL_COLOR_MAP) {
    const hVal = readNum(scalars, `HueAdjustment${xmp}`);
    const sVal = readNum(scalars, `SaturationAdjustment${xmp}`);
    const lVal = readNum(scalars, `LuminanceAdjustment${xmp}`);
    if ((hVal && hVal !== 0) || (sVal && sVal !== 0) || (lVal && lVal !== 0)) {
      hsl[hue] = {
        hue: round4(clamp((hVal ?? 0) * 0.45, -45, 45)),
        saturation: round4(clamp((sVal ?? 0) / 100, -1, 1)),
        lightness: round4(clamp((lVal ?? 0) / 100, -1, 1)),
        saturation_limit: 1,
      };
      mappedFields.push(`hsl.${hue}`);
    }
  }
  color.hsl = hsl;

  // 5) Color Grading 3-way wheels (with legacy SplitToning fallback)
  const grading: ColorGradingSettings = defaultColorGrading();
  const readWheel = (prefix: string, fallbackPrefix?: string): ColorWheelSettings | null => {
    const hVal = readNum(scalars, `${prefix}Hue`) ?? (fallbackPrefix ? readNum(scalars, `${fallbackPrefix}Hue`) : null);
    const sVal = readNum(scalars, `${prefix}Sat`) ?? (fallbackPrefix ? readNum(scalars, `${fallbackPrefix}Saturation`) : null);
    const lVal = readNum(scalars, `${prefix}Lum`);
    if (hVal === null && sVal === null && lVal === null) return null;
    return {
      hue: round4(clamp(hVal ?? 0, 0, 360)),
      saturation: round4(clamp(sVal ?? 0, 0, 100)),
      luminance: round4(clamp(lVal ?? 0, -100, 100)),
    };
  };
  const cgShadow = readWheel("ColorGradeShadow", "SplitToningShadow");
  const cgMid = readWheel("ColorGradeMidtone");
  const cgHigh = readWheel("ColorGradeHighlight", "SplitToningHighlight");
  if (cgShadow) {
    grading.shadows = cgShadow;
    mappedFields.push("color_grading.shadows");
  }
  if (cgMid) {
    grading.midtones = cgMid;
    mappedFields.push("color_grading.midtones");
  }
  if (cgHigh) {
    grading.highlights = cgHigh;
    mappedFields.push("color_grading.highlights");
  }
  const cgBlend = readNum(scalars, "ColorGradeBlending");
  if (cgBlend !== null) {
    grading.blending = round4(clamp(cgBlend, 0, 100));
  }
  const cgBalance = readNum(scalars, "SplitToningBalance");
  if (cgBalance !== null) {
    grading.balance = round4(clamp(cgBalance, -100, 100));
  }

  // 6) Detail, Dehaze, Vignette & Camera Calibration
  const detail: DetailAdjustments = {
    clarity: 0,
    sharpening: 0,
    noise_reduction: 0,
    grain: 0,
  };
  const clarity = readNum(scalars, "Clarity2012");
  const texture = readNum(scalars, "Texture");
  if (clarity !== null || texture !== null) {
    detail.clarity = round4(clamp(((clarity ?? 0) + 0.5 * (texture ?? 0)) / 100, -1, 1));
    mappedFields.push("detail.clarity");
  }
  const sharpness = readNum(scalars, "Sharpness");
  if (sharpness !== null) {
    detail.sharpening = round4(clamp((sharpness - 25) / 100, 0, 1));
    mappedFields.push("detail.sharpening");
  }
  const nr = readNum(scalars, "LuminanceSmoothing");
  if (nr !== null) {
    detail.noise_reduction = round4(clamp(nr / 100, 0, 1));
    mappedFields.push("detail.noise_reduction");
  }
  const grain = readNum(scalars, "GrainAmount");
  if (grain !== null) {
    detail.grain = round4(clamp(grain / 100, 0, 1));
    mappedFields.push("detail.grain");
  }

  const dehazeRaw = readNum(scalars, "Dehaze");
  const dehaze = dehazeRaw !== null ? round4(clamp(dehazeRaw, -100, 100)) : 0;
  if (dehazeRaw !== null) mappedFields.push("dehaze");

  const vigAmtRaw = readNum(scalars, "PostCropVignetteAmount");
  const vigMidRaw = readNum(scalars, "PostCropVignetteMidpoint");
  const vigFeaRaw = readNum(scalars, "PostCropVignetteFeather");
  const vignette_amount = vigAmtRaw !== null ? round4(clamp(vigAmtRaw, -100, 100)) : 0;
  const vignette_midpoint = vigMidRaw !== null ? round4(clamp(vigMidRaw, 0, 100)) : 50;
  const vignette_feather = vigFeaRaw !== null ? round4(clamp(vigFeaRaw, 0, 100)) : 50;
  if (vigAmtRaw !== null) mappedFields.push("vignette");

  const calibration: CameraCalibrationSettings = defaultCameraCalibration();
  const calPairs: ReadonlyArray<[string, keyof CameraCalibrationSettings]> = [
    ["ShadowTint", "shadow_tint"],
    ["RedHue", "red_hue"],
    ["RedSaturation", "red_saturation"],
    ["GreenHue", "green_hue"],
    ["GreenSaturation", "green_saturation"],
    ["BlueHue", "blue_hue"],
    ["BlueSaturation", "blue_saturation"],
  ];
  for (const [xmpKey, calKey] of calPairs) {
    const val = readNum(scalars, xmpKey);
    if (val !== null && val !== 0) {
      calibration[calKey] = round4(clamp(val, -100, 100));
      mappedFields.push(`camera_calibration.${calKey}`);
    }
  }

  if (mappedFields.length === 0) {
    throw new Error(tr("xmpPresetImporter.noLightroomOrCameraRawColor"));
  }

  const resolvedName =
    extractLocalizedContainerValue(topLevelXml, "Name") ||
    scalars.Name ||
    cleanFallbackName(fallbackFilename);
  const resolvedCategory =
    extractLocalizedContainerValue(topLevelXml, "Group") ||
    scalars.Group ||
    tr("presetStackPanel.lightroomImport");

  const recipe = normalizeRecipe({
    ...baseRecipe,
    adjustments: {
      ...baseRecipe.adjustments,
      color,
      color_grading: grading,
      camera_calibration: calibration,
      detail,
      dehaze,
      vignette_amount,
      vignette_midpoint,
      vignette_feather,
      local_adjustments: [],
    },
  });

  return {
    name: resolvedName.slice(0, 60),
    category: resolvedCategory.slice(0, 40),
    recipe,
    mappedFields,
  };
}

/**
 * Parse an Adobe Lightroom / Camera Raw `.xmp` preset directly into a pure `scene` Preset v2.
 * Never touches or overwrites portrait retouching parameters when stacked on a portrait preset.
 */
export function parseXmpToPresetV2(
  xmlText: string,
  fallbackFilename?: string,
): ParsedXmpPresetV2 {
  const neutralBase = normalizeRecipe({
    preset: "natural_portrait",
    strength_overrides: {} as WorkbenchRecipe["strength_overrides"],
    adjustments: {
      color: {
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
        curve: [0, 0.25, 0.5, 0.75, 1],
        curve_red: [0, 0.25, 0.5, 0.75, 1],
        curve_green: [0, 0.25, 0.5, 0.75, 1],
        curve_blue: [0, 0.25, 0.5, 0.75, 1],
        hsl: {},
      },
      subject: {} as ColorAdjustments,
      background: {} as ColorAdjustments,
      background_blur: 0,
      clothing: {} as ColorAdjustments,
      lut: null,
      detail: { clarity: 0, sharpening: 0, noise_reduction: 0, grain: 0 },
      facial_details: {
        flyaway_removal: { enabled: false, strength: 0 },
        outer_flyaway_removal: { enabled: false, strength: 0 },
        teeth_whitening: { enabled: false, strength: 0 },
        catchlight: { enabled: false, strength: 0 },
      },
      framing: {
        rotation: 0,
        lens_distortion: 0,
        flip_horizontal: false,
        flip_vertical: false,
        aspect_ratio: "free",
        crop_box: null,
      },
      local_adjustments: [],
      repairs: [],
      mask_corrections: { skin: [], hairline: [], protect: [] },
    },
    face_edits: [],
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    export_max_edge: null,
    create_psd: false,
    create_proof: false,
    color_match: null,
  });

  const parsed = parseXmpPresetToRecipe(xmlText, neutralBase, fallbackFilename);
  const scopes: PresetScope[] = [];
  const hasTone = parsed.mappedFields.some((f) =>
    [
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
      "curve",
      "parametric_curve",
      "curve_red",
      "curve_green",
      "curve_blue",
    ].includes(f),
  );
  const hasHslGrading = parsed.mappedFields.some(
    (f) => f.startsWith("hsl.") || f.startsWith("color_grading.") || f.startsWith("camera_calibration."),
  );
  const hasDetailEffects = parsed.mappedFields.some(
    (f) => f.startsWith("detail.") || f === "dehaze" || f === "vignette",
  );

  if (hasTone) scopes.push("scene.tone_color");
  if (hasHslGrading) scopes.push("scene.hsl_grading");
  if (hasDetailEffects) scopes.push("scene.detail_effects");
  if (!scopes.length) scopes.push("scene.tone_color");

  const adj = parsed.recipe.adjustments;
  const scopedAdjustments: PresetV2CreatePayload["payload"]["adjustments"] = {};
  if (hasTone || hasHslGrading) {
    scopedAdjustments.color = adj.color;
  }
  if (hasHslGrading) {
    scopedAdjustments.color_grading = adj.color_grading;
    scopedAdjustments.camera_calibration = adj.camera_calibration;
  }
  if (hasDetailEffects) {
    scopedAdjustments.detail = adj.detail;
    scopedAdjustments.dehaze = adj.dehaze;
    scopedAdjustments.vignette_amount = adj.vignette_amount;
    scopedAdjustments.vignette_midpoint = adj.vignette_midpoint;
    scopedAdjustments.vignette_feather = adj.vignette_feather;
  }

  return {
    mappedFields: parsed.mappedFields,
    payload: {
      kind: "scene",
      name: parsed.name,
      category: parsed.category || tr("presetStackPanel.lightroomImport"),
      tags: ["Lightroom", "XMP", tr("xmpPresetImporter.editableColor")],
      description: tr("xmpPresetImporter.importedFromLightroomCameraRawXmp", { count: parsed.mappedFields.length }),
      origin: {
        source: "lightroom_xmp",
        imported_at: new Date().toISOString(),
        fidelity_note: tr("xmpPresetImporter.mappedSlidersWithoutReplacingPortraitEdits", { count: parsed.mappedFields.length }),
        source_filename: fallbackFilename?.slice(0, 160) ?? null,
      },
      scopes,
      payload: {
        strengths: {},
        adjustments: scopedAdjustments,
      },
    },
  };
}

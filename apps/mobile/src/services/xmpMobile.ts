/** Built-in mobile portrait presets and lightweight Lightroom .xmp preset importer. */

import {
  createEmptyHsl,
  type HueKey,
  type MobileColorRecipe,
  type MobilePreset,
} from "../types/mobile";
import { kelvinToRelativeTemp } from "./mobileWebgl";

export const MOBILE_BUILTIN_PRESETS: readonly MobilePreset[] = [
  {
    id: "natural_clean",
    name: "原片净透",
    badge: "基础",
    description: "保留真实肤色纹理与自然光影，适合日常人像与家庭纪实。",
    accent: "#c8beb0",
    backendPreset: "natural_family",
    color: {
      exposure: 0.08,
      contrast: 0.05,
      highlights: -0.1,
      shadows: 0.14,
      temperature: 0.03,
      vibrance: 0.08,
    },
    portrait: {
      skin_smoothing: 0.22,
      blemish_removal: 0.4,
      eye_bag_removal: 0.22,
    },
  },
  {
    id: "japanese_airy",
    name: "日系清透",
    badge: "人像",
    description: "高调通透影调，青蓝清爽背景与通透奶油肤色。",
    accent: "#9ab4c4",
    backendPreset: "cool_glow_portrait",
    color: {
      exposure: 0.28,
      contrast: -0.08,
      highlights: -0.22,
      shadows: 0.3,
      whites: 0.12,
      temperature: -0.1,
      tint: 0.05,
      vibrance: 0.12,
      saturation: -0.06,
      hsl: {
        ...createEmptyHsl(),
        orange: { hue: 2, saturation: -0.08, lightness: 0.14 },
        aqua: { hue: 8, saturation: 0.12, lightness: 0.08 },
        blue: { hue: -6, saturation: -0.1, lightness: 0.1 },
      },
    },
    portrait: {
      skin_smoothing: 0.26,
      neutral_gray: 0.3,
      skin_whitening: 0.22,
      blemish_removal: 0.55,
      eye_bag_removal: 0.32,
    },
  },
  {
    id: "cinema_teal",
    name: "电影冷青",
    badge: "风格",
    description: "暗部冷青分离、高光暖金微润，突出主体立体氛围。",
    accent: "#6e98a6",
    backendPreset: "vivid_portrait",
    color: {
      exposure: -0.05,
      contrast: 0.22,
      highlights: -0.25,
      shadows: 0.1,
      blacks: -0.12,
      temperature: -0.08,
      tint: -0.04,
      vibrance: 0.16,
      vignette: -22,
      hsl: {
        ...createEmptyHsl(),
        orange: { hue: -3, saturation: 0.1, lightness: 0.06 },
        aqua: { hue: -10, saturation: 0.24, lightness: -0.08 },
        blue: { hue: -12, saturation: 0.18, lightness: -0.14 },
      },
    },
    portrait: {
      skin_smoothing: 0.24,
      neutral_gray: 0.35,
      blemish_removal: 0.5,
      nasolabial_fold: 0.28,
    },
  },
  {
    id: "golden_film",
    name: "暖阳胶片",
    badge: "胶片",
    description: "午后暖调阳光感，温和柔化高光并微提暗部层次。",
    accent: "#d6b27c",
    backendPreset: "backlit_warm",
    color: {
      exposure: 0.12,
      contrast: 0.1,
      highlights: -0.18,
      shadows: 0.22,
      blacks: 0.08,
      temperature: 0.18,
      tint: 0.04,
      vibrance: 0.14,
      vignette: -14,
      hsl: {
        ...createEmptyHsl(),
        yellow: { hue: -12, saturation: 0.12, lightness: 0.04 },
        green: { hue: -18, saturation: -0.18, lightness: -0.05 },
      },
    },
    portrait: {
      skin_smoothing: 0.24,
      blemish_removal: 0.45,
      lip_wrinkle_smooth: 0.25,
    },
  },
  {
    id: "studio_commercial",
    name: "影棚精修",
    badge: "棚拍",
    description: "精准中性白平衡与立体对比度，配合家里工作站一键精修。",
    accent: "#d6b88d",
    backendPreset: "studio_portrait",
    color: {
      exposure: 0.04,
      contrast: 0.16,
      highlights: -0.12,
      shadows: 0.16,
      whites: 0.08,
      blacks: -0.06,
      vibrance: 0.06,
      vignette: -10,
    },
    portrait: {
      skin_smoothing: 0.3,
      neutral_gray: 0.42,
      blemish_removal: 0.65,
      eye_bag_removal: 0.38,
      nasolabial_fold: 0.32,
      teeth_whitening: 0.25,
      hand_beautify: 0.28,
      backdrop_edge_extend: 0.35,
    },
  },
  {
    id: "monochrome_noir",
    name: "高级黑白",
    badge: "黑白",
    description: "高反差胶片级黑白肖像，强化明暗轮廓与情绪张力。",
    accent: "#b4b8c0",
    backendPreset: "natural_family",
    color: {
      exposure: 0.06,
      contrast: 0.36,
      highlights: -0.15,
      shadows: 0.12,
      whites: 0.18,
      blacks: -0.2,
      saturation: -1,
      vignette: -28,
    },
    portrait: {
      skin_smoothing: 0.18,
      neutral_gray: 0.38,
      blemish_removal: 0.5,
    },
  },
];

/**
 * Derive a realistic CSS filter string for preset thumbnail previews on real portrait photos.
 */
export function buildPresetPreviewFilter(color: Partial<MobileColorRecipe>): string {
  const exposure = color.exposure ?? 0;
  const contrast = color.contrast ?? 0;
  const saturation = color.saturation ?? 0;
  const vibrance = color.vibrance ?? 0;
  const temperature = color.temperature ?? 0;

  if (saturation <= -0.9) {
    const bwBrightness = clamp(1 + exposure * 0.22, 0.78, 1.32);
    const bwContrast = clamp(1 + contrast * 0.65, 0.8, 1.48);
    return `grayscale(1) brightness(${bwBrightness.toFixed(2)}) contrast(${bwContrast.toFixed(2)})`;
  }

  const parts: string[] = [];
  const brightness = clamp(1 + exposure * 0.34, 0.76, 1.32);
  const cssContrast = clamp(1 + contrast * 0.56, 0.8, 1.38);
  const cssSaturate = clamp(1 + saturation * 0.7 + vibrance * 0.55, 0.2, 1.55);

  parts.push(`brightness(${brightness.toFixed(2)})`);
  parts.push(`contrast(${cssContrast.toFixed(2)})`);
  parts.push(`saturate(${cssSaturate.toFixed(2)})`);

  if (temperature > 0.04) {
    const warmSepia = clamp(temperature * 1.05, 0, 0.34);
    parts.push(`sepia(${warmSepia.toFixed(2)})`);
  } else if (temperature < -0.04) {
    const coolHue = Math.round(clamp(temperature * 72, -16, -3));
    parts.push(`hue-rotate(${coolHue}deg)`);
  }

  return parts.join(" ");
}

export interface XmpImportResult {
  name: string;
  color: Partial<MobileColorRecipe>;
  mappedFields: string[];
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function readCrsTag(xml: string, key: string): string | null {
  const attrRe = new RegExp(`crs:${key}\\s*=\\s*"([^"]+)"`, "i");
  const attrMatch = xml.match(attrRe);
  if (attrMatch) return attrMatch[1].trim();

  const elemRe = new RegExp(`<crs:${key}[^>]*>([^<]+)</crs:${key}>`, "i");
  const elemMatch = xml.match(elemRe);
  if (elemMatch) return elemMatch[1].trim();
  return null;
}

function readCrsNumber(xml: string, key: string): number | null {
  const raw = readCrsTag(xml, key);
  if (raw === null) return null;
  const num = Number.parseFloat(raw);
  return Number.isFinite(num) ? num : null;
}

const XMP_HUE_MAP: readonly [HueKey, string][] = [
  ["red", "Red"],
  ["orange", "Orange"],
  ["yellow", "Yellow"],
  ["green", "Green"],
  ["aqua", "Aqua"],
  ["blue", "Blue"],
  ["purple", "Purple"],
  ["magenta", "Magenta"],
];

/**
 * Parse a Lightroom / Camera Raw `.xmp` preset string into mobile color parameters.
 * Pure string/regex parser so it works identically in browsers, Android WebView, and Node Vitest.
 */
export function parseLightroomXmp(xmlText: string, fallbackName = "导入 XMP 预设"): XmpImportResult {
  if (!xmlText || !xmlText.includes("crs:")) {
    throw new Error("未检测到有效的 Lightroom / Camera Raw (crs:) XMP 预设参数。");
  }

  const nameMatch = xmlText.match(/<crs:Name>\s*<rdf:Alt>\s*<rdf:li[^>]*>([^<]+)<\/rdf:li>/i);
  const cleanFallback = fallbackName.replace(/\.xmp$/i, "").trim() || "导入 XMP 预设";
  const name = (nameMatch?.[1]?.trim() || cleanFallback).slice(0, 40);

  const color: Partial<MobileColorRecipe> = {};
  const mappedFields: string[] = [];

  const exposure = readCrsNumber(xmlText, "Exposure2012") ?? readCrsNumber(xmlText, "Exposure");
  if (exposure !== null) {
    color.exposure = clamp(exposure, -4, 4);
    mappedFields.push("曝光");
  }

  const contrast = readCrsNumber(xmlText, "Contrast2012") ?? readCrsNumber(xmlText, "Contrast");
  if (contrast !== null) {
    color.contrast = clamp(contrast / 100, -1, 1);
    mappedFields.push("对比度");
  }

  const highlights = readCrsNumber(xmlText, "Highlights2012");
  if (highlights !== null) {
    color.highlights = clamp(highlights / 100, -1, 1);
    mappedFields.push("高光");
  }

  const shadows = readCrsNumber(xmlText, "Shadows2012");
  if (shadows !== null) {
    color.shadows = clamp(shadows / 100, -1, 1);
    mappedFields.push("阴影");
  }

  const whites = readCrsNumber(xmlText, "Whites2012");
  if (whites !== null) {
    color.whites = clamp(whites / 100, -1, 1);
    mappedFields.push("白场");
  }

  const blacks = readCrsNumber(xmlText, "Blacks2012");
  if (blacks !== null) {
    color.blacks = clamp(blacks / 100, -1, 1);
    mappedFields.push("黑场");
  }

  const absTemp = readCrsNumber(xmlText, "Temperature");
  const incTemp = readCrsNumber(xmlText, "IncrementalTemperature");
  if (absTemp !== null && absTemp >= 1800) {
    color.temperature = clamp(kelvinToRelativeTemp(absTemp), -1, 1);
    mappedFields.push("色温");
  } else if (incTemp !== null) {
    color.temperature = clamp(incTemp / 100, -1, 1);
    mappedFields.push("色温");
  }

  const tint = readCrsNumber(xmlText, "Tint") ?? readCrsNumber(xmlText, "IncrementalTint");
  if (tint !== null) {
    color.tint = clamp(tint / 100, -1, 1);
    mappedFields.push("色调");
  }

  const vibrance = readCrsNumber(xmlText, "Vibrance");
  if (vibrance !== null) {
    color.vibrance = clamp(vibrance / 100, -1, 1);
    mappedFields.push("自然饱和度");
  }

  const saturation = readCrsNumber(xmlText, "Saturation");
  if (saturation !== null) {
    color.saturation = clamp(saturation / 100, -1, 1);
    mappedFields.push("饱和度");
  }

  const vignette = readCrsNumber(xmlText, "PostCropVignetteAmount");
  if (vignette !== null) {
    color.vignette = clamp(vignette, -100, 100);
    mappedFields.push("暗角");
  }

  const hsl = createEmptyHsl();
  let hslTouched = false;
  for (const [key, suffix] of XMP_HUE_MAP) {
    const h = readCrsNumber(xmlText, `HueAdjustment${suffix}`);
    const s = readCrsNumber(xmlText, `SaturationAdjustment${suffix}`);
    const l = readCrsNumber(xmlText, `LuminanceAdjustment${suffix}`);
    if (h !== null || s !== null || l !== null) {
      hslTouched = true;
      hsl[key] = {
        hue: h !== null ? clamp((h / 100) * 45, -45, 45) : 0,
        saturation: s !== null ? clamp(s / 100, -1, 1) : 0,
        lightness: l !== null ? clamp(l / 100, -1, 1) : 0,
      };
    }
  }
  if (hslTouched) {
    color.hsl = hsl;
    mappedFields.push("8色HSL");
  }

  if (mappedFields.length === 0) {
    throw new Error("XMP 文件中未包含可映射的调色参数。");
  }

  return { name, color, mappedFields };
}

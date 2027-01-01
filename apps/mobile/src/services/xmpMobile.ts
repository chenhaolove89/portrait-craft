import { currentLocale, t } from "../i18n";
/** Built-in mobile portrait presets and lightweight Lightroom .xmp preset importer. */

import {
  createEmptyHsl,
  type HueKey,
  type MobileColorRecipe,
  type MobilePreset,
  type OfflineCategory,
} from "../types/mobile";
import { kelvinToRelativeTemp } from "./mobileWebgl";

export const OFFLINE_CATEGORIES = ["all", "film", "wedding", "portrait", "outdoor", "vintage", "night"] as const;

export function filterOfflinePresets(presets: readonly MobilePreset[], category: OfflineCategory) {
  return category === "all" ? presets : presets.filter((preset) => preset.category === category);
}

export const MOBILE_BUILTIN_PRESETS: readonly MobilePreset[] = [
  {
    id: "natural_clean",
    get name() { return t("preset.natural_clean"); },
    get badge() { return t("badge.basic"); },
    get description() { return t("description.natural_clean"); },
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
    category: "portrait",
    get name() { return t("preset.japanese_airy"); },
    get badge() { return t("category.portrait"); },
    get description() { return t("description.japanese_airy"); },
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
    get name() { return t("preset.cinema_teal"); },
    get badge() { return t("badge.style"); },
    get description() { return t("description.cinema_teal"); },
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
    category: "film",
    get name() { return t("preset.golden_film"); },
    get badge() { return t("category.film"); },
    get description() { return t("description.golden_film"); },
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
    get name() { return t("preset.studio_commercial"); },
    get badge() { return t("badge.studio"); },
    get description() { return t("description.studio_commercial"); },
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
    get name() { return t("preset.monochrome_noir"); },
    get badge() { return t("badge.mono"); },
    category: "film",
    get description() { return t("description.monochrome_noir"); },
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
  {
    id: "fuji_nc",
    get name() { return t("preset.fuji_nc"); },
    get badge() { return t("category.film"); },
    category: "film",
    get description() { return t("description.fuji_nc"); },
    accent: "#6d9a8b",
    backendPreset: "natural_portrait",
    color: {
      exposure: 0.04,
      contrast: 0.18,
      highlights: -0.22,
      shadows: 0.1,
      blacks: -0.06,
      temperature: 0.05,
      tint: -0.03,
      vibrance: 0.08,
      saturation: -0.08,
      vignette: -12,
      hsl: {
        ...createEmptyHsl(),
        red: { hue: 6, saturation: 0.12, lightness: -0.04 },
        green: { hue: 22, saturation: -0.22, lightness: -0.12 },
        blue: { hue: -10, saturation: -0.14, lightness: -0.08 },
      },
    },
    portrait: { skin_smoothing: 0.2, neutral_gray: 0.26, blemish_removal: 0.45 },
  },
  {
    id: "fuji_pro400h",
    get name() { return t("preset.fuji_pro400h"); },
    get badge() { return t("badge.japan"); },
    category: "portrait",
    get description() { return t("description.fuji_pro400h"); },
    accent: "#a7c4bd",
    backendPreset: "cool_glow_portrait",
    color: {
      exposure: 0.22,
      contrast: -0.1,
      highlights: -0.18,
      shadows: 0.28,
      whites: 0.12,
      blacks: 0.08,
      temperature: -0.05,
      tint: -0.02,
      vibrance: 0.06,
      saturation: -0.08,
      hsl: {
        ...createEmptyHsl(),
        green: { hue: 16, saturation: -0.18, lightness: 0.06 },
        aqua: { hue: -6, saturation: 0.1, lightness: 0.08 },
      },
    },
    portrait: { skin_smoothing: 0.26, neutral_gray: 0.3, skin_whitening: 0.2, blemish_removal: 0.5 },
  },
  {
    id: "kodak_portra",
    get name() { return t("preset.kodak_portra"); },
    get badge() { return t("category.film"); },
    category: "film",
    get description() { return t("description.kodak_portra"); },
    accent: "#d5a976",
    backendPreset: "backlit_warm",
    color: {
      exposure: 0.08,
      contrast: 0.08,
      highlights: -0.18,
      shadows: 0.16,
      blacks: 0.1,
      temperature: 0.12,
      tint: 0.03,
      vibrance: 0.1,
      saturation: -0.06,
      vignette: -14,
    },
    portrait: { skin_smoothing: 0.24, neutral_gray: 0.34, blemish_removal: 0.48 },
  },
  {
    id: "kodak_gold",
    get name() { return t("preset.kodak_gold"); },
    get badge() { return t("category.film"); },
    category: "film",
    get description() { return t("description.kodak_gold"); },
    accent: "#dfb164",
    backendPreset: "backlit_warm",
    color: {
      exposure: 0.08,
      contrast: 0.12,
      highlights: -0.2,
      shadows: 0.18,
      temperature: 0.18,
      tint: 0.04,
      vibrance: 0.14,
      vignette: -12,
      hsl: {
        ...createEmptyHsl(),
        yellow: { hue: -10, saturation: 0.14, lightness: 0.04 },
        green: { hue: -16, saturation: -0.14, lightness: -0.06 },
      },
    },
    portrait: { skin_smoothing: 0.22, blemish_removal: 0.44 },
  },
  {
    id: "hk_vintage",
    get name() { return t("preset.hk_vintage"); },
    get badge() { return t("badge.hk"); },
    category: "vintage",
    get description() { return t("description.hk_vintage"); },
    accent: "#c4705e",
    backendPreset: "vivid_portrait",
    color: {
      exposure: -0.02,
      contrast: 0.16,
      highlights: -0.2,
      shadows: 0.12,
      blacks: 0.06,
      temperature: 0.1,
      tint: -0.04,
      vibrance: 0.12,
      saturation: -0.04,
      vignette: -22,
      hsl: {
        ...createEmptyHsl(),
        red: { hue: -4, saturation: 0.16, lightness: -0.04 },
        green: { hue: 16, saturation: 0.08, lightness: -0.08 },
        aqua: { hue: -10, saturation: 0.14, lightness: -0.06 },
      },
    },
    portrait: { skin_smoothing: 0.22, neutral_gray: 0.34, blemish_removal: 0.5 },
  },
  {
    id: "hk_flash_night",
    get name() { return t("preset.hk_flash_night"); },
    get badge() { return t("category.night"); },
    category: "night",
    get description() { return t("description.hk_flash_night"); },
    accent: "#607fa8",
    backendPreset: "vivid_portrait",
    color: {
      exposure: -0.04,
      contrast: 0.24,
      highlights: -0.22,
      shadows: 0.08,
      whites: 0.12,
      blacks: -0.14,
      temperature: 0.04,
      tint: -0.02,
      vibrance: 0.1,
      vignette: -26,
    },
    portrait: { skin_smoothing: 0.24, neutral_gray: 0.36, blemish_removal: 0.54 },
  },
  {
    id: "wedding_forest",
    get name() { return t("preset.wedding_forest"); },
    get badge() { return t("category.wedding"); },
    category: "wedding",
    get description() { return t("description.wedding_forest"); },
    accent: "#6d987a",
    backendPreset: "studio_portrait",
    color: {
      exposure: 0.12,
      contrast: -0.04,
      highlights: -0.28,
      shadows: 0.22,
      temperature: 0.04,
      tint: 0.03,
      vibrance: 0.08,
      vignette: -10,
      hsl: {
        ...createEmptyHsl(),
        yellow: { hue: 18, saturation: -0.24, lightness: -0.06 },
        green: { hue: 22, saturation: -0.26, lightness: -0.1 },
      },
    },
    portrait: { skin_smoothing: 0.3, neutral_gray: 0.4, skin_whitening: 0.24, blemish_removal: 0.58 },
  },
  {
    id: "wedding_ivory",
    get name() { return t("preset.wedding_ivory"); },
    get badge() { return t("category.wedding"); },
    category: "wedding",
    get description() { return t("description.wedding_ivory"); },
    accent: "#dfd8cc",
    backendPreset: "studio_portrait",
    color: {
      exposure: 0.12,
      contrast: -0.04,
      highlights: -0.34,
      shadows: 0.26,
      whites: 0.08,
      temperature: -0.04,
      tint: 0.03,
      vibrance: 0.06,
      hsl: {
        ...createEmptyHsl(),
        yellow: { hue: 6, saturation: -0.22, lightness: 0.06 },
        purple: { hue: -8, saturation: -0.22, lightness: 0 },
      },
    },
    portrait: { skin_smoothing: 0.32, neutral_gray: 0.42, skin_whitening: 0.25, blemish_removal: 0.6 },
  },
  {
    id: "wedding_xiuhe",
    get name() { return t("preset.wedding_xiuhe"); },
    get badge() { return t("badge.china"); },
    category: "wedding",
    get description() { return t("description.wedding_xiuhe"); },
    accent: "#c94c4c",
    backendPreset: "studio_portrait",
    color: {
      exposure: 0.06,
      contrast: 0.1,
      highlights: -0.22,
      shadows: 0.18,
      temperature: 0.04,
      tint: 0.02,
      vibrance: 0.08,
      vignette: -14,
      hsl: {
        ...createEmptyHsl(),
        red: { hue: -6, saturation: 0.12, lightness: -0.1 },
        yellow: { hue: -12, saturation: -0.1, lightness: -0.02 },
      },
    },
    portrait: { skin_smoothing: 0.3, neutral_gray: 0.42, blemish_removal: 0.58, hand_beautify: 0.3 },
  },
  {
    id: "korean_creamy",
    get name() { return t("preset.korean_creamy"); },
    get badge() { return t("badge.korea"); },
    category: "portrait",
    get description() { return t("description.korean_creamy"); },
    accent: "#e5cdb7",
    backendPreset: "cool_glow_portrait",
    color: {
      exposure: 0.14,
      contrast: -0.08,
      highlights: -0.16,
      shadows: 0.24,
      blacks: 0.06,
      temperature: 0.05,
      tint: 0.04,
      vibrance: 0.05,
      saturation: -0.05,
    },
    portrait: { skin_smoothing: 0.28, neutral_gray: 0.36, skin_whitening: 0.24, blemish_removal: 0.56 },
  },
  {
    id: "french_oil",
    get name() { return t("preset.french_oil"); },
    get badge() { return t("category.vintage"); },
    category: "vintage",
    get description() { return t("description.french_oil"); },
    accent: "#9f8769",
    backendPreset: "studio_portrait",
    color: {
      exposure: -0.04,
      contrast: 0.08,
      highlights: -0.24,
      shadows: 0.16,
      blacks: 0.08,
      temperature: 0.08,
      vibrance: -0.06,
      saturation: -0.16,
      vignette: -22,
      hsl: {
        ...createEmptyHsl(),
        yellow: { hue: -14, saturation: -0.24, lightness: -0.08 },
        green: { hue: -22, saturation: -0.34, lightness: -0.16 },
      },
    },
    portrait: { skin_smoothing: 0.28, neutral_gray: 0.38, blemish_removal: 0.52 },
  },
  {
    id: "seaside_blue",
    get name() { return t("preset.seaside_blue"); },
    get badge() { return t("category.outdoor"); },
    category: "outdoor",
    get description() { return t("description.seaside_blue"); },
    accent: "#5e97c4",
    backendPreset: "cool_glow_portrait",
    color: {
      exposure: 0.08,
      contrast: 0.06,
      highlights: -0.24,
      shadows: 0.24,
      temperature: -0.08,
      tint: 0.02,
      vibrance: 0.14,
      hsl: {
        ...createEmptyHsl(),
        aqua: { hue: -6, saturation: 0.16, lightness: 0.04 },
        blue: { hue: -6, saturation: 0.18, lightness: -0.04 },
      },
    },
    portrait: { skin_smoothing: 0.26, neutral_gray: 0.32, blemish_removal: 0.5 },
  },
  {
    id: "snow_white",
    get name() { return t("preset.snow_white"); },
    get badge() { return t("category.outdoor"); },
    category: "outdoor",
    get description() { return t("description.snow_white"); },
    accent: "#c9dcef",
    backendPreset: "cool_glow_portrait",
    color: {
      exposure: 0.24,
      contrast: -0.04,
      highlights: -0.18,
      shadows: 0.26,
      whites: 0.14,
      temperature: -0.1,
      tint: 0.03,
      vibrance: 0.06,
      saturation: -0.08,
    },
    portrait: { skin_smoothing: 0.26, neutral_gray: 0.32, skin_whitening: 0.22, blemish_removal: 0.5 },
  },
  {
    id: "autumn_maillard",
    get name() { return t("preset.autumn_maillard"); },
    get badge() { return t("category.outdoor"); },
    category: "outdoor",
    get description() { return t("description.autumn_maillard"); },
    accent: "#b97f4c",
    backendPreset: "backlit_warm",
    color: {
      exposure: 0.04,
      contrast: 0.12,
      highlights: -0.2,
      shadows: 0.16,
      blacks: 0.06,
      temperature: 0.14,
      tint: 0.02,
      vibrance: 0.06,
      saturation: -0.08,
      vignette: -16,
      hsl: {
        ...createEmptyHsl(),
        yellow: { hue: -22, saturation: 0.08, lightness: -0.06 },
        green: { hue: -34, saturation: -0.28, lightness: -0.14 },
      },
    },
    portrait: { skin_smoothing: 0.24, neutral_gray: 0.32, blemish_removal: 0.48 },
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
export function parseLightroomXmp(xmlText: string, fallbackName = t("xmp.default")): XmpImportResult {
  if (!xmlText || !xmlText.includes("crs:")) {
    throw new Error(t("xmp.invalid"));
  }

  const nameBlock = xmlText.match(/<crs:Name\b[^>]*>([\s\S]*?)<\/crs:Name>/i)?.[1] ?? "";
  const names = [...nameBlock.matchAll(/<rdf:li\b([^>]*)>([^<]+)<\/rdf:li>/gi)].map(([, attrs, text]) => ({
    lang: attrs.match(/\bxml:lang\s*=\s*["']([^"']+)["']/i)?.[1]?.toLowerCase(),
    text: text.trim(),
  })).filter((item) => item.text);
  const locale = currentLocale().toLowerCase();
  const selected = names.find((item) => item.lang === locale)
    ?? names.find((item) => item.lang?.split("-")[0] === locale.split("-")[0])
    ?? names.find((item) => item.lang === "x-default")
    ?? names[0];
  const cleanFallback = fallbackName.replace(/\.xmp$/i, "").trim() || t("xmp.default");
  const name = (selected?.text || readCrsTag(xmlText, "Name") || cleanFallback).slice(0, 40);

  const color: Partial<MobileColorRecipe> = {};
  const mappedFields: string[] = [];

  const exposure = readCrsNumber(xmlText, "Exposure2012") ?? readCrsNumber(xmlText, "Exposure");
  if (exposure !== null) {
    color.exposure = clamp(exposure, -4, 4);
    mappedFields.push(t("xmp.exposure"));
  }

  const contrast = readCrsNumber(xmlText, "Contrast2012") ?? readCrsNumber(xmlText, "Contrast");
  if (contrast !== null) {
    color.contrast = clamp(contrast / 100, -1, 1);
    mappedFields.push(t("xmp.contrast"));
  }

  const highlights = readCrsNumber(xmlText, "Highlights2012");
  if (highlights !== null) {
    color.highlights = clamp(highlights / 100, -1, 1);
    mappedFields.push(t("xmp.highlights"));
  }

  const shadows = readCrsNumber(xmlText, "Shadows2012");
  if (shadows !== null) {
    color.shadows = clamp(shadows / 100, -1, 1);
    mappedFields.push(t("xmp.shadows"));
  }

  const whites = readCrsNumber(xmlText, "Whites2012");
  if (whites !== null) {
    color.whites = clamp(whites / 100, -1, 1);
    mappedFields.push(t("xmp.whites"));
  }

  const blacks = readCrsNumber(xmlText, "Blacks2012");
  if (blacks !== null) {
    color.blacks = clamp(blacks / 100, -1, 1);
    mappedFields.push(t("xmp.blacks"));
  }

  const absTemp = readCrsNumber(xmlText, "Temperature");
  const incTemp = readCrsNumber(xmlText, "IncrementalTemperature");
  if (absTemp !== null && absTemp >= 1800) {
    color.temperature = clamp(kelvinToRelativeTemp(absTemp), -1, 1);
    mappedFields.push(t("xmp.temperature"));
  } else if (incTemp !== null) {
    color.temperature = clamp(incTemp / 100, -1, 1);
    mappedFields.push(t("xmp.temperature"));
  }

  const tint = readCrsNumber(xmlText, "Tint") ?? readCrsNumber(xmlText, "IncrementalTint");
  if (tint !== null) {
    color.tint = clamp(tint / 100, -1, 1);
    mappedFields.push(t("xmp.tint"));
  }

  const vibrance = readCrsNumber(xmlText, "Vibrance");
  if (vibrance !== null) {
    color.vibrance = clamp(vibrance / 100, -1, 1);
    mappedFields.push(t("xmp.vibrance"));
  }

  const saturation = readCrsNumber(xmlText, "Saturation");
  if (saturation !== null) {
    color.saturation = clamp(saturation / 100, -1, 1);
    mappedFields.push(t("xmp.saturation"));
  }

  const vignette = readCrsNumber(xmlText, "PostCropVignetteAmount");
  if (vignette !== null) {
    color.vignette = clamp(vignette, -100, 100);
    mappedFields.push(t("xmp.vignette"));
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
    mappedFields.push(t("xmp.hsl"));
  }

  if (mappedFields.length === 0) {
    throw new Error(t("xmp.empty"));
  }

  return { name, color, mappedFields };
}

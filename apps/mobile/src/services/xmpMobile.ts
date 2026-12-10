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
    category: "胶片",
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
  {
    id: "fuji_nc",
    name: "富士 NC 负片",
    badge: "胶片",
    category: "胶片",
    description: "富士 Classic Neg 负片风：暖红肤色搭配青硬冷绿暗调，街拍扫街爆款。",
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
    name: "富士 Pro 400H",
    badge: "日系",
    category: "人像",
    description: "柔青空气感过曝胶卷：奶油粉嫩肤色与青蓝柔和暗部，适合外景婚纱与清新写真。",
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
    name: "柯达 Portra",
    badge: "胶片",
    category: "胶片",
    description: "经典 Portra 400 人像暖金色，肤色油润高级、黑位柔灰细腻。",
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
    name: "柯达金 200",
    badge: "胶片",
    category: "胶片",
    description: "复古夏日暖阳琥珀黄调，温暖松弛感适合户外旅行与情侣纪实。",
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
    name: "王家卫港风",
    badge: "港风",
    category: "复古",
    description: "90 年代胶片电影港风：青绿暗调与琥珀高光撞色、明艳红唇与复古暗角。",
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
    name: "港风闪光夜景",
    badge: "夜景",
    category: "夜景",
    description: "胶片直闪夜景氛围：主体清亮立体、背景深邃沉静，夜拍情绪拉满。",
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
    name: "婚礼森系",
    badge: "婚纱",
    category: "婚纱",
    description: "草坪与林间婚纱利器：把刺眼黄绿压为高级青墨绿，保持白纱洁净与通透肤色。",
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
    name: "圣洁白纱",
    badge: "婚纱",
    category: "婚纱",
    description: "酒店与教堂主仪式专用：拉回白纱高光纹理、净化厅内黄紫杂光，肤色高贵莹白。",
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
    name: "中式秀禾红",
    badge: "国风",
    category: "婚纱",
    description: "中式大婚与汉服专属：稳重宫廷朱砂红 + 温润金绣质感，人物肤色清透不发黄。",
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
    name: "韩系奶油",
    badge: "韩系",
    category: "人像",
    description: "柔雾低反差杏米奶油肌：清透水光气色与温柔柔焦高光，适合室内与轻写真。",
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
    name: "法式油画",
    badge: "复古",
    category: "复古",
    description: "暗调莫兰迪复古庄园风：沉稳棕绿背景、柔和低反差与暖金丝绸受光面。",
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
    name: "海边蓝调",
    badge: "外景",
    category: "外景",
    description: "蔚蓝滨海日落时刻：清澈海天蓝调搭配通透肤色提亮，海边旅拍防发灰。",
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
    name: "雪景冷白",
    badge: "外景",
    category: "外景",
    description: "冬日雪景清冷通透：自动补足雪地曝光避免发灰，人物白皙红润不发青。",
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
    name: "秋日美拉德",
    badge: "外景",
    category: "外景",
    description: "银杏梧桐秋冬焦糖氛围：黄绿统一转醇厚焦糖棕，暖金秋韵高级耐看。",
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

import {
  buildDeepLinkInstallUrl,
  decodePc2ShareCode,
  downloadPcPresetFile,
  encodePc2ShareCode,
  presetRecord,
  type Pc2PresetData,
  type PresetKindV2,
} from "./shareCodeV2";

export { buildDeepLinkInstallUrl, downloadPcPresetFile, encodePc2ShareCode };
export type { PresetKindV2 };

export interface PresetItem {
  id: string;
  name: string;
  kind: PresetKindV2;
  scopes: string[];
  childSafe?: boolean;
  tags?: string[];
  category: string;
  source: "official" | "community";
  author: string;
  cover?: string;
  coverFilter?: string;
  previewImage?: string;
  metaTag?: string;
  description?: string;
  preset: string;
  strengths: Record<string, number | boolean | string>;
  adjustments?: Record<string, unknown>;
  pc2?: Pc2PresetData;
}

export const PARAM_LABELS: Record<string, string> = {
  skin_smoothing: "水润磨皮",
  skin_whitening: "皮肤美白",
  skin_tone_unify: "肤色统一",
  preserve_texture: "毛孔保留",
  blemish_removal: "祛痘祛印",
  under_eye_cleanup: "泪沟提亮",
  eye_bag_removal: "祛黑眼圈",
  nasolabial_fold: "祛法令纹",
  fine_wrinkle_removal: "眼周细纹",
  shine_removal: "祛油光",
  dodge_burn: "五官立体",
  warmth_shift: "肤色冷暖",
  jaw_slim: "收下颌",
};

export const CATEGORY_COVER_MAP: Record<string, string> = {
  商业精修: "./assets/portrait-studio.jpg",
  原生自然: "./assets/portrait-studio.jpg",
  影棚氛围: "./assets/portrait-backlit.jpg",
  儿童安全: "./assets/portrait-child.jpg",
  场景色彩: "./assets/portrait-backlit.jpg",
  一键组合: "./assets/portrait-studio.jpg",
};

export const OFFICIAL_PRESETS: PresetItem[] = [
  {
    id: "official-commercial-portrait",
    name: "商业旗舰 · Commercial",
    kind: "portrait",
    scopes: ["portrait.skin", "portrait.wrinkle_detail", "portrait.face_reshape"],
    tags: ["人物", "商业棚拍", "白盒"],
    category: "商业精修",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(1.04) contrast(1.05) saturate(1.02)",
    metaTag: "人物槽位 · 毛孔保留 95% · 商业棚拍",
    description: "专注人物肤质与五官立体，不改动场景色彩，可自由叠加任意场景预设。",
    preset: "commercial_portrait",
    strengths: {
      skin_smoothing: 0.36,
      skin_whitening: 0.74,
      skin_tone_unify: 0.84,
      preserve_texture: 0.95,
      blemish_removal: 0.6,
      jaw_slim: 0.46,
      allow_liquify: false,
      allow_face_reshape: true,
    },
  },
  {
    id: "official-studio-portrait",
    name: "影棚高定 · Studio",
    kind: "portrait",
    scopes: ["portrait.skin", "portrait.wrinkle_detail"],
    tags: ["人物", "杂志骨相", "控油"],
    category: "商业精修",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(0.98) contrast(1.1) saturate(0.9) sepia(0.05)",
    metaTag: "人物槽位 · 毛孔保留 97% · 杂志骨相",
    description: "中性灰控油匀肤，保留 97% 真实毛孔纹理，适合高级棚拍肖像。",
    preset: "studio_portrait",
    strengths: {
      skin_smoothing: 0.14,
      skin_whitening: 0.46,
      skin_tone_unify: 0.58,
      preserve_texture: 0.97,
      blemish_removal: 0.36,
      shine_removal: 0.42,
      allow_liquify: false,
      allow_face_reshape: false,
    },
  },
  {
    id: "official-child-safe",
    name: "幼童柔护 · Child Safe",
    kind: "portrait",
    scopes: ["portrait.skin"],
    childSafe: true,
    tags: ["护童锁", "亲子", "零液化"],
    category: "儿童安全",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-child.jpg",
    coverFilter: "brightness(1.03) contrast(1.02) saturate(1.02)",
    metaTag: "人物槽位 · 强制护童锁 · 液化锁定",
    description: "强制启用护童锁，禁止美型与液化，仅温和整理碎发与泛红。",
    preset: "child_safe",
    strengths: {
      skin_smoothing: 0.18,
      preserve_texture: 0.96,
      blemish_removal: 0.35,
      dodge_burn: 0.18,
      allow_liquify: false,
      allow_face_reshape: false,
    },
  },
  {
    id: "official-scene-fuji-chrome",
    name: "富士青绿 · Classic Chrome",
    kind: "scene",
    scopes: ["scene.tone_color", "scene.hsl_grading", "scene.detail_effects"],
    tags: ["场景", "胶片", "青绿"],
    category: "场景色彩",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(0.99) contrast(1.08) saturate(0.86) hue-rotate(-8deg)",
    metaTag: "场景槽位 · 100% 白盒可手调 · 不冲人像",
    description: "低饱和胶片绿调 + 硬朗暗部层次与轻颗粒，套用后右侧滑块均可微调。",
    preset: "natural_portrait",
    strengths: {},
    adjustments: {
      color: {
        contrast: 0.18,
        highlights: -0.22,
        shadows: -0.1,
        temperature: -0.06,
        saturation: -0.14,
        vibrance: 0.1,
        hsl: {
          green: { hue: -18, saturation: -0.35, lightness: -0.12, saturation_limit: 1 },
          blue: { hue: -10, saturation: -0.18, lightness: -0.08, saturation_limit: 1 },
        },
      },
      detail: { clarity: 0.08, grain: 0.18 },
    },
  },
  {
    id: "official-scene-forest-wedding",
    name: "婚礼森系 · Forest Wedding",
    kind: "scene",
    scopes: ["scene.tone_color", "scene.hsl_grading"],
    tags: ["场景", "婚礼", "森系"],
    category: "场景色彩",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-idphoto.jpg",
    coverFilter: "brightness(1.05) contrast(1.02) saturate(0.94) hue-rotate(5deg)",
    metaTag: "场景槽位 · 干净白纱 · 柔青草木",
    description: "柔化高光保留婚纱质感，温和压暗草木荧光绿，通透奶油影调。",
    preset: "natural_portrait",
    strengths: {},
    adjustments: {
      color: {
        exposure: 0.18,
        contrast: -0.06,
        highlights: -0.32,
        shadows: 0.24,
        temperature: 0.04,
        hsl: {
          green: { hue: -24, saturation: -0.38, lightness: -0.08, saturation_limit: 1 },
          yellow: { hue: -12, saturation: -0.22, lightness: 0.06, saturation_limit: 1 },
        },
      },
    },
  },
  {
    id: "official-combo-backlit-warm",
    name: "落日逆光写真 · Backlit Combo",
    kind: "combo",
    scopes: ["portrait.skin", "scene.tone_color", "scene.lighting_backdrop"],
    tags: ["组合", "逆光", "暖阳"],
    category: "一键组合",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(1.05) contrast(1.04) saturate(1.12) sepia(0.09)",
    metaTag: "人物 + 场景组合 · 独立双滑块可调",
    description: "一键展开人物通透精修 + 暖阳夕阳重打光场景双槽位，互不锁死。",
    preset: "backlit_warm",
    strengths: {
      skin_smoothing: 0.26,
      preserve_texture: 0.94,
      blemish_removal: 0.5,
      dodge_burn: 0.42,
      warmth_shift: 0.14,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    adjustments: {
      color: {
        exposure: 0.12,
        highlights: -0.36,
        shadows: 0.28,
        temperature: 0.18,
        vibrance: 0.16,
      },
      relight: { preset: "warm_sunset", strength: 36, warmth: 24, shadow_lift: 18, preserve_background: 82 },
    },
  },
];

const utf8ToBase64Url = (str: string): string => {
  const bytes = new TextEncoder().encode(str);
  let binary = "";
  bytes.forEach((b) => {
    binary += String.fromCharCode(b);
  });
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};

const base64UrlToUtf8 = (b64url: string): string => {
  let b64 = b64url.replace(/-/g, "+").replace(/_/g, "/");
  while (b64.length % 4) b64 += "=";
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new TextDecoder().decode(bytes);
};

export function toPc2PresetData(item: PresetItem): Pc2PresetData {
  return {
    ...item.pc2,
    kind: item.kind || "combo",
    name: item.name,
    category: item.category || "社区分享",
    description: item.description || item.metaTag || "",
    tags: item.tags || [],
    author: item.pc2?.author ?? {
      name: item.author || "Portrait Craft Community",
      license: item.source === "official" ? "CC0-1.0" : null,
    },
    scopes: item.scopes?.length
      ? item.scopes
      : item.kind === "scene"
        ? ["scene.tone_color"]
        : ["portrait.skin"],
    default_strength: item.pc2?.default_strength ?? 1.0,
    child_safe: Boolean(item.childSafe || item.preset === "child_safe"),
    strengths: item.strengths || {},
    adjustments: item.adjustments || {},
  };
}

function toPresetCard(data: Pc2PresetData, id: string): PresetItem {
  return {
    id,
    name: data.name,
    kind: data.kind,
    scopes: data.scopes,
    childSafe: data.child_safe,
    tags: data.tags,
    category: data.category,
    description: data.description,
    source: "community",
    author: data.author.name,
    preset: data.child_safe ? "child_safe" : "natural_portrait",
    strengths: data.strengths,
    adjustments: data.adjustments,
    pc2: data,
  };
}

/** Legacy synchronous PC1 encoder kept for backward compatibility. */
export const encodeShareCode = (
  item: Pick<PresetItem, "name" | "category" | "description" | "metaTag" | "preset" | "strengths" | "adjustments">,
): string => {
  const compact: Record<string, unknown> = {
    v: 1,
    n: String(item.name || "未命名预设").slice(0, 48),
    c: String(item.category || "商业精修").slice(0, 24),
    d: String(item.description || item.metaTag || "").slice(0, 140),
    p: String(item.preset || "commercial_portrait"),
    s: item.strengths && typeof item.strengths === "object" ? item.strengths : {},
  };
  if (item.adjustments && typeof item.adjustments === "object") {
    compact.a = item.adjustments;
  }
  return `PC1-${utf8ToBase64Url(JSON.stringify(compact))}`;
};

export const buildRecipeBundleJson = (item: PresetItem): string => {
  const recipe: Record<string, unknown> = {
    version: 1,
    preset: item.preset || "commercial_portrait",
    strength_overrides: item.strengths || {},
  };
  if (item.adjustments) recipe.adjustments = item.adjustments;
  return JSON.stringify(
    {
      kind: "portrait-craft.preset-library",
      version: 1,
      includes_local_masks: false,
      presets: [
        {
          name: item.name || "Imported Preset",
          category: item.category || "商业精修",
          favorite: false,
          recipe,
        },
      ],
    },
    null,
    2,
  );
};

export const downloadPresetJsonFile = (item: PresetItem): void => {
  const blob = new Blob([buildRecipeBundleJson(item)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const safeName = (item.name || "portrait-craft-preset")
    .replace(/[\\/:*?"<>|\s]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
    .toLowerCase();
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeName || "preset"}.portrait-craft.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
};

export const buildShareUrl = (code: string): string =>
  `${window.location.origin}${window.location.pathname}?preset=${encodeURIComponent(code)}#presets`;

function inferKindAndScopes(
  strengths: Record<string, unknown>,
  adjustments?: Record<string, unknown>,
): { kind: PresetKindV2; scopes: string[] } {
  const hasPortrait = Object.keys(strengths).length > 0;
  const hasScene = Boolean(adjustments && Object.keys(adjustments).length > 0);
  const scopes: string[] = [];
  if (hasPortrait) scopes.push("portrait.skin");
  if (hasScene) scopes.push("scene.tone_color");
  if (!scopes.length) scopes.push("portrait.skin");
  const kind: PresetKindV2 = hasPortrait && hasScene ? "combo" : hasScene ? "scene" : "portrait";
  return { kind, scopes };
}

const PRESET_JSON_START = /^(?:```(?:json)?\s*)?\{/i;

/** Async parser supporting PC2- (zlib), PC1-, deep links, .pcpreset v2 JSON, and legacy v1 JSON. */
export async function parsePresetInputAsync(rawInput: string): Promise<PresetItem> {
  const trimmed = String(rawInput || "").trim();
  if (!trimmed) throw new Error("请输入分享码（PC2-/PC1-）、分享链接或 .pcpreset / .json 配方。");

  if (!PRESET_JSON_START.test(trimmed) && /PC2-[A-Za-z0-9_-]{12,}/.test(trimmed)) {
    return toPresetCard(await decodePc2ShareCode(trimmed), `decoded-v2-${Date.now()}`);
  }
  return parsePresetInput(trimmed);
}

/** Synchronous parser for PC1-, .pcpreset v2 JSON, and legacy v1 JSON. */
export const parsePresetInput = (rawInput: string): PresetItem => {
  const trimmed = String(rawInput || "").trim();
  if (!trimmed) throw new Error("请输入分享码（PC2- / PC1-）、分享链接或 JSON 配方。");

  let token: string | null = null;
  if (/^(?:https?|portraitcraft):\/\//i.test(trimmed)) {
    try {
      const url = new URL(trimmed);
      const qp = url.searchParams.get("code") || url.searchParams.get("preset");
      if (qp && qp.startsWith("PC1-")) token = qp.trim();
    } catch {
      // fallthrough
    }
  }
  if (!token && !PRESET_JSON_START.test(trimmed)) {
    const m = trimmed.match(/PC1-[A-Za-z0-9_-]{12,}/);
    if (m) token = m[0];
  }
  if (token) {
    const data = JSON.parse(base64UrlToUtf8(token.slice(4))) as Record<string, unknown>;
    if (!data || data.v !== 1 || typeof data.p !== "string") {
      throw new Error("分享码格式无效或版本不受支持。");
    }
    const strengths = (data.s && typeof data.s === "object" ? data.s : {}) as Record<string, number | boolean | string>;
    const adjustments = data.a && typeof data.a === "object" ? (data.a as Record<string, unknown>) : undefined;
    const inferred = inferKindAndScopes(strengths, adjustments);
    return {
      id: `decoded-${Date.now()}`,
      name: String(data.n || "分享预设").slice(0, 48),
      kind: inferred.kind,
      scopes: inferred.scopes,
      childSafe: data.p === "child_safe",
      category: String(data.c || "商业精修").slice(0, 24),
      source: "community",
      author: "shared",
      preset: data.p,
      strengths,
      adjustments,
    };
  }

  const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
  if (!jsonMatch) throw new Error("未识别到有效的 PC2-/PC1- 分享码或 JSON 配方。");
  const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;

  // Native `.pcpreset` v2 JSON
  if (parsed.schema === "portrait-craft.preset" && parsed.version === 2) {
    const payload = presetRecord(parsed.payload) ?? {};
    const kindRaw = String(parsed.kind || "scene");
    const kind: PresetKindV2 =
      kindRaw === "portrait" || kindRaw === "scene" || kindRaw === "combo" || kindRaw === "modifier"
        ? kindRaw
        : "scene";
    const rawAuthor = presetRecord(parsed.author) ?? {};
    return toPresetCard({
      name: String(parsed.name || "开放预设").slice(0, 60),
      kind,
      scopes: Array.isArray(parsed.scopes) ? parsed.scopes.map(String) : ["scene.tone_color"],
      child_safe: Boolean(parsed.child_safe),
      tags: Array.isArray(parsed.tags) ? parsed.tags.map(String) : [],
      category: String(parsed.category || "社区分享").slice(0, 40),
      description: String(parsed.description || ""),
      author: {
        name: String(rawAuthor.name || "local"),
        url: typeof rawAuthor.url === "string" && rawAuthor.url.startsWith("https://")
          ? rawAuthor.url : undefined,
        license: typeof rawAuthor.license === "string" ? rawAuthor.license : null,
      },
      default_strength: typeof parsed.default_strength === "number" ? parsed.default_strength : 1,
      strengths: (presetRecord(payload.strengths) ?? {}) as Record<string, number | boolean | string>,
      adjustments: presetRecord(payload.adjustments) ?? {},
      role_profiles: presetRecord(parsed.role_profiles),
      combo_refs: presetRecord(parsed.combo_refs),
      lut_bundle: presetRecord(payload.lut_bundle),
    }, String(parsed.id || `pcpreset-${Date.now()}`));
  }

  if (parsed.kind === "portrait-craft.preset-library" && Array.isArray(parsed.presets) && parsed.presets.length > 0) {
    const first = parsed.presets[0] as Record<string, unknown>;
    const rec = (first.recipe || {}) as Record<string, unknown>;
    const strengths = (rec.strength_overrides || rec.strengths || {}) as Record<string, number | boolean | string>;
    const adjustments = rec.adjustments as Record<string, unknown> | undefined;
    const inferred = inferKindAndScopes(strengths, adjustments);
    return {
      id: `json-${Date.now()}`,
      name: String(first.name || "导入预设").slice(0, 48),
      kind: inferred.kind,
      scopes: inferred.scopes,
      category: String(first.category || "商业精修").slice(0, 24),
      source: "community",
      author: "local",
      preset: String(rec.preset || "commercial_portrait"),
      strengths,
      adjustments,
    };
  }

  const singleStrengths = (parsed.strength_overrides || parsed.strengths || null) as Record<
    string,
    number | boolean | string
  > | null;
  if (typeof parsed.preset === "string" || singleStrengths) {
    const strengths = singleStrengths || {};
    const adjustments = parsed.adjustments as Record<string, unknown> | undefined;
    const inferred = inferKindAndScopes(strengths, adjustments);
    return {
      id: `json-${Date.now()}`,
      name: String(parsed.name || parsed.display_name || "自定义配方").slice(0, 48),
      kind: inferred.kind,
      scopes: inferred.scopes,
      category: String(parsed.category || "商业精修").slice(0, 24),
      source: "community",
      author: "local",
      preset: String(parsed.preset || "commercial_portrait"),
      strengths,
      adjustments,
    };
  }
  throw new Error("JSON 缺少 preset / payload 或 strengths 字段。");
};

export const getTopStrengthEntries = (
  strengths: Record<string, number | boolean | string>,
  limit = 6,
): [string, number][] => {
  const priority = [
    "preserve_texture",
    "skin_smoothing",
    "skin_whitening",
    "blemish_removal",
    "skin_tone_unify",
    "jaw_slim",
    "dodge_burn",
    "shine_removal",
    "warmth_shift",
  ];
  const items: [string, number][] = [];
  for (const key of priority) {
    const val = strengths[key];
    if (typeof val === "number" && val !== 0) items.push([key, val]);
    if (items.length >= limit) break;
  }
  return items;
};

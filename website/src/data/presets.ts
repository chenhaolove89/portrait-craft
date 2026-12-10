export interface PresetItem {
  id: string;
  name: string;
  category: string;
  source: "official" | "community";
  author: string;
  cover?: string;
  coverFilter?: string;
  previewImage?: string;
  metaTag?: string;
  description?: string;
  preset: string;
  strengths: Record<string, number | boolean>;
  adjustments?: Record<string, unknown>;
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
};

export const OFFICIAL_PRESETS: PresetItem[] = [
  {
    id: "official-commercial",
    name: "商业旗舰 · Commercial",
    category: "商业精修",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(1.04) contrast(1.05) saturate(1.02)",
    metaTag: "毛孔保留 95% · 商业棚拍",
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
    id: "official-studio",
    name: "影棚高定 · Studio",
    category: "商业精修",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(0.98) contrast(1.1) saturate(0.9) sepia(0.05)",
    metaTag: "毛孔保留 97% · 杂志骨相",
    preset: "studio_portrait",
    strengths: {
      skin_smoothing: 0.14,
      skin_whitening: 0.46,
      skin_tone_unify: 0.58,
      preserve_texture: 0.97,
      blemish_removal: 0.36,
      jaw_slim: 0.18,
      allow_liquify: false,
      allow_face_reshape: true,
    },
  },
  {
    id: "official-cool-glow",
    name: "清透冷白 · Cool Glow",
    category: "影棚氛围",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-idphoto.jpg",
    coverFilter: "brightness(1.06) contrast(1.03) saturate(0.95) hue-rotate(4deg)",
    metaTag: "毛孔保留 92% · 证件形象",
    preset: "cool_glow_portrait",
    strengths: {
      skin_smoothing: 0.28,
      skin_whitening: 0.68,
      skin_tone_unify: 0.72,
      preserve_texture: 0.92,
      blemish_removal: 0.55,
      warmth_shift: -0.08,
      allow_liquify: false,
      allow_face_reshape: false,
    },
  },
  {
    id: "official-natural",
    name: "原生质感 · Natural",
    category: "原生自然",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(1.01) contrast(1.01) saturate(0.96)",
    metaTag: "毛孔保留 94% · 纪实自然",
    preset: "natural_portrait",
    strengths: {
      skin_smoothing: 0.2,
      preserve_texture: 0.94,
      blemish_removal: 0.48,
      under_eye_cleanup: 0.24,
      shine_removal: 0.3,
      allow_liquify: false,
      allow_face_reshape: false,
    },
  },
  {
    id: "official-backlit",
    name: "暖阳逆光 · Backlit Warm",
    category: "影棚氛围",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(1.05) contrast(1.04) saturate(1.12) sepia(0.09)",
    metaTag: "毛孔保留 94% · 落日外景",
    preset: "backlit_warm",
    strengths: {
      skin_smoothing: 0.26,
      preserve_texture: 0.94,
      blemish_removal: 0.5,
      dodge_burn: 0.46,
      warmth_shift: 0.18,
      allow_liquify: false,
      allow_face_reshape: false,
    },
  },
  {
    id: "official-child-safe",
    name: "幼童柔护 · Child Safe",
    category: "儿童安全",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-child.jpg",
    coverFilter: "brightness(1.03) contrast(1.02) saturate(1.02)",
    metaTag: "毛孔保留 96% · 液化锁定",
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

export const encodeShareCode = (item: Pick<PresetItem, "name" | "category" | "description" | "metaTag" | "preset" | "strengths" | "adjustments">): string => {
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
    2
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

export const parsePresetInput = (rawInput: string): PresetItem => {
  const trimmed = String(rawInput || "").trim();
  if (!trimmed) throw new Error("请输入分享码（PC1-…）、分享链接或 JSON 配方。");

  let token: string | null = null;
  if (/^https?:\/\//i.test(trimmed)) {
    try {
      const qp = new URL(trimmed).searchParams.get("preset");
      if (qp && qp.startsWith("PC1-")) token = qp.trim();
    } catch {
      // fallthrough
    }
  }
  if (!token) {
    const m = trimmed.match(/PC1-[A-Za-z0-9_-]{12,}/);
    if (m) token = m[0];
  }
  if (token) {
    const data = JSON.parse(base64UrlToUtf8(token.slice(4))) as Record<string, unknown>;
    if (!data || data.v !== 1 || typeof data.p !== "string") {
      throw new Error("分享码格式无效或版本不受支持。");
    }
    return {
      id: `decoded-${Date.now()}`,
      name: String(data.n || "分享预设").slice(0, 48),
      category: String(data.c || "商业精修").slice(0, 24),
      source: "community",
      author: "shared",
      preset: data.p,
      strengths: (data.s && typeof data.s === "object" ? data.s : {}) as Record<string, number | boolean>,
      adjustments: data.a && typeof data.a === "object" ? (data.a as Record<string, unknown>) : undefined,
    };
  }

  const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
  if (!jsonMatch) throw new Error("未识别到有效的 PC1- 分享码或 JSON 配方。");
  const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;

  if (parsed.kind === "portrait-craft.preset-library" && Array.isArray(parsed.presets) && parsed.presets.length > 0) {
    const first = parsed.presets[0] as Record<string, unknown>;
    const rec = (first.recipe || {}) as Record<string, unknown>;
    return {
      id: `json-${Date.now()}`,
      name: String(first.name || "导入预设").slice(0, 48),
      category: String(first.category || "商业精修").slice(0, 24),
      source: "community",
      author: "local",
      preset: String(rec.preset || "commercial_portrait"),
      strengths: ((rec.strength_overrides || rec.strengths || {}) as Record<string, number | boolean>),
      adjustments: rec.adjustments as Record<string, unknown> | undefined,
    };
  }

  const singleStrengths = (parsed.strength_overrides || parsed.strengths || null) as Record<string, number | boolean> | null;
  if (typeof parsed.preset === "string" || singleStrengths) {
    return {
      id: `json-${Date.now()}`,
      name: String(parsed.name || parsed.display_name || "自定义配方").slice(0, 48),
      category: String(parsed.category || "商业精修").slice(0, 24),
      source: "community",
      author: "local",
      preset: String(parsed.preset || "commercial_portrait"),
      strengths: singleStrengths || {},
      adjustments: parsed.adjustments as Record<string, unknown> | undefined,
    };
  }
  throw new Error("JSON 缺少 preset 或 strengths 字段。");
};

export const getTopStrengthEntries = (strengths: Record<string, number | boolean>, limit = 6): [string, number][] => {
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

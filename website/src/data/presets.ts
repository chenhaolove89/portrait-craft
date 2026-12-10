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
  {
    id: "official-portrait-korean-glass",
    name: "韩系水光淡颜 · Korean Glass",
    kind: "portrait",
    scopes: ["portrait.skin", "portrait.wrinkle_detail", "portrait.makeup", "portrait.face_reshape"],
    tags: ["人物", "韩系", "水光肌"],
    category: "商业精修",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(1.06) contrast(0.98) saturate(1.03)",
    metaTag: "人物槽位 · 水光提亮 · 浅豆沙淡妆",
    description: "柔嫩水光肌与微卧蚕清透淡妆，减龄无粉感，可自由叠加白棚或奶油场景。",
    preset: "cool_glow_portrait",
    strengths: {
      skin_smoothing: 0.28,
      neutral_gray: 0.36,
      skin_whitening: 0.44,
      skin_tone_unify: 0.54,
      preserve_texture: 0.93,
      blemish_removal: 0.56,
      dewy_skin_highlight: 0.32,
      lipstick: 0.24,
      lipstick_shade: "bean_paste",
      lipstick_finish: "gloss",
      blush: 0.2,
      blush_shade: "peach",
      jaw_slim: 0.16,
      allow_face_reshape: true,
      allow_liquify: false,
    },
  },
  {
    id: "official-portrait-xiuhe-bridal",
    name: "秀禾国风新娘 · Xiuhe Bridal",
    kind: "portrait",
    scopes: ["portrait.skin", "portrait.wrinkle_detail", "portrait.makeup", "portrait.clothing"],
    tags: ["人物", "秀禾", "新娘"],
    category: "商业精修",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(1.03) contrast(1.06) saturate(1.08)",
    metaTag: "人物槽位 · 正红绸缎唇 · 礼服去皱",
    description: "中式大婚专属人像：瓷白匀肤、端庄眉眼立体度、手部与颈纹修饰、礼服去皱。",
    preset: "studio_portrait",
    strengths: {
      skin_smoothing: 0.32,
      neutral_gray: 0.44,
      skin_whitening: 0.46,
      skin_tone_unify: 0.62,
      preserve_texture: 0.94,
      blemish_removal: 0.62,
      lipstick: 0.46,
      lipstick_shade: "crimson",
      lipstick_finish: "satin",
      hand_beautify: 0.36,
      clothing_dewrinkle: 0.38,
      allow_face_reshape: true,
      allow_liquify: false,
    },
  },
  {
    id: "official-portrait-hk-bone",
    name: "港风骨相氛围 · HK Editorial",
    kind: "portrait",
    scopes: ["portrait.skin", "portrait.wrinkle_detail", "portrait.makeup"],
    tags: ["人物", "港风", "骨相"],
    category: "原生自然",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(0.99) contrast(1.1) saturate(1.06) sepia(0.08)",
    metaTag: "人物槽位 · 95% 真实肌理 · 哑光砖红唇",
    description: "保留真实皮肤纹理与自然特征，强化浓眉深邃立体感、丰盈发丝与复古哑光唇。",
    preset: "natural_portrait",
    strengths: {
      skin_smoothing: 0.18,
      neutral_gray: 0.34,
      skin_tone_unify: 0.46,
      preserve_texture: 0.95,
      dodge_burn: 0.44,
      eyebrow_detail: 0.34,
      lipstick: 0.42,
      lipstick_shade: "brick_red",
      lipstick_finish: "matte",
      hair_volume: 0.26,
      allow_face_reshape: false,
      allow_liquify: false,
    },
  },
  {
    id: "official-scene-fuji-nc",
    name: "富士 NC 负片 · Classic Neg",
    kind: "scene",
    scopes: ["scene.tone_color", "scene.hsl_grading", "scene.detail_effects"],
    tags: ["场景", "富士NC", "胶片"],
    category: "场景色彩",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(0.98) contrast(1.14) saturate(0.92) hue-rotate(-5deg)",
    metaTag: "场景槽位 · 青硬冷绿暗调 · 街拍胶片",
    description: "富士 Classic Neg 标志性高反差暖红肤调与青绿阴影分离，适合扫街与复古人像。",
    preset: "natural_portrait",
    strengths: {},
    adjustments: {
      color: {
        exposure: 0.02,
        contrast: 0.18,
        highlights: -0.24,
        shadows: 0.08,
        blacks: -0.06,
        temperature: 0.04,
        saturation: -0.08,
        hsl: {
          red: { hue: 6, saturation: 0.12, lightness: -0.04, saturation_limit: 0.8 },
          green: { hue: 24, saturation: -0.22, lightness: -0.14, saturation_limit: 0.72 },
        },
      },
      detail: { clarity: 0.06, sharpening: 0.09, grain: 0.16 },
    },
  },
  {
    id: "official-scene-kodak-portra",
    name: "柯达 Portra 暖金 · Portra 400",
    kind: "scene",
    scopes: ["scene.tone_color", "scene.hsl_grading", "scene.detail_effects"],
    tags: ["场景", "柯达", "Portra"],
    category: "场景色彩",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(1.03) contrast(1.05) saturate(0.96) sepia(0.12)",
    metaTag: "场景槽位 · 奶油胶片黑位 · 暖金肤色",
    description: "经典人像负片 Portra 400 质感：暖金肤色过渡、柔和黑位灰阶与有机银盐颗粒。",
    preset: "natural_portrait",
    strengths: {},
    adjustments: {
      color: {
        exposure: 0.04,
        contrast: 0.06,
        highlights: -0.18,
        shadows: 0.14,
        blacks: 0.12,
        temperature: 0.09,
        tint: 0.03,
        saturation: -0.06,
      },
      vignette_amount: -14,
      detail: { clarity: 0.04, sharpening: 0.08, grain: 0.15 },
    },
  },
  {
    id: "official-scene-xiuhe-crimson",
    name: "中式秀禾朱砂红 · Crimson Heritage",
    kind: "scene",
    scopes: ["scene.tone_color", "scene.hsl_grading", "scene.detail_effects"],
    tags: ["场景", "国风", "朱砂红"],
    category: "场景色彩",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(1.01) contrast(1.08) saturate(1.1) sepia(0.06)",
    metaTag: "场景槽位 · 宫廷朱砂红 · 去室内杂黄",
    description: "将刺眼荧光红收稳为高级宫廷朱砂红，金绣温润立体，人物皮肤保持莹白通透。",
    preset: "natural_portrait",
    strengths: {},
    adjustments: {
      color: {
        exposure: 0.04,
        contrast: 0.08,
        highlights: -0.22,
        shadows: 0.18,
        temperature: 0.04,
        hsl: {
          red: { hue: -6, saturation: 0.12, lightness: -0.1, saturation_limit: 0.8 },
          yellow: { hue: -12, saturation: -0.1, lightness: -0.02, saturation_limit: 0.76 },
        },
      },
      vignette_amount: -14,
      detail: { sharpening: 0.09, noise_reduction: 0.08 },
    },
  },
  {
    id: "official-scene-night-flash-hk",
    name: "港风闪光夜景 · HK Night Flash",
    kind: "scene",
    scopes: ["scene.tone_color", "scene.hsl_grading", "scene.lighting_backdrop", "scene.detail_effects"],
    tags: ["场景", "夜景", "闪光灯"],
    category: "影棚氛围",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(0.95) contrast(1.18) saturate(1.06) hue-rotate(-6deg)",
    metaTag: "场景槽位 · 胶片直闪 · 夜景降噪",
    description: "模拟 90 年代胶片直闪质感：主体清亮立体、背景沉稳压暗并带复古暗角颗粒。",
    preset: "vivid_portrait",
    strengths: {},
    adjustments: {
      color: {
        exposure: -0.02,
        contrast: 0.22,
        highlights: -0.22,
        whites: 0.12,
        blacks: -0.12,
        temperature: 0.04,
      },
      vignette_amount: -26,
      detail: { sharpening: 0.1, noise_reduction: 0.18, grain: 0.18 },
    },
  },
  {
    id: "official-combo-korean-white-studio",
    name: "韩系极简白棚 · Korean White Studio",
    kind: "combo",
    scopes: ["portrait.skin", "portrait.makeup", "scene.tone_color", "scene.lighting_backdrop"],
    tags: ["组合", "韩系", "白棚"],
    category: "一键组合",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(1.08) contrast(0.99) saturate(1.02)",
    metaTag: "人物 + 场景组合 · 水光肌 + 纯白高调",
    description: "一键装配韩系水光淡颜与纯白高调影棚光效，适合室内轻写真与形象照。",
    preset: "cool_glow_portrait",
    strengths: {
      skin_smoothing: 0.28,
      neutral_gray: 0.36,
      skin_whitening: 0.44,
      preserve_texture: 0.93,
      dewy_skin_highlight: 0.32,
      allow_face_reshape: true,
      allow_liquify: false,
    },
    adjustments: {
      color: {
        exposure: 0.1,
        contrast: -0.06,
        highlights: -0.22,
        shadows: 0.22,
        whites: 0.08,
      },
    },
  },
  {
    id: "official-combo-xiuhe-grand",
    name: "中式秀禾大婚 · Xiuhe Grand",
    kind: "combo",
    scopes: ["portrait.skin", "portrait.makeup", "portrait.clothing", "scene.tone_color", "scene.hsl_grading"],
    tags: ["组合", "秀禾", "中式婚礼"],
    category: "一键组合",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-studio.jpg",
    coverFilter: "brightness(1.02) contrast(1.08) saturate(1.12)",
    metaTag: "人物 + 场景组合 · 秀禾新娘 + 朱砂红",
    description: "一键装配秀禾国风新娘人像与宫廷朱砂红场景色调，接亲与中式礼服即点即出。",
    preset: "studio_portrait",
    strengths: {
      skin_smoothing: 0.32,
      neutral_gray: 0.44,
      skin_whitening: 0.46,
      preserve_texture: 0.94,
      lipstick: 0.46,
      lipstick_shade: "crimson",
      clothing_dewrinkle: 0.38,
      allow_face_reshape: true,
      allow_liquify: false,
    },
    adjustments: {
      color: {
        exposure: 0.04,
        contrast: 0.08,
        highlights: -0.22,
        shadows: 0.18,
        hsl: {
          red: { hue: -6, saturation: 0.12, lightness: -0.1, saturation_limit: 0.8 },
        },
      },
      vignette_amount: -14,
    },
  },
  {
    id: "official-combo-wong-kar-wai",
    name: "王家卫复古港风 · Vintage HK Cinema",
    kind: "combo",
    scopes: ["portrait.skin", "portrait.makeup", "scene.tone_color", "scene.hsl_grading", "scene.detail_effects"],
    tags: ["组合", "港风", "电影感"],
    category: "一键组合",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(0.97) contrast(1.12) saturate(1.08) sepia(0.14)",
    metaTag: "人物 + 场景组合 · 港风骨相 + 青琥珀电影",
    description: "一键装配港风骨相浓眉红唇与 90 年代青绿琥珀电影色，氛围张力拉满。",
    preset: "vivid_portrait",
    strengths: {
      skin_smoothing: 0.18,
      neutral_gray: 0.34,
      preserve_texture: 0.95,
      dodge_burn: 0.44,
      lipstick: 0.42,
      lipstick_shade: "brick_red",
      lipstick_finish: "matte",
      allow_face_reshape: false,
      allow_liquify: false,
    },
    adjustments: {
      color: {
        exposure: -0.02,
        contrast: 0.12,
        highlights: -0.2,
        shadows: 0.12,
        temperature: 0.08,
        tint: -0.03,
      },
      vignette_amount: -22,
      detail: { grain: 0.18 },
    },
  },
  {
    id: "official-combo-seaside-blue",
    name: "海边蓝调写真 · Seaside Blue Hour",
    kind: "combo",
    scopes: ["portrait.skin", "scene.tone_color", "scene.hsl_grading", "scene.lighting_backdrop"],
    tags: ["组合", "海边", "蓝调"],
    category: "一键组合",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-idphoto.jpg",
    coverFilter: "brightness(1.04) contrast(1.04) saturate(1.06) hue-rotate(-8deg)",
    metaTag: "人物 + 场景组合 · 清透白皙 + 海边蓝调",
    description: "蔚蓝海景日落色调搭配主体独立暖白补光，海边蓝调时刻人像绝不发青发暗。",
    preset: "cool_glow_portrait",
    strengths: {
      skin_smoothing: 0.26,
      neutral_gray: 0.32,
      skin_whitening: 0.34,
      preserve_texture: 0.94,
      allow_face_reshape: false,
      allow_liquify: false,
    },
    adjustments: {
      color: {
        exposure: 0.06,
        highlights: -0.24,
        shadows: 0.24,
        temperature: -0.08,
        vibrance: 0.12,
        hsl: {
          aqua: { hue: -6, saturation: 0.16, lightness: 0.04, saturation_limit: 0.8 },
          blue: { hue: -6, saturation: 0.18, lightness: -0.04, saturation_limit: 0.8 },
        },
      },
    },
  },
  {
    id: "official-combo-dunhuang-mural",
    name: "敦煌国风华彩 · Dunhuang Mural",
    kind: "combo",
    scopes: ["portrait.skin", "portrait.makeup", "scene.tone_color", "scene.hsl_grading", "scene.lighting_backdrop"],
    tags: ["组合", "敦煌", "国风"],
    category: "一键组合",
    source: "official",
    author: "Portrait Craft",
    cover: "./assets/portrait-backlit.jpg",
    coverFilter: "brightness(1.01) contrast(1.09) saturate(1.12) sepia(0.18)",
    metaTag: "人物 + 场景组合 · 石青石绿 + 流沙暖金",
    description: "敦煌大漠与古风飞天专色：石青暗调撞流沙暖金，人物端庄明艳不脏肤。",
    preset: "backlit_warm",
    strengths: {
      skin_smoothing: 0.3,
      neutral_gray: 0.42,
      preserve_texture: 0.94,
      lipstick: 0.44,
      lipstick_shade: "crimson",
      allow_face_reshape: true,
      allow_liquify: false,
    },
    adjustments: {
      color: {
        exposure: 0.02,
        contrast: 0.1,
        highlights: -0.24,
        shadows: 0.18,
        temperature: 0.14,
        vibrance: 0.1,
      },
      vignette_amount: -18,
      detail: { grain: 0.1 },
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

/** Offline fallback built-in portrait presets used before backend hydration completes. */

import type { PresetConfig, RetouchStrengths } from "../types/api";
import { ZERO_EXTENDED_STRENGTHS } from "./parameterRegistry";

interface FallbackPresetSpec {
  name: string;
  display_name: string;
  description: string;
  look?: "natural" | "vivid";
  child_safe?: boolean;
  strengths: Partial<RetouchStrengths>;
}

const DEFAULT_FALLBACK_STRENGTHS: RetouchStrengths = {
  ...ZERO_EXTENDED_STRENGTHS,
  skin_smoothing: 0.2,
  blemish_removal: 0.45,
  under_eye_cleanup: 0.2,
  dodge_burn: 0.22,
  warmth_shift: 0.05,
  highlight_recovery: 0.25,
  shadow_lift: 0.2,
  preserve_texture: 0.95,
  allow_liquify: false,
  allow_face_reshape: false,
};

function buildPreset(spec: FallbackPresetSpec): PresetConfig {
  return {
    name: spec.name,
    display_name: spec.display_name,
    description: spec.description,
    strengths: {
      ...DEFAULT_FALLBACK_STRENGTHS,
      ...spec.strengths,
    },
    look: spec.look ?? "natural",
    child_safe: spec.child_safe ?? false,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  };
}

export const FALLBACK_PRESETS: PresetConfig[] = [
  buildPreset({
    name: "cool_glow_portrait",
    display_name: "Cool Glow Portrait",
    description: "清透冷白肤调，提亮面部暗影并净澈背景冷蓝层次，适合室内棚拍与气质写真。",
    look: "vivid",
    strengths: {
      skin_smoothing: 0.28, blemish_removal: 0.6, under_eye_cleanup: 0.26, dodge_burn: 0.52,
      warmth_shift: 0.12, highlight_recovery: 0.25, shadow_lift: 0.28, preserve_texture: 0.96,
      neutral_gray: 0.32, skin_whitening: 0.25, skin_tone_unify: 0.34, shine_removal: 0.38,
      eye_bag_removal: 0.36, nasolabial_fold: 0.32, fine_wrinkle_removal: 0.34, smile_line_sculpt: 0.28,
    },
  }),
  buildPreset({
    name: "vivid_portrait",
    display_name: "Vivid Portrait",
    description: "肤色红润通透，背景层次深邃立体，适合外景人像与旅拍客片。",
    look: "vivid",
    strengths: {
      skin_smoothing: 0.29, blemish_removal: 0.6, under_eye_cleanup: 0.26, dodge_burn: 0.5,
      warmth_shift: 0.14, highlight_recovery: 0.25, shadow_lift: 0.26, preserve_texture: 0.96,
      neutral_gray: 0.34, skin_whitening: 0.25, skin_tone_unify: 0.34, shine_removal: 0.4,
      eye_bag_removal: 0.36, nasolabial_fold: 0.34, fine_wrinkle_removal: 0.36, smile_line_sculpt: 0.3,
    },
  }),
  buildPreset({
    name: "studio_portrait",
    display_name: "Studio Portrait",
    description: "商业棚拍标准精修，均衡融合中性灰磨皮、肤色统一与自然颌线修饰，呈现杂志级质感。",
    strengths: {
      skin_smoothing: 0.14, blemish_removal: 0.36, under_eye_cleanup: 0.32, dodge_burn: 0.32,
      warmth_shift: 0.06, highlight_recovery: 0.26, shadow_lift: 0.22, preserve_texture: 0.97,
      neutral_gray: 0.36, skin_whitening: 0.46, skin_tone_unify: 0.58, shine_removal: 0.44,
      eyeglass_glare_removal: 0.25, eye_bag_removal: 0.42, nasolabial_fold: 0.32,
      fine_wrinkle_removal: 0.38, smile_line_sculpt: 0.24, neck_wrinkle_removal: 0.2,
      hair_shine: 0.14, jaw_slim: 0.18, allow_face_reshape: true, auto_subject_adaptation: true,
    },
  }),
  buildPreset({
    name: "commercial_portrait",
    display_name: "Commercial Glamour",
    description: "旗舰级商业成片方案：全身肤色统一、高保真中性灰磨皮、精致妆容立体度与柔和脸型流畅修饰。",
    strengths: {
      skin_smoothing: 0.38, blemish_removal: 0.6, under_eye_cleanup: 0.28, dodge_burn: 0.3,
      warmth_shift: 0.04, highlight_recovery: 0.16, shadow_lift: 0.22, preserve_texture: 0.93,
      neutral_gray: 0.46, skin_whitening: 0.5, skin_tone_unify: 0.68, body_skin_tone: 0.88,
      body_skin_smoothing: 0.34, body_skin_evenness: 0.46, underarm_cleanup: 0.52,
      clothing_dewrinkle: 0.36, shine_removal: 0.72, eyeglass_glare_removal: 0.45,
      eye_bag_removal: 0.58, nasolabial_fold: 0.42, fine_wrinkle_removal: 0.5,
      smile_line_sculpt: 0.34, double_chin_removal: 0.28, neck_wrinkle_removal: 0.38,
      eye_white: 0.38, eyebrow_detail: 0.16, lip_color: 0.34, blush: 0.18, blush_shade: "peach",
      aegyo_sal: 0.18, contour: 0.22, eye_size: 0.18, jaw_slim: 0.34, cheekbone_slim: 0.22,
      smooth_face_contour: 0.56, smile_lift: 0.3, hair_part_fill: 0.3, hair_shine: 0.2,
      hair_volume: 0.14, allow_face_reshape: true, auto_subject_adaptation: true,
    },
  }),
  buildPreset({
    name: "natural_portrait",
    display_name: "Natural Portrait",
    description: "原生清透质感，轻度淡化眼周倦容与油光，保留真实毛孔与立体骨相。",
    strengths: {
      skin_smoothing: 0.18, blemish_removal: 0.48, under_eye_cleanup: 0.22, dodge_burn: 0.22,
      warmth_shift: 0.07, highlight_recovery: 0.28, shadow_lift: 0.2, preserve_texture: 0.95,
      neutral_gray: 0.2, skin_whitening: 0.18, skin_tone_unify: 0.26, shine_removal: 0.26,
      eye_bag_removal: 0.24, nasolabial_fold: 0.18, fine_wrinkle_removal: 0.22, smile_line_sculpt: 0.16,
    },
  }),
  buildPreset({
    name: "natural_family",
    display_name: "Natural Family",
    description: "自然暖调光影，轻柔修饰瑕疵并完整保留真实肤质，适合家庭纪实与亲子合影。",
    strengths: {
      skin_smoothing: 0.22, blemish_removal: 0.45, under_eye_cleanup: 0.22, dodge_burn: 0.2,
      warmth_shift: 0.08, highlight_recovery: 0.3, shadow_lift: 0.2, preserve_texture: 0.9,
      neutral_gray: 0.18, skin_whitening: 0.14, skin_tone_unify: 0.22, shine_removal: 0.24,
      eye_bag_removal: 0.18, nasolabial_fold: 0.14, fine_wrinkle_removal: 0.18, smile_line_sculpt: 0.12,
    },
  }),
  buildPreset({
    name: "child_safe",
    display_name: "Child Safe",
    description: "儿童专属柔护方案：锁定美型液化并严控磨皮美白上限，守护原生肤质与童真神态。",
    child_safe: true,
    strengths: {
      skin_smoothing: 0.08, blemish_removal: 0.15, under_eye_cleanup: 0.08, dodge_burn: 0.12,
      warmth_shift: 0.05, highlight_recovery: 0.25, shadow_lift: 0.18, preserve_texture: 0.95,
    },
  }),
  buildPreset({
    name: "backlit_warm",
    display_name: "Backlit Warm",
    description: "针对逆光与夕阳场景优化，柔和压回高光、提亮面部暗部，呈现温润通透肤色。",
    strengths: {
      skin_smoothing: 0.24, blemish_removal: 0.45, under_eye_cleanup: 0.28, dodge_burn: 0.25,
      warmth_shift: 0.18, highlight_recovery: 0.45, shadow_lift: 0.42, preserve_texture: 0.88,
      neutral_gray: 0.24, skin_whitening: 0.2, skin_tone_unify: 0.24, shine_removal: 0.25,
      eye_bag_removal: 0.24, nasolabial_fold: 0.18, fine_wrinkle_removal: 0.22, smile_line_sculpt: 0.16,
    },
  }),
  buildPreset({
    name: "bridal_luminous",
    display_name: "Bridal Luminous",
    description: "婚纱清透大片：柔滑白纱高光防过曝、全身冷白匀净肤色与优雅柔光，适合婚礼跟拍与婚纱棚拍。",
    strengths: {
      skin_smoothing: 0.32, blemish_removal: 0.58, under_eye_cleanup: 0.28, dodge_burn: 0.34,
      warmth_shift: 0.02, highlight_recovery: 0.34, shadow_lift: 0.26, preserve_texture: 0.95,
      neutral_gray: 0.42, skin_whitening: 0.42, skin_tone_unify: 0.58, body_skin_tone: 0.68,
      underarm_cleanup: 0.36, clothing_dewrinkle: 0.28, shine_removal: 0.52, eye_bag_removal: 0.44,
      nasolabial_fold: 0.34, fine_wrinkle_removal: 0.4, smile_line_sculpt: 0.26,
      neck_wrinkle_removal: 0.28, eye_white: 0.3, lip_color: 0.24, blush: 0.14, blush_shade: "rose",
      hair_shine: 0.18, auto_subject_adaptation: true,
    },
  }),
  buildPreset({
    name: "korean_studio",
    display_name: "Korean Studio Cream",
    description: "韩系奶油棚拍：柔嫩水光清透肌理、低饱和奶油背景与温柔水蜜桃妆感，适合室内写真与形象照。",
    strengths: {
      skin_smoothing: 0.34, blemish_removal: 0.58, under_eye_cleanup: 0.28, dodge_burn: 0.26,
      warmth_shift: 0.03, highlight_recovery: 0.22, shadow_lift: 0.26, preserve_texture: 0.94,
      neutral_gray: 0.4, skin_whitening: 0.44, skin_tone_unify: 0.56, body_skin_tone: 0.52,
      shine_removal: 0.48, eye_bag_removal: 0.46, nasolabial_fold: 0.34, fine_wrinkle_removal: 0.38,
      smile_line_sculpt: 0.24, eye_white: 0.28, lip_color: 0.28, lipstick_shade: "peach",
      blush: 0.16, blush_shade: "peach", aegyo_sal: 0.14, dewy_skin_highlight: 0.16,
      hair_shine: 0.16, auto_subject_adaptation: true,
    },
  }),
  buildPreset({
    name: "japanese_airy",
    display_name: "Japanese Airy",
    description: "日系空气感：清澈通透高调光影、青蓝暗部微染与柔和胶片颗粒，适合海边、校园与日常小清新。",
    strengths: {
      skin_smoothing: 0.2, blemish_removal: 0.46, under_eye_cleanup: 0.2, dodge_burn: 0.18,
      warmth_shift: -0.02, highlight_recovery: 0.28, shadow_lift: 0.32, preserve_texture: 0.96,
      neutral_gray: 0.24, skin_whitening: 0.24, skin_tone_unify: 0.3, shine_removal: 0.3,
      eye_bag_removal: 0.26, nasolabial_fold: 0.2, fine_wrinkle_removal: 0.22,
      lip_color: 0.14, blush: 0.1, blush_shade: "peach",
    },
  }),
  buildPreset({
    name: "forest_fresh",
    display_name: "Forest Fresh",
    description: "户外森系质感：把刺眼黄绿植被压为高级青墨绿，隔离树荫杂色反光，让人物肤色在林间依然洁净通透。",
    strengths: {
      skin_smoothing: 0.24, blemish_removal: 0.52, under_eye_cleanup: 0.22, dodge_burn: 0.28,
      warmth_shift: 0.06, highlight_recovery: 0.28, shadow_lift: 0.26, preserve_texture: 0.96,
      neutral_gray: 0.3, skin_whitening: 0.28, skin_tone_unify: 0.38, shine_removal: 0.36,
      eye_bag_removal: 0.3, nasolabial_fold: 0.24, fine_wrinkle_removal: 0.26,
      lip_color: 0.18, blush: 0.1, blush_shade: "apricot",
    },
  }),
  buildPreset({
    name: "film_editorial",
    display_name: "Film Editorial 400",
    description: "复古胶片 Portra 质感：暖金肤色层次、微抬黑位胶片灰、细腻电影颗粒与真实骨相毛孔保留。",
    strengths: {
      skin_smoothing: 0.18, blemish_removal: 0.46, under_eye_cleanup: 0.18, dodge_burn: 0.3,
      warmth_shift: 0.1, highlight_recovery: 0.32, shadow_lift: 0.2, preserve_texture: 0.97,
      neutral_gray: 0.26, skin_whitening: 0.12, skin_tone_unify: 0.28, shine_removal: 0.34,
      eye_bag_removal: 0.26, nasolabial_fold: 0.18, fine_wrinkle_removal: 0.2, lip_color: 0.16,
    },
  }),
  buildPreset({
    name: "vintage_hk",
    display_name: "Vintage HK Cinema",
    description: "90 年代港风电影：青绿胶片暗调、琥珀暖光、丝绒明艳唇妆与迷人暗角氛围，适合复古街拍与情绪大片。",
    look: "vivid",
    strengths: {
      skin_smoothing: 0.24, blemish_removal: 0.52, under_eye_cleanup: 0.22, dodge_burn: 0.36,
      warmth_shift: 0.08, highlight_recovery: 0.26, shadow_lift: 0.18, preserve_texture: 0.95,
      neutral_gray: 0.32, skin_whitening: 0.16, skin_tone_unify: 0.34, shine_removal: 0.4,
      eye_bag_removal: 0.32, nasolabial_fold: 0.24, fine_wrinkle_removal: 0.28,
      lip_color: 0.36, lipstick_shade: "brick_red", lipstick_finish: "matte",
      eyebrow_detail: 0.16, contour: 0.16,
    },
  }),
  buildPreset({
    name: "night_neon_portrait",
    display_name: "Night Neon Portrait",
    description: "夜景氛围人像：主动高感降噪与智能柔光面部补亮，压稳街灯高光并强化霓虹冷暖层次，告别夜景发脏发灰。",
    look: "vivid",
    strengths: {
      skin_smoothing: 0.28, blemish_removal: 0.5, under_eye_cleanup: 0.26, dodge_burn: 0.36,
      warmth_shift: 0.06, highlight_recovery: 0.38, shadow_lift: 0.34, preserve_texture: 0.94,
      neutral_gray: 0.36, skin_whitening: 0.26, skin_tone_unify: 0.42, shine_removal: 0.48,
      eye_bag_removal: 0.38, nasolabial_fold: 0.28, fine_wrinkle_removal: 0.3,
      eye_white: 0.24, lip_color: 0.26, auto_subject_adaptation: true,
    },
  }),
  buildPreset({
    name: "monochrome_editorial",
    display_name: "Monochrome Editorial",
    description: "高级质感黑白：雕塑级银盐灰阶层次与柔和暗角，完整保留人物神态、光影骨相与肌肤微纹理。",
    strengths: {
      skin_smoothing: 0.16, blemish_removal: 0.44, under_eye_cleanup: 0.18, dodge_burn: 0.42,
      warmth_shift: 0, highlight_recovery: 0.24, shadow_lift: 0.16, preserve_texture: 0.98,
      neutral_gray: 0.28, skin_whitening: 0.06, skin_tone_unify: 0.2, shine_removal: 0.38,
      eye_bag_removal: 0.28, nasolabial_fold: 0.18, fine_wrinkle_removal: 0.18,
    },
  }),
];

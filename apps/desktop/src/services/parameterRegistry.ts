/**
 * Single source of truth for Portrait Craft desktop retouch parameters:
 * slider metadata, enum swatches, child-safe bounds, sync field groups,
 * geometry field alignment with backend `core/models.py`, and defaults normalization.
 */

import type {
  BlushShade,
  CatchlightStyle,
  ContactLensShade,
  FaceEdit,
  FaceRetouchOverrides,
  FacialDetailModuleKey,
  LipstickFinish,
  LipstickShade,
  RelightPreset,
  RelightSettings,
  RestoreMode,
  RetouchStrengths,
  SubjectRoleOverride,
  VirtualLightSource,
  WorkbenchRecipe,
} from "../types/api";

export type NumericFaceField = {
  [K in keyof FaceRetouchOverrides]-?: Exclude<FaceRetouchOverrides[K], undefined> extends number ? K : never;
}[keyof FaceRetouchOverrides];

export type PortraitField = NumericFaceField | "warmth_shift" | "highlight_recovery" | "shadow_lift";

export interface PortraitRangeSpec<K = PortraitField> {
  field: K;
  label: string;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  suffix?: string;
  defaultValue?: number;
  hint?: string;
}

/** 16 facial warp fields matching backend `portrait_craft.core.models.FACE_GEOMETRY_FIELDS`. */
export const FACE_GEOMETRY_FIELDS = [
  "eye_size", "nose_width", "mouth_width", "jaw_slim",
  "cheekbone_slim", "smooth_face_contour", "chin_length", "face_scale",
  "smile_lift", "hairline_height", "hair_volume", "double_chin_removal",
  "eye_distance", "eye_symmetry", "brow_symmetry", "head_tilt_correct",
] as const satisfies readonly NumericFaceField[];

/** 12 body warp fields matching backend `portrait_craft.core.models.BODY_GEOMETRY_FIELDS`. */
export const BODY_GEOMETRY_FIELDS = [
  "head_scale", "shoulder_width", "waist_slim", "arm_slim",
  "hip_width", "leg_slim", "leg_length",
  "swan_neck", "trapezius_slim", "accessory_breast_removal", "shoulder_balance", "full_body_height",
] as const satisfies readonly NumericFaceField[];

export const ALL_GEOMETRY_STRENGTH_FIELDS = [
  ...FACE_GEOMETRY_FIELDS,
  ...BODY_GEOMETRY_FIELDS,
] as const satisfies readonly NumericFaceField[];

export const BODY_DEPENDENT_PORTRAIT_FIELDS: ReadonlySet<PortraitField> = new Set<PortraitField>([
  "body_skin_smoothing",
  "body_skin_evenness",
  "hand_beautify",
  "underarm_cleanup",
  ...BODY_GEOMETRY_FIELDS,
]);

export const CHILD_SAFE_MAX_SKIN_SMOOTHING = 0.35;
export const CHILD_SAFE_MAX_WRINKLE_SCULPT = 0.45;
export const CHILD_SAFE_MAX_WHITENING = 0.25;
export const CHILD_SAFE_MAX_SKIN_TONE_UNIFY = 0.35;
export const CHILD_SAFE_MAX_TEETH_NEATNESS = 0.35;
export const CHILD_SAFE_MAX_NECK_WRINKLE = 0.25;
export const CHILD_SAFE_MAX_HAIR_SHINE = 0.2;
export const CHILD_SAFE_MAX_LIP_WRINKLE = 0.25;
export const CHILD_SAFE_MAX_IRIS_CLARITY = 0.25;
export const CHILD_SAFE_MAX_OUTER_FLYAWAY = 0.45;

/** Non-geometry strength fields unconditionally zeroed by backend `engine.py`/`skin.py`/`makeup.py` when `child_safe=True`. */
export const CHILD_SAFE_ZEROED_NON_GEOMETRY_FIELDS = [
  "mole_removal",
  "gummy_smile_reduce",
  "hair_part_fill",
  "hairline_fluff_fill",
  "white_hair_darken",
  "hair_root_touchup",
  "aegyo_sal",
  "eyebrow_fill",
  "contact_lens_tint",
  "dewy_skin_highlight",
] as const satisfies readonly NumericFaceField[];

/** All strength fields (geometry + non-geometry) locked to 0 when `child_safe=True`. */
export const CHILD_SAFE_LOCKED_FIELDS = [
  ...ALL_GEOMETRY_STRENGTH_FIELDS,
  ...CHILD_SAFE_ZEROED_NON_GEOMETRY_FIELDS,
] as const satisfies readonly NumericFaceField[];

export const CHILD_SAFE_LOCKED_FIELD_SET: ReadonlySet<string> = new Set(CHILD_SAFE_LOCKED_FIELDS);

export const CHILD_SAFE_CAPPED_FIELDS = [
  "skin_smoothing",
  "fine_wrinkle_removal",
  "smile_line_sculpt",
  "skin_whitening",
  "skin_tone_unify",
  "teeth_neatness",
  "neck_wrinkle_removal",
  "hair_shine",
  "lip_wrinkle_smooth",
  "iris_clarity",
] as const satisfies readonly NumericFaceField[];

export const CHILD_SAFE_MAX_BY_FIELD: Readonly<Partial<Record<PortraitField, number>>> = {
  skin_smoothing: CHILD_SAFE_MAX_SKIN_SMOOTHING,
  fine_wrinkle_removal: CHILD_SAFE_MAX_WRINKLE_SCULPT,
  smile_line_sculpt: CHILD_SAFE_MAX_WRINKLE_SCULPT,
  skin_whitening: CHILD_SAFE_MAX_WHITENING,
  skin_tone_unify: CHILD_SAFE_MAX_SKIN_TONE_UNIFY,
  teeth_neatness: CHILD_SAFE_MAX_TEETH_NEATNESS,
  neck_wrinkle_removal: CHILD_SAFE_MAX_NECK_WRINKLE,
  hair_shine: CHILD_SAFE_MAX_HAIR_SHINE,
  lip_wrinkle_smooth: CHILD_SAFE_MAX_LIP_WRINKLE,
  iris_clarity: CHILD_SAFE_MAX_IRIS_CLARITY,
};

export const SKIN_WHITENING_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "skin_whitening", label: "皮肤美白", min: 0, max: 1, hint: "智能识别肤色底调，自然提亮不假白" },
  { field: "skin_tone_unify", label: "肤色统一", min: 0, max: 1, hint: "匀净面部暗沉、晒痕与局部色差" },
  { field: "neutral_gray", label: "中性灰磨皮", min: 0, max: 1, hint: "商业级双曲线光影匀肤，完整保留原生毛孔质感" },
  { field: "body_skin_tone", label: "全身肤色统一", min: 0, max: 1, hint: "脸颈与手臂腿部裸露肌肤自然衔接无色差" },
  { field: "blemish_removal", label: "祛痘祛印", min: 0, max: 1, hint: "精准消除痘痘与泛红痘印，默认保留美人痣" },
  { field: "freckle_reduction", label: "祛斑", min: 0, max: 1, hint: "自然淡化雀斑与晒斑，保留真实皮肤肌理" },
  { field: "mole_removal", label: "祛痣", min: 0, max: 1, hint: "默认保留个人特征真痣，拉高后精准点除" },
  { field: "skin_smoothing", label: "水润磨皮", min: 0, max: 1, hint: "柔滑粗糙肤质，保持皮肤通透水润感" },
  { field: "preserve_texture", label: "原生肤质保留", min: 0.72, max: 1, suffix: "%", defaultValue: 0.92, hint: "控制原生毛孔与肤质细节保留比例，拒绝塑料假面感" },
  { field: "body_skin_smoothing", label: "身体磨皮", min: 0, max: 1 },
  { field: "body_skin_evenness", label: "身体肤色匀净", min: 0, max: 1 },
  { field: "hand_beautify", label: "手部美肤", min: 0, max: 1, hint: "淡化指关节暗沉与手纹，自动保护戒指与美甲" },
];

export const SKIN_GLOBAL_TONE_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "warmth_shift", label: "肤色冷暖", min: -1, max: 1 },
  { field: "highlight_recovery", label: "面部控光", min: 0, max: 1, hint: "柔和压暗额头与鼻梁过曝高光" },
  { field: "shadow_lift", label: "暗部提亮", min: 0, max: 1 },
];

export const WRINKLE_MAKEUP_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "eye_bag_removal", label: "祛黑眼圈眼袋", min: 0, max: 1 },
  { field: "fine_wrinkle_removal", label: "祛眼周细纹", min: 0, max: 1 },
  { field: "nasolabial_fold", label: "祛法令纹", min: 0, max: 1 },
  { field: "smile_line_sculpt", label: "祛嘴角纹", min: 0, max: 1 },
  { field: "double_chin_removal", label: "祛双下巴", min: 0, max: 1, hint: "自然收紧下颌缘，淡化颌下阴影" },
  { field: "neck_wrinkle_removal", label: "祛颈纹", min: 0, max: 1, hint: "柔和淡化颈部横纹，保留锁骨立体线条" },
  { field: "shine_removal", label: "祛油光", min: 0, max: 1 },
  { field: "eyeglass_glare_removal", label: "眼镜去反光", min: 0, max: 1, hint: "消除镜片反光，完整保留镜框与眼部细节" },
  { field: "under_eye_cleanup", label: "泪沟提亮", min: 0, max: 1 },
  { field: "dodge_burn", label: "五官立体", min: 0, max: 1 },
  { field: "eye_white", label: "亮眼", min: 0, max: 1 },
  { field: "eye_redness_removal", label: "祛红血丝", min: 0, max: 1, hint: "净白眼白红血丝，不伤虹膜与眼角细节" },
  { field: "teeth_whitening", label: "牙齿美白", min: 0, max: 1 },
  { field: "teeth_neatness", label: "牙齿修补", min: 0, max: 1, hint: "自然填补牙缝暗影，规整齿列观感" },
  { field: "gummy_smile_reduce", label: "微笑露龈调整", min: 0, max: 1, hint: "微调上唇弧度，弱化大笑时的牙龈外露" },
  { field: "lip_color", label: "润唇提气色", min: 0, max: 1 },
  { field: "lip_wrinkle_smooth", label: "祛唇纹", min: 0, max: 1, hint: "抚平唇部干纹与起皮，保留自然唇线光泽" },
  { field: "eyebrow_detail", label: "眉毛清晰", min: 0, max: 1 },
  { field: "hair_part_fill", label: "发缝蓬松", min: 0, max: 1, hint: "自然收窄头顶发缝，修饰蓬松发量" },
  { field: "hairline_fluff_fill", label: "发际线补发", min: 0, max: 1, hint: "顺应额角发流补充细碎绒毛，发际过渡真实自然" },
  { field: "hair_shine", label: "发丝柔亮", min: 0, max: 1, hint: "提亮秀发柔顺光泽与层次感" },
  { field: "white_hair_darken", label: "白发变黑", min: 0, max: 1, hint: "自然加深银白发丝，保留原生发丝质感" },
  { field: "hair_root_touchup", label: "发根补色", min: 0, max: 1, hint: "统一发根新生黑发与染发色差" },
  { field: "underarm_cleanup", label: "祛腋下暗沉", min: 0, max: 1 },
];

export const CLOTHING_RETOUCH_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "clothing_dewrinkle", label: "衣物祛褶", min: 0, max: 1, hint: "平整西装、衬衫与礼服折痕，保留面料织纹与印花" },
  { field: "clothing_lint_removal", label: "衣物去毛屑", min: 0, max: 1, hint: "清理深色礼服与西装浮尘毛屑，不伤条纹面料与配饰" },
];

export const MAKEUP_STRENGTH_SPECS: ReadonlyArray<PortraitRangeSpec<PortraitField> & { historyLabel?: string }> = [
  { field: "lipstick", label: "口红", min: 0, max: 1, hint: "贴合原生唇纹自然上色，质感清透不浮假" },
  { field: "blush", label: "腮红", min: 0, max: 1, hint: "苹果肌自然晕染，提升红润好气色" },
  { field: "eyeshadow", label: "眼影", min: 0, max: 1, hint: "加深眼窝轮廓层次，不遮挡睫毛与眼神" },
  { field: "aegyo_sal", label: "卧蚕", min: 0, max: 1, hint: "柔和提亮下睑卧蚕，放大笑眼亲和力" },
  { field: "contour", label: "修容高光", historyLabel: "修容高光", min: 0, max: 1, hint: "提亮 T 区鼻梁，自然收紧鼻翼与面颊轮廓" },
  { field: "eyebrow_fill", label: "浓眉补缺", historyLabel: "浓眉补缺", min: 0, max: 1, hint: "顺应眉流填补断眉与淡眉尾，眉形干净利落" },
  { field: "iris_clarity", label: "眼神通透", min: 0, max: 1, hint: "增强虹膜清澈纹理，不溢色不伤原生眼神光" },
  { field: "contact_lens_tint", label: "美瞳", min: 0, max: 1, hint: "自然融合虹膜底色，呈现精致通透眸色" },
  { field: "dewy_skin_highlight", label: "水光肌", min: 0, max: 1, hint: "在鼻梁、颧骨与唇峰点缀清透水光感，保留真实毛孔" },
];

export const FACIAL_DETAILS: { field: FacialDetailModuleKey; label: string }[] = [
  { field: "flyaway_removal", label: "祛额前碎发" },
  { field: "outer_flyaway_removal", label: "祛外轮廓碎发" },
  { field: "teeth_whitening", label: "牙齿亮白增强" },
  { field: "catchlight", label: "眼神光" },
];

export const CATCHLIGHT_STYLE_OPTIONS: ReadonlyArray<{ id: CatchlightStyle; label: string }> = [
  { id: "natural", label: "原生清透" },
  { id: "crescent", label: "弯月柔光" },
  { id: "octabox", label: "八角柔光箱" },
  { id: "ring", label: "环形美妆灯" },
  { id: "window", label: "自然窗光" },
  { id: "dual_dot", label: "双点星眸" },
];
export const VALID_CATCHLIGHT_STYLES: readonly CatchlightStyle[] = CATCHLIGHT_STYLE_OPTIONS.map((o) => o.id);

export const FACE_RESHAPE_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "eye_size", label: "大眼", min: -1, max: 1 },
  { field: "eye_symmetry", label: "大小眼调整", min: 0, max: 1, hint: "智能平衡左右眼开合度，侧脸透视自然不失真" },
  { field: "brow_symmetry", label: "高低眉调整", min: 0, max: 1, hint: "平滑对齐左右眉高，不牵拉眼周肌肤" },
  { field: "eye_distance", label: "眼距", min: -1, max: 1, hint: "微调双眼间距，保持瞳孔圆润自然" },
  { field: "head_tilt_correct", label: "歪头矫正", min: 0, max: 1, hint: "柔和摆正头部姿态，背景线条不变形" },
  { field: "nose_width", label: "瘦鼻", min: -1, max: 1 },
  { field: "mouth_width", label: "嘴型大小", min: -1, max: 1 },
  { field: "smile_lift", label: "微笑嘴角", min: 0, max: 1, hint: "微提嘴角弧度，神态自然亲和" },
  { field: "smooth_face_contour", label: "脸型流畅", min: 0, max: 1, hint: "平滑颧弓外扩与下颌折角，修饰柔和鹅蛋脸型" },
  { field: "jaw_slim", label: "收下颌", min: 0, max: 1, hint: "自然内收下颌线条，兼顾正侧脸立体比例" },
  { field: "cheekbone_slim", label: "收颧骨", min: 0, max: 1, hint: "柔和收敛突出颧弓，面部线条更顺滑" },
  { field: "chin_length", label: "下巴长短", min: -1, max: 1 },
  { field: "face_scale", label: "小脸", min: -1, max: 1, hint: "协调微调面部整体大小与头脸比" },
  { field: "hairline_height", label: "发际线高低", min: -1, max: 1, hint: "向左微调可自然修饰高额头比例" },
  { field: "hair_volume", label: "高颅顶", min: 0, max: 1, hint: "蓬松颅顶发量，修饰头包脸视觉比例" },
];

export const BODY_RESHAPE_SPECS: PortraitRangeSpec<PortraitField>[] = [
  { field: "head_scale", label: "小头", min: -1, max: 1 },
  { field: "swan_neck", label: "天鹅颈", min: 0, max: 1, hint: "纤长颈部线条，头部比例保持自然" },
  { field: "trapezius_slim", label: "消除斜方肌", min: 0, max: 1, hint: "平顺肩颈连接线条，修饰利落直角肩" },
  { field: "shoulder_balance", label: "高低肩矫正", min: 0, max: 1, hint: "自然拉平左右肩线，改善体态歪斜" },
  { field: "shoulder_width", label: "肩宽调整", min: -1, max: 1 },
  { field: "accessory_breast_removal", label: "消除副乳", min: 0, max: 1, hint: "收紧腋前赘肉并淡化挤压折痕，礼服线条更干净" },
  { field: "waist_slim", label: "瘦腰", min: 0, max: 1 },
  { field: "arm_slim", label: "瘦手臂", min: 0, max: 1 },
  { field: "hip_width", label: "美胯", min: -1, max: 1 },
  { field: "leg_slim", label: "瘦腿", min: 0, max: 1 },
  { field: "leg_length", label: "长腿", min: -1, max: 1 },
  { field: "full_body_height", label: "全身增高", min: 0, max: 1, hint: "按身材比例自然拉长腿腰，锁定背景线条不变形" },
];

export const LIPSTICK_SHADE_OPTIONS: ReadonlyArray<{ id: LipstickShade; label: string; color: string }> = [
  { id: "bean_paste", label: "温柔豆沙", color: "#bd575e" },
  { id: "peach", label: "清透蜜桃", color: "#de7366" },
  { id: "crimson", label: "复古正红", color: "#ba212e" },
  { id: "brick_red", label: "高级砖红", color: "#ab3629" },
];

export const VALID_LIPSTICK_SHADES: readonly LipstickShade[] = LIPSTICK_SHADE_OPTIONS.map((item) => item.id);

export const LIPSTICK_FINISH_OPTIONS: ReadonlyArray<{ id: LipstickFinish; label: string }> = [
  { id: "satin", label: "柔润缎面" },
  { id: "matte", label: "丝绒哑光" },
  { id: "gloss", label: "玻璃水光" },
];

export const VALID_LIPSTICK_FINISHES: readonly LipstickFinish[] = LIPSTICK_FINISH_OPTIONS.map((item) => item.id);

export const BLUSH_SHADE_OPTIONS: ReadonlyArray<{ id: BlushShade; label: string; color: string }> = [
  { id: "peach", label: "蜜桃元气", color: "#ed8f7d" },
  { id: "rose", label: "玫瑰粉韵", color: "#e37591" },
  { id: "apricot", label: "暖调杏橘", color: "#f09e6e" },
  { id: "berry", label: "微醺莓果", color: "#c2597a" },
];

export const VALID_BLUSH_SHADES: readonly BlushShade[] = BLUSH_SHADE_OPTIONS.map((item) => item.id);

export const CONTACT_LENS_SHADE_OPTIONS: ReadonlyArray<{ id: ContactLensShade; label: string; color: string }> = [
  { id: "natural", label: "原生清透", color: "#544137" },
  { id: "amber_brown", label: "琥珀暖棕", color: "#9c622b" },
  { id: "cool_ash", label: "冷灰褐", color: "#616a73" },
  { id: "black_tea", label: "柔雾黑茶", color: "#3b2c25" },
];

export const VALID_CONTACT_LENS_SHADES: readonly ContactLensShade[] = CONTACT_LENS_SHADE_OPTIONS.map((item) => item.id);

export const SUBJECT_ROLE_OPTIONS: ReadonlyArray<{ id: SubjectRoleOverride; label: string }> = [
  { id: "auto", label: "智能识别" },
  { id: "child", label: "儿童（温和护肤 · 锁定美型）" },
  { id: "female", label: "女士（商业人像精修）" },
  { id: "male", label: "男士（保留胡茬 · 免上女妆）" },
  { id: "senior", label: "长辈（自然保留岁月质感）" },
];

export const BACKDROP_SWATCHES: ReadonlyArray<{ label: string; color: string }> = [
  { label: "影棚高级灰", color: "#E6E9EE" },
  { label: "纯白证件", color: "#F6F7F9" },
  { label: "证件天蓝", color: "#4378B8" },
  { label: "复古暖咖", color: "#8C7462" },
  { label: "低奢炭黑", color: "#23262B" },
];

export const RELIGHT_MODIFIERS: ReadonlyArray<{ id: NonNullable<VirtualLightSource["modifier"]>; label: string; hint: string }> = [
  { id: "direct_flash", label: "机顶直闪", hint: "氙气硬光闪光灯：高反差逆平方衰减 + 锐利微阴影" },
  { id: "softbox", label: "方形柔光箱", hint: "宽角度柔和包裹光 + 暖色明暗过渡" },
  { id: "octabox", label: "八角柔光", hint: "圆形棚拍美妆主光，面颊过渡奶油般顺滑" },
  { id: "strip_rim", label: "条形轮廓光", hint: "窄束竖直轮廓光，精准勾勒发丝与肩颈边缘" },
  { id: "ring_light", label: "环形补光", hint: "同轴环形无影补光，弱化鼻影与眼下暗区" },
  { id: "point", label: "裸灯点光", hint: "紧凑硬调点光源，立体明暗轮廓" },
];

export const RELIGHT_PRESETS: ReadonlyArray<{ id: RelightPreset; label: string; hint: string }> = [
  { id: "none", label: "关闭", hint: "保持原片自然光影" },
  { id: "direct_flash", label: "机顶直闪", hint: "物理直打闪光灯：前景提亮 + 逆平方深度衰减 + 压暗背景" },
  { id: "softbox_key", label: "方形柔光箱", hint: "左侧 45° 柔光箱主光 + 右侧条形轮廓光" },
  { id: "octabox_beauty", label: "八角美妆光", hint: "高位八角蝴蝶主光 + 底部蚌壳柔光补面" },
  { id: "rim_contour", label: "双侧轮廓光", hint: "冷暖双侧条形轮廓光勾勒发丝与立体感" },
  { id: "ring_fill", label: "环形无影光", hint: "正面同轴环形柔光均匀提亮面庞" },
  { id: "studio_left", label: "左侧棚拍", hint: "经典左侧 45° 棚拍主光" },
  { id: "studio_right", label: "右侧棚拍", hint: "经典右侧 45° 棚拍主光" },
  { id: "top_rim", label: "顶逆轮廓", hint: "发丝与肩线顶部轮廓光" },
  { id: "warm_sunset", label: "暖金夕阳", hint: "侧逆暖金日落光效与微暖色温" },
  { id: "soft_fill", label: "柔和补面", hint: "逆光人像低频阴影柔和补光" },
  { id: "custom", label: "3D 双灯追光", hint: "在画布自由拖拽 3D 主光与轮廓/辅光，支持塑光罩、色光片与聚光锥角" },
];

export const RELIGHT_GEL_SWATCHES: ReadonlyArray<{ label: string; color: string | null; preview: string }> = [
  { label: "自然白光", color: null, preview: "#F8FAFC" },
  { label: "暖金夕阳", color: "#FFB36B", preview: "#FFB36B" },
  { label: "复古钨丝", color: "#FFD29D", preview: "#FFD29D" },
  { label: "影棚冰蓝", color: "#79C2FF", preview: "#79C2FF" },
  { label: "青调轮廓", color: "#5EEAD4", preview: "#5EEAD4" },
  { label: "氛围霓虹粉", color: "#FF85B3", preview: "#FF85B3" },
];

export function presetVirtualLights(preset: RelightPreset): {
  key: VirtualLightSource;
  rim: VirtualLightSource;
} {
  if (preset === "direct_flash") {
    return {
      key: { enabled: true, modifier: "direct_flash", x: 0.50, y: 0.36, z: 0.92, intensity: 84, cone_angle: 76, falloff: 68, softness: 14, specular: 52, warmth: -4, tint: 0, color_hex: null },
      rim: { enabled: false, modifier: "strip_rim", x: 0.84, y: 0.30, z: 0.26, intensity: 20, cone_angle: 56, falloff: 50, softness: 42, specular: 26, warmth: 0, tint: 0, color_hex: null },
    };
  }
  if (preset === "softbox_key") {
    return {
      key: { enabled: true, modifier: "softbox", x: 0.16, y: 0.26, z: 0.64, intensity: 74, cone_angle: 74, falloff: 36, softness: 72, specular: 26, warmth: 8, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "strip_rim", x: 0.86, y: 0.30, z: 0.24, intensity: 30, cone_angle: 52, falloff: 48, softness: 45, specular: 34, warmth: -6, tint: 0, color_hex: null },
    };
  }
  if (preset === "octabox_beauty") {
    return {
      key: { enabled: true, modifier: "octabox", x: 0.50, y: 0.14, z: 0.72, intensity: 74, cone_angle: 82, falloff: 30, softness: 84, specular: 34, warmth: 6, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "softbox", x: 0.50, y: 0.86, z: 0.82, intensity: 26, cone_angle: 92, falloff: 28, softness: 90, specular: 12, warmth: 4, tint: 0, color_hex: null },
    };
  }
  if (preset === "rim_contour") {
    return {
      key: { enabled: true, modifier: "strip_rim", x: 0.08, y: 0.26, z: 0.26, intensity: 68, cone_angle: 48, falloff: 44, softness: 38, specular: 42, warmth: 10, tint: 0, color_hex: "#FFD8B0" },
      rim: { enabled: true, modifier: "strip_rim", x: 0.92, y: 0.26, z: 0.24, intensity: 64, cone_angle: 48, falloff: 44, softness: 38, specular: 42, warmth: -18, tint: 0, color_hex: "#8CC8FF" },
    };
  }
  if (preset === "ring_fill") {
    return {
      key: { enabled: true, modifier: "ring_light", x: 0.50, y: 0.44, z: 1.08, intensity: 66, cone_angle: 102, falloff: 24, softness: 88, specular: 38, warmth: 4, tint: 0, color_hex: null },
      rim: { enabled: false, modifier: "strip_rim", x: 0.84, y: 0.30, z: 0.26, intensity: 20, cone_angle: 58, falloff: 50, softness: 45, specular: 24, warmth: 0, tint: 0, color_hex: null },
    };
  }
  if (preset === "studio_right") {
    return {
      key: { enabled: true, modifier: "octabox", x: 0.82, y: 0.28, z: 0.62, intensity: 65, cone_angle: 68, falloff: 42, softness: 55, specular: 28, warmth: 4, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "strip_rim", x: 0.16, y: 0.34, z: 0.26, intensity: 24, cone_angle: 58, falloff: 52, softness: 55, specular: 28, warmth: -8, tint: 0, color_hex: null },
    };
  }
  if (preset === "top_rim") {
    return {
      key: { enabled: true, modifier: "softbox", x: 0.50, y: 0.10, z: 0.54, intensity: 42, cone_angle: 74, falloff: 48, softness: 55, specular: 28, warmth: 4, tint: 0, color_hex: null },
      rim: { enabled: true, modifier: "strip_rim", x: 0.50, y: 0.05, z: 0.18, intensity: 74, cone_angle: 56, falloff: 40, softness: 55, specular: 28, warmth: 8, tint: 0, color_hex: null },
    };
  }
  if (preset === "warm_sunset") {
    return {
      key: { enabled: true, modifier: "softbox", x: 0.86, y: 0.24, z: 0.50, intensity: 72, cone_angle: 70, falloff: 38, softness: 55, specular: 28, warmth: 58, tint: 0, color_hex: "#FFB36B" },
      rim: { enabled: true, modifier: "strip_rim", x: 0.18, y: 0.22, z: 0.24, intensity: 48, cone_angle: 62, falloff: 45, softness: 55, specular: 28, warmth: 32, tint: 0, color_hex: "#FFD29D" },
    };
  }
  if (preset === "soft_fill") {
    return {
      key: { enabled: true, modifier: "ring_light", x: 0.50, y: 0.38, z: 1.10, intensity: 52, cone_angle: 96, falloff: 20, softness: 55, specular: 28, warmth: 6, tint: 0, color_hex: null },
      rim: { enabled: false, modifier: "strip_rim", x: 0.82, y: 0.26, z: 0.30, intensity: 20, cone_angle: 65, falloff: 50, softness: 55, specular: 28, warmth: 0, tint: 0, color_hex: null },
    };
  }
  return {
    key: { enabled: true, modifier: "octabox", x: 0.18, y: 0.28, z: 0.62, intensity: 65, cone_angle: 68, falloff: 42, softness: 55, specular: 28, warmth: 4, tint: 0, color_hex: null },
    rim: { enabled: true, modifier: "strip_rim", x: 0.84, y: 0.34, z: 0.26, intensity: 24, cone_angle: 58, falloff: 52, softness: 55, specular: 28, warmth: -8, tint: 0, color_hex: null },
  };
}

const PHYSICAL_STUDIO_RELIGHT_PRESETS = new Set<RelightPreset>([
  "direct_flash",
  "softbox_key",
  "octabox_beauty",
  "rim_contour",
  "ring_fill",
]);

/** Mirrors backend `relight.py:_uses_dual_3d_lights`. */
export function isRelightDual3DMode(rel: RelightSettings | null | undefined): boolean {
  if (!rel || rel.preset === "none") return false;
  return (
    rel.preset === "custom" ||
    PHYSICAL_STUDIO_RELIGHT_PRESETS.has(rel.preset) ||
    rel.key_light != null ||
    rel.rim_light != null
  );
}

/** Mirrors backend `relight.py:relight_is_active` including dual 3D virtual light gating. */
export function isRelightEffective(
  rel: RelightSettings | null | undefined,
  eps = 1e-3,
): boolean {
  if (!rel || rel.preset === "none") return false;
  const usesDual = isRelightDual3DMode(rel);
  if (usesDual) {
    const defaults = presetVirtualLights(rel.preset);
    const key = rel.key_light ?? defaults.key;
    const rim = rel.rim_light ?? defaults.rim;
    const anyLightOn =
      (key.enabled && key.intensity > eps) || (rim.enabled && rim.intensity > eps);
    if (rel.strength > eps && anyLightOn) return true;
    return (
      rel.shadow_lift > eps ||
      Math.abs(rel.warmth) > eps ||
      (rel.ambient_dim ?? 0) > eps
    );
  }
  return (
    rel.strength > eps ||
    rel.shadow_lift > eps ||
    Math.abs(rel.warmth) > eps ||
    (rel.ambient_dim ?? 0) > eps
  );
}

export const RESTORE_MODES: ReadonlyArray<{ id: RestoreMode; label: string }> = [
  { id: "off", label: "关闭" },
  { id: "denoise", label: "AI 高保真去噪" },
  { id: "deblur", label: "AI 轻微去模糊" },
];

export const SKIN_KEYS = [
  "warmth_shift",
  "highlight_recovery",
  "shadow_lift",
  "skin_whitening",
  "skin_tone_unify",
  "body_skin_tone",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const SKIN_WHITENING_GROUP_KEYS = [
  ...SKIN_KEYS, "neutral_gray", "blemish_removal", "freckle_reduction", "mole_removal",
  "skin_smoothing", "preserve_texture", "body_skin_smoothing", "body_skin_evenness", "hand_beautify",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const WRINKLE_DETAIL_GROUP_KEYS = [
  "shine_removal", "eyeglass_glare_removal", "eye_bag_removal", "nasolabial_fold",
  "fine_wrinkle_removal", "smile_line_sculpt", "double_chin_removal", "neck_wrinkle_removal",
  "under_eye_cleanup", "dodge_burn", "eye_white", "eye_redness_removal",
  "teeth_whitening", "teeth_neatness", "gummy_smile_reduce", "lip_color", "lip_wrinkle_smooth", "eyebrow_detail",
  "hair_part_fill", "hairline_fluff_fill", "hair_shine", "white_hair_darken", "hair_root_touchup",
  "lipstick", "lipstick_shade", "lipstick_finish",
  "blush", "blush_shade", "eyeshadow", "aegyo_sal", "contour",
  "eyebrow_fill", "iris_clarity", "contact_lens_tint", "contact_lens_shade", "dewy_skin_highlight",
  "underarm_cleanup", "clothing_dewrinkle", "clothing_lint_removal", "auto_subject_adaptation",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const RESHAPE_GROUP_KEYS = [
  "allow_face_reshape", ...FACE_GEOMETRY_FIELDS, "allow_body_reshape", ...BODY_GEOMETRY_FIELDS,
] as const satisfies readonly (keyof RetouchStrengths)[];

export const PORTRAIT_KEYS = [
  "blemish_removal", "freckle_reduction", "mole_removal", "shine_removal", "eyeglass_glare_removal",
  "eye_bag_removal", "nasolabial_fold", "fine_wrinkle_removal", "smile_line_sculpt",
  "double_chin_removal", "neck_wrinkle_removal", "neutral_gray", "skin_smoothing", "preserve_texture",
  "under_eye_cleanup", "dodge_burn", "eye_white", "eye_redness_removal",
  "teeth_whitening", "teeth_neatness", "gummy_smile_reduce", "lip_color", "lip_wrinkle_smooth", "eyebrow_detail",
  "hair_part_fill", "hairline_fluff_fill", "hair_shine", "white_hair_darken", "hair_root_touchup", "hair_volume", "lipstick", "lipstick_shade", "lipstick_finish",
  "blush", "blush_shade", "eyeshadow", "aegyo_sal", "contour",
  "eyebrow_fill", "iris_clarity", "contact_lens_tint", "contact_lens_shade", "dewy_skin_highlight",
  "body_skin_smoothing", "body_skin_evenness", "hand_beautify", "underarm_cleanup", "clothing_dewrinkle", "clothing_lint_removal",
  "auto_subject_adaptation",
] as const satisfies readonly (keyof RetouchStrengths)[];

export const ZERO_EXTENDED_STRENGTHS = {
  neutral_gray: 0,
  skin_whitening: 0,
  skin_tone_unify: 0,
  body_skin_tone: 0,
  freckle_reduction: 0,
  mole_removal: 0,
  shine_removal: 0,
  eyeglass_glare_removal: 0,
  eye_bag_removal: 0,
  nasolabial_fold: 0,
  fine_wrinkle_removal: 0,
  smile_line_sculpt: 0,
  double_chin_removal: 0,
  neck_wrinkle_removal: 0,
  eye_white: 0,
  eye_redness_removal: 0,
  teeth_whitening: 0,
  teeth_neatness: 0,
  gummy_smile_reduce: 0,
  lip_color: 0,
  lip_wrinkle_smooth: 0,
  eyebrow_detail: 0,
  eye_size: 0,
  nose_width: 0,
  mouth_width: 0,
  jaw_slim: 0,
  cheekbone_slim: 0,
  smooth_face_contour: 0,
  chin_length: 0,
  face_scale: 0,
  smile_lift: 0,
  hairline_height: 0,
  hair_part_fill: 0,
  hairline_fluff_fill: 0,
  hair_shine: 0,
  white_hair_darken: 0,
  hair_root_touchup: 0,
  hair_volume: 0,
  eye_distance: 0,
  eye_symmetry: 0,
  brow_symmetry: 0,
  head_tilt_correct: 0,
  lipstick: 0,
  lipstick_shade: "bean_paste" as LipstickShade,
  lipstick_finish: "satin" as LipstickFinish,
  blush: 0,
  blush_shade: "peach" as BlushShade,
  eyeshadow: 0,
  aegyo_sal: 0,
  contour: 0,
  eyebrow_fill: 0,
  iris_clarity: 0,
  contact_lens_tint: 0,
  contact_lens_shade: "natural" as ContactLensShade,
  dewy_skin_highlight: 0,
  body_skin_smoothing: 0,
  body_skin_evenness: 0,
  hand_beautify: 0,
  underarm_cleanup: 0,
  clothing_dewrinkle: 0,
  clothing_lint_removal: 0,
  head_scale: 0,
  shoulder_width: 0,
  waist_slim: 0,
  arm_slim: 0,
  hip_width: 0,
  leg_slim: 0,
  leg_length: 0,
  swan_neck: 0,
  trapezius_slim: 0,
  accessory_breast_removal: 0,
  shoulder_balance: 0,
  full_body_height: 0,
  allow_face_reshape: false,
  allow_body_reshape: false,
  auto_subject_adaptation: false,
} satisfies Omit<
  Required<RetouchStrengths>,
  | "skin_smoothing"
  | "blemish_removal"
  | "under_eye_cleanup"
  | "dodge_burn"
  | "warmth_shift"
  | "highlight_recovery"
  | "shadow_lift"
  | "preserve_texture"
  | "allow_liquify"
>;

const BASE_ZERO_STRENGTHS: RetouchStrengths = {
  skin_smoothing: 0,
  blemish_removal: 0,
  under_eye_cleanup: 0,
  dodge_burn: 0,
  warmth_shift: 0,
  highlight_recovery: 0,
  shadow_lift: 0,
  preserve_texture: 0.88,
  allow_liquify: false,
  ...ZERO_EXTENDED_STRENGTHS,
};

function clampUnit(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.max(0, Math.min(1, value))
    : fallback;
}

function clampSigned(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.max(-1, Math.min(1, value))
    : fallback;
}

const VALID_SUBJECT_ROLE_OVERRIDES: readonly SubjectRoleOverride[] = [
  "auto",
  "child",
  "female",
  "male",
  "senior",
];

const SIGNED_FACE_OVERRIDE_KEYS: ReadonlySet<string> = new Set([
  "eye_size",
  "nose_width",
  "mouth_width",
  "chin_length",
  "face_scale",
  "hairline_height",
  "eye_distance",
  "head_scale",
  "shoulder_width",
  "hip_width",
  "leg_length",
]);

const UNIT_FACE_OVERRIDE_KEYS: readonly string[] = [
  "skin_smoothing",
  "neutral_gray",
  "skin_whitening",
  "skin_tone_unify",
  "body_skin_tone",
  "blemish_removal",
  "freckle_reduction",
  "mole_removal",
  "shine_removal",
  "eyeglass_glare_removal",
  "eye_bag_removal",
  "nasolabial_fold",
  "fine_wrinkle_removal",
  "smile_line_sculpt",
  "double_chin_removal",
  "neck_wrinkle_removal",
  "under_eye_cleanup",
  "dodge_burn",
  "preserve_texture",
  "eye_white",
  "eye_redness_removal",
  "teeth_whitening",
  "teeth_neatness",
  "gummy_smile_reduce",
  "lip_color",
  "lip_wrinkle_smooth",
  "eyebrow_detail",
  "jaw_slim",
  "cheekbone_slim",
  "smooth_face_contour",
  "smile_lift",
  "hair_part_fill",
  "hairline_fluff_fill",
  "hair_shine",
  "white_hair_darken",
  "hair_root_touchup",
  "hair_volume",
  "eye_symmetry",
  "brow_symmetry",
  "head_tilt_correct",
  "lipstick",
  "blush",
  "eyeshadow",
  "aegyo_sal",
  "contour",
  "eyebrow_fill",
  "iris_clarity",
  "contact_lens_tint",
  "dewy_skin_highlight",
  "body_skin_smoothing",
  "body_skin_evenness",
  "hand_beautify",
  "underarm_cleanup",
  "clothing_dewrinkle",
  "clothing_lint_removal",
  "waist_slim",
  "arm_slim",
  "leg_slim",
  "swan_neck",
  "trapezius_slim",
  "accessory_breast_removal",
  "shoulder_balance",
  "full_body_height",
];

export function normalizeFaceRetouchOverrides(raw: unknown): FaceRetouchOverrides {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const input = raw as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  for (const key of UNIT_FACE_OVERRIDE_KEYS) {
    const val = input[key];
    if (typeof val === "number" && Number.isFinite(val)) {
      out[key] = Math.max(0, Math.min(1, val));
    }
  }
  for (const key of SIGNED_FACE_OVERRIDE_KEYS) {
    const val = input[key];
    if (typeof val === "number" && Number.isFinite(val)) {
      out[key] = Math.max(-1, Math.min(1, val));
    }
  }
  if ((VALID_LIPSTICK_SHADES as readonly string[]).includes(String(input.lipstick_shade ?? ""))) {
    out.lipstick_shade = input.lipstick_shade as LipstickShade;
  }
  if ((VALID_LIPSTICK_FINISHES as readonly string[]).includes(String(input.lipstick_finish ?? ""))) {
    out.lipstick_finish = input.lipstick_finish as LipstickFinish;
  }
  if ((VALID_BLUSH_SHADES as readonly string[]).includes(String(input.blush_shade ?? ""))) {
    out.blush_shade = input.blush_shade as BlushShade;
  }
  if ((VALID_CONTACT_LENS_SHADES as readonly string[]).includes(String(input.contact_lens_shade ?? ""))) {
    out.contact_lens_shade = input.contact_lens_shade as ContactLensShade;
  }
  if ((VALID_SUBJECT_ROLE_OVERRIDES as readonly string[]).includes(String(input.subject_role_override ?? ""))) {
    out.subject_role_override = input.subject_role_override as SubjectRoleOverride;
  }
  return out as FaceRetouchOverrides;
}

const FACE_WARP_ONLY_FIELD_SET: ReadonlySet<string> = new Set(
  FACE_GEOMETRY_FIELDS.filter((field) => field !== "double_chin_removal"),
);
const BODY_WARP_ONLY_FIELD_SET: ReadonlySet<string> = new Set(
  BODY_GEOMETRY_FIELDS.filter((field) => field !== "accessory_breast_removal"),
);

/**
 * Returns true iff a per-face override field actually alters rendering under the recipe's
 * current global gates (child_safe, allow_face_reshape, allow_body_reshape, makeup gates)
 * and differs from the effective global value.
 */
export function isFaceOverrideEffective(
  recipe: Pick<WorkbenchRecipe, "preset" | "strength_overrides">,
  edit: FaceEdit,
  field: keyof FaceRetouchOverrides,
): boolean {
  const val = edit.overrides[field];
  if (val === undefined) return false;
  const s = recipe.strength_overrides;

  if (recipe.preset === "child_safe" && CHILD_SAFE_LOCKED_FIELD_SET.has(field)) {
    return false;
  }
  if (FACE_WARP_ONLY_FIELD_SET.has(field) && !s.allow_face_reshape) {
    return false;
  }
  if (BODY_WARP_ONLY_FIELD_SET.has(field) && !s.allow_body_reshape) {
    return false;
  }
  if (field === "lipstick_shade" || field === "lipstick_finish") {
    const effLip = edit.overrides.lipstick ?? s.lipstick ?? 0;
    if (effLip <= 1e-4) return false;
    const globalVal =
      field === "lipstick_shade"
        ? (s.lipstick_shade ?? "bean_paste")
        : (s.lipstick_finish ?? "satin");
    return val !== globalVal;
  }
  if (field === "blush_shade") {
    const effBlush = edit.overrides.blush ?? s.blush ?? 0;
    if (effBlush <= 1e-4) return false;
    return val !== (s.blush_shade ?? "peach");
  }
  if (field === "contact_lens_shade") {
    if (recipe.preset === "child_safe") return false;
    const effLens = edit.overrides.contact_lens_tint ?? s.contact_lens_tint ?? 0;
    if (effLens <= 1e-4) return false;
    return val !== (s.contact_lens_shade ?? "natural");
  }
  if (field === "subject_role_override") {
    return val !== "auto";
  }

  const globalVal = (s as unknown as Record<string, unknown>)[field];
  if (typeof val === "number" && typeof globalVal === "number") {
    const cap =
      recipe.preset === "child_safe"
        ? CHILD_SAFE_MAX_BY_FIELD[field as PortraitField]
        : undefined;
    const effVal = cap !== undefined ? Math.min(val, cap) : val;
    const effGlobal = cap !== undefined ? Math.min(globalVal, cap) : globalVal;
    return Math.abs(effVal - effGlobal) > 1e-4;
  }
  return val !== globalVal;
}

export function hasEffectiveFaceOverride(
  recipe: Pick<WorkbenchRecipe, "preset" | "strength_overrides">,
  edit: FaceEdit,
): boolean {
  for (const field of Object.keys(edit.overrides) as Array<keyof FaceRetouchOverrides>) {
    if (isFaceOverrideEffective(recipe, edit, field)) return true;
  }
  return false;
}

export function hasAnyEffectiveFaceEdits(
  recipe: Pick<WorkbenchRecipe, "preset" | "strength_overrides" | "face_edits">,
): boolean {
  return recipe.face_edits.some((edit) => hasEffectiveFaceOverride(recipe, edit));
}

export function normalizeRetouchStrengths(raw?: Partial<RetouchStrengths> | null): RetouchStrengths {
  const input = raw ?? {};
  return {
    skin_smoothing: clampUnit(input.skin_smoothing, BASE_ZERO_STRENGTHS.skin_smoothing),
    blemish_removal: clampUnit(input.blemish_removal, BASE_ZERO_STRENGTHS.blemish_removal),
    under_eye_cleanup: clampUnit(input.under_eye_cleanup, BASE_ZERO_STRENGTHS.under_eye_cleanup),
    dodge_burn: clampUnit(input.dodge_burn, BASE_ZERO_STRENGTHS.dodge_burn),
    warmth_shift: clampSigned(input.warmth_shift, BASE_ZERO_STRENGTHS.warmth_shift),
    highlight_recovery: clampUnit(input.highlight_recovery, BASE_ZERO_STRENGTHS.highlight_recovery),
    shadow_lift: clampUnit(input.shadow_lift, BASE_ZERO_STRENGTHS.shadow_lift),
    preserve_texture: clampUnit(input.preserve_texture, BASE_ZERO_STRENGTHS.preserve_texture),
    neutral_gray: clampUnit(input.neutral_gray, 0),
    skin_whitening: clampUnit(input.skin_whitening, 0),
    skin_tone_unify: clampUnit(input.skin_tone_unify, 0),
    body_skin_tone: clampUnit(input.body_skin_tone, 0),
    freckle_reduction: clampUnit(input.freckle_reduction, 0),
    mole_removal: clampUnit(input.mole_removal, 0),
    shine_removal: clampUnit(input.shine_removal, 0),
    eyeglass_glare_removal: clampUnit(input.eyeglass_glare_removal, 0),
    eye_bag_removal: clampUnit(input.eye_bag_removal, 0),
    nasolabial_fold: clampUnit(input.nasolabial_fold, 0),
    fine_wrinkle_removal: clampUnit(input.fine_wrinkle_removal, 0),
    smile_line_sculpt: clampUnit(input.smile_line_sculpt, 0),
    double_chin_removal: clampUnit(input.double_chin_removal, 0),
    neck_wrinkle_removal: clampUnit(input.neck_wrinkle_removal, 0),
    eye_white: clampUnit(input.eye_white, 0),
    eye_redness_removal: clampUnit(input.eye_redness_removal, 0),
    teeth_whitening: clampUnit(input.teeth_whitening, 0),
    teeth_neatness: clampUnit(input.teeth_neatness, 0),
    gummy_smile_reduce: clampUnit(input.gummy_smile_reduce, 0),
    lip_color: clampUnit(input.lip_color, 0),
    lip_wrinkle_smooth: clampUnit(input.lip_wrinkle_smooth, 0),
    eyebrow_detail: clampUnit(input.eyebrow_detail, 0),
    eye_size: clampSigned(input.eye_size, 0),
    nose_width: clampSigned(input.nose_width, 0),
    mouth_width: clampSigned(input.mouth_width, 0),
    jaw_slim: clampUnit(input.jaw_slim, 0),
    cheekbone_slim: clampUnit(input.cheekbone_slim, 0),
    smooth_face_contour: clampUnit(input.smooth_face_contour, 0),
    chin_length: clampSigned(input.chin_length, 0),
    face_scale: clampSigned(input.face_scale, 0),
    smile_lift: clampUnit(input.smile_lift, 0),
    hairline_height: clampSigned(input.hairline_height, 0),
    hair_part_fill: clampUnit(input.hair_part_fill, 0),
    hairline_fluff_fill: clampUnit(input.hairline_fluff_fill, 0),
    hair_shine: clampUnit(input.hair_shine, 0),
    white_hair_darken: clampUnit(input.white_hair_darken, 0),
    hair_root_touchup: clampUnit(input.hair_root_touchup, 0),
    hair_volume: clampUnit(input.hair_volume, 0),
    eye_distance: clampSigned(input.eye_distance, 0),
    eye_symmetry: clampUnit(input.eye_symmetry, 0),
    brow_symmetry: clampUnit(input.brow_symmetry, 0),
    head_tilt_correct: clampUnit(input.head_tilt_correct, 0),
    lipstick: clampUnit(input.lipstick, 0),
    lipstick_shade: (VALID_LIPSTICK_SHADES as readonly string[]).includes(String(input.lipstick_shade ?? ""))
      ? (input.lipstick_shade as LipstickShade)
      : "bean_paste",
    lipstick_finish: (VALID_LIPSTICK_FINISHES as readonly string[]).includes(String(input.lipstick_finish ?? ""))
      ? (input.lipstick_finish as LipstickFinish)
      : "satin",
    blush: clampUnit(input.blush, 0),
    blush_shade: (VALID_BLUSH_SHADES as readonly string[]).includes(String(input.blush_shade ?? ""))
      ? (input.blush_shade as BlushShade)
      : "peach",
    eyeshadow: clampUnit(input.eyeshadow, 0),
    aegyo_sal: clampUnit(input.aegyo_sal, 0),
    contour: clampUnit(input.contour, 0),
    eyebrow_fill: clampUnit(input.eyebrow_fill, 0),
    iris_clarity: clampUnit(input.iris_clarity, 0),
    contact_lens_tint: clampUnit(input.contact_lens_tint, 0),
    contact_lens_shade: (VALID_CONTACT_LENS_SHADES as readonly string[]).includes(String(input.contact_lens_shade ?? ""))
      ? (input.contact_lens_shade as ContactLensShade)
      : "natural",
    dewy_skin_highlight: clampUnit(input.dewy_skin_highlight, 0),
    body_skin_smoothing: clampUnit(input.body_skin_smoothing, 0),
    body_skin_evenness: clampUnit(input.body_skin_evenness, 0),
    hand_beautify: clampUnit(input.hand_beautify, 0),
    underarm_cleanup: clampUnit(input.underarm_cleanup, 0),
    clothing_dewrinkle: clampUnit(input.clothing_dewrinkle, 0),
    clothing_lint_removal: clampUnit(input.clothing_lint_removal, 0),
    head_scale: clampSigned(input.head_scale, 0),
    shoulder_width: clampSigned(input.shoulder_width, 0),
    waist_slim: clampUnit(input.waist_slim, 0),
    arm_slim: clampUnit(input.arm_slim, 0),
    hip_width: clampSigned(input.hip_width, 0),
    leg_slim: clampUnit(input.leg_slim, 0),
    leg_length: clampSigned(input.leg_length, 0),
    swan_neck: clampUnit(input.swan_neck, 0),
    trapezius_slim: clampUnit(input.trapezius_slim, 0),
    accessory_breast_removal: clampUnit(input.accessory_breast_removal, 0),
    shoulder_balance: clampUnit(input.shoulder_balance, 0),
    full_body_height: clampUnit(input.full_body_height, 0),
    allow_liquify: input.allow_liquify === true,
    allow_face_reshape: input.allow_face_reshape === true,
    allow_body_reshape: input.allow_body_reshape === true,
    auto_subject_adaptation: input.auto_subject_adaptation === true,
  };
}

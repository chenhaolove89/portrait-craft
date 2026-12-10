export type SceneKey = "studio" | "backlit" | "idphoto" | "child";
export type MoodKey = "commercial" | "natural" | "cool_glow";
export type ShowcaseKey = "skin" | "raw" | "idphoto" | "safety";
export type RawGradeKey = "warm" | "film" | "editorial";
export type IdBackdropKey = "blue" | "white" | "red" | "gray";

export interface SceneItem {
  key: SceneKey;
  src: string;
  filename: string;
  defaultPreset: MoodKey;
  nameZh: string;
  nameEn: string;
  labelZh: string;
  labelEn: string;
  ita: number;
  pores: number;
  catchlightZh: string;
  catchlightEn: string;
}

export interface MoodPreset {
  key: MoodKey;
  nameZh: string;
  nameEn: string;
  labelZh: string;
  labelEn: string;
  luma: number;
  contrast: number;
  warmth: number;
  ita: number;
  pores: number;
  catchlightZh: string;
  catchlightEn: string;
}

export const RAW_FILTER =
  "brightness(0.81) contrast(0.83) saturate(0.72) sepia(0.11) hue-rotate(-3deg)";

export const SCENES: SceneItem[] = [
  {
    key: "studio",
    src: "./assets/portrait-studio.jpg",
    filename: "STUDIO_85MM_042.ARW · 16-BIT PROPHOTO",
    defaultPreset: "commercial",
    nameZh: "商业棚拍",
    nameEn: "Studio Glamour",
    labelZh: "商业精修 · Commercial",
    labelEn: "Commercial Retouch",
    ita: 54.2,
    pores: 84,
    catchlightZh: "光学 4 层",
    catchlightEn: "4-Layer Optical",
  },
  {
    key: "backlit",
    src: "./assets/portrait-backlit.jpg",
    filename: "GOLDEN_85MM_118.ARW · BACKLIT WARM",
    defaultPreset: "natural",
    nameZh: "逆光外景",
    nameEn: "Backlit Warm",
    labelZh: "暖阳逆光 · Backlit Warm",
    labelEn: "Backlit Warm",
    ita: 51.6,
    pores: 88,
    catchlightZh: "自然微光",
    catchlightEn: "Natural Rim",
  },
  {
    key: "idphoto",
    src: "./assets/portrait-idphoto.jpg",
    filename: "ID_300DPI_2INCH.CR3 · STUDIO BLUE",
    defaultPreset: "cool_glow",
    nameZh: "证件形象",
    nameEn: "ID & Corporate",
    labelZh: "专业证件 · 300 DPI ID",
    labelEn: "300 DPI Studio ID",
    ita: 56.8,
    pores: 86,
    catchlightZh: "八角柔光",
    catchlightEn: "Octabox Soft",
  },
  {
    key: "child",
    src: "./assets/portrait-child.jpg",
    filename: "FAMILY_50MM_019.DNG · CHILD SAFE",
    defaultPreset: "natural",
    nameZh: "幼童柔护",
    nameEn: "Child Safe",
    labelZh: "幼童柔护 · Child Safe",
    labelEn: "Child Safe Guard",
    ita: 52.4,
    pores: 96,
    catchlightZh: "自然窗光",
    catchlightEn: "Window Light",
  },
];

export const MOODS: Record<MoodKey, MoodPreset> = {
  commercial: {
    key: "commercial",
    nameZh: "商业精修",
    nameEn: "Commercial",
    labelZh: "商业精修 · Commercial",
    labelEn: "Commercial Retouch",
    luma: 54,
    contrast: 52,
    warmth: -4,
    ita: 54.2,
    pores: 84,
    catchlightZh: "光学 4 层",
    catchlightEn: "4-Layer Optical",
  },
  natural: {
    key: "natural",
    nameZh: "原生质感",
    nameEn: "Natural",
    labelZh: "原生质感 · Natural",
    labelEn: "Natural Texture",
    luma: 48,
    contrast: 50,
    warmth: 6,
    ita: 50.4,
    pores: 92,
    catchlightZh: "自然微光",
    catchlightEn: "Natural Soft",
  },
  cool_glow: {
    key: "cool_glow",
    nameZh: "冷白通透",
    nameEn: "Cool Glow",
    labelZh: "冷白通透 · Cool Glow",
    labelEn: "Cool Translucent",
    luma: 72,
    contrast: 52,
    warmth: -14,
    ita: 61.5,
    pores: 82,
    catchlightZh: "八角柔光",
    catchlightEn: "Octabox Soft",
  },
};

export interface ShowcaseItem {
  key: ShowcaseKey;
  tabZh: string;
  tabEn: string;
  src: string;
  altZh: string;
  altEn: string;
  titleZh: string;
  titleEn: string;
  capZh: string;
  capEn: string;
}

export const SHOWCASE_ITEMS: ShowcaseItem[] = [
  {
    key: "skin",
    tabZh: "中性灰磨皮",
    tabEn: "Neutral-Gray Skin",
    src: "./assets/portrait-studio.jpg",
    altZh: "商业棚拍人像中性灰精修效果预览",
    altEn: "Commercial portrait neutral-gray skin retouching preview",
    titleZh: "商业级中性灰磨皮与全身美型",
    titleEn: "Neutral-Gray Skin & Locked Body Sculpt",
    capZh: "四频纹理分离留住 85%+ 原生毛孔，独立祛痘留痣，支持背景不变形的 3D 骨骼美型。",
    capEn: "4-band frequency separation preserves 85%+ pores while removing blemishes and sculpting posture.",
  },
  {
    key: "raw",
    tabZh: "RAW 与 AI 追色",
    tabEn: "RAW & AI Match",
    src: "./assets/portrait-backlit.jpg",
    altZh: "逆光外景 RAW 线性转档与 3D AI 追色预览",
    altEn: "Backlit portrait 16-bit RAW decoding and 3D AI color match preview",
    titleZh: "16-bit 极速 RAW 转档与 3D AI 追色",
    titleEn: "16-bit LibRaw Decoding & 3D AI Color Match",
    capZh: "直读索尼、佳能、尼康、富士原片，支持带肤色保护的参考样片追色与 .cube LUT 导出。",
    capEn: "Native ARW, CR3, NEF, and RAF decoding at 60fps with skin-protected 3D LUT transfer.",
  },
  {
    key: "idphoto",
    tabZh: "300 DPI 证件换底",
    tabEn: "300 DPI ID Swap",
    src: "./assets/portrait-idphoto.jpg",
    altZh: "300 DPI 专业证件照与净色换底实时预览",
    altEn: "300 DPI ID photo clean backdrop replacement preview",
    titleZh: "300 DPI 专业证件照与净色换底",
    titleEn: "300 DPI ID Photo Suite & Clean Backdrop Swap",
    capZh: "内置 8 种国标与签证尺寸，瞳孔智能对齐、发丝去污染换底，一键 6 寸相纸排版。",
    capEn: "8 passport and corporate specs with smart pupil framing and 6-inch print sheet export.",
  },
  {
    key: "safety",
    tabZh: "幼童柔护与安全锁",
    tabEn: "Child-Safe Guard",
    src: "./assets/portrait-child.jpg",
    altZh: "幼童柔护模式自然人像与雀斑保护效果",
    altEn: "Child-safe portrait preserving authentic freckles and expressions",
    titleZh: "幼童柔护与非破坏原片安全锁",
    titleEn: "Child-Safe Guard & Zero-Overwrite Architecture",
    capZh: "幼童模式自动锁定形变并严控磨皮上限；PathGuard 物理禁止覆盖源目录原片。",
    capEn: "child_safe locks liquify and preserves freckles; PathGuard strictly protects source files.",
  },
];

export const RAW_GRADES: { key: RawGradeKey; zh: string; en: string }[] = [
  { key: "warm", zh: "落日琥珀", en: "Sunset Amber" },
  { key: "film", zh: "胶片清透", en: "Clean Film" },
  { key: "editorial", zh: "杂志冷调", en: "Cool Editorial" },
];

export const ID_BACKDROPS: { key: IdBackdropKey; zh: string; en: string; color: string; src: string }[] = [
  { key: "blue", zh: "证件蓝", en: "Studio Blue", color: "#3e6e9c", src: "./assets/portrait-idphoto.jpg" },
  { key: "white", zh: "纯白", en: "Pure White", color: "#f3f5f8", src: "./assets/portrait-idphoto-white.jpg" },
  { key: "red", zh: "证件红", en: "ID Red", color: "#c93b34", src: "./assets/portrait-idphoto-red.jpg" },
  { key: "gray", zh: "形象灰", en: "Pro Gray", color: "#6c7582", src: "./assets/portrait-idphoto-gray.jpg" },
];

export const ID_SPECS = [
  { name: "标准一寸", mm: "25 × 35 mm", px: "295 × 413 px", yield: "8 张 / 版", colors: ["#FFFFFF", "#438EDB", "#D93A32"] },
  { name: "小一寸 / 驾驶证", mm: "22 × 32 mm", px: "260 × 378 px", yield: "12 张 / 版", colors: ["#FFFFFF", "#438EDB"] },
  { name: "大一寸 / 中国护照", mm: "33 × 48 mm", px: "390 × 567 px", yield: "6 张 / 版", colors: ["#FFFFFF", "#438EDB"] },
  { name: "标准二寸", mm: "35 × 49 mm", px: "413 × 579 px", yield: "4 张 / 版", colors: ["#FFFFFF", "#438EDB", "#D93A32"] },
  { name: "小二寸 / 通用签证", mm: "35 × 45 mm", px: "413 × 531 px", yield: "4 张 / 版", colors: ["#FFFFFF"] },
  { name: "身份证 / 社保卡", mm: "26 × 32 mm", px: "358 × 441 px", yield: "8 张 / 版", colors: ["#FFFFFF"] },
  { name: "美国签证 2×2 英寸", mm: "51 × 51 mm", px: "600 × 600 px", yield: "4 张 / 版", colors: ["#FFFFFF"] },
  { name: "4:5 职场形象照", mm: "102 × 127 mm", px: "1200 × 1500 px", yield: "单张精修", colors: ["#E6E9EE", "#FFFFFF", "#2B6CB0"] },
];

export const SHORTCUTS = [
  { zh: "按住对比原片", en: "Hold original", key: "\\" },
  { zh: "抓手平移画布", en: "Pan canvas", key: "Space + 拖拽" },
  { zh: "留图 / 淘汰 / 取消", en: "Keep / Reject / Clear", key: "P / X / U" },
  { zh: "星级评分 / 颜色标签", en: "Stars / Color tags", key: "1–5 / 6–0" },
  { zh: "切换上 / 下一张", en: "Prev / Next", key: "← / →" },
  { zh: "滑块复位基准", en: "Reset slider", key: "双击滑块" },
];

export const RELEASES_STATIC = [
  {
    version: "v0.2.2",
    date: "2026-12-09",
    zh: "全平台视觉图标统一、重型本地 AI 感知增强与按需签名 Android APK 发布流水线。",
    en: "Unified desktop/mobile icons, upgraded local heavy AI perception, and on-demand signed Android APK releases.",
  },
  {
    version: "v0.2.1",
    date: "2026-12-09",
    zh: "加固 Android OTG USB PTP 相机实时取景与边拍边传稳定性，升级极简单手暗房交互。",
    en: "Hardened Android OTG USB PTP live view and shoot-and-transfer stability with minimalist single-hand UI.",
  },
  {
    version: "v0.2.0",
    date: "2026-12-09",
    zh: "上线原生 Sony USB PTP 实时监看与拍传、应用内 APK 自动更新，以及免公网 IP 的 QUIC P2P 家庭显卡打洞。",
    en: "Launched native Sony USB PTP live view & auto-capture, in-app APK updater, and QUIC P2P home GPU tunneling.",
  },
  {
    version: "v0.1.0",
    date: "2026-12-08",
    zh: "首发 Windows 离线安装包（内置 LibRaw 16-bit 解码、WebGL2 60fps 暗房、商业四频中性灰磨皮与 300 DPI 证件照排版）。",
    en: "First standalone Windows offline installer with LibRaw 16-bit decoding, WebGL2 60fps darkroom, and 300 DPI ID sheets.",
  },
];

export interface PromoFilm {
  id: string;
  src: string;
  poster: string;
  duration: string;
  tagZh: string;
  tagEn: string;
  titleZh: string;
  titleEn: string;
  subZh: string;
  subEn: string;
}

export const PROMO_FILMS: PromoFilm[] = [
  {
    id: "brand",
    src: "./videos/promo-brand.mp4",
    poster: "./videos/promo-brand-poster.jpg",
    duration: "00:28",
    tagZh: "品牌旗舰片",
    tagEn: "Brand Film",
    titleZh: "告别塑料磨皮，保留真实毛孔与眼神光",
    titleEn: "No Plastic Skin — Keep Real Pores & Catchlights",
    subZh: "16-bit LibRaw 线性解码 · 商业中性灰暗房工作站全景呈现",
    subEn: "16-bit LibRaw linear pipeline and neutral-gray commercial darkroom showcase.",
  },
  {
    id: "trueskin",
    src: "./videos/promo-trueskin.mp4",
    poster: "./videos/promo-trueskin-poster.jpg",
    duration: "00:27",
    tagZh: "真实肤质篇",
    tagEn: "True Skin Story",
    titleZh: "最好的精修，是让你看不出修过",
    titleEn: "The Best Retouch Leaves Zero Plastic Trace",
    subZh: "自然光影与原生毛孔肌理保留，还原人像真实情绪质感",
    subEn: "Authentic pores, soft window light, and natural facial character preserved.",
  },
  {
    id: "workflow",
    src: "./videos/promo-workflow.mp4",
    poster: "./videos/promo-workflow-poster.jpg",
    duration: "00:28",
    tagZh: "效率破局篇",
    tagEn: "Pain to Flow",
    titleZh: "告别凌晨 2 点：800 张客片一气呵成",
    titleEn: "From 2 AM Burnout to Effortless Batch Flow",
    subZh: "摆脱卡顿、按张扣费与熬夜挑废片，AI 智能选片与批量交付",
    subEn: "End per-photo fees and late-night culling with local AI batch automation.",
  },
  {
    id: "optics",
    src: "./videos/promo-optics.mp4",
    poster: "./videos/promo-optics-poster.jpg",
    duration: "00:28",
    tagZh: "硬核引擎篇",
    tagEn: "Optical Engine",
    titleZh: "16-BIT 从光学底层重塑每一帧人像画质",
    titleEn: "16-Bit Linear Pipeline Built From Optics Up",
    subZh: "60fps WebGL2 实时暗房、3D LUT 追色与本地 ONNX 重型加速",
    subEn: "60fps WebGL2 darkroom, 3D LUT color matching, and local ONNX acceleration.",
  },
];

export const FAQ_ITEMS = [
  {
    qZh: "照片会上传云端吗？",
    aZh: "默认 100% 纯本地离线运行，原片永不离机；如需大批量云算力，可自行部署开源容器到个人 Google Cloud GPU 并绑定私有端点。",
    qEn: "Are photos uploaded to the cloud?",
    aEn: "100% local offline by default. Originals never leave your device; optional BYO Google Cloud GPU endpoints are supported.",
  },
  {
    qZh: "没有独立显卡可以运行吗？",
    aZh: "可以。核心精修引擎、LibRaw RAW 解码与 60fps 预览在核显与 CPU 上均可流畅运行（建议 16 GB 内存）；重型 ONNX 模型推荐 8 GB+ 独显。",
    qEn: "Does it work without a discrete GPU?",
    aEn: "Yes. Core retouching, LibRaw RAW, and 60fps preview run smoothly on CPU/iGPU (16 GB RAM recommended); heavy ONNX models benefit from 8 GB+ VRAM.",
  },
  {
    qZh: "支持哪些相机 RAW 格式？",
    aZh: "无需另装 darktable，内置 LibRaw 开箱直读索尼 .ARW、佳能 .CR2/.CR3、尼康 .NEF、富士 .RAF、徕卡 .DNG、HEIC 与 16-bit TIFF。",
    qEn: "Which RAW formats are supported?",
    aEn: "Built-in LibRaw natively reads Sony .ARW, Canon .CR2/.CR3, Nikon .NEF, Fujifilm .RAF, Leica .DNG, HEIC, and 16-bit TIFF.",
  },
  {
    qZh: "Windows 首次安装提示拦截怎么办？",
    aZh: "社区开源安装包未购置商业签名证书，点击弹窗「更多信息」→「仍要运行」即可，也可对照 GitHub Releases 的 SHA256SUMS.txt 核验。",
    qEn: "Why does Windows SmartScreen warn?",
    aEn: "Community builds lack a paid EV certificate. Click More info → Run anyway and verify hashes via SHA256SUMS.txt on GitHub Releases.",
  },
];

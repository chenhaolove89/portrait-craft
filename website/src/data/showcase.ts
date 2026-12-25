export interface PromoFilm {
  id: string;
  src: string;
  poster: string;
  titleZh: string;
  titleEn: string;
}

export interface HighlightItem {
  id: string;
  titleZh: string;
  titleEn: string;
  descZh: string;
  descEn: string;
}

export interface ReleaseNote {
  version: string;
  date: string;
  zh: string;
  en: string;
}

export interface FaqItem {
  qZh: string;
  aZh: string;
  qEn: string;
  aEn: string;
}

export const PROMO_FILMS: PromoFilm[] = [
  {
    id: "brand",
    src: "./videos/promo-brand.mp4",
    poster: "./videos/promo-brand-poster.jpg",
    titleZh: "Portrait Craft 品牌旗舰宣传片",
    titleEn: "Portrait Craft Brand Showcase",
  },
  {
    id: "trueskin",
    src: "./videos/promo-trueskin.mp4",
    poster: "./videos/promo-trueskin-poster.jpg",
    titleZh: "真实肤质与原生毛孔保留演示",
    titleEn: "Authentic Skin Texture & Pore Preservation",
  },
  {
    id: "workflow",
    src: "./videos/promo-workflow.mp4",
    poster: "./videos/promo-workflow-poster.jpg",
    titleZh: "本地 AI 选片与批量精修效率演示",
    titleEn: "Local AI Culling & Batch Workflow",
  },
  {
    id: "optics",
    src: "./videos/promo-optics.mp4",
    poster: "./videos/promo-optics-poster.jpg",
    titleZh: "16-bit 光学暗房与 60fps WebGL2 引擎",
    titleEn: "16-Bit Optical Pipeline & WebGL2 Engine",
  },
];

export const HIGHLIGHTS: HighlightItem[] = [
  {
    id: "skin",
    titleZh: "真实肤质精修",
    titleEn: "Authentic Skin Retouching",
    descZh: "四频中性灰磨皮留住原生毛孔，独立祛痘留痣；内置幼童柔护锁，自动限制液化与磨皮上限。",
    descEn: "4-band neutral-gray separation preserves real pores and moles, with built-in child-safe limits against over-retouching.",
  },
  {
    id: "raw",
    titleZh: "16-bit RAW 与 AI 追色",
    titleEn: "16-Bit RAW & AI Color Match",
    descZh: "内置 LibRaw 直读主流相机原片，60fps 无损实时调色，支持肤色保护参考追色与 3D LUT 导出。",
    descEn: "Built-in LibRaw decodes ARW, CR3, NEF, and RAF at 60fps with skin-protected reference color matching and LUT export.",
  },
  {
    id: "tether",
    titleZh: "桌面 × 手机相机联机",
    titleEn: "Desktop × Mobile Camera Tether",
    descZh: "Android OTG 有线直连相机实时取景拍传，内置 QUIC P2P 隧道在户外调用家中显卡满血出片。",
    descEn: "USB-C OTG tethered live view and shoot-and-transfer on Android, paired with encrypted QUIC P2P access to your home GPU.",
  },
  {
    id: "offline",
    titleZh: "纯本地离线开源",
    titleEn: "100% Local & Open Source",
    descZh: "默认零云端上传，PathGuard 物理禁止覆盖原片，Apache 2.0 免费开源，告别按张计费。",
    descEn: "Photos never leave your machine by default. PathGuard protects originals from overwrites under Apache 2.0.",
  },
];

export const RELEASES_STATIC: ReleaseNote[] = [
  {
    version: "v0.4.1",
    date: "2026-12-25",
    zh: "全新双栏专业设置中心与首次启动硬件匹配模型引导、引擎多阶段启动加载界面与 Windows 零弹窗冷启动加固、ONNX FP16 NaN 安全回退与 WebGL2 D3D11/WebView2 CORS 稳定性修复、全前端与 P2P/Tailscale 多轮严格审计加固、匿名数据飞轮与官方 HTTPS 遥测对接，以及官网同源发布快照与 Beta/正式版双通道自动更新。",
    en: "Redesigned two-pane Studio Settings & first-run GPU-matched model setup dialog, multi-stage engine startup splash screen with zero-console Windows launch hardening, ONNX FP16 NaN fallback and WebGL2 D3D11/WebView2 CORS fixes, comprehensive frontend/P2P/Tailscale audit hardening, opt-in telemetry flywheel, and same-origin website release snapshots with dual Beta/Stable update channels.",
  },
  {
    version: "v0.4.0",
    date: "2026-12-12",
    zh: "全面神经网络算子化升级（内置 13 款 Apache-2.0/MIT 真实 MIT-Adobe FiveK 摄影师与 16-bit DSLR RAW 训练 ONNX 模型：3D LUT 智能调色、3D 骨相感知 NAFNet 中性灰与除皱、5 类皮肤病灶分割、可微双图反推、抗白纱发灰去雾、AI 自动水平透视扶正、双语口语意图路由）、原生零配置 CUDA + 60fps WebGL2 暗房、60MP 连拍睁眼换眼、18+ 双光源相机 DCP 与 75+ 镜头配置，以及本地 GGUF 视觉模型自动托管。",
    en: "Full commercial-safe neural operator suite (13 bundled Apache-2.0/MIT ONNX models trained on MIT-Adobe FiveK photographer & 16-bit DSLR RAW portraits: Adaptive 3D LUT, 3D-bone-aware NAFNet neutral gray & dewrinkle, 5-class skin lesion seg, differentiable pair inference, white-gown-safe dehaze, AI Auto-Upright, bilingual intent router), zero-config native CUDA + 60fps WebGL2 darkroom, 60MP burst open-eye swap, 18+ dual-illuminant camera DCPs & 75+ lens profiles, and managed local GGUF VLM runtime.",
  },
  {
    version: "v0.3.0",
    date: "2026-12-11",
    zh: "严格串行 8GB 显存调度与 11 槽位全量最高画质 AI 默认解锁、BeautyGRPO 多频段融合精修、物理机顶闪/棚拍 3D 重打光引擎，以及可选自备 Google Cloud GPU 算力。",
    en: "Strict serial 8 GB VRAM orchestration with all 11 max-quality AI slots unlocked by default, multi-band BeautyGRPO fusion, physical flash/studio 3D relighting, and optional BYO Google Cloud GPU compute.",
  },
  {
    version: "v0.2.2",
    date: "2026-12-09",
    zh: "统一双端视觉图标，升级重型本地 AI 感知引擎与签名 Android APK 发布流水线。",
    en: "Unified desktop and mobile iconography, upgraded heavy local AI perception, and signed Android APK releases.",
  },
  {
    version: "v0.2.1",
    date: "2026-12-09",
    zh: "加固 Android OTG USB PTP 相机实时取景与拍传稳定性，优化单手暗房交互。",
    en: "Hardened Android OTG USB PTP live view and capture stability with streamlined one-hand controls.",
  },
  {
    version: "v0.2.0",
    date: "2026-12-09",
    zh: "上线 Sony USB PTP 实时监看拍传、应用内 APK 自动更新与免公网 IP 的 QUIC P2P 家庭显卡隧道。",
    en: "Added native Sony USB PTP live view, in-app APK updater, and zero-public-IP QUIC P2P home GPU tunneling.",
  },
  {
    version: "v0.1.0",
    date: "2026-12-08",
    zh: "首发 Windows 独立离线安装包，集成 LibRaw 16-bit 解码、WebGL2 60fps 暗房与 300 DPI 证件照排版。",
    en: "Initial standalone Windows offline installer with 16-bit LibRaw decoding, 60fps WebGL2 darkroom, and 300 DPI ID sheets.",
  },
];

export const FAQ_ITEMS: FaqItem[] = [
  {
    qZh: "照片会上传云端吗？",
    aZh: "默认 100% 本地离线运行，原片永不离机；如需个人远程算力，支持绑定自建 GPU 节点。",
    qEn: "Are photos uploaded to the cloud?",
    aEn: "100% local offline by default. Originals never leave your device, with optional self-hosted GPU endpoints.",
  },
  {
    qZh: "没有独立显卡可以运行吗？",
    aZh: "可以。核心精修、LibRaw 转档与 60fps 预览在核显与 CPU 上均可流畅运行（建议 16 GB 内存）；重型 ONNX 模型推荐 8 GB+ 独显。",
    qEn: "Does it run without a discrete GPU?",
    aEn: "Yes. Core retouching, RAW decoding, and 60fps previews run on CPU/iGPU (16 GB RAM recommended); heavy ONNX models benefit from 8 GB+ VRAM.",
  },
  {
    qZh: "支持哪些相机 RAW 格式？",
    aZh: "内置 LibRaw 开箱直读索尼 .ARW、佳能 .CR2/.CR3、尼康 .NEF、富士 .RAF、徕卡 .DNG、HEIC 与 16-bit TIFF。",
    qEn: "Which camera RAW formats are supported?",
    aEn: "Native LibRaw reads Sony .ARW, Canon .CR2/.CR3, Nikon .NEF, Fujifilm .RAF, Leica .DNG, HEIC, and 16-bit TIFF out of the box.",
  },
  {
    qZh: "Windows 首次安装出现安全拦截提示怎么办？",
    aZh: "开源社区构建暂未购买商业 EV 签名证书，在 SmartScreen 弹窗中点击「更多信息」→「仍要运行」，并可对照 GitHub Releases 中的 SHA256 校验。",
    qEn: "Why does Windows SmartScreen show a warning?",
    aEn: "Community open-source builds lack a paid EV certificate. Choose More info → Run anyway and verify hashes against SHA256SUMS.txt on GitHub Releases.",
  },
];

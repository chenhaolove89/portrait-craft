// Stored defaults are part of the PC1/PC2 format. Never translate author data or recipe fields.
export const presetDefaults = {
  retouch: "商业精修",
  community: "社区分享",
  shared: "分享预设",
  communityPreset: "社区预设",
  pc2Note: "PC2 开放协议离线解码（已剥离单图路径）",
  imported: "导入预设",
  code: "分享码",
  pc2Sections: (count: number) => `包含 ${count} 个白盒板块`,
  legacy: "旧版导入",
  lightroom: "Lightroom 导入",
} as const;

// The PixCake importer accepts these source parameter names verbatim.
export const PIXCAKE_PORTRAIT_TEMPLATE = [
  "中性灰磨皮 55",
  "磨皮 45",
  "肤色美白 50",
  "祛黑眼圈 45",
  "祛法令纹 35",
  "祛眼袋 40",
  "瘦脸 25",
  "衣服祛褶 45",
].join("\n");

export const PIXCAKE_SCENE_TEMPLATE = [
  "曝光 18",
  "对比度 12",
  "高光 -25",
  "阴影 22",
  "色温 15",
  "色调 6",
  "自然饱和度 14",
  "饱和度 -8",
].join("\n");

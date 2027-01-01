import type { BurstGroup, PhotoCullAnalysis } from "../types/api";

// Only this adapter interprets the original engine's Chinese culling vocabulary.
const legacy: Record<string, string> = {
  "闭眼": "closed_eye", "眼部跑焦": "blurry_eye", "跑焦": "blurry_eye", "主体跑焦": "blurry_subject",
  "张嘴": "awkward_mouth", "张嘴抓拍": "awkward_mouth", "微笑眯眼": "squint", "全员睁眼": "all_open",
  "眼部睁开": "open", "眼部锐利": "sharp_eye", "主体清晰": "sharp_subject", "自然微笑": "smile",
  "高审美光影": "light", "面部过曝": "overexposed", "边缘截断": "cropped", "无人脸回退": "no_face",
  "轻微柔焦": "soft_focus", "面部欠曝": "face_underexposed", "构图截断": "cropped",
  "人工最佳": "manual_best", "建议弃片": "reject", "弃片": "reject", "弃": "reject",
};

// Codes from the engine take precedence over legacy labels. Early desktop drafts used tag_codes.
const aliases: Record<string, string> = {
  eyes_closed: "closed_eye", eyes_blurry: "blurry_eye", subject_blurry: "blurry_subject",
  smile_squint: "squint", all_eyes_open: "all_open", eyes_open: "open",
  eyes_sharp: "sharp_eye", subject_sharp: "sharp_subject", natural_smile: "smile",
  good_lighting: "light", face_overexposed: "overexposed", edge_clipped: "cropped",
};

export function tagCode(tag: string, code?: string): string {
  if (code) return Object.hasOwn(aliases, code) ? aliases[code] : code;
  const value = tag.replace(/^人物\s*#?\d+\s*/, "");
  if (Object.hasOwn(legacy, value)) return legacy[value];
  if (/闭眼/.test(value)) return "closed_eye";
  if (/跑焦/.test(value)) return "blurry_eye";
  if (/张嘴/.test(value)) return "awkward_mouth";
  if (/过曝/.test(value)) return "overexposed";
  if (/截断/.test(value)) return "cropped";
  if (/弃/.test(value)) return "reject";
  return tag;
}

export function tagTone(code: string, loupe = false) {
  if (["closed_eye", "blurry_eye", "blurry_subject"].includes(code)
    || (loupe && ["overexposed", "cropped"].includes(code))) return "warn";
  return code === "awkward_mouth" ? "info" : "ok";
}

export function hasIssue(photo: PhotoCullAnalysis, issue: "closed_eye" | "blurry_eye" | "awkward_mouth") {
  return photo[`has_${issue}`] ?? photo.tags.some((tag, index) => {
    const code = tagCode(tag, photo.reason_codes?.[index] ?? photo.tag_codes?.[index]);
    return code === issue || (issue === "blurry_eye" && code === "blurry_subject");
  });
}

export function manualTags(photo: PhotoCullAnalysis, best: boolean) {
  const kept = photo.tags.flatMap((tag, index) => {
    const code = tagCode(tag, photo.reason_codes?.[index] ?? photo.tag_codes?.[index]);
    return code === "manual_best" || (best && code === "reject") ? [] : [{ tag, code }];
  });
  if (best) kept.unshift({ tag: "人工最佳", code: "manual_best" });
  return { tags: kept.map(({ tag }) => tag), reason_codes: kept.map(({ code }) => code) };
}

export function wasManual(group: BurstGroup) {
  const code = group.reason_code ?? group.reason_codes?.[0];
  return code != null ? code === "manual_best" : /^人工指定冠军：/.test(group.reason);
}

export function singletonLabel(value: string) {
  return value.replace(/^(?:手工)?连拍组/, "单拍");
}

export const legacyPatterns = {
  person: /^人物\s*(#?[A-Z0-9]+)$/,
  numberedTag: /^人物\s*(#?\d+)/,
  burst: /^连拍组 (.+)$/,
  single: /^单拍 (.+)$/,
  manualBurst: /^手工连拍组 (.+)$/,
  manualSingle: /^手工独立组 (.+)$/,
  champion: /^人工指定冠军：(.+)$/,
  result: /；组内检出 /,
  closed: /^(\d+) 张闭眼$/,
  blurry: /^(\d+) 张跑焦$/,
  top: /^连拍 (\d+) 张中综合最佳（眼部锐度 (\d+) · 总分 (\d+)）$/,
  clear: /^组内 (\d+) 张中唯一全员睁眼且眼部合焦最锐（锐度 (\d+)）$/,
  relative: /^组内 (\d+) 张中相对最优，但仍存在 (.*)$/,
  sharp: /^单拍人像 · 全员睁眼且合焦清晰（总分 (\d+)）$/,
  defects: /^单拍存在缺陷：(.*)$/,
  closedReject: /^检测到闭眼（(.*)），建议弃片$/,
  blurryReject: /^眼部跑焦失焦（锐度 (\d+)），建议弃片$/,
  weakReject: /^综合表现较弱（(\d+) 分），建议弃片$/,
  mouthReject: /^非自然张嘴抓拍，综合低于组内冠军$/,
  lower: /^组内第 (\d+) 名，明显逊于同组冠军$/,
  backup: /^组内优质备选（第 (\d+) 名 · 总分 (\d+)）$/,
};

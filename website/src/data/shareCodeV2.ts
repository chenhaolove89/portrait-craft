/**
 * Open Preset v2 (`PC2-`) RFC 1950 zlib + Base64URL codec & deep-link builder
 * Byte-compatible with Python `portrait_craft.core.community` and Desktop `shareCodeV2.ts`.
 */

export type PresetKindV2 = "portrait" | "scene" | "combo" | "modifier";

export const KIND_LABELS: Record<PresetKindV2, { zh: string; en: string }> = {
  portrait: { zh: "人物预设", en: "Portrait" },
  scene: { zh: "场景色彩", en: "Scene" },
  combo: { zh: "一键组合", en: "Combo" },
  modifier: { zh: "专项微调", en: "Modifier" },
};

export const SCOPE_LABELS: Record<string, { zh: string; en: string }> = {
  "portrait.skin": { zh: "肤质底妆", en: "Skin" },
  "portrait.wrinkle_detail": { zh: "祛纹细节", en: "Details" },
  "portrait.makeup": { zh: "妆容", en: "Makeup" },
  "portrait.face_reshape": { zh: "面部微调", en: "Face" },
  "portrait.body_reshape": { zh: "体态塑形", en: "Body" },
  "portrait.clothing": { zh: "衣物整理", en: "Clothing" },
  "scene.tone_color": { zh: "影调色彩", en: "Tone" },
  "scene.hsl_grading": { zh: "HSL与色轮", en: "HSL & Wheels" },
  "scene.regions": { zh: "分区调色", en: "Regions" },
  "scene.lighting_backdrop": { zh: "重打光/背景", en: "Lighting" },
  "scene.lut": { zh: "3D LUT", en: "3D LUT" },
  "scene.detail_effects": { zh: "细节暗角", en: "Effects" },
};

export interface Pc2PresetData {
  kind: PresetKindV2;
  name: string;
  category: string;
  description: string;
  tags: string[];
  author: { name: string; url?: string; license?: string };
  scopes: string[];
  default_strength: number;
  child_safe: boolean;
  strengths: Record<string, number | boolean | string>;
  adjustments: Record<string, unknown>;
}

const NON_PORTABLE_KEYS = new Set([
  "framing",
  "local_adjustments",
  "repairs",
  "mask_corrections",
  "dodge_burn_strokes",
  "frequency_separation",
  "liquify_strokes",
  "liquify_freeze_strokes",
]);

function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function base64UrlToBytes(b64url: string): Uint8Array {
  let b64 = b64url.trim().replace(/-/g, "+").replace(/_/g, "/");
  while (b64.length % 4) b64 += "=";
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function zlibCompress(input: Uint8Array): Promise<Uint8Array> {
  if (typeof CompressionStream === "undefined") {
    throw new Error("当前浏览器不支持 CompressionStream 压缩接口。");
  }
  const cs = new CompressionStream("deflate");
  const writer = cs.writable.getWriter();
  await writer.write(input as unknown as BufferSource);
  await writer.close();
  const buf = await new Response(cs.readable).arrayBuffer();
  return new Uint8Array(buf);
}

async function zlibDecompress(input: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("当前浏览器不支持 DecompressionStream 解压接口。");
  }
  const ds = new DecompressionStream("deflate");
  const writer = ds.writable.getWriter();
  await writer.write(input as unknown as BufferSource);
  await writer.close();
  const buf = await new Response(ds.readable).arrayBuffer();
  if (buf.byteLength > 262_144) {
    throw new Error("分享码解压体积超过 256 KB 安全上限。");
  }
  return new Uint8Array(buf);
}

function stripNonPortableAdjustments(adjustments?: Record<string, unknown>): Record<string, unknown> {
  if (!adjustments || typeof adjustments !== "object") return {};
  const clean: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(adjustments)) {
    if (NON_PORTABLE_KEYS.has(k)) continue;
    clean[k] = v;
  }
  return clean;
}

export async function encodePc2ShareCode(data: Pc2PresetData): Promise<string> {
  const cleanAdj = stripNonPortableAdjustments(data.adjustments);
  const compact: Record<string, unknown> = {
    v: 2,
    k: data.kind,
    n: String(data.name || "开放预设").trim().slice(0, 60),
    c: String(data.category || "社区分享").trim().slice(0, 40),
    sc: data.scopes.length ? data.scopes : [data.kind === "scene" ? "scene.tone_color" : "portrait.skin"],
  };
  if (data.description?.trim()) compact.d = data.description.trim().slice(0, 240);
  if (data.tags?.length) compact.t = data.tags.slice(0, 12);
  if (data.author?.name) compact.a = { name: data.author.name.slice(0, 60), license: data.author.license || "CC0-1.0" };
  if (Math.abs((data.default_strength ?? 1) - 1) > 1e-4) compact.ds = Number(data.default_strength.toFixed(3));
  if (data.child_safe) compact.cs = true;
  if (data.strengths && Object.keys(data.strengths).length > 0) compact.ps = data.strengths;
  if (Object.keys(cleanAdj).length > 0) compact.pa = cleanAdj;

  const jsonBytes = new TextEncoder().encode(JSON.stringify(compact));
  const compressed = await zlibCompress(jsonBytes);
  return `PC2-${bytesToBase64Url(compressed)}`;
}

export async function decodePc2ShareCode(rawInput: string): Promise<Pc2PresetData> {
  const trimmed = String(rawInput || "").trim();
  let token = "";
  if (/^(?:https?|portraitcraft):\/\//i.test(trimmed)) {
    try {
      const url = new URL(trimmed);
      const q = url.searchParams.get("code") || url.searchParams.get("preset") || "";
      if (q.startsWith("PC2-")) token = q.trim();
    } catch {
      // fall through
    }
  }
  if (!token) {
    const match = trimmed.match(/PC2-[A-Za-z0-9_-]{12,}/);
    if (match) token = match[0];
  }
  if (!token) throw new Error("未识别到有效的 PC2- 分享码。");

  const bytes = base64UrlToBytes(token.slice(4));
  const inflated = await zlibDecompress(bytes);
  const parsed = JSON.parse(new TextDecoder().decode(inflated)) as Record<string, unknown>;
  if (!parsed || parsed.v !== 2 || !Array.isArray(parsed.sc)) {
    throw new Error("PC2 分享码数据结构无效。");
  }
  const kindRaw = String(parsed.k || "scene");
  const kind: PresetKindV2 =
    kindRaw === "portrait" || kindRaw === "scene" || kindRaw === "combo" || kindRaw === "modifier"
      ? kindRaw
      : "scene";
  const rawAuthor = (parsed.a && typeof parsed.a === "object" ? parsed.a : {}) as Record<string, unknown>;
  return {
    kind,
    name: String(parsed.n || "分享预设").slice(0, 60),
    category: String(parsed.c || "社区分享").slice(0, 40),
    description: String(parsed.d || "").slice(0, 240),
    tags: Array.isArray(parsed.t) ? parsed.t.map(String).slice(0, 12) : [],
    author: {
      name: String(rawAuthor.name || "Community Creator").slice(0, 60),
      url: typeof rawAuthor.url === "string" && rawAuthor.url.startsWith("https://") ? rawAuthor.url : undefined,
      license: typeof rawAuthor.license === "string" ? rawAuthor.license : "CC0-1.0",
    },
    scopes: parsed.sc.map(String),
    default_strength: typeof parsed.ds === "number" ? parsed.ds : 1.0,
    child_safe: Boolean(parsed.cs),
    strengths:
      parsed.ps && typeof parsed.ps === "object"
        ? (parsed.ps as Record<string, number | boolean | string>)
        : {},
    adjustments: stripNonPortableAdjustments(
      parsed.pa && typeof parsed.pa === "object" ? (parsed.pa as Record<string, unknown>) : {},
    ),
  };
}

export function buildDeepLinkInstallUrl(code: string): string {
  return `portraitcraft://preset/install?code=${encodeURIComponent(code)}`;
}

export function buildPcPresetV2Json(data: Pc2PresetData): string {
  const now = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
  const slug = data.name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_|_$/g, "")
    .slice(0, 24) || "preset";
  return JSON.stringify(
    {
      schema: "portrait-craft.preset",
      version: 2,
      id: `community:${data.kind}:${slug}`,
      kind: data.kind,
      name: data.name,
      category: data.category,
      tags: data.tags,
      description: data.description,
      builtin: false,
      favorite: false,
      author: {
        name: data.author.name || "Portrait Craft Community",
        license: data.author.license || "CC0-1.0",
      },
      origin: {
        source: "community",
        imported_at: now,
        fidelity_note: "100% 白盒参数，支持双槽位叠加与微调",
      },
      scopes: data.scopes,
      default_strength: data.default_strength ?? 1.0,
      child_safe: Boolean(data.child_safe),
      payload: {
        strengths: data.strengths,
        adjustments: stripNonPortableAdjustments(data.adjustments),
      },
      created_at: now,
      updated_at: now,
    },
    null,
    2,
  );
}

export function downloadPcPresetFile(data: Pc2PresetData): void {
  const blob = new Blob([buildPcPresetV2Json(data)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const safeName = (data.name || "portrait-craft-preset")
    .replace(/[\\/:*?"<>|\s]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
    .toLowerCase();
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeName || "preset"}.pcpreset`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

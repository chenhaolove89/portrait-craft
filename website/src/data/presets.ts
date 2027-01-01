import { PresetError, WIRE_DEFAULTS } from "./presetError";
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
  metaTag?: string;
  description?: string;
  preset: string;
  strengths: Record<string, number | boolean | string>;
  adjustments?: Record<string, unknown>;
  pc2?: Pc2PresetData;
}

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
    name: item.name || WIRE_DEFAULTS.name,
    category: item.category || WIRE_DEFAULTS.category,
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
    n: String(item.name || WIRE_DEFAULTS.name).slice(0, 48),
    c: String(item.category || WIRE_DEFAULTS.category).slice(0, 24),
    d: String(item.description || item.metaTag || "").slice(0, 140),
    p: String(item.preset || "commercial_portrait"),
    s: item.strengths && typeof item.strengths === "object" ? item.strengths : {},
  };
  if (item.adjustments && typeof item.adjustments === "object") {
    compact.a = item.adjustments;
  }
  return `PC1-${utf8ToBase64Url(JSON.stringify(compact))}`;
};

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
  if (!trimmed) throw new PresetError("empty");

  if (!PRESET_JSON_START.test(trimmed) && /PC2-[A-Za-z0-9_-]{12,}/.test(trimmed)) {
    return toPresetCard(await decodePc2ShareCode(trimmed), `decoded-v2-${Date.now()}`);
  }
  return parsePresetInput(trimmed);
}

/** Synchronous parser for PC1-, .pcpreset v2 JSON, and legacy v1 JSON. */
export const parsePresetInput = (rawInput: string): PresetItem => {
  const trimmed = String(rawInput || "").trim();
  if (!trimmed) throw new PresetError("empty");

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
      throw new PresetError("version");
    }
    const strengths = (data.s && typeof data.s === "object" ? data.s : {}) as Record<string, number | boolean | string>;
    const adjustments = data.a && typeof data.a === "object" ? (data.a as Record<string, unknown>) : undefined;
    const inferred = inferKindAndScopes(strengths, adjustments);
    return {
      id: `decoded-${Date.now()}`,
      name: String(data.n || "").slice(0, 48),
      kind: inferred.kind,
      scopes: inferred.scopes,
      childSafe: data.p === "child_safe",
      category: String(data.c || "").slice(0, 24),
      description: String(data.d || "").slice(0, 140),
      source: "community",
      author: "",
      preset: data.p,
      strengths,
      adjustments,
    };
  }

  const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
  if (!jsonMatch) throw new PresetError("invalid");
  const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;

  if (parsed.schema === "portrait-craft.preset" && parsed.version === 2) {
    const payload = presetRecord(parsed.payload) ?? {};
    const kindRaw = String(parsed.kind || "scene");
    const kind: PresetKindV2 =
      kindRaw === "portrait" || kindRaw === "scene" || kindRaw === "combo" || kindRaw === "modifier"
        ? kindRaw
        : "scene";
    const rawAuthor = presetRecord(parsed.author) ?? {};
    return toPresetCard(
      {
        name: String(parsed.name || "").slice(0, 60),
        kind,
        scopes: Array.isArray(parsed.scopes) ? parsed.scopes.map(String) : ["scene.tone_color"],
        child_safe: Boolean(parsed.child_safe),
        tags: Array.isArray(parsed.tags) ? parsed.tags.map(String) : [],
        category: String(parsed.category || "").slice(0, 40),
        description: String(parsed.description || ""),
        author: {
          name: String(rawAuthor.name || ""),
          url:
            typeof rawAuthor.url === "string" && rawAuthor.url.startsWith("https://") ? rawAuthor.url : undefined,
          license: typeof rawAuthor.license === "string" ? rawAuthor.license : null,
        },
        default_strength: typeof parsed.default_strength === "number" ? parsed.default_strength : 1,
        strengths: (presetRecord(payload.strengths) ?? {}) as Record<string, number | boolean | string>,
        adjustments: presetRecord(payload.adjustments) ?? {},
        role_profiles: presetRecord(parsed.role_profiles),
        combo_refs: presetRecord(parsed.combo_refs),
        lut_bundle: presetRecord(payload.lut_bundle),
      },
      String(parsed.id || `pcpreset-${Date.now()}`),
    );
  }

  if (parsed.kind === "portrait-craft.preset-library" && Array.isArray(parsed.presets) && parsed.presets.length > 0) {
    const first = parsed.presets[0] as Record<string, unknown>;
    const rec = (first.recipe || {}) as Record<string, unknown>;
    const strengths = (rec.strength_overrides || rec.strengths || {}) as Record<string, number | boolean | string>;
    const adjustments = rec.adjustments as Record<string, unknown> | undefined;
    const inferred = inferKindAndScopes(strengths, adjustments);
    return {
      id: `json-${Date.now()}`,
      name: String(first.name || "").slice(0, 48),
      kind: inferred.kind,
      scopes: inferred.scopes,
      category: String(first.category || "").slice(0, 24),
      source: "community",
      author: "",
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
      name: String(parsed.name || parsed.display_name || "").slice(0, 48),
      kind: inferred.kind,
      scopes: inferred.scopes,
      category: String(parsed.category || "").slice(0, 24),
      source: "community",
      author: "",
      preset: String(parsed.preset || "commercial_portrait"),
      strengths,
      adjustments,
    };
  }
  throw new PresetError("missingPayload");
};

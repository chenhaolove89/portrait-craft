import { presetDefaults } from "../i18n/protocol";
import { tr } from "../i18n";
/**
 * Desktop `PC2-` (RFC 1950 zlib + Base64URL) share codec & deep-link helper.
 * Byte-compatible with Python `portrait_craft.core.community` and website `shareCodeV2.ts`.
 */

import { PORTRAIT_SCOPES, SCENE_SCOPES } from "./presetStack";
import type { PresetKind, PresetScope, PresetV2, PresetV2CreatePayload } from "../types/api";

const VALID_SCOPES = new Set<string>([...PORTRAIT_SCOPES, ...SCENE_SCOPES]);

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

export const PC2_PREFIX = "PC2-";
export const DEEP_LINK_SCHEME = "portraitcraft";
export const GITHUB_PRESET_ISSUE_BASE =
  "https://github.com/chenhaolove89/portrait-craft/issues/new";

const MAX_CODE_LENGTH = 65_536;
const MAX_PAYLOAD_BYTES = 262_144;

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
  const stream = new Blob([input.slice().buffer]).stream().pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function zlibDecompress(input: Uint8Array): Promise<Uint8Array> {
  let bytes = 0;
  const limit = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      bytes += chunk.byteLength;
      if (bytes > MAX_PAYLOAD_BYTES) throw new Error(tr("shareCodeV2.expandedCodeExceedsThe256Kb"));
      controller.enqueue(chunk);
    },
  });
  const stream = new Blob([input.slice().buffer]).stream()
    .pipeThrough(new DecompressionStream("deflate"))
    .pipeThrough(limit);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function stripNonPortable(adj: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!adj || typeof adj !== "object") return {};
  const clean: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(adj)) {
    if (NON_PORTABLE_KEYS.has(k)) continue;
    clean[k] = v;
  }
  return clean;
}

export async function encodePc2ShareCode(
  preset: Pick<
    PresetV2,
    | "kind"
    | "name"
    | "category"
    | "description"
    | "tags"
    | "author"
    | "scopes"
    | "default_strength"
    | "child_safe"
    | "role_profiles"
    | "combo_refs"
    | "payload"
  >,
): Promise<string> {
  const cleanAdj = stripNonPortable(preset.payload.adjustments as unknown as Record<string, unknown>);
  const compact: Record<string, unknown> = {
    v: 2,
    k: preset.kind,
    n: preset.name.trim().slice(0, 60),
    c: (preset.category || presetDefaults.community).trim().slice(0, 40),
    sc: [...preset.scopes],
  };
  if (preset.description?.trim()) compact.d = preset.description.trim().slice(0, 240);
  if (preset.tags?.length) compact.t = preset.tags.slice(0, 12);
  if (preset.author?.name) {
    compact.a = {
      name: preset.author.name.slice(0, 60),
      ...(preset.author.url?.startsWith("https://") ? { url: preset.author.url } : {}),
      license: preset.author.license || "CC0-1.0",
    };
  }
  if (Math.abs((preset.default_strength ?? 1) - 1) > 1e-4) {
    compact.ds = Number(preset.default_strength.toFixed(3));
  }
  if (preset.child_safe) compact.cs = true;
  if (preset.role_profiles) compact.rp = preset.role_profiles;
  if (preset.combo_refs) compact.cr = preset.combo_refs;
  if (preset.payload.strengths && Object.keys(preset.payload.strengths).length > 0) {
    compact.ps = preset.payload.strengths;
  }
  if (Object.keys(cleanAdj).length > 0) {
    compact.pa = cleanAdj;
  }
  if (preset.payload.lut_bundle) {
    compact.lb = {
      asset_id: preset.payload.lut_bundle.asset_id,
      name: preset.payload.lut_bundle.name,
      strength: preset.payload.lut_bundle.strength,
    };
  }

  const bytes = new TextEncoder().encode(JSON.stringify(compact));
  if (bytes.byteLength > MAX_PAYLOAD_BYTES) throw new Error(tr("shareCodeV2.presetExceeds256Kb"));
  const compressed = await zlibCompress(bytes);
  const code = `${PC2_PREFIX}${bytesToBase64Url(compressed)}`;
  if (code.length > MAX_CODE_LENGTH) throw new Error(tr("shareCodeV2.codeTooLongExportAPcpreset"));
  return code;
}

export async function decodePc2ShareCodeOffline(rawInput: string): Promise<PresetV2CreatePayload> {
  const trimmed = String(rawInput || "").trim();
  let token = "";
  if (/^(?:https?|portraitcraft):\/\//i.test(trimmed)) {
    try {
      const url = new URL(trimmed);
      const q = url.searchParams.get("code") || url.searchParams.get("preset") || "";
      if (q.startsWith(PC2_PREFIX)) token = q.trim();
    } catch {
      // fall through
    }
  }
  if (!token) {
    const match = trimmed.match(/PC2-[A-Za-z0-9_-]{12,}/);
    if (match) token = match[0];
  }
  if (!token) throw new Error(tr("shareCodeV2.noValidPc2CodeFound"));
  if (token.length > MAX_CODE_LENGTH) throw new Error(tr("shareCodeV2.codeExceedsTheLengthLimit"));

  const inflated = await zlibDecompress(base64UrlToBytes(token.slice(PC2_PREFIX.length)));
  const rawParsed: unknown = JSON.parse(new TextDecoder().decode(inflated));
  if (!isPlainObject(rawParsed) || rawParsed.v !== 2 || !Array.isArray(rawParsed.sc) || rawParsed.sc.length === 0) {
    throw new Error(tr("shareCodeV2.invalidPc2CodeStructure"));
  }
  const data = rawParsed;
  const rawScopes: unknown[] = rawParsed.sc;
  const validatedScopes = Array.from(
    new Set(
      rawScopes
        .map(String)
        .filter((sc: string): sc is PresetScope => VALID_SCOPES.has(sc)),
    ),
  );
  if (validatedScopes.length === 0) {
    throw new Error(tr("shareCodeV2.thePc2CodeHasNoValid"));
  }
  const kindRaw = typeof data.k === "string" ? data.k.trim() : "";
  if (kindRaw !== "portrait" && kindRaw !== "scene" && kindRaw !== "combo" && kindRaw !== "modifier") {
    throw new Error(tr("shareCodeV2.unsupportedPresetTypeInPc2Code", { value: kindRaw || tr("shareCodeV2.empty") }));
  }
  const kind: PresetKind = kindRaw;
  if (kind === "portrait" && validatedScopes.some((sc) => !sc.startsWith("portrait."))) {
    throw new Error(tr("shareCodeV2.portraitPresetsCanOnlyContainPortrait"));
  }
  if (kind === "scene" && validatedScopes.some((sc) => !sc.startsWith("scene."))) {
    throw new Error(tr("shareCodeV2.scenePresetsCanOnlyContainScene"));
  }
  const rawAuthor = isPlainObject(data.a) ? data.a : {};
  const trimmedName = typeof data.n === "string" ? data.n.trim() : "";
  const trimmedCategory = typeof data.c === "string" ? data.c.trim() : "";
  const trimmedAuthorName = typeof rawAuthor.name === "string" ? rawAuthor.name.trim() : "";
  const rawStrength = typeof data.ds === "number" && Number.isFinite(data.ds) ? data.ds : 1.0;
  const clampedStrength = Math.max(0, Math.min(1.5, rawStrength));
  return {
    kind,
    name: (trimmedName || presetDefaults.communityPreset).slice(0, 60),
    category: (trimmedCategory || presetDefaults.community).slice(0, 40),
    tags: Array.isArray(data.t)
      ? Array.from(new Set(data.t.map((item) => String(item).trim()).filter(Boolean))).slice(0, 12)
      : [presetDefaults.community],
    description: typeof data.d === "string" ? data.d.trim().slice(0, 240) : "",
    author: {
      name: (trimmedAuthorName || "Community Creator").slice(0, 60),
      url: typeof rawAuthor.url === "string" && rawAuthor.url.startsWith("https://") ? rawAuthor.url : null,
      license: typeof rawAuthor.license === "string" && rawAuthor.license.trim() ? rawAuthor.license.trim() : "CC0-1.0",
    },
    origin: {
      source: "community",
      imported_at: new Date().toISOString(),
      fidelity_note: presetDefaults.pc2Note,
    },
    scopes: validatedScopes,
    default_strength: clampedStrength,
    child_safe: Boolean(data.cs),
    role_profiles: isPlainObject(data.rp) ? (data.rp as unknown as PresetV2["role_profiles"]) : null,
    payload: {
      strengths: (isPlainObject(data.ps) ? data.ps : {}) as PresetV2["payload"]["strengths"],
      adjustments: stripNonPortable(
        isPlainObject(data.pa) ? data.pa : {},
      ) as PresetV2["payload"]["adjustments"],
      lut_bundle: (isPlainObject(data.lb) ? data.lb : null) as unknown as PresetV2["payload"]["lut_bundle"],
    },
    combo_refs: (isPlainObject(data.cr) ? data.cr : null) as unknown as PresetV2["combo_refs"],
  };
}

export function isPortraitCraftDeepLink(raw: string): boolean {
  const lower = String(raw || "").trim().toLowerCase();
  return lower.startsWith(`${DEEP_LINK_SCHEME}://preset/install?`);
}

export function buildGitHubSubmitUrl(preset: Pick<PresetV2, "kind" | "name" | "category">, code: string): string {
  const kindLabel: Record<PresetKind, string> = {
    portrait: tr("deepLinkInstallDialog.portraitPreset"),
    scene: tr("deepLinkInstallDialog.sceneColor"),
    combo: tr("deepLinkInstallDialog.comboPreset"),
    modifier: tr("deepLinkInstallDialog.targetedAdjustment"),
  };
  const params = new URLSearchParams({
    template: "preset-share.yml",
    labels: "preset-share",
    title: `[${kindLabel[preset.kind]}] ${preset.name}`,
    preset_name: preset.name,
    category: preset.category || presetDefaults.community,
    payload: code,
  });
  return `${GITHUB_PRESET_ISSUE_BASE}?${params.toString()}`;
}

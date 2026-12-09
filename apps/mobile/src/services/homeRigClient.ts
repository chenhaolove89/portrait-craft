/** Home workstation (BYOC) pairing & authenticated remote API client for Portrait Craft Mobile. */

import {
  HUE_BAND_ORDER,
  type HomeRigConnection,
  type HomeRigNodeInfo,
  type MobileColorRecipe,
  type MobilePortraitStrengths,
  type MobileReshapeStrengths,
  type MobileSceneAiSettings,
  type PairingPayload,
  type PerFaceOverrideMap,
  type PreviewCropRect,
  type RemoteFolderImage,
  type RemoteTetherSession,
  type RemoteUploadResult,
  type RemoteWebpPreviewResponse,
} from "../types/mobile";

const CHILD_SAFE_PRESETS = new Set([
  "natural_family",
  "natural_portrait",
  "child_safe",
  "backlit_warm",
  "cool_glow_portrait",
  "vivid_portrait",
]);

const FACE_RESHAPE_KEYS: readonly (keyof MobileReshapeStrengths)[] = [
  "jaw_slim",
  "face_scale",
  "eye_size",
  "nose_width",
  "smile_lift",
  "hairline_height",
  "hair_volume",
];

const BODY_RESHAPE_KEYS: readonly (keyof MobileReshapeStrengths)[] = [
  "waist_slim",
  "arm_slim",
  "leg_slim",
  "leg_length",
  "swan_neck",
  "trapezius_slim",
];

const PAIRING_PREFIX = "PCM1:";
const STORAGE_KEY = "portrait_craft_mobile_home_rig_v1";

function base64UrlEncode(input: string): string {
  const bytes = new TextEncoder().encode(input);
  let binary = "";
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function base64UrlDecode(encoded: string): string {
  const normalized = encoded.replace(/-/g, "+").replace(/_/g, "/");
  const padding = normalized.length % 4 === 0 ? "" : "=".repeat(4 - (normalized.length % 4));
  const binary = atob(normalized + padding);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new TextDecoder().decode(bytes);
}

export function normalizeBaseUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/g, "");
  if (!trimmed) {
    throw new Error("请输入家庭电脑地址，例如 http://192.168.1.20:8765");
  }
  const withScheme = /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
  let parsed: URL;
  try {
    parsed = new URL(withScheme);
  } catch {
    throw new Error(`无效的家庭电脑地址：${rawUrl}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("仅支持 http:// 或 https:// 地址。");
  }
  return parsed.origin;
}

/** Encode a pairing payload into compact ``PCM1:`` format (compatible with backend generator). */
export function encodePairingCode(payload: PairingPayload): string {
  if (payload.v !== 1 || !Array.isArray(payload.urls) || payload.urls.length === 0) {
    throw new Error("配对码缺少有效的候选地址列表。");
  }
  if (!payload.token.trim()) {
    throw new Error("配对码缺少访问密钥 Token。");
  }
  const cleaned: PairingPayload = {
    v: 1,
    urls: payload.urls.map((u) => normalizeBaseUrl(u)),
    token: payload.token.trim(),
    ...(payload.host ? { host: payload.host } : {}),
  };
  return PAIRING_PREFIX + base64UrlEncode(JSON.stringify(cleaned));
}

/** Parse and validate a ``PCM1:`` pairing code copied or scanned from the home PC. */
export function parsePairingCode(raw: string): PairingPayload {
  const text = raw.trim();
  if (!text.startsWith(PAIRING_PREFIX)) {
    throw new Error("配对码格式无效：必须以 PCM1: 开头。");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(base64UrlDecode(text.slice(PAIRING_PREFIX.length)));
  } catch {
    throw new Error("配对码解码失败，请重新从家里电脑复制完整配对码。");
  }
  if (typeof parsed !== "object" || parsed === null) {
    throw new Error("配对码结构损坏。");
  }
  const record = parsed as Record<string, unknown>;
  if (record.v !== 1) {
    throw new Error(`不支持的配对码版本：${String(record.v)}`);
  }
  if (!Array.isArray(record.urls) || record.urls.length === 0) {
    throw new Error("配对码中未包含家庭电脑访问地址。");
  }
  const urls = record.urls
    .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
    .map((item) => normalizeBaseUrl(item));
  if (urls.length === 0) {
    throw new Error("配对码中没有可用的 http/https 地址。");
  }
  const token = typeof record.token === "string" ? record.token.trim() : "";
  if (token.length < 8) {
    throw new Error("配对码缺少有效的访问令牌。");
  }
  return {
    v: 1,
    urls,
    token,
    host: typeof record.host === "string" ? record.host : undefined,
  };
}

/** Build authenticated headers recognized by both Bearer and X-Review-Admin-Token checks. */
export function buildHomeRigHeaders(
  token: string,
  extra?: Record<string, string>,
): Record<string, string> {
  const trimmed = token.trim();
  const headers: Record<string, string> = {
    ...(extra ?? {}),
  };
  if (trimmed) {
    headers.Authorization = `Bearer ${trimmed}`;
    headers["X-Review-Admin-Token"] = trimmed;
  }
  return headers;
}

export interface BackendEditBuildOptions {
  backendPreset?: string;
  reshape?: MobileReshapeStrengths;
  sceneAi?: MobileSceneAiSettings;
  perFaceOverrides?: PerFaceOverrideMap;
}

/** Convert mobile UI controls into the exact Pydantic EditSettings + RetouchStrengths payload. */
export function buildBackendEditPayload(
  recipe: MobileColorRecipe,
  strengths: MobilePortraitStrengths,
  presetOrOptions: string | BackendEditBuildOptions = "natural_family",
): {
  preset: string;
  strength_overrides: Record<string, number | boolean>;
  adjustments: Record<string, unknown>;
  face_edits: Array<{ face_index: number; overrides: Record<string, number> }>;
  color_match?: Record<string, unknown> | null;
} {
  const opts: BackendEditBuildOptions =
    typeof presetOrOptions === "string"
      ? { backendPreset: presetOrOptions }
      : presetOrOptions;
  const requestedPreset = opts.backendPreset || "natural_family";
  const reshape = opts.reshape;
  const sceneAi = opts.sceneAi;
  const perFaceOverrides = opts.perFaceOverrides;

  const hslPayload: Record<string, { hue: number; saturation: number; lightness: number }> = {};
  for (const key of HUE_BAND_ORDER) {
    const band = recipe.hsl[key];
    if (
      Math.abs(band.hue) > 1e-4 ||
      Math.abs(band.saturation) > 1e-4 ||
      Math.abs(band.lightness) > 1e-4
    ) {
      hslPayload[key] = {
        hue: band.hue,
        saturation: band.saturation,
        lightness: band.lightness,
      };
    }
  }

  const faceEdits: Array<{ face_index: number; overrides: Record<string, number> }> = [];
  let perFaceNeedsAdult = false;
  let perFaceHasFaceWarp = false;
  let perFaceHasBodyWarp = false;

  if (perFaceOverrides) {
    for (const [idxStr, rawOv] of Object.entries(perFaceOverrides)) {
      const faceIdx = Number.parseInt(idxStr, 10);
      if (!Number.isInteger(faceIdx) || faceIdx < 0 || faceIdx > 31 || !rawOv) continue;
      const cleanOv: Record<string, number> = {};
      for (const [k, v] of Object.entries(rawOv)) {
        if (k === "backdrop_edge_extend" || typeof v !== "number" || !Number.isFinite(v)) continue;
        cleanOv[k] = v;
        if (k === "skin_smoothing" && v > 0.35) perFaceNeedsAdult = true;
        if (k === "skin_whitening" && v > 0.25) perFaceNeedsAdult = true;
        if (FACE_RESHAPE_KEYS.includes(k as keyof MobileReshapeStrengths) && Math.abs(v) > 1e-4) {
          perFaceHasFaceWarp = true;
        }
        if (BODY_RESHAPE_KEYS.includes(k as keyof MobileReshapeStrengths) && Math.abs(v) > 1e-4) {
          perFaceHasBodyWarp = true;
        }
      }
      if (Object.keys(cleanOv).length > 0) {
        faceEdits.push({ face_index: faceIdx, overrides: cleanOv });
      }
    }
  }

  const hasFaceReshape =
    perFaceHasFaceWarp ||
    Boolean(reshape && FACE_RESHAPE_KEYS.some((k) => Math.abs(reshape[k]) > 1e-4));
  const hasBodyReshape =
    perFaceHasBodyWarp ||
    Boolean(reshape && BODY_RESHAPE_KEYS.some((k) => Math.abs(reshape[k]) > 1e-4));

  const exceedsChildSafe =
    hasFaceReshape ||
    hasBodyReshape ||
    perFaceNeedsAdult ||
    strengths.skin_smoothing > 0.35 ||
    strengths.skin_whitening > 0.25;

  const effectivePreset =
    exceedsChildSafe && CHILD_SAFE_PRESETS.has(requestedPreset)
      ? "studio_portrait"
      : requestedPreset;

  const strengthOverrides: Record<string, number | boolean> = {
    skin_smoothing: strengths.skin_smoothing,
    neutral_gray: strengths.neutral_gray,
    blemish_removal: strengths.blemish_removal,
    eye_bag_removal: strengths.eye_bag_removal,
    nasolabial_fold: strengths.nasolabial_fold,
    teeth_whitening: strengths.teeth_whitening,
    skin_whitening: strengths.skin_whitening,
    lip_wrinkle_smooth: strengths.lip_wrinkle_smooth,
    white_hair_darken: strengths.white_hair_darken,
    hand_beautify: strengths.hand_beautify,
  };

  if (reshape) {
    for (const k of [...FACE_RESHAPE_KEYS, ...BODY_RESHAPE_KEYS]) {
      strengthOverrides[k] = reshape[k];
    }
  }
  if (hasFaceReshape || effectivePreset === "studio_portrait") {
    strengthOverrides.allow_face_reshape = hasFaceReshape;
  }
  if (hasBodyReshape) {
    strengthOverrides.allow_body_reshape = true;
  }

  const adjustments: Record<string, unknown> = {
    color: {
      exposure: recipe.exposure,
      contrast: recipe.contrast,
      highlights: recipe.highlights,
      shadows: recipe.shadows,
      whites: recipe.whites,
      blacks: recipe.blacks,
      temperature: recipe.temperature,
      tint: recipe.tint,
      vibrance: recipe.vibrance,
      saturation: recipe.saturation,
      hsl: hslPayload,
    },
    vignette_amount: recipe.vignette,
    backdrop: {
      edge_extend: strengths.backdrop_edge_extend,
    },
  };

  if (sceneAi && sceneAi.relightPreset !== "none" && sceneAi.relightStrength > 0) {
    adjustments.relight = {
      preset: sceneAi.relightPreset,
      strength: sceneAi.relightStrength,
      warmth: sceneAi.relightWarmth,
      shadow_lift: Math.round(sceneAi.relightStrength * 0.4),
      preserve_background: 88,
    };
  }

  if (sceneAi && sceneAi.repairs.length > 0) {
    adjustments.repairs = sceneAi.repairs;
  }

  const colorMatch =
    sceneAi && sceneAi.colorMatchRefPath && sceneAi.colorMatchStrength > 0
      ? {
          reference_path: sceneAi.colorMatchRefPath,
          strength: sceneAi.colorMatchStrength,
          protect_skin: sceneAi.colorMatchProtectSkin,
          method: "lut_3d",
        }
      : null;

  return {
    preset: effectivePreset,
    strength_overrides: strengthOverrides,
    adjustments,
    face_edits: faceEdits,
    ...(colorMatch ? { color_match: colorMatch } : {}),
  };
}

async function readErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown };
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
  } catch {
    // Fallback to HTTP status message.
  }
  return `请求失败 (HTTP ${res.status})`;
}

/** Probe a home workstation endpoint and measure round-trip latency. */
export async function probeHomeRig(
  rawUrl: string,
  token: string,
  fetchImpl: typeof fetch = fetch,
): Promise<{ baseUrl: string; latencyMs: number; nodeInfo: HomeRigNodeInfo }> {
  const baseUrl = normalizeBaseUrl(rawUrl);
  const started = Date.now();
  const res = await fetchImpl(`${baseUrl}/api/remote/node-info`, {
    method: "GET",
    headers: buildHomeRigHeaders(token),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  const nodeInfo = (await res.json()) as HomeRigNodeInfo;
  const latencyMs = Math.max(1, Date.now() - started);
  return { baseUrl, latencyMs, nodeInfo };
}

/** Try all candidate URLs inside a ``PCM1:`` pairing code and bind the first reachable one. */
export async function connectWithPairingCode(
  code: string,
  fetchImpl: typeof fetch = fetch,
): Promise<HomeRigConnection> {
  const parsed = parsePairingCode(code);
  let lastError = "无法连接到家庭电脑";
  for (const url of parsed.urls) {
    try {
      const result = await probeHomeRig(url, parsed.token, fetchImpl);
      return {
        baseUrl: result.baseUrl,
        token: parsed.token,
        connected: true,
        latencyMs: result.latencyMs,
        nodeInfo: result.nodeInfo,
        lastError: null,
      };
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
    }
  }
  throw new Error(`尝试了 ${parsed.urls.length} 个候选地址均未连通：${lastError}`);
}

/** Inspect a folder on the paired home workstation to remotely browse RAW/JPEG libraries. */
export async function inspectHomeFolder(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  folder: string,
  recursive = false,
  fetchImpl: typeof fetch = fetch,
): Promise<{ folder: string; images: RemoteFolderImage[]; warnings: string[] }> {
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/inspect`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ folder: folder.trim(), recursive }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  const data = (await res.json()) as {
    folder: string;
    images?: RemoteFolderImage[];
    warnings?: string[];
  };
  return {
    folder: data.folder,
    images: data.images ?? [],
    warnings: data.warnings ?? [],
  };
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        resolve(reader.result);
      } else {
        reject(new Error("读取本地相册文件失败。"));
      }
    };
    reader.onerror = () => reject(new Error("读取本地相册文件出错。"));
    reader.readAsDataURL(file);
  });
}

/** Upload a photo from the mobile device into the home workstation's non-destructive inbox. */
export async function uploadMobilePhotoToHomeRig(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  input: File | { name: string; dataBase64: string },
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteUploadResult> {
  const filename = input.name;
  const data_b64 = "dataBase64" in input ? input.dataBase64 : await fileToDataUrl(input);
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/upload`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ filename, data_b64 }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  return (await res.json()) as RemoteUploadResult;
}

/** Request a bandwidth-efficient WebP full-AI preview (or 1:1 ROI patch) from the home workstation. */
export async function requestHomeRigWebpPreview(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  inputPath: string,
  recipe: MobileColorRecipe,
  strengths: MobilePortraitStrengths,
  options?: BackendEditBuildOptions & {
    maxEdge?: number;
    webpQuality?: number;
    cropRect?: PreviewCropRect | null;
    fullResolutionRoi?: boolean;
  },
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteWebpPreviewResponse> {
  const payload = buildBackendEditPayload(recipe, strengths, options);
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/preview-webp`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      input_path: inputPath,
      ...payload,
      max_edge: options?.maxEdge ?? 1280,
      webp_quality: options?.webpQuality ?? 82,
      ...(options?.cropRect && options?.fullResolutionRoi
        ? { crop_rect: options.cropRect, full_resolution_roi: true }
        : {}),
    }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  return (await res.json()) as RemoteWebpPreviewResponse;
}

/** Trigger full-resolution AI retouching on the home workstation and download the final export. */
export async function downloadHomeRigFullExport(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  inputPath: string,
  recipe: MobileColorRecipe,
  strengths: MobilePortraitStrengths,
  options?: BackendEditBuildOptions & {
    exportFormat?: "jpg" | "png" | "tiff";
    exportQuality?: number;
  },
  fetchImpl: typeof fetch = fetch,
): Promise<{ blob: Blob; filename: string; computeProvider: string }> {
  const payload = buildBackendEditPayload(recipe, strengths, options);
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/render-download`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      input_path: inputPath,
      ...payload,
      export_format: options?.exportFormat ?? "jpg",
      export_quality: options?.exportQuality ?? 95,
      create_psd: false,
      create_proof: false,
    }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  const blob = await res.blob();
  const filename =
    res.headers.get("X-Exported-Filename") || `portrait_craft_export.${options?.exportFormat ?? "jpg"}`;
  const computeProvider = res.headers.get("X-Compute-Provider") || "local";
  return { blob, filename, computeProvider };
}

export function loadSavedHomeRigConfig(): { baseUrl: string; token: string } | null {
  try {
    if (typeof window === "undefined" || !window.localStorage) return null;
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { baseUrl?: string; token?: string };
    if (typeof parsed.baseUrl === "string" && typeof parsed.token === "string" && parsed.baseUrl) {
      return { baseUrl: parsed.baseUrl, token: parsed.token };
    }
  } catch {
    // Ignore restricted storage errors.
  }
  return null;
}

export function saveHomeRigConfig(baseUrl: string, token: string): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ baseUrl, token }));
  } catch {
    // Ignore restricted storage errors.
  }
}

export function clearSavedHomeRigConfig(): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore restricted storage errors.
  }
}

/** Start a hot-folder camera tether session on the paired home workstation. */
export async function startHomeTetherSession(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  watchDir: string,
  recursive = false,
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteTetherSession> {
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/tether/start`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ watch_dir: watchDir.trim(), recursive }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  return (await res.json()) as RemoteTetherSession;
}

/** Stop an active remote hot-folder tether session. */
export async function stopHomeTetherSession(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  sessionId: string,
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteTetherSession> {
  const res = await fetchImpl(
    `${normalizeBaseUrl(conn.baseUrl)}/api/remote/tether/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "DELETE",
      headers: buildHomeRigHeaders(conn.token),
    },
  );
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  return (await res.json()) as RemoteTetherSession;
}

/** Build an authenticated WebSocket URL for live camera tether capture notifications. */
export function buildHomeTetherWsUrl(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  sessionId: string,
): string {
  const httpOrigin = normalizeBaseUrl(conn.baseUrl);
  const wsOrigin = httpOrigin.replace(/^http:/i, "ws:").replace(/^https:/i, "wss:");
  const query = conn.token.trim()
    ? `?admin_token=${encodeURIComponent(conn.token.trim())}`
    : "";
  return `${wsOrigin}/ws/tether/${encodeURIComponent(sessionId)}${query}`;
}

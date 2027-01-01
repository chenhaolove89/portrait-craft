import { currentLocale, t } from "../i18n";
/** Home workstation (BYOC) pairing & authenticated remote API client for Portrait Craft Mobile. */

import {
  HUE_BAND_ORDER,
  type HomeRigConnection,
  type HomeRigNodeInfo,
  type HomeRigTransportMode,
  type MobileColorRecipe,
  type MobilePortraitStrengths,
  type MobileReshapeStrengths,
  type MobileSceneAiSettings,
  type MobileV2PresetSelection,
  type P2pTunnelStatus,
  type PairingPayload,
  type PerFaceOverrideMap,
  type PreviewCropRect,
  type RemoteFolderImage,
  type RemoteTetherSession,
  type RemoteUploadResult,
  type RemoteWebpPreviewResponse,
  type RemoteWorkstationPresetV2,
  type TsnetClientStatus,
  type UnifiedPairingPayloadV3,
} from "../types/mobile";
import {
  getP2pTunnelStatus,
  isP2pPairingCode,
  openP2pTunnel,
  parseP2pPairingCode,
  type P2pTunnelConnectRequest,
} from "./p2pTunnelClient";
import {
  getEmbeddedTsnetStatus,
  isUnifiedPairingCode,
  parseUnifiedPairingCode,
  startEmbeddedTsnetClient,
  type TsnetStartRequest,
} from "./tsnetTunnelClient";

const CHILD_SAFE_PRESETS = new Set(["child_safe"]);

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
    throw new Error(t("pair.enterAddress"));
  }
  const withScheme = /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
  let parsed: URL;
  try {
    parsed = new URL(withScheme);
  } catch {
    throw new Error(t("pair.badAddress", { address: rawUrl }));
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(t("pair.protocol"));
  }
  return parsed.origin;
}

/** Encode a pairing payload into compact ``PCM1:`` format (compatible with backend generator). */
export function encodePairingCode(payload: PairingPayload): string {
  if (payload.v !== 1 || !Array.isArray(payload.urls) || payload.urls.length === 0) {
    throw new Error(t("pair.candidates"));
  }
  if (!payload.token.trim()) {
    throw new Error(t("pair.missingToken"));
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
    throw new Error(t("pair.prefix"));
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(base64UrlDecode(text.slice(PAIRING_PREFIX.length)));
  } catch {
    throw new Error(t("pair.decode"));
  }
  if (typeof parsed !== "object" || parsed === null) {
    throw new Error(t("pair.corrupt"));
  }
  const record = parsed as Record<string, unknown>;
  if (record.v !== 1) {
    throw new Error(t("pair.version", { version: String(record.v) }));
  }
  if (!Array.isArray(record.urls) || record.urls.length === 0) {
    throw new Error(t("pair.missingAddress"));
  }
  const urls = record.urls
    .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
    .map((item) => normalizeBaseUrl(item));
  if (urls.length === 0) {
    throw new Error(t("pair.noHttp"));
  }
  const token = typeof record.token === "string" ? record.token.trim() : "";
  if (token.length < 8) {
    throw new Error(t("pair.invalidToken"));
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
    "Accept-Language": currentLocale(),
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
  if (hasFaceReshape) {
    strengthOverrides.allow_face_reshape = true;
  } else if (reshape && effectivePreset === "studio_portrait") {
    strengthOverrides.allow_face_reshape = false;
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
      ...(sceneAi.relightPreset === "direct_flash" ? { ambient_dim: 35 } : {}),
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
    const data = (await res.json()) as { message?: unknown; detail?: unknown; code?: unknown };
    if (data.code === "tsnetFailed") return t("bridge.tsnetFailed");
    if (typeof data.message === "string" && data.message.trim()) return data.message;
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
  } catch {
    // Fallback to HTTP status message.
  }
  return t("rig.http", { status: res.status });
}

/** Probe a home workstation endpoint and measure round-trip latency. */
export async function probeHomeRig(
  rawUrl: string,
  token: string,
  fetchImpl: typeof fetch = fetch,
  timeoutMs?: number,
): Promise<{ baseUrl: string; latencyMs: number; nodeInfo: HomeRigNodeInfo }> {
  const baseUrl = normalizeBaseUrl(rawUrl);
  const started = Date.now();
  const controller =
    typeof AbortController !== "undefined" && timeoutMs && timeoutMs > 0
      ? new AbortController()
      : null;
  const timer =
    controller && timeoutMs
      ? setTimeout(() => controller.abort(), timeoutMs)
      : null;
  try {
    const res = await fetchImpl(`${baseUrl}/api/remote/node-info`, {
      method: "GET",
      headers: buildHomeRigHeaders(token),
      ...(controller ? { signal: controller.signal } : {}),
    });
    if (!res.ok) {
      throw new Error(await readErrorDetail(res));
    }
    const nodeInfo = (await res.json()) as HomeRigNodeInfo;
    const latencyMs = Math.max(1, Date.now() - started);
    return { baseUrl, latencyMs, nodeInfo };
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

export type P2pTunnelOpener = typeof openP2pTunnel;
export type TsnetClientStarter = (req: TsnetStartRequest) => Promise<TsnetClientStatus>;
export type PreferredTransportChannel =
  | "auto"
  | "lan_direct"
  | "system_tailscale"
  | "embedded_tsnet"
  | "p2p_hole_punch";

export interface SavedP2pRigConfig {
  endpointId: string;
  relayUrl?: string;
  customRelayUrl?: string;
  directAddrs?: string[];
  host?: string;
}

export interface SavedHomeRigConfig {
  baseUrl: string;
  token: string;
  transportMode?: HomeRigTransportMode;
  p2p?: SavedP2pRigConfig;
  unifiedTicket?: UnifiedPairingPayloadV3;
  customControlUrl?: string;
  preferredChannel?: PreferredTransportChannel;
}

export interface ConnectPairingOptions {
  customRelayUrl?: string;
  customControlUrl?: string;
  tsnetAuthKey?: string;
  preferredChannel?: PreferredTransportChannel;
  p2pOpener?: P2pTunnelOpener;
  tsnetStarter?: TsnetClientStarter;
  directProbeTimeoutMs?: number;
}

async function raceProbeUrls(
  urls: string[],
  token: string,
  fetchImpl: typeof fetch,
  timeoutMs: number,
): Promise<{ baseUrl: string; latencyMs: number; nodeInfo: HomeRigNodeInfo } | null> {
  if (!urls.length) return null;
  return new Promise((resolve) => {
    let pending = urls.length;
    let settled = false;
    for (const url of urls) {
      void probeHomeRig(url, token, fetchImpl, timeoutMs)
        .then((hit) => {
          if (!settled) {
            settled = true;
            resolve(hit);
          }
        })
        .catch(() => {
          pending -= 1;
          if (!settled && pending <= 0) {
            settled = true;
            resolve(null);
          }
        });
    }
  });
}

async function establishP2pConnection(
  request: P2pTunnelConnectRequest,
  fetchImpl: typeof fetch = fetch,
  p2pOpener: P2pTunnelOpener = openP2pTunnel,
  unifiedTicket?: UnifiedPairingPayloadV3 | null,
): Promise<HomeRigConnection> {
  const tunnel = await p2pOpener(request);
  if (!tunnel.active || !tunnel.localProxyUrl) {
    throw new Error(t("rig.noProxy"));
  }
  const probed = await probeHomeRig(tunnel.localProxyUrl, request.token, fetchImpl);
  return {
    baseUrl: probed.baseUrl,
    token: request.token.trim(),
    connected: true,
    latencyMs: tunnel.rttMs ?? probed.latencyMs,
    nodeInfo: probed.nodeInfo,
    lastError: null,
    transportMode: "p2p_hole_punch",
    p2pEndpointId: tunnel.targetEndpointId ?? request.endpointId.trim().toLowerCase(),
    p2pRouteMode: tunnel.routeMode,
    p2pRemoteAddr: tunnel.selectedRemoteAddr,
    p2pRelayUrl: tunnel.relayUrl ?? request.customRelayUrl ?? request.relayUrl ?? null,
    unifiedTicket: unifiedTicket ?? null,
  };
}

async function establishEmbeddedTsnetConnection(
  ticket: UnifiedPairingPayloadV3,
  fetchImpl: typeof fetch,
  options?: ConnectPairingOptions,
): Promise<HomeRigConnection> {
  const ts = ticket.tailscale;
  if (!ts) {
    throw new Error(t("rig.noTailscale"));
  }
  const targetHost = ts.ips[0] || ts.dnsName || ts.hostname;
  const controlUrl = options?.customControlUrl?.trim() || ts.controlUrl || null;
  const starter = options?.tsnetStarter ?? startEmbeddedTsnetClient;
  const status = await starter({
    targetHost,
    targetPort: ts.port || 8765,
    token: ticket.token,
    controlUrl,
    authKey: options?.tsnetAuthKey?.trim() || null,
  });

  if (status.needsLogin) {
    return {
      baseUrl: status.localProxyUrl ?? "",
      token: ticket.token,
      connected: false,
      latencyMs: null,
      nodeInfo: null,
      lastError: null,
      transportMode: "embedded_tsnet",
      tsnetRouteMode: "needs_login",
      tsnetControlUrl: controlUrl,
      tsnetNeedsLogin: true,
      tsnetAuthUrl: status.authUrl ?? null,
      unifiedTicket: ticket,
    };
  }

  if (!status.active || !status.localProxyUrl) {
    throw new Error(status.lastError || t("rig.noLoopback"));
  }

  const probed = await probeHomeRig(status.localProxyUrl, ticket.token, fetchImpl, 8000);
  return {
    baseUrl: probed.baseUrl,
    token: ticket.token,
    connected: true,
    latencyMs: status.rttMs ?? probed.latencyMs,
    nodeInfo: probed.nodeInfo,
    lastError: null,
    transportMode: "embedded_tsnet",
    tsnetRouteMode: status.routeMode,
    tsnetDerpRegion: status.derpRegion ?? null,
    tsnetRemoteAddr: status.remoteAddr ?? null,
    tsnetControlUrl: controlUrl,
    tsnetNeedsLogin: false,
    tsnetAuthUrl: null,
    unifiedTicket: ticket,
  };
}

/**
 * Happy Eyeballs multi-channel selector for `PCM3:` unified tickets:
 *   1. LAN Direct (`lan_direct`) — fastest zero-overhead path on same Wi-Fi (1.2s race)
 *   2. System Tailscale (`system_tailscale`) — reuses OS Tailscale App if active
 *   3. Embedded `tsnet` (`embedded_tsnet`) — pure userspace WireGuard + 443 DERP fallback
 *   4. Backup `iroh` (`p2p_hole_punch`) — fallback when tsnet is unavailable or user selects it
 */
export async function connectWithUnifiedTicket(
  ticket: UnifiedPairingPayloadV3,
  fetchImpl: typeof fetch = fetch,
  options?: ConnectPairingOptions,
): Promise<HomeRigConnection> {
  const preferred: PreferredTransportChannel = options?.preferredChannel ?? "auto";
  const probeTimeout = options?.directProbeTimeoutMs ?? 1200;
  const errors: string[] = [];

  const persist = (conn: HomeRigConnection) => {
    saveHomeRigConfig(conn.baseUrl, conn.token, {
      transportMode: conn.transportMode,
      unifiedTicket: ticket,
      customControlUrl: options?.customControlUrl?.trim() || ticket.tailscale?.controlUrl || undefined,
      preferredChannel: preferred,
      p2p: ticket.iroh
        ? {
            endpointId: ticket.iroh.endpointId,
            relayUrl: ticket.iroh.relayUrl,
            customRelayUrl: options?.customRelayUrl?.trim() || undefined,
            directAddrs: ticket.iroh.directAddrs,
            host: ticket.host,
          }
        : undefined,
    });
  };

  // Explicit manual channel override: backup iroh
  if (preferred === "p2p_hole_punch") {
    if (!ticket.iroh) {
      throw new Error(t("rig.noIroh"));
    }
    const conn = await establishP2pConnection(
      {
        endpointId: ticket.iroh.endpointId,
        token: ticket.token,
        relayUrl: ticket.iroh.relayUrl,
        customRelayUrl: options?.customRelayUrl,
        directAddrs: ticket.iroh.directAddrs,
      },
      fetchImpl,
      options?.p2pOpener ?? openP2pTunnel,
      ticket,
    );
    persist(conn);
    return conn;
  }

  // 1. LAN Direct race
  if ((preferred === "auto" || preferred === "lan_direct") && ticket.lanUrls.length > 0) {
    const lanHit = await raceProbeUrls(ticket.lanUrls, ticket.token, fetchImpl, probeTimeout);
    if (lanHit) {
      const conn: HomeRigConnection = {
        baseUrl: lanHit.baseUrl,
        token: ticket.token,
        connected: true,
        latencyMs: lanHit.latencyMs,
        nodeInfo: lanHit.nodeInfo,
        lastError: null,
        transportMode: "lan_direct",
        unifiedTicket: ticket,
      };
      persist(conn);
      return conn;
    }
    errors.push(t("rig.lanFailed"));
    if (preferred === "lan_direct") {
      throw new Error(t("rig.lanTimeout"));
    }
  }

  // 2. System Tailscale direct probe (if phone already runs system Tailscale app)
  if (
    (preferred === "auto" || preferred === "system_tailscale") &&
    ticket.tailscale &&
    ticket.tailscale.ips.length > 0
  ) {
    const sysUrls = ticket.tailscale.ips.map(
      (ip) => `http://${ip}:${ticket.tailscale!.port || 8765}`,
    );
    const sysHit = await raceProbeUrls(sysUrls, ticket.token, fetchImpl, probeTimeout);
    if (sysHit) {
      const conn: HomeRigConnection = {
        baseUrl: sysHit.baseUrl,
        token: ticket.token,
        connected: true,
        latencyMs: sysHit.latencyMs,
        nodeInfo: sysHit.nodeInfo,
        lastError: null,
        transportMode: "system_tailscale",
        tsnetControlUrl: ticket.tailscale.controlUrl ?? null,
        unifiedTicket: ticket,
      };
      persist(conn);
      return conn;
    }
    errors.push(t("rig.systemFailed"));
    if (preferred === "system_tailscale") {
      throw new Error(t("rig.systemLogin"));
    }
  }

  // 3. Embedded Tailscale (`tsnet`) pure userspace tunnel
  if ((preferred === "auto" || preferred === "embedded_tsnet") && ticket.tailscale) {
    try {
      const tsConn = await establishEmbeddedTsnetConnection(ticket, fetchImpl, options);
      persist(tsConn);
      return tsConn;
    } catch (err) {
      errors.push(t("rig.embeddedError", { reason: err instanceof Error ? err.message : String(err) }));
      if (preferred === "embedded_tsnet") {
        throw err;
      }
    }
  }

  // 4. Automatic fallback to backup `iroh` tunnel if bundled in ticket
  if (preferred === "auto" && ticket.iroh) {
    try {
      const p2pConn = await establishP2pConnection(
        {
          endpointId: ticket.iroh.endpointId,
          token: ticket.token,
          relayUrl: ticket.iroh.relayUrl,
          customRelayUrl: options?.customRelayUrl,
          directAddrs: ticket.iroh.directAddrs,
        },
        fetchImpl,
        options?.p2pOpener ?? openP2pTunnel,
        ticket,
      );
      persist(p2pConn);
      return p2pConn;
    } catch (err) {
      errors.push(t("rig.irohError", { reason: err instanceof Error ? err.message : String(err) }));
    }
  }

  throw new Error(t("rig.allFailed", { reason: errors.join(" · ") || t("rig.noRoutes") }));
}

/** Connect via `PCM3:` (unified multi-channel), `PCM2:` (iroh backup), or legacy `PCM1:` code. */
export async function connectWithPairingCode(
  code: string,
  fetchImpl: typeof fetch = fetch,
  options?: ConnectPairingOptions,
): Promise<HomeRigConnection> {
  if (isUnifiedPairingCode(code)) {
    const parsed = parseUnifiedPairingCode(code);
    return connectWithUnifiedTicket(parsed, fetchImpl, options);
  }

  if (isP2pPairingCode(code)) {
    const parsed = parseP2pPairingCode(code);
    const conn = await establishP2pConnection(
      {
        endpointId: parsed.endpointId,
        token: parsed.token,
        relayUrl: parsed.relayUrl,
        customRelayUrl: options?.customRelayUrl,
        directAddrs: parsed.directAddrs,
      },
      fetchImpl,
      options?.p2pOpener ?? openP2pTunnel,
    );
    saveHomeRigConfig(conn.baseUrl, conn.token, {
      endpointId: parsed.endpointId,
      relayUrl: parsed.relayUrl,
      customRelayUrl: options?.customRelayUrl?.trim() || undefined,
      directAddrs: parsed.directAddrs,
      host: parsed.host,
    });
    return conn;
  }

  const parsed = parsePairingCode(code);
  let lastError = t("rig.unreachable");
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
        transportMode: "direct_http",
        p2pEndpointId: null,
        p2pRouteMode: null,
        p2pRemoteAddr: null,
        p2pRelayUrl: null,
      };
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
    }
  }
  throw new Error(t("rig.allAddresses", { count: parsed.urls.length, reason: lastError }));
}

/** Connect directly over QUIC P2P hole punching using a workstation EndpointId + Token. */
export async function connectWithManualP2p(
  params: {
    endpointId: string;
    token: string;
    customRelayUrl?: string;
    directAddrs?: string[];
  },
  fetchImpl: typeof fetch = fetch,
  p2pOpener: P2pTunnelOpener = openP2pTunnel,
): Promise<HomeRigConnection> {
  const conn = await establishP2pConnection(
    {
      endpointId: params.endpointId,
      token: params.token,
      customRelayUrl: params.customRelayUrl,
      directAddrs: params.directAddrs,
    },
    fetchImpl,
    p2pOpener,
  );
  saveHomeRigConfig(conn.baseUrl, conn.token, {
    endpointId: params.endpointId.trim().toLowerCase(),
    customRelayUrl: params.customRelayUrl?.trim() || undefined,
    directAddrs: params.directAddrs,
  });
  return conn;
}

export interface RefreshHomeRigStatusOptions {
  /** When true (manual user refresh), actively probe HTTP reachability even on active tunnels. */
  verifyReachability?: boolean;
}

function formatRefreshErrorReason(err: unknown, fallback: string): string {
  const detail = err instanceof Error ? err.message.trim() : String(err ?? "").trim();
  return detail || fallback;
}

/** Poll native tunnel status (embedded tsnet / backup iroh / direct LAN) to reflect live route & RTT. */
export async function refreshHomeRigP2pStatus(
  conn: HomeRigConnection,
  statusGetter: typeof getP2pTunnelStatus = getP2pTunnelStatus,
  tsnetStatusGetter: typeof getEmbeddedTsnetStatus = getEmbeddedTsnetStatus,
  fetchImpl: typeof fetch = fetch,
  options?: RefreshHomeRigStatusOptions,
): Promise<HomeRigConnection> {
  const verifyReachability = Boolean(options?.verifyReachability);

  if (conn.transportMode === "embedded_tsnet") {
    let st: TsnetClientStatus;
    try {
      st = await tsnetStatusGetter();
    } catch (err) {
      return {
        ...conn,
        connected: false,
        latencyMs: null,
        tsnetNeedsLogin: false,
        tsnetRouteMode: "disconnected",
        lastError: formatRefreshErrorReason(err, t("rig.tsStatus")),
      };
    }

    if (st.needsLogin) {
      return {
        ...conn,
        connected: false,
        latencyMs: null,
        tsnetNeedsLogin: true,
        tsnetAuthUrl: st.authUrl ?? conn.tsnetAuthUrl ?? null,
        tsnetRouteMode: "needs_login",
        lastError: null,
      };
    }

    if (st.active && st.localProxyUrl) {
      let nodeInfo = conn.nodeInfo;
      let latencyMs = st.rttMs ?? conn.latencyMs;
      let connected = conn.connected;
      let lastError: string | null = null;
      if (verifyReachability || !connected || !nodeInfo) {
        try {
          const probed = await probeHomeRig(st.localProxyUrl, conn.token, fetchImpl, 5000);
          nodeInfo = probed.nodeInfo;
          latencyMs = st.rttMs ?? probed.latencyMs;
          connected = true;
          lastError = null;
        } catch (err) {
          connected = false;
          latencyMs = null;
          lastError = formatRefreshErrorReason(
            err,
            t("rig.tsOffline"),
          );
        }
      }
      return {
        ...conn,
        baseUrl: st.localProxyUrl,
        connected,
        nodeInfo,
        latencyMs,
        lastError,
        tsnetNeedsLogin: false,
        tsnetAuthUrl: null,
        tsnetRouteMode: st.routeMode,
        tsnetDerpRegion: st.derpRegion ?? null,
        tsnetRemoteAddr: st.remoteAddr ?? null,
      };
    }

    return {
      ...conn,
      connected: false,
      latencyMs: null,
      tsnetNeedsLogin: false,
      tsnetRouteMode: st.routeMode || "disconnected",
      lastError: st.lastError || t("rig.tsDisconnected"),
    };
  }

  if (!conn.connected) {
    return conn;
  }

  if (conn.transportMode === "p2p_hole_punch") {
    let status: P2pTunnelStatus;
    try {
      status = await statusGetter();
    } catch (err) {
      return {
        ...conn,
        connected: false,
        latencyMs: null,
        p2pRouteMode: "disconnected",
        lastError: formatRefreshErrorReason(err, t("rig.irohStatus")),
      };
    }

    if (!status.active) {
      return {
        ...conn,
        connected: false,
        latencyMs: null,
        p2pRouteMode: "disconnected",
        lastError: t("rig.irohDisconnected"),
      };
    }

    if (verifyReachability) {
      const probeUrl = status.localProxyUrl || conn.baseUrl;
      try {
        const probed = await probeHomeRig(probeUrl, conn.token, fetchImpl, 5000);
        return {
          ...conn,
          baseUrl: probed.baseUrl,
          connected: true,
          lastError: null,
          nodeInfo: probed.nodeInfo,
          p2pRouteMode: status.routeMode,
          p2pRemoteAddr: status.selectedRemoteAddr,
          p2pRelayUrl: status.relayUrl ?? conn.p2pRelayUrl ?? null,
          latencyMs: status.rttMs ?? probed.latencyMs,
        };
      } catch (err) {
        return {
          ...conn,
          connected: false,
          latencyMs: null,
          p2pRouteMode: status.routeMode,
          p2pRemoteAddr: status.selectedRemoteAddr,
          p2pRelayUrl: status.relayUrl ?? conn.p2pRelayUrl ?? null,
          lastError: formatRefreshErrorReason(
            err,
            t("rig.p2pOffline"),
          ),
        };
      }
    }

    return {
      ...conn,
      connected: true,
      lastError: null,
      p2pRouteMode: status.routeMode,
      p2pRemoteAddr: status.selectedRemoteAddr,
      p2pRelayUrl: status.relayUrl ?? conn.p2pRelayUrl ?? null,
      latencyMs: status.rttMs ?? conn.latencyMs,
    };
  }

  try {
    const probed = await probeHomeRig(conn.baseUrl, conn.token, fetchImpl, 2500);
    return {
      ...conn,
      connected: true,
      lastError: null,
      latencyMs: probed.latencyMs,
      nodeInfo: probed.nodeInfo,
    };
  } catch (err) {
    return {
      ...conn,
      connected: false,
      latencyMs: null,
      lastError: formatRefreshErrorReason(
        err,
        t("rig.repair"),
      ),
    };
  }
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
        reject(new Error(t("rig.readLocal")));
      }
    };
    reader.onerror = () => reject(new Error(t("rig.albumError")));
    reader.readAsDataURL(file);
  });
}

export const CHUNKED_UPLOAD_THRESHOLD_BYTES = 4 * 1024 * 1024;
export const DEFAULT_UPLOAD_CHUNK_BYTES = 2 * 1024 * 1024;
const DESKTOP_PROJECT_ID_RE = /^[0-9a-f]{16}$/;

function normalizeDesktopProjectId(projectId?: string | null): string | null {
  const cleaned = typeof projectId === "string" ? projectId.trim().toLowerCase() : "";
  return DESKTOP_PROJECT_ID_RE.test(cleaned) ? cleaned : null;
}

export interface MobileUploadProgress {
  uploadedBytes: number;
  totalBytes: number;
  chunkIndex: number;
  totalChunks: number;
  percent: number;
}

export interface MobileUploadOptions {
  projectId?: string | null;
  chunkSizeBytes?: number;
  chunkThresholdBytes?: number;
  maxChunkRetries?: number;
  retryBaseDelayMs?: number;
  onProgress?: (progress: MobileUploadProgress) => void;
}

async function computeBlobSha256Hex(blob: Blob): Promise<string | null> {
  try {
    if (typeof crypto === "undefined" || !crypto.subtle?.digest) return null;
    const buffer = await blob.arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", buffer);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  } catch {
    return null;
  }
}

async function sleepMs(ms: number): Promise<void> {
  if (ms <= 0) return;
  await new Promise((resolve) => setTimeout(resolve, ms));
}

async function uploadFileChunkedResumable(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  file: File,
  fetchImpl: typeof fetch,
  options: MobileUploadOptions,
): Promise<RemoteUploadResult | null> {
  const baseUrl = normalizeBaseUrl(conn.baseUrl);
  const chunkSize = Math.max(
    64 * 1024,
    Math.min(4 * 1024 * 1024, options.chunkSizeBytes ?? DEFAULT_UPLOAD_CHUNK_BYTES),
  );
  const totalBytes = file.size;
  const totalChunks = Math.max(1, Math.ceil(totalBytes / chunkSize));
  const maxRetries = Math.max(1, options.maxChunkRetries ?? 3);
  const retryBaseDelayMs = options.retryBaseDelayMs ?? 300;

  const normalizedProjectId = normalizeDesktopProjectId(options.projectId);
  const initRes = await fetchImpl(`${baseUrl}/api/remote/upload/init`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      filename: file.name,
      total_bytes: totalBytes,
      chunk_size: chunkSize,
      total_chunks: totalChunks,
      ...(normalizedProjectId ? { project_id: normalizedProjectId } : {}),
    }),
  });

  // Backwards compatibility with older workstations lacking chunked endpoints.
  if (initRes.status === 404 || initRes.status === 405) {
    return null;
  }
  if (!initRes.ok) {
    throw new Error(await readErrorDetail(initRes));
  }

  const initData = (await initRes.json()) as { upload_id: string; chunk_size?: number };
  const uploadId = initData.upload_id;
  if (!uploadId) {
    throw new Error(t("upload.noId"));
  }

  let uploadedBytes = 0;
  for (let index = 0; index < totalChunks; index += 1) {
    const start = index * chunkSize;
    const end = Math.min(totalBytes, start + chunkSize);
    const slice = file.slice(start, end);
    const chunkBytes = await slice.arrayBuffer();

    let lastChunkErr: unknown = null;
    let succeeded = false;
    for (let attempt = 0; attempt < maxRetries; attempt += 1) {
      try {
        const putRes = await fetchImpl(
          `${baseUrl}/api/remote/upload/${encodeURIComponent(uploadId)}/chunk?index=${index}`,
          {
            method: "PUT",
            headers: buildHomeRigHeaders(conn.token, {
              "Content-Type": "application/octet-stream",
            }),
            body: chunkBytes,
          },
        );
        if (putRes.ok) {
          succeeded = true;
          break;
        }
        lastChunkErr = new Error(await readErrorDetail(putRes));
      } catch (err) {
        lastChunkErr = err;
      }
      if (attempt + 1 < maxRetries) {
        await sleepMs(retryBaseDelayMs * Math.pow(2, attempt));
      }
    }
    if (!succeeded) {
      const detail =
        lastChunkErr instanceof Error ? lastChunkErr.message : String(lastChunkErr ?? t("upload.network"));
      throw new Error(t("upload.failed", { chunk: index + 1, total: totalChunks, retries: maxRetries, reason: detail }));
    }

    uploadedBytes = end;
    options.onProgress?.({
      uploadedBytes,
      totalBytes,
      chunkIndex: index + 1,
      totalChunks,
      percent: Math.min(99, Math.round((uploadedBytes / Math.max(1, totalBytes)) * 100)),
    });
  }

  const expectedSha256 = await computeBlobSha256Hex(file);
  const completeRes = await fetchImpl(
    `${baseUrl}/api/remote/upload/${encodeURIComponent(uploadId)}/complete`,
    {
      method: "POST",
      headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
      body: JSON.stringify({
        ...(expectedSha256 ? { expected_sha256: expectedSha256 } : {}),
      }),
    },
  );
  if (!completeRes.ok) {
    throw new Error(await readErrorDetail(completeRes));
  }
  const result = (await completeRes.json()) as RemoteUploadResult;
  options.onProgress?.({
    uploadedBytes: totalBytes,
    totalBytes,
    chunkIndex: totalChunks,
    totalChunks,
    percent: 100,
  });
  return result;
}

/** Upload a photo from the mobile device into the home workstation's non-destructive inbox.
 * Files larger than 4 MB automatically use 2 MB resumable binary chunking with retry.
 */
export async function uploadMobilePhotoToHomeRig(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  input: File | { name: string; dataBase64: string },
  fetchImpl: typeof fetch = fetch,
  options?: MobileUploadOptions,
): Promise<RemoteUploadResult> {
  const threshold = options?.chunkThresholdBytes ?? CHUNKED_UPLOAD_THRESHOLD_BYTES;
  if (!("dataBase64" in input) && input.size > threshold) {
    const chunked = await uploadFileChunkedResumable(conn, input, fetchImpl, options ?? {});
    if (chunked !== null) {
      return chunked;
    }
  }

  const filename = input.name;
  const data_b64 = "dataBase64" in input ? input.dataBase64 : await fileToDataUrl(input);
  const normalizedProjectId = normalizeDesktopProjectId(options?.projectId);
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/upload`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      filename,
      data_b64,
      ...(normalizedProjectId ? { project_id: normalizedProjectId } : {}),
    }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  return (await res.json()) as RemoteUploadResult;
}

/** Fetch the full workstation Preset v2 catalog (built-ins + user/commercial/community imports). */
export async function fetchHomeRigPresetsV2(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteWorkstationPresetV2[]> {
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/presets/v2`, {
    method: "GET",
    headers: buildHomeRigHeaders(conn.token),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  const data = (await res.json()) as { presets?: RemoteWorkstationPresetV2[] };
  return Array.isArray(data.presets) ? data.presets : [];
}

function serializeV2Selection(
  v2Selection?: MobileV2PresetSelection | null,
): Record<string, string> {
  if (!v2Selection) return {};
  const out: Record<string, string> = {};
  if (v2Selection.portraitId?.trim()) out.v2_portrait_id = v2Selection.portraitId.trim();
  if (v2Selection.sceneId?.trim()) out.v2_scene_id = v2Selection.sceneId.trim();
  if (v2Selection.comboId?.trim()) out.v2_combo_id = v2Selection.comboId.trim();
  return out;
}

/** Request a bandwidth-efficient WebP full-AI preview (or 1:1 ROI patch) from the home workstation. */
export async function requestHomeRigWebpPreview(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  inputPath: string,
  recipe: MobileColorRecipe,
  strengths: MobilePortraitStrengths,
  options?: BackendEditBuildOptions & {
    v2Selection?: MobileV2PresetSelection | null;
    maxEdge?: number;
    webpQuality?: number;
    cropRect?: PreviewCropRect | null;
    fullResolutionRoi?: boolean;
    signal?: AbortSignal;
  },
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteWebpPreviewResponse> {
  const payload = buildBackendEditPayload(recipe, strengths, options);
  const v2Fields = serializeV2Selection(options?.v2Selection);
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/preview-webp`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    signal: options?.signal,
    body: JSON.stringify({
      input_path: inputPath,
      ...payload,
      ...v2Fields,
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
    v2Selection?: MobileV2PresetSelection | null;
    exportFormat?: "jpg" | "png" | "tiff";
    exportQuality?: number;
  },
  fetchImpl: typeof fetch = fetch,
): Promise<{ blob: Blob; filename: string; computeProvider: string }> {
  const payload = buildBackendEditPayload(recipe, strengths, options);
  const v2Fields = serializeV2Selection(options?.v2Selection);
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/render-download`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      input_path: inputPath,
      ...payload,
      ...v2Fields,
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

export function loadSavedHomeRigConfig(): SavedHomeRigConfig | null {
  try {
    if (typeof window === "undefined" || !window.localStorage) return null;
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SavedHomeRigConfig>;
    if (typeof parsed.token !== "string" || !parsed.token) {
      return null;
    }
    const p2p =
      parsed.p2p && typeof parsed.p2p.endpointId === "string" && parsed.p2p.endpointId.trim()
        ? {
            endpointId: parsed.p2p.endpointId.trim().toLowerCase(),
            relayUrl:
              typeof parsed.p2p.relayUrl === "string" ? parsed.p2p.relayUrl : undefined,
            customRelayUrl:
              typeof parsed.p2p.customRelayUrl === "string"
                ? parsed.p2p.customRelayUrl
                : undefined,
            directAddrs: Array.isArray(parsed.p2p.directAddrs)
              ? parsed.p2p.directAddrs.filter((s): s is string => typeof s === "string")
              : undefined,
            host: typeof parsed.p2p.host === "string" ? parsed.p2p.host : undefined,
          }
        : undefined;
    if (parsed.unifiedTicket && parsed.unifiedTicket.v === 3) {
      return {
        baseUrl: typeof parsed.baseUrl === "string" ? parsed.baseUrl : "",
        token: parsed.token,
        transportMode: parsed.transportMode,
        unifiedTicket: parsed.unifiedTicket,
        customControlUrl:
          typeof parsed.customControlUrl === "string" ? parsed.customControlUrl : undefined,
        preferredChannel: parsed.preferredChannel,
        ...(p2p ? { p2p } : {}),
      };
    }
    if (p2p) {
      return {
        baseUrl: typeof parsed.baseUrl === "string" ? parsed.baseUrl : "",
        token: parsed.token,
        transportMode: "p2p_hole_punch",
        p2p,
      };
    }
    if (typeof parsed.baseUrl === "string" && parsed.baseUrl) {
      return {
        baseUrl: parsed.baseUrl,
        token: parsed.token,
        transportMode: "direct_http",
      };
    }
  } catch {
    // Ignore restricted storage errors.
  }
  return null;
}

export function saveHomeRigConfig(
  baseUrl: string,
  token: string,
  p2pOrUnified?:
    | SavedP2pRigConfig
    | {
        transportMode?: HomeRigTransportMode;
        unifiedTicket?: UnifiedPairingPayloadV3;
        customControlUrl?: string;
        preferredChannel?: PreferredTransportChannel;
        p2p?: SavedP2pRigConfig;
      },
): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    let payload: SavedHomeRigConfig;
    if (p2pOrUnified && "endpointId" in p2pOrUnified) {
      payload = {
        baseUrl,
        token: token.trim(),
        transportMode: "p2p_hole_punch",
        p2p: p2pOrUnified,
      };
    } else if (p2pOrUnified && "unifiedTicket" in p2pOrUnified && p2pOrUnified.unifiedTicket) {
      payload = {
        baseUrl,
        token: token.trim(),
        transportMode: p2pOrUnified.transportMode ?? "embedded_tsnet",
        unifiedTicket: p2pOrUnified.unifiedTicket,
        customControlUrl: p2pOrUnified.customControlUrl,
        preferredChannel: p2pOrUnified.preferredChannel,
        ...(p2pOrUnified.p2p ? { p2p: p2pOrUnified.p2p } : {}),
      };
    } else {
      payload = {
        baseUrl,
        token: token.trim(),
        transportMode: "direct_http",
      };
    }
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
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

/** Restore a saved home workstation session on cold boot or network handoff. */
export async function reconnectSavedHomeRig(
  fetchImpl: typeof fetch = fetch,
  p2pOpener: P2pTunnelOpener = openP2pTunnel,
  options?: Pick<ConnectPairingOptions, "tsnetStarter" | "preferredChannel" | "directProbeTimeoutMs">,
): Promise<HomeRigConnection | null> {
  const saved = loadSavedHomeRigConfig();
  if (!saved) return null;
  if (saved.unifiedTicket) {
    return connectWithUnifiedTicket(saved.unifiedTicket, fetchImpl, {
      customControlUrl: saved.customControlUrl,
      customRelayUrl: saved.p2p?.customRelayUrl,
      preferredChannel: options?.preferredChannel ?? saved.preferredChannel ?? "auto",
      p2pOpener,
      tsnetStarter: options?.tsnetStarter,
      directProbeTimeoutMs: options?.directProbeTimeoutMs,
    });
  }
  if (saved.p2p) {
    const conn = await establishP2pConnection(
      {
        endpointId: saved.p2p.endpointId,
        token: saved.token,
        relayUrl: saved.p2p.relayUrl,
        customRelayUrl: saved.p2p.customRelayUrl,
        directAddrs: saved.p2p.directAddrs,
      },
      fetchImpl,
      p2pOpener,
    );
    saveHomeRigConfig(conn.baseUrl, conn.token, saved.p2p);
    return conn;
  }
  const probed = await probeHomeRig(saved.baseUrl, saved.token, fetchImpl);
  return {
    baseUrl: probed.baseUrl,
    token: saved.token,
    connected: true,
    latencyMs: probed.latencyMs,
    nodeInfo: probed.nodeInfo,
    lastError: null,
    transportMode: "direct_http",
    p2pEndpointId: null,
    p2pRouteMode: null,
    p2pRemoteAddr: null,
    p2pRelayUrl: null,
  };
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

export interface RemoteSyncedProjectSummary {
  project_id: string;
  project_name: string;
  status: string;
  source?: string;
  mobile_project_id?: string | null;
  photo_count: number;
  updated_at?: string;
}

export interface RemoteProjectSyncResponse {
  project: RemoteSyncedProjectSummary;
  created: boolean;
}

export interface RemoteProjectIngestResponse {
  project: RemoteSyncedProjectSummary;
  staged_path: string;
  imported: boolean;
  preserved_desktop_edits: boolean;
}

/** Idempotently create or update the paired desktop project for a mobile shoot project. */
export async function syncMobileProjectToHomeRig(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  params: {
    mobileProjectId: string;
    projectName: string;
    clientName?: string;
    notes?: string;
    autoPresetId?: string | null;
    backendPreset?: string | null;
  },
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteProjectSyncResponse> {
  const mobileProjectId = params.mobileProjectId.trim();
  const projectName = params.projectName.trim();
  if (!mobileProjectId || !projectName) {
    throw new Error(t("sync.invalidProject"));
  }
  const res = await fetchImpl(`${normalizeBaseUrl(conn.baseUrl)}/api/remote/projects/sync`, {
    method: "POST",
    headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      mobile_project_id: mobileProjectId,
      project_name: projectName,
      client_name: params.clientName ?? "",
      notes: params.notes ?? "",
      ...(params.autoPresetId ? { auto_preset_id: params.autoPresetId } : {}),
      ...(params.backendPreset ? { backend_preset: params.backendPreset } : {}),
    }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  return (await res.json()) as RemoteProjectSyncResponse;
}

/** Ingest an uploaded photo and its on-phone grading/preset edits into the paired desktop project. */
export async function ingestPhotoToHomeProject(
  conn: Pick<HomeRigConnection, "baseUrl" | "token">,
  desktopProjectId: string,
  params: {
    stagedPath: string;
    mobilePhotoId?: string | null;
    filename?: string | null;
    sourceSha256?: string | null;
    recipe: MobileColorRecipe;
    strengths: MobilePortraitStrengths;
    reshape?: MobileReshapeStrengths;
    sceneAi?: MobileSceneAiSettings;
    perFaceOverrides?: PerFaceOverrideMap;
    presetId?: string | null;
    presetName?: string | null;
    v2Selection?: MobileV2PresetSelection | null;
    backendPreset?: string;
    updatedAt?: string;
  },
  fetchImpl: typeof fetch = fetch,
): Promise<RemoteProjectIngestResponse> {
  const safeProjectId = normalizeDesktopProjectId(desktopProjectId);
  if (!safeProjectId) {
    throw new Error(t("sync.invalidDesktop"));
  }
  const backendPayload = buildBackendEditPayload(params.recipe, params.strengths, {
    backendPreset: params.backendPreset,
    reshape: params.reshape,
    sceneAi: params.sceneAi,
    perFaceOverrides: params.perFaceOverrides,
  });
  const v2Fields = serializeV2Selection(params.v2Selection);
  const res = await fetchImpl(
    `${normalizeBaseUrl(conn.baseUrl)}/api/remote/projects/${encodeURIComponent(safeProjectId)}/ingest`,
    {
      method: "POST",
      headers: buildHomeRigHeaders(conn.token, { "Content-Type": "application/json" }),
      body: JSON.stringify({
        staged_path: params.stagedPath,
        ...(params.mobilePhotoId ? { mobile_photo_id: params.mobilePhotoId } : {}),
        ...(params.filename ? { filename: params.filename } : {}),
        ...(params.sourceSha256 ? { source_sha256: params.sourceSha256 } : {}),
        preset: backendPayload.preset,
        ...(params.presetId ? { mobile_preset_id: params.presetId } : {}),
        ...(params.presetName ? { mobile_preset_name: params.presetName } : {}),
        ...v2Fields,
        strength_overrides: backendPayload.strength_overrides,
        adjustments: backendPayload.adjustments,
        face_edits: backendPayload.face_edits,
        ...(backendPayload.color_match ? { color_match: backendPayload.color_match } : {}),
        culling: {},
        updated_at: params.updatedAt ?? new Date().toISOString(),
      }),
    },
  );
  if (!res.ok) {
    throw new Error(await readErrorDetail(res));
  }
  return (await res.json()) as RemoteProjectIngestResponse;
}

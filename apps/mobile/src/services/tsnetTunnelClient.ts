import { bridgeText, type CodedNotice } from "../i18n/bridge";
import { t } from "../i18n";
/** Embedded Tailscale (`tsnet`) Android bridge client & `PCM3:` unified pairing codec. */

import type {
  HomeRigConnection,
  TsnetClientStatus,
  TsnetRouteMode,
  UnifiedIrohTarget,
  UnifiedPairingPayloadV3,
  UnifiedTailscaleTarget,
} from "../types/mobile";

export const PAIRING_V3_PREFIX = "PCM3:";
const ENDPOINT_ID_HEX_RE = /^[0-9a-f]{64}$/i;

export interface TsnetStartRequest {
  targetHost: string;
  targetPort: number;
  token: string;
  controlUrl?: string | null;
  authKey?: string | null;
  hostname?: string | null;
}

interface AndroidTsnetBridgeWindow {
  __PORTRAIT_CRAFT_ANDROID__?: {
    getBridgeInfo?: () => string;
    getTsnetStatus?: () => string;
    startTsnetClient?: (configJson: string) => string;
    startTsnetClientAsync?: (configJson: string, callbackId: string) => void;
    stopTsnetClient?: () => string;
    logoutTsnetClient?: () => string;
    logoutTsnetClientAsync?: (callbackId: string) => void;
    notifyTsnetNetworkChange?: () => string;
    openExternalBrowser?: (url: string) => string;
  };
  __PORTRAIT_CRAFT_TSNET_RESOLVE__?: (callbackId: string, resultJson: string) => void;
}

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

function normalizeHttpOrigin(raw: string): string | null {
  const trimmed = raw.trim().replace(/\/+$/g, "");
  if (!trimmed) return null;
  const withScheme = /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
  try {
    const parsed = new URL(withScheme);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return parsed.origin;
  } catch {
    return null;
  }
}

export function isUnifiedPairingCode(raw: string): boolean {
  return raw.trim().startsWith(PAIRING_V3_PREFIX);
}

export function encodeUnifiedPairingCode(payload: UnifiedPairingPayloadV3): string {
  if (payload.v !== 3) {
    throw new Error(t("ts.version"));
  }
  const token = payload.token.trim();
  if (token.length < 8) {
    throw new Error(t("ts.token"));
  }
  const lanUrls = Array.isArray(payload.lanUrls)
    ? payload.lanUrls
        .map((u) => normalizeHttpOrigin(u))
        .filter((u): u is string => Boolean(u))
    : [];

  const cleaned: UnifiedPairingPayloadV3 = {
    v: 3,
    ...(payload.host?.trim() ? { host: payload.host.trim() } : {}),
    token,
    lanUrls,
    ...(payload.tailscale ? { tailscale: payload.tailscale } : {}),
    ...(payload.iroh ? { iroh: payload.iroh } : {}),
  };
  return PAIRING_V3_PREFIX + base64UrlEncode(JSON.stringify(cleaned));
}

export function parseUnifiedPairingCode(raw: string): UnifiedPairingPayloadV3 {
  const text = raw.trim();
  if (!text.startsWith(PAIRING_V3_PREFIX)) {
    throw new Error(t("ts.prefix"));
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(base64UrlDecode(text.slice(PAIRING_V3_PREFIX.length)));
  } catch {
    throw new Error(t("ts.decode"));
  }
  if (typeof parsed !== "object" || parsed === null) {
    throw new Error(t("ts.corrupt"));
  }
  const rec = parsed as Record<string, unknown>;
  if (rec.v !== 3) {
    throw new Error(t("ts.unsupported", { version: String(rec.v) }));
  }
  const token = typeof rec.token === "string" ? rec.token.trim() : "";
  if (token.length < 8) {
    throw new Error(t("ts.invalidToken"));
  }
  const lanUrls = Array.isArray(rec.lanUrls)
    ? rec.lanUrls
        .filter((u): u is string => typeof u === "string")
        .map((u) => normalizeHttpOrigin(u))
        .filter((u): u is string => Boolean(u))
    : [];

  let tailscale: UnifiedTailscaleTarget | undefined;
  if (rec.tailscale && typeof rec.tailscale === "object") {
    const ts = rec.tailscale as Record<string, unknown>;
    const ips = Array.isArray(ts.ips)
      ? ts.ips
          .filter((s): s is string => typeof s === "string" && s.trim().length > 0)
          .map((s) => s.trim())
      : [];
    const dnsName =
      typeof ts.dnsName === "string" && ts.dnsName.trim() ? ts.dnsName.trim() : undefined;
    const hostname =
      typeof ts.hostname === "string" && ts.hostname.trim()
        ? ts.hostname.trim()
        : "portrait-craft-pc";
    const port =
      typeof ts.port === "number" && Number.isInteger(ts.port) && ts.port > 0 && ts.port <= 65535
        ? ts.port
        : 8765;
    const controlUrl =
      typeof ts.controlUrl === "string" && ts.controlUrl.trim() ? ts.controlUrl.trim() : null;
    if (ips.length > 0 || dnsName) {
      tailscale = {
        hostname,
        ...(dnsName ? { dnsName } : {}),
        ips,
        port,
        controlUrl,
        embeddedTsnet: ts.embeddedTsnet !== false,
      };
    }
  }

  let iroh: UnifiedIrohTarget | undefined;
  if (rec.iroh && typeof rec.iroh === "object") {
    const ir = rec.iroh as Record<string, unknown>;
    const endpointId =
      typeof ir.endpointId === "string" ? ir.endpointId.trim().toLowerCase() : "";
    if (ENDPOINT_ID_HEX_RE.test(endpointId)) {
      const relayUrl =
        typeof ir.relayUrl === "string" && ir.relayUrl.trim() ? ir.relayUrl.trim() : undefined;
      const directAddrs = Array.isArray(ir.directAddrs)
        ? ir.directAddrs
            .filter((s): s is string => typeof s === "string" && s.trim().length > 0)
            .map((s) => s.trim())
        : undefined;
      iroh = {
        endpointId,
        ...(relayUrl ? { relayUrl } : {}),
        ...(directAddrs && directAddrs.length > 0 ? { directAddrs } : {}),
      };
    }
  }

  if (lanUrls.length === 0 && !tailscale && !iroh) {
    throw new Error(t("ts.noRoutes"));
  }

  const host = typeof rec.host === "string" && rec.host.trim() ? rec.host.trim() : undefined;
  return {
    v: 3,
    ...(host ? { host } : {}),
    token,
    lanUrls,
    ...(tailscale ? { tailscale } : {}),
    ...(iroh ? { iroh } : {}),
  };
}

function getAndroidBridge() {
  if (typeof window === "undefined") return undefined;
  return (window as unknown as AndroidTsnetBridgeWindow).__PORTRAIT_CRAFT_ANDROID__;
}

function normalizeTsnetRouteMode(raw?: string | null): TsnetRouteMode {
  if (
    raw === "tailscale_p2p" ||
    raw === "tailscale_derp" ||
    raw === "negotiating" ||
    raw === "needs_login" ||
    raw === "disconnected"
  ) {
    return raw;
  }
  return "disconnected";
}

function parseTsnetStatusJson(raw?: string | null): TsnetClientStatus {
  const fallback: TsnetClientStatus = {
    available: false,
    active: false,
    backendState: "Unavailable",
    needsLogin: false,
    tailscaleIps: [],
    routeMode: "disconnected",
  };
  if (!raw) return fallback;
  try {
    const parsed = JSON.parse(raw) as Partial<TsnetClientStatus> & CodedNotice;
    return {
      available: Boolean(parsed.available),
      active: Boolean(parsed.active),
      backendState: typeof parsed.backendState === "string" ? parsed.backendState : "Stopped",
      needsLogin: Boolean(parsed.needsLogin),
      authUrl: typeof parsed.authUrl === "string" && parsed.authUrl ? parsed.authUrl : null,
      localProxyUrl:
        typeof parsed.localProxyUrl === "string" && parsed.localProxyUrl
          ? parsed.localProxyUrl
          : null,
      targetAddr:
        typeof parsed.targetAddr === "string" && parsed.targetAddr ? parsed.targetAddr : null,
      hostname: typeof parsed.hostname === "string" && parsed.hostname ? parsed.hostname : null,
      dnsName: typeof parsed.dnsName === "string" && parsed.dnsName ? parsed.dnsName : null,
      tailscaleIps: Array.isArray(parsed.tailscaleIps)
        ? parsed.tailscaleIps.filter((s): s is string => typeof s === "string")
        : [],
      controlUrl:
        typeof parsed.controlUrl === "string" && parsed.controlUrl ? parsed.controlUrl : null,
      routeMode: normalizeTsnetRouteMode(parsed.routeMode),
      derpRegion:
        typeof parsed.derpRegion === "string" && parsed.derpRegion ? parsed.derpRegion : null,
      remoteAddr:
        typeof parsed.remoteAddr === "string" && parsed.remoteAddr ? parsed.remoteAddr : null,
      rttMs: typeof parsed.rttMs === "number" && parsed.rttMs > 0 ? parsed.rttMs : null,
      lastError: bridgeText(parsed.errorCode, parsed.lastError) || null,
    };
  } catch {
    return fallback;
  }
}

export function isEmbeddedTsnetSupported(): boolean {
  const bridge = getAndroidBridge();
  if (!bridge?.getTsnetStatus) return false;
  try {
    if (bridge.getBridgeInfo) {
      const info = JSON.parse(bridge.getBridgeInfo()) as { tsnetAvailable?: boolean };
      if (typeof info.tsnetAvailable === "boolean") {
        return info.tsnetAvailable;
      }
    }
    return parseTsnetStatusJson(bridge.getTsnetStatus()).available;
  } catch {
    return false;
  }
}

let nextTsnetCallbackSeq = 1;
const pendingTsnetCallbacks = new Map<
  string,
  {
    resolve: (rawJson: string) => void;
    reject: (err: Error) => void;
    timer: ReturnType<typeof setTimeout>;
  }
>();

function ensureTsnetCallbackDispatcher(): void {
  if (typeof window === "undefined") return;
  const win = window as unknown as AndroidTsnetBridgeWindow;
  if (!win.__PORTRAIT_CRAFT_TSNET_RESOLVE__) {
    win.__PORTRAIT_CRAFT_TSNET_RESOLVE__ = (callbackId: string, resultJson: string) => {
      const entry = pendingTsnetCallbacks.get(callbackId);
      if (!entry) return;
      pendingTsnetCallbacks.delete(callbackId);
      clearTimeout(entry.timer);
      entry.resolve(resultJson);
    };
  }
}

function invokeAndroidTsnetAsync(
  invoke: (callbackId: string) => void,
  timeoutMs: number,
  timeoutMessage: string,
): Promise<string> {
  ensureTsnetCallbackDispatcher();
  const callbackId = `tsnet_cb_${Date.now()}_${nextTsnetCallbackSeq++}`;
  return new Promise<string>((resolve, reject) => {
    const timer = setTimeout(() => {
      pendingTsnetCallbacks.delete(callbackId);
      reject(new Error(timeoutMessage));
    }, timeoutMs);
    pendingTsnetCallbacks.set(callbackId, { resolve, reject, timer });
    try {
      invoke(callbackId);
    } catch (err) {
      pendingTsnetCallbacks.delete(callbackId);
      clearTimeout(timer);
      reject(err instanceof Error ? err : new Error(String(err)));
    }
  });
}

export async function getEmbeddedTsnetStatus(): Promise<TsnetClientStatus> {
  const bridge = getAndroidBridge();
  if (!bridge?.getTsnetStatus) {
    return parseTsnetStatusJson(null);
  }
  return parseTsnetStatusJson(bridge.getTsnetStatus());
}

export async function startEmbeddedTsnetClient(
  req: TsnetStartRequest,
): Promise<TsnetClientStatus> {
  const bridge = getAndroidBridge();
  if (!bridge?.startTsnetClientAsync && !bridge?.startTsnetClient) {
    throw new Error(t("ts.noBridge"));
  }
  const payload = JSON.stringify({
    targetHost: req.targetHost.trim(),
    targetPort: req.targetPort,
    token: req.token.trim(),
    ...(req.controlUrl?.trim() ? { controlUrl: req.controlUrl.trim() } : {}),
    ...(req.authKey?.trim() ? { authKey: req.authKey.trim() } : {}),
    ...(req.hostname?.trim() ? { hostname: req.hostname.trim() } : {}),
  });
  const rawJson = bridge.startTsnetClientAsync
    ? await invokeAndroidTsnetAsync(
        (callbackId) => bridge.startTsnetClientAsync!(payload, callbackId),
        15_000,
        t("ts.startTimeout"),
      )
    : bridge.startTsnetClient!(payload);
  const status = parseTsnetStatusJson(rawJson);
  if (!status.available) {
    throw new Error(t("ts.noEngine"));
  }
  if (status.lastError && !status.active && !status.needsLogin) {
    throw new Error(status.lastError);
  }
  return status;
}

export async function stopEmbeddedTsnetClient(): Promise<void> {
  const bridge = getAndroidBridge();
  if (bridge?.stopTsnetClient) {
    bridge.stopTsnetClient();
  }
}

export async function logoutEmbeddedTsnetClient(): Promise<TsnetClientStatus> {
  const bridge = getAndroidBridge();
  if (!bridge?.logoutTsnetClientAsync && !bridge?.logoutTsnetClient) {
    return parseTsnetStatusJson(null);
  }
  const rawJson = bridge.logoutTsnetClientAsync
    ? await invokeAndroidTsnetAsync(
        (callbackId) => bridge.logoutTsnetClientAsync!(callbackId),
        10_000,
        t("ts.logoutTimeout"),
      )
    : bridge.logoutTsnetClient!();
  return parseTsnetStatusJson(rawJson);
}

export async function notifyEmbeddedTsnetNetworkChange(): Promise<TsnetClientStatus> {
  const bridge = getAndroidBridge();
  if (!bridge?.notifyTsnetNetworkChange) {
    return parseTsnetStatusJson(null);
  }
  return parseTsnetStatusJson(bridge.notifyTsnetNetworkChange());
}

export function openMobileExternalBrowser(url: string): boolean {
  const clean = url.trim();
  if (!clean.startsWith("https://") && !clean.startsWith("http://")) return false;
  const bridge = getAndroidBridge();
  if (bridge?.openExternalBrowser && clean.startsWith("https://")) {
    try {
      const res = JSON.parse(bridge.openExternalBrowser(clean)) as { ok?: boolean };
      if (res.ok) return true;
    } catch {
      // Fall through to window.open
    }
  }
  if (typeof window !== "undefined") {
    window.open(clean, "_blank", "noopener,noreferrer");
    return true;
  }
  return false;
}

/** Build a clear, transparent real-time link badge without ever mutating user upload mode. */
export function formatHomeRigRouteBadge(conn: HomeRigConnection): string {
  const rttSuffix =
    typeof conn.latencyMs === "number" && Number.isFinite(conn.latencyMs) && conn.latencyMs > 0
      ? ` · ${Math.round(conn.latencyMs)}ms`
      : "";

  if (conn.tsnetNeedsLogin) {
    return t("route.login");
  }

  switch (conn.transportMode) {
    case "lan_direct":
      return t("route.lan", { rtt: rttSuffix });
    case "system_tailscale":
      return t("route.system", { rtt: rttSuffix });
    case "embedded_tsnet":
      if (conn.tsnetRouteMode === "tailscale_p2p") {
        return t("route.p2p", { rtt: rttSuffix });
      }
      if (conn.tsnetRouteMode === "tailscale_derp") {
        const region = conn.tsnetDerpRegion ? ` (${conn.tsnetDerpRegion})` : "";
        return t("route.derp", { region, rtt: rttSuffix });
      }
      return t("route.embedded", { rtt: rttSuffix });
    case "p2p_hole_punch":
      if (conn.p2pRouteMode === "p2p_direct") {
        return t("route.irohP2p", { rtt: rttSuffix });
      }
      if (conn.p2pRouteMode === "encrypted_relay") {
        return t("route.irohRelay", { rtt: rttSuffix });
      }
      return t("route.iroh", { rtt: rttSuffix });
    case "direct_http":
    default:
      return t("route.direct", { rtt: rttSuffix });
  }
}

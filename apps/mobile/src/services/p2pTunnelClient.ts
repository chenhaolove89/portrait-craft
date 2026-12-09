/** Native QUIC P2P hole-punching IPC client & PCM2 pairing codec for Portrait Craft Mobile. */

import type { P2pPairingPayload, P2pRouteMode, P2pTunnelStatus } from "../types/mobile";

export const PAIRING_V2_PREFIX = "PCM2:";
const ENDPOINT_ID_HEX_RE = /^[0-9a-f]{64}$/i;

export interface P2pTunnelConnectRequest {
  endpointId: string;
  token: string;
  relayUrl?: string;
  customRelayUrl?: string;
  directAddrs?: string[];
  disableRelay?: boolean;
}

export type TauriInvokeFn = <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;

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

function normalizeOptionalRelayUrl(raw?: string | null): string | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) return undefined;
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`无效的中继服务器地址：${trimmed}`);
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error("中继服务器地址必须以 https:// 或 http:// 开头。");
  }
  return parsed.toString();
}

export function isValidEndpointId(raw: string): boolean {
  return ENDPOINT_ID_HEX_RE.test(raw.trim());
}

export function isP2pPairingCode(raw: string): boolean {
  return raw.trim().startsWith(PAIRING_V2_PREFIX);
}

export function formatEndpointFingerprint(endpointId?: string | null): string {
  const trimmed = endpointId?.trim() ?? "";
  if (trimmed.length <= 16) return trimmed || "-";
  return `${trimmed.slice(0, 8)}…${trimmed.slice(-6)}`;
}

/** Encode a P2P hole-punching pairing payload into compact `PCM2:` format. */
export function encodeP2pPairingCode(payload: P2pPairingPayload): string {
  if (payload.v !== 2) {
    throw new Error("PCM2 配对码版本必须为 2。");
  }
  const endpointId = payload.endpointId.trim().toLowerCase();
  if (!isValidEndpointId(endpointId)) {
    throw new Error("电脑节点公钥 EndpointId 无效（需为 64 位十六进制公钥）。");
  }
  const token = payload.token.trim();
  if (token.length < 8) {
    throw new Error("配对码缺少有效的访问密钥 Token（至少 8 位）。");
  }
  const relayUrl = normalizeOptionalRelayUrl(payload.relayUrl);
  const directAddrs = Array.isArray(payload.directAddrs)
    ? payload.directAddrs.map((s) => s.trim()).filter(Boolean)
    : [];
  const cleaned: P2pPairingPayload = {
    v: 2,
    endpointId,
    token,
    ...(relayUrl ? { relayUrl } : {}),
    ...(directAddrs.length > 0 ? { directAddrs } : {}),
    ...(payload.host?.trim() ? { host: payload.host.trim() } : {}),
  };
  return PAIRING_V2_PREFIX + base64UrlEncode(JSON.stringify(cleaned));
}

/** Parse and validate a `PCM2:` P2P hole-punching pairing code. */
export function parseP2pPairingCode(raw: string): P2pPairingPayload {
  const text = raw.trim();
  if (!text.startsWith(PAIRING_V2_PREFIX)) {
    throw new Error("异地打洞配对码必须以 PCM2: 开头。");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(base64UrlDecode(text.slice(PAIRING_V2_PREFIX.length)));
  } catch {
    throw new Error("PCM2 配对码解码失败，请确认已复制完整配对码或重新扫码。");
  }
  if (typeof parsed !== "object" || parsed === null) {
    throw new Error("PCM2 配对码结构损坏。");
  }
  const record = parsed as Record<string, unknown>;
  if (record.v !== 2) {
    throw new Error(`不支持的 PCM2 配对码版本：${String(record.v)}`);
  }
  const endpointId =
    typeof record.endpointId === "string" ? record.endpointId.trim().toLowerCase() : "";
  if (!isValidEndpointId(endpointId)) {
    throw new Error("PCM2 配对码中的家庭电脑节点公钥 EndpointId 格式无效。");
  }
  const token = typeof record.token === "string" ? record.token.trim() : "";
  if (token.length < 8) {
    throw new Error("PCM2 配对码缺少有效的访问密钥 Token。");
  }
  const relayUrl =
    typeof record.relayUrl === "string" ? normalizeOptionalRelayUrl(record.relayUrl) : undefined;
  const directAddrs = Array.isArray(record.directAddrs)
    ? record.directAddrs
        .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
        .map((item) => item.trim())
    : undefined;
  const host =
    typeof record.host === "string" && record.host.trim() ? record.host.trim() : undefined;

  return {
    v: 2,
    endpointId,
    token,
    ...(relayUrl ? { relayUrl } : {}),
    ...(directAddrs && directAddrs.length > 0 ? { directAddrs } : {}),
    ...(host ? { host } : {}),
  };
}

export function isTauriP2pRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

async function resolveInvoke(invokeImpl?: TauriInvokeFn): Promise<TauriInvokeFn> {
  if (invokeImpl) return invokeImpl;
  if (!isTauriP2pRuntime()) {
    throw new Error(
      "P2P 异地 UDP 打洞需要运行在 Portrait Craft Mobile 原生客户端（Android APK 或 Tauri 桌面调试壳）中，普通浏览器网页沙盒不支持原生 QUIC 打洞。",
    );
  }
  const mod = await import("@tauri-apps/api/core");
  return mod.invoke as TauriInvokeFn;
}

function normalizeRouteMode(raw?: string | null): P2pRouteMode {
  if (
    raw === "p2p_direct" ||
    raw === "encrypted_relay" ||
    raw === "negotiating" ||
    raw === "disconnected"
  ) {
    return raw;
  }
  return "negotiating";
}

function normalizeStatus(raw: P2pTunnelStatus): P2pTunnelStatus {
  return {
    active: Boolean(raw.active),
    localProxyUrl: raw.localProxyUrl ?? null,
    targetEndpointId: raw.targetEndpointId ?? null,
    clientEndpointId: raw.clientEndpointId ?? null,
    routeMode: normalizeRouteMode(raw.routeMode),
    selectedRemoteAddr: raw.selectedRemoteAddr ?? null,
    rttMs: typeof raw.rttMs === "number" && Number.isFinite(raw.rttMs) ? raw.rttMs : null,
    relayUrl: raw.relayUrl ?? null,
  };
}

export async function openP2pTunnel(
  config: P2pTunnelConnectRequest,
  invokeImpl?: TauriInvokeFn,
): Promise<P2pTunnelStatus> {
  const endpointId = config.endpointId.trim().toLowerCase();
  if (!isValidEndpointId(endpointId)) {
    throw new Error("请输入有效的 64 位电脑节点公钥 EndpointId。");
  }
  const token = config.token.trim();
  if (token.length < 8) {
    throw new Error("访问密钥 Token 至少需要 8 位字符。");
  }
  const customRelayUrl = normalizeOptionalRelayUrl(config.customRelayUrl);
  const relayUrl = normalizeOptionalRelayUrl(config.relayUrl);
  const invoke = await resolveInvoke(invokeImpl);
  const status = await invoke<P2pTunnelStatus>("p2p_tunnel_connect", {
    config: {
      endpointId,
      token,
      relayUrl: relayUrl ?? null,
      customRelayUrl: customRelayUrl ?? null,
      directAddrs: config.directAddrs?.length ? config.directAddrs : null,
      disableRelay: config.disableRelay ?? null,
    },
  });
  return normalizeStatus(status);
}

export async function getP2pTunnelStatus(invokeImpl?: TauriInvokeFn): Promise<P2pTunnelStatus> {
  if (!invokeImpl && !isTauriP2pRuntime()) {
    return {
      active: false,
      localProxyUrl: null,
      targetEndpointId: null,
      clientEndpointId: null,
      routeMode: "disconnected",
      selectedRemoteAddr: null,
      rttMs: null,
      relayUrl: null,
    };
  }
  const invoke = await resolveInvoke(invokeImpl);
  const status = await invoke<P2pTunnelStatus>("p2p_tunnel_status");
  return normalizeStatus(status);
}

export async function closeP2pTunnel(invokeImpl?: TauriInvokeFn): Promise<void> {
  if (!invokeImpl && !isTauriP2pRuntime()) {
    return;
  }
  const invoke = await resolveInvoke(invokeImpl);
  await invoke<void>("p2p_tunnel_disconnect");
}

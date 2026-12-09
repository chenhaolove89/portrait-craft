/** Tauri IPC client for Portrait Craft Desktop's built-in QUIC P2P hole-punching host. */

import { invoke as tauriInvoke, isTauri } from "@tauri-apps/api/core";

export interface DesktopP2pHostStatus {
  running: boolean;
  endpointId: string;
  pairingCode: string | null;
  qrSvgDataUrl: string | null;
  relayUrl: string | null;
  customRelayUrl: string | null;
  directAddrs: string[];
  backendAddr: string;
  backendReachable: boolean;
  autoStart: boolean;
  usingEnvToken: boolean;
  activeStreams: number;
  authenticatedRequests: number;
  rejectedAttempts: number;
}

export interface DesktopP2pStartOptions {
  customRelayUrl?: string;
  autoStart?: boolean;
}

export type DesktopInvokeFn = <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;

export function isDesktopP2pSupported(): boolean {
  try {
    if (isTauri()) return true;
  } catch {
    // Fallback check for SSR / non-browser test runners.
  }
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function formatDesktopEndpointFingerprint(endpointId?: string | null): string {
  const trimmed = endpointId?.trim() ?? "";
  if (trimmed.length <= 16) return trimmed || "-";
  return `${trimmed.slice(0, 8)}…${trimmed.slice(-6)}`;
}

function resolveInvoke(invokeImpl?: DesktopInvokeFn): DesktopInvokeFn {
  if (invokeImpl) return invokeImpl;
  if (!isDesktopP2pSupported()) {
    throw new Error("请在 Portrait Craft 桌面客户端中开启原生 QUIC P2P 手机异地互联。");
  }
  return tauriInvoke as DesktopInvokeFn;
}

export async function fetchMobileP2pStatus(
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopP2pHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopP2pHostStatus>("mobile_p2p_status");
}

export async function startMobileP2pHost(
  options?: DesktopP2pStartOptions,
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopP2pHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopP2pHostStatus>("mobile_p2p_start", {
    options: options
      ? {
          customRelayUrl: options.customRelayUrl,
          autoStart: options.autoStart,
        }
      : null,
  });
}

export async function stopMobileP2pHost(
  disableAutoStart?: boolean,
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopP2pHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopP2pHostStatus>("mobile_p2p_stop", {
    disableAutoStart: disableAutoStart ?? null,
  });
}

export async function rotateMobileP2pToken(
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopP2pHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopP2pHostStatus>("mobile_p2p_rotate_token");
}

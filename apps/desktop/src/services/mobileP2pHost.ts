import { nativeFailure } from "../i18n/native";
import { tr } from "../i18n";
/** Tauri IPC client for Portrait Craft Desktop's embedded Tailscale (`tsnet`) + backup QUIC P2P (`iroh`) host. */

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

export interface TsnetPeerSummary {
  hostName: string;
  dnsName?: string | null;
  ips: string[];
  online: boolean;
  active: boolean;
  curAddr?: string | null;
  relay?: string | null;
  routeMode: string;
  os?: string | null;
}

export interface SystemTailscaleInfo {
  installed: boolean;
  running: boolean;
  hostname?: string | null;
  dnsName?: string | null;
  ips: string[];
}

export interface DesktopTsnetHostStatus {
  sidecarAvailable: boolean;
  sidecarPath: string | null;
  running: boolean;
  backendState: string;
  needsLogin: boolean;
  authUrl: string | null;
  hostname: string;
  dnsName: string | null;
  tailscaleIps: string[];
  listenPort: number;
  controlUrl: string | null;
  backendAddr: string;
  backendReachable: boolean;
  autoStart: boolean;
  usingEnvToken: boolean;
  activeStreams: number;
  authenticatedRequests: number;
  rejectedAttempts: number;
  peers: TsnetPeerSummary[];
  lanUrls: string[];
  systemTailscale: SystemTailscaleInfo;
  unifiedPairingCode: string | null;
  unifiedQrSvgDataUrl: string | null;
  lastError: string | null;
}

export interface DesktopTsnetStartOptions {
  hostname?: string;
  controlUrl?: string;
  authKey?: string;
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
  if (!invokeImpl && !isDesktopP2pSupported()) {
    throw new Error(tr("mobileP2pHost.enableMobileAccessInThePortrait"));
  }
  const invoke: DesktopInvokeFn = invokeImpl ?? tauriInvoke;
  return <T>(command: string, args?: Record<string, unknown>) => invoke<T>(command, args).catch(nativeFailure);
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

export async function fetchMobileTsnetStatus(
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopTsnetHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopTsnetHostStatus>("mobile_tsnet_status");
}

export async function startMobileTsnetHost(
  options?: DesktopTsnetStartOptions,
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopTsnetHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopTsnetHostStatus>("mobile_tsnet_start", {
    options: options
      ? {
          hostname: options.hostname?.trim() || null,
          controlUrl:
            options.controlUrl !== undefined ? options.controlUrl.trim() : null,
          authKey: options.authKey?.trim() || null,
          autoStart: options.autoStart ?? null,
        }
      : null,
  });
}

export async function stopMobileTsnetHost(
  disableAutoStart?: boolean,
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopTsnetHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopTsnetHostStatus>("mobile_tsnet_stop", {
    disableAutoStart: disableAutoStart ?? null,
  });
}

export async function logoutMobileTsnetHost(
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopTsnetHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopTsnetHostStatus>("mobile_tsnet_logout");
}

export async function rotateMobileTsnetToken(
  invokeImpl?: DesktopInvokeFn,
): Promise<DesktopTsnetHostStatus> {
  const fn = resolveInvoke(invokeImpl);
  return fn<DesktopTsnetHostStatus>("mobile_tsnet_rotate_token");
}

export async function openDesktopExternalUrl(
  url: string,
  invokeImpl?: DesktopInvokeFn,
): Promise<void> {
  const clean = url.trim();
  if (!clean) return;
  if (invokeImpl || isDesktopP2pSupported()) {
    const fn = resolveInvoke(invokeImpl);
    await fn<void>("open_external_url", { url: clean });
    return;
  }
  window.open(clean, "_blank", "noopener,noreferrer");
}

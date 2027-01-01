import { bridgeText, type CodedNotice } from "../i18n/bridge";
import { t } from "../i18n";
/**
 * TypeScript client for the native Android USB OTG PTP camera bridge
 * (`window.__PORTRAIT_CRAFT_ANDROID__`) & its Keep-Alive localhost binary frame/capture proxy.
 */

export interface AndroidBridgeInfo {
  bridgeVersion: number;
  localHttpPort: number;
  appVersionName: string;
  canInstallPackages: boolean;
}

export interface SonyPendingCaptureItem {
  captureId: string;
  filename: string;
  sizeBytes: number;
  isRaw: boolean;
  createdAtMs: number;
  source?: "usb" | "ftp" | string;
}

export type SonyUsbConnectionState =
  | "idle"
  | "no_device"
  | "unsupported"
  | "awaiting_permission"
  | "permission_denied"
  | "connecting"
  | "need_pc_remote_menu"
  | "connected"
  | "streaming"
  | "error";

export type UsbCameraProtocolMode =
  | "none"
  | "sony_pc_remote"
  | "canon_eos"
  | "nikon_mtp"
  | "fujifilm_tether"
  | "panasonic_tether"
  | "generic_ptp";
export type UsbCaptureFormatFilter = "raw_and_jpeg" | "jpeg_only" | "raw_only";

export interface SonyUsbStatus extends CodedNotice {
  state: SonyUsbConnectionState;
  brand: string;
  protocolMode: UsbCameraProtocolMode;
  supportsLiveView: boolean;
  supportsRemoteShutter: boolean;
  liveViewEnabled: boolean;
  captureFormatFilter: UsbCaptureFormatFilter;
  model: string;
  vendorId: number;
  productId: number;
  isSony: boolean;
  hasPermission: boolean;
  pcRemoteActive: boolean;
  liveViewReady: boolean;
  fps: number;
  frameSeq: number;
  hintMessage: string;
  menuSetupTip: string;
  lastError: string;
  pendingCaptures: SonyPendingCaptureItem[];
}

export interface WirelessFtpStatus extends CodedNotice {
  running: boolean;
  port: number;
  hostIps: string[];
  username: string;
  password: string;
  receivedCount: number;
  lastFilename: string;
  lastError: string;
}

export interface NativeApkUpdateStatus extends CodedNotice {
  state: "idle" | "downloading" | "ready" | "error";
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
  filePath: string;
  error: string;
  canInstallPackages: boolean;
}

export interface NativeApkInstallResult extends CodedNotice {
  status: "installer_launched" | "need_install_permission" | "missing_file" | "error";
  message?: string;
  error?: string;
}

export interface PortraitCraftAndroidNativeBridge {
  getBridgeInfo(): string;
  getUsbStatus(): string;
  getLiveFrameSeq?(): string;
  connectUsbCamera(): string;
  reconnectUsbCamera?(): string;
  disconnectUsbCamera(): string;
  setLiveViewEnabled?(enabled: boolean): string;
  setCaptureFormatFilter?(mode: string): string;
  setKeepScreenOn?(enabled: boolean): string;
  triggerCameraShutter(): string;
  ackCapture(captureId: string): string;
  getCameraDiagnostics?(): string;
  getFtpReceiverStatus?(): string;
  startFtpReceiver?(configJson: string): string;
  stopFtpReceiver?(): string;
  startApkUpdateDownload(apkUrl: string): string;
  getApkUpdateStatus(): string;
  installDownloadedApk(): string;
  openExternalBrowser(url: string): string;
}

declare global {
  interface Window {
    __PORTRAIT_CRAFT_ANDROID__?: PortraitCraftAndroidNativeBridge;
  }
}

export const DEFAULT_SONY_USB_STATUS: SonyUsbStatus = {
  state: "idle",
  brand: "none",
  protocolMode: "none",
  supportsLiveView: false,
  supportsRemoteShutter: false,
  liveViewEnabled: false,
  captureFormatFilter: "raw_and_jpeg",
  model: "",
  vendorId: 0,
  productId: 0,
  isSony: false,
  hasPermission: false,
  pcRemoteActive: false,
  liveViewReady: false,
  fps: 0,
  frameSeq: 0,
  hintMessage: "",
  menuSetupTip: "",
  lastError: "",
  pendingCaptures: [],
};

export const DEFAULT_WIRELESS_FTP_STATUS: WirelessFtpStatus = {
  running: false,
  port: 2121,
  hostIps: [],
  username: "pc",
  password: "",
  receivedCount: 0,
  lastFilename: "",
  lastError: "",
};

const KNOWN_PROTOCOL_MODES = new Set<UsbCameraProtocolMode>([
  "none",
  "sony_pc_remote",
  "canon_eos",
  "nikon_mtp",
  "fujifilm_tether",
  "panasonic_tether",
  "generic_ptp",
]);

function safeParseJson<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function normalizeUsbStatus(raw: string | null | undefined): SonyUsbStatus {
  const parsed = safeParseJson<Partial<SonyUsbStatus>>(raw, {});
  const isSony = Boolean(parsed.isSony);
  const pcRemoteActive = Boolean(parsed.pcRemoteActive);
  // Backward compatibility with bridgeVersion < 4 which did not emit multi-brand fields.
  const protocolMode: UsbCameraProtocolMode =
    parsed.protocolMode && KNOWN_PROTOCOL_MODES.has(parsed.protocolMode)
      ? parsed.protocolMode
      : pcRemoteActive
        ? "sony_pc_remote"
        : "none";
  const supportsLiveView =
    typeof parsed.supportsLiveView === "boolean"
      ? parsed.supportsLiveView
      : protocolMode === "sony_pc_remote" || isSony;
  const supportsRemoteShutter =
    typeof parsed.supportsRemoteShutter === "boolean"
      ? parsed.supportsRemoteShutter
      : protocolMode !== "none" && protocolMode !== "generic_ptp";
  const brand =
    typeof parsed.brand === "string" && parsed.brand.trim().length > 0
      ? parsed.brand.trim()
      : isSony
        ? "sony"
        : protocolMode === "canon_eos"
          ? "canon"
          : protocolMode === "nikon_mtp"
            ? "nikon"
            : protocolMode === "fujifilm_tether"
              ? "fujifilm"
              : protocolMode === "panasonic_tether"
                ? "panasonic"
                : "none";
  return {
    ...DEFAULT_SONY_USB_STATUS,
    ...parsed,
    brand,
    protocolMode,
    supportsLiveView,
    supportsRemoteShutter,
    get hintMessage() { return bridgeText(parsed.hintCode, parsed.hintMessage, parsed.hintParams); },
    get menuSetupTip() { return bridgeText(parsed.menuTipCode, parsed.menuSetupTip); },
    get lastError() { return bridgeText(parsed.errorCode, parsed.lastError); },
    pendingCaptures: Array.isArray(parsed.pendingCaptures) ? parsed.pendingCaptures : [],
  };
}

export function formatCameraProtocolLabel(status: SonyUsbStatus): string {
  switch (status.protocolMode) {
    case "sony_pc_remote":
      return t("usb.sony");
    case "canon_eos":
      return "Canon EOS";
    case "nikon_mtp":
      return "Nikon MTP";
    case "fujifilm_tether":
      return "Fujifilm";
    case "panasonic_tether":
      return "Lumix";
    case "generic_ptp":
      return t("usb.ptp");
    default:
      return t("usb.wired");
  }
}

export function normalizeWirelessFtpStatus(raw: string | null | undefined): WirelessFtpStatus {
  const parsed = safeParseJson<Partial<WirelessFtpStatus>>(raw, {});
  return {
    ...DEFAULT_WIRELESS_FTP_STATUS,
    ...parsed,
    running: Boolean(parsed.running),
    port: typeof parsed.port === "number" && parsed.port > 0 ? parsed.port : 2121,
    hostIps: Array.isArray(parsed.hostIps)
      ? parsed.hostIps.filter((ip): ip is string => typeof ip === "string" && ip.length > 0)
      : [],
    username: typeof parsed.username === "string" && parsed.username ? parsed.username : "pc",
    password: typeof parsed.password === "string" ? parsed.password : "",
    receivedCount: typeof parsed.receivedCount === "number" ? parsed.receivedCount : 0,
    lastFilename: typeof parsed.lastFilename === "string" ? parsed.lastFilename : "",
    errorCode: parsed.errorCode,
    get lastError() { return bridgeText(parsed.errorCode, parsed.lastError); },
  };
}

export function isWirelessFtpSupported(): boolean {
  const bridge = getAndroidNativeBridge();
  return Boolean(bridge && typeof bridge.startFtpReceiver === "function");
}

export function getWirelessFtpStatus(): WirelessFtpStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge || typeof bridge.getFtpReceiverStatus !== "function") {
    return DEFAULT_WIRELESS_FTP_STATUS;
  }
  return normalizeWirelessFtpStatus(bridge.getFtpReceiverStatus());
}

export function startWirelessFtpReceiver(config?: {
  port?: number;
  username?: string;
  password?: string;
}): WirelessFtpStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge || typeof bridge.startFtpReceiver !== "function") {
    return {
      ...DEFAULT_WIRELESS_FTP_STATUS,
      lastError: t("usb.ftpUnavailable"),
    };
  }
  return normalizeWirelessFtpStatus(bridge.startFtpReceiver(JSON.stringify(config ?? {})));
}

export function stopWirelessFtpReceiver(): WirelessFtpStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge || typeof bridge.stopFtpReceiver !== "function") {
    return DEFAULT_WIRELESS_FTP_STATUS;
  }
  return normalizeWirelessFtpStatus(bridge.stopFtpReceiver());
}

export function getCameraDiagnosticsJson(): string | null {
  const bridge = getAndroidNativeBridge();
  if (!bridge || typeof bridge.getCameraDiagnostics !== "function") {
    return null;
  }
  try {
    return bridge.getCameraDiagnostics();
  } catch {
    return null;
  }
}

export function getAndroidNativeBridge(): PortraitCraftAndroidNativeBridge | null {
  if (typeof window === "undefined") return null;
  return window.__PORTRAIT_CRAFT_ANDROID__ ?? null;
}

export function isSonyAndroidUsbSupported(): boolean {
  return getAndroidNativeBridge() !== null;
}

export function getAndroidBridgeInfo(): AndroidBridgeInfo | null {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return null;
  return safeParseJson<AndroidBridgeInfo | null>(bridge.getBridgeInfo(), null);
}

export function getSonyUsbStatus(): SonyUsbStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return DEFAULT_SONY_USB_STATUS;
  return normalizeUsbStatus(bridge.getUsbStatus());
}

/** Ultra-lightweight native live-view frame counter read (avoids full JSON status parsing on every frame). */
export function getSonyLiveFrameSeq(): number {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return 0;
  if (typeof bridge.getLiveFrameSeq === "function") {
    const num = Number(bridge.getLiveFrameSeq());
    if (Number.isFinite(num) && num >= 0) return num;
  }
  return getSonyUsbStatus().frameSeq;
}

export function connectSonyUsbCamera(forceReconnect = false): SonyUsbStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge) {
    return {
      ...DEFAULT_SONY_USB_STATUS,
      state: "unsupported",
      hintMessage: t("usb.native"),
    };
  }
  const raw =
    forceReconnect && typeof bridge.reconnectUsbCamera === "function"
      ? bridge.reconnectUsbCamera()
      : bridge.connectUsbCamera();
  return normalizeUsbStatus(raw);
}

export function disconnectSonyUsbCamera(): SonyUsbStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return DEFAULT_SONY_USB_STATUS;
  return normalizeUsbStatus(bridge.disconnectUsbCamera());
}

export function setSonyLiveViewEnabled(enabled: boolean): SonyUsbStatus | null {
  const bridge = getAndroidNativeBridge();
  if (!bridge || typeof bridge.setLiveViewEnabled !== "function") return null;
  return normalizeUsbStatus(bridge.setLiveViewEnabled(enabled));
}

export function setSonyCaptureFormatFilter(mode: UsbCaptureFormatFilter): SonyUsbStatus | null {
  const bridge = getAndroidNativeBridge();
  if (!bridge || typeof bridge.setCaptureFormatFilter !== "function") return null;
  return normalizeUsbStatus(bridge.setCaptureFormatFilter(mode));
}

export function setAndroidKeepScreenOn(enabled: boolean): boolean {
  const bridge = getAndroidNativeBridge();
  if (!bridge || typeof bridge.setKeepScreenOn !== "function") return false;
  const res = safeParseJson<{ ok?: boolean }>(bridge.setKeepScreenOn(enabled), {});
  return Boolean(res.ok);
}

export function triggerSonyRemoteShutter(): { ok: boolean; error?: string } {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return { ok: false, error: t("usb.noShutter") };
  const result = safeParseJson<{ ok: boolean; error?: string } & CodedNotice>(bridge.triggerCameraShutter(), {
    ok: false,
    error: t("usb.response"),
  });
  return result.ok ? result : { ...result, error: bridgeText(result.errorCode, result.error) };
}

export function ackSonyCapture(captureId: string): boolean {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return false;
  const res = safeParseJson<{ ok?: boolean }>(bridge.ackCapture(captureId), {});
  return Boolean(res.ok);
}

export function buildSonyLiveFrameUrl(localHttpPort: number, frameSeq: number): string {
  return `http://127.0.0.1:${localHttpPort}/sony/live.jpg?seq=${frameSeq}`;
}

export function buildSonyCaptureFileUrl(localHttpPort: number, captureId: string): string {
  return `http://127.0.0.1:${localHttpPort}/sony/capture/${encodeURIComponent(captureId)}`;
}

export function matchesImportFormat(
  isRaw: boolean,
  format: UsbCaptureFormatFilter,
): boolean {
  if (format === "jpeg_only") return !isRaw;
  if (format === "raw_only") return isRaw;
  return true;
}

/**
 * Fetch one newly captured RAW (.ARW/.CR3/.NEF/...) or JPEG photo from the Android loopback bridge
 * WITHOUT acknowledging/deleting it yet. Call `ackSonyCapture` ONLY after ingestion succeeds so
 * photos are never lost on transient decode errors or app lifecycle interrupts.
 */
export async function fetchPendingSonyCapture(
  localHttpPort: number,
  item: SonyPendingCaptureItem,
  fetchImpl: typeof fetch = fetch,
): Promise<File> {
  if (!localHttpPort || localHttpPort <= 0) {
    throw new Error(t("usb.loopback"));
  }
  const url = buildSonyCaptureFileUrl(localHttpPort, item.captureId);
  const res = await fetchImpl(url, { cache: "no-store" });
  if (!res.ok) {
    const err = new Error(t("usb.read", { status: res.status })) as Error & {
      httpStatus?: number;
    };
    err.httpStatus = res.status;
    throw err;
  }
  const blob = await res.blob();
  if (blob.size <= 0) {
    throw new Error(t("usb.empty", { name: item.filename }));
  }
  const mime = item.isRaw ? "application/octet-stream" : blob.type || "image/jpeg";
  return new File([blob], item.filename, {
    type: mime,
    lastModified: item.createdAtMs || Date.now(),
  });
}

/**
 * Backward-compatible helper that fetches and immediately acknowledges a pending capture.
 * Prefer `drainPendingSonyCapturesInOrder` for crash-safe ingestion.
 */
export async function consumePendingSonyCapture(
  localHttpPort: number,
  item: SonyPendingCaptureItem,
  fetchImpl: typeof fetch = fetch,
): Promise<File> {
  const file = await fetchPendingSonyCapture(localHttpPort, item, fetchImpl);
  ackSonyCapture(item.captureId);
  return file;
}

export interface DrainCapturesOptions {
  port: number;
  pendingCaptures: readonly SonyPendingCaptureItem[];
  importFormat: UsbCaptureFormatFilter;
  retryCounts: Map<string, number>;
  maxRetries?: number;
  isCancelled?: () => boolean;
  fetchFile?: (port: number, item: SonyPendingCaptureItem) => Promise<File>;
  onIngestFile: (file: File, item: SonyPendingCaptureItem) => Promise<boolean>;
  onAck?: (captureId: string) => boolean;
  onError?: (message: string, item: SonyPendingCaptureItem) => void;
}

export interface DrainCapturesResult {
  importedCount: number;
  skippedCount: number;
  failedCount: number;
}

/**
 * Strictly sequential, crash-safe capture drain:
 * - Preserves exact shutter order during bursts (no out-of-order concurrent RAW/JPG races)
 * - Skips filtered-out formats BEFORE HTTP transfer and acks them immediately
 * - Calls `onAck` ONLY after `onIngestFile` resolves cleanly so transient failures never lose originals.
 */
export async function drainPendingSonyCapturesInOrder(
  opts: DrainCapturesOptions,
): Promise<DrainCapturesResult> {
  const {
    port,
    pendingCaptures,
    importFormat,
    retryCounts,
    maxRetries = 2,
    isCancelled = () => false,
    fetchFile = fetchPendingSonyCapture,
    onIngestFile,
    onAck = ackSonyCapture,
    onError,
  } = opts;

  const result: DrainCapturesResult = {
    importedCount: 0,
    skippedCount: 0,
    failedCount: 0,
  };

  if (port <= 0 || pendingCaptures.length === 0) {
    return result;
  }

  for (const cap of pendingCaptures) {
    if (isCancelled()) break;

    if (!matchesImportFormat(cap.isRaw, importFormat)) {
      onAck(cap.captureId);
      retryCounts.delete(cap.captureId);
      result.skippedCount += 1;
      continue;
    }

    try {
      const file = await fetchFile(port, cap);
      if (isCancelled()) break;
      const imported = await onIngestFile(file, cap);
      if (imported) {
        // Ack native cache deletion ONLY after the original file has been durably persisted.
        onAck(cap.captureId);
        retryCounts.delete(cap.captureId);
        result.importedCount += 1;
      } else {
        // Do not delete native cache when ingest returned false without durable persistence.
        result.skippedCount += 1;
      }
    } catch (err) {
      const httpStatus = (err as { httpStatus?: number } | null)?.httpStatus;
      const attempts = (retryCounts.get(cap.captureId) ?? 0) + 1;
      retryCounts.set(cap.captureId, attempts);
      result.failedCount += 1;

      const msg = err instanceof Error ? err.message : t("usb.import");
      onError?.(msg, cap);

      // Only acknowledge permanent 404 (cache file already gone). Never delete an unpersisted
      // original on transient persistence/storage failure; stop retrying after maxRetries instead.
      if (httpStatus === 404) {
        onAck(cap.captureId);
        retryCounts.delete(cap.captureId);
      } else if (attempts > maxRetries) {
        break;
      }
    }
  }

  return result;
}

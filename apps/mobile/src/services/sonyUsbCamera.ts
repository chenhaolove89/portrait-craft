/**
 * TypeScript client for the native Android Sony PTP ("PC Remote") USB bridge
 * (`window.__PORTRAIT_CRAFT_ANDROID__`) & its localhost binary frame/capture HTTP proxy.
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

export interface SonyUsbStatus {
  state: SonyUsbConnectionState;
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
  lastError: string;
  pendingCaptures: SonyPendingCaptureItem[];
}

export interface NativeApkUpdateStatus {
  state: "idle" | "downloading" | "ready" | "error";
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
  filePath: string;
  error: string;
  canInstallPackages: boolean;
}

export interface NativeApkInstallResult {
  status: "installer_launched" | "need_install_permission" | "missing_file" | "error";
  message?: string;
  error?: string;
}

export interface PortraitCraftAndroidNativeBridge {
  getBridgeInfo(): string;
  getUsbStatus(): string;
  connectUsbCamera(): string;
  disconnectUsbCamera(): string;
  triggerCameraShutter(): string;
  ackCapture(captureId: string): string;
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
  lastError: "",
  pendingCaptures: [],
};

function safeParseJson<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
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
  const parsed = safeParseJson<Partial<SonyUsbStatus>>(bridge.getUsbStatus(), {});
  return {
    ...DEFAULT_SONY_USB_STATUS,
    ...parsed,
    pendingCaptures: Array.isArray(parsed.pendingCaptures) ? parsed.pendingCaptures : [],
  };
}

export function connectSonyUsbCamera(): SonyUsbStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge) {
    return {
      ...DEFAULT_SONY_USB_STATUS,
      state: "unsupported",
      hintMessage: "请在 Android 手机安装包中使用原生 USB PC 遥控联机功能。",
    };
  }
  const parsed = safeParseJson<Partial<SonyUsbStatus>>(bridge.connectUsbCamera(), {});
  return {
    ...DEFAULT_SONY_USB_STATUS,
    ...parsed,
    pendingCaptures: Array.isArray(parsed.pendingCaptures) ? parsed.pendingCaptures : [],
  };
}

export function disconnectSonyUsbCamera(): SonyUsbStatus {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return DEFAULT_SONY_USB_STATUS;
  const parsed = safeParseJson<Partial<SonyUsbStatus>>(bridge.disconnectUsbCamera(), {});
  return {
    ...DEFAULT_SONY_USB_STATUS,
    ...parsed,
    pendingCaptures: Array.isArray(parsed.pendingCaptures) ? parsed.pendingCaptures : [],
  };
}

export function triggerSonyRemoteShutter(): { ok: boolean; error?: string } {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return { ok: false, error: "当前环境不支持 Android 原生 USB 遥控快门。" };
  return safeParseJson<{ ok: boolean; error?: string }>(bridge.triggerCameraShutter(), {
    ok: false,
    error: "无法解析快门响应",
  });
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

/**
 * Fetch one newly captured RAW (.ARW) or JPEG photo from the Android loopback bridge
 * as a standard File object, then acknowledge & delete the temporary native cache file.
 */
export async function consumePendingSonyCapture(
  localHttpPort: number,
  item: SonyPendingCaptureItem,
): Promise<File> {
  if (!localHttpPort || localHttpPort <= 0) {
    throw new Error("Android 本地相机回环通道未就绪。");
  }
  const url = buildSonyCaptureFileUrl(localHttpPort, item.captureId);
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`读取相机原片失败（HTTP ${res.status}）`);
  }
  const blob = await res.blob();
  const mime = item.isRaw ? "application/octet-stream" : blob.type || "image/jpeg";
  const file = new File([blob], item.filename, {
    type: mime,
    lastModified: item.createdAtMs || Date.now(),
  });
  ackSonyCapture(item.captureId);
  return file;
}

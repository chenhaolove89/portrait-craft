import { bridgeText } from "../i18n/bridge";
import { t } from "../i18n";
/**
 * Mobile app automatic GitHub Release update checker + native Android in-app APK updater.
 */

import {
  getAndroidBridgeInfo,
  getAndroidNativeBridge,
  type NativeApkInstallResult,
  type NativeApkUpdateStatus,
} from "./sonyUsbCamera";

export const MOBILE_APP_VERSION = "0.4.2-beta.2";
export const GITHUB_REPO = "chenhaolove89/portrait-craft";
export const GITHUB_LATEST_RELEASE_API = `https://api.github.com/repos/${GITHUB_REPO}/releases/latest`;
export const GITHUB_RELEASES_LIST_API = `https://api.github.com/repos/${GITHUB_REPO}/releases?per_page=15`;
export const PERMANENT_APK_DOWNLOAD_URL = `https://github.com/${GITHUB_REPO}/releases/latest/download/Portrait-Craft-Mobile-android-arm64.apk`;
export const GITHUB_RELEASES_PAGE_URL = `https://github.com/${GITHUB_REPO}/releases`;

export const MOBILE_UPDATE_THROTTLE_MS = 4 * 60 * 60 * 1000; // 4 hours

const KEY_AUTO_CHECK = "pc-mobile-auto-update-enabled";
const KEY_DISMISSED_VER = "pc-mobile-dismissed-update-ver";
const KEY_LAST_CHECK_TS = "pc-mobile-last-update-check-ts";

export interface MobileUpdatePreferences {
  autoCheckEnabled: boolean;
  dismissedVersion: string | null;
}

export interface MobileUpdateCheckResult {
  currentVersion: string;
  latestVersion: string | null;
  updateAvailable: boolean;
  checked: boolean;
  releaseName: string | null;
  releaseUrl: string;
  publishedAt: string | null;
  releaseNotes: string;
  apkName: string | null;
  apkUrl: string;
  apkSizeBytes: number | null;
  error: string | null;
}

const SEMVER_RE =
  /^[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-([0-9A-Za-z.-]+)|\.?(dev|alpha|beta|rc|a|b)(\d+))?(?:\+[0-9A-Za-z.-]+)?$/;

const PEP_STAGE_MAP: Record<string, string> = {
  dev: "dev",
  a: "alpha",
  alpha: "alpha",
  b: "beta",
  beta: "beta",
  rc: "rc",
};

const PRE_TOKEN_RANK: Record<string, number> = {
  dev: -4,
  a: -3,
  alpha: -3,
  b: -2,
  beta: -2,
  rc: -1,
};

export function normalizeVersionTag(tag: string): string {
  return tag.trim().replace(/^[vV]/, "");
}

export function parseSemverTuple(tag: string): [number, number, number, number, string] | null {
  const m = SEMVER_RE.exec(tag.trim());
  if (!m) return null;
  const major = Number(m[1] ?? 0);
  const minor = Number(m[2] ?? 0);
  const patch = Number(m[3] ?? 0);
  let pre = m[4] ?? "";
  if (!pre && m[5]) {
    const kind = PEP_STAGE_MAP[m[5].toLowerCase()] ?? m[5].toLowerCase();
    pre = `${kind}.${Number(m[6] ?? 0)}`;
  }
  const stage = pre ? 0 : 1; // Stable > prerelease
  return [major, minor, patch, stage, pre];
}

export function isPrereleaseMobileVersion(tag: string): boolean {
  const parsed = parseSemverTuple(tag);
  return parsed !== null && parsed[3] === 0;
}

type PreToken = [number, number, string];

function tokenizePrerelease(pre: string): PreToken[] {
  if (!pre) return [];
  return pre
    .split(/[.-]+/)
    .filter(Boolean)
    .map((tok): PreToken => {
      if (/^\d+$/.test(tok)) return [0, Number(tok), ""];
      const lower = tok.toLowerCase();
      if (lower in PRE_TOKEN_RANK) return [1, PRE_TOKEN_RANK[lower], ""];
      return [2, 0, lower];
    });
}

function compareMobileVersions(aTag: string, bTag: string): number | null {
  const a = parseSemverTuple(aTag);
  const b = parseSemverTuple(bTag);
  if (!a || !b) return null;
  for (let i = 0; i < 4; i++) {
    if (a[i] !== b[i]) return (a[i] as number) - (b[i] as number);
  }
  const ta = tokenizePrerelease(a[4]);
  const tb = tokenizePrerelease(b[4]);
  const len = Math.max(ta.length, tb.length);
  for (let i = 0; i < len; i++) {
    const pa = ta[i];
    const pb = tb[i];
    if (!pa && !pb) return 0;
    if (!pa) return -1;
    if (!pb) return 1;
    if (pa[0] !== pb[0]) return pa[0] - pb[0];
    if (pa[1] !== pb[1]) return pa[1] - pb[1];
    if (pa[2] !== pb[2]) return pa[2] < pb[2] ? -1 : 1;
  }
  return 0;
}

export function isNewerMobileVersion(latest: string, current: string): boolean {
  const cmp = compareMobileVersions(latest, current);
  return cmp !== null && cmp > 0;
}

export function getCurrentMobileVersion(): string {
  const bridgeInfo = getAndroidBridgeInfo();
  const ver = bridgeInfo?.appVersionName?.trim();
  if (ver && parseSemverTuple(ver)) {
    return normalizeVersionTag(ver);
  }
  return MOBILE_APP_VERSION;
}

function getStorage(): Storage | null {
  try {
    return typeof window !== "undefined" && window.localStorage ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function loadMobileUpdatePreferences(): MobileUpdatePreferences {
  const s = getStorage();
  if (!s) return { autoCheckEnabled: true, dismissedVersion: null };
  const rawAuto = s.getItem(KEY_AUTO_CHECK);
  const autoCheckEnabled = rawAuto === null ? true : rawAuto !== "false";
  const rawDismissed = s.getItem(KEY_DISMISSED_VER);
  const dismissedVersion = rawDismissed && rawDismissed.trim() ? rawDismissed.trim() : null;
  return { autoCheckEnabled, dismissedVersion };
}

export function setMobileAutoUpdateEnabled(enabled: boolean): void {
  try {
    getStorage()?.setItem(KEY_AUTO_CHECK, enabled ? "true" : "false");
  } catch {
    // Ignore storage quota issues.
  }
}

export function dismissMobileUpdateVersion(version: string | null): void {
  const s = getStorage();
  if (!s) return;
  try {
    if (version && version.trim()) {
      s.setItem(KEY_DISMISSED_VER, normalizeVersionTag(version));
    } else {
      s.removeItem(KEY_DISMISSED_VER);
    }
  } catch {
    // Ignore storage quota issues.
  }
}

export function shouldRunMobileStartupUpdateCheck(now = Date.now()): boolean {
  const { autoCheckEnabled } = loadMobileUpdatePreferences();
  if (!autoCheckEnabled) return false;
  const raw = getStorage()?.getItem(KEY_LAST_CHECK_TS);
  const lastTs = raw ? Number(raw) : 0;
  if (!Number.isFinite(lastTs) || lastTs <= 0) return true;
  return now - lastTs >= MOBILE_UPDATE_THROTTLE_MS;
}

export function markMobileStartupUpdateChecked(now = Date.now()): void {
  try {
    getStorage()?.setItem(KEY_LAST_CHECK_TS, String(Math.floor(now)));
  } catch {
    // Ignore storage errors.
  }
}

export function formatApkBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes <= 0) return "";
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

interface GitHubReleaseAsset {
  name?: string;
  browser_download_url?: string;
  size?: number;
}

interface GitHubLatestReleasePayload {
  tag_name?: string;
  name?: string;
  draft?: boolean;
  prerelease?: boolean;
  html_url?: string;
  published_at?: string;
  body?: string;
  assets?: GitHubReleaseAsset[];
}

export function selectRecommendedApkAsset(
  assets: readonly GitHubReleaseAsset[] | undefined,
): { name: string | null; url: string; sizeBytes: number | null } {
  const list = Array.isArray(assets) ? assets : [];
  const apks = list.filter(
    (a) =>
      typeof a.name === "string" &&
      /\.apk$/i.test(a.name) &&
      typeof a.browser_download_url === "string" &&
      a.browser_download_url.startsWith("https://"),
  );
  if (apks.length === 0) {
    return { name: null, url: PERMANENT_APK_DOWNLOAD_URL, sizeBytes: null };
  }
  // Prefer versioned arm64 APK, then permanent alias, then first APK.
  const preferred =
    apks.find((a) => /_\d+\.\d+.*arm64.*\.apk$/i.test(a.name ?? "")) ??
    apks.find((a) => /android-arm64\.apk$/i.test(a.name ?? "")) ??
    apks[0];
  return {
    name: preferred.name ?? null,
    url: preferred.browser_download_url ?? PERMANENT_APK_DOWNLOAD_URL,
    sizeBytes: typeof preferred.size === "number" && preferred.size > 0 ? preferred.size : null,
  };
}

function summarizeReleaseBody(body: string | undefined): string {
  if (!body || !body.trim()) return t("update.notes");
  const text = body.trim();
  return text.length > 600 ? `${text.slice(0, 599).trimEnd()}…` : text;
}

function pickReleaseFromResponse(
  raw: unknown,
  allowPrerelease: boolean,
): GitHubLatestReleasePayload | null {
  if (Array.isArray(raw)) {
    let best: GitHubLatestReleasePayload | null = null;
    for (const item of raw) {
      if (!item || typeof item !== "object") continue;
      const rel = item as GitHubLatestReleasePayload;
      if (rel.draft) continue;
      const rawTag = (rel.tag_name ?? "").trim();
      if (!rawTag || !parseSemverTuple(rawTag)) continue;
      const isPre = Boolean(rel.prerelease) || isPrereleaseMobileVersion(rawTag);
      if (!allowPrerelease && isPre) continue;
      if (!best) {
        best = rel;
        continue;
      }
      const bestTag = (best.tag_name ?? "").trim();
      const cmp = compareMobileVersions(rawTag, bestTag);
      if (cmp !== null && cmp > 0) {
        best = rel;
      }
    }
    return best;
  }
  if (raw && typeof raw === "object") {
    return raw as GitHubLatestReleasePayload;
  }
  return null;
}

export async function checkMobileAppUpdate(
  currentVersion = getCurrentMobileVersion(),
  fetchImpl: typeof fetch = fetch,
  options?: { includePrerelease?: boolean },
): Promise<MobileUpdateCheckResult> {
  const normalizedCur = normalizeVersionTag(currentVersion);
  const allowPrerelease =
    options?.includePrerelease ?? isPrereleaseMobileVersion(normalizedCur);
  const apiUrl = allowPrerelease ? GITHUB_RELEASES_LIST_API : GITHUB_LATEST_RELEASE_API;
  const failure = (error: string): MobileUpdateCheckResult => ({
    currentVersion: normalizedCur,
    latestVersion: null,
    updateAvailable: false,
    checked: false,
    releaseName: null,
    releaseUrl: GITHUB_RELEASES_PAGE_URL,
    publishedAt: null,
    releaseNotes: "",
    apkName: null,
    apkUrl: PERMANENT_APK_DOWNLOAD_URL,
    apkSizeBytes: null,
    error,
  });
  try {
    const res = await fetchImpl(apiUrl, {
      headers: { Accept: "application/vnd.github+json" },
    });
    if (!res.ok) {
      return failure(t("update.http", { status: res.status }));
    }
    const rawJson = (await res.json()) as unknown;
    const payload = pickReleaseFromResponse(rawJson, allowPrerelease);
    if (!payload) {
      return {
        currentVersion: normalizedCur,
        latestVersion: normalizedCur,
        updateAvailable: false,
        checked: true,
        releaseName: null,
        releaseUrl: GITHUB_RELEASES_PAGE_URL,
        publishedAt: null,
        releaseNotes: "",
        apkName: null,
        apkUrl: PERMANENT_APK_DOWNLOAD_URL,
        apkSizeBytes: null,
        error: null,
      };
    }
    const rawTag = (payload.tag_name ?? "").trim();
    const latestVer = rawTag ? normalizeVersionTag(rawTag) : normalizedCur;
    const isPre = Boolean(payload.prerelease) || isPrereleaseMobileVersion(latestVer);
    const updateAvailable =
      (allowPrerelease || !isPre) && isNewerMobileVersion(latestVer, normalizedCur);
    const asset = selectRecommendedApkAsset(payload.assets);

    return {
      currentVersion: normalizedCur,
      latestVersion: latestVer,
      updateAvailable,
      checked: true,
      releaseName: payload.name?.trim() || rawTag || null,
      releaseUrl: payload.html_url || GITHUB_RELEASES_PAGE_URL,
      publishedAt: payload.published_at ?? null,
      releaseNotes: summarizeReleaseBody(payload.body),
      apkName: asset.name,
      apkUrl: asset.url,
      apkSizeBytes: asset.sizeBytes,
      error: null,
    };
  } catch {
    return failure(t("update.network"));
  }
}

export function startNativeApkDownload(apkUrl: string): NativeApkUpdateStatus | null {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return null;
  try {
    const result = JSON.parse(bridge.startApkUpdateDownload(apkUrl)) as NativeApkUpdateStatus;
    return { ...result, error: bridgeText(result.errorCode, result.error) };
  } catch {
    return null;
  }
}

export function getNativeApkDownloadStatus(): NativeApkUpdateStatus | null {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return null;
  try {
    const result = JSON.parse(bridge.getApkUpdateStatus()) as NativeApkUpdateStatus;
    return { ...result, error: bridgeText(result.errorCode, result.error) };
  } catch {
    return null;
  }
}

export function triggerNativeApkInstall(): NativeApkInstallResult | null {
  const bridge = getAndroidNativeBridge();
  if (!bridge) return null;
  try {
    const result = JSON.parse(bridge.installDownloadedApk()) as NativeApkInstallResult;
    if (result.errorCode) result.error = bridgeText(result.errorCode, result.error);
    if (result.hintCode) result.message = bridgeText(result.hintCode, result.message);
    return result;
  } catch {
    return null;
  }
}

export function openApkUrlInBrowser(url: string): void {
  const bridge = getAndroidNativeBridge();
  if (bridge) {
    bridge.openExternalBrowser(url);
    return;
  }
  if (typeof window !== "undefined") {
    window.open(url, "_blank", "noopener,noreferrer");
  }
}

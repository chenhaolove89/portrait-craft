import { invoke, isTauri } from "@tauri-apps/api/core";

export function updatesManagedByStore(): boolean {
  return import.meta.env.MODE === "microsoft-store";
}

const AUTO_UPDATE_KEY = "portrait-craft.auto-update-check";
const DISMISSED_VERSION_KEY = "portrait-craft.dismissed-update-version";
const LAST_CHECK_TS_KEY = "portrait-craft.last-auto-update-ts";

export const STARTUP_UPDATE_THROTTLE_MS = 4 * 60 * 60 * 1000;

export interface UpdatePreferences {
  autoCheckEnabled: boolean;
  dismissedVersion: string | null;
}

function getStorage(): Storage | null {
  try {
    return typeof window !== "undefined" && window.localStorage ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function loadUpdatePreferences(): UpdatePreferences {
  const storage = getStorage();
  if (!storage) {
    return { autoCheckEnabled: true, dismissedVersion: null };
  }
  const rawAuto = storage.getItem(AUTO_UPDATE_KEY);
  const autoCheckEnabled = rawAuto === null ? true : rawAuto !== "false";
  const rawDismissed = storage.getItem(DISMISSED_VERSION_KEY);
  const dismissedVersion = rawDismissed && rawDismissed.trim() ? rawDismissed.trim() : null;
  return { autoCheckEnabled, dismissedVersion };
}

export function setAutoUpdateEnabled(enabled: boolean): void {
  const storage = getStorage();
  if (!storage) return;
  try {
    storage.setItem(AUTO_UPDATE_KEY, enabled ? "true" : "false");
  } catch {
    // Ignore storage quota errors
  }
}

export function dismissUpdateVersion(version: string | null): void {
  const storage = getStorage();
  if (!storage) return;
  try {
    if (version && version.trim()) {
      storage.setItem(DISMISSED_VERSION_KEY, version.trim());
    } else {
      storage.removeItem(DISMISSED_VERSION_KEY);
    }
  } catch {
    // Ignore storage quota errors
  }
}

export function shouldRunStartupUpdateCheck(now = Date.now()): boolean {
  if (updatesManagedByStore()) return false;
  const { autoCheckEnabled } = loadUpdatePreferences();
  if (!autoCheckEnabled) return false;
  const storage = getStorage();
  if (!storage) return true;
  const raw = storage.getItem(LAST_CHECK_TS_KEY);
  const lastTs = raw ? Number(raw) : 0;
  if (!Number.isFinite(lastTs) || lastTs <= 0) return true;
  return now - lastTs >= STARTUP_UPDATE_THROTTLE_MS;
}

export function markStartupUpdateChecked(now = Date.now()): void {
  const storage = getStorage();
  if (!storage) return;
  try {
    storage.setItem(LAST_CHECK_TS_KEY, String(Math.floor(now)));
  } catch {
    // Ignore storage quota errors
  }
}

export function isValidExternalHttpsUrl(url: string): boolean {
  const cleaned = url.trim();
  if (!/^https:\/\/[^\s"'`<>|;\\]+$/i.test(cleaned)) return false;
  try {
    const parsed = new URL(cleaned);
    if (parsed.protocol !== "https:" || !parsed.hostname.includes(".")) return false;
    // Allow & in query/hash params (e.g. GitHub issues / signed URLs), never in host/pathname
    if (parsed.hostname.includes("&") || parsed.pathname.includes("&")) return false;
    return true;
  } catch {
    return false;
  }
}

export async function openExternalReleaseUrl(url: string): Promise<boolean> {
  const cleaned = url.trim();
  if (!isValidExternalHttpsUrl(cleaned)) return false;
  if (isTauri()) {
    try {
      await invoke("open_external_url", { url: cleaned });
      return true;
    } catch {
      // Fallback to window.open below
    }
  }
  if (typeof window !== "undefined" && typeof window.open === "function") {
    window.open(cleaned, "_blank", "noopener,noreferrer");
    return true;
  }
  return false;
}

export function formatAssetSize(bytes: number | null | undefined): string | null {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes <= 0) return null;
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

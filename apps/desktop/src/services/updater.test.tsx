import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { UpdateCheckSection } from "../components/UpdateCheckSection";
import { checkAppUpdate } from "./client";
import {
  STARTUP_UPDATE_THROTTLE_MS,
  dismissUpdateVersion,
  formatAssetSize,
  isValidExternalHttpsUrl,
  loadUpdatePreferences,
  markStartupUpdateChecked,
  openExternalReleaseUrl,
  setAutoUpdateEnabled,
  shouldRunStartupUpdateCheck,
} from "./updater";
import type { UpdateCheckResult } from "../types/api";

const originalFetch = globalThis.fetch;

function installMockLocalStorage() {
  const store = new Map<string, string>();
  const mockStorage: Storage = {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.has(key) ? store.get(key)! : null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(key);
    },
    setItem(key: string, value: string) {
      store.set(key, String(value));
    },
  };
  Object.defineProperty(globalThis, "window", {
    value: { localStorage: mockStorage, open: vi.fn() },
    configurable: true,
    writable: true,
  });
  return mockStorage;
}

afterEach(() => {
  globalThis.fetch = originalFetch;
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("Auto Update Checker service & UI", () => {
  it("leaves background checks and manual updates to the Store", () => {
    vi.stubEnv("MODE", "microsoft-store");
    installMockLocalStorage();
    setAutoUpdateEnabled(true);
    expect(shouldRunStartupUpdateCheck()).toBe(false);
    expect(renderToStaticMarkup(
      <UpdateCheckSection
        updateResult={null}
        checking={false}
        autoCheckEnabled
        dismissedVersion={null}
        onToggleAutoCheck={vi.fn()}
        onCheckNow={vi.fn()}
        onDismissVersion={vi.fn()}
      />,
    )).toBe("");
  });

  it("persists auto-check toggle, dismissed version, and 4-hour startup throttle", () => {
    installMockLocalStorage();
    expect(loadUpdatePreferences()).toEqual({ autoCheckEnabled: true, dismissedVersion: null });
    expect(shouldRunStartupUpdateCheck(1_000_000)).toBe(true);

    markStartupUpdateChecked(1_000_000);
    expect(shouldRunStartupUpdateCheck(1_000_000 + 60_000)).toBe(false);
    expect(shouldRunStartupUpdateCheck(1_000_000 + STARTUP_UPDATE_THROTTLE_MS + 1)).toBe(true);

    setAutoUpdateEnabled(false);
    expect(loadUpdatePreferences().autoCheckEnabled).toBe(false);
    expect(shouldRunStartupUpdateCheck(9_999_999_999)).toBe(false);

    dismissUpdateVersion("0.2.0");
    expect(loadUpdatePreferences().dismissedVersion).toBe("0.2.0");
    dismissUpdateVersion(null);
    expect(loadUpdatePreferences().dismissedVersion).toBeNull();
  });

  it("strictly validates external https release URLs and rejects unsafe schemes", async () => {
    installMockLocalStorage();
    expect(isValidExternalHttpsUrl("https://github.com/chenhaolove89/portrait-craft/releases")).toBe(true);
    expect(isValidExternalHttpsUrl("http://github.com/chenhaolove89/portrait-craft")).toBe(false);
    expect(isValidExternalHttpsUrl("file:///C:/Windows/calc.exe")).toBe(false);
    expect(isValidExternalHttpsUrl("javascript:alert(1)")).toBe(false);
    expect(isValidExternalHttpsUrl("https://github.com/a & calc")).toBe(false);

    expect(await openExternalReleaseUrl("file:///etc/passwd")).toBe(false);
    expect(await openExternalReleaseUrl("https://github.com/chenhaolove89/portrait-craft/releases")).toBe(true);
    expect(formatAssetSize(182 * 1024 * 1024)).toBe("182.0 MB");
  });

  it("fetches /api/system/update-check with optional force flag", async () => {
    const urls: string[] = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      urls.push(String(input));
      return new Response(
        JSON.stringify({
          current_version: "0.1.0",
          latest_version: "0.2.0",
          update_available: true,
          checked: true,
          release_name: "v0.2.0",
          release_url: "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.2.0",
          published_at: "2026-12-09T08:00:00Z",
          release_notes: "Faster WebGL2 preview",
          recommended_asset_name: "Portrait.Craft_0.2.0_x64-setup.exe",
          recommended_asset_url: "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.2.0/Portrait.Craft_0.2.0_x64-setup.exe",
          recommended_asset_size_bytes: 190_000_000,
          checked_at: "2026-12-09T08:05:00Z",
          error: null,
        } satisfies UpdateCheckResult),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }) as typeof fetch;

    const r1 = await checkAppUpdate(false);
    const r2 = await checkAppUpdate(true);
    expect(r1.update_available).toBe(true);
    expect(r2.latest_version).toBe("0.2.0");
    expect(urls[0]).toMatch(/\/api\/system\/update-check$/);
    expect(urls[1]).toContain("/api/system/update-check?force=true");
  });

  it("renders available update card, up-to-date status, and offline error cleanly", () => {
    const available: UpdateCheckResult = {
      current_version: "0.1.0",
      latest_version: "0.2.0",
      update_available: true,
      checked: true,
      release_name: "v0.2.0",
      release_url: "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.2.0",
      published_at: "2026-12-09T08:00:00Z",
      release_notes: "全新 WebGL2 60fps 实时预览",
      recommended_asset_name: "Portrait.Craft_0.2.0_x64-setup.exe",
      recommended_asset_url: "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.2.0/Portrait.Craft_0.2.0_x64-setup.exe",
      recommended_asset_size_bytes: 185 * 1024 * 1024,
      checked_at: "2026-12-09T08:05:00Z",
      error: null,
    };
    const htmlAvail = renderToStaticMarkup(
      <UpdateCheckSection
        currentVersion="0.1.0"
        updateResult={available}
        checking={false}
        autoCheckEnabled={true}
        dismissedVersion={null}
        onToggleAutoCheck={vi.fn()}
        onCheckNow={vi.fn()}
        onDismissVersion={vi.fn()}
      />,
    );
    expect(htmlAvail).toContain("发现新版本 v0.2.0");
    expect(htmlAvail).toContain("下载安装包 (185.0 MB)");
    expect(htmlAvail).toContain("忽略此版本");

    const upToDate: UpdateCheckResult = {
      ...available,
      latest_version: "0.1.0",
      update_available: false,
      recommended_asset_name: null,
      recommended_asset_url: null,
      recommended_asset_size_bytes: null,
    };
    const htmlLatest = renderToStaticMarkup(
      <UpdateCheckSection
        currentVersion="0.1.0"
        updateResult={upToDate}
        checking={false}
        autoCheckEnabled={true}
        dismissedVersion={null}
        onToggleAutoCheck={vi.fn()}
        onCheckNow={vi.fn()}
        onDismissVersion={vi.fn()}
      />,
    );
    expect(htmlLatest).toContain("当前已是最新版本（v0.1.0）");

    const offlineHtml = renderToStaticMarkup(
      <UpdateCheckSection
        currentVersion="0.1.0"
        updateResult={{ ...upToDate, checked: false, error: "无法连接更新服务器（离线）" }}
        checking={false}
        autoCheckEnabled={false}
        dismissedVersion={null}
        onToggleAutoCheck={vi.fn()}
        onCheckNow={vi.fn()}
        onDismissVersion={vi.fn()}
      />,
    );
    expect(offlineHtml).toContain("无法连接更新服务器（离线）");
  });
});

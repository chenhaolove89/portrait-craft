import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, it, vi } from "vitest";
import App from "../App";
import { HUE_BAND_LABELS } from "../types/mobile";
import { checkMobileAppUpdate } from "../services/mobileUpdater";
import { probeHomeRig } from "../services/homeRigClient";
import { normalizeUsbStatus } from "../services/sonyUsbCamera";
import { filterOfflinePresets, MOBILE_BUILTIN_PRESETS, OFFLINE_CATEGORIES, parseLightroomXmp } from "../services/xmpMobile";
import { bridgeText } from "./bridge";
import { catalogs, currentLocale, initialLanguage, initializeLanguage, languageKey, resolveLocale, setLanguage, t, validateMessages } from "./index";

afterEach(() => {
  vi.unstubAllGlobals();
  setLanguage("system");
});

it("stores the first choice and migrates only existing projects without it", () => {
  const setItem = vi.fn();
  vi.stubGlobal("localStorage", { getItem: () => null, setItem });
  initializeLanguage(true);
  expect(currentLocale()).toBe("zh-CN");
  expect(setItem).toHaveBeenCalledWith(languageKey, "zh-CN");
  expect(initialLanguage(null, false)).toBe("system");
  expect(initialLanguage("system", true)).toBe("system");
  expect(initialLanguage("ja", true)).toBe("ja");
  expect(initialLanguage("unknown", true)).toBe("en");
  expect(resolveLocale("system", "ja-JP")).toBe("ja");
  expect(resolveLocale("system", "zh-Hans")).toBe("zh-CN");
  expect(resolveLocale("system", "fr")).toBe("en");
});

it("rejects missing, extra or renamed placeholders and keys", () => {
  Object.values(catalogs).forEach(validateMessages);
  expect(() => validateMessages({ ...catalogs.ja, "photo.saved": "{file}" })).toThrow();
  expect(() => validateMessages({ ...catalogs.ja, "photo.saved": "saved" })).toThrow();
  expect(() => validateMessages({ ...catalogs.ja, "photo.saved": "{name}{size}" })).toThrow();
  const extra = { ...catalogs.ja, unknown: "?" };
  expect(() => validateMessages(extra)).toThrow();
});

const categories = () => OFFLINE_CATEGORIES.map((category) =>
  filterOfflinePresets(MOBILE_BUILTIN_PRESETS, category).map((p) => p.id),
);
const stable = categories();
const xmp = `<crs:Name><rdf:Alt><rdf:li xml:lang="de">Anfang</rdf:li>
  <rdf:li xml:lang="x-default">Original</rdf:li><rdf:li xml:lang='ja-JP'>空</rdf:li>
  <rdf:li xml:lang="zh-CN">晨光</rdf:li></rdf:Alt></crs:Name><x crs:Exposure="1"/>`;

it.each([
  ["en", "New project", "Natural Clean", "Red", "Original"],
  ["zh-CN", "创建项目", "原片净透", "红", "晨光"],
  ["ja", "新規作成", "ナチュラル", "レッド", "空"],
] as const)("renders %s offline without changing preset IDs or imported names", (lang, title, preset, red, imported) => {
  setLanguage(lang);
  const html = renderToStaticMarkup(<App />);
  expect(html).toContain(title);
  expect(html).toContain('value="system"');
  expect(MOBILE_BUILTIN_PRESETS[0].name).toBe(preset);
  expect(HUE_BAND_LABELS.red.label).toBe(red);
  expect(categories()).toEqual(stable);
  expect(stable.map((ids) => ids.length)).toEqual([20, 5, 3, 3, 3, 2, 1]);
  expect(parseLightroomXmp(xmp).name).toBe(imported);
  expect(t("photo.saved", { name: "$&{name}" })).toContain("$&{name}");
});

it("uses the selected locale for remote messages and supports old detail responses", async () => {
  setLanguage("ja");
  const request = vi.fn().mockResolvedValueOnce(Response.json({ message: "権限がありません", detail: "legacy" }, { status: 403 }))
    .mockResolvedValueOnce(Response.json({ detail: "legacy" }, { status: 403 }));
  await expect(probeHomeRig("http://example.org", "", request)).rejects.toThrow("権限がありません");
  expect(request.mock.calls[0][1].headers["Accept-Language"]).toBe("ja");
  await expect(probeHomeRig("http://example.org", "", request)).rejects.toThrow("legacy");
});

it("uses only known native notice codes, with legacy fallback and live translation", () => {
  const status = normalizeUsbStatus(JSON.stringify({
    hintMessage: "old hint", hintCode: "usbAllow", hintParams: { model: "ZV-E10", token: "secret" },
    menuSetupTip: "old menu", menuTipCode: "menuSony", lastError: "old error", errorCode: "usbBusy",
  }));
  setLanguage("ja");
  expect(status.menuSetupTip).toContain("PC リモート");
  expect(status.hintMessage).toContain("ZV-E10");
  expect(status.hintMessage).not.toContain("secret");
  expect(status.lastError).toContain("カメラ");
  expect(bridgeText("installPermission", "legacy")).toContain("設定");
  setLanguage("en");
  expect(status.menuSetupTip).toContain("PC Remote");
  expect(bridgeText("shutterOffline", "")).toContain("shutter");
  expect(bridgeText("__proto__", "legacy")).toBe("legacy");
  expect(normalizeUsbStatus('{"hintMessage":"legacy"}').hintMessage).toBe("legacy");
});

it("localizes HTTP and offline update errors without surfacing transport text", async () => {
  setLanguage("ja");
  const failed = await checkMobileAppUpdate("1.0.0", vi.fn().mockRejectedValue(new Error("raw transport error")));
  expect(failed.error).toBe(t("update.network"));
  const limited = await checkMobileAppUpdate("1.0.0", vi.fn().mockResolvedValue(new Response("", { status: 429 })));
  expect(limited.error).toBe(t("update.http", { status: 429 }));
});

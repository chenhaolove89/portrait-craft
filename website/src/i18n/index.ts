import { en } from "./en.ts";
import { zhCN } from "./zh-CN.ts";
import { ja } from "./ja.ts";

export const LANGUAGES = ["en", "zh-CN", "ja"] as const;
export type Lang = (typeof LANGUAGES)[number];
export const COPY = { en, "zh-CN": zhCN, ja } satisfies Record<Lang, typeof en>;
export const SITE_BASE = "/portrait-craft/";
export const LANGUAGE_KEY = "pc-site-language-v2";
export const LOCALES = {
  en: { label: "English", path: SITE_BASE, og: "en_US", autoplayOriginal: false },
  "zh-CN": { label: "简体中文", path: SITE_BASE + "zh-CN/", og: "zh_CN", autoplayOriginal: true },
  ja: { label: "日本語", path: SITE_BASE + "ja/", og: "ja_JP", autoplayOriginal: false },
} satisfies Record<Lang, { label: string; path: string; og: string; autoplayOriginal: boolean }>;

// The HTML entry is authoritative, including / for x-default. The old pc-site-lang
// was written on every mount and cannot distinguish a choice from a default.
export function pageLanguage(htmlLang: string): Lang {
  return LANGUAGES.find((lang) => lang === htmlLang) ?? "en";
}

export function languageHref(lang: Lang, location: Pick<Location, "search" | "hash">): string {
  return LOCALES[lang].path + location.search + location.hash;
}

export function rememberLanguage(lang: Lang) {
  try {
    window.localStorage.setItem(LANGUAGE_KEY, lang);
  } catch {
    // Language links still work when storage is disabled.
  }
}

export function format(template: string, values: Record<string, string | number>): string {
  return template.replace(/\{(\w+)\}/g, (_, key: string) => String(values[key]));
}

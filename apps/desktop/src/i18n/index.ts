import { useSyncExternalStore } from "react";
import { en } from "./en";
import { zhCN } from "./zh-CN";
import { ja } from "./ja";

export const messages = { en, "zh-CN": zhCN, ja };
export type Locale = keyof typeof messages;
export type Language = Locale | "system";
export type MessageKey = keyof typeof en;
export type Params = Record<string, string | number | boolean | null | undefined>;
type Fields<S extends string> = S extends `${string}{${infer Name}}${infer Rest}` ? Name | Fields<Rest> : never;
export type Args<K extends MessageKey> = Fields<(typeof en)[K]> extends never ? [] : [params: Record<Fields<(typeof en)[K]>, Params[string]>];

const storageKey = "portrait-craft.language.v1";
let preference: Language = "system";
let active: Locale = "en";
let review = false;
let pendingMigration = false;
const listeners = new Set<() => void>();
const subscribe = (notify: () => void) => {
  listeners.add(notify);
  return () => { listeners.delete(notify); };
};

export function resolveLanguage(languages: readonly string[]): Locale {
  for (const tag of languages) {
    const primary = tag.trim().toLowerCase().split(/[-_]/)[0];
    if (primary === "zh") return "zh-CN";
    if (primary === "ja" || primary === "en") return primary;
  }
  return "en";
}

function browserLocale() {
  if (typeof navigator === "undefined") return "en";
  return resolveLanguage([...(navigator.languages ?? []), navigator.language || ""]);
}

export function locale(): Locale { return active; }
export function useLanguage() {
  useSyncExternalStore(subscribe, () => preference + ":" + active, () => preference + ":" + active);
  return preference;
}

export function formatNumber(value: number, options?: Intl.NumberFormatOptions) {
  return new Intl.NumberFormat(active, options).format(value);
}

export function formatDate(value: string | Date, options: Intl.DateTimeFormatOptions = {
  dateStyle: "medium", timeStyle: "short",
}) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : new Intl.DateTimeFormat(active, options).format(date);
}

export function hasMessage(key: string): key is MessageKey {
  return Object.hasOwn(en, key);
}

export function formatMessage(key: MessageKey, params: Params = {}): string {
  const text = messages[active][key];
  return text.replace(/\{(\w+)\}/g, (token, name: string) =>
    Object.hasOwn(params, name) ? String(params[name] ?? "") : token);
}

export function tr<K extends MessageKey>(key: K, ...args: Args<K>): string {
  return formatMessage(key, args[0]);
}

export function photoUnit(count: number) {
  return tr(count === 1 ? "app.onePhoto" : "app.photos");
}

function apply(language: Language) {
  preference = language;
  active = language === "system" ? browserLocale() : language;
  if (typeof document !== "undefined") {
    document.documentElement.lang = active;
    document.title = review ? tr("review.title") : tr("app.title");
  }
  for (const notify of listeners) notify();
}

export function setLanguage(language: Language) {
  pendingMigration = false;
  if (!review) {
    try { localStorage.setItem(storageKey, language); } catch { /* In-memory preference still works. */ }
  }
  apply(language);
}

// A visitor's choice belongs only to this share page, even on a studio computer.
export function initializeLanguage(isReview: boolean) {
  review = isReview;
  pendingMigration = false;
  if (review) return apply("system");
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved === "en" || saved === "zh-CN" || saved === "ja" || saved === "system") return apply(saved);
    if (["workspace", "culling", "recipes", "virtual-copies"].some(
      (item) => !!localStorage.getItem(`portrait-craft.${item}.v1`),
    ) || JSON.parse(localStorage.getItem("portrait-craft.project-hub-prefs.v1") || "null")?.lastProjectId) {
      return setLanguage("zh-CN");
    }
  } catch { /* Blocked storage or damaged preferences. */ }
  pendingMigration = true;
  apply("system");
}

// Native workspaces and project lists may become available only after engine startup.
export function finishLanguageMigration(hasProjects: boolean) {
  if (pendingMigration && !review) setLanguage(hasProjects ? "zh-CN" : "system");
}

export function refreshSystemLanguage() {
  if (preference === "system" && active !== browserLocale()) apply("system");
}

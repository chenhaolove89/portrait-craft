import { useSyncExternalStore } from "react";
import { en, type MessageKey, type Messages } from "./en";
import { ja } from "./ja";
import { zhCN } from "./zhCN";

export const catalogs = { en, "zh-CN": zhCN, ja } as const;
export type Locale = keyof typeof catalogs;
export type Language = "system" | Locale;
export const languageKey = "portrait_craft_mobile_language_v1";

export function resolveLocale(choice: string, system = globalThis.navigator?.language): Locale {
  const tag = (choice === "system" ? system : choice)?.toLowerCase().split(/[-_]/)[0];
  return tag === "zh" ? "zh-CN" : tag === "ja" ? "ja" : "en";
}

export function initialLanguage(saved: string | null, hasProjects: boolean): Language {
  if (saved === null) return hasProjects ? "zh-CN" : "system";
  return saved === "system" || saved === "zh-CN" || saved === "ja" ? saved : "en";
}

function savedLanguage() {
  try {
    return globalThis.localStorage?.getItem(languageKey) ?? null;
  } catch {
    return null;
  }
}

let choice = initialLanguage(savedLanguage(), false);
let locale = resolveLocale(choice);
let chosen = false;
const listeners = new Set<() => void>();
if (typeof document !== "undefined") document.documentElement.lang = locale;

function refresh() {
  locale = resolveLocale(choice);
  if (typeof document !== "undefined") document.documentElement.lang = locale;
  listeners.forEach((notify) => notify());
}

export function setLanguage(next: Language) {
  choice = next;
  chosen = true;
  try {
    globalThis.localStorage?.setItem(languageKey, choice);
  } catch {
    // Private WebViews can still switch for this session.
  }
  refresh();
}

// Save "system" even on an empty install so creating the first project never triggers migration.
export function initializeLanguage(hasProjects: boolean) {
  if (!chosen) setLanguage(initialLanguage(savedLanguage(), hasProjects));
}

function subscribe(notify: () => void) {
  listeners.add(notify);
  if (listeners.size === 1) globalThis.addEventListener?.("languagechange", refresh);
  return () => {
    listeners.delete(notify);
    if (!listeners.size) globalThis.removeEventListener?.("languagechange", refresh);
  };
}

export const currentLocale = () => locale;
const currentChoice = () => choice;
export const useLocale = () => useSyncExternalStore(subscribe, currentLocale, currentLocale);
export const useLanguage = () => useSyncExternalStore(subscribe, currentChoice, currentChoice);

type Names<S extends string> = S extends `${string}{${infer Name}}${infer Tail}` ? Name | Names<Tail> : never;
type Arguments<K extends MessageKey> = Names<(typeof en)[K]> extends never
  ? []
  : [params: Record<Names<(typeof en)[K]>, string | number>];

const parameter = /\{(\w+)\}/g;
export function t<K extends MessageKey>(key: K, ...args: Arguments<K>): string {
  const params: Record<string, string | number> | undefined = args[0];
  const value = catalogs[locale][key];
  return params ? value.replace(parameter, (_, name) => String(params[name])) : value;
}

// Called by tests for every catalog. Reject additions as well as missing keys/parameters.
export function validateMessages(messages: Messages) {
  const names = (value: string) => [...value.matchAll(parameter)].map((m) => m[1]).sort().join(",");
  if (Object.keys(messages).sort().join() !== Object.keys(en).sort().join()) {
    throw new Error("Translation keys differ from English");
  }
  for (const key of Object.keys(en) as MessageKey[]) {
    if (!messages[key].trim() || names(messages[key]) !== names(en[key])) {
      throw new Error(`Invalid translation for ${key}`);
    }
  }
}

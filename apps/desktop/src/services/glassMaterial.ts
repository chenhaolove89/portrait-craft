import { tr } from "../i18n";
export type GlassMaterialMode = "liquid" | "frosted" | "solid";

export interface GlassMaterialOption {
  mode: GlassMaterialMode;
  label: string;
  shortLabel: string;
  description: string;
}

export const GLASS_MATERIAL_STORAGE_KEY = "portrait-craft.glass-material";

export const DEFAULT_GLASS_MATERIAL: GlassMaterialMode = "liquid";

export const GLASS_MATERIAL_OPTIONS: readonly GlassMaterialOption[] = [
  {
    mode: "liquid",
    get label() { return tr("glassMaterial.liquidGlass"); },
    get shortLabel() { return tr("glassMaterial.liquid"); },
    get description() { return tr("glassMaterial.2428PxHardwareBlurLit"); },
  },
  {
    mode: "frosted",
    get label() { return tr("glassMaterial.frostedGlass"); },
    get shortLabel() { return tr("glassMaterial.frosted"); },
    get description() { return tr("glassMaterial.1214PxBlurWithoutGrain"); },
  },
  {
    mode: "solid",
    get label() { return tr("glassMaterial.solidDarkroom"); },
    get shortLabel() { return tr("glassMaterial.solid"); },
    get description() { return tr("glassMaterial.opaqueNeutralDarkGrayWithoutBlur"); },
  },
] as const;

export function isGlassMaterialMode(value: unknown): value is GlassMaterialMode {
  return value === "liquid" || value === "frosted" || value === "solid";
}

export function loadGlassMaterial(storage?: Pick<Storage, "getItem">): GlassMaterialMode {
  const store = storage ?? (typeof window !== "undefined" ? window.localStorage : undefined);
  if (!store) return DEFAULT_GLASS_MATERIAL;
  try {
    const raw = store.getItem(GLASS_MATERIAL_STORAGE_KEY);
    return isGlassMaterialMode(raw) ? raw : DEFAULT_GLASS_MATERIAL;
  } catch {
    return DEFAULT_GLASS_MATERIAL;
  }
}

export function storeGlassMaterial(mode: GlassMaterialMode, storage?: Pick<Storage, "setItem">): void {
  const store = storage ?? (typeof window !== "undefined" ? window.localStorage : undefined);
  if (!store) return;
  try {
    store.setItem(GLASS_MATERIAL_STORAGE_KEY, mode);
  } catch {
    // Ignore storage quota or private-mode access errors.
  }
}

export function nextGlassMaterial(current: GlassMaterialMode): GlassMaterialMode {
  const order: GlassMaterialMode[] = ["liquid", "frosted", "solid"];
  const idx = order.indexOf(current);
  return order[(idx + 1) % order.length];
}

export function prefersReducedTransparency(matchMediaFn?: (query: string) => { matches: boolean }): boolean {
  const fn = matchMediaFn ?? (typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia.bind(window)
    : undefined);
  if (!fn) return false;
  try {
    return fn("(prefers-reduced-transparency: reduce)").matches;
  } catch {
    return false;
  }
}

export function resolveEffectiveGlassMaterial(
  preference: GlassMaterialMode,
  reducedTransparency = false,
): GlassMaterialMode {
  return reducedTransparency ? "solid" : preference;
}

export function getGlassMaterialOption(mode: GlassMaterialMode): GlassMaterialOption {
  return GLASS_MATERIAL_OPTIONS.find((item) => item.mode === mode) ?? GLASS_MATERIAL_OPTIONS[0];
}

export function applyGlassMaterialToDocument(
  effectiveMode: GlassMaterialMode,
  reducedTransparency = false,
): void {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.setAttribute("data-glass-material", effectiveMode);
  root.setAttribute("data-reduced-transparency", reducedTransparency ? "true" : "false");
}

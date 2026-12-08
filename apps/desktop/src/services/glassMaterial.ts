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
    label: "液态毛玻璃 (Liquid)",
    shortLabel: "液态毛玻璃",
    description: "24–28px 硬件合成磨砂、顶部受光描边与细腻微噪点，兼顾通透与防色偏。",
  },
  {
    mode: "frosted",
    label: "轻量磨砂 (Frosted)",
    shortLabel: "轻量磨砂",
    description: "12–14px 轻量化模糊，关闭噪点叠加，降低核显与节能模式负载。",
  },
  {
    mode: "solid",
    label: "纯净暗房 (Solid)",
    shortLabel: "纯净暗房",
    description: "零模糊高对比中性暗灰表面，极致 60fps 响应并严格隔离透光。",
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

import { describe, expect, it } from "vitest";
import {
  DEFAULT_GLASS_MATERIAL,
  GLASS_MATERIAL_OPTIONS,
  GLASS_MATERIAL_STORAGE_KEY,
  getGlassMaterialOption,
  isGlassMaterialMode,
  loadGlassMaterial,
  nextGlassMaterial,
  prefersReducedTransparency,
  resolveEffectiveGlassMaterial,
  storeGlassMaterial,
} from "./glassMaterial";

describe("glassMaterial preference and accessibility degradation", () => {
  it("validates supported material modes and falls back safely on corrupt values", () => {
    expect(isGlassMaterialMode("liquid")).toBe(true);
    expect(isGlassMaterialMode("frosted")).toBe(true);
    expect(isGlassMaterialMode("solid")).toBe(true);
    expect(isGlassMaterialMode("acrylic")).toBe(false);

    const store = new Map<string, string>();
    expect(loadGlassMaterial({ getItem: (k) => store.get(k) ?? null })).toBe(DEFAULT_GLASS_MATERIAL);

    store.set(GLASS_MATERIAL_STORAGE_KEY, "frosted");
    expect(loadGlassMaterial({ getItem: (k) => store.get(k) ?? null })).toBe("frosted");

    store.set(GLASS_MATERIAL_STORAGE_KEY, "invalid-mode");
    expect(loadGlassMaterial({ getItem: (k) => store.get(k) ?? null })).toBe(DEFAULT_GLASS_MATERIAL);
  });

  it("persists and cycles through Liquid -> Frosted -> Solid -> Liquid", () => {
    const store = new Map<string, string>();
    storeGlassMaterial("solid", {
      setItem: (k, v) => store.set(k, v),
    });
    expect(store.get(GLASS_MATERIAL_STORAGE_KEY)).toBe("solid");
    expect(loadGlassMaterial({ getItem: (k) => store.get(k) ?? null })).toBe("solid");

    expect(nextGlassMaterial("liquid")).toBe("frosted");
    expect(nextGlassMaterial("frosted")).toBe("solid");
    expect(nextGlassMaterial("solid")).toBe("liquid");
    expect(GLASS_MATERIAL_OPTIONS.map((item) => item.mode)).toEqual(["liquid", "frosted", "solid"]);
    expect(getGlassMaterialOption("solid").shortLabel).toBe("纯净暗房");
  });

  it("forces zero-blur solid darkroom mode when prefers-reduced-transparency is enabled", () => {
    expect(prefersReducedTransparency(() => ({ matches: true }))).toBe(true);
    expect(prefersReducedTransparency(() => ({ matches: false }))).toBe(false);

    expect(resolveEffectiveGlassMaterial("liquid", true)).toBe("solid");
    expect(resolveEffectiveGlassMaterial("frosted", true)).toBe("solid");
    expect(resolveEffectiveGlassMaterial("liquid", false)).toBe("liquid");
    expect(resolveEffectiveGlassMaterial("frosted", false)).toBe("frosted");
  });

  it("handles storage access exceptions without throwing", () => {
    const throwingStorage = {
      getItem: () => {
        throw new Error("SecurityError");
      },
      setItem: () => {
        throw new Error("QuotaExceededError");
      },
    };
    expect(loadGlassMaterial(throwingStorage)).toBe(DEFAULT_GLASS_MATERIAL);
    expect(() => storeGlassMaterial("frosted", throwingStorage)).not.toThrow();
  });
});

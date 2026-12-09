import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  createRecipeBundle,
  createSavedRecipe,
  encodePresetShareCode,
  isNetworkOrDevicePath,
  loadRecipes,
  normalizeRecipe,
  parsePresetShareCode,
  parseRecipeBundle,
  storeRecipes,
  uniquePresetName,
} from "./recipes";
import { makeRecipe } from "./testFixtures";

const values = new Map<string, string>();
vi.stubGlobal("localStorage", {
  get length() { return values.size; },
  clear: () => values.clear(),
  getItem: (key: string) => values.get(key) ?? null,
  key: (index: number) => [...values.keys()][index] ?? null,
  removeItem: (key: string) => values.delete(key),
  setItem: (key: string, value: string) => values.set(key, value),
});

beforeEach(() => values.clear());

describe("preset library persistence and interchange", () => {
  it("migrates legacy entries and preserves valid metadata without sharing recipe objects", () => {
    values.set("portrait-craft.recipes.v1", JSON.stringify([
      { name: "Legacy wedding", recipe: makeRecipe(0.3) },
      { name: "Broken", recipe: { preset: "test" } },
    ]));
    const [legacy] = loadRecipes();
    expect(legacy.id).toBeTruthy();
    expect(legacy.category).toBe("Uncategorized");
    expect(legacy.favorite).toBe(false);
    expect(legacy.recipe.adjustments.color.exposure).toBe(0.3);
    expect(loadRecipes()).toHaveLength(1);

    const item = createSavedRecipe("Studio", makeRecipe(), {
      category: "Wedding", favorite: true,
      thumbnail: "data:image/jpeg;base64,AAAA",
    });
    storeRecipes([item]);
    const restored = loadRecipes()[0];
    expect(restored).toEqual(item);
    expect(restored.recipe).not.toBe(item.recipe);
    restored.recipe.adjustments.color.exposure = 2;
    expect(loadRecipes()[0].recipe.adjustments.color.exposure).toBe(0);
  });

  it("round-trips a multi-preset bundle and omits local masks by default", () => {
    const first = createSavedRecipe("Bride", makeRecipe(), { category: "Wedding", favorite: true });
    first.recipe.adjustments.local_adjustments = [{
      id: "local", name: "Face", visible: true, opacity: 1,
      adjustments: { exposure: 0.4, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0 },
      strokes: [{ mode: "paint", size: 0.1, feather: 0.5, flow: 0.8, points: [[0.2, 0.3]] }],
    }];
    const second = createSavedRecipe("Groom", makeRecipe(0.5), { category: "Wedding" });
    const shared = parseRecipeBundle(createRecipeBundle([first, second]));
    expect(shared.map((entry) => entry.name)).toEqual(["Bride", "Groom"]);
    expect(shared[0]).toMatchObject({ category: "Wedding", favorite: true });
    expect(shared[0].recipe).toMatchObject({ adjustments: { local_adjustments: [] } });
    const withMasks = parseRecipeBundle(createRecipeBundle([first], true));
    expect(withMasks[0].recipe).toMatchObject({ adjustments: { local_adjustments: first.recipe.adjustments.local_adjustments } });
  });

  it("accepts legacy single recipes and resolves duplicate names case-insensitively", () => {
    const legacy = parseRecipeBundle(JSON.stringify({ version: 1, name: "Shared", ...makeRecipe(0.7) }));
    expect(legacy).toHaveLength(1);
    expect(legacy[0].category).toBe("Imported");
    expect(legacy[0].recipe).toMatchObject({ preset: "test" });
    const recipes = [createSavedRecipe("Shared", makeRecipe()), createSavedRecipe("shared (2)", makeRecipe())];
    expect(uniquePresetName("SHARED", recipes)).toBe("SHARED (3)");
    expect(uniquePresetName("Natural", recipes)).toBe("Natural");
  });

  it("rejects unsupported formats, invalid bundles, and unsafe thumbnail data", () => {
    expect(() => parseRecipeBundle("{}")).toThrow(/version 1/);
    expect(() => parseRecipeBundle(JSON.stringify({ kind: "portrait-craft.preset-library", version: 2, presets: [] }))).toThrow(/version 1/);
    expect(() => parseRecipeBundle(JSON.stringify({ kind: "portrait-craft.preset-library", version: 1, presets: [] }))).toThrow(/between 1 and 64/);
    const bundle = JSON.parse(createRecipeBundle([createSavedRecipe("Safe", makeRecipe())])) as {
      presets: Array<{ thumbnail: string }>;
    };
    bundle.presets[0].thumbnail = "data:image/svg+xml,<svg onload=alert(1)>";
    expect(parseRecipeBundle(JSON.stringify(bundle))[0].thumbnail).toBeUndefined();
    values.set("portrait-craft.recipes.v1", "not-json");
    expect(loadRecipes()).toEqual([]);
  });

  it("rejects network, UNC, and device color-match paths on import and strips them cleanly", () => {
    for (const unsafe of [
      "\\\\attacker\\share\\ref.jpg",
      "//attacker/share/ref.jpg",
      "\\\\?\\UNC\\attacker\\share\\ref.jpg",
      "\\\\.\\PhysicalDrive0",
      "\\??\\UNC\\attacker\\share\\ref.jpg",
      "smb://attacker/share/ref.jpg",
      "file://attacker/share/ref.jpg",
    ]) {
      expect(isNetworkOrDevicePath(unsafe)).toBe(true);
      const crafted = {
        version: 1,
        name: "Untrusted",
        ...makeRecipe(),
        color_match: {
          reference_path: unsafe,
          strength: 0.8,
          histogram_match: true,
          protect_skin: true,
          region_match: false,
          method: "reinhard",
        },
      };
      expect(() => parseRecipeBundle(JSON.stringify(crafted))).toThrow(/network or device path/i);
      const normalized = normalizeRecipe(crafted as ReturnType<typeof makeRecipe>);
      expect(normalized.color_match).toBeNull();
    }

    expect(isNetworkOrDevicePath("D:\\Refs\\studio.jpg")).toBe(false);
    expect(isNetworkOrDevicePath("/Users/alice/refs/studio.png")).toBe(false);
  });

  it("round-trips PC1 share codes and website share URLs with UTF-8 names", () => {
    const recipe = makeRecipe(0.52);
    recipe.strength_overrides.skin_smoothing = 0.52;
    const code = encodePresetShareCode({
      name: "法式柔光棚拍",
      category: "商业精修",
      description: "保留自然毛孔与柔光肤质",
      recipe,
    });
    expect(code.startsWith("PC1-")).toBe(true);

    const direct = parsePresetShareCode(code);
    expect(direct.name).toBe("法式柔光棚拍");
    expect(direct.category).toBe("商业精修");
    expect((direct.recipe as { preset: string }).preset).toBe(recipe.preset);
    expect((direct.recipe as { strength_overrides: { skin_smoothing: number } }).strength_overrides.skin_smoothing).toBe(0.52);

    const fromUrl = parsePresetShareCode(
      `https://chenhaolove89.github.io/portrait-craft/?preset=${encodeURIComponent(code)}#presets`,
    );
    expect(fromUrl.name).toBe("法式柔光棚拍");
    expect((fromUrl.recipe as { strength_overrides: { skin_smoothing: number } }).strength_overrides.skin_smoothing).toBe(0.52);

    expect(() => parsePresetShareCode("")).toThrow(/分享码/);
    expect(() => parsePresetShareCode("NOT-A-CODE")).toThrow(/PC1-/);
    expect(() => parsePresetShareCode("PC1-invalid_base64_payload")).toThrow(/解码/);
  });
});

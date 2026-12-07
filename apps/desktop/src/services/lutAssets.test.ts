import { describe, expect, it } from "vitest";
import type { LutAsset } from "../types/api";
import { normalizeRecipe } from "./recipes";
import { readCubeFile, resolveLutSelection } from "./lutAssets";
import { makeRecipe } from "./testFixtures";

const asset: LutAsset = {
  id: "a".repeat(64),
  name: "Warm wedding",
  size: 33,
  title: null,
  domain_min: [0, 0, 0],
  domain_max: [1, 1, 1],
  created_at: "2026-12-06T00:00:00Z",
};

describe("LUT assets and recipe migration", () => {
  it("restores an installed selection and reports missing content without changing the recipe", () => {
    const recipe = normalizeRecipe({
      ...makeRecipe(),
      adjustments: {
        ...makeRecipe().adjustments,
        lut: { asset_id: asset.id, strength: 0.45 },
      },
    });
    expect(recipe.adjustments.lut).toEqual({ asset_id: asset.id, strength: 0.45 });
    expect(resolveLutSelection([asset], recipe.adjustments.lut)).toEqual({ asset, missing: false });

    const missing = resolveLutSelection([], { asset_id: "b".repeat(64), strength: 1 });
    expect(missing).toEqual({ asset: null, missing: true });
    expect(resolveLutSelection([], null)).toEqual({ asset: null, missing: false });
  });

  it("reads only bounded .cube text and never places a source path in the recipe", async () => {
    await expect(readCubeFile({ name: "notes.txt", size: 5, text: async () => "hello" }))
      .rejects.toThrow(".cube");
    await expect(readCubeFile({ name: "huge.cube", size: 8_000_001, text: async () => "" }))
      .rejects.toThrow("8 MB");
    await expect(readCubeFile({ name: "empty.cube", size: 0, text: async () => "" }))
      .rejects.toThrow("UTF-8");
    await expect(readCubeFile({ name: "婚礼.cube", size: 4, text: async () => "婚礼婚礼" }))
      .resolves.toEqual({ content: "婚礼婚礼", name: "婚礼" });
  });
});

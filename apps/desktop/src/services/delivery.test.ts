import { describe, expect, it } from "vitest";
import { updateCulling } from "./culling";
import { buildDeliveryPlan, selectDeliveryImages } from "./delivery";
import { makeRecipe } from "./testFixtures";
import { createHistory, appendHistory } from "./useEditHistory";

const images = [
  { path: "D:\\Shoot\\one.jpg", filename: "one.jpg", is_raw: false },
  { path: "D:\\Shoot\\two.jpg", filename: "two.jpg", is_raw: false },
  { path: "D:\\Shoot\\three.jpg", filename: "three.jpg", is_raw: false },
];

describe("selection delivery", () => {
  it("selects kept or rated images and always excludes rejects", () => {
    let state = updateCulling({}, images[0].path, { rating: 4, flag: "keep" });
    state = updateCulling(state, images[1].path, { rating: 5, flag: "reject" });
    state = updateCulling(state, images[2].path, { rating: 3 });
    expect(selectDeliveryImages(images, state, "keep")).toEqual([images[0]]);
    expect(selectDeliveryImages(images, state, "fourPlus")).toEqual([images[0]]);
    expect(selectDeliveryImages(images, state, "five")).toEqual([]);
    expect(selectDeliveryImages(images, state, "all")).toEqual([images[0], images[2]]);
  });

  it("uses each photo's current history snapshot and isolates default masks", () => {
    const fallback = makeRecipe(0.5);
    fallback.adjustments.local_adjustments = [{
      id: "other-image", name: "Other", visible: true, opacity: 1,
      adjustments: { exposure: 0, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0 },
      strokes: [{ mode: "paint", size: 0.1, feather: 0.5, flow: 0.7, points: [[0.5, 0.5]] }],
    }];
    const own = makeRecipe(0.25);
    own.adjustments.local_adjustments = structuredClone(fallback.adjustments.local_adjustments);
    fallback.adjustments.repairs = [{ kind: "heal", size: 0.02, feather: 0.4, flow: 1, points: [[0.3, 0.5]] }];
    fallback.adjustments.mask_corrections.skin = fallback.adjustments.local_adjustments[0].strokes;
    own.adjustments.repairs = structuredClone(fallback.adjustments.repairs);
    const state = updateCulling({}, images[0].path, { rating: 4, flag: "keep" });
    const history = appendHistory(createHistory(fallback), own, "Individual exposure");
    const plan = buildDeliveryPlan(images, state, { [images[0].path]: history }, fallback, "all");
    expect(plan.items).toHaveLength(3);
    expect(plan.savedRecipes).toBe(1);
    expect(plan.defaultRecipes).toBe(2);
    expect(plan.items[0].recipe.adjustments.color.exposure).toBe(0.25);
    expect(plan.items[0].recipe.adjustments.local_adjustments).toHaveLength(1);
    expect(plan.items[0].recipe.adjustments.repairs).toHaveLength(1);
    expect(plan.items[0].rating).toBe(4);
    expect(plan.items[1].recipe.adjustments.color.exposure).toBe(0.5);
    expect(plan.items[1].recipe.adjustments.local_adjustments).toHaveLength(0);
    expect(plan.items[1].recipe.adjustments.repairs).toHaveLength(0);
    expect(plan.items[1].recipe.adjustments.mask_corrections.skin).toHaveLength(0);
    plan.items[1].recipe.adjustments.color.exposure = -1;
    expect(fallback.adjustments.color.exposure).toBe(0.5);
  });
});

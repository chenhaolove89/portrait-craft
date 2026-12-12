import { describe, expect, it } from "vitest";
import { updateCulling } from "./culling";
import {
  buildBatchItemsFromImages,
  buildBatchPayload,
  buildDeliveryPlan,
  chunkDeliveryItems,
  findDuplicateOutputStem,
  MAX_DELIVERY_ITEMS,
  resolveChunkedDeliverySessionContext,
  selectDeliveryImages,
} from "./delivery";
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

  it("preserves explicit multi-folder image paths for file-list batch export", () => {
    const imported = [
      { path: "D:\\ShootA\\one.jpg", filename: "one.jpg", is_raw: false },
      { path: "E:\\ShootB\\two.cr3", filename: "two.cr3", is_raw: true },
    ];
    const culling = updateCulling({}, imported[0].path, { rating: 5, flag: "keep" });
    const shared = makeRecipe(0.35);
    shared.adjustments.repairs = [{ kind: "heal", size: 0.02, feather: 0.4, flow: 1, points: [[0.4, 0.4]] }];
    shared.adjustments.mask_corrections.skin = [
      { mode: "paint", size: 0.08, feather: 0.5, flow: 0.8, points: [[0.5, 0.5]] },
    ];

    const items = buildBatchItemsFromImages(imported, culling, shared);
    expect(items.map((item) => item.input_path)).toEqual(["D:\\ShootA\\one.jpg", "E:\\ShootB\\two.cr3"]);
    expect(items[0].rating).toBe(5);
    expect(items[0].flag).toBe("keep");
    expect(items[0].recipe.adjustments.color.exposure).toBe(0.35);
    expect(items[0].recipe.adjustments.repairs).toEqual([]);
    expect(items[0].recipe.adjustments.mask_corrections.skin).toEqual([]);
    expect(shared.adjustments.repairs).toHaveLength(1);
  });

  it("submits explicit-scope batches beyond 500 items via input_paths and chunks large deliveries", () => {
    const largeImport = Array.from({ length: 520 }, (_, i) => ({
      path: `D:\\Shoot\\IMG_${String(i).padStart(4, "0")}.jpg`,
      filename: `IMG_${String(i).padStart(4, "0")}.jpg`,
      is_raw: false,
    }));
    const shared = makeRecipe(0.2);
    shared.adjustments.repairs = [{ kind: "heal", size: 0.02, feather: 0.4, flow: 1, points: [[0.5, 0.5]] }];

    const batchPayload = buildBatchPayload({
      importScope: "paths",
      inputDir: "D:\\Shoot",
      images: largeImport,
      outputDir: "D:\\Exports",
      recipe: shared,
      computeMode: "local",
      recursive: true,
    });
    expect(batchPayload.input_paths).toHaveLength(520);
    expect(batchPayload.recursive).toBe(false);
    expect(batchPayload.adjustments.repairs).toEqual([]);

    const folderPayload = buildBatchPayload({
      importScope: "folder",
      inputDir: "D:\\Shoot",
      images: largeImport,
      outputDir: "D:\\Exports",
      recipe: shared,
      computeMode: "local",
      recursive: true,
    });
    expect(folderPayload.input_paths).toBeUndefined();
    expect(folderPayload.recursive).toBe(true);

    const deliveryItems = buildBatchItemsFromImages(largeImport, {}, shared);
    const chunks = chunkDeliveryItems(deliveryItems);
    expect(chunks).toHaveLength(2);
    expect(chunks[0]).toHaveLength(MAX_DELIVERY_ITEMS);
    expect(chunks[1]).toHaveLength(20);
  });

  it("detects output-stem collisions across chunks before submitting split deliveries", () => {
    const multiChunk = Array.from({ length: 505 }, (_, i) => ({
      input_path: `D:\\ShootA\\img_${String(i).padStart(4, "0")}.jpg`,
    }));
    expect(findDuplicateOutputStem(multiChunk)).toBeNull();

    // Colliding stem in a later chunk (case-insensitive, cross-directory, different extension)
    multiChunk[504] = { input_path: "/Volumes/ShootB/IMG_0003.CR3" };
    expect(findDuplicateOutputStem(multiChunk)).toBe("IMG_0003");
  });

  it("forwards session_tone_consistency flag when enabled in batch payload", () => {
    const payload = buildBatchPayload({
      importScope: "folder",
      inputDir: "D:\\Shoot",
      images,
      outputDir: "D:\\Exports",
      recipe: makeRecipe(),
      computeMode: "local",
      recursive: false,
      sessionToneConsistency: true,
    });
    expect(payload.session_tone_consistency).toBe(true);
  });

  it("includes full sessionSourcePaths across >500 chunked deliveries when only sessionExposureWbSync is enabled", () => {
    const largeImport = Array.from({ length: 501 }, (_, i) => ({
      path: `D:\\Shoot\\IMG_${String(i).padStart(4, "0")}.jpg`,
      filename: `IMG_${String(i).padStart(4, "0")}.jpg`,
      is_raw: false,
    }));
    const deliveryItems = buildBatchItemsFromImages(largeImport, {}, makeRecipe());
    const chunks = chunkDeliveryItems(deliveryItems);
    expect(chunks).toHaveLength(2);

    const ctx = resolveChunkedDeliverySessionContext({
      items: deliveryItems,
      batchCount: chunks.length,
      sessionToneConsistency: false,
      sessionExposureWbSync: true,
      presets: [],
    });
    expect(ctx.sessionSourcePaths).toHaveLength(501);
    expect(ctx.sessionSourcePaths?.[500]).toBe("D:\\Shoot\\IMG_0500.jpg");
    expect(ctx.sessionWhiteningStrength).toBeUndefined();

    const singleChunkCtx = resolveChunkedDeliverySessionContext({
      items: deliveryItems.slice(0, 10),
      batchCount: 1,
      sessionToneConsistency: false,
      sessionExposureWbSync: true,
      presets: [],
    });
    expect(singleChunkCtx.sessionSourcePaths).toBeUndefined();
  });

  it("propagates current export panel format, bit depth, color space, and quality to per-photo saved recipes", () => {
    const savedOwn = makeRecipe(0.3);
    savedOwn.export_format = "jpg";
    savedOwn.export_bit_depth = 8;
    savedOwn.export_quality = 80;
    const panelSettings = makeRecipe(0.0);
    panelSettings.export_format = "tiff";
    panelSettings.export_bit_depth = 16;
    panelSettings.export_color_space = "display_p3";
    panelSettings.export_max_edge = null;
    panelSettings.preserve_exif = true;

    const culling = updateCulling({}, images[0].path, { flag: "keep" });
    const history = appendHistory(createHistory(makeRecipe()), savedOwn, "精修");
    const plan = buildDeliveryPlan(images, culling, { [images[0].path]: history }, panelSettings, "keep");
    expect(plan.items).toHaveLength(1);
    expect(plan.items[0].recipe.adjustments.color.exposure).toBe(0.3);
    expect(plan.items[0].recipe.export_format).toBe("tiff");
    expect(plan.items[0].recipe.export_bit_depth).toBe(16);
    expect(plan.items[0].recipe.export_color_space).toBe("display_p3");
    expect(plan.items[0].recipe.export_max_edge).toBeNull();
  });
});

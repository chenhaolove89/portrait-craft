import { describe, expect, it, vi } from "vitest";
import { sampleLocalColor } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { fromPreset } from "./recipes";
import {
  appendStrokePoint,
  createLocalLayer,
  defaultRangeMask,
  normalizeInteractiveBox,
  normalizeLocalLayers,
  resolveBrushCanvasActive,
  resolveLocalBrushToolActive,
  updateLocalLayer,
} from "./local";
import type { SourcePoint } from "../types/api";

describe("color range eyedropper", () => {
  it("sends the framed point, exact layer and current recipe without rounding the returned color", async () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const layer = createLocalLayer("range", 0, "brush");
    layer.range_mask = { ...defaultRangeMask(), mode: "color", tolerance: 12 };
    recipe.adjustments.local_adjustments = [layer];
    const color = [0.0027136, 0.3333457, 1];
    const request = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(Response.json({ target_rgb: color }));
    const controller = new AbortController();
    try {
      const point: SourcePoint = [0.390625, 0.99999];
      const picked = await sampleLocalColor("range.png", recipe, layer.id, point, true, controller.signal);
      expect(picked).toEqual(color);
      expect(request).toHaveBeenCalledOnce();
      const [url, init] = request.mock.calls[0];
      expect(String(url)).toMatch(/\/edit\/sample-local-color$/);
      expect(init?.signal).toBe(controller.signal);
      expect(JSON.parse(String(init?.body))).toMatchObject({
        input_path: "range.png", point, local_mask_layer_id: layer.id, full_resolution_roi: true, adjustments: { local_adjustments: [layer] },
      });
      expect(layer.range_mask.target_rgb).toEqual([0.5, 0.5, 0.5]);
    } finally {
      request.mockRestore();
    }
  });

  it("never commits an invalid response or starts a cancelled request", async () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const request = vi.spyOn(globalThis, "fetch");
    try {
      const controller = new AbortController();
      controller.abort();
      await expect(sampleLocalColor("a.png", recipe, "a", [0, 1], false, controller.signal)).rejects.toMatchObject({ name: "AbortError" });
      expect(request).not.toHaveBeenCalled();
      for (const value of [null, [0.2, 0.8], [0, -0.1, 0], [1.2, 0, 1], [0.01, "0.2", 0.3]]) {
        request.mockResolvedValueOnce(Response.json({ target_rgb: value }));
        await expect(sampleLocalColor("a.png", recipe, "a", [0, 1])).rejects.toThrow("取色结果无效");
      }
    } finally {
      request.mockRestore();
    }
  });
});

describe("local adjustment recipes", () => {
  it("preserves fine positive and negative prompts and normalizes small reversed boxes", () => {
    const layer = createLocalLayer("fine", 0, "interactive_ai");
    const points = [[0.49996, 0.5], [0.50004, 0.5]];
    const interactive_prompt = { points, labels: [1, 0], box: [0.21, 0.209, 0.2, 0.2] };
    const [restored] = normalizeLocalLayers([{ ...layer, interactive_prompt }]);
    expect(restored.interactive_prompt).toEqual({ points, labels: [1, 0], box: [0.2, 0.2, 0.21, 0.209] });
    expect(normalizeInteractiveBox([0, 0, 0.005, 0.005])).toEqual([0, 0, 0.005, 0.005]);
    expect(normalizeInteractiveBox([0.1, 0.1, 0.105, 0.105])).toEqual([0.1, 0.1, 0.105, 0.105]);
    expect(normalizeInteractiveBox([0.1, 0.1, 0.104999, 0.105])).toBeNull();
  });

  it("does not turn corrupt or undersized prompts into large selections", () => {
    for (const box of [[0, 0, 0.004, 1], [0, 0, 1, 0.004], [0, 0, 1, NaN], [-0.5, 0, 1, 1], [0, 0, 1, null]]) {
      expect(normalizeInteractiveBox(box)).toBeNull();
    }
  });

  it("updates only the selected layer without mutating its siblings", () => {
    const first = createLocalLayer("first", 0);
    const second = createLocalLayer("second", 1);
    const changed = updateLocalLayer([first, second], "second", (layer) => ({
      ...layer, adjustments: { ...layer.adjustments, temperature: 0.4 },
    }));
    expect(changed[0]).toBe(first);
    expect(changed[1].adjustments.temperature).toBe(0.4);
    expect(second.adjustments.temperature).toBe(0);
  });

  it("normalizes legacy local data and rejects malformed or duplicate layers", () => {
    const valid = createLocalLayer("valid", 0);
    valid.strokes = [{ mode: "paint", size: 0.1, feather: 0.5, flow: 0.7, points: [[0.2, 0.3]] }];
    const restored = normalizeLocalLayers([
      { ...valid, adjustments: { exposure: 0.75 } },
      { ...valid, id: "duplicate" },
      { ...valid, id: "duplicate" },
      { ...valid, id: "bad-points", strokes: [{ points: [[2, 0.5]] }] },
      null,
    ]);
    expect(restored).toHaveLength(3);
    expect(restored[0].adjustments.exposure).toBe(0.75);
    expect(restored[0].adjustments.tint).toBe(0);
    expect(restored[1].strokes).toEqual(valid.strokes);
    expect(restored[2].strokes).toEqual([]);
    expect(normalizeLocalLayers(undefined)).toEqual([]);
  });

  it("samples pointer input and bounds long-stroke persistence without losing its ends", () => {
    let points: SourcePoint[] = [[0, 0]];
    expect(appendStrokePoint(points, [0.0001, 0])).toBe(points);
    for (let index = 1; index <= 1100; index += 1) {
      points = appendStrokePoint(points, [index / 1100, 0.5]);
    }
    expect(points.length).toBeLessThan(1024);
    expect(points[0]).toEqual([0, 0]);
    expect(appendStrokePoint(points, [1, 0.5], true).at(-1)).toEqual([1, 0.5]);

    points = Array.from({ length: 1024 }, (_, index) => [index / 1023, 0.5] as SourcePoint);
    const compacted = appendStrokePoint(points, [1, 0.5]);
    expect(compacted.length).toBeLessThan(1024);
    expect(compacted.at(-1)).toEqual([1, 0.5]);
  });

  it("auto-enables painting only on tab/layer transitions and preserves explicit deactivation", () => {
    const idleBrush = { inBrushTab: true, layerId: "L1", repairTool: null };
    expect(resolveLocalBrushToolActive(
      { inBrushTab: false, layerId: "L1", repairTool: null },
      idleBrush,
      false,
    )).toBe(true);

    // User clicks "绘制中" toggle to stop painting (toolActive -> false) while staying on the same tab/layer
    expect(resolveLocalBrushToolActive(idleBrush, idleBrush, false)).toBeUndefined();

    // Switching layers activates painting for the newly chosen layer
    expect(resolveLocalBrushToolActive(
      idleBrush,
      { inBrushTab: true, layerId: "L2", repairTool: null },
      false,
    )).toBe(true);

    // Leaving the brush tab turns active painting off
    expect(resolveLocalBrushToolActive(
      idleBrush,
      { inBrushTab: false, layerId: "L1", repairTool: null },
      true,
    )).toBe(false);

    // Exiting a manual repair tool while a local layer is selected restores painting
    expect(resolveLocalBrushToolActive(
      { inBrushTab: true, layerId: "L1", repairTool: "heal" },
      idleBrush,
      false,
    )).toBe(true);
  });

  it("suspends painting and clone source picking while Space pan or drag pan is active", () => {
    const base = {
      panKeyActive: false,
      isPanning: false,
      repairActive: true,
      canRepair: true,
      localActive: false,
      localLayerVisible: true,
      localStrokeCount: 0,
    };
    expect(resolveBrushCanvasActive(base)).toBe(true);
    expect(resolveBrushCanvasActive({ ...base, panKeyActive: true })).toBe(false);
    expect(resolveBrushCanvasActive({ ...base, isPanning: true })).toBe(false);
    expect(resolveBrushCanvasActive({ ...base, repairActive: false, localActive: true })).toBe(true);
    expect(resolveBrushCanvasActive({ ...base, repairActive: false, localActive: true, panKeyActive: true })).toBe(false);
    expect(resolveBrushCanvasActive({ ...base, repairActive: false, localActive: true, localMaskType: "linear_gradient" })).toBe(false);
  });

  it("creates and normalizes linear_gradient, radial_gradient, and invert local layers", () => {
    const linear = createLocalLayer("lin-1", 0, "linear_gradient");
    const radial = createLocalLayer("rad-1", 1, "radial_gradient");
    expect(linear.mask_type).toBe("linear_gradient");
    expect(linear.linear_gradient?.start).toEqual([0.5, 0.15]);
    expect(radial.mask_type).toBe("radial_gradient");
    expect(radial.radial_gradient?.radii).toEqual([0.28, 0.35]);

    const normalized = normalizeLocalLayers([
      { ...linear, invert: true, linear_gradient: { start: [0.2, 0.1], end: [0.8, 0.9] } },
      { ...radial, invert: true, radial_gradient: { center: [0.4, 0.6], radii: [0.25, 0.4], angle: 45, feather: 0.7 } },
      { id: "legacy-id", adjustments: { exposure: 0.2 }, strokes: [] },
    ]);
    expect(normalized).toHaveLength(3);
    expect(normalized[0].invert).toBe(true);
    expect(normalized[0].linear_gradient?.end).toEqual([0.8, 0.9]);
    expect(normalized[1].radial_gradient?.angle).toBe(45);
    expect(normalized[2].mask_type).toBe("brush");
    expect(normalized[2].invert).toBe(false);
  });
});

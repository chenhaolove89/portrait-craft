import { afterEach, describe, expect, it, vi } from "vitest";
import {
  clampPan,
  computeFitScale,
  computeVisibleCropRect,
  isCropContainedInRoi,
  isPreviewMaskPending,
  mergeRoiPreviewMetadata,
  resolveEffectiveScale,
  scheduleRoiRequest,
} from "./viewport";
import type { EditPreview } from "../types/api";

describe("native preview request lifetime", () => {
  afterEach(() => { vi.useRealTimers(); });

  it("does not start a request if the viewport leaves high zoom during debounce", () => {
    vi.useFakeTimers();
    const start = vi.fn();
    const leave = scheduleRoiRequest(start);
    vi.advanceTimersByTime(109);
    leave();
    vi.runAllTimers();
    expect(start).not.toHaveBeenCalled();
  });

  it("cancels a queued request on exit and permits the same crop on re-entry", () => {
    vi.useFakeTimers();
    const cancelFirst = vi.fn();
    const cancelSecond = vi.fn();
    const start = vi.fn().mockReturnValueOnce(cancelFirst).mockReturnValueOnce(cancelSecond);
    const leave = scheduleRoiRequest(start);
    vi.advanceTimersByTime(110);
    expect(start).toHaveBeenCalledTimes(1);
    leave();
    expect(cancelFirst).toHaveBeenCalledTimes(1);
    const leaveAgain = scheduleRoiRequest(start);
    vi.advanceTimersByTime(110);
    expect(start).toHaveBeenCalledTimes(2);
    expect(cancelSecond).not.toHaveBeenCalled();
    leaveAgain();
    expect(cancelSecond).toHaveBeenCalledTimes(1);
  });
});

describe("viewport zoom and ROI math", () => {
  it("computes fit and discrete zoom scales without upscaling smaller photos in fit", () => {
    expect(computeFitScale([4000, 3000], { width: 1032, height: 782 })).toBeCloseTo(0.25, 3);
    expect(computeFitScale([600, 400], { width: 1000, height: 800 })).toBe(1);
    expect(resolveEffectiveScale("100", 0.5, [4000, 3000], { width: 1000, height: 800 })).toBe(1);
    expect(resolveEffectiveScale("200", 0.5, [4000, 3000], { width: 1000, height: 800 })).toBe(2);
    expect(resolveEffectiveScale("custom", 10, [4000, 3000], { width: 1000, height: 800 })).toBe(4);
  });

  it("clamps pan offsets and resolves visible ROI crop rectangles with panning", () => {
    const clamped = clampPan(5000, -5000, [4000, 3000], 1, { width: 1000, height: 800 });
    expect(clamped.panX).toBe(1580);
    expect(clamped.panY).toBe(-1180);

    const centerCrop = computeVisibleCropRect([4000, 3000], { width: 1000, height: 800 }, 1, 0, 0);
    expect(centerCrop.x).toBeCloseTo(1500 / 4000, 4);
    expect(centerCrop.y).toBeCloseTo(1100 / 3000, 4);
    expect(centerCrop.width).toBeCloseTo(1000 / 4000, 4);
    expect(centerCrop.height).toBeCloseTo(800 / 3000, 4);

    const pannedCrop = computeVisibleCropRect([4000, 3000], { width: 1000, height: 800 }, 1, 400, 200);
    expect(pannedCrop.x).toBeLessThan(centerCrop.x);
    expect(pannedCrop.y).toBeLessThan(centerCrop.y);
  });

  it("checks whether the current viewport falls inside an already rendered ROI buffer", () => {
    const crop = { x: 0.3, y: 0.25, width: 0.2, height: 0.25 };
    expect(isCropContainedInRoi(crop, [4000, 3000], [1000, 600, 1400, 1100])).toBe(true);
    expect(isCropContainedInRoi(crop, [4000, 3000], [1400, 600, 1400, 1100])).toBe(false);
    expect(isCropContainedInRoi(crop, [4000, 3000], null)).toBe(false);
  });

  it("preserves fit-preview mask metadata across ROI updates and keeps mask readiness accurate", () => {
    const baseFit: EditPreview = {
      before: "before-fit",
      after: "after-fit",
      histogram: [],
      faces: 1,
      face_regions: [],
      bodies: 0,
      body_face_indices: [],
      source_size: [4000, 3000],
      framed_size: [4000, 3000],
      roi_box: null,
      full_resolution_roi: false,
      clothing_coverage: null,
      clothing_mask: "mask-cloth",
      portrait_mask: "mask-skin",
      portrait_mask_target: "skin",
      local_mask: "mask-local-b64",
      local_mask_layer_id: "layer-1",
      semantic_mask: "mask-semantic-b64",
      semantic_mask_key: "sem-key-1",
      active_lut_3d_b64: "lut-3d-b64",
      active_lut_asset_id: "lut-asset-1",
      active_color_match_lut_b64: "cm-lut-b64",
      active_color_match_key: "cm-key-1",
    };
    const rawRoi: EditPreview = {
      ...baseFit,
      after: "after-roi",
      clothing_mask: null,
      portrait_mask: null,
      portrait_mask_target: null,
      local_mask: null,
      local_mask_layer_id: null,
      semantic_mask: null,
      semantic_mask_key: null,
      active_lut_3d_b64: null,
      active_lut_asset_id: null,
      active_color_match_lut_b64: null,
      active_color_match_key: null,
      roi_box: [1000, 600, 800, 600],
      full_resolution_roi: true,
    };

    const merged = mergeRoiPreviewMetadata(baseFit, rawRoi);
    expect(merged.after).toBe("after-roi");
    expect(merged.portrait_mask).toBe("mask-skin");
    expect(merged.portrait_mask_target).toBe("skin");
    expect(merged.clothing_mask).toBe("mask-cloth");
    expect(merged.local_mask).toBe("mask-local-b64");
    expect(merged.local_mask_layer_id).toBe("layer-1");
    expect(merged.semantic_mask).toBe("mask-semantic-b64");
    expect(merged.semantic_mask_key).toBe("sem-key-1");
    expect(merged.active_lut_3d_b64).toBe("lut-3d-b64");
    expect(merged.active_lut_asset_id).toBe("lut-asset-1");
    expect(merged.active_color_match_lut_b64).toBe("cm-lut-b64");
    expect(merged.active_color_match_key).toBe("cm-key-1");

    expect(isPreviewMaskPending("skin", rawRoi, baseFit)).toBe(false);
    expect(isPreviewMaskPending("skin", merged, null)).toBe(false);
    expect(isPreviewMaskPending("hairline", merged, baseFit)).toBe(true);
    expect(isPreviewMaskPending(null, rawRoi, null)).toBe(false);

    const detail = { ...rawRoi, local_mask: "native", local_mask_layer_id: "layer-1" };
    const zoomed = mergeRoiPreviewMetadata(baseFit, detail);
    expect(zoomed.local_mask).toBe(baseFit.local_mask);
    expect(zoomed.roi_local_mask).toEqual({ layerId: "layer-1", src: "native" });
    const panned = mergeRoiPreviewMetadata(zoomed, { ...rawRoi, roi_box: [1400, 400, 800, 600] });
    expect(panned.local_mask).toBe(baseFit.local_mask);
    expect(panned.roi_local_mask).toBeNull();
    const other = mergeRoiPreviewMetadata(zoomed, { ...detail, local_mask_layer_id: "other" });
    expect(other.local_mask_layer_id).toBe("layer-1");
    expect(other.roi_local_mask?.layerId).toBe("other");
    expect(mergeRoiPreviewMetadata(null, detail).local_mask).toBeNull();
  });
});

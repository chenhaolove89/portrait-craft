import { describe, expect, it } from "vitest";
import {
  clampPan,
  computeFitScale,
  computeVisibleCropRect,
  isCropContainedInRoi,
  resolveEffectiveScale,
} from "./viewport";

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
});

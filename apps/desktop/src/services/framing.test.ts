import { describe, expect, it } from "vitest";
import {
  brushDisplaySize,
  frameGeometry,
  frameTransform,
  resolveNormalizedCropBox,
  toFramedPoint,
  toSourcePoint,
} from "./framing";
import type { Framing, SourcePoint } from "../types/api";

const source: [number, number] = [800, 600];

describe("source-space brush framing", () => {
  it("round-trips points through rotation, crop and horizontal flip", () => {
    for (const rotation of [0, 90, 180, 270] as const) {
      for (const flip_horizontal of [false, true]) {
        const framing: Framing = { rotation, flip_horizontal, aspect_ratio: "4:5" };
        for (const point of [[0.3, 0.4], [0.6, 0.65], [0.45, 0.5]] as SourcePoint[]) {
          const framed = toFramedPoint(point, source, framing);
          expect(toSourcePoint(framed, source, framing)[0]).toBeCloseTo(point[0], 10);
          expect(toSourcePoint(framed, source, framing)[1]).toBeCloseTo(point[1], 10);
        }
      }
    }
  });

  it("round-trips points through vertical flip, straighten angle, perspective warp, and free crop_box", () => {
    const framing: Framing = {
      rotation: 90,
      flip_horizontal: true,
      flip_vertical: true,
      straighten_angle: 14.5,
      perspective_horizontal: 28,
      perspective_vertical: -32,
      aspect_ratio: "free",
      crop_box: [0.12, 0.14, 0.88, 0.9],
    };
    const transform = frameTransform(source, framing);
    expect(transform.hasWarp).toBe(true);
    expect(transform.cropWidth).toBeGreaterThan(50);
    expect(resolveNormalizedCropBox(source, framing)).toEqual([0.12, 0.14, 0.88, 0.9]);
    for (const point of [[0.42, 0.48], [0.55, 0.61]] as SourcePoint[]) {
      const framed = toFramedPoint(point, source, framing);
      const back = toSourcePoint(framed, source, framing);
      expect(back[0]).toBeCloseTo(point[0], 3);
      expect(back[1]).toBeCloseTo(point[1], 3);
    }
  });

  it("matches the backend's rotated face coordinates and centered crop", () => {
    const framing: Framing = { rotation: 90, flip_horizontal: false, aspect_ratio: "original" };
    const framed = toFramedPoint([0.375, 1 / 6], source, framing);
    expect(framed[0]).toBeCloseTo(5 / 6, 2);
    expect(framed[1]).toBeCloseTo(0.375, 10);
    expect(frameGeometry(source, { ...framing, aspect_ratio: "1:1" })).toEqual({
      width: 600, height: 800, left: 0, top: 100, cropWidth: 600, cropHeight: 600,
    });
  });

  it("clamps pointers to the canvas and scales the circular brush", () => {
    const framing: Framing = { rotation: 0, flip_horizontal: false, aspect_ratio: "1:1" };
    expect(toSourcePoint([-0.2, 1.5], source, framing)[0]).toBeCloseTo(0.125, 3);
    expect(toSourcePoint([-0.2, 1.5], source, framing)[1]).toBe(1);
    expect(brushDisplaySize(0.1, source, framing, [600, 600])).toBeCloseTo(60);
  });
});

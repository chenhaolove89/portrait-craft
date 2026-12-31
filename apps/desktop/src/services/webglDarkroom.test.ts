import { describe, expect, it } from "vitest";
import type { ColorAdjustments, WorkbenchRecipe } from "../types/api";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { createNeutralRecipe, fromPreset } from "./recipes";
import { GRAY_TILE_EDGE } from "./retouchPreview";
import {
  buildInverseCompositionLut256,
  buildPchipCurveLut,
  buildToneLut256,
  computeDarkroomGpuDelta,
  createWebglDarkroomRenderer,
} from "./webglDarkroom";

function grade(color: Partial<ColorAdjustments>) {
  const recipe = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
  Object.assign(recipe.adjustments.color, color);
  return recipe;
}

const backlit = { exposure: 1.5, highlights: -0.65, whites: -0.34 };
const options = { hasBeforeImage: true, hasSemanticMask: true };

describe("live portrait tone and white balance", () => {
  it("recovers highlight detail above the exposure limit before points and gamma", () => {
    const lut = buildToneLut256(grade(backlit).adjustments.color);
    // Reference samples from the backend 4096-point Lab lightness transfer.
    for (const [index, value] of [[128, 0.646351], [200, 0.897035], [225, 0.925053], [255, 0.943502]]) {
      expect(lut[index]).toBeCloseTo(value, 4);
    }
    expect(lut.slice(200).every((x, i) => i === 0 || x > lut[199 + i])).toBe(true);
    expect(buildToneLut256(grade({ exposure: 1.5 }).adjustments.color)[225]).toBe(1);
    const clipped = grade({ ...backlit, white_point: 0.9, gamma: 1.3 });
    expect(buildToneLut256(clipped.adjustments.color)[225]).toBe(1);
  });

  it("keeps the dark end ordered for a strong negative shadows setting", () => {
    const lut = buildToneLut256(grade({ shadows: -0.94, highlights: -0.25 }).adjustments.color);
    expect(lut[0]).toBe(0);
    expect(lut.every((x, i) => !i || x >= lut[i - 1])).toBe(true);
    expect(lut[28]).toBeCloseTo(0.032483, 4);
    expect(lut[64]).toBeCloseTo(0.053659, 4);
  });

  it("preserves fractional L* in all scopes and keeps the 8-bit API available", () => {
    const src = grade({});
    for (const scope of ["color", "subject", "background", "clothing"] as const) {
      const dst = structuredClone(src);
      Object.assign(dst.adjustments[scope], backlit);
      const row = ["color", "subject", "background", "clothing"].indexOf(scope);
      const delta = computeDarkroomGpuDelta(dst, src, options)!;
      expect(delta.useOriginalForColor).toBe(false);
      expect(delta.needsSemanticMask).toBe(row > 0);
      expect(delta.highlightRolloff[row]).toBe(1);
      const j = (row * 256 + 225) * 4;
      expect(delta.displayLut![j]).toBeCloseTo(0.925053, 4);
      expect(delta.lutRgba256x4[j]).toBe(Math.round(delta.displayLut![j] * 255));
      expect(delta.lutRgba256).toBeInstanceOf(Uint8Array);
    }
  });

  it("accounts for white balance and highlight compression already on the retouched base", () => {
    const src = grade({ ...backlit, temperature: 0.55, tint: -0.17 });
    src.strength_overrides.skin_smoothing = 0.25;
    const dst = structuredClone(src);
    dst.adjustments.color.exposure += 0.01;
    const delta = computeDarkroomGpuDelta(dst, src, options)!;
    expect(delta.useOriginalForColor).toBe(false);
    expect(delta.oldRolloff[0]).toBe(1);
    expect(delta.priorBalance[0]).toBeCloseTo(0.55);
    expect(delta.priorBalance[1]).toBeCloseTo(-0.17);
    expect(delta.hasWbDelta).toBe(false);
  });
});

describe("changing a previously rendered curve", () => {
  it("keeps the unedited part of a partially masked pixel outside the baked range", () => {
    const old = buildToneLut256(grade(backlit).adjustments.color);
    const next = buildToneLut256(grade({ ...backlit, exposure: 1.505 }).adjustments.color);
    expect(buildInverseCompositionLut256(old, next)[255]).toBe(255);
    const lifted = buildPchipCurveLut([0.12, 0.29, 0.56, 0.81, 1]);
    expect(buildInverseCompositionLut256(lifted, lifted)[0]).toBe(0);
  });

  it("never turns a small change to a folded or reversed curve into a large jump", () => {
    for (const points of [
      [0.08, 0.26, 0.6, 0.92, 0.77],
      [0.96, 0.79, 0.5, 0.19, 0.025],
      [0.06, 0.92, 0.25, 0.47, 0.9],
      [0, 0.48, 0.48, 0.78, 1],
    ] as const) {
      const [a, b, c, d, e] = points;
      const old = buildPchipCurveLut([a, b, c, d, e]);
      const next = buildPchipCurveLut([a, b, c + 0.005, d, e]);
      expect(buildInverseCompositionLut256(old, old).every((x, i) => x === i)).toBe(true);
      const lut = buildInverseCompositionLut256(old, next);
      expect(lut.every((x, i) => Math.abs(x - i) <= 2)).toBe(true);
      expect(lut.some((x, i) => x > i)).toBe(true);
    }
  });

  it("replays a pure global grade on an aligned original and preserves the JPEG residual on a nudge", () => {
    const src = grade(backlit);
    const tiny = grade({ ...backlit, exposure: 1.505 });
    const reset = grade({});
    expect(computeDarkroomGpuDelta(src, src, options)).toBeNull();
    expect(computeDarkroomGpuDelta(tiny, src)?.useOriginalForColor).toBe(false);
    expect(computeDarkroomGpuDelta(tiny, src, options)).toMatchObject({
      useOriginalForColor: true, needsBeforeImage: true, originalResidual: 1,
    });
    const resetDelta = computeDarkroomGpuDelta(reset, src, options)!;
    expect(resetDelta.useOriginalForColor).toBe(true);
    expect(resetDelta.originalResidual).toBe(0);
    const mid = computeDarkroomGpuDelta(grade({ ...backlit, exposure: 1.62 }), src, options)!;
    expect(mid.originalResidual).toBeGreaterThan(0);
    expect(mid.originalResidual).toBeLessThan(1);
    const folded = grade({ curve_blue: [0.96, 0.79, 0.5, 0.19, 0.025] });
    expect(computeDarkroomGpuDelta(reset, folded, options)?.useOriginalForColor).toBe(true);
  });

  it("never bypasses portrait, local, LUT or geometry work to recover highlights", () => {
    const protectedEdits: ((r: WorkbenchRecipe) => void)[] = [
      (r) => { r.strength_overrides.skin_smoothing = 0.4; },
      (r) => { r.strength_overrides.auto_subject_adaptation = true; },
      (r) => { r.adjustments.subject.temperature = 0.2; },
      (r) => { r.adjustments.clothing.highlights = -0.6; },
      (r) => { r.adjustments.background.exposure = -0.25; },
      (r) => { r.adjustments.lut = { asset_id: "portrait-grade", strength: 0.5 }; },
      (r) => { r.adjustments.background.saturation = -0.2; },
      (r) => { r.adjustments.detail.clarity = 0.3; },
      (r) => { r.adjustments.vignette_amount = -15; },
      (r) => { r.adjustments.cleanup_id = "a".repeat(64); },
      (r) => { r.adjustments.framing.rotation = 90; },
    ];
    for (const apply of protectedEdits) {
      const src = grade(backlit);
      const dst = grade({});
      apply(src);
      apply(dst);
      const delta = computeDarkroomGpuDelta(dst, src, options);
      expect(delta?.useOriginalForColor).toBe(false);
    }
    const withRetouch = grade(backlit);
    withRetouch.strength_overrides.skin_smoothing = 0.3;
    expect(computeDarkroomGpuDelta(withRetouch, grade(backlit), options)?.useOriginalForColor).toBe(false);
  });
});

describe("global and masked saturation preview", () => {
  const orange = { hue: 12, saturation: 0.5, lightness: 0.25, saturation_limit: 0.75 };

  it("has a source for restoring colors that are absent from a grey preview", () => {
    const grey = grade({ saturation: -1 });
    const slight = grade({ saturation: -0.998 });
    const color = grade({});
    expect(computeDarkroomGpuDelta(color, grey, options)).toMatchObject({
      useOriginalForColor: true, needsBeforeImage: true, originalResidual: 0,
      oldSaturation: -1, newSaturation: 0,
    });
    expect(computeDarkroomGpuDelta(slight, grey, options)?.originalResidual).toBe(1);
    expect(computeDarkroomGpuDelta(color, grey)?.useOriginalForColor).toBe(false);
    expect(computeDarkroomGpuDelta(grey, grey, options)).toBeNull();
  });

  it("replays the old and new HSL tables without treating them as a second mask", () => {
    const mixed = grade({ hsl: { orange }, saturation: -0.5, vibrance: 0.2 });
    const next = structuredClone(mixed);
    next.adjustments.color.hsl.orange!.hue = 13;
    const delta = computeDarkroomGpuDelta(next, mixed, options)!;
    expect(delta.useOriginalForColor).toBe(true);
    expect(delta.needsSemanticMask).toBe(false);
    expect(delta.scopeHslChannel).toBe(0);
    expect(Array.from(delta.replayHsl!.old.slice(4, 8))).toEqual([12, 0.5, 0.25, 0.75]);
    expect(Array.from(delta.replayHsl!.next.slice(4, 8))).toEqual([13, 0.5, 0.25, 0.75]);
    expect(delta.globalHslDelta[4]).toBe(1);
    const reset = grade({});
    expect(computeDarkroomGpuDelta(reset, mixed)).toBeNull();
    expect(computeDarkroomGpuDelta(reset, mixed, options)).toMatchObject({
      useOriginalForColor: true, originalResidual: 0, needsBeforeImage: true,
    });
    next.adjustments.color.hsl.orange!.saturation_limit = 0.25;
    expect(computeDarkroomGpuDelta(next, mixed)).toBeNull();
    const bounded = computeDarkroomGpuDelta(next, mixed, options);
    expect(bounded?.replayHsl?.old[7]).toEqual(0.75);
    expect(bounded?.replayHsl?.next[7]).toEqual(0.25);
    expect(bounded?.replayHsl?.next[4]).toBe(13);
  });

  it("fades residuals smoothly when the last active color band returns to zero", () => {
    const before = grade({ hsl: { red: { ...orange, hue: 24, saturation_limit: 1 } } });
    const current = (hue: number) =>
      grade({ hsl: { red: { hue, saturation: 0, lightness: 0, saturation_limit: 1 } } });
    const weights = [5, 1.5, 0.1, 0].map((h) => computeDarkroomGpuDelta(current(h), before, options)!.originalResidual);
    expect(weights[0]).toBe(1);
    expect(weights[1]).toBeGreaterThan(0);
    expect(weights[1]).toBeLessThan(1);
    expect(weights.slice(2)).toEqual([0, 0]);
  });

  it("keeps an unchanged color band active while changing exposure", () => {
    const prior = grade({ hsl: { orange }, vibrance: 0.36 });
    const changed = structuredClone(prior);
    changed.adjustments.color.exposure += 0.2;
    const delta = computeDarkroomGpuDelta(changed, prior, options)!;
    expect(delta.hasGlobalHslDelta).toBe(false);
    expect(delta.replayHsl?.old[4]).toBe(12);
    expect(delta.replayHsl?.next).toEqual(delta.replayHsl?.old);
    expect(delta.newVibrance).toBe(0.36);
  });

  it("keeps both sides of a soft subject mask when only the background is moving", () => {
    const src = grade({});
    src.adjustments.background.saturation = -1;
    src.adjustments.subject.vibrance = 0.38;
    const dst = structuredClone(src);
    dst.adjustments.background.saturation = -0.995;
    expect(computeDarkroomGpuDelta(dst, src, { hasBeforeImage: true })).toBeNull();
    const delta = computeDarkroomGpuDelta(dst, src, options)!;
    expect(delta.needsSemanticMask).toBe(true);
    expect(delta.useOriginalForColor).toBe(false);
    expect(delta.useOriginalForMask).toBe(true);
    const retouched = structuredClone(src);
    retouched.strength_overrides.blemish_removal = 0.6;
    const adjusted = structuredClone(retouched);
    adjusted.adjustments.background.saturation = -0.4;
    expect(computeDarkroomGpuDelta(adjusted, retouched, options)?.useOriginalForMask).toBe(false);
    expect(delta.subjectParams.sat).toEqual([0.38, 0, 0.38, 0]);
    expect(delta.backgroundParams.sat).toEqual([0, -1, 0, -0.995]);
    expect(delta.replayHsl).toBeNull();
  });
});

describe("color changes on a rendered portrait", () => {
  function natural(saturation: number) {
    const recipe = grade({ saturation });
    recipe.strength_overrides.skin_smoothing = 0.25;
    recipe.strength_overrides.blemish_removal = 0.42;
    recipe.adjustments.facial_details.flyaway_removal.enabled = true;
    return recipe;
  }

  it("preserves the entire retouch residual while recovering missing saturation", () => {
    const a = natural(-1);
    const b = natural(0);
    expect(computeDarkroomGpuDelta(b, a, options)).toMatchObject({
      useColorDifference: true, useOriginalForColor: false, needsBeforeImage: true, originalResidual: 1,
    });
    expect(computeDarkroomGpuDelta(b, a)?.useColorDifference).toBe(false);
    a.adjustments.color.saturation = 0;
    a.adjustments.color.curve_blue = [0.96, 0.79, 0.5, 0.19, 0.025];
    expect(computeDarkroomGpuDelta(b, a, options)?.useColorDifference).toBe(false);
    a.adjustments.color.hsl.orange = { hue: 4, saturation: 0.3, lightness: 0.1, saturation_limit: 1 };
    expect(computeDarkroomGpuDelta(b, a, options)?.useColorDifference).toBe(true);
  });

  it("keeps the original out of local, geometric and other color edits", () => {
    for (const mutate of [
      (r: WorkbenchRecipe) => { r.adjustments.cleanup_id = "c".repeat(64); },
      (r: WorkbenchRecipe) => { r.adjustments.subject.saturation = -0.2; },
      (r: WorkbenchRecipe) => { r.adjustments.color_grading!.midtones.saturation = 18; },
      (r: WorkbenchRecipe) => { r.adjustments.lut = { asset_id: "a", strength: 0.5 }; },
      (r: WorkbenchRecipe) => { r.adjustments.framing.rotation = 90; },
      (r: WorkbenchRecipe) => { r.adjustments.facial_details.teeth_whitening.enabled = true; },
      (r: WorkbenchRecipe) => { r.strength_overrides.allow_liquify = true; },
      (r: WorkbenchRecipe) => { r.strength_overrides.auto_subject_adaptation = true; },
    ]) {
      const a = natural(-0.91);
      const b = natural(-0.51);
      mutate(a);
      mutate(b);
      expect(computeDarkroomGpuDelta(b, a, options)).toMatchObject({
        useColorDifference: false, useOriginalForColor: false,
      });
    }
  });
});

describe("live edits on painted portraits", () => {
  function painted() {
    const recipe = grade(backlit);
    recipe.adjustments.mask_corrections!.protect = [{
      mode: "paint", size: 0.08, feather: 0.4, flow: 0.9,
      points: Array.from({ length: 1024 }, (_, i) => [i / 1024, 0.5]),
      pressures: Array.from({ length: 1024 }, () => 0.7),
    }];
    return recipe;
  }

  it("compares a copied protection path without exposing the unpainted original", () => {
    const src = painted();
    const dst = structuredClone(src);
    dst.adjustments.color.exposure += 0.005;
    const mask = dst.adjustments.mask_corrections!;
    dst.adjustments.mask_corrections = { protect: mask.protect, skin: [], hairline: [] };
    expect(computeDarkroomGpuDelta(dst, src, options)).toMatchObject({
      useOriginalForColor: false, useColorDifference: false, useOriginalForMask: false,
    });
  });

  it("notices a changed last sample, pressure, removed point or stroke", () => {
    const src = painted();
    const dst = structuredClone(src);
    dst.adjustments.color.exposure += 0.005;
    const stroke = dst.adjustments.mask_corrections!.protect[0];
    expect(computeDarkroomGpuDelta(dst, src, options)).not.toBeNull();
    stroke.points[1023] = [1023 / 1024, 0.50001];
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
    stroke.points[1023] = [1023 / 1024, 0.5];
    stroke.pressures![1023] = 0.73;
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
    stroke.pressures![1023] = 0.7;
    expect(computeDarkroomGpuDelta(dst, src, options)).not.toBeNull();
    stroke.points.pop();
    stroke.pressures!.pop();
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
    dst.adjustments.mask_corrections!.protect = [];
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
  });

  it("treats missing optional pressure as undefined but not as an explicit value", () => {
    const src = painted();
    const dst = structuredClone(src);
    dst.adjustments.color.exposure += 0.005;
    const next = dst.adjustments.mask_corrections!.protect[0];
    const prior = src.adjustments.mask_corrections!.protect[0];
    next.pressures = undefined;
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
    expect(computeDarkroomGpuDelta(src, dst, options)).toBeNull();
    next.pressures = prior.pressures;
    delete prior.pressures;
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
    dst.adjustments.mask_corrections!.protect[0].pressures = undefined;
    expect(computeDarkroomGpuDelta(dst, src, options)).not.toBeNull();
  });
});

describe("live color after a per-person repair", () => {
  function edited() {
    const src = grade({ saturation: -1 });
    src.face_edits = [
      { face_index: 0, overrides: { mole_removal: 1, freckle_reduction: 0.4 } },
      { face_index: 2, overrides: { skin_smoothing: 0.2 } },
    ];
    const dst = structuredClone(src);
    dst.adjustments.color.saturation = 0;
    return { src, dst };
  }

  it("uses a color difference on the same painted faces, never the unretouched frame alone", () => {
    const { src, dst } = edited();
    expect(computeDarkroomGpuDelta(dst, src, options)).toMatchObject({
      useOriginalForColor: false, useColorDifference: true, needsBeforeImage: true, preserveSpotRepairs: true,
    });
    expect(computeDarkroomGpuDelta(dst, src)?.useColorDifference).toBe(false);
    dst.face_edits[1].overrides.skin_smoothing = 0.3;
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
    dst.face_edits[1].overrides.skin_smoothing = 0.2;
    dst.face_edits[1].face_index = 1;
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
  });

  it("only requests the wider correction for an active spot edit on the same image", () => {
    const { src, dst } = edited();
    for (const r of [src, dst]) {
      r.face_edits = [];
      r.strength_overrides.blemish_removal = 0.4;
    }
    expect(computeDarkroomGpuDelta(dst, src, options)).toMatchObject({
      useColorDifference: true, preserveSpotRepairs: false,
    });
    for (const field of ["freckle_reduction", "mole_removal"] as const) {
      src.strength_overrides[field] = 0.55;
      dst.strength_overrides[field] = 0.55;
      expect(computeDarkroomGpuDelta(dst, src, options)?.preserveSpotRepairs).toBe(true);
      expect(computeDarkroomGpuDelta(dst, src)?.preserveSpotRepairs).toBe(false);
      src.strength_overrides[field] = 0;
      dst.strength_overrides[field] = 0;
    }
  });

  it("retains the edited preview for shape, lip color, localized overrides and manual strokes", () => {
    for (const edit of [
      (r: WorkbenchRecipe) => { r.face_edits[1].overrides.eye_size = 0.3; },
      (r: WorkbenchRecipe) => { r.face_edits[0].overrides.lip_color = 0.6; },
      (r: WorkbenchRecipe) => { r.adjustments.background.exposure = 0.2; },
      (r: WorkbenchRecipe) => {
        r.adjustments.repairs.push({
          kind: "heal", size: 0.01, feather: 0.25, flow: 1, points: [[0.3, 0.6]],
        });
      },
    ]) {
      const { src, dst } = edited();
      edit(src);
      edit(dst);
      expect(computeDarkroomGpuDelta(dst, src, options)).toMatchObject({
        useOriginalForColor: false, useColorDifference: false, needsBeforeImage: false,
      });
    }
  });

  it("keeps unrecognized per-person fields off the aligned source path", () => {
    for (const field of ["future_adjustment", "constructor", "toString"]) {
      const { src, dst } = edited();
      for (const recipe of [src, dst]) {
        Object.assign(recipe.face_edits[1].overrides, { [field]: 0.25 });
      }
      expect(computeDarkroomGpuDelta(dst, src, options)).toMatchObject({
        useOriginalForColor: false, useColorDifference: false, needsBeforeImage: false,
      });
    }
  });

  it("does not reuse per-person color when the mask or retouch values change", () => {
    const { src, dst } = edited();
    dst.adjustments.color.saturation = -1;
    src.adjustments.background.saturation = -1;
    expect(computeDarkroomGpuDelta(dst, src, options)).toMatchObject({
      needsSemanticMask: true, useOriginalForMask: false, useColorDifference: false,
    });
    src.face_edits = [];
    dst.face_edits = [];
    src.strength_overrides.mole_removal = 1;
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
  });
});

describe("saturation limit of an active color band", () => {
  function limit(value: number) {
    return grade({ hsl: { orange: { hue: 20, lightness: 0.1, saturation: -0.25, saturation_limit: value } } });
  }

  it("recomputes both thresholds on an aligned original, including zero and full", () => {
    for (const [prior, next] of [[1, 0.58], [0.58, 0.575], [0.575, 0], [0, 1]]) {
      const src = limit(prior);
      const dst = limit(next);
      expect(computeDarkroomGpuDelta(dst, src)).toBeNull();
      const delta = computeDarkroomGpuDelta(dst, src, options);
      expect(delta).toMatchObject({ useOriginalForColor: true, needsBeforeImage: true, hasGlobalHslDelta: true });
      expect(delta?.replayHsl?.old[7]).toBeCloseTo(prior);
      expect(delta?.replayHsl?.next[7]).toBeCloseTo(next);
      src.strength_overrides.skin_smoothing = dst.strength_overrides.skin_smoothing = 0.32;
      expect(computeDarkroomGpuDelta(dst, src, options)).toMatchObject({
        useOriginalForColor: false, useColorDifference: true,
      });
    }
  });

  it("avoids approximating the limit on a baked band, even during an exposure change", () => {
    const src = limit(0.68);
    const dst = limit(0.35);
    dst.adjustments.color.exposure += 0.005;
    expect(computeDarkroomGpuDelta(dst, src)).toBeNull();
    src.adjustments.subject.temperature = dst.adjustments.subject.temperature = 0.25;
    expect(computeDarkroomGpuDelta(dst, src, options)).toBeNull();
    const local = grade({});
    const updated = grade({});
    for (const field of ["subject", "background", "clothing"] as const) {
      local.adjustments[field] = src.adjustments.color;
      updated.adjustments[field] = dst.adjustments.color;
      expect(computeDarkroomGpuDelta(updated, local, options)).toBeNull();
      local.adjustments[field] = grade({}).adjustments.color;
      updated.adjustments[field] = grade({}).adjustments.color;
    }
  });
});

describe("WebGL preview resources", () => {
  function tryRenderer(failAt: number, storageError = false) {
    let created = 0;
    const live = new Set<object>();
    const allocate = () => {
      if (++created === failAt) return null;
      const handle = { id: created };
      live.add(handle);
      return handle;
    };
    const release = (handle: object) => { expect(live.delete(handle)).toBe(true); };
    const noop = () => {};
    let lostWrite: "error" | "throw" | null = null;
    let glError = 0;
    let ready = -1;
    let grayUploads = 0;
    let grayFault: null | "throw" | "error" = null;
    const write = (...args: unknown[]) => {
      if (args[3] === GRAY_TILE_EDGE && args[4] === GRAY_TILE_EDGE) {
        grayUploads++;
        lostWrite = grayFault;
        grayFault = null;
      }
      const mode = lostWrite;
      lostWrite = null;
      if (mode === "throw") throw new Error("texture source rejected");
      if (mode === "error") glError = 0x0505;
    };
    const gl = {
      createShader: allocate, shaderSource: noop, compileShader: noop,
      getShaderParameter: () => true, deleteShader: release,
      createProgram: allocate, attachShader: noop, linkProgram: noop,
      getProgramParameter: () => true, deleteProgram: release,
      createVertexArray: allocate, deleteVertexArray: release, bindVertexArray: noop,
      createBuffer: allocate, deleteBuffer: release, bindBuffer: noop, bufferData: noop,
      getAttribLocation: () => 0, enableVertexAttribArray: noop, vertexAttribPointer: noop,
      createTexture: allocate, deleteTexture: release, activeTexture: noop, bindTexture: noop,
      texImage2D: write, texImage3D: write, texParameteri: noop, pixelStorei: noop,
      isContextLost: () => false, viewport: noop, useProgram: noop, drawArrays: noop,
      getUniformLocation: (_p: object, name: string) => name,
      uniform1i(name: string, value: number) {
        if (name === "u_inputsReady") ready = value;
      },
      uniform1f: noop, uniformMatrix3fv: noop, uniform3f: noop, uniform2f: noop,
      uniform4f: noop, uniform4fv: noop, uniform3fv: noop,
      getError() {
        const old = glError;
        glError = 0;
        return storageError ? 0x0505 : old;
      },
      NO_ERROR: 0,
    };
    const canvas = { getContext: () => gl } as unknown as HTMLCanvasElement;
    return {
      renderer: createWebglDarkroomRenderer(canvas),
      live,
      rejectNext(mode: "error" | "throw") { lostWrite = mode; },
      ready: () => ready,
      rejectGray(mode: "error" | "throw") { grayFault = mode; },
      grayUploads: () => grayUploads,
    };
  }

  it("releases every remaining allocation when creation stops partway through", () => {
    // Two shaders, one program, one vertex array, one buffer and eight textures.
    for (let slot = 1; slot <= 13; slot += 1) {
      const { renderer, live } = tryRenderer(slot);
      expect(renderer).toBeNull();
      expect(live.size).toBe(0);
    }
  });

  it("disregards stale masks, originals and lookups until a replacement succeeds", () => {
    const probe = tryRenderer(-1);
    const gpu = probe.renderer!;
    const src = {} as TexImageSource;
    const cube = new Uint8Array(17 ** 3 * 4);
    const normal = computeDarkroomGpuDelta(grade({ exposure: 0.6 }), grade({}))!;
    const tests: [Partial<typeof normal>, (valid: boolean) => void][] = [
      [{ needsBeforeImage: true }, (ok) => gpu.uploadBeforeImage(ok ? src : null)],
      [{ needsSemanticMask: true }, (ok) => gpu.uploadSemanticMask(ok ? src : null)],
      [{ needsLocalMask: true }, (ok) => gpu.uploadLocalMask(ok ? src : null)],
      [{ creativeLutStrengths: [0, 1] }, (ok) => gpu.uploadCreativeLut3D!(ok ? cube : new Uint8Array(8))],
      [{ colorMatchLutParams: [0, 1, 1] }, (ok) => gpu.uploadColorMatchLut3D!(ok ? cube : null)],
    ];
    expect(gpu.uploadBaseImage(src, 64, 48)).toBe(true);
    for (const [changes, upload] of tests) {
      const masked = { ...normal, ...changes };
      upload(true);
      for (const fault of ["error", "throw", "reset"] as const) {
        if (fault !== "reset") probe.rejectNext(fault);
        upload(fault !== "reset");
        expect(gpu.render(masked)).toBe(true);
        expect(probe.ready()).toBe(0);
        expect(gpu.render(normal)).toBe(true);
        expect(probe.ready()).toBe(1);
        upload(true);
        expect(gpu.render(masked)).toBe(true);
        expect(probe.ready()).toBe(1);
      }
    }
    gpu.dispose();
    expect(probe.live.size).toBe(0);
  });

  it.each(["error", "throw"] as const)("retries the same gray tile after a GL %s", (mode) => {
    const probe = tryRenderer(-1);
    const gpu = probe.renderer!;
    const image = {} as TexImageSource;
    gpu.uploadBaseImage(image, 64, 48);
    gpu.uploadSemanticMask(image);
    gpu.uploadBeforeImage(image);
    const base = grade({});
    const next = grade({});
    base.strength_overrides.neutral_gray = 0;
    next.strength_overrides.neutral_gray = 0.5;
    const delta = computeDarkroomGpuDelta(next, base, {
      ...options,
      faceDiagnostics: [{
        face_index: 0, box: { face_index: 0, x: 0, y: 0, width: 0.4, height: 0.4 },
        skin_tone_tier: "intermediate", whitening_hint: "", effective_whitening_gain: 1,
        l_med: 63, ita_deg: 34, neutral_gray_map: btoa("a".repeat(GRAY_TILE_EDGE ** 2)),
      }],
    })!;
    expect(delta.retouchDelta?.faces?.graySamples).toHaveLength(GRAY_TILE_EDGE ** 2);
    probe.rejectGray(mode);
    expect(gpu.render(delta)).toBe(false);
    expect(gpu.render(delta)).toBe(true);
    expect(gpu.render(delta)).toBe(true);
    expect(probe.grayUploads()).toBe(2);
    gpu.dispose();
    expect(probe.live.size).toBe(0);
  });

  it("detects failed texture storage and cleans up a successful renderer only once", () => {
    const failed = tryRenderer(-1, true);
    expect(failed.renderer).toBeNull();
    expect(failed.live.size).toBe(0);
    const { renderer, live } = tryRenderer(-1);
    expect(renderer?.supported).toBe(true);
    expect(live.size).toBe(11);
    renderer!.dispose();
    renderer!.dispose();
    expect(live.size).toBe(0);
  });
});

describe("mixed color grading on a JPEG source", () => {
  it("uses a gradual transition through tiny saturation changes and keeps a full reset", () => {
    const previous = grade({
      hsl: { red: { hue: 26, saturation: 0.17, lightness: 0.45, saturation_limit: 1 } },
      exposure: 0.33, temperature: 0.15, vibrance: 0.48, saturation: -0.37,
    });
    const ticks = Array.from({ length: 50 }, (_, index) => {
      const change = structuredClone(previous);
      change.adjustments.color.saturation += (index + 1) * 0.005;
      return computeDarkroomGpuDelta(change, previous, options)!.originalResidual;
    });
    expect(ticks[0]).toBe(1);
    expect(ticks.at(-1)).toBe(0);
    for (let i = 1; i < ticks.length; i += 1) {
      expect(ticks[i]).toBeLessThanOrEqual(ticks[i - 1]);
      expect(ticks[i - 1] - ticks[i]).toBeLessThan(0.04);
    }
    expect(computeDarkroomGpuDelta(grade({}), previous, options)?.originalResidual).toBe(0);
  });
});

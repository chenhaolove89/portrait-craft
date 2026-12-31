import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrushStroke, FaceDiagnostic } from "../types/api";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { fromPreset } from "./recipes";
import { resolveRetouchFaces } from "./retouchPreview";
import { watchPreviewSliders } from "./usePreviewSliderDrag";
import { computeDarkroomGpuDelta } from "./webglDarkroom";

const face = (index = 0): FaceDiagnostic => ({
  face_index: index,
  box: { face_index: index, x: index * 0.5, y: 0.2, width: 0.4, height: 0.4 },
  skin_tone_tier: "intermediate", whitening_hint: "", effective_whitening_gain: 1,
  l_med: 63, ita_deg: 34,
  whitening_curve: [[3, 2, 4], [6, 5, 7], [8, 6, 8], [7, 6, 7]],
});

function recipe(white: number) {
  const result = fromPreset(FALLBACK_PRESETS[0]);
  result.strength_overrides.skin_whitening = white;
  return result;
}

describe("portrait preview deltas", () => {
  const masks = { hasSemanticMask: true, hasBeforeImage: true, faceDiagnostics: [face()] };

  it("subtracts two points on the sampled curve, including a nonmonotone highlight guard", () => {
    const a = computeDarkroomGpuDelta(recipe(0.375), recipe(0), masks)!.retouchDelta!;
    expect(a.faces!.offsets[0] * 255).toBeCloseTo(4.5, 4);
    expect(a.faces!.offsets[2] * 255).toBeCloseTo(5.5, 4);
    const b = computeDarkroomGpuDelta(recipe(0.75), recipe(1), masks)!.retouchDelta!;
    expect(b.faces!.offsets[0] * 255).toBeCloseTo(1, 4);
    expect(b.faces!.offsets[1]).toBe(0);
  });

  it("scopes a local adjustment and leaves pinned faces unchanged when the global amount moves", () => {
    const two = { ...masks, faceDiagnostics: [face(), face(1)] };
    const base = recipe(0);
    const local = recipe(0);
    local.face_edits = [{ face_index: 1, overrides: { skin_whitening: 1 } }];
    expect(computeDarkroomGpuDelta(local, base, masks)).toBeNull();
    expect(computeDarkroomGpuDelta(local, base, { ...two, hasSemanticMask: false })).toBeNull();
    const one = computeDarkroomGpuDelta(local, base, two)!.retouchDelta!.faces!;
    expect(Array.from(one.offsets.slice(0, 4))).toEqual([0, 0, 0, 0]);
    expect(one.offsets[4] * 255).toBeCloseTo(7, 4);
    const global = { ...recipe(1), face_edits: local.face_edits };
    const both = computeDarkroomGpuDelta(global, local, two)!.retouchDelta!.faces!;
    expect(both.offsets[0] * 255).toBeCloseTo(7, 4);
    expect(both.offsets[4]).toBe(0);
    local.face_edits[0].overrides.blemish_removal = 0.2;
    expect(computeDarkroomGpuDelta(local, base, two)).toBeNull();
  });

  it("applies collaborative fill only beyond the existing face lift, in both directions", () => {
    const backlit = { ...face(), whitening_group_lift: [5, 6, 7] as [number, number, number] };
    const delta = (w: number, first: number, next: number, safe = false) => {
      const a = recipe(w), b = recipe(w);
      a.strength_overrides.skin_tone_unify = next;
      b.strength_overrides.skin_tone_unify = first;
      const data = resolveRetouchFaces(a, b, [{ ...backlit, child_safe: safe }, face(1)], true);
      if (!data) throw new Error("missing faces");
      return data.offsets;
    };
    const values = delta(0.14, 0, 1);
    expect(values[0] * 255).toBeCloseTo((0.78 - 0.14) * 5, 4);
    expect(values[2]).toBeCloseTo(-delta(0.14, 1, 0)[2], 6);
    expect(values[4]).toBe(0);
    expect(delta(0, 0, 1)[0]).toBe(0);
    expect(delta(0.8, 0, 1)[0]).toBe(0);
    expect(delta(0.14, 0, 1, true)[0]).toBe(0);
    expect(delta(0.14, 0, 1, true)[3]).toBeCloseTo(0.35);
    expect(delta(0.14, 0.5, 1, true)[3]).toBe(0);
  });

  it("preserves both endpoints for warmth and uses the rendered strengths for inversion", () => {
    const base = recipe(0);
    const next = recipe(0);
    base.strength_overrides.warmth_shift = -1;
    next.strength_overrides.warmth_shift = 1;
    const rd = computeDarkroomGpuDelta(next, base, masks)!.retouchDelta!;
    expect(rd.warmthLift).toBe(2);
    expect(rd.bakedTone).toEqual([-1, base.strength_overrides.shadow_lift, base.strength_overrides.highlight_recovery]);
    expect(computeDarkroomGpuDelta(base, next, masks)!.retouchDelta!.warmthLift).toBe(-2);
  });

  it("requires the semantic mask for local tone unification and respects manual mask edits", () => {
    const a = recipe(0);
    const b = recipe(0);
    a.strength_overrides.skin_tone_unify = 1;
    b.strength_overrides.skin_tone_unify = 0;
    expect(computeDarkroomGpuDelta(a, b, {})).toBeNull();
    expect(computeDarkroomGpuDelta(a, b, masks)!.retouchDelta!.faces!.offsets[3]).toBe(1);
    const brush: BrushStroke = { mode: "paint", size: 0.1, flow: 1, feather: 0.5, points: [[0.1, 0.1]] };
    a.adjustments.mask_corrections.skin = [brush];
    b.adjustments.mask_corrections.skin = [brush];
    expect(computeDarkroomGpuDelta(a, b, masks)).toBeNull();
  });

  it("reuses the correct gray tile across a drag and falls back for a corrupt or missing tile", () => {
    const a = recipe(0);
    const b = recipe(0);
    a.strength_overrides.neutral_gray = 0.1;
    b.strength_overrides.neutral_gray = 0.9;
    const people = [face(), face(1)];
    people[0].neutral_gray_map = btoa(String.fromCharCode(137).repeat(4096));
    people[1].neutral_gray_map = "broken";
    const first = resolveRetouchFaces(a, b, people, true);
    if (!first) throw new Error("missing aligned faces");
    expect(first.params[1]).toBeCloseTo(-0.8);
    expect(first.params[0]).toBe(0);
    expect(first.params[4]).toBeCloseTo(-0.8);
    expect(first.graySamples![0]).toBe(137);
    expect(first.graySamples![4096]).toBe(128);
    a.strength_overrides.neutral_gray = 0.4;
    const next = resolveRetouchFaces(a, b, people, true);
    expect(next && next.graySamples).toBe(first.graySamples);
  });
});

class FakeRange {
  type = "range";
  disabled = false;
  inEditor = true;
  active = false;
  captured = false;
  matches(selector: string) { return selector === ":active" && this.active; }
  hasPointerCapture() { return this.captured; }
  closest() { return this.inEditor ? this : null; }
}

afterEach(() => vi.unstubAllGlobals());

function sliderHarness() {
  const host = Object.assign(new EventTarget(), { document: new EventTarget() });
  vi.stubGlobal("HTMLInputElement", FakeRange);
  const input = new FakeRange();
  const log: boolean[] = [];
  const stop = watchPreviewSliders(host as unknown as Window, active => log.push(active));
  const emit = (type: string, changes = {}, target = input) => {
    const event = new Event(type);
    Object.defineProperty(event, "target", { value: target });
    Object.assign(event, { pointerId: 4, isPrimary: true, button: 0, buttons: 1, ...changes });
    (type === "visibilitychange" ? host.document : host).dispatchEvent(event);
  };
  return { log, input, stop, emit };
}

describe("workbench range gestures", () => {
  it.each(["pointerup", "pointercancel", "lostpointercapture", "blur", "visibilitychange"])(
    "finishes once on %s, even if the release is outside the control", (name) => {
      const { emit, log, stop } = sliderHarness();
      emit("pointerdown");
      emit("pointermove");
      emit("pointerup", { pointerId: 5 });
      expect(log).toEqual([true]);
      emit(name);
      emit("pointerup");
      stop();
      expect(log).toEqual([true, false]);
    },
  );

  it("keeps tracking a held range even when pointermove reports zero buttons", () => {
    const { emit, log, stop } = sliderHarness();
    emit("pointerdown");
    for (let i = 0; i < 8; i++) emit("pointermove", { buttons: 0 });
    expect(log).toEqual([true]);
    emit("pointerup", { buttons: 0 });
    expect(log).toEqual([true, false]);
    stop();
  });

  it("respects capture and active ranges before recovering a missed release outside", () => {
    const { input, emit, log, stop } = sliderHarness();
    const outside = new FakeRange();
    emit("pointerdown");
    input.captured = true;
    emit("pointermove", { buttons: 0 }, outside);
    input.captured = false;
    input.active = true;
    emit("pointermove", { buttons: 0 }, outside);
    input.active = false;
    emit("pointermove", { buttons: 0, pointerId: 9 }, outside);
    expect(log).toEqual([true]);
    emit("pointermove", { buttons: 0 }, outside);
    expect(log).toEqual([true, false]);
    stop();
  });

  it("hands a missed release back to keyboard input on the same range", () => {
    const { emit, log, stop } = sliderHarness();
    emit("pointerdown");
    emit("pointermove", { buttons: 0 });
    emit("keydown", { key: "Shift" });
    expect(log).toEqual([true]);
    emit("keydown", { key: "ArrowLeft" });
    expect(log).toEqual([true, false]);
    stop();
  });

  it("ignores keyboard, non-primary and unrelated controls, recovers missed releases and cleans up on switch", () => {
    const { input, emit, log, stop } = sliderHarness();
    emit("keydown");
    emit("pointerdown", { isPrimary: false });
    emit("pointerdown", { button: 2 });
    input.inEditor = false;
    emit("pointerdown");
    input.inEditor = true;
    input.disabled = true;
    emit("pointerdown");
    expect(log).toEqual([]);
    input.disabled = false;
    emit("pointerdown");
    emit("pointermove", { buttons: 0 }, new FakeRange());
    emit("pointerdown");
    stop();
    emit("pointerdown");
    expect(log).toEqual([true, false, true, false]);
  });
});

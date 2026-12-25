import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ColorGradingWheels } from "./ColorGradingWheels";
import { LocalGradientOverlay } from "./LocalGradientOverlay";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { connectJobWebSocket } from "../services/client";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { createLocalLayer } from "../services/local";
import { syncRecipeFields, undoSelectiveRecipeSync } from "../services/recipeSync";
import { defaultColorGrading, defaultRestoreSettings, fromPreset, normalizeRecipe } from "../services/recipes";
import { computeDarkroomGpuDelta } from "../services/webglDarkroom";
import type { EditPreview, Framing, WorkbenchRecipe } from "../types/api";

describe("Strict Audit Round 5 regression tests", () => {
  const originalWebSocket = globalThis.WebSocket;

  afterEach(() => {
    vi.useRealTimers();
    globalThis.WebSocket = originalWebSocket;
  });

  it("normalizes recipes safely when adjustments, detail, facial_details, or color scalars are missing or malformed", () => {
    const bare = {
      preset: "natural_portrait",
      strength_overrides: {},
    } as unknown as WorkbenchRecipe;
    const normBare = normalizeRecipe(bare);
    expect(normBare.adjustments.detail).toEqual({
      clarity: 0,
      sharpening: 0,
      noise_reduction: 0,
      grain: 0,
    });
    expect(normBare.adjustments.facial_details.catchlight.enabled).toBe(false);
    expect(normBare.adjustments.color.exposure).toBe(0);

    const malformed = fromPreset(FALLBACK_PRESETS[0]);
    (malformed.adjustments as unknown as Record<string, unknown>).detail = { clarity: 0.4 };
    (malformed.adjustments as unknown as Record<string, unknown>).facial_details = {
      catchlight: null,
      flyaway_removal: { enabled: true },
    };
    (malformed.adjustments.color as unknown as Record<string, unknown>).exposure = Number.NaN;
    const normMalformed = normalizeRecipe(malformed);
    expect(normMalformed.adjustments.detail).toEqual({
      clarity: 0.4,
      sharpening: 0,
      noise_reduction: 0,
      grain: 0,
    });
    expect(normMalformed.adjustments.facial_details.catchlight).toEqual({ enabled: false, strength: 0.12 });
    expect(normMalformed.adjustments.facial_details.flyaway_removal).toEqual({ enabled: true, strength: 0.15 });
    expect(normMalformed.adjustments.color.exposure).toBe(0);
  });

  it("reverts framing.lens_distortion back to undefined on undoSelectiveRecipeSync", () => {
    const before = fromPreset(FALLBACK_PRESETS[0]);
    delete before.adjustments.framing.lens_distortion;

    const source = fromPreset(FALLBACK_PRESETS[0]);
    source.adjustments.framing.lens_distortion = 24;

    const applied = syncRecipeFields(before, source, ["colorAndRegions"]);
    expect(applied.adjustments.framing.lens_distortion).toBe(24);

    const reverted = undoSelectiveRecipeSync(applied, before, ["colorAndRegions"], applied);
    expect(reverted.adjustments.framing.lens_distortion).toBeUndefined();
    expect("lens_distortion" in reverted.adjustments.framing).toBe(false);
  });

  it("falls back to backend when background_blur delta combines with upstream tone delta, while allowing standalone background_blur GPU delta", () => {
    const rendered = fromPreset(FALLBACK_PRESETS[0]);

    const blurOnly = structuredClone(rendered);
    blurOnly.adjustments.background_blur = 0.45;
    expect(computeDarkroomGpuDelta(blurOnly, rendered, { hasSemanticMask: true })).not.toBeNull();

    const blurAndExposure = structuredClone(blurOnly);
    blurAndExposure.adjustments.color.exposure = 1.0;
    expect(computeDarkroomGpuDelta(blurAndExposure, rendered, { hasSemanticMask: true })).toBeNull();
  });

  it("compares generative denoise dirty indicator against presetDefaults rather than hardcoded zero", () => {
    const presetBase = fromPreset(FALLBACK_PRESETS[0]);
    presetBase.adjustments.restore = {
      ...defaultRestoreSettings(),
      mode: "denoise",
      strength: 40,
    };

    const untouched = structuredClone(presetBase);
    expect(computeCategoryDirtyMap(untouched, presetBase, {}).generative).toBe(false);

    const edited = structuredClone(presetBase);
    edited.adjustments.restore = { ...presetBase.adjustments.restore!, strength: 65 };
    expect(computeCategoryDirtyMap(edited, presetBase, {}).generative).toBe(true);
  });

  it("does not mark untouched preset ColorGradingWheels as modified or has-edit", () => {
    const presetGrading = {
      ...defaultColorGrading(),
      shadows: { hue: 210, saturation: 18, luminance: -4 },
    };
    const html = renderToStaticMarkup(
      <ColorGradingWheels
        value={presetGrading}
        defaultValue={presetGrading}
        onChange={vi.fn()}
      />,
    );
    expect(html).not.toContain("is-modified");
    expect(html).not.toContain("has-edit");
  });

  it("renders LocalGradientOverlay cleanly for both gradient and non-gradient mask types without violating hook order", () => {
    const preview = {
      source_size: [1000, 1000],
    } as unknown as EditPreview;
    const framing: Framing = {
      rotation: 0,
      flip_horizontal: false,
      flip_vertical: false,
      aspect_ratio: "free",
      straighten_angle: 0,
      perspective_horizontal: 0,
      perspective_vertical: 0,
      crop_box: null,
    };
    const linearLayer = {
      ...createLocalLayer("layer-1", 0),
      mask_type: "linear_gradient" as const,
    };
    const brushLayer = {
      ...createLocalLayer("layer-2", 0),
      mask_type: "brush" as const,
    };

    const gradHtml = renderToStaticMarkup(
      <LocalGradientOverlay
        preview={preview}
        framing={framing}
        layer={linearLayer}
        showMask={true}
        suspended={false}
        onUpdateLayer={vi.fn()}
      />,
    );
    const brushHtml = renderToStaticMarkup(
      <LocalGradientOverlay
        preview={preview}
        framing={framing}
        layer={brushLayer}
        showMask={true}
        suspended={false}
        onUpdateLayer={vi.fn()}
      />,
    );
    expect(gradHtml).toContain("local-gradient-overlay");
    expect(brushHtml).toBe("");
  });

  it("stops reconnecting connectJobWebSocket when backend sends an error frame for an unknown job", () => {
    vi.useFakeTimers();
    const instances: FakeSocket[] = [];
    class FakeSocket {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      closed = false;
      constructor(public url: string) {
        instances.push(this);
      }
      close() {
        if (this.closed) return;
        this.closed = true;
        this.onclose?.();
      }
    }
    globalThis.WebSocket = FakeSocket as unknown as typeof WebSocket;

    const onUpdate = vi.fn();
    const onClose = vi.fn();
    connectJobWebSocket("missing-job-123", onUpdate, onClose);
    expect(instances).toHaveLength(1);

    instances[0].onopen?.();
    instances[0].onmessage?.({ data: JSON.stringify({ error: "Unknown job_id: missing-job-123" }) });
    vi.advanceTimersByTime(10000);

    expect(instances).toHaveLength(1);
    expect(onUpdate).not.toHaveBeenCalled();
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

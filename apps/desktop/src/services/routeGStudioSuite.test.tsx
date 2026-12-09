import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { FrequencySeparationControls } from "../components/FrequencySeparationControls";
import { DEFAULT_FREQ_SEP_STATE } from "../components/FrequencySeparationCanvas";
import { LocalBrushControls } from "../components/LocalBrushControls";
import { ManualDodgeBurnControls } from "../components/ManualDodgeBurnControls";
import { ManualRepairControls } from "../components/ManualRepairControls";
import { RelightGizmoOverlay } from "../components/RelightGizmoOverlay";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { createLocalLayer, SEMANTIC_LOCAL_MASK_SPECS } from "./local";
import {
  evaluateLocalSpatialOperatorsCpu,
  GAUSS5_BILINEAR_OFFSETS,
  GAUSS5_BILINEAR_WEIGHTS,
  GAUSS9_WEIGHTS,
  resolveLocalSpatialSigmas,
  resolveWebglUvStepForSigma,
} from "./localSpatialMath";
import { presetVirtualLights } from "./parameterRegistry";
import {
  encodePresetShareCode,
  fromPreset,
  normalizeRecipe,
  parsePresetShareCode,
} from "./recipes";
import {
  appendInterpolatedStrokePoint,
  compactStrokePressures,
  resolvePointerDynamics,
} from "./tabletBrush";
import type { EditPreview, Framing, RelightSettings } from "../types/api";

const MOCK_PREVIEW: EditPreview = {
  before: "data:image/png;base64,iVBORw0KGgo=",
  after: "data:image/png;base64,iVBORw0KGgo=",
  faces: 1,
  face_regions: [],
  bodies: 0,
  body_face_indices: [],
  source_size: [1600, 1200],
  framed_size: [1600, 1200],
  histogram: [],
  clothing_coverage: null,
  clothing_mask: null,
};

const MOCK_FRAMING: Framing = {
  rotation: 0,
  flip_horizontal: false,
  aspect_ratio: "original",
};

describe("Route G · G1 3D Dual-Source Relight", () => {
  it("normalizes dual virtual lights and keeps PC1 share codes backward compatible", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const { key, rim } = presetVirtualLights("studio_left");
    const customRecipe = normalizeRecipe({
      ...base,
      adjustments: {
        ...base.adjustments,
        relight: {
          preset: "custom",
          strength: 88,
          warmth: 12,
          shadow_lift: 18,
          preserve_background: 85,
          key_light: { ...key, x: 0.14, y: 0.22, z: 0.48, color_hex: "#ffaa5a" },
          rim_light: { ...rim, enabled: true, x: 0.88, y: 0.25, z: 0.34, color_hex: "#68b8ff" },
        },
      },
    });

    expect(customRecipe.adjustments.relight?.preset).toBe("custom");
    expect(customRecipe.adjustments.relight?.key_light?.color_hex).toBe("#FFAA5A");
    expect(customRecipe.adjustments.relight?.rim_light?.color_hex).toBe("#68B8FF");

    const code = encodePresetShareCode({
      name: "3D Studio Dual Light",
      category: "影棚质感",
      recipe: customRecipe,
    });
    expect(code.startsWith("PC1-")).toBe(true);
    const imported = parsePresetShareCode(code);
    const restored = normalizeRecipe(imported.recipe as Parameters<typeof normalizeRecipe>[0]);
    expect(restored.adjustments.relight?.preset).toBe("custom");
    expect(restored.adjustments.relight?.key_light?.x).toBeCloseTo(0.14, 3);
    expect(restored.adjustments.relight?.rim_light?.color_hex).toBe("#68B8FF");
  });

  it("renders interactive 3D dual-light gizmos with key & rim handles and cone beams", () => {
    const { key, rim } = presetVirtualLights("studio_left");
    const relight: RelightSettings = {
      preset: "custom",
      strength: 85,
      warmth: 0,
      shadow_lift: 10,
      preserve_background: 85,
      key_light: { ...key, enabled: true, intensity: 72 },
      rim_light: { ...rim, enabled: true, intensity: 48 },
    };

    const html = renderToStaticMarkup(
      <RelightGizmoOverlay
        preview={MOCK_PREVIEW}
        framing={MOCK_FRAMING}
        relight={relight}
        suspended={false}
        onUpdateRelight={vi.fn()}
      />,
    );

    expect(html).toContain("relight-gizmo-overlay");
    expect(html).toContain("拖拽定位 主光");
    expect(html).toContain("拖拽定位 轮廓/辅光");
    expect(html).toContain("主光");
    expect(html).toContain("轮廓");
  });
});

describe("Route G · G2 8-Class Semantic Local Masks 2.0 & Scale-Normalized Spatial Math", () => {
  it("exposes all 8 AI semantic local masks and 13 local tone/texture sliders in LocalBrushControls", () => {
    expect(SEMANTIC_LOCAL_MASK_SPECS).toHaveLength(8);
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const eyesLayer = createLocalLayer("local-eyes", 0, "eyes");
    const settings = {
      ...base.adjustments,
      local_adjustments: [eyesLayer],
    };

    const html = renderToStaticMarkup(
      <LocalBrushControls
        settings={settings}
        state={{
          layerId: eyesLayer.id,
          toolActive: true,
          showMask: true,
          brushRefine: true,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
          pressureSensitivity: 0.85,
        }}
        previewReady
        onState={vi.fn()}
        onChange={vi.fn()}
      />,
    );

    for (const spec of SEMANTIC_LOCAL_MASK_SPECS) {
      expect(html).toContain(spec.label);
    }
    expect(html).toContain("局部清晰度");
    expect(html).toContain("局部锐化");
    expect(html).toContain("局部去雾");
    expect(html).toContain("局部色相偏移");
    expect(html).toContain("白色色阶");
    expect(html).toContain("黑色色阶");
    expect(html).toContain("数位板压感灵敏度");
  });

  it("aligns physical spatial sigmas, bilinear 5-tap weights, and UV step across Fit vs 1:1 ROI", () => {
    const sum9 = GAUSS9_WEIGHTS.reduce((a, b) => a + b, 0);
    const sum5 = GAUSS5_BILINEAR_WEIGHTS.reduce((a, b) => a + b, 0);
    expect(sum9).toBeCloseTo(1, 6);
    expect(sum5).toBeCloseTo(1, 6);
    expect(GAUSS5_BILINEAR_OFFSETS[2]).toBe(0);
    expect(GAUSS5_BILINEAR_OFFSETS[0]).toBeCloseTo(-GAUSS5_BILINEAR_OFFSETS[4], 6);

    const sigmas = resolveLocalSpatialSigmas(4000, 3000);
    expect(sigmas.claritySigma).toBeCloseTo(12.0, 4);
    expect(sigmas.sharpnessSigma).toBeCloseTo(2.55, 4);
    expect(sigmas.dehazeSigma).toBeCloseTo(36.0, 4);

    // A 25%-wide 1:1 ROI tile must have 4x larger UV step so it spans identical physical pixels
    const fitStep = resolveWebglUvStepForSigma(sigmas.claritySigma, [4000, 3000], [0, 0, 1, 1]);
    const roiStep = resolveWebglUvStepForSigma(sigmas.claritySigma, [4000, 3000], [0.25, 0.25, 0.25, 0.25]);
    expect(roiStep[0]).toBeCloseTo(fitStep[0] * 4, 6);
    expect(roiStep[1]).toBeCloseTo(fitStep[1] * 4, 6);

    // CPU spatial evaluator runs cleanly and stays bounded in [0, 1]
    const w = 32;
    const h = 32;
    const rgb = new Float32Array(w * h * 3);
    for (let i = 0; i < w * h; i += 1) {
      rgb[i * 3] = 0.45 + 0.08 * Math.sin(i * 0.5);
      rgb[i * 3 + 1] = 0.42 + 0.06 * Math.cos(i * 0.4);
      rgb[i * 3 + 2] = 0.40;
    }
    const out = evaluateLocalSpatialOperatorsCpu(rgb, w, h, [w, h], {
      clarity: 0.4,
      sharpness: 0.35,
      dehaze: 0.25,
    });
    expect(out.length).toBe(rgb.length);
    for (let i = 0; i < out.length; i += 1) {
      expect(out[i]).toBeGreaterThanOrEqual(0);
      expect(out[i]).toBeLessThanOrEqual(1);
    }
  });
});

describe("Route G · G3 Wacom Stylus Pressure & Smooth Stroke Interpolation", () => {
  it("maps pen pressure & tilt smoothly while falling back to 1.0 for mouse", () => {
    const mouse = resolvePointerDynamics({ pointerType: "mouse", pressure: 0.5 }, 0.9);
    expect(mouse.isPen).toBe(false);
    expect(mouse.effectivePressure).toBe(1);

    const penLight = resolvePointerDynamics({ pointerType: "pen", pressure: 0.2, tiltX: 0, tiltY: 0 }, 0.9);
    const penHeavy = resolvePointerDynamics({ pointerType: "pen", pressure: 0.95, tiltX: 0, tiltY: 0 }, 0.9);
    const penTilted = resolvePointerDynamics({ pointerType: "pen", pressure: 0.95, tiltX: 45, tiltY: 30 }, 0.9);
    expect(penLight.isPen).toBe(true);
    expect(penLight.effectivePressure).toBeLessThan(0.35);
    expect(penHeavy.effectivePressure).toBeGreaterThan(0.85);
    expect(penTilted.effectivePressure).toBeLessThan(penHeavy.effectivePressure);
  });

  it("interpolates fast jumps cleanly and compacts constant-pressure mouse strokes", () => {
    const start = appendInterpolatedStrokePoint([], [], [0.1, 0.5], 0.2, { radiusNorm: 0.02 });
    const jumped = appendInterpolatedStrokePoint(
      start.points,
      start.pressures,
      [0.35, 0.5],
      0.95,
      { radiusNorm: 0.02 },
    );
    expect(jumped.points.length).toBeGreaterThan(6);
    expect(jumped.pressures.length).toBe(jumped.points.length);
    expect(jumped.pressures[0]).toBeCloseTo(0.2, 2);
    expect(jumped.pressures.at(-1)!).toBeCloseTo(0.95, 2);
    expect(compactStrokePressures(jumped.pressures, jumped.points.length)).toBeDefined();
    expect(compactStrokePressures([1, 1, 1], 3)).toBeUndefined();
  });

  it("exposes Wacom tablet pressure controls across Dodge&Burn, Frequency Separation, and Repair panels", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);

    const dbHtml = renderToStaticMarkup(
      <ManualDodgeBurnControls
        settings={base.adjustments}
        state={{
          active: true,
          mode: "dodge",
          range: "midtones",
          radius: 0.04,
          feather: 0.65,
          flow: 0.35,
          showOverlay: true,
          pressureSensitivity: 0.85,
        }}
        previewReady
        onState={vi.fn()}
        onUndo={vi.fn()}
        onClear={vi.fn()}
      />,
    );
    expect(dbHtml).toContain("数位板压感灵敏度");

    const fsHtml = renderToStaticMarkup(
      <FrequencySeparationControls
        settings={base.adjustments}
        state={{ ...DEFAULT_FREQ_SEP_STATE, active: true }}
        previewReady
        onState={vi.fn()}
        onUpdateConfig={vi.fn()}
        onUndoLow={vi.fn()}
        onUndoHigh={vi.fn()}
        onClearAll={vi.fn()}
      />,
    );
    expect(fsHtml).toContain("数位板压感灵敏度");

    const repairHtml = renderToStaticMarkup(
      <ManualRepairControls
        settings={base.adjustments}
        state={{
          tool: "protect",
          brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
          cloneSource: null,
          showMask: true,
          healEngine: "auto",
          pressureSensitivity: 0.85,
        }}
        previewReady
        faceCount={1}
        onState={vi.fn()}
        onUndo={vi.fn()}
        onClear={vi.fn()}
      />,
    );
    expect(repairHtml).toContain("数位板压感灵敏度");

    // Recipe normalization preserves optional per-point pressures on strokes
    const normalized = normalizeRecipe({
      ...base,
      adjustments: {
        ...base.adjustments,
        dodge_burn_strokes: [
          {
            mode: "dodge",
            radius: 0.04,
            feather: 0.5,
            flow: 0.6,
            range: "midtones",
            points: [[0.2, 0.5], [0.6, 0.5]],
            pressures: [0.25, 0.92],
          },
        ],
      },
    });
    expect(normalized.adjustments.dodge_burn_strokes?.[0].pressures).toEqual([0.25, 0.92]);
  });
});

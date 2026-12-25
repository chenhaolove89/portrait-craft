import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { LocalGradientOverlay } from "./LocalGradientOverlay";
import { ToneCurveEditor } from "./ToneCurveEditor";
import { ColorGradingWheels } from "./ColorGradingWheels";
import { normalizeCollaborationUrl } from "../services/collaboration";
import {
  buildBatchPayload,
  buildDeliveryPlan,
  sanitizeFilenameTemplate,
} from "../services/delivery";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import {
  normalizeFraming,
  toFramedPointUnclamped,
  toSourcePointUnclamped,
} from "../services/framing";
import { createLocalLayer } from "../services/local";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  materializeSlotIntoRecipe,
  parsePresetV2Json,
  reconcileManualEdit,
} from "../services/presetStack";
import { projectWorkspaceToAppInitialState } from "../services/projectWorkspaceAdapter";
import {
  defaultColorGrading,
  defaultDefringe,
  defaultRelightSettings,
  fromPreset,
  setFaceStrength,
} from "../services/recipes";
import {
  computeFitScale,
  computeMinCustomScale,
  resolveEffectiveScale,
} from "../services/viewport";
import { computeDarkroomGpuDelta } from "../services/webglDarkroom";
import { parseXmpPresetToRecipe } from "../services/xmpPresetImporter";
import type { EditPreview, PresetV2 } from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

describe("Strict Audit Round 2 regression tests", () => {
  it("guards presetStack against non-finite payload numbers, enforces child_safe on modifiers, and reconciles defringe hue bounds & relight clears", () => {
    const baseRecipe = fromPreset(FALLBACK_PRESETS[0]);
    const childSafeBase = fromPreset(
      FALLBACK_PRESETS.find((p) => p.name === "child_safe") ?? {
        ...FALLBACK_PRESETS[0],
        name: "child_safe",
      },
    );
    const presetTemplate = parsePresetV2Json(JSON.stringify({
      schema: "portrait-craft.preset",
      version: 2,
      name: "Template",
      scopes: ["scene.tone_color"],
      payload: { strengths: {}, adjustments: {} },
    }));

    // 1) Non-finite numbers in a malformed preset must not propagate NaN into recipe
    const corruptScene: PresetV2 = {
      ...presetTemplate,
      id: "r2:corrupt:scene",
      name: "Corrupt Numbers",
      kind: "scene",
      scopes: ["scene.tone_color"],
      payload: {
        strengths: {},
        adjustments: {
          color: {
            ...baseRecipe.adjustments.color,
            exposure: Number.NaN,
            contrast: Number.POSITIVE_INFINITY,
            curve: [0, Number.NaN, 0.5, 0.75, 1],
          },
        },
      },
    };
    const appliedCorrupt = applyPresetV2ToRecipe(
      baseRecipe,
      createEmptyPresetStack(),
      corruptScene,
      {},
    );
    expect(Number.isFinite(appliedCorrupt.recipe.adjustments.color.exposure)).toBe(true);
    expect(Number.isFinite(appliedCorrupt.recipe.adjustments.color.contrast)).toBe(true);
    expect(appliedCorrupt.recipe.adjustments.color.curve.every(Number.isFinite)).toBe(true);

    // 2) Modifier preset with portrait scopes applied on child_safe base must keep child_safe lock
    const modifierPreset: PresetV2 = {
      ...presetTemplate,
      id: "r2:modifier:portrait",
      name: "Soft Modifier",
      kind: "modifier",
      scopes: ["portrait.face_reshape", "portrait.skin", "scene.tone_color"],
      payload: {
        strengths: {
          allow_face_reshape: true,
          allow_body_reshape: true,
          allow_liquify: true,
          smooth_face_contour: 0.8,
          skin_smoothing: 0.95,
        },
        adjustments: {
          color: { ...baseRecipe.adjustments.color, exposure: 0.4 },
        },
      },
    };
    const appliedModifier = applyPresetV2ToRecipe(
      childSafeBase,
      createEmptyPresetStack(),
      modifierPreset,
      {},
    );
    expect(appliedModifier.recipe.preset).toBe("child_safe");
    expect(appliedModifier.recipe.strength_overrides.allow_face_reshape).toBe(false);
    expect(appliedModifier.recipe.strength_overrides.allow_body_reshape).toBe(false);
    expect(appliedModifier.recipe.strength_overrides.allow_liquify).toBe(false);
    expect(appliedModifier.recipe.strength_overrides.smooth_face_contour).toBe(0);
    expect(appliedModifier.recipe.strength_overrides.skin_smoothing).toBeLessThanOrEqual(0.45);

    // 3) Defringe hue bounds & relight ambient_dim/shadow_contrast/nullable lights round-trip
    const defringeAndRelight: PresetV2 = {
      ...presetTemplate,
      id: "r2:scene:optics_relight",
      name: "Optics + Relight",
      kind: "scene",
      scopes: ["scene.hsl_grading", "scene.lighting_backdrop"],
      payload: {
        strengths: {},
        adjustments: {
          defringe: {
            ...defaultDefringe(),
            purple_amount: 60,
            purple_hue_low: 250,
            purple_hue_high: 315,
            green_amount: 40,
            green_hue_low: 80,
            green_hue_high: 160,
          },
          relight: {
            ...defaultRelightSettings(),
            preset: "custom",
            strength: 80,
            ambient_dim: 40,
            shadow_contrast: 30,
            key_light: {
              enabled: true,
              x: 0.25,
              y: 0.3,
              z: 0.7,
              intensity: 85,
              cone_angle: 50,
              falloff: 45,
              warmth: 10,
              tint: 0,
              color_hex: "#FFF4E6",
              modifier: "softbox",
            },
            rim_light: {
              enabled: true,
              x: 0.85,
              y: 0.2,
              z: 0.6,
              intensity: 50,
              cone_angle: 35,
              falloff: 55,
              warmth: -8,
              tint: 0,
              color_hex: "#DCEBFF",
              modifier: "strip_rim",
            },
          },
        },
      },
    };
    const appliedOptics = applyPresetV2ToRecipe(
      baseRecipe,
      createEmptyPresetStack(),
      defringeAndRelight,
      {},
    );
    expect(appliedOptics.recipe.adjustments.defringe?.purple_hue_low).toBe(250);
    expect(appliedOptics.recipe.adjustments.defringe?.green_hue_high).toBe(160);
    expect(appliedOptics.recipe.adjustments.relight?.ambient_dim).toBe(40);
    expect(appliedOptics.recipe.adjustments.relight?.shadow_contrast).toBe(30);
    expect(appliedOptics.recipe.adjustments.relight?.key_light?.intensity).toBe(85);

    const clearedRelight = structuredClone(appliedOptics.recipe);
    clearedRelight.adjustments.defringe = {
      ...clearedRelight.adjustments.defringe!,
      purple_hue_low: 235,
      green_hue_high: 175,
    };
    clearedRelight.adjustments.relight = {
      ...clearedRelight.adjustments.relight!,
      preset: "softbox_key",
      ambient_dim: 15,
      shadow_contrast: 10,
      key_light: null,
      rim_light: null,
    };
    const reconciled = reconcileManualEdit(appliedOptics.recipe, clearedRelight, appliedOptics.stack);
    const remat = materializeSlotIntoRecipe(baseRecipe, reconciled.scene!);
    expect(remat.adjustments.defringe?.purple_hue_low).toBe(235);
    expect(remat.adjustments.defringe?.green_hue_high).toBe(175);
    expect(remat.adjustments.relight?.preset).toBe("softbox_key");
    expect(remat.adjustments.relight?.ambient_dim).toBe(15);
    expect(remat.adjustments.relight?.shadow_contrast).toBe(10);
    expect(remat.adjustments.relight?.key_light).toBeUndefined();
    expect(remat.adjustments.relight?.rim_light).toBeUndefined();
  });

  it("safely decodes out-of-range and surrogate XML numeric entities in XMP presets without throwing RangeError", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const xmp = `<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
      crs:Exposure2012="+0.50"
      crs:Contrast2012="+10">
      <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Safe &#x110000; &#xD800; &#99999999; &#x4E2D;&#x6587;</rdf:li></rdf:Alt></crs:Name>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>`;
    const parsed = parseXmpPresetToRecipe(xmp, base, "corrupt.xmp");
    expect(parsed.name).toContain("中文");
    expect(parsed.recipe.adjustments.color.exposure).toBeCloseTo(0.5, 2);
  });

  it("allows IPv6 loopback http://[::1] in collaboration URLs while rejecting non-loopback HTTP", () => {
    expect(normalizeCollaborationUrl("http://[::1]:8765/collab/")).toBe("http://[::1]:8765/collab");
    expect(normalizeCollaborationUrl("https://studio.example.com/")).toBe("https://studio.example.com");
    expect(() => normalizeCollaborationUrl("http://192.168.1.20:8765")).toThrow();
  });

  it("sanitizes corrupted persisted project photo histories and clamps out-of-range index", () => {
    const project = {
      id: "proj-1",
      name: "Test Project",
      default_presets: { legacy_preset: "studio_portrait" },
    } as unknown as ProjectSummary;
    const ws = {
      project_id: "proj-1",
      updated_at: "2026-12-18T00:00:00Z",
      photos: {
        "/photos/a.jpg": {
          source_path: "/photos/a.jpg",
          filename: "a.jpg",
          recipe: { preset: "studio_portrait" },
          history: {
            index: 999,
            entries: [
              null,
              { id: "h1", label: "初修", recipe: { adjustments: { color: { exposure: 0.7 } } } },
              { id: "", label: "", recipe: "not-an-object", virtual_copy_id: "vc_2" },
            ],
          },
          updated_at: "2026-12-18T00:00:00Z",
        },
        "/photos/b.jpg": {
          source_path: "/photos/b.jpg",
          filename: "b.jpg",
          recipe: {},
          history: {
            index: -10,
            entries: [{ id: "h0", label: "原图", recipe: {} }],
          },
          updated_at: "2026-12-18T00:00:00Z",
        },
      },
    } as unknown as ProjectWorkspaceState;

    const hydrated = projectWorkspaceToAppInitialState(project, ws);
    const histA = hydrated.workspace.histories["/photos/a.jpg"];
    expect(histA.entries).toHaveLength(2);
    expect(histA.index).toBe(1);
    expect(histA.entries[0].recipe.adjustments.color.exposure).toBeCloseTo(0.7, 3);
    expect(histA.entries[1].recipe.adjustments.framing).toBeDefined();
    expect(histA.entries[1].virtual_copy_id).toBe("vc_2");

    const histB = hydrated.workspace.histories["/photos/b.jpg"];
    expect(histB.index).toBe(0);
  });

  it("keeps lens distortion inverse mapping monotonic at +100 for extreme corner coordinates", () => {
    const framing = normalizeFraming({ lens_distortion: 100 });
    const size: [number, number] = [3000, 2000];
    const cornerFramed = toFramedPointUnclamped([0.02, 0.02], size, framing);
    expect(Number.isFinite(cornerFramed[0])).toBe(true);
    expect(Number.isFinite(cornerFramed[1])).toBe(true);
    // Must stay near top-left corner, never jump to image center (0.5, 0.5)
    expect(cornerFramed[0]).toBeLessThan(0.2);
    expect(cornerFramed[1]).toBeLessThan(0.2);

    const midFramed = toFramedPointUnclamped([0.2, 0.2], size, framing);
    const roundTrip = toSourcePointUnclamped(midFramed, size, framing);
    expect(roundTrip[0]).toBeCloseTo(0.2, 2);
    expect(roundTrip[1]).toBeCloseTo(0.2, 2);
  });

  it("allows custom zoom below 8% on ultra-high-resolution photos without snapping upward", () => {
    const hugePhoto: readonly [number, number] = [9504, 6336];
    const stage = { width: 900, height: 600 };
    const fit = computeFitScale(hugePhoto, stage);
    const minScale = computeMinCustomScale(hugePhoto, stage);
    expect(fit).toBeLessThan(0.1);
    expect(minScale).toBeLessThanOrEqual(fit * 0.5 + 1e-6);
    const customZoom = fit * 0.7;
    const effective = resolveEffectiveScale("custom", customZoom, hugePhoto, stage);
    expect(effective).toBeCloseTo(customZoom, 5);
  });

  it("invalidates local WebGL GPU delta when interactive_prompt changes and suppresses zero local delta", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const layer = createLocalLayer("loc-1", 0, "interactive_ai");
    layer.interactive_prompt = { points: [[0.5, 0.5]], labels: [1], box: null };
    const r1 = structuredClone(base);
    r1.adjustments.local_adjustments = [layer];

    // Zero delta on identical layer returns null (no pointless GPU draw)
    expect(computeDarkroomGpuDelta(r1, structuredClone(r1))).toBeNull();

    // Changing interactive_prompt with a tone edit must not reuse stale GPU mask
    const r2 = structuredClone(r1);
    r2.adjustments.local_adjustments[0].adjustments.exposure = 0.5;
    r2.adjustments.local_adjustments[0].interactive_prompt = {
      points: [[0.2, 0.2]],
      labels: [1],
      box: null,
    };
    expect(computeDarkroomGpuDelta(r1, r2)).toBeNull();
  });

  it("sanitizes blank filename_template pattern and decimal seq_start across delivery plan and batch payload", () => {
    const clean = sanitizeFilenameTemplate({
      enabled: true,
      pattern: "   ",
      seq_start: 3.9,
      date_str: "20261218",
    });
    expect(clean.pattern).toBe("{orig}");
    expect(clean.seq_start).toBe(3);

    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    recipe.filename_template = {
      enabled: true,
      pattern: "  ",
      seq_start: 12.7,
    };
    const plan = buildDeliveryPlan(
      [{ path: "/photos/01.jpg", filename: "01.jpg", is_raw: false }],
      {},
      {},
      recipe,
      "all",
    );
    expect(plan.items[0].recipe.filename_template?.pattern).toBe("{orig}");
    expect(plan.items[0].recipe.filename_template?.seq_start).toBe(12);

    const payload = buildBatchPayload({
      importScope: "folder",
      inputDir: "/photos",
      images: [{ path: "/photos/01.jpg" }],
      outputDir: "/out",
      recipe,
      computeMode: "local",
      recursive: false,
    });
    expect(payload.filename_template?.pattern).toBe("{orig}");
    expect(payload.filename_template?.seq_start).toBe(12);
  });

  it("computes InspectorCategoryRail dirty flags accurately against presetDefaults and scopes face_edits by category", () => {
    const defaults = fromPreset(FALLBACK_PRESETS[0]);
    defaults.adjustments.color_grading = {
      ...defaultColorGrading(),
      shadows: { hue: 210, saturation: 25, luminance: -4 },
    };
    defaults.adjustments.relight = { ...defaultRelightSettings(), preset: "softbox_key", strength: 55 };

    // Exact preset defaults must NOT be marked dirty
    const cleanMap = computeCategoryDirtyMap(structuredClone(defaults), defaults, {});
    expect(cleanMap.color).toBe(false);
    expect(cleanMap.portrait).toBe(false);
    expect(cleanMap.makeup).toBe(false);
    expect(cleanMap.clothing).toBe(false);

    // Enabling a facial_details module marks portrait dirty
    const withFacial = structuredClone(defaults);
    withFacial.adjustments.facial_details.teeth_whitening.enabled = true;
    expect(computeCategoryDirtyMap(withFacial, defaults, {}).portrait).toBe(true);

    // Makeup-only face_edit marks makeup dirty, NOT portrait
    const withMakeupFace = setFaceStrength(
      setFaceStrength(structuredClone(defaults), 0, "lipstick", 0.35),
      0,
      "lipstick_shade",
      "crimson",
    );
    const makeupMap = computeCategoryDirtyMap(withMakeupFace, defaults, {});
    expect(makeupMap.makeup).toBe(true);
    expect(makeupMap.portrait).toBe(false);

    // Clothing-only face_edit marks clothing dirty, NOT portrait
    const withClothingFace = setFaceStrength(structuredClone(defaults), 0, "clothing_dewrinkle", 0.5);
    const clothingMap = computeCategoryDirtyMap(withClothingFace, defaults, {});
    expect(clothingMap.clothing).toBe(true);
    expect(clothingMap.portrait).toBe(false);
  });

  it("renders pixel-space affine matrix for rotated radial gradient on non-square image and renders curve/wheels cleanly", () => {
    const layer = createLocalLayer("rad-1", 0, "radial_gradient");
    layer.radial_gradient = {
      center: [0.5, 0.5],
      radii: [0.25, 0.15],
      feather: 0.4,
      angle: 30,
    };
    const preview = {
      source_size: [1600, 800],
      preview_size: [1600, 800],
    } as unknown as EditPreview;
    const html = renderToStaticMarkup(
      <LocalGradientOverlay
        layer={layer}
        preview={preview}
        framing={normalizeFraming({})}
        showMask={false}
        suspended={false}
        onUpdateLayer={vi.fn()}
      />,
    );
    expect(html).toContain("matrix(");

    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const curveHtml = renderToStaticMarkup(
      <ToneCurveEditor
        color={recipe.adjustments.color}
        defaultColor={recipe.adjustments.color}
        onChange={vi.fn()}
      />,
    );
    expect(curveHtml).toContain("RGB 影调曲线编辑器");

    const wheelHtml = renderToStaticMarkup(
      <ColorGradingWheels value={defaultColorGrading()} onChange={vi.fn()} />,
    );
    expect(wheelHtml).toContain("颜色分级三色轮");
  });
});

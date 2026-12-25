import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { evaluatePchipCurve } from "./ToneCurveEditor";
import { DarkroomAiEnhancePanels } from "./workbench/DarkroomAiEnhancePanels";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { PortraitRetouchSections } from "./workbench/PortraitRetouchSections";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import {
  applyPresetV2ToRecipe,
  clearPresetSlot,
  createEmptyPresetStack,
  isPortraitDomainNeutral,
  isRecipeUnretouched,
  neutralizeUntouchedPortraitScopes,
  reconcileManualEdit,
  setPresetSlotStrength,
  togglePresetSlotEnabled,
} from "../services/presetStack";
import {
  createNeutralRecipe,
  defaultRelightSettings,
  defaultRestoreSettings,
  fromPreset,
  setFaceStrength,
} from "../services/recipes";
import { syncRecipeFields, undoSelectiveRecipeSync } from "../services/recipeSync";
import { buildPchipCurveLut } from "../services/webglDarkroom";
import type { PresetV2, ToneCurve } from "../types/api";

function makePresetV2(
  overrides: Partial<PresetV2> & Pick<PresetV2, "id" | "kind" | "name" | "scopes" | "payload">,
): PresetV2 {
  const now = "2026-12-21T00:00:00Z";
  return {
    schema: "portrait-craft.preset",
    version: 2,
    category: "测试",
    tags: [],
    description: "",
    builtin: false,
    favorite: false,
    author: { name: "Test", license: "CC0-1.0" },
    origin: { source: "native" },
    default_strength: 1,
    child_safe: false,
    created_at: now,
    updated_at: now,
    ...overrides,
  };
}

describe("Strict Audit Round 17 regressions", () => {
  it("preserves manual restore strength on mute and scales face_restore_strength proportionally from neutral 0", () => {
    const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const restorePreset = makePresetV2({
      id: "scene:restore-r17",
      kind: "scene",
      name: "Restore R17",
      scopes: ["scene.detail_effects"],
      payload: {
        strengths: {},
        adjustments: {
          restore: {
            ...defaultRestoreSettings(),
            mode: "denoise",
            strength: 40,
            face_restore_enabled: true,
            face_restore_strength: 30,
          },
        },
      },
    });
    const applied = applyPresetV2ToRecipe(neutral, createEmptyPresetStack(), restorePreset);

    // Proportional scaling of face_restore_strength (no inversion around 65)
    const lowered = setPresetSlotStrength(applied.recipe, applied.stack, "scene", 0.5);
    expect(lowered.recipe.adjustments.restore?.face_restore_strength).toBeCloseTo(15, 1);
    const boosted = setPresetSlotStrength(applied.recipe, applied.stack, "scene", 1.5);
    expect(boosted.recipe.adjustments.restore?.face_restore_strength).toBeCloseTo(45, 1);

    // Manual restore.strength (+30) and face_restore_strength (+25) survive slot mute
    const edited = structuredClone(applied.recipe);
    edited.adjustments.restore = {
      ...edited.adjustments.restore!,
      strength: 70,
      face_restore_strength: 55,
    };
    const reconciled = reconcileManualEdit(applied.recipe, edited, applied.stack);
    const muted = togglePresetSlotEnabled(edited, reconciled, "scene", false);
    expect(muted.recipe.adjustments.restore?.mode).toBe("denoise");
    expect(muted.recipe.adjustments.restore?.strength).toBeCloseTo(30, 1);
    expect(muted.recipe.adjustments.restore?.face_restore_enabled).toBe(true);
    expect(muted.recipe.adjustments.restore?.face_restore_strength).toBeCloseTo(25, 1);
  });

  it("preserves manual scene edits when applying a Portrait-only V2 preset from a neutral empty stack", () => {
    const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const graded = structuredClone(neutral);
    graded.adjustments.color.exposure = 0.65;
    graded.adjustments.color.contrast = 0.22;
    graded.adjustments.vignette_amount = -24;
    graded.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "warm_sunset",
      strength: 55,
    };

    const portraitPreset = makePresetV2({
      id: "portrait:clean-skin-r17",
      kind: "portrait",
      name: "清透肤质",
      scopes: ["portrait.skin"],
      payload: {
        strengths: { skin_smoothing: 0.32, skin_whitening: 0.24 },
        adjustments: {},
      },
    });

    const applied = applyPresetV2ToRecipe(graded, createEmptyPresetStack(), portraitPreset);
    expect(applied.recipe.strength_overrides.skin_smoothing).toBeCloseTo(0.32, 4);
    expect(applied.recipe.adjustments.color.exposure).toBeCloseTo(0.65, 4);
    expect(applied.recipe.adjustments.color.contrast).toBeCloseTo(0.22, 4);
    expect(applied.recipe.adjustments.vignette_amount).toBe(-24);
    expect(applied.recipe.adjustments.relight?.preset).toBe("warm_sunset");
    expect(applied.recipe.adjustments.relight?.strength).toBe(55);
  });

  it("keeps double_chin_removal exclusively in portrait.wrinkle_detail without face_reshape cross-scope wiping", () => {
    const commercial = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "commercial_portrait")!);
    expect(commercial.strength_overrides.double_chin_removal).toBeCloseTo(0.28, 4);

    // Disabling allow_face_reshape must NOT wipe double_chin_removal from baseline
    const toggledOff = structuredClone(commercial);
    toggledOff.strength_overrides.allow_face_reshape = false;
    const adjustedBaseline = neutralizeUntouchedPortraitScopes(commercial, toggledOff);
    expect(adjustedBaseline.strength_overrides.double_chin_removal).toBeCloseTo(0.28, 4);

    // Applying a face_reshape-only V2 preset, adding manual double_chin_removal, and clearing the slot must NOT wipe double_chin_removal
    const neutral = createNeutralRecipe(commercial);
    const reshapeOnlyPreset = makePresetV2({
      id: "portrait:jaw-only-r17",
      kind: "portrait",
      name: "仅收下颌",
      scopes: ["portrait.face_reshape"],
      payload: {
        strengths: { allow_face_reshape: true, jaw_slim: 0.35 },
        adjustments: {},
      },
    });
    const applied = applyPresetV2ToRecipe(neutral, createEmptyPresetStack(), reshapeOnlyPreset);
    const withChin = structuredClone(applied.recipe);
    withChin.strength_overrides.double_chin_removal = 0.5;
    const cleared = clearPresetSlot(withChin, applied.stack, "portrait");
    expect(cleared.recipe.strength_overrides.double_chin_removal).toBeCloseTo(0.5, 4);
  });

  it("aligns ToneCurveEditor evaluatePchipCurve with WebGL2/backend buildPchipCurveLut", () => {
    const curves: ToneCurve[] = [
      [0, 0.15, 0.5, 0.85, 1],
      [0.1, 0.22, 0.52, 0.82, 0.95],
      [0, 0.6, 0.5, 0.75, 1],
    ];
    for (const curve of curves) {
      const uiPts = evaluatePchipCurve(curve, 255);
      const gpuLut = buildPchipCurveLut(curve, 256);
      for (let i = 0; i < 256; i += 1) {
        expect(uiPts[i][1]).toBeCloseTo(gpuLut[i], 5);
      }
    }
  });

  it("gates restore.detail_preserve dirty status and UI slider strictly on denoise mode", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const deblurDefault = structuredClone(base);
    deblurDefault.adjustments.restore = {
      ...defaultRestoreSettings(),
      mode: "deblur",
      strength: 60,
      detail_preserve: 35,
    };
    const deblurChanged = structuredClone(deblurDefault);
    deblurChanged.adjustments.restore!.detail_preserve = 85;
    expect(computeCategoryDirtyMap(deblurChanged, deblurDefault, {}).color).toBe(false);

    const denoiseDefault = structuredClone(deblurDefault);
    denoiseDefault.adjustments.restore!.mode = "denoise";
    const denoiseChanged = structuredClone(denoiseDefault);
    denoiseChanged.adjustments.restore!.detail_preserve = 85;
    expect(computeCategoryDirtyMap(denoiseChanged, denoiseDefault, {}).color).toBe(true);

    const htmlDeblur = renderToStaticMarkup(
      <DarkroomAiEnhancePanels
        recipe={deblurDefault}
        presetDefaults={base}
        acceleration={null}
        onChange={vi.fn()}
        relightGizmoVisible={false}
        onToggleRelightGizmo={vi.fn()}
      />,
    );
    const detailPreserveBlock = htmlDeblur.slice(
      htmlDeblur.indexOf("皮肤微颗粒保护"),
      htmlDeblur.indexOf("模糊人脸清晰化"),
    );
    expect(detailPreserveBlock).toContain("disabled");
  });

  it("ignores inert, equal-to-global, child-safe-clamped, and reshape-gated face_edits across unretouched, dirty dot, and face badge", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));

    // 1. Equal-to-global face edit (skin_smoothing: 0 when global is 0)
    const equalGlobal = setFaceStrength(base, 0, "skin_smoothing", 0);
    expect(isRecipeUnretouched(equalGlobal)).toBe(true);
    expect(isPortraitDomainNeutral(equalGlobal)).toBe(true);
    expect(computeCategoryDirtyMap(equalGlobal, base, {}).portrait).toBe(false);

    // 2. Reshape-gated face edit (jaw_slim: 0.35 while allow_face_reshape: false)
    const gatedWarp = setFaceStrength(base, 0, "jaw_slim", 0.35);
    expect(isRecipeUnretouched(gatedWarp)).toBe(true);
    expect(isPortraitDomainNeutral(gatedWarp)).toBe(true);
    expect(computeCategoryDirtyMap(gatedWarp, base, {}).portrait).toBe(false);

    const htmlGated = renderToStaticMarkup(
      <PortraitRetouchSections
        activeCategory="all"
        recipe={gatedWarp}
        presetDefaults={base}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady={true}
        faceRegions={[{ face_index: 0, x: 0.2, y: 0.2, width: 0.2, height: 0.2 }]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={0}
        geometryAvailable={true}
        onSelectFace={vi.fn()}
      />,
    );
    expect(htmlGated).not.toContain("· 独立");
    expect(htmlGated).not.toContain("恢复全局参数");

    // 3. Genuine active per-face override (skin_smoothing: 0.4 when global is 0)
    const activeFace = setFaceStrength(base, 0, "skin_smoothing", 0.4);
    expect(isRecipeUnretouched(activeFace)).toBe(false);
    expect(isPortraitDomainNeutral(activeFace)).toBe(false);
    expect(computeCategoryDirtyMap(activeFace, base, {}).portrait).toBe(true);

    const htmlActive = renderToStaticMarkup(
      <PortraitRetouchSections
        activeCategory="all"
        recipe={activeFace}
        presetDefaults={base}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady={true}
        faceRegions={[{ face_index: 0, x: 0.2, y: 0.2, width: 0.2, height: 0.2 }]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={0}
        geometryAvailable={true}
        onSelectFace={vi.fn()}
      />,
    );
    expect(htmlActive).toContain("· 独立");
    expect(htmlActive).toContain("恢复全局参数");
  });

  it("selectively reverts untouched identity-matched face_edits during undoSelectiveRecipeSync even after follow-up edits on another face", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const source = structuredClone(base);
    source.face_edits = [
      { face_index: 0, overrides: { skin_whitening: 0.8, jaw_slim: 0.4 } },
      { face_index: 1, overrides: { skin_whitening: 0.25, eye_bag_removal: 0.3 } },
    ];
    const targetBefore = structuredClone(base);
    const applied = syncRecipeFields(targetBefore, source, [], undefined, {
      matchFaceByIdentity: true,
      sourceFaceIdentities: [
        { face_index: 0, person_id: "person-a" },
        { face_index: 1, person_id: "person-b" },
      ],
      targetFaceIdentities: [
        { face_index: 0, person_id: "person-b" },
        { face_index: 1, person_id: "person-a" },
      ],
    });
    expect(applied.face_edits).toEqual([
      { face_index: 0, overrides: { skin_whitening: 0.25, eye_bag_removal: 0.3 } },
      { face_index: 1, overrides: { skin_whitening: 0.8, jaw_slim: 0.4 } },
    ]);

    // User makes follow-up edits on Face 0 only (changes skin_whitening to 0.30, adds blemish_removal: 0.5)
    const active = structuredClone(applied);
    active.face_edits[0].overrides.skin_whitening = 0.3;
    active.face_edits[0].overrides.blemish_removal = 0.5;

    const undone = undoSelectiveRecipeSync(active, targetBefore, [], applied, {
      matchFaceByIdentity: true,
    });
    // Untouched Face 1 is fully reverted, untouched eye_bag_removal on Face 0 is reverted,
    // while user's manual follow-up edits on Face 0 are preserved!
    expect(undone.face_edits).toEqual([
      { face_index: 0, overrides: { skin_whitening: 0.3, blemish_removal: 0.5 } },
    ]);
  });
});

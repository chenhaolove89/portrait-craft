import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { DeliveryWatermarkNamingCard } from "./DeliveryWatermarkNamingCard";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { normalizeRetouchStrengths } from "../services/parameterRegistry";
import { applyPresetV2ToRecipe, createEmptyPresetStack } from "../services/presetStack";
import { projectWorkspaceToAppInitialState } from "../services/projectWorkspaceAdapter";
import {
  defaultRelightSettings,
  defaultWatermarkSettings,
  fromPreset,
  normalizeRecipe,
} from "../services/recipes";
import { syncRecipeFields, undoSelectiveRecipeSync } from "../services/recipeSync";
import type { PresetV2, WorkbenchRecipe } from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

describe("Strict Audit Round 7 regression tests", () => {
  it("heals child_safe preset & caps when loading a workspace whose portrait V2 slot is childSafe and prefers canonical project.output_dir", () => {
    const adultRecipe = fromPreset(FALLBACK_PRESETS[0]);
    adultRecipe.preset = "natural_family";
    adultRecipe.strength_overrides.allow_liquify = true;
    adultRecipe.strength_overrides.allow_face_reshape = true;
    adultRecipe.strength_overrides.smooth_face_contour = 0.8;
    adultRecipe.strength_overrides.skin_smoothing = 0.72;

    const project: ProjectSummary = {
      project_id: "proj_r7_child",
      project_name: "儿童外景",
      input_dir: "D:/shoot",
      output_dir: "D:/canonical_exports",
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
      versions: [],
    };
    const ws: ProjectWorkspaceState = {
      schema_version: 1,
      project_id: "proj_r7_child",
      input_dir: "D:/shoot",
      source_dirs: ["D:/shoot"],
      output_dir: "D:/stale_exports",
      compute_mode: "hybrid",
      selected_path: "D:/shoot/kid.jpg",
      import_scope: "folder",
      photos: {
        "d:/shoot/kid.jpg": {
          source_path: "D:/shoot/kid.jpg",
          filename: "kid.jpg",
          origin: "local_folder",
          recipe: adultRecipe as unknown as Record<string, unknown>,
          preset_stack: {
            portrait: {
              presetId: "p_child",
              name: "儿童柔护",
              kind: "portrait",
              scopes: ["portrait.skin"],
              strength: 1,
              enabled: true,
              childSafe: true,
              baseline: { strengths: {}, adjustments: {} },
              manualDelta: {},
              modified: false,
            },
            scene: null,
          },
          culling: {},
        },
      },
      offline_paths: [],
      updated_at: "2026-12-18T00:00:00Z",
    };

    const hydrated = projectWorkspaceToAppInitialState(project, ws);
    expect(hydrated.workspace.output_dir).toBe("D:/canonical_exports");
    const restored = hydrated.workspace.histories["D:/shoot/kid.jpg"]?.entries[0]?.recipe;
    expect(restored).toBeDefined();
    expect(restored?.preset).toBe("child_safe");
    expect(restored?.strength_overrides.allow_liquify).toBe(false);
    expect(restored?.strength_overrides.allow_face_reshape).toBe(false);
    expect(restored?.strength_overrides.smooth_face_contour).toBe(0);
    expect(restored?.strength_overrides.skin_smoothing).toBeLessThanOrEqual(0.35);
  });

  it("merges modifier presets sparsely without zeroing unrelated parameters in the same scope", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    base.adjustments.color.exposure = 0.75;
    base.adjustments.color.contrast = 0.25;
    base.adjustments.color.temperature = 0.3;
    base.strength_overrides.skin_smoothing = 0.45;
    base.strength_overrides.blemish_removal = 0.55;

    const curveModifier: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "mod-acv-curve",
      name: "柔和 S 曲线",
      kind: "modifier",
      category: "曲线微调",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "tester" },
      origin: { source: "native" },
      child_safe: false,
      scopes: ["scene.tone_color"],
      default_strength: 1,
      payload: {
        strengths: {},
        adjustments: {
          color: {
            curve: [0, 0.22, 0.54, 0.78, 1],
          },
        },
      },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };

    const result = applyPresetV2ToRecipe(base, createEmptyPresetStack(), curveModifier);
    expect(result.recipe.adjustments.color.exposure).toBeCloseTo(0.75, 4);
    expect(result.recipe.adjustments.color.contrast).toBeCloseTo(0.25, 4);
    expect(result.recipe.adjustments.color.temperature).toBeCloseTo(0.3, 4);
    expect(result.recipe.adjustments.color.curve[2]).toBeCloseTo(0.54, 4);
    expect(result.recipe.strength_overrides.skin_smoothing).toBeCloseTo(0.45, 4);
    expect(result.recipe.strength_overrides.blemish_removal).toBeCloseTo(0.55, 4);
  });

  it("strictly strips unknown keys and clamps out-of-range scalars in normalizeRecipe & normalizeRetouchStrengths", () => {
    const cleanedStrengths = normalizeRetouchStrengths({
      skin_smoothing: 0.4,
      unknown_extra_key: 0.99,
    } as Record<string, number | boolean>);
    expect("unknown_extra_key" in cleanedStrengths).toBe(false);

    const base = fromPreset(FALLBACK_PRESETS[0]);
    const malformed = structuredClone(base) as unknown as Record<string, unknown>;
    malformed.export_quality = 999;
    malformed.export_max_edge = 50;
    const adj = malformed.adjustments as Record<string, unknown>;
    adj.forbid_me_extra = "should_be_stripped";
    adj.background_blur = 3.5;
    adj.ai_skin = 150;
    adj.lut = { asset_id: "not-a-sha256", strength: 2.5 };
    const color = adj.color as Record<string, unknown>;
    color.exposure = 12;
    color.gamma = 0.01;
    color.black_point = 0.9;
    color.white_point = 0.1;
    color.hsl = {
      red: { hue: 99, saturation: -9, lightness: 5 },
      not_a_hue: { hue: 10, saturation: 0.5, lightness: 0.5 },
    };

    const normalized = normalizeRecipe(malformed as unknown as WorkbenchRecipe);
    expect("forbid_me_extra" in (normalized.adjustments as unknown as Record<string, unknown>)).toBe(false);
    expect(normalized.adjustments.background_blur).toBe(1);
    expect(normalized.adjustments.ai_skin).toBe(100);
    expect(normalized.adjustments.lut).toBeNull();
    expect(normalized.adjustments.color.exposure).toBe(4);
    expect(normalized.adjustments.color.gamma).toBe(0.5);
    expect(normalized.adjustments.color.black_point).toBe(0.45);
    expect(normalized.adjustments.color.white_point).toBe(0.55);
    expect("not_a_hue" in normalized.adjustments.color.hsl).toBe(false);
    expect(normalized.adjustments.color.hsl.red).toEqual({
      hue: 45,
      saturation: -1,
      lightness: 1,
      saturation_limit: 1,
    });
    expect(normalized.export_quality).toBe(100);
    expect(normalized.export_max_edge).toBe(160);
  });

  it("selectively undoes relight even after normalizeRecipe strips nullish key_light/rim_light and zeroes per-face smooth_face_contour for child_safe", () => {
    const before = fromPreset(FALLBACK_PRESETS[0]);
    const source = fromPreset(FALLBACK_PRESETS[0]);
    source.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "studio_left",
      strength: 70,
      key_light: null,
      rim_light: null,
    };

    const synced = syncRecipeFields(before, source, ["colorAndRegions"]);
    const normalizedSynced = normalizeRecipe(synced);
    expect(normalizedSynced.adjustments.relight?.preset).toBe("studio_left");

    const reverted = undoSelectiveRecipeSync(normalizedSynced, before, ["colorAndRegions"], synced);
    expect(reverted.adjustments.relight?.preset).toBe("none");
    expect(reverted.adjustments.relight?.strength).toBe(0);

    // Child-safe per-face smooth_face_contour guard (identity-matched sync + collateral undo)
    const childTarget = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "child_safe") ?? FALLBACK_PRESETS[0]);
    childTarget.preset = "child_safe";
    const adultSource = fromPreset(FALLBACK_PRESETS[0]);
    adultSource.face_edits = [
      { face_index: 0, overrides: { smooth_face_contour: 0.75, skin_smoothing: 0.8 } },
    ];
    const syncedChild = syncRecipeFields(childTarget, adultSource, ["portrait"], undefined, {
      matchFaceByIdentity: true,
      sourceFaceIdentities: [{ face_index: 0, person_id: "p_1" }],
      targetFaceIdentities: [{ face_index: 0, person_id: "p_1" }],
    });
    expect(syncedChild.face_edits[0].overrides.smooth_face_contour).toBe(0);
    expect(syncedChild.face_edits[0].overrides.skin_smoothing).toBeLessThanOrEqual(0.35);

    // Reverting presetBase from child_safe restores clamped smooth_face_contour on target
    const adultTarget = fromPreset(FALLBACK_PRESETS[0]);
    adultTarget.face_edits = [{ face_index: 0, overrides: { smooth_face_contour: 0.6 } }];
    const appliedChildPreset = syncRecipeFields(adultTarget, childTarget, ["presetBase"]);
    expect(appliedChildPreset.face_edits[0].overrides.smooth_face_contour).toBe(0);
    const undoneChildPreset = undoSelectiveRecipeSync(
      appliedChildPreset,
      adultTarget,
      ["presetBase"],
      appliedChildPreset,
    );
    expect(undoneChildPreset.face_edits[0].overrides.smooth_face_contour).toBe(0.6);
  });

  it("negates CSS watermark preview rotation to match Pillow CCW angle sign and keeps lens_distortion dirty under color only", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    recipe.watermark = {
      ...defaultWatermarkSettings(),
      enabled: true,
      kind: "text",
      text: "Studio Mark",
      position: "bottom_right",
      rotation: -24,
    };
    const html = renderToStaticMarkup(
      <DeliveryWatermarkNamingCard
        recipe={recipe}
        onRecipe={vi.fn()}
        previewItems={[{ path: "IMG_0001.JPG", presetName: recipe.preset, rating: 5 }]}
      />,
    );
    expect(html).toContain("rotate(24deg)");

    const base = fromPreset(FALLBACK_PRESETS[0]);
    const withLens = structuredClone(base);
    withLens.adjustments.framing.lens_distortion = 18;
    const dirty = computeCategoryDirtyMap(withLens, base, {});
    expect(dirty.color).toBe(true);
    expect(dirty.crop).toBe(false);
  });
});

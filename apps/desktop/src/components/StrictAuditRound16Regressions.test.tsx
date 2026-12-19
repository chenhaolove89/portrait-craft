import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ColorGradingWheels } from "./ColorGradingWheels";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { PortraitRetouchSections } from "./workbench/PortraitRetouchSections";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  reconcileManualEdit,
  setPresetSlotStrength,
} from "../services/presetStack";
import {
  buildProjectWorkspaceUpdatePayload,
  projectWorkspaceToAppInitialState,
} from "../services/projectWorkspaceAdapter";
import {
  createNeutralRecipe,
  defaultBackdropSettings,
  defaultColorGrading,
  defaultRelightSettings,
  fromPreset,
} from "../services/recipes";
import type { RecipeSyncBatch } from "../services/recipeSync";
import type { PresetV2, VirtualLightSource } from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

function makeLight(overrides: Partial<VirtualLightSource> = {}): VirtualLightSource {
  return {
    enabled: true,
    x: 0.35,
    y: 0.3,
    z: 0.7,
    intensity: 65,
    cone_angle: 55,
    falloff: 40,
    softness: 55,
    warmth: 10,
    tint: 0,
    ...overrides,
  };
}

function makePresetV2(
  overrides: Partial<PresetV2> & Pick<PresetV2, "id" | "kind" | "name" | "scopes" | "payload">,
): PresetV2 {
  const now = "2026-12-18T00:00:00Z";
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

describe("Strict Audit Round 16 regressions", () => {
  it("persists and hydrates last_sync through project workspace adapters", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const syncBatch: RecipeSyncBatch = {
      sourcePath: "/photos/src.jpg",
      fields: ["tone", "skin"],
      entries: [
        { path: "/photos/target.jpg", beforeId: "e-before", afterId: "e-after" },
      ],
    };

    const payload = buildProjectWorkspaceUpdatePayload({
      inputDir: "/photos",
      outputDir: "/out",
      computeMode: "local",
      previewPath: "/photos/src.jpg",
      importScope: "folder",
      importedPaths: [],
      images: [],
      activeRecipe: base,
      histories: {},
      culling: {},
      lastSync: syncBatch,
    });
    expect(payload.last_sync).toEqual(syncBatch);

    const payloadCleared = buildProjectWorkspaceUpdatePayload({
      inputDir: "/photos",
      outputDir: "/out",
      computeMode: "local",
      previewPath: "/photos/src.jpg",
      importScope: "folder",
      importedPaths: [],
      images: [],
      activeRecipe: base,
      histories: {},
      culling: {},
      lastSync: null,
    });
    expect(payloadCleared.last_sync).toBeNull();

    const project: ProjectSummary = {
      project_id: "proj_sync_1",
      project_name: "Sync Project",
      input_dir: "/photos",
      output_dir: "/out",
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
      versions: [],
    };
    const workspaceState: ProjectWorkspaceState = {
      schema_version: 1,
      project_id: "proj_sync_1",
      input_dir: "/photos",
      source_dirs: ["/photos"],
      output_dir: "/out",
      compute_mode: "local",
      selected_path: "/photos/src.jpg",
      import_scope: "folder",
      imported_paths: null,
      active_recipe: base as unknown as Record<string, unknown>,
      photos: {},
      last_sync: syncBatch as unknown as Record<string, unknown>,
      offline_paths: [],
      updated_at: "2026-12-18T00:00:00Z",
    };

    const hydrated = projectWorkspaceToAppInitialState(project, workspaceState);
    expect(hydrated.workspace.last_sync).toEqual(syncBatch);
  });

  it("exposes accessory_breast_removal even when allow_body_reshape is disabled while keeping body warp sliders gated", () => {
    const presetDefaults = fromPreset(FALLBACK_PRESETS[0]);
    const recipeDisabled = structuredClone(presetDefaults);
    recipeDisabled.strength_overrides.allow_body_reshape = false;

    const htmlDisabled = renderToStaticMarkup(
      <PortraitRetouchSections
        activeCategory="all"
        recipe={recipeDisabled}
        presetDefaults={presetDefaults}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady={true}
        faceRegions={[]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={true}
        onSelectFace={vi.fn()}
      />,
    );
    expect(htmlDisabled).toContain("消除副乳");
    expect(htmlDisabled).not.toContain("瘦腰");

    const recipeEnabled = structuredClone(presetDefaults);
    recipeEnabled.strength_overrides.allow_body_reshape = true;
    const htmlEnabled = renderToStaticMarkup(
      <PortraitRetouchSections
        activeCategory="all"
        recipe={recipeEnabled}
        presetDefaults={presetDefaults}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady={true}
        faceRegions={[]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={true}
        onSelectFace={vi.fn()}
      />,
    );
    expect(htmlEnabled).toContain("消除副乳");
    expect(htmlEnabled).toContain("瘦腰");
  });

  it("preserves manual relight shadow_lift/warmth/ambient_dim and base custom lights when muting a relight preset", () => {
    const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const customKey = makeLight({ x: 0.22, intensity: 78 });
    const relightPreset = makePresetV2({
      id: "relight-custom-r16",
      kind: "scene",
      name: "Custom 3D Relight",
      scopes: ["scene.lighting_backdrop"],
      payload: {
        strengths: {},
        adjustments: {
          relight: {
            ...defaultRelightSettings(),
            preset: "custom",
            strength: 50,
            key_light: customKey,
          },
        },
      },
    });
    const catalog = { [relightPreset.id]: relightPreset };

    // Case 1: User adds manual shadow_lift while strength is unchanged, then mutes preset (s -> 0).
    const applied1 = applyPresetV2ToRecipe(neutral, createEmptyPresetStack(), relightPreset, catalog);
    const editedShadowLift = structuredClone(applied1.recipe);
    editedShadowLift.adjustments.relight = {
      ...editedShadowLift.adjustments.relight!,
      shadow_lift: 30,
    };
    const stackWithShadowLift = reconcileManualEdit(
      applied1.recipe,
      editedShadowLift,
      applied1.stack,
    );
    const muted1 = setPresetSlotStrength(
      editedShadowLift,
      stackWithShadowLift,
      "scene",
      0,
    );
    expect(muted1.recipe.adjustments.relight?.preset).toBe("custom");
    expect(muted1.recipe.adjustments.relight?.shadow_lift).toBe(30);
    expect(muted1.recipe.adjustments.relight?.key_light?.x).toBe(0.22);

    // Case 2: User boosts strength (manual delta +20), then mutes preset (s -> 0) -> keeps custom key_light.
    const editedStrength = structuredClone(applied1.recipe);
    editedStrength.adjustments.relight = {
      ...editedStrength.adjustments.relight!,
      strength: 70,
    };
    const stackWithStrength = reconcileManualEdit(
      applied1.recipe,
      editedStrength,
      applied1.stack,
    );
    const muted2 = setPresetSlotStrength(
      editedStrength,
      stackWithStrength,
      "scene",
      0,
    );
    expect(muted2.recipe.adjustments.relight?.preset).toBe("custom");
    expect(muted2.recipe.adjustments.relight?.strength).toBe(20);
    expect(muted2.recipe.adjustments.relight?.key_light?.intensity).toBe(78);

    // Case 3: Pure mute with no manual deltas still strips preset and lights.
    const pureMuted = setPresetSlotStrength(
      applied1.recipe,
      applied1.stack,
      "scene",
      0,
    );
    expect(pureMuted.recipe.adjustments.relight?.preset).toBe("none");
    expect(pureMuted.recipe.adjustments.relight?.key_light).toBeUndefined();
  });

  it("ignores inert backdrop gradient_edge_darken in solid mode and depth sub-fields in gaussian_2d/auto-focus modes", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));

    // Solid backdrop replace: changing gradient_edge_darken alone has no effect.
    const solidDefault = structuredClone(base);
    solidDefault.adjustments.backdrop = {
      ...defaultBackdropSettings(),
      replace_mode: "solid",
      gradient_edge_darken: 0.25,
    };
    const solidEdited = structuredClone(solidDefault);
    solidEdited.adjustments.backdrop!.gradient_edge_darken = 0.8;
    expect(computeCategoryDirtyMap(solidEdited, solidDefault, {}).color).toBe(false);

    // Studio gradient replace: changing gradient_edge_darken IS effective.
    const gradDefault = structuredClone(base);
    gradDefault.adjustments.backdrop = {
      ...defaultBackdropSettings(),
      replace_mode: "studio_gradient",
      gradient_edge_darken: 0.25,
    };
    const gradEdited = structuredClone(gradDefault);
    gradEdited.adjustments.backdrop!.gradient_edge_darken = 0.8;
    expect(computeCategoryDirtyMap(gradEdited, gradDefault, {}).color).toBe(true);

    // Gaussian 2D blur: depth_auto_focus, depth_focal_plane, and depth_aperture are ignored.
    const gaussDefault = structuredClone(base);
    gaussDefault.adjustments.background_blur = 0.45;
    gaussDefault.adjustments.background_blur_mode = "gaussian_2d";
    const gaussEdited = structuredClone(gaussDefault);
    gaussEdited.adjustments.depth_auto_focus = false;
    gaussEdited.adjustments.depth_focal_plane = 0.2;
    gaussEdited.adjustments.depth_aperture = 0.95;
    expect(computeCategoryDirtyMap(gaussEdited, gaussDefault, {}).color).toBe(false);

    // Depth 3D blur with auto-focus ON: depth_focal_plane is ignored, depth_aperture IS effective.
    const depthAutoDefault = structuredClone(base);
    depthAutoDefault.adjustments.background_blur = 0.45;
    depthAutoDefault.adjustments.background_blur_mode = "depth_3d";
    depthAutoDefault.adjustments.depth_auto_focus = true;
    const depthFocalOnly = structuredClone(depthAutoDefault);
    depthFocalOnly.adjustments.depth_focal_plane = 0.15;
    expect(computeCategoryDirtyMap(depthFocalOnly, depthAutoDefault, {}).color).toBe(false);

    const depthApertureChanged = structuredClone(depthAutoDefault);
    depthApertureChanged.adjustments.depth_aperture = 0.95;
    expect(computeCategoryDirtyMap(depthApertureChanged, depthAutoDefault, {}).color).toBe(true);
  });

  it("treats 360° color grading wheel hue identically to 0° in presetStack and ColorGradingWheels", () => {
    const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const gradingPreset = makePresetV2({
      id: "grading-hue-wrap-r16",
      kind: "scene",
      name: "Hue Wrap Test",
      scopes: ["scene.hsl_grading"],
      payload: {
        strengths: {},
        adjustments: {
          color_grading: {
            ...defaultColorGrading(),
            shadows: { hue: 0, saturation: 25, luminance: 0 },
          },
        },
      },
    });
    const catalog = { [gradingPreset.id]: gradingPreset };
    const applied = applyPresetV2ToRecipe(neutral, createEmptyPresetStack(), gradingPreset, catalog);

    const edited360 = structuredClone(applied.recipe);
    edited360.adjustments.color_grading!.shadows.hue = 360;
    const stack360 = reconcileManualEdit(applied.recipe, edited360, applied.stack);
    expect(stack360.scene?.manualDelta["a.color_grading.shadows.hue"]).toBeUndefined();

    // Moving away to 120° records delta, then wrapping to 360° clears the delta back to base 0°.
    const edited120 = structuredClone(applied.recipe);
    edited120.adjustments.color_grading!.shadows.hue = 120;
    const stack120 = reconcileManualEdit(applied.recipe, edited120, applied.stack);
    expect(stack120.scene?.manualDelta["a.color_grading.shadows.hue"]).toBe(120);

    const backTo360 = structuredClone(edited120);
    backTo360.adjustments.color_grading!.shadows.hue = 360;
    const stackBack = reconcileManualEdit(edited120, backTo360, stack120);
    expect(stackBack.scene?.manualDelta["a.color_grading.shadows.hue"]).toBeUndefined();

    // ColorGradingWheels considers 360° equal to 0° (no reset button rendered).
    const defCg = {
      ...defaultColorGrading(),
      shadows: { hue: 0, saturation: 25, luminance: 0 },
    };
    const wrappedCg = {
      ...defaultColorGrading(),
      shadows: { hue: 360, saturation: 25, luminance: 0 },
    };
    const html = renderToStaticMarkup(
      <ColorGradingWheels
        value={wrappedCg}
        defaultValue={defCg}
        onChange={vi.fn()}
      />,
    );
    expect(html).not.toContain("重置阴影色轮");
  });
});

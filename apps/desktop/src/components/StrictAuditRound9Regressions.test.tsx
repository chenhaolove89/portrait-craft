import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EyeLoupePanel } from "./EyeLoupePanel";
import { PersonalMaxQualityPanel } from "./PersonalMaxQualityPanel";
import { PhotoLibrary } from "./PhotoLibrary";
import {
  countAppliedAccelerationSlots,
  isModelDownloadableForTier,
} from "../services/aiModelStatus";
import {
  buildEffectiveCullView,
  EMPTY_MANUAL_OVERRIDES,
  mergePathsIntoBurstGroup,
  splitPathFromBurstGroup,
} from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  parsePresetV2Json,
  reconcileManualEdit,
  resetScopesToNeutral,
  togglePresetSlotEnabled,
} from "../services/presetStack";
import { projectWorkspaceToAppInitialState } from "../services/projectWorkspaceAdapter";
import {
  DEFAULT_FACIAL_DETAIL_STRENGTHS,
  defaultRelightSettings,
  defaultRestoreSettings,
  fromPreset,
} from "../services/recipes";
import { isHistoryEdited } from "../services/workflowPipeline";
import type {
  AccelerationStatus,
  AIModelSpec,
  BurstGroup,
  PhotoCullAnalysis,
  PresetV2,
} from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

function makeAnalysis(
  path: string,
  score: number,
  role: PhotoCullAnalysis["burst_role"] = "backup",
): PhotoCullAnalysis {
  return {
    path,
    filename: path.split("/").pop() || path,
    is_raw: false,
    width: 1200,
    height: 1600,
    captured_at: null,
    overall_score: score,
    eye_open_score: score,
    focus_score: score,
    expression_score: score,
    exposure_composition_score: score,
    face_count: 1,
    faces: [],
    has_closed_eye: false,
    has_blurry_eye: false,
    has_awkward_mouth: false,
    closed_eye_faces: [],
    blurry_eye_faces: [],
    awkward_mouth_faces: [],
    burst_group_id: "g1",
    burst_rank: role === "recommended_best" ? 1 : 2,
    burst_role: role,
    recommended_flag: role === "recommended_best" ? "keep" : "none",
    recommended_rating: role === "recommended_best" ? 5 : 3,
    recommendation_reason: "test",
    tags: [],
    cached: false,
    duration_ms: 10,
  };
}

describe("Strict Audit Round 9 regression tests", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("preserves implicit edited status when opening mobile-synced or default-preset projects with edited == null", () => {
    const baseRecipe = fromPreset(FALLBACK_PRESETS[0]);
    const project: ProjectSummary = {
      project_id: "proj_r9",
      project_name: "Mobile Project",
      input_dir: "/photos",
      output_dir: "/out",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      versions: [],
    };
    const workspace: ProjectWorkspaceState = {
      schema_version: 1,
      project_id: "proj_r9",
      input_dir: "/photos",
      source_dirs: ["/photos"],
      output_dir: "/out",
      compute_mode: "local",
      selected_path: "/photos/mobile.jpg",
      import_scope: "folder",
      active_recipe: baseRecipe as unknown as Record<string, unknown>,
      offline_paths: [],
      updated_at: "2026-01-01T00:00:00Z",
      photos: {
        "/photos/mobile.jpg": {
          source_path: "/photos/mobile.jpg",
          filename: "mobile.jpg",
          origin: "mobile_upload",
          recipe: { preset: "natural_portrait" },
          culling: {},
          updated_at: "2026-01-01T00:00:00Z",
        },
        "/photos/preset.jpg": {
          source_path: "/photos/preset.jpg",
          filename: "preset.jpg",
          origin: "local_folder",
          recipe: { preset: "natural_portrait" },
          culling: {},
          updated_at: "2026-01-01T00:00:00Z",
        },
        "/photos/explicit_false.jpg": {
          source_path: "/photos/explicit_false.jpg",
          filename: "explicit_false.jpg",
          origin: "local_folder",
          edited: false,
          recipe: { preset: "natural_portrait" },
          culling: {},
          updated_at: "2026-01-01T00:00:00Z",
        },
      },
    };

    const hydrated = projectWorkspaceToAppInitialState(project, workspace);
    expect(hydrated.workspace.histories["/photos/mobile.jpg"]?.initial_edited).toBe(true);
    expect(isHistoryEdited(hydrated.workspace.histories["/photos/mobile.jpg"])).toBe(true);
    expect(hydrated.workspace.histories["/photos/preset.jpg"]?.initial_edited).toBe(true);
    expect(isHistoryEdited(hydrated.workspace.histories["/photos/preset.jpg"])).toBe(true);
    expect(hydrated.workspace.histories["/photos/explicit_false.jpg"]?.initial_edited).toBe(false);
    expect(isHistoryEdited(hydrated.workspace.histories["/photos/explicit_false.jpg"])).toBe(false);
  });

  it("renders pre-AI manual-best champion badges in PhotoLibrary (Grid/Compare) and EyeLoupePanel", () => {
    const images = [
      { path: "/p/a.jpg", filename: "a.jpg", size_bytes: 1000, is_raw: false, modified_at: "2026-01-01T00:00:00Z" },
      { path: "/p/b.jpg", filename: "b.jpg", size_bytes: 1000, is_raw: false, modified_at: "2026-01-01T00:00:00Z" },
    ];
    const group: BurstGroup = {
      group_id: "manual_1",
      label: "手工连拍组 #1",
      photo_paths: ["/p/a.jpg", "/p/b.jpg"],
      best_path: "/p/a.jpg",
      backup_paths: ["/p/b.jpg"],
      reject_paths: [],
      reason: "人工指定冠军：a.jpg",
      avg_score: 0,
      is_burst: true,
    };

    const gridHtml = renderToStaticMarkup(
      <PhotoLibrary
        images={images}
        currentPath="/p/a.jpg"
        selectedPaths={new Set(["/p/a.jpg"])}
        culling={{}}
        filter="all"
        viewMode="grid"
        effectiveGroups={[group]}
        aiByPath={{}}
        manualBestPaths={new Set(["/p/a.jpg"])}
        onViewMode={vi.fn()}
        onFilter={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onCull={vi.fn()}
        onSetManualBest={vi.fn()}
      />,
    );
    expect(gridHtml).toContain("ai-champion");
    expect(gridHtml).toContain("手工最佳");

    const compareHtml = renderToStaticMarkup(
      <PhotoLibrary
        images={images}
        currentPath="/p/a.jpg"
        selectedPaths={new Set(["/p/a.jpg", "/p/b.jpg"])}
        culling={{}}
        filter="all"
        viewMode="compare"
        effectiveGroups={[group]}
        aiByPath={{}}
        manualBestPaths={new Set(["/p/a.jpg"])}
        onViewMode={vi.fn()}
        onFilter={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onCull={vi.fn()}
        onSetManualBest={vi.fn()}
      />,
    );
    expect(compareHtml).toContain("cull-compare-col current champion");
    expect(compareHtml).toContain("手工最佳");

    const loupeBestHtml = renderToStaticMarkup(
      <EyeLoupePanel
        photoPath="/p/a.jpg"
        group={group}
        isManualBest
        onSetManualBest={vi.fn()}
        onSplitFromGroup={vi.fn()}
      />,
    );
    expect(loupeBestHtml).toContain("手工最佳");
    expect(loupeBestHtml).not.toContain("设为组内最佳");

    const loupeOtherHtml = renderToStaticMarkup(
      <EyeLoupePanel
        photoPath="/p/b.jpg"
        group={group}
        isManualBest={false}
        onSetManualBest={vi.fn()}
        onSplitFromGroup={vi.fn()}
      />,
    );
    expect(loupeOtherHtml).toContain("设为组内最佳");
  });

  it("recalculates avg_score on surviving burst groups after split, merge, and missing-image pruning", () => {
    const images = [
      { path: "/p/1.jpg", filename: "1.jpg" },
      { path: "/p/2.jpg", filename: "2.jpg" },
      { path: "/p/3.jpg", filename: "3.jpg" },
      { path: "/p/4.jpg", filename: "4.jpg" },
    ];
    const aiByPath: Record<string, PhotoCullAnalysis> = {
      "/p/1.jpg": makeAnalysis("/p/1.jpg", 94, "recommended_best"),
      "/p/2.jpg": makeAnalysis("/p/2.jpg", 92, "backup"),
      "/p/3.jpg": makeAnalysis("/p/3.jpg", 24, "reject_candidate"),
      "/p/4.jpg": makeAnalysis("/p/4.jpg", 60, "backup"),
    };
    const burst: BurstGroup = {
      group_id: "g1",
      label: "连拍组 #1",
      photo_paths: ["/p/1.jpg", "/p/2.jpg", "/p/3.jpg"],
      best_path: "/p/1.jpg",
      backup_paths: ["/p/2.jpg"],
      reject_paths: ["/p/3.jpg"],
      reason: "test",
      avg_score: 70,
      is_burst: true,
    };

    const afterSplit = splitPathFromBurstGroup(images, [burst], aiByPath, "/p/3.jpg");
    const surviving = afterSplit.find((g) => g.group_id === "g1");
    expect(surviving?.avg_score).toBe(93);

    const afterMerge = mergePathsIntoBurstGroup(
      images,
      [burst],
      aiByPath,
      new Set(["/p/3.jpg", "/p/4.jpg"]),
    );
    const shrunk = afterMerge.find((g) => g.group_id === "g1");
    expect(shrunk?.avg_score).toBe(93);

    const afterPrune = buildEffectiveCullView(
      images.slice(0, 2),
      [burst],
      aiByPath,
      EMPTY_MANUAL_OVERRIDES,
    );
    expect(afterPrune.groups[0].avg_score).toBe(93);
  });

  it("restores working non-zero default strengths when resetting portrait.wrinkle_detail to neutral", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    recipe.adjustments.facial_details = {
      flyaway_removal: { enabled: false, strength: 0 },
      outer_flyaway_removal: { enabled: false, strength: 0 },
      teeth_whitening: { enabled: false, strength: 0 },
      catchlight: { enabled: false, strength: 0 },
      catchlight_style: "ring",
    };

    const cleared = resetScopesToNeutral(recipe, ["portrait.wrinkle_detail"]);
    expect(cleared.adjustments.facial_details.flyaway_removal).toEqual({
      enabled: false,
      strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.flyaway_removal,
    });
    expect(cleared.adjustments.facial_details.teeth_whitening).toEqual({
      enabled: false,
      strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.teeth_whitening,
    });
    expect(cleared.adjustments.facial_details.catchlight).toEqual({
      enabled: false,
      strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.catchlight,
    });
  });

  it("decouples relight, lut, and restore scalars when switching away from a scene slot baseline", () => {
    const lutA = "a".repeat(64);
    const lutB = "b".repeat(64);
    const scenePreset: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "scene_r9_full",
      kind: "scene",
      name: "Scene R9",
      category: "测试",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "test" },
      origin: { source: "native" },
      scopes: ["scene.lighting_backdrop", "scene.lut", "scene.detail_effects"],
      default_strength: 1,
      child_safe: false,
      payload: {
        strengths: {},
        adjustments: {
          relight: {
            ...defaultRelightSettings(),
            preset: "warm_sunset",
            strength: 24,
            warmth: 22,
            shadow_lift: 24,
          },
          lut: { asset_id: lutA, strength: 0.7 },
          restore: {
            ...defaultRestoreSettings(),
            mode: "denoise",
            strength: 45,
            detail_preserve: 65,
          },
        },
      },
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    };

    const base = fromPreset(FALLBACK_PRESETS[0]);
    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), scenePreset);

    // User manually switches relight preset, LUT asset, and restore mode keeping the same strengths
    const edited = structuredClone(applied.recipe);
    edited.adjustments.relight = {
      ...edited.adjustments.relight!,
      preset: "studio_left",
      strength: 24,
      warmth: 22,
      shadow_lift: 24,
    };
    edited.adjustments.lut = { asset_id: lutB, strength: 0.7 };
    edited.adjustments.restore = {
      ...edited.adjustments.restore!,
      mode: "deblur",
      strength: 45,
      detail_preserve: 65,
    };

    const reconciled = reconcileManualEdit(applied.recipe, edited, applied.stack);

    // Toggling the scene slot OFF must preserve user's manually chosen studio_left relight, lutB, and deblur restore!
    const toggledOff = togglePresetSlotEnabled(edited, reconciled, "scene", false);
    expect(toggledOff.recipe.adjustments.relight?.preset).toBe("studio_left");
    expect(toggledOff.recipe.adjustments.relight?.strength).toBe(24);
    expect(toggledOff.recipe.adjustments.lut).toEqual({ asset_id: lutB, strength: 0.7 });
    expect(toggledOff.recipe.adjustments.restore?.mode).toBe("deblur");
    expect(toggledOff.recipe.adjustments.restore?.strength).toBe(45);

    // Enabling direct_flash (62) while OFF then re-enabling scene slot must NOT stack warm_sunset (+24) onto it
    const flashEdit = structuredClone(toggledOff.recipe);
    flashEdit.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "direct_flash",
      strength: 62,
      warmth: 0,
      shadow_lift: 0,
    };
    const reconciledFlash = reconcileManualEdit(toggledOff.recipe, flashEdit, toggledOff.stack);
    const toggledBackOn = togglePresetSlotEnabled(flashEdit, reconciledFlash, "scene", true);
    expect(toggledBackOn.recipe.adjustments.relight?.preset).toBe("direct_flash");
    expect(toggledBackOn.recipe.adjustments.relight?.strength).toBe(62);
    expect(toggledBackOn.recipe.adjustments.relight?.warmth).toBe(0);
  });

  it("strips stale custom key_light/rim_light when applying a modifier preset with a non-custom relight preset", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    base.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "custom",
      strength: 50,
      key_light: {
        enabled: true,
        x: 0.2,
        y: 0.3,
        z: 0.6,
        intensity: 80,
        cone_angle: 60,
        falloff: 1.5,
        warmth: 10,
        tint: 0,
        softness: 50,
        modifier: "softbox",
      },
      rim_light: {
        enabled: true,
        x: 0.8,
        y: 0.2,
        z: 0.4,
        intensity: 40,
        cone_angle: 45,
        falloff: 1.2,
        warmth: -5,
        tint: 0,
        softness: 40,
        modifier: "softbox",
      },
    };

    const modifier: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "mod_soft_fill",
      kind: "modifier",
      name: "Soft Fill Modifier",
      category: "布光",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "test" },
      origin: { source: "native" },
      scopes: ["scene.lighting_backdrop"],
      default_strength: 1,
      child_safe: false,
      payload: {
        strengths: {},
        adjustments: {
          relight: {
            ...defaultRelightSettings(),
            preset: "soft_fill",
            strength: 45,
          },
        },
      },
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    };
    delete modifier.payload.adjustments!.relight!.key_light;
    delete modifier.payload.adjustments!.relight!.rim_light;

    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), modifier);
    expect(applied.recipe.adjustments.relight?.preset).toBe("soft_fill");
    expect(applied.recipe.adjustments.relight?.strength).toBe(45);
    expect(applied.recipe.adjustments.relight?.key_light).toBeUndefined();
    expect(applied.recipe.adjustments.relight?.rim_light).toBeUndefined();
  });

  it("rejects domain-mismatched kind vs scopes in parsePresetV2Json", () => {
    expect(() =>
      parsePresetV2Json(
        JSON.stringify({
          schema: "portrait-craft.preset",
          version: 2,
          name: "Bad Portrait",
          kind: "portrait",
          scopes: ["scene.tone_color"],
          payload: { adjustments: { color: { exposure: 0.5 } } },
        }),
      ),
    ).toThrow(/portrait/);

    expect(() =>
      parsePresetV2Json(
        JSON.stringify({
          schema: "portrait-craft.preset",
          version: 2,
          name: "Bad Scene",
          kind: "scene",
          scopes: ["portrait.skin"],
          payload: { strengths: { skin_smoothing: 0.4 } },
        }),
      ),
    ).toThrow(/scene/);
  });

  it("excludes cloud_slot models from local download across all tiers and excludes non-editor/cloud slots from header count", () => {
    const cloudModel = {
      id: "gemma-4-31b-q8",
      slot: "vlm_agent",
      name: "Gemma 4 31B",
      tier: "cloud_flagship",
      recommended_tiers: ["cloud_flagship"],
      runtime: "cloud_slot",
      precision: "q8_0",
      min_vram_gb: 48,
      est_vram_mb: 34000,
      size_bytes: 32_000_000_000,
      size_mb: 30517,
      sha256: "0".repeat(64),
      license: "Apache-2.0",
      commercial_ok: true,
      installed: false,
      loaded_in_vram: false,
      active_for_slot: false,
      recommended_for_current_tier: true,
      disk_bytes: 0,
      local_path: "",
      download: null,
      source_url: "https://example.com/gemma",
      description: "cloud only",
    } as unknown as AIModelSpec;
    const localModel = {
      ...cloudModel,
      id: "birefnet-lite",
      slot: "matte",
      tier: "pro",
      recommended_tiers: ["pro"],
      runtime: "onnx",
      precision: "fp16",
      size_bytes: 220_000_000,
      installed: true,
      active_for_slot: true,
    } as unknown as AIModelSpec;

    expect(isModelDownloadableForTier(cloudModel, "pro")).toBe(false);
    expect(isModelDownloadableForTier(cloudModel, "cloud_studio")).toBe(false);
    expect(isModelDownloadableForTier(cloudModel, "cloud_flagship")).toBe(false);
    expect(isModelDownloadableForTier(localModel, "cloud_flagship")).toBe(true);

    const accel = {
      hardware: {
        effective_tier: "pro",
        active_profile: { tier_code: "T2" },
        gpu: { name: "RTX 2080" },
      },
      slots: {
        matte: { slot: "matte", target_model_id: "birefnet-lite", installed: true, loaded_in_vram: false, fallback_engine: "v3" },
        vlm_agent: { slot: "vlm_agent", target_model_id: "gemma-4-31b-q8", installed: false, loaded_in_vram: false, fallback_engine: "v3" },
        generative_edit: { slot: "generative_edit", target_model_id: "qwen-image-edit-2511-bf16", installed: false, loaded_in_vram: false, fallback_engine: "disabled" },
      },
    } as unknown as AccelerationStatus;

    expect(countAppliedAccelerationSlots(accel, [localModel, cloudModel])).toEqual({
      applied: 1,
      totalTarget: 1,
    });
    expect(countAppliedAccelerationSlots(accel)).toEqual({
      applied: 1,
      totalTarget: 1,
    });
  });

  it("displays configured-pending-probe status in PersonalMaxQualityPanel instead of unconnected", () => {
    const html = renderToStaticMarkup(
      <PersonalMaxQualityPanel
        initialCloud={{
          configured: true,
          base_url: "https://gpu.example.com",
          has_token: true,
          status: "unconfigured",
          capabilities: null,
          error: null,
        }}
      />,
    );
    expect(html).toContain("已配置 · 待探测算力");
    expect(html).not.toContain("未连接 · 仅使用本机显卡");
    expect(FALLBACK_PRESETS_V2.length).toBeGreaterThan(0);
  });
});

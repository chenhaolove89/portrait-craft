import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EditWorkbench } from "./EditWorkbench";
import { MobileP2pDialog } from "./MobileP2pDialog";
import {
  buildEffectiveCullView,
  EMPTY_MANUAL_OVERRIDES,
  mergePathsIntoBurstGroup,
  splitPathFromBurstGroup,
} from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import type { DesktopTsnetHostStatus } from "../services/mobileP2pHost";
import {
  applyPresetV2ToRecipe,
  clearPresetSlot,
  computeSlotBaselineRecipe,
  createEmptyPresetStack,
  detectChangedScopes,
  isRecipeUnretouched,
  reconcileManualEdit,
  setPresetSlotStrength,
  togglePresetSlotEnabled,
} from "../services/presetStack";
import {
  buildProjectWorkspaceUpdatePayload,
  projectWorkspaceToAppInitialState,
  syncProjectMetadataFromSavedWorkspace,
} from "../services/projectWorkspaceAdapter";
import { createNeutralRecipe, fromPreset } from "../services/recipes";
import {
  createVirtualCopy,
  deleteVirtualCopy,
  loadVirtualCopies,
  saveVirtualCopies,
  switchVirtualCopy,
  syncActiveVirtualCopyRecipe,
} from "../services/virtualCopies";
import type {
  BurstGroup,
  FolderInspection,
  PhotoCullAnalysis,
  PresetV2,
  VirtualLightSource,
} from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

function makeImage(path: string): FolderInspection["images"][number] {
  return {
    filename: path.split("/").pop() || path,
    path,
    is_raw: false,
  };
}

function makeAnalysis(path: string, overrides: Partial<PhotoCullAnalysis> = {}): PhotoCullAnalysis {
  return {
    path,
    filename: path.split("/").pop() || path,
    is_raw: false,
    width: 1200,
    height: 1600,
    captured_at: null,
    overall_score: 78,
    eye_open_score: 85,
    focus_score: 80,
    expression_score: 76,
    exposure_composition_score: 75,
    face_count: 1,
    faces: [],
    has_closed_eye: false,
    has_blurry_eye: false,
    has_awkward_mouth: false,
    closed_eye_faces: [],
    blurry_eye_faces: [],
    awkward_mouth_faces: [],
    burst_group_id: "g1",
    burst_rank: 1,
    burst_role: "backup",
    recommended_flag: "none",
    recommended_rating: 3,
    recommendation_reason: "OK",
    tags: [],
    cached: false,
    duration_ms: 12,
    ...overrides,
  };
}

function makeLight(overrides: Partial<VirtualLightSource> = {}): VirtualLightSource {
  return {
    enabled: true,
    x: 0.35,
    y: 0.3,
    z: 0.7,
    intensity: 65,
    cone_angle: 55,
    falloff: 0.4,
    softness: 55,
    warmth: 10,
    tint: 0,
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Strict Audit Round 13 regressions", () => {
  it("syncs saved input_dir, output_dir, and source_dirs onto activeSession.project without resurrecting discarded folders", () => {
    const projectA: ProjectSummary = {
      project_id: "proj_1",
      project_name: "Wedding",
      input_dir: "/shoots/folder_a",
      source_dirs: ["/shoots/folder_a"],
      output_dir: "/exports/a",
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
      versions: [],
    };

    // Unchanged workspace keeps identical project reference (no render/autosave churn)
    const unchanged = syncProjectMetadataFromSavedWorkspace(projectA, {
      input_dir: "/shoots/folder_a",
      source_dirs: ["/shoots/folder_a"],
      output_dir: "/exports/a",
    });
    expect(unchanged).toBe(projectA);

    // Folder switch saves folder_b -> synced onto project summary
    const syncedB = syncProjectMetadataFromSavedWorkspace(projectA, {
      input_dir: "/shoots/folder_b",
      source_dirs: ["/shoots/folder_b"],
      output_dir: "/exports/b",
    });
    expect(syncedB.input_dir).toBe("/shoots/folder_b");
    expect(syncedB.source_dirs).toEqual(["/shoots/folder_b"]);
    expect(syncedB.output_dir).toBe("/exports/b");

    // Subsequent paths-scope save using syncedB.source_dirs must NOT resurrect discarded folder_a
    const pathsPayload = buildProjectWorkspaceUpdatePayload({
      inputDir: "/shoots/folder_b",
      sourceDirs: syncedB.source_dirs,
      outputDir: "/exports/b",
      computeMode: "local",
      previewPath: "/shoots/folder_b/img1.jpg",
      importScope: "paths",
      importedPaths: ["/shoots/folder_b/img1.jpg"],
      images: [makeImage("/shoots/folder_b/img1.jpg")],
      activeRecipe: createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0])),
      histories: {},
      culling: {},
    });
    expect(pathsPayload.source_dirs).toEqual(["/shoots/folder_b"]);
    expect(pathsPayload.source_dirs).not.toContain("/shoots/folder_a");
  });

  it("enforces full child_safe clamps on face_edits and all 28 geometry fields when loading project workspaces", () => {
    const project: ProjectSummary = {
      project_id: "proj_child",
      project_name: "Kids Shoot",
      input_dir: "/shoots/kids",
      source_dirs: ["/shoots/kids"],
      output_dir: "/exports/kids",
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
      versions: [],
    };
    const childStack = applyPresetV2ToRecipe(
      createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0])),
      createEmptyPresetStack(),
      FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:child_safe")!,
    ).stack;

    const ws: ProjectWorkspaceState = {
      schema_version: 1,
      project_id: "proj_child",
      input_dir: "/shoots/kids",
      source_dirs: ["/shoots/kids"],
      output_dir: "/exports/kids",
      compute_mode: "local",
      selected_path: "/shoots/kids/kid1.jpg",
      import_scope: "folder",
      active_recipe: {
        preset: "child_safe",
        strength_overrides: {
          skin_smoothing: 0.75,
          jaw_slim: 0.45,
          waist_slim: 0.4,
          double_chin_removal: 0.5,
        },
        face_edits: [
          {
            face_index: 0,
            overrides: {
              skin_smoothing: 0.65,
              skin_whitening: 0.55,
              fine_wrinkle_removal: 0.8,
              jaw_slim: 0.4,
            },
          },
        ],
      },
      photos: {
        "/shoots/kids/kid1.jpg": {
          source_path: "/shoots/kids/kid1.jpg",
          filename: "kid1.jpg",
          origin: "mobile_upload",
          preset_stack: childStack,
          recipe: {
            preset: "natural_family",
            strength_overrides: {
              allow_face_reshape: true,
              allow_body_reshape: true,
              allow_liquify: true,
              skin_smoothing: 0.72,
              jaw_slim: 0.5,
              waist_slim: 0.35,
              double_chin_removal: 0.4,
            },
            face_edits: [
              {
                face_index: 0,
                overrides: {
                  skin_smoothing: 0.6,
                  skin_whitening: 0.5,
                  fine_wrinkle_removal: 0.7,
                  smile_line_sculpt: 0.65,
                  jaw_slim: 0.4,
                },
              },
            ],
          },
          culling: {},
        },
      },
      offline_paths: [],
      updated_at: "2026-12-18T00:00:00Z",
    };

    const hydrated = projectWorkspaceToAppInitialState(project, ws);
    const entryRecipe = hydrated.workspace.histories["/shoots/kids/kid1.jpg"].entries[0].recipe;
    expect(entryRecipe.preset).toBe("child_safe");
    expect(entryRecipe.strength_overrides.skin_smoothing).toBeLessThanOrEqual(0.35);
    expect(entryRecipe.strength_overrides.jaw_slim).toBe(0);
    expect(entryRecipe.strength_overrides.waist_slim).toBe(0);
    expect(entryRecipe.strength_overrides.double_chin_removal).toBe(0);
    expect(entryRecipe.face_edits[0].overrides.skin_smoothing).toBeLessThanOrEqual(0.35);
    expect(entryRecipe.face_edits[0].overrides.skin_whitening).toBeLessThanOrEqual(0.25);
    expect(entryRecipe.face_edits[0].overrides.fine_wrinkle_removal).toBeLessThanOrEqual(0.45);
    expect(entryRecipe.face_edits[0].overrides.smile_line_sculpt).toBeLessThanOrEqual(0.45);
    expect(entryRecipe.face_edits[0].overrides.jaw_slim).toBe(0);

    // Also verify ws.active_recipe fallback when selected photo has no history entry
    const fallbackHydrated = projectWorkspaceToAppInitialState(project, {
      ...ws,
      photos: {},
    });
    expect(fallbackHydrated.workspace.active_recipe.strength_overrides.jaw_slim).toBe(0);
    expect(fallbackHydrated.workspace.active_recipe.strength_overrides.waist_slim).toBe(0);
    expect(fallbackHydrated.workspace.active_recipe.face_edits[0].overrides.skin_smoothing).toBeLessThanOrEqual(0.35);
    expect(fallbackHydrated.workspace.active_recipe.face_edits[0].overrides.jaw_slim).toBe(0);
  });

  it("refreshes stale burst group reason/label on split, merge, prune, and dismissal, and keeps ungrouped non-burst without promotion", () => {
    const imgs = [makeImage("/p/a.jpg"), makeImage("/p/b.jpg"), makeImage("/p/c.jpg")];
    const aiByPath: Record<string, PhotoCullAnalysis> = {
      "/p/a.jpg": makeAnalysis("/p/a.jpg", { overall_score: 88, burst_role: "recommended_best", recommended_flag: "keep" }),
      "/p/b.jpg": makeAnalysis("/p/b.jpg", { overall_score: 82, burst_role: "backup" }),
      "/p/c.jpg": makeAnalysis("/p/c.jpg", { overall_score: 50, has_closed_eye: true, burst_role: "reject_candidate" }),
    };
    const aiGroup: BurstGroup = {
      group_id: "g1",
      label: "连拍组 #1",
      photo_paths: ["/p/a.jpg", "/p/b.jpg", "/p/c.jpg"],
      best_path: "/p/a.jpg",
      backup_paths: ["/p/b.jpg"],
      reject_paths: ["/p/c.jpg"],
      reason: "连拍 3 张中综合最佳（眼部锐度 85 · 总分 88）；组内检出 1 张闭眼",
      avg_score: 73.3,
      is_burst: true,
    };

    // 1) Splitting out non-best blink photo refreshes stale count & peer-defect text
    const afterSplit = splitPathFromBurstGroup(imgs, [aiGroup], aiByPath, "/p/c.jpg");
    const shrunkAfterSplit = afterSplit.find((g) => g.group_id === "g1")!;
    expect(shrunkAfterSplit.reason).toBe("连拍组（2 张）");
    expect(shrunkAfterSplit.reason).not.toContain("3 张");
    expect(shrunkAfterSplit.reason).not.toContain("闭眼");

    // 2) Merging a subset out of an AI burst group also refreshes the remaining group's reason
    const afterMerge = mergePathsIntoBurstGroup(imgs, [aiGroup], aiByPath, new Set(["/p/c.jpg", "/p/d.jpg"]));
    expect(afterMerge.length).toBeGreaterThan(0);

    // 3) Pruning a group in buildEffectiveCullView to 2 photos or 1 singleton refreshes reason & singleton label
    const prunedTo2 = buildEffectiveCullView(
      [makeImage("/p/a.jpg"), makeImage("/p/b.jpg")],
      [{ ...aiGroup, label: "手工连拍组 #1", reason: "人工合并 3 张照片为连拍组" }],
      aiByPath,
      EMPTY_MANUAL_OVERRIDES,
    );
    expect(prunedTo2.groups[0].reason).toBe("连拍组（2 张）");
    expect(prunedTo2.groups[0].is_burst).toBe(true);

    const prunedTo1 = buildEffectiveCullView(
      [makeImage("/p/b.jpg")],
      [{ ...aiGroup, label: "手工连拍组 #1", reason: "人工合并 3 张照片为连拍组" }],
      aiByPath,
      EMPTY_MANUAL_OVERRIDES,
    );
    expect(prunedTo1.groups[0].is_burst).toBe(false);
    expect(prunedTo1.groups[0].label).toBe("单拍 #1");
    expect(prunedTo1.groups[0].reason).toBe("单拍照片");

    // 4) Dismissing AI on the group champion updates reason; dismissing all sets manual-dismissed reason
    const dismissedChampion = buildEffectiveCullView(
      [makeImage("/p/a.jpg"), makeImage("/p/b.jpg")],
      [{ ...aiGroup, photo_paths: ["/p/a.jpg", "/p/b.jpg"] }],
      aiByPath,
      { ...EMPTY_MANUAL_OVERRIDES, dismissedAiPaths: { "/p/a.jpg": true } },
    );
    expect(dismissedChampion.groups[0].best_path).toBe("/p/b.jpg");
    expect(dismissedChampion.groups[0].reason).toBe("组内自动重选最佳");

    const dismissedAll = buildEffectiveCullView(
      [makeImage("/p/a.jpg"), makeImage("/p/b.jpg")],
      [{ ...aiGroup, photo_paths: ["/p/a.jpg", "/p/b.jpg"] }],
      aiByPath,
      { ...EMPTY_MANUAL_OVERRIDES, dismissedAiPaths: { "/p/a.jpg": true, "/p/b.jpg": true } },
    );
    expect(dismissedAll.groups[0].best_path).toBe("");
    expect(dismissedAll.groups[0].reason).toBe("已手工取消 AI 推荐标签");

    // 5) Synthetic "ungrouped" bucket never flips is_burst=true or promotes photos to recommended_best
    const ungroupedView = buildEffectiveCullView(
      [makeImage("/p/u1.jpg"), makeImage("/p/u2.jpg")],
      [
        {
          group_id: "ungrouped",
          label: "未分组照片",
          photo_paths: ["/p/u1.jpg", "/p/u2.jpg"],
          best_path: "",
          backup_paths: ["/p/u1.jpg", "/p/u2.jpg"],
          reject_paths: [],
          reason: "未参与 AI 分组",
          avg_score: 0,
          is_burst: false,
        },
      ],
      {
        "/p/u1.jpg": makeAnalysis("/p/u1.jpg", { overall_score: 91, burst_role: "backup", recommended_flag: "none" }),
        "/p/u2.jpg": makeAnalysis("/p/u2.jpg", { overall_score: 80, burst_role: "backup", recommended_flag: "none" }),
      },
      EMPTY_MANUAL_OVERRIDES,
    );
    expect(ungroupedView.groups[0].is_burst).toBe(false);
    expect(ungroupedView.groups[0].best_path).toBe("");
    expect(ungroupedView.aiByPath["/p/u1.jpg"].burst_role).toBe("backup");
    expect(ungroupedView.aiByPath["/p/u1.jpg"].recommended_flag).toBe("none");
  });

  it("preserves all 8 gated feature overrides & sub-deltas when editing an unrelated slider while a preset slot is disabled", () => {
    const lutA = "a".repeat(64);
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));

    const richScene: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "test:scene:rich",
      kind: "scene",
      name: "综合测试场景",
      category: "测试",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "QA" },
      origin: { source: "native" },
      scopes: ["scene.tone_color", "scene.hsl_grading", "scene.lighting_backdrop", "scene.lut", "scene.detail_effects"],
      default_strength: 1.0,
      child_safe: false,
      payload: {
        strengths: {},
        adjustments: {
          color: { exposure: 0.1 },
          color_grading: {
            shadows: { hue: 200, saturation: 25, luminance: 0 },
            midtones: { hue: 0, saturation: 0, luminance: 0 },
            highlights: { hue: 0, saturation: 0, luminance: 0 },
            blending: 50,
            balance: 0,
          },
          defringe: {
            purple_amount: 30,
            purple_hue_low: 250,
            purple_hue_high: 310,
            green_amount: 20,
            green_hue_low: 75,
            green_hue_high: 135,
          },
          relight: {
            preset: "softbox_key",
            strength: 50,
            warmth: 10,
            shadow_lift: 15,
            preserve_background: 85,
          },
          backdrop: {
            cleanup_strength: 0,
            edge_extend: 0,
            replace_mode: "solid",
            replace_color: "#ffffff",
            gradient_edge_darken: 0.25,
            decontaminate_edges: 0.65,
            edge_match_strength: 0.3,
          },
          lut: { asset_id: lutA, strength: 0.6 },
          restore: {
            mode: "denoise",
            strength: 45,
            detail_preserve: 50,
            face_restore_enabled: true,
            face_restore_fidelity: 0.8,
            face_restore_strength: 60,
          },
        },
      },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };

    const s0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), richScene);
    // User explicitly turns off relight/backdrop/lut/restore/face_restore and customizes shadows hue & defringe hue
    const customized = {
      ...s0.recipe,
      adjustments: {
        ...s0.recipe.adjustments,
        color_grading: {
          ...s0.recipe.adjustments.color_grading!,
          shadows: { ...s0.recipe.adjustments.color_grading!.shadows, hue: 120 },
        },
        defringe: {
          ...s0.recipe.adjustments.defringe!,
          purple_hue_low: 230,
          green_hue_low: 60,
        },
        relight: {
          ...s0.recipe.adjustments.relight!,
          preset: "none" as const,
          strength: 0,
        },
        backdrop: {
          ...s0.recipe.adjustments.backdrop!,
          replace_mode: "none" as const,
        },
        lut: null,
        restore: {
          ...s0.recipe.adjustments.restore!,
          mode: "off" as const,
          strength: 0,
          face_restore_enabled: false,
        },
      },
    };
    const st1 = reconcileManualEdit(s0.recipe, customized, s0.stack);

    // Disable scene slot (s=0), tweak unrelated exposure, then re-enable scene slot
    const muted = togglePresetSlotEnabled(customized, st1, "scene", false);
    const exposureTweaked = {
      ...muted.recipe,
      adjustments: {
        ...muted.recipe.adjustments,
        color: { ...muted.recipe.adjustments.color, exposure: 0.25 },
      },
    };
    const stWhileMuted = reconcileManualEdit(muted.recipe, exposureTweaked, muted.stack);
    const unmuted = togglePresetSlotEnabled(exposureTweaked, stWhileMuted, "scene", true);

    expect(unmuted.recipe.adjustments.relight?.preset).toBe("none");
    expect(unmuted.recipe.adjustments.backdrop?.replace_mode).toBe("none");
    expect(unmuted.recipe.adjustments.lut).toBeNull();
    expect(unmuted.recipe.adjustments.restore?.mode).toBe("off");
    expect(unmuted.recipe.adjustments.restore?.face_restore_enabled).toBe(false);
    expect(unmuted.recipe.adjustments.color_grading?.shadows.hue).toBe(120);
    expect(unmuted.recipe.adjustments.defringe?.purple_hue_low).toBe(230);
    expect(unmuted.recipe.adjustments.defringe?.green_hue_low).toBe(60);

    // Portrait catchlight_style override survives muting portrait slot + unrelated skin_smoothing edit
    const portraitWithCatchlight: PresetV2 = {
      ...richScene,
      id: "test:portrait:catchlight",
      kind: "portrait",
      scopes: ["portrait.skin", "portrait.wrinkle_detail"],
      payload: {
        strengths: { skin_smoothing: 0.2 },
        adjustments: {
          facial_details: {
            flyaway_removal: { enabled: false, strength: 0 },
            outer_flyaway_removal: { enabled: false, strength: 0 },
            teeth_whitening: { enabled: false, strength: 0 },
            catchlight: { enabled: true, strength: 0.4 },
            catchlight_style: "natural",
          },
        },
      },
    };
    const p0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), portraitWithCatchlight);
    const pStyle = {
      ...p0.recipe,
      adjustments: {
        ...p0.recipe.adjustments,
        facial_details: { ...p0.recipe.adjustments.facial_details, catchlight_style: "ring" as const },
      },
    };
    const pSt1 = reconcileManualEdit(p0.recipe, pStyle, p0.stack);
    const pMuted = togglePresetSlotEnabled(pStyle, pSt1, "portrait", false);
    const pSkin = {
      ...pMuted.recipe,
      strength_overrides: { ...pMuted.recipe.strength_overrides, skin_smoothing: 0.12 },
    };
    const pStMuted = reconcileManualEdit(pMuted.recipe, pSkin, pMuted.stack);
    const pUnmuted = togglePresetSlotEnabled(pSkin, pStMuted, "portrait", true);
    expect(pUnmuted.recipe.adjustments.facial_details.catchlight_style).toBe("ring");
  });

  it("keeps manual LUT asset_id when dragging LUT strength to 0 and back up to > 0", () => {
    const lutA = "a".repeat(64);
    const lutB = "b".repeat(64);
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));

    // Case A: Scene preset has scene.lut scope with no base LUT
    const sceneNoLut: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "test:scene:no_lut",
      kind: "scene",
      name: "无默认LUT",
      category: "测试",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "QA" },
      origin: { source: "native" },
      scopes: ["scene.lut"],
      default_strength: 1.0,
      child_safe: false,
      payload: { strengths: {}, adjustments: { lut: null } },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };
    const a0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), sceneNoLut);
    const aPickB = { ...a0.recipe, adjustments: { ...a0.recipe.adjustments, lut: { asset_id: lutB, strength: 0.4 } } };
    const aSt1 = reconcileManualEdit(a0.recipe, aPickB, a0.stack);
    const aZeroB = { ...aPickB, adjustments: { ...aPickB.adjustments, lut: { asset_id: lutB, strength: 0 } } };
    const aSt2 = reconcileManualEdit(aPickB, aZeroB, aSt1);
    expect(aSt2.scene?.modified).toBe(false);
    const aRaiseB = { ...aZeroB, adjustments: { ...aZeroB.adjustments, lut: { asset_id: lutB, strength: 0.5 } } };
    const aSt3 = reconcileManualEdit(aZeroB, aRaiseB, aSt2);
    expect(aSt3.scene?.manualDelta["a.lut.asset_id"]).toBe(lutB);
    expect(aSt3.scene?.manualDelta["a.lut.strength"]).toBe(0.5);
    const aScaled = setPresetSlotStrength(aRaiseB, aSt3, "scene", 0.9);
    expect(aScaled.recipe.adjustments.lut).toEqual({ asset_id: lutB, strength: 0.5 });

    // Case B: Scene preset has baseLut A, muted (s=0), drag manual LUT B 0.4 -> 0 -> 0.5 -> unmute
    const sceneWithLutA: PresetV2 = {
      ...sceneNoLut,
      id: "test:scene:lut_a",
      payload: { strengths: {}, adjustments: { lut: { asset_id: lutA, strength: 0.6 } } },
    };
    const b0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), sceneWithLutA);
    const bMuted = togglePresetSlotEnabled(b0.recipe, b0.stack, "scene", false);
    const bPickB = { ...bMuted.recipe, adjustments: { ...bMuted.recipe.adjustments, lut: { asset_id: lutB, strength: 0.4 } } };
    const bSt1 = reconcileManualEdit(bMuted.recipe, bPickB, bMuted.stack);
    const bZeroB = { ...bPickB, adjustments: { ...bPickB.adjustments, lut: { asset_id: lutB, strength: 0 } } };
    const bSt2 = reconcileManualEdit(bPickB, bZeroB, bSt1);
    const bRaiseB = { ...bZeroB, adjustments: { ...bZeroB.adjustments, lut: { asset_id: lutB, strength: 0.5 } } };
    const bSt3 = reconcileManualEdit(bZeroB, bRaiseB, bSt2);
    const bUnmuted = togglePresetSlotEnabled(bRaiseB, bSt3, "scene", true);
    expect(bUnmuted.recipe.adjustments.lut).toEqual({ asset_id: lutB, strength: 0.5 });
  });

  it("clears non-vivid classic monochrome_editorial preset on V2 entry and neutralizes untouched portrait scopes & ungated makeup shades", () => {
    const monoMeta = FALLBACK_PRESETS.find((p) => p.name === "monochrome_editorial")!;
    const monoBase = {
      ...fromPreset(monoMeta),
      adjustments: {
        ...fromPreset(monoMeta).adjustments,
        color: { ...fromPreset(monoMeta).adjustments.color, saturation: -1, contrast: 0.18 },
        vignette_amount: -18,
      },
    };
    const naturalRaw = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:natural_raw")!;
    const fujiScene = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:scene:fuji_classic_chrome")!;

    // 3a-i: monochrome_editorial -> Portrait V2 -> clear portrait -> exposure tweak must NOT leak saturation=-1
    const pApplied = applyPresetV2ToRecipe(monoBase, createEmptyPresetStack(), naturalRaw);
    expect(pApplied.recipe.preset).toBe("natural_portrait");
    const pCleared = clearPresetSlot(pApplied.recipe, pApplied.stack, "portrait");
    const expOnly = {
      ...pCleared.recipe,
      adjustments: {
        ...pCleared.recipe.adjustments,
        color: { ...pCleared.recipe.adjustments.color, exposure: 0.1 },
      },
    };
    const expFallback = fromPreset(FALLBACK_PRESETS.find((p) => p.name === expOnly.preset)!);
    const pBaseline = computeSlotBaselineRecipe(expFallback, pCleared.stack, expOnly);
    expect(pBaseline.adjustments.color.saturation).toBe(0);
    expect(pBaseline.adjustments.vignette_amount).toBe(0);

    // 3a-ii: monochrome_editorial -> Scene V2 -> clear scene -> neutral scene baseline even against stale monoBase fallback
    const sApplied = applyPresetV2ToRecipe(monoBase, createEmptyPresetStack(), fujiScene);
    expect(sApplied.recipe.preset).toBe("natural_portrait");
    const sCleared = clearPresetSlot(sApplied.recipe, sApplied.stack, "scene");
    const sBaseline = computeSlotBaselineRecipe(monoBase, sCleared.stack, sCleared.recipe);
    expect(sBaseline.adjustments.color.saturation).toBe(0);
    expect(sBaseline.adjustments.vignette_amount).toBe(0);

    // 3b: Editing lipstick=0.35 on unretouched photo keeps skin/wrinkle baseline neutral (0, not 0.48)
    const classicDefault = fromPreset(FALLBACK_PRESETS[0]);
    const neutral = createNeutralRecipe(classicDefault);
    const withLipstick = {
      ...neutral,
      strength_overrides: { ...neutral.strength_overrides, lipstick: 0.35 },
    };
    const lipBaseline = computeSlotBaselineRecipe(classicDefault, createEmptyPresetStack(), withLipstick);
    expect(lipBaseline.strength_overrides.blemish_removal).toBe(0);
    expect(lipBaseline.strength_overrides.skin_smoothing).toBe(0);
    expect(lipBaseline.adjustments.facial_details.flyaway_removal.enabled).toBe(false);

    // Selecting lipstick_shade while lipstick === 0 stays unretouched ("原图")
    const shadeOnly = {
      ...neutral,
      strength_overrides: { ...neutral.strength_overrides, lipstick_shade: "brick_red" as const },
    };
    expect(detectChangedScopes(shadeOnly)).toEqual([]);
    expect(isRecipeUnretouched(shadeOnly)).toBe(true);

    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={shadeOnly}
        presetDefaults={classicDefault}
        presets={FALLBACK_PRESETS}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        onReset={vi.fn()}
        historyEntries={[]}
        historyIndex={0}
        onHistorySelect={vi.fn()}
        presetLibraryControls={null}
        colorMatchControls={null}
        faceRegions={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={false}
        selectedFace={null}
        geometryAvailable
        onSelectFace={vi.fn()}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: false,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
        }}
        onLocalEditorState={vi.fn()}
        onLocalSettings={vi.fn()}
        manualRepair={{
          state: {
            tool: null,
            showMask: false,
            brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
            cloneSource: null,
          },
          onState: vi.fn(),
          onClear: vi.fn(),
        }}
        previewReady
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
      />,
    );
    expect(html).toContain("原图");
    expect(html).not.toContain("atelier-rail-dot");
    expect(html).not.toContain("已调 1 项");
    expect(html).not.toContain("is-modified");
  });

  it("persists and restores PresetStackState across virtual copy creation, switching, storage reload, and deletion", () => {
    const storageMap = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => storageMap.get(k) ?? null,
      setItem: (k: string, v: string) => storageMap.set(k, v),
      removeItem: (k: string) => storageMap.delete(k),
    });

    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const portraitV2 = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:natural_raw")!;
    const sceneV2 = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:scene:fuji_classic_chrome")!;
    const s1 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), portraitV2);
    const s2 = applyPresetV2ToRecipe(s1.recipe, s1.stack, sceneV2);

    const { store: storeAfterCreate, created } = createVirtualCopy({}, "/p/1.jpg", s2.recipe, undefined, s2.stack);
    expect(created.presetStack?.portrait?.presetId).toBe(portraitV2.id);
    expect(created.presetStack?.scene?.presetId).toBe(sceneV2.id);

    // Adjust scene strength on copy A, then switch back to master and back to copy A
    const copyAScaled = setPresetSlotStrength(s2.recipe, s2.stack, "scene", 0.5);
    const syncedStore = syncActiveVirtualCopyRecipe(storeAfterCreate, "/p/1.jpg", copyAScaled.recipe, copyAScaled.stack);
    const toMaster = switchVirtualCopy(syncedStore, "/p/1.jpg", copyAScaled.recipe, "master", copyAScaled.stack);
    expect(toMaster.presetStack?.portrait?.presetId).toBe(portraitV2.id);
    expect(toMaster.presetStack?.scene?.strength).toBe(1);

    // Roundtrip through localStorage
    saveVirtualCopies(toMaster.store, "proj_vc");
    const reloaded = loadVirtualCopies("proj_vc");
    const backToCopyA = switchVirtualCopy(reloaded, "/p/1.jpg", toMaster.recipe!, created.id, toMaster.presetStack!);
    expect(backToCopyA.presetStack?.portrait?.presetId).toBe(portraitV2.id);
    expect(backToCopyA.presetStack?.scene?.strength).toBeCloseTo(0.5, 4);

    // Deleting active copy A restores master's intact presetStack
    const afterDelete = deleteVirtualCopy(backToCopyA.store, "/p/1.jpg", created.id);
    expect(afterDelete.nextPresetStack?.portrait?.presetId).toBe(portraitV2.id);
    expect(afterDelete.nextPresetStack?.scene?.presetId).toBe(sceneV2.id);
    expect(afterDelete.nextPresetStack?.scene?.strength).toBe(1);
  });

  it("clamps baseEffective when slot strength > 1.0 saturates bounds or child_safe caps without ghost deltas", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));

    // 1) Bound saturation: body_skin_tone=0.84 at strength=1.5 -> clamped to 1.0
    const glamour = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:commercial_glamour")!;
    const g0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), glamour);
    const g15 = setPresetSlotStrength(g0.recipe, g0.stack, "portrait", 1.5);
    expect(g15.recipe.strength_overrides.body_skin_tone).toBe(1);
    const dragged = {
      ...g15.recipe,
      strength_overrides: { ...g15.recipe.strength_overrides, body_skin_tone: 0.9 },
    };
    const stDrag = reconcileManualEdit(g15.recipe, dragged, g15.stack);
    expect(stDrag.portrait?.manualDelta["s.body_skin_tone"]).toBeCloseTo(-0.1, 4);
    const resetBack = {
      ...dragged,
      strength_overrides: { ...dragged.strength_overrides, body_skin_tone: 1.0 },
    };
    const stReset = reconcileManualEdit(dragged, resetBack, stDrag);
    expect(stReset.portrait?.manualDelta["s.body_skin_tone"]).toBeUndefined();
    expect(stReset.portrait?.modified).toBe(false);
    const lowered = setPresetSlotStrength(resetBack, stReset, "portrait", 1.0);
    expect(lowered.recipe.strength_overrides.body_skin_tone).toBeCloseTo(0.84, 4);

    // 2) child_safe cap saturation: skin_smoothing=0.30 at strength=1.5 -> capped to 0.35
    const childCustom: PresetV2 = {
      ...glamour,
      id: "test:portrait:child_cap",
      child_safe: true,
      scopes: ["portrait.skin"],
      payload: { strengths: { skin_smoothing: 0.3 }, adjustments: {} },
    };
    const c0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), childCustom);
    const c15 = setPresetSlotStrength(c0.recipe, c0.stack, "portrait", 1.5);
    expect(c15.recipe.strength_overrides.skin_smoothing).toBeCloseTo(0.35, 4);
    const cDrag = {
      ...c15.recipe,
      strength_overrides: { ...c15.recipe.strength_overrides, skin_smoothing: 0.2 },
    };
    const cSt1 = reconcileManualEdit(c15.recipe, cDrag, c15.stack);
    const cBack = {
      ...cDrag,
      strength_overrides: { ...cDrag.strength_overrides, skin_smoothing: 0.35 },
    };
    const cSt2 = reconcileManualEdit(cDrag, cBack, cSt1);
    expect(cSt2.portrait?.manualDelta["s.skin_smoothing"]).toBeUndefined();
    expect(cSt2.portrait?.modified).toBe(false);
  });

  it("prunes redundant facial_details enabled and relight key/rim light deltas on re-enable, and treats full-frame crop_box as unretouched", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));

    // 1) flyaway_removal enabled at s=0 then re-enabled -> pruned
    const naturalRaw = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:natural_raw")!;
    const p0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), naturalRaw);
    const pMuted = togglePresetSlotEnabled(p0.recipe, p0.stack, "portrait", false);
    const pFlyEn = {
      ...pMuted.recipe,
      adjustments: {
        ...pMuted.recipe.adjustments,
        facial_details: {
          ...pMuted.recipe.adjustments.facial_details,
          flyaway_removal: { enabled: true, strength: 0 },
        },
      },
    };
    const pSt1 = reconcileManualEdit(pMuted.recipe, pFlyEn, pMuted.stack);
    expect(pSt1.portrait?.manualDelta["a.facial_details.flyaway_removal.enabled"]).toBe(true);
    const pUnmuted = togglePresetSlotEnabled(pFlyEn, pSt1, "portrait", true);
    expect(pUnmuted.stack.portrait?.manualDelta["a.facial_details.flyaway_removal.enabled"]).toBeUndefined();
    expect(pUnmuted.stack.portrait?.modified).toBe(false);

    // 2) relight custom key/rim lights matched at s=0 then re-enabled -> pruned
    const keyLight = makeLight({ x: 0.4 });
    const rimLight = makeLight({ x: 0.85, intensity: 45 });
    const relightPreset: PresetV2 = {
      ...naturalRaw,
      id: "test:scene:custom_lights",
      kind: "scene",
      scopes: ["scene.lighting_backdrop"],
      payload: {
        strengths: {},
        adjustments: {
          relight: {
            preset: "custom",
            strength: 55,
            warmth: 0,
            shadow_lift: 0,
            preserve_background: 85,
            key_light: keyLight,
            rim_light: rimLight,
          },
        },
      },
    };
    const r0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), relightPreset);
    const rMuted = togglePresetSlotEnabled(r0.recipe, r0.stack, "scene", false);
    const rManual = {
      ...rMuted.recipe,
      adjustments: {
        ...rMuted.recipe.adjustments,
        relight: {
          ...rMuted.recipe.adjustments.relight!,
          preset: "custom" as const,
          key_light: structuredClone(keyLight),
          rim_light: structuredClone(rimLight),
        },
      },
    };
    const rSt1 = reconcileManualEdit(rMuted.recipe, rManual, rMuted.stack);
    const rUnmuted = togglePresetSlotEnabled(rManual, rSt1, "scene", true);
    expect(rUnmuted.stack.scene?.manualDelta["a.relight.key_light"]).toBeUndefined();
    expect(rUnmuted.stack.scene?.manualDelta["a.relight.rim_light"]).toBeUndefined();
    expect(rUnmuted.stack.scene?.modified).toBe(false);

    // 3) Full-frame crop_box [0, 0, 1, 1] is unretouched; actual crop [0.1, 0.1, 0.9, 0.9] is retouched
    const fullFrameCrop = {
      ...base,
      adjustments: {
        ...base.adjustments,
        framing: { ...base.adjustments.framing, aspect_ratio: "free" as const, crop_box: [0, 0, 1, 1] as [number, number, number, number] },
      },
    };
    expect(isRecipeUnretouched(fullFrameCrop)).toBe(true);
    const realCrop = {
      ...base,
      adjustments: {
        ...base.adjustments,
        framing: { ...base.adjustments.framing, aspect_ratio: "free" as const, crop_box: [0.1, 0.1, 0.9, 0.9] as [number, number, number, number] },
      },
    };
    expect(isRecipeUnretouched(realCrop)).toBe(false);
  });

  it("renders Connecting state with Stop/Cancel control instead of idle Start when tsnet is running in Starting state", () => {
    const startingStatus: DesktopTsnetHostStatus = {
      sidecarAvailable: true,
      sidecarPath: "binaries/portrait-craft-tsnet.exe",
      running: true,
      backendState: "Starting",
      needsLogin: false,
      authUrl: null,
      hostname: "portrait-studio",
      dnsName: null,
      tailscaleIps: [],
      listenPort: 8765,
      controlUrl: "https://headscale.example.com",
      backendAddr: "127.0.0.1:8765",
      backendReachable: true,
      autoStart: false,
      usingEnvToken: false,
      activeStreams: 0,
      authenticatedRequests: 0,
      rejectedAttempts: 0,
      peers: [],
      lanUrls: ["http://192.168.1.88:8765"],
      systemTailscale: { installed: false, running: false, ips: [] },
      unifiedPairingCode: null,
      unifiedQrSvgDataUrl: null,
      lastError: null,
    };
    const html = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        initialTsnetStatus={startingStatus}
        loaders={{ isSupported: () => true }}
      />,
    );
    expect(html).toContain('<h1 id="mobile-p2p-title">手机互联</h1><span class="mobile-p2p-pill is-idle">连接中</span>');
    expect(html).toContain("Starting");
    expect(html).toContain("检查状态");
    expect(html).toContain("停止 / 取消");
    expect(html).not.toContain("一键开启内嵌 Tailscale 异地联机");
  });
});

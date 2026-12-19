import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BurstEyeMatrixView } from "./BurstEyeMatrixView";
import { EditWorkbench } from "./EditWorkbench";
import { EyeLoupePanel } from "./EyeLoupePanel";
import { resolveLocalMaskCursorDiameter } from "./LocalMaskCanvas";
import { PersonalMaxQualityPanel } from "./PersonalMaxQualityPanel";
import { inspectPaths } from "../services/client";
import { buildEffectiveCullView, EMPTY_MANUAL_OVERRIDES } from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  reconcileManualEdit,
  togglePresetSlotEnabled,
} from "../services/presetStack";
import { createNeutralRecipe, fromPreset } from "../services/recipes";
import { syncRecipeFields, undoSelectiveRecipeSync } from "../services/recipeSync";
import type {
  BurstGroup,
  FolderInspection,
  PersonalCloudStatus,
  PhotoCullAnalysis,
} from "../types/api";

const originalFetch = globalThis.fetch;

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
    overall_score: 72,
    eye_open_score: 85,
    focus_score: 78,
    expression_score: 75,
    exposure_composition_score: 70,
    face_count: 1,
    faces: [
      {
        face_index: 0,
        label: "人物 1",
        face_box: [0.2, 0.2, 0.4, 0.4],
        eye_crop_box: [0.25, 0.25, 0.3, 0.15],
        left_eye_box: [0.26, 0.28, 0.1, 0.06],
        right_eye_box: [0.42, 0.28, 0.1, 0.06],
        ear_left: 0.3,
        ear_right: 0.3,
        ear_effective: 0.3,
        eye_status: "open",
        pupil_contrast: 0.8,
        eye_sharpness: 82,
        focus_status: "sharp",
        smile_score: 0.7,
        mouth_open_ratio: 0.1,
        awkward_mouth: false,
        gaze_score: 0.9,
        overexposed_ratio: 0,
        underexposed_ratio: 0,
        edge_clipped: false,
        yaw_deg: 0,
        pitch_deg: 0,
        face_score: 80,
        issues: [],
      },
    ],
    has_closed_eye: false,
    has_blurry_eye: false,
    has_awkward_mouth: false,
    closed_eye_faces: [],
    blurry_eye_faces: [],
    awkward_mouth_faces: [],
    burst_group_id: "g_burst",
    burst_rank: 2,
    burst_role: "backup",
    recommended_flag: "none",
    recommended_rating: 3,
    recommendation_reason: "备选帧",
    tags: [],
    cached: false,
    duration_ms: 8,
    ...overrides,
  };
}

describe("Strict Audit Round 11 regression tests", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("forwards allow_missing only when requested in inspectPaths client helper", async () => {
    const calls: string[] = [];
    globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      calls.push(String(init?.body ?? ""));
      return new Response(
        JSON.stringify({
          folder: "/p",
          exists: true,
          total_files: 1,
          supported_images: 1,
          raw_count: 0,
          raster_count: 1,
          images: [makeImage("/p/a.jpg")],
          warnings: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }) as typeof fetch;

    await inspectPaths(["/p/a.jpg"], false);
    await inspectPaths(["/p/a.jpg", "/p/missing.jpg"], false, true);

    expect(JSON.parse(calls[0])).toEqual({ paths: ["/p/a.jpg"], recursive: false });
    expect(JSON.parse(calls[1])).toEqual({
      paths: ["/p/a.jpg", "/p/missing.jpg"],
      recursive: false,
      allow_missing: true,
    });
  });

  it("hides manual-best and split controls in EyeLoupePanel on singletons and ungrouped buckets", () => {
    const singletonGroup: BurstGroup = {
      group_id: "single_1",
      label: "单拍 #1",
      photo_paths: ["/p/solo.jpg"],
      best_path: "",
      backup_paths: [],
      reject_paths: [],
      reason: "单拍",
      avg_score: 72,
      is_burst: false,
    };
    const ungrouped: BurstGroup = {
      group_id: "ungrouped",
      label: "未分组",
      photo_paths: ["/p/a.jpg", "/p/b.jpg"],
      best_path: "",
      backup_paths: [],
      reject_paths: [],
      reason: "未分组",
      avg_score: 0,
      is_burst: false,
    };

    const soloAiHtml = renderToStaticMarkup(
      <EyeLoupePanel
        photoPath="/p/solo.jpg"
        filename="solo.jpg"
        analysis={makeAnalysis("/p/solo.jpg", { burst_group_id: "single_1", burst_role: "backup" })}
        group={singletonGroup}
        onSetManualBest={vi.fn()}
        onSplitFromGroup={vi.fn()}
      />,
    );
    expect(soloAiHtml).not.toContain("设为组内最佳");
    expect(soloAiHtml).not.toContain("拆分为独立组");

    const ungroupedPreAiHtml = renderToStaticMarkup(
      <EyeLoupePanel
        photoPath="/p/a.jpg"
        filename="a.jpg"
        group={ungrouped}
        onSetManualBest={vi.fn()}
        onSplitFromGroup={vi.fn()}
      />,
    );
    expect(ungroupedPreAiHtml).not.toContain("设为组内最佳");
    expect(ungroupedPreAiHtml).not.toContain("拆分为独立组");

    const ungroupedAiHtml = renderToStaticMarkup(
      <EyeLoupePanel
        photoPath="/p/a.jpg"
        filename="a.jpg"
        analysis={makeAnalysis("/p/a.jpg", { burst_group_id: "ungrouped", burst_role: "backup" })}
        group={ungrouped}
        onSetManualBest={vi.fn()}
        onSplitFromGroup={vi.fn()}
      />,
    );
    expect(ungroupedAiHtml).not.toContain("设为组内最佳");
    expect(ungroupedAiHtml).not.toContain("拆分为独立组");
  });

  it("hides set-best buttons in BurstEyeMatrixView for 1-photo singleton groups even when analysis has burst_group_id", () => {
    const singletonGroup: BurstGroup = {
      group_id: "single_1",
      label: "单拍 #1",
      photo_paths: ["/p/solo.jpg"],
      best_path: "/p/solo.jpg",
      backup_paths: [],
      reject_paths: [],
      reason: "单拍",
      avg_score: 72,
      is_burst: false,
    };
    const html = renderToStaticMarkup(
      <BurstEyeMatrixView
        visibleImages={[makeImage("/p/solo.jpg")]}
        currentPath="/p/solo.jpg"
        groups={[singletonGroup]}
        aiByPath={{ "/p/solo.jpg": makeAnalysis("/p/solo.jpg", { burst_group_id: "single_1" }) }}
        culling={{}}
        selectedGroupId="single_1"
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onCull={vi.fn()}
        onSetManualBest={vi.fn()}
      />,
    );
    expect(html).not.toMatch(/设最佳<\/button>/);
    expect(html).not.toContain("已最佳");
    expect(html).not.toContain("手工设为组内最佳");
  });

  it("ignores orphaned forcedBestByGroup overrides in buildEffectiveCullView when a burst shrinks to 1 photo", () => {
    const shrunkGroup: BurstGroup = {
      group_id: "g1",
      label: "连拍组 #1",
      photo_paths: ["/p/a.jpg"],
      best_path: "/p/a.jpg",
      backup_paths: [],
      reject_paths: [],
      reason: "拆分后仅剩 1 张",
      avg_score: 72,
      is_burst: false,
    };
    const overrides = {
      ...EMPTY_MANUAL_OVERRIDES,
      forcedBestByGroup: { g1: "/p/a.jpg" },
    };
    const view = buildEffectiveCullView(
      [{ path: "/p/a.jpg", filename: "a.jpg" }],
      [shrunkGroup],
      { "/p/a.jpg": makeAnalysis("/p/a.jpg", { burst_group_id: "g1", burst_role: "backup" }) },
      overrides,
    );
    expect(view.manualBestPaths.has("/p/a.jpg")).toBe(false);
    expect(view.aiByPath["/p/a.jpg"].manual_best).not.toBe(true);
    expect(view.aiByPath["/p/a.jpg"].tags).not.toContain("人工最佳");
  });

  it("recomputes LocalMaskCanvas cursor diameter reactively when brush.size or canvasSize changes", () => {
    const framing = fromPreset(FALLBACK_PRESETS[0]).adjustments.framing;
    const d1 = resolveLocalMaskCursorDiameter(0.1, [1000, 1000], framing, [500, 500]);
    const d2 = resolveLocalMaskCursorDiameter(0.24, [1000, 1000], framing, [500, 500]);
    const dZoomed = resolveLocalMaskCursorDiameter(0.1, [1000, 1000], framing, [1000, 1000]);
    expect(d1).toBeCloseTo(50, 4);
    expect(d2).toBeCloseTo(120, 4);
    expect(dZoomed).toBeCloseTo(100, 4);
    expect(resolveLocalMaskCursorDiameter(0.1, [1000, 1000], framing, [0, 0])).toBeCloseTo(42, 4);
  });

  it("zeroes and restores all 28 face & body geometry fields under child_safe in recipeSync", () => {
    const source = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "child_safe") ?? FALLBACK_PRESETS[0]);
    source.preset = "child_safe";

    const beforeTarget = fromPreset(FALLBACK_PRESETS[0]);
    beforeTarget.strength_overrides.allow_face_reshape = true;
    beforeTarget.strength_overrides.allow_body_reshape = true;
    beforeTarget.strength_overrides.jaw_slim = 0.42;
    beforeTarget.strength_overrides.eye_size = -0.25;
    beforeTarget.strength_overrides.waist_slim = 0.38;
    beforeTarget.strength_overrides.leg_length = -0.2;
    beforeTarget.face_edits = [
      {
        face_index: 0,
        overrides: {
          jaw_slim: 0.35,
          eye_size: -0.18,
          waist_slim: 0.22,
          leg_length: -0.15,
        },
      },
    ];

    const applied = syncRecipeFields(beforeTarget, source, ["presetBase"]);
    expect(applied.strength_overrides.allow_face_reshape).toBe(false);
    expect(applied.strength_overrides.allow_body_reshape).toBe(false);
    expect(applied.strength_overrides.jaw_slim).toBe(0);
    expect(applied.strength_overrides.eye_size).toBe(0);
    expect(applied.strength_overrides.waist_slim).toBe(0);
    expect(applied.strength_overrides.leg_length).toBe(0);
    expect(applied.face_edits[0].overrides.jaw_slim).toBe(0);
    expect(applied.face_edits[0].overrides.eye_size).toBe(0);
    expect(applied.face_edits[0].overrides.waist_slim).toBe(0);
    expect(applied.face_edits[0].overrides.leg_length).toBe(0);

    const undone = undoSelectiveRecipeSync(applied, beforeTarget, ["presetBase"], applied);
    expect(undone.strength_overrides.jaw_slim).toBe(0.42);
    expect(undone.strength_overrides.eye_size).toBe(-0.25);
    expect(undone.strength_overrides.waist_slim).toBe(0.38);
    expect(undone.strength_overrides.leg_length).toBe(-0.2);
    expect(undone.face_edits[0].overrides.jaw_slim).toBe(0.35);
    expect(undone.face_edits[0].overrides.eye_size).toBe(-0.18);
    expect(undone.face_edits[0].overrides.waist_slim).toBe(0.22);
    expect(undone.face_edits[0].overrides.leg_length).toBe(-0.15);
  });

  it("uses neutral presetDefaults when recipe is unretouched in EditWorkbench so zero false modified indicators render", () => {
    const nonZeroPresetDefaults = fromPreset(FALLBACK_PRESETS[0]);
    const unretouchedRecipe = createNeutralRecipe(nonZeroPresetDefaults);

    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={unretouchedRecipe}
        presetDefaults={nonZeroPresetDefaults}
        presets={FALLBACK_PRESETS}
        historyEntries={[
          { id: "h0", label: "原图", recipe: unretouchedRecipe, created_at: "2026-01-01T00:00:00Z" },
        ]}
        historyIndex={0}
        onHistorySelect={vi.fn()}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        onReset={vi.fn()}
        presetLibraryControls={null}
        colorMatchControls={null}
        previewReady
        faceRegions={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={false}
        selectedFace={null}
        geometryAvailable={true}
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
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
      />,
    );
    expect(html).not.toContain("category-dirty-dot");
    expect(html).not.toContain("is-modified");
  });

  it("does not write a sticky a.lut.asset_id=null delta when clearing a manual LUT while scene slot is disabled", () => {
    const presetLutId = "a".repeat(64);
    const manualLutId = "b".repeat(64);
    const scenePreset = FALLBACK_PRESETS_V2.find((p) => p.kind === "scene")!;
    const sceneWithLut = {
      ...scenePreset,
      scopes: Array.from(new Set([...scenePreset.scopes, "scene.lut" as const])),
      payload: {
        ...scenePreset.payload,
        adjustments: {
          ...scenePreset.payload.adjustments,
          lut: { asset_id: presetLutId, strength: 0.6 },
        },
      },
    };
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), sceneWithLut);
    expect(applied.recipe.adjustments.lut?.asset_id).toBe(presetLutId);

    // Disable scene slot -> effective LUT becomes null
    const disabled = togglePresetSlotEnabled(applied.recipe, applied.stack, "scene", false);
    expect(disabled.recipe.adjustments.lut).toBeNull();

    // User picks a temporary manual LUT while scene slot is disabled
    const withManualLut = structuredClone(disabled.recipe);
    withManualLut.adjustments.lut = { asset_id: manualLutId, strength: 0.4 };
    const stackWithManual = reconcileManualEdit(disabled.recipe, withManualLut, disabled.stack);
    expect(stackWithManual.scene?.manualDelta["a.lut.asset_id"]).toBe(manualLutId);

    // User clears the manual LUT -> must NOT leave sticky null delta that blocks re-enabling preset LUT
    const clearedLut = structuredClone(withManualLut);
    clearedLut.adjustments.lut = null;
    const stackAfterClear = reconcileManualEdit(withManualLut, clearedLut, stackWithManual);
    expect("a.lut.asset_id" in (stackAfterClear.scene?.manualDelta ?? {})).toBe(false);

    // Re-enabling scene slot restores the preset's LUT cleanly
    const reenabled = togglePresetSlotEnabled(clearedLut, stackAfterClear, "scene", true);
    expect(reenabled.recipe.adjustments.lut?.asset_id).toBe(presetLutId);
  });

  it("renders unreachable cloud state distinctly in PersonalMaxQualityPanel", () => {
    const unreachableCloud: PersonalCloudStatus = {
      configured: true,
      base_url: "https://gpu.example.com",
      has_token: true,
      status: "unreachable",
      capabilities: null,
      error: "502 Bad Gateway",
    };
    const html = renderToStaticMarkup(
      <PersonalMaxQualityPanel initialCloud={unreachableCloud} />,
    );
    expect(html).toContain("云端连接不可达");
    expect(html).not.toContain("未连接 · 仅使用本机显卡");
  });
});

import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PhotoLibrary } from "./PhotoLibrary";
import { PortraitRetouchSections } from "./workbench/PortraitRetouchSections";
import {
  isModelAvailableInEditor,
  summarizeModelDownloads,
} from "../services/aiModelStatus";
import { buildBurstEyeMatrix } from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  enforceChildSafeOnRecipe,
  isRecipeUnretouched,
  reconcileManualEdit,
} from "../services/presetStack";
import {
  createNeutralRecipe,
  DEFAULT_FACIAL_DETAIL_STRENGTHS,
  fromPreset,
} from "../services/recipes";
import type { AIModelSpec, BurstGroup, PhotoCullAnalysis } from "../types/api";

function makeFlawedAnalysis(path: string, score: number): PhotoCullAnalysis {
  return {
    path,
    filename: path.split("/").pop() || path,
    is_raw: false,
    width: 1200,
    height: 1600,
    captured_at: null,
    overall_score: score,
    eye_open_score: 20,
    focus_score: score,
    expression_score: score,
    exposure_composition_score: score,
    face_count: 1,
    faces: [
      {
        face_index: 0,
        label: "人物 1",
        face_box: [0.2, 0.2, 0.4, 0.4],
        eye_crop_box: [0.25, 0.25, 0.3, 0.15],
        left_eye_box: [0.26, 0.28, 0.1, 0.06],
        right_eye_box: [0.42, 0.28, 0.1, 0.06],
        ear_left: 0.12,
        ear_right: 0.11,
        ear_effective: 0.11,
        eye_status: "closed",
        pupil_contrast: 0.4,
        eye_sharpness: 60,
        focus_status: "sharp",
        smile_score: 0.5,
        mouth_open_ratio: 0.1,
        awkward_mouth: false,
        gaze_score: 0.7,
        overexposed_ratio: 0,
        underexposed_ratio: 0,
        edge_clipped: false,
        yaw_deg: 0,
        pitch_deg: 0,
        face_score: 30,
        issues: ["closed_eye"],
      },
    ],
    has_closed_eye: true,
    has_blurry_eye: false,
    has_awkward_mouth: false,
    closed_eye_faces: [0],
    blurry_eye_faces: [],
    awkward_mouth_faces: [],
    burst_group_id: "g_flawed",
    burst_rank: 1,
    burst_role: "reject_candidate",
    recommended_flag: "reject",
    recommended_rating: 1,
    recommendation_reason: "检测到闭眼",
    tags: ["闭眼"],
    cached: false,
    duration_ms: 8,
  };
}

describe("Strict Audit Round 10 regression tests", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("does not crown closed-eye reject_candidate frames or pre-AI singletons as best in buildBurstEyeMatrix", () => {
    const images = [
      { path: "/p/closed1.jpg", filename: "closed1.jpg" },
      { path: "/p/closed2.jpg", filename: "closed2.jpg" },
    ];
    const flawedGroup: BurstGroup = {
      group_id: "g_flawed",
      label: "连拍组 #1",
      photo_paths: ["/p/closed1.jpg", "/p/closed2.jpg"],
      best_path: "/p/closed1.jpg",
      backup_paths: [],
      reject_paths: ["/p/closed1.jpg", "/p/closed2.jpg"],
      reason: "全组闭眼",
      avg_score: 30,
      is_burst: true,
    };
    const aiByPath = {
      "/p/closed1.jpg": makeFlawedAnalysis("/p/closed1.jpg", 35),
      "/p/closed2.jpg": makeFlawedAnalysis("/p/closed2.jpg", 25),
    };

    const matrix = buildBurstEyeMatrix(images, "/p/closed1.jpg", [flawedGroup], aiByPath, {}, { groupId: "g_flawed" });
    expect(matrix.columns[0].isBest).toBe(false);
    expect(matrix.columns[0].closedEyeCount).toBe(1);

    const singletonGroup: BurstGroup = {
      group_id: "single_1",
      label: "单拍 #1",
      photo_paths: ["/p/closed1.jpg"],
      best_path: "/p/closed1.jpg",
      backup_paths: [],
      reject_paths: [],
      reason: "单拍",
      avg_score: 0,
      is_burst: false,
    };
    const singleMatrix = buildBurstEyeMatrix(
      [images[0]],
      "/p/closed1.jpg",
      [singletonGroup],
      {},
      {},
      { groupId: "single_1" },
    );
    expect(singleMatrix.columns[0].isBest).toBe(false);
  });

  it("allows setting top flawed burst photo as manual best in Grid and Compare views, and hides set-best on singletons", () => {
    const images = [
      { path: "/p/a.jpg", filename: "a.jpg", size_bytes: 1000, is_raw: false, modified_at: "2026-01-01T00:00:00Z" },
      { path: "/p/b.jpg", filename: "b.jpg", size_bytes: 1000, is_raw: false, modified_at: "2026-01-01T00:00:00Z" },
    ];
    const flawedGroup: BurstGroup = {
      group_id: "g_flawed",
      label: "连拍组 #1",
      photo_paths: ["/p/a.jpg", "/p/b.jpg"],
      best_path: "/p/a.jpg",
      backup_paths: [],
      reject_paths: ["/p/a.jpg", "/p/b.jpg"],
      reason: "全组闭眼",
      avg_score: 30,
      is_burst: true,
    };
    const aiByPath = {
      "/p/a.jpg": makeFlawedAnalysis("/p/a.jpg", 35),
      "/p/b.jpg": makeFlawedAnalysis("/p/b.jpg", 25),
    };

    const gridHtml = renderToStaticMarkup(
      <PhotoLibrary
        images={images}
        currentPath="/p/a.jpg"
        selectedPaths={new Set(["/p/a.jpg"])}
        culling={{}}
        filter="all"
        viewMode="grid"
        effectiveGroups={[flawedGroup]}
        aiByPath={aiByPath}
        onViewMode={vi.fn()}
        onFilter={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onCull={vi.fn()}
        onSetManualBest={vi.fn()}
      />,
    );
    expect((gridHtml.match(/手工设为组内最佳/g) ?? []).length).toBe(2);

    const singletonGroup: BurstGroup = {
      group_id: "single_1",
      label: "单拍 #1",
      photo_paths: ["/p/a.jpg"],
      best_path: "",
      backup_paths: [],
      reject_paths: [],
      reason: "单拍",
      avg_score: 0,
      is_burst: false,
    };
    const compareSingletonHtml = renderToStaticMarkup(
      <PhotoLibrary
        images={[images[0]]}
        currentPath="/p/a.jpg"
        selectedPaths={new Set(["/p/a.jpg"])}
        culling={{}}
        filter="all"
        viewMode="compare"
        effectiveGroups={[singletonGroup]}
        aiByPath={{}}
        onViewMode={vi.fn()}
        onFilter={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onCull={vi.fn()}
        onSetManualBest={vi.fn()}
      />,
    );
    expect(compareSingletonHtml).not.toContain("设最佳");
  });

  it("treats non-original/non-free framing.aspect_ratio as retouched in isRecipeUnretouched", () => {
    const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    expect(isRecipeUnretouched(neutral)).toBe(true);

    const croppedRatio = structuredClone(neutral);
    croppedRatio.adjustments.framing.aspect_ratio = "1:1";
    croppedRatio.adjustments.framing.crop_box = null;
    expect(isRecipeUnretouched(croppedRatio)).toBe(false);

    const freeNoBox = structuredClone(neutral);
    freeNoBox.adjustments.framing.aspect_ratio = "free";
    freeNoBox.adjustments.framing.crop_box = null;
    expect(isRecipeUnretouched(freeNoBox)).toBe(true);
  });

  it("clears ghost facial_details deltas on ON->OFF toggle and does not mark untouched disabled sliders modified", () => {
    const naturalRaw = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:natural_raw")!;
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), naturalRaw);
    expect(applied.stack.portrait?.modified).toBe(false);
    expect(applied.recipe.adjustments.facial_details.teeth_whitening.enabled).toBe(false);

    // 1. Toggle teeth_whitening ON with seeded default strength
    const toggledOn = structuredClone(applied.recipe);
    toggledOn.adjustments.facial_details.teeth_whitening = {
      enabled: true,
      strength: DEFAULT_FACIAL_DETAIL_STRENGTHS.teeth_whitening,
    };
    const stackOn = reconcileManualEdit(applied.recipe, toggledOn, applied.stack);
    expect(stackOn.portrait?.modified).toBe(true);

    // 2. Toggle teeth_whitening back OFF (strength stays 0.16) -> must clear ghost deltas and modified flag!
    const toggledOff = structuredClone(toggledOn);
    toggledOff.adjustments.facial_details.teeth_whitening = {
      ...toggledOff.adjustments.facial_details.teeth_whitening,
      enabled: false,
    };
    const stackOff = reconcileManualEdit(toggledOn, toggledOff, stackOn);
    expect(stackOff.portrait?.modified).toBe(false);
    expect(stackOff.portrait?.manualDelta).toEqual({});

    // 3. Untouched disabled V2 facial-detail sliders (strength === 0) must not render modified state
    const html = renderToStaticMarkup(
      <PortraitRetouchSections
        recipe={applied.recipe}
        presetDefaults={applied.recipe}
        activeCategory="portrait"
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady
        faceRegions={[]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={false}
        selectedFace={null}
        geometryAvailable={false}
        onSelectFace={vi.fn()}
      />,
    );
    expect(html).not.toMatch(/optical-slider[^"]*is-modified[^"]*"[^>]*>[\s\S]*?牙齿亮白增强强度/);
  });

  it("enforces child_safe by zeroing geometry fields like jaw_slim and filters hidden sdcpp_gguf from download summary", () => {
    const unsafeChild = fromPreset(FALLBACK_PRESETS[0]);
    unsafeChild.preset = "child_safe";
    unsafeChild.strength_overrides.jaw_slim = 0.8;
    unsafeChild.strength_overrides.eye_size = 0.6;
    unsafeChild.strength_overrides.allow_face_reshape = true;
    const clamped = enforceChildSafeOnRecipe(unsafeChild, true);
    expect(clamped.strength_overrides.allow_face_reshape).toBe(false);
    expect(clamped.strength_overrides.jaw_slim).toBe(0);
    expect(clamped.strength_overrides.eye_size).toBe(0);

    const hiddenGguf = {
      id: "qwen-image-edit-2511-q4km",
      slot: "generative_edit",
      runtime: "sdcpp_gguf",
      size_bytes: 12_842_830_432,
      installed: false,
      download: { status: "downloading", progress: 0.2, downloaded_bytes: 1000, total_bytes: 12_842_830_432 },
    } as unknown as AIModelSpec;
    expect(isModelAvailableInEditor(hiddenGguf)).toBe(false);
    const summary = summarizeModelDownloads([hiddenGguf].filter(isModelAvailableInEditor));
    expect(summary.activeCount).toBe(0);
    expect(summary.failedCount).toBe(0);
  });
});

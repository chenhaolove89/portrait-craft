import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EditWorkbench } from "./EditWorkbench";
import { PersonalMaxQualityPanel } from "./PersonalMaxQualityPanel";
import { PhotoLibrary } from "./PhotoLibrary";
import { PortraitRetouchSections } from "./workbench/PortraitRetouchSections";
import { waitForNativeBackendReady } from "../services/client";
import {
  buildBurstEyeMatrix,
  buildEffectiveCullView,
  EMPTY_MANUAL_OVERRIDES,
  mergePathsIntoBurstGroup,
  splitPathFromBurstGroup,
} from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import {
  applyPresetV2ToRecipe,
  clearPresetSlot,
  computeSlotBaselineRecipe,
  createEmptyPresetStack,
  reconcileManualEdit,
  togglePresetSlotEnabled,
} from "../services/presetStack";
import { buildProjectWorkspaceUpdatePayload } from "../services/projectWorkspaceAdapter";
import { createNeutralRecipe, fromPreset } from "../services/recipes";
import { decodePc2ShareCodeOffline } from "../services/shareCodeV2";
import type {
  BurstGroup,
  FolderInspection,
  PersonalCloudStatus,
  PhotoCullAnalysis,
} from "../types/api";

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
    recommendation_reason: "备选",
    tags: [],
    cached: false,
    duration_ms: 5,
    ...overrides,
  };
}

async function encodeRawPc2Payload(obj: Record<string, unknown>): Promise<string> {
  const bytes = new TextEncoder().encode(JSON.stringify(obj));
  const stream = new CompressionStream("deflate");
  const writer = stream.writable.getWriter();
  await writer.write(bytes);
  await writer.close();
  const buf = new Uint8Array(await new Response(stream.readable).arrayBuffer());
  let binary = "";
  for (const byte of buf) binary += String.fromCharCode(byte);
  const b64 = btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  return `PC2-${b64}`;
}

describe("Strict Audit Round 12 regression tests", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("keeps folder import_scope and active folder source_dirs when switching folders inside a project", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const payload = buildProjectWorkspaceUpdatePayload({
      inputDir: "/shoots/folder_b",
      sourceDirs: ["/shoots/folder_a"],
      outputDir: "/exports",
      computeMode: "local",
      previewPath: "/shoots/folder_b/b1.jpg",
      importScope: "folder",
      importedPaths: [],
      images: [makeImage("/shoots/folder_b/b1.jpg")],
      activeRecipe: recipe,
      histories: {},
      culling: {},
    });
    expect(payload.import_scope).toBe("folder");
    expect(payload.imported_paths).toBeNull();
    expect(payload.source_dirs).toEqual(["/shoots/folder_b"]);
  });

  it("fails fast in waitForNativeBackendReady when a managed backend crashes after auto_started=true", async () => {
    const checkStatus = vi.fn().mockResolvedValue({
      auto_started: true,
      managed_running: false,
      starting: false,
      reachable: false,
    });
    const ready = await waitForNativeBackendReady({
      timeoutMs: 2000,
      pollIntervalMs: 5,
      checkStatus,
    });
    expect(ready).toBe(false);
    expect(checkStatus).toHaveBeenCalledTimes(1);
  });

  it("recomputes stale manual-best and manual-merge reason strings after split or merge", () => {
    const images = [
      { path: "/p/a.jpg", filename: "a.jpg" },
      { path: "/p/b.jpg", filename: "b.jpg" },
      { path: "/p/c.jpg", filename: "c.jpg" },
    ];
    const baseGroup: BurstGroup = {
      group_id: "g1",
      label: "连拍组 #1",
      photo_paths: ["/p/a.jpg", "/p/b.jpg", "/p/c.jpg"],
      best_path: "/p/a.jpg",
      backup_paths: ["/p/b.jpg", "/p/c.jpg"],
      reject_paths: [],
      reason: "人工指定冠军：a.jpg",
      avg_score: 80,
      is_burst: true,
    };
    const aiByPath = {
      "/p/a.jpg": makeAnalysis("/p/a.jpg", { overall_score: 85 }),
      "/p/b.jpg": makeAnalysis("/p/b.jpg", { overall_score: 82 }),
      "/p/c.jpg": makeAnalysis("/p/c.jpg", { overall_score: 74 }),
    };

    const afterSplit = splitPathFromBurstGroup(images, [baseGroup], aiByPath, "/p/a.jpg");
    const surviving = afterSplit.find((g) => g.group_id === "g1")!;
    expect(surviving.reason).not.toContain("a.jpg");
    expect(surviving.reason).not.toContain("人工指定冠军");

    const merged = mergePathsIntoBurstGroup(images, [], aiByPath, new Set(["/p/a.jpg", "/p/b.jpg", "/p/c.jpg"]));
    expect(merged[0].reason).toContain("人工合并 3 张");
    const afterSplit1 = splitPathFromBurstGroup(images, merged, aiByPath, "/p/c.jpg");
    const shrunk2 = afterSplit1.find((g) => g.photo_paths.length === 2)!;
    expect(shrunk2.reason).not.toContain("人工合并 3 张");
    const afterSplit2 = splitPathFromBurstGroup(images, afterSplit1, aiByPath, "/p/b.jpg");
    const shrunk1 = afterSplit2.find((g) => g.group_id === shrunk2.group_id)!;
    expect(shrunk1.reason).toBe("单拍照片");
  });

  it("never badges synthetic ungrouped buckets as best in matrix, compare, or buildEffectiveCullView", () => {
    const images = [makeImage("/p/u1.jpg"), makeImage("/p/u2.jpg")];
    const ungrouped: BurstGroup = {
      group_id: "ungrouped",
      label: "未分组",
      photo_paths: ["/p/u1.jpg", "/p/u2.jpg"],
      best_path: "/p/u1.jpg",
      backup_paths: ["/p/u2.jpg"],
      reject_paths: [],
      reason: "未分组",
      avg_score: 0,
      is_burst: false,
    };

    const matrix = buildBurstEyeMatrix(images, "/p/u1.jpg", [ungrouped], {}, {}, { groupId: "ungrouped" });
    expect(matrix.columns.every((c) => !c.isBest)).toBe(true);

    const effective = buildEffectiveCullView(images, [ungrouped], {}, {
      ...EMPTY_MANUAL_OVERRIDES,
      forcedBestByGroup: { ungrouped: "/p/u1.jpg" },
    });
    expect(effective.manualBestPaths.size).toBe(0);

    const compareHtml = renderToStaticMarkup(
      <PhotoLibrary
        images={images}
        currentPath="/p/u1.jpg"
        selectedPaths={new Set(["/p/u1.jpg"])}
        culling={{}}
        filter="all"
        viewMode="compare"
        effectiveGroups={[ungrouped]}
        aiByPath={{}}
        onViewMode={vi.fn()}
        onFilter={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onCull={vi.fn()}
        onSetManualBest={vi.fn()}
      />,
    );
    expect(compareHtml).not.toContain("本组最佳");
    expect(compareHtml).not.toContain("champion");
  });

  it("does not leak natural_portrait non-zero defaults after non-portrait edits on a reset photo or after clearing the Portrait v2 slot", () => {
    const classicDefault = fromPreset(FALLBACK_PRESETS[0]);
    const neutralThenExposure = createNeutralRecipe(classicDefault);
    neutralThenExposure.adjustments.color.exposure = 0.25;

    const baselineA = computeSlotBaselineRecipe(classicDefault, createEmptyPresetStack(), neutralThenExposure);
    expect(baselineA.strength_overrides.blemish_removal).toBe(0);
    expect(baselineA.strength_overrides.skin_smoothing).toBe(0);
    expect(baselineA.adjustments.facial_details.flyaway_removal.enabled).toBe(false);

    // Clear Portrait slot while Scene slot remains active
    const portraitPreset = FALLBACK_PRESETS_V2.find((p) => p.kind === "portrait")!;
    const scenePreset = FALLBACK_PRESETS_V2.find((p) => p.kind === "scene")!;
    const s1 = applyPresetV2ToRecipe(classicDefault, createEmptyPresetStack(), portraitPreset);
    const s2 = applyPresetV2ToRecipe(s1.recipe, s1.stack, scenePreset);
    const clearedPortrait = clearPresetSlot(s2.recipe, s2.stack, "portrait");
    const baselineB = computeSlotBaselineRecipe(classicDefault, clearedPortrait.stack, clearedPortrait.recipe);
    expect(baselineB.strength_overrides.blemish_removal).toBe(0);
    expect(baselineB.strength_overrides.skin_smoothing).toBe(0);

    // EditWorkbench also suppresses portrait dirty dots even if passed raw classicDefault
    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={neutralThenExposure}
        presetDefaults={classicDefault}
        presets={FALLBACK_PRESETS}
        historyEntries={[{ id: "h1", label: "曝光", recipe: neutralThenExposure, created_at: "2026-01-01T00:00:00Z" }]}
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
    expect(html).not.toContain("已调 11 项");
    expect(html).not.toContain("已调 6 项");
  });

  it("locks double_chin_removal under child_safe in PortraitRetouchSections and prevents ghost child_safe deltas in presetStack", () => {
    const childSafeV2 = FALLBACK_PRESETS_V2.find((p) => p.child_safe)!;
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), childSafeV2);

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
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        onJumpClothingColor={vi.fn()}
      />,
    );
    expect(html).toMatch(/aria-label="祛双下巴"[^>]*disabled=""/);
    expect(html).toContain("护童锁定");

    // Reconciling a manual double_chin_removal edit on child_safe slot must not leave a stuck delta
    const tampered = structuredClone(applied.recipe);
    tampered.strength_overrides.double_chin_removal = 0.5;
    const reconciled = reconcileManualEdit(applied.recipe, tampered, applied.stack);
    expect(reconciled.portrait?.modified).toBe(false);
    expect("s.double_chin_removal" in (reconciled.portrait?.manualDelta ?? {})).toBe(false);
  });

  it("clears unreachable ghost deltas when turning off relight, restore, backdrop replace, defringe, color grading sat=0, and catchlight", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const scenePreset = FALLBACK_PRESETS_V2.find((p) => p.kind === "scene")!;
    const fullScene = {
      ...scenePreset,
      scopes: [
        "scene.tone_color" as const,
        "scene.hsl_grading" as const,
        "scene.lighting_backdrop" as const,
        "scene.detail_effects" as const,
      ],
      payload: {
        ...scenePreset.payload,
        adjustments: {
          ...scenePreset.payload.adjustments,
          relight: undefined,
          backdrop: undefined,
          defringe: undefined,
          color_grading: undefined,
          restore: undefined,
        },
      },
    };
    const s0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), fullScene);

    // 1. Enable & tweak relight, restore, face_restore, backdrop replace, defringe, color_grading hue
    const r1 = structuredClone(s0.recipe);
    r1.adjustments.relight = { ...r1.adjustments.relight!, preset: "studio_left", strength: 40, warmth: 25 };
    r1.adjustments.restore = { ...r1.adjustments.restore!, mode: "denoise", strength: 50, detail_preserve: 70, face_restore_enabled: true, face_restore_strength: 60 };
    r1.adjustments.backdrop = { ...r1.adjustments.backdrop!, replace_mode: "studio_gradient", replace_color: "#223344", gradient_edge_darken: 0.6 };
    r1.adjustments.defringe = { ...r1.adjustments.defringe!, purple_amount: 30, purple_hue_low: 25, purple_hue_high: 85 };
    r1.adjustments.color_grading = {
      ...r1.adjustments.color_grading!,
      shadows: { hue: 210, saturation: 40, luminance: 0 },
    };
    const st1 = reconcileManualEdit(s0.recipe, r1, s0.stack);
    expect(st1.scene?.modified).toBe(true);

    // 2. Turn them all back off/zero while leaving residual sub-values (matching real UI buttons)
    const r2 = structuredClone(r1);
    r2.adjustments.relight = { ...r2.adjustments.relight!, preset: "none", strength: 0 };
    r2.adjustments.restore = { ...r2.adjustments.restore!, mode: "off", strength: 0, face_restore_enabled: false };
    r2.adjustments.backdrop = { ...r2.adjustments.backdrop!, replace_mode: "none" };
    r2.adjustments.defringe = { ...r2.adjustments.defringe!, purple_amount: 0 };
    r2.adjustments.color_grading = {
      ...r2.adjustments.color_grading!,
      shadows: { hue: 210, saturation: 0, luminance: 0 },
    };
    const st2 = reconcileManualEdit(r1, r2, st1);
    expect(st2.scene?.modified).toBe(false);
    expect(st2.scene?.manualDelta).toEqual({});

    // 3. Portrait catchlight_style ghost delta cleared when catchlight disabled
    const pPreset = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:natural_raw")!;
    const p0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), pPreset);
    const pr1 = structuredClone(p0.recipe);
    pr1.adjustments.facial_details.catchlight = { enabled: true, strength: 0.35 };
    pr1.adjustments.facial_details.catchlight_style = "ring";
    const pst1 = reconcileManualEdit(p0.recipe, pr1, p0.stack);
    expect(pst1.portrait?.modified).toBe(true);

    const pr2 = structuredClone(pr1);
    pr2.adjustments.facial_details.catchlight = { enabled: false, strength: 0.35 };
    const pst2 = reconcileManualEdit(pr1, pr2, pst1);
    expect(pst2.portrait?.modified).toBe(false);
    expect(pst2.portrait?.manualDelta).toEqual({});
  });

  it("clears zero-strength manual LUT while disabled and prunes redundant boolean/discrete deltas on slot re-enable", () => {
    const presetLutId = "c".repeat(64);
    const manualLutId = "d".repeat(64);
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
    const s0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), sceneWithLut);
    const disabled = togglePresetSlotEnabled(s0.recipe, s0.stack, "scene", false);

    // Pick manual LUT B at 0.4, then drag strength slider to 0 (asset_id stays B)
    const rManual = structuredClone(disabled.recipe);
    rManual.adjustments.lut = { asset_id: manualLutId, strength: 0.4 };
    const stManual = reconcileManualEdit(disabled.recipe, rManual, disabled.stack);
    const rZeroStr = structuredClone(rManual);
    rZeroStr.adjustments.lut = { asset_id: manualLutId, strength: 0 };
    const stZeroStr = reconcileManualEdit(rManual, rZeroStr, stManual);
    expect("a.lut.asset_id" in (stZeroStr.scene?.manualDelta ?? {})).toBe(false);

    const reenabled = togglePresetSlotEnabled(rZeroStr, stZeroStr, "scene", true);
    expect(reenabled.recipe.adjustments.lut?.asset_id).toBe(presetLutId);
    expect(reenabled.stack.scene?.modified).toBe(false);

    // Portrait boolean auto_subject_adaptation toggled while disabled -> pruned on re-enable
    const portraitPreset = FALLBACK_PRESETS_V2.find(
      (p) => p.kind === "portrait" && p.payload.strengths?.auto_subject_adaptation === true,
    ) ?? FALLBACK_PRESETS_V2.find((p) => p.kind === "portrait")!;
    const pWithAuto = {
      ...portraitPreset,
      scopes: Array.from(new Set([...portraitPreset.scopes, "portrait.skin" as const])),
      payload: {
        ...portraitPreset.payload,
        strengths: { ...portraitPreset.payload.strengths, auto_subject_adaptation: true },
      },
    };
    const p0 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), pWithAuto);
    const pDis = togglePresetSlotEnabled(p0.recipe, p0.stack, "portrait", false);
    const pManualBool = structuredClone(pDis.recipe);
    pManualBool.strength_overrides.auto_subject_adaptation = true;
    const pStManual = reconcileManualEdit(pDis.recipe, pManualBool, pDis.stack);
    expect(pStManual.portrait?.manualDelta["s.auto_subject_adaptation"]).toBe(true);
    const pReen = togglePresetSlotEnabled(pManualBool, pStManual, "portrait", true);
    expect(pReen.stack.portrait?.modified).toBe(false);
    expect(pReen.stack.portrait?.manualDelta).toEqual({});
  });

  it("renders PersonalMaxQualityPanel safely when BYO cloud worker returns an unrecognized license_tier", () => {
    const cloudWithCustomTier: PersonalCloudStatus = {
      configured: true,
      base_url: "https://custom-byo.example.com",
      has_token: true,
      status: "ready",
      error: null,
      capabilities: {
        status: "ok",
        gpu_name: "BYO RTX 4090",
        vram_total_mb: 24576,
        vram_free_mb: 20480,
        cloud_tier: "cloud_flagship",
        tier_code: "T6",
        commercial_only: false,
        resident_mode: true,
        worker_version: "1.0.0",
        slots: [
          {
            slot: "matte",
            model_id: "custom-matte-v1",
            name: "Custom Matte",
            precision: "fp16",
            license: "Custom-1.0",
            license_tier: "unrecognized_custom_tier" as unknown as "personal_non_commercial",
            commercial_ok: false,
            loaded_in_vram: true,
            max_input_size: 2048,
          },
        ],
      },
    };
    const html = renderToStaticMarkup(
      <PersonalMaxQualityPanel initialCloud={cloudWithCustomTier} />,
    );
    expect(html).toContain("Custom Matte");
    expect(html).toContain("个人非商 · Custom-1.0");
  });

  it("enforces strict kind, scope domain isolation, scope deduplication, strength clamping, and name trimming in decodePc2ShareCodeOffline", async () => {
    const badKind = await encodeRawPc2Payload({
      v: 2,
      k: "invalid_kind",
      n: "Test",
      sc: ["scene.tone_color"],
    });
    await expect(decodePc2ShareCodeOffline(badKind)).rejects.toThrow(/不受支持的预设类型/);

    const crossDomain = await encodeRawPc2Payload({
      v: 2,
      k: "portrait",
      n: "Leak",
      sc: ["portrait.skin", "scene.tone_color"],
    });
    await expect(decodePc2ShareCodeOffline(crossDomain)).rejects.toThrow(/portrait\.\*/);

    const validNoisy = await encodeRawPc2Payload({
      v: 2,
      k: "scene",
      n: "   ",
      c: "   ",
      sc: ["scene.tone_color", "scene.tone_color", "scene.hsl_grading"],
      ds: 9.5,
    });
    const decoded = await decodePc2ShareCodeOffline(validNoisy);
    expect(decoded.scopes).toEqual(["scene.tone_color", "scene.hsl_grading"]);
    expect(decoded.default_strength).toBe(1.5);
    expect(decoded.name).toBe("社区预设");
    expect(decoded.category).toBe("社区分享");
  });
});

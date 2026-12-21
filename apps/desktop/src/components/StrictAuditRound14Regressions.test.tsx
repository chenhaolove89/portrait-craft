import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { AppSettingsDialog } from "./AppSettingsDialog";
import {
  extractPairMetricItems,
  formatPanelUnmatchedItems,
} from "./PresetMigrationDialog";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { buildEffectiveCullView, EMPTY_MANUAL_OVERRIDES } from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { extractDroppedFiles } from "../services/presetDropReader";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  reconcileManualEdit,
  setPresetSlotStrength,
  togglePresetSlotEnabled,
} from "../services/presetStack";
import {
  createNeutralRecipe,
  defaultBackdropSettings,
  defaultColorGrading,
  defaultDefringe,
  defaultRelightSettings,
  defaultRestoreSettings,
  fromPreset,
} from "../services/recipes";
import { buildConfirmInstallPayload } from "../services/useDeepLinkInstall";
import type {
  BurstGroup,
  PhotoCullAnalysis,
  PresetV2,
  TelemetryStatusResponse,
  VirtualLightSource,
} from "../types/api";

function makeAnalysis(
  path: string,
  overrides: Partial<PhotoCullAnalysis> = {},
): PhotoCullAnalysis {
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

function makeTelemetryStatus(
  mode: TelemetryStatusResponse["mode"],
  overrides: Partial<TelemetryStatusResponse> = {},
): TelemetryStatusResponse {
  return {
    mode,
    endpoint_url: "https://telemetry.fuckclaude.online",
    has_api_key: true,
    api_key_preview: "pc_live_****",
    auto_upload: true,
    max_source_edge: 2048,
    include_downsampled_source: true,
    include_roi_patches: true,
    strip_sensitive_exif: true,
    exclude_children: true,
    queued_bundles: 0,
    queued_bytes: 0,
    uploaded_total: 0,
    skipped_child_safe_total: 0,
    last_upload_at: null,
    last_error: null,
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

describe("Strict Audit Round 14 regressions", () => {
  it("extracts nested backend pair-infer portrait/scene metrics and supports legacy flat fallback", () => {
    const nestedRows = extractPairMetricItems({
      portrait: {
        fine_texture_ratio: 0.65,
        skin_delta_l_rel: 2.4,
        delta_ita_deg: 5.1,
        jaw_shrink_ratio: 0.042,
        eye_open_delta: 0.035,
      },
      scene: {
        global_delta_l: 3.2,
        global_delta_b: -1.8,
      },
    });
    expect(nestedRows).toEqual([
      { label: "皮肤高频平滑比", value: "35%" },
      { label: "肤色明度 ΔL*", value: "+2.4" },
      { label: "肤色通透 ΔITA°", value: "+5.1°" },
      { label: "下颌宽度变化", value: "4.2%" },
      { label: "眼裂高度变化", value: "3.5%" },
      { label: "画面明度 ΔL*", value: "+3.2" },
      { label: "全局色温倾向 Δb*", value: "-1.8" },
    ]);

    const flatRows = extractPairMetricItems({
      skin_hf_attenuation: 0.4,
      skin_delta_l: -1.2,
      skin_delta_ita_deg: 2,
      eye_height_gain: 0.05,
      scene_delta_l: 1.5,
      scene_delta_b: 0.9,
    });
    expect(flatRows).toEqual([
      { label: "皮肤高频平滑比", value: "40%" },
      { label: "肤色明度 ΔL*", value: "-1.2" },
      { label: "肤色通透 ΔITA°", value: "+2°" },
      { label: "眼裂高度变化", value: "5.0%" },
      { label: "画面明度 ΔL*", value: "+1.5" },
      { label: "全局色温倾向 Δb*", value: "+0.9" },
    ]);
  });

  it("formats backend panel-parse unmatched_items using source_label and source_value without undefined", () => {
    const formatted = formatPanelUnmatchedItems([
      { source_label: "自定义颗粒", source_value: 28 },
      { label: "旧字段", value: 12 },
      { source_label: "仅名称项" },
    ]);
    expect(formatted).toBe("自定义颗粒=28、旧字段=12、仅名称项");
    expect(formatted).not.toContain("undefined");
  });

  it("prioritizes deep_link and remote source_url (with expected_sha256) over synthesized share_code in confirmInstall", () => {
    const remotePayload = buildConfirmInstallPayload(
      {
        source_type: "remote_url",
        source_url: "https://presets.example.com/studio.pcpreset.json",
        share_code: "PC2-SYNTHESIZED-CODE",
      },
      "https://presets.example.com/studio.pcpreset.json",
      "abcdef1234567890",
    );
    expect(remotePayload).toEqual({
      url: "https://presets.example.com/studio.pcpreset.json",
      expected_sha256: "abcdef1234567890",
    });

    const deepLinkPayload = buildConfirmInstallPayload(
      {
        source_type: "remote_url",
        source_url: "https://presets.example.com/studio.pcpreset.json",
        share_code: "PC2-SYNTHESIZED-CODE",
      },
      "portraitcraft://preset/install?url=https%3A%2F%2Fpresets.example.com%2Fstudio.pcpreset.json",
      "sha256hex",
    );
    expect(deepLinkPayload).toEqual({
      deep_link: "portraitcraft://preset/install?url=https%3A%2F%2Fpresets.example.com%2Fstudio.pcpreset.json",
      expected_sha256: "sha256hex",
    });

    const codeOnlyPayload = buildConfirmInstallPayload(
      {
        source_type: "pc2",
        source_url: null,
        share_code: "PC2-DIRECT-CODE",
      },
      "PC2-DIRECT-CODE",
      "ignored-sha-for-code",
    );
    expect(codeOnlyPayload).toEqual({ code: "PC2-DIRECT-CODE" });
  });

  it("renders auto_upload toggle for anonymous_recipe mode while keeping pixel-capture toggles gated to training_flywheel", () => {
    const htmlAnonymous = renderToStaticMarkup(
      <AppSettingsDialog
        open
        initialTab="experience"
        onClose={vi.fn()}
        initialTelemetry={makeTelemetryStatus("anonymous_recipe")}
      />,
    );
    expect(htmlAnonymous).toContain("后台空闲自动同步");
    expect(htmlAnonymous).toContain("同步设置");
    expect(htmlAnonymous).not.toContain("脱敏参考原图（2048px）");
    expect(htmlAnonymous).not.toContain("局部精修切片对（512×512）");

    const htmlFlywheel = renderToStaticMarkup(
      <AppSettingsDialog
        open
        initialTab="experience"
        onClose={vi.fn()}
        initialTelemetry={makeTelemetryStatus("training_flywheel")}
      />,
    );
    expect(htmlFlywheel).toContain("采集内容");
    expect(htmlFlywheel).toContain("后台空闲自动同步");
    expect(htmlFlywheel).toContain("脱敏参考原图（2048px）");
    expect(htmlFlywheel).toContain("局部精修切片对（512×512）");

    const htmlOff = renderToStaticMarkup(
      <AppSettingsDialog
        open
        initialTab="experience"
        onClose={vi.fn()}
        initialTelemetry={makeTelemetryStatus("off")}
      />,
    );
    expect(htmlOff).not.toContain("后台空闲自动同步");
  });

  it("returns empty array instead of unreadable directory handles when dropping empty or metadata-only folders", async () => {
    const fakeDirPlaceholder = new File([], "empty_folder");
    const emptyDirEntry = {
      isFile: false,
      isDirectory: true,
      name: "empty_folder",
      createReader: () => {
        let done = false;
        return {
          readEntries: (cb: (entries: unknown[]) => void) => {
            if (done) cb([]);
            else {
              done = true;
              cb([{ isFile: true, isDirectory: false, name: ".DS_Store" }]);
            }
          },
        };
      },
    };
    const dtEmptyDir = {
      files: [fakeDirPlaceholder],
      items: [{ webkitGetAsEntry: () => emptyDirEntry }],
    } as unknown as DataTransfer;

    const resultEmptyDir = await extractDroppedFiles(dtEmptyDir);
    expect(resultEmptyDir).toEqual([]);

    const dsStoreFile = new File(["junk"], ".DS_Store");
    const dtDsStore = {
      files: [dsStoreFile],
      items: [{ webkitGetAsEntry: () => ({ isFile: true, isDirectory: false, name: ".DS_Store" }) }],
    } as unknown as DataTransfer;
    expect(await extractDroppedFiles(dtDsStore)).toEqual([]);
  });

  it("keeps defective burst fallback in reject_paths with manual-review reason instead of claiming optimal re-selection", () => {
    const images = [
      { path: "/p/1.jpg", filename: "1.jpg" },
      { path: "/p/2.jpg", filename: "2.jpg" },
    ];
    const a1 = makeAnalysis("/p/1.jpg", {
      burst_group_id: "g1",
      burst_role: "recommended_best",
      overall_score: 90,
      recommended_flag: "keep",
    });
    const a2 = makeAnalysis("/p/2.jpg", {
      burst_group_id: "g1",
      burst_role: "reject_candidate",
      has_closed_eye: true,
      overall_score: 40,
      recommended_flag: "reject",
    });
    const group: BurstGroup = {
      group_id: "g1",
      label: "连拍 1",
      photo_paths: ["/p/1.jpg", "/p/2.jpg"],
      best_path: "/p/1.jpg",
      backup_paths: [],
      reject_paths: ["/p/2.jpg"],
      is_burst: true,
      reason: "自动连拍分组",
      avg_score: 65,
    };

    const view = buildEffectiveCullView(
      images,
      [group],
      { "/p/1.jpg": a1, "/p/2.jpg": a2 },
      {
        ...EMPTY_MANUAL_OVERRIDES,
        dismissedAiPaths: { "/p/1.jpg": true },
      },
    );

    const effGroup = view.groups.find((g) => g.group_id === "g1")!;
    expect(effGroup.best_path).toBe("/p/2.jpg");
    expect(effGroup.reject_paths).toContain("/p/2.jpg");
    expect(effGroup.backup_paths).not.toContain("/p/2.jpg");
    expect(view.aiByPath["/p/2.jpg"].burst_role).toBe("reject_candidate");
    expect(effGroup.reason).toBe("组内剩余照片存在闭眼或模糊，需人工复核");
  });

  it("strips relight key_light and rim_light when a scene preset slot is muted to zero strength", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const scenePreset = makePresetV2({
      id: "user:scene:relight_test",
      kind: "scene",
      name: "布光场景",
      scopes: ["scene.lighting_backdrop"],
      payload: {
        strengths: {},
        adjustments: {
          relight: {
            ...defaultRelightSettings(),
            preset: "studio_left",
            strength: 70,
            key_light: makeLight({ intensity: 75 }),
            rim_light: makeLight({ intensity: 50 }),
          },
        },
      },
    });

    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), scenePreset);
    expect(applied.recipe.adjustments.relight?.preset).toBe("studio_left");
    expect(applied.recipe.adjustments.relight?.key_light).toBeDefined();

    const muted = togglePresetSlotEnabled(applied.recipe, applied.stack, "scene", false);
    expect(muted.recipe.adjustments.relight?.preset).toBe("none");
    expect(muted.recipe.adjustments.relight?.key_light).toBeUndefined();
    expect(muted.recipe.adjustments.relight?.rim_light).toBeUndefined();
  });

  it("preserves sub-field manual deltas across disable -> re-enable transitions for all five gated blocks", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const portraitPreset = makePresetV2({
      id: "user:portrait:gate_test",
      kind: "portrait",
      name: "人像测试",
      scopes: ["portrait.skin", "portrait.wrinkle_detail"],
      payload: {
        strengths: {
          skin_smoothing: 0.4,
        },
        adjustments: {
          facial_details: {
            ...base.adjustments.facial_details,
            catchlight: { enabled: true, strength: 40 },
            catchlight_style: "natural",
          },
        },
      },
    });
    const scenePreset = makePresetV2({
      id: "user:scene:gate_test",
      kind: "scene",
      name: "场景测试",
      scopes: ["scene.hsl_grading", "scene.lighting_backdrop", "scene.detail_effects"],
      payload: {
        strengths: {},
        adjustments: {
          color_grading: {
            ...defaultColorGrading(),
            shadows: { hue: 210, saturation: 25, luminance: 0 },
          },
          defringe: {
            ...defaultDefringe(),
            purple_amount: 30,
            purple_hue_low: 35,
            purple_hue_high: 75,
          },
          backdrop: {
            ...defaultBackdropSettings(),
            replace_mode: "solid",
            replace_color: "#112233",
            gradient_edge_darken: 0.45,
          },
          restore: {
            ...defaultRestoreSettings(),
            mode: "denoise",
            strength: 50,
            face_restore_enabled: true,
            face_restore_strength: 55,
          },
        },
      },
    });

    const p1 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), portraitPreset);
    const p2 = applyPresetV2ToRecipe(p1.recipe, p1.stack, scenePreset);

    // Step 1: disable all 5 gates manually
    const disabledRecipe = {
      ...p2.recipe,
      adjustments: {
        ...p2.recipe.adjustments,
        facial_details: {
          ...p2.recipe.adjustments.facial_details,
          catchlight: { enabled: false, strength: 0 },
        },
        color_grading: {
          ...(p2.recipe.adjustments.color_grading ?? defaultColorGrading()),
          shadows: { hue: 210, saturation: 0, luminance: 0 },
        },
        defringe: {
          ...(p2.recipe.adjustments.defringe ?? defaultDefringe()),
          purple_amount: 0,
        },
        backdrop: {
          ...(p2.recipe.adjustments.backdrop ?? defaultBackdropSettings()),
          replace_mode: "none" as const,
        },
        restore: {
          ...(p2.recipe.adjustments.restore ?? defaultRestoreSettings()),
          face_restore_enabled: false,
        },
      },
    };
    const afterDisable = reconcileManualEdit(p2.recipe, disabledRecipe, p2.stack);

    // Step 2: re-enable all 5 gates with new sub-field values
    const reEnabledRecipe = {
      ...disabledRecipe,
      adjustments: {
        ...disabledRecipe.adjustments,
        facial_details: {
          ...disabledRecipe.adjustments.facial_details,
          catchlight: { enabled: true, strength: 60 },
          catchlight_style: "ring" as const,
        },
        color_grading: {
          ...disabledRecipe.adjustments.color_grading,
          shadows: { hue: 140, saturation: 35, luminance: 0 },
        },
        defringe: {
          ...disabledRecipe.adjustments.defringe,
          purple_amount: 45,
          purple_hue_low: 50,
          purple_hue_high: 85,
        },
        backdrop: {
          ...disabledRecipe.adjustments.backdrop,
          replace_mode: "studio_gradient" as const,
          replace_color: "#aa3355",
          gradient_edge_darken: 0.75,
        },
        restore: {
          ...disabledRecipe.adjustments.restore,
          face_restore_enabled: true,
          face_restore_strength: 80,
        },
      },
    };
    const afterReEnable = reconcileManualEdit(disabledRecipe, reEnabledRecipe, afterDisable);

    // Scaling portrait & scene slot strength slightly must keep all 5 re-enabled sub-field overrides intact
    const scaledP = setPresetSlotStrength(reEnabledRecipe, afterReEnable, "portrait", 0.9);
    const scaledS = setPresetSlotStrength(scaledP.recipe, scaledP.stack, "scene", 0.9);

    expect(scaledS.recipe.adjustments.facial_details.catchlight_style).toBe("ring");
    expect(scaledS.recipe.adjustments.color_grading?.shadows.hue).toBe(140);
    // defaultDefringe: purple_hue_low=265, purple_hue_high=335; preset: 35 / 75 -> at s=0.9 baseEffective is 58 / 101;
    // preserved manual deltas (+15 / +10) yield 73 / 111 instead of snapping back to 58 / 101.
    expect(scaledS.recipe.adjustments.defringe?.purple_hue_low).toBeCloseTo(73, 1);
    expect(scaledS.recipe.adjustments.defringe?.purple_hue_high).toBeCloseTo(111, 1);
    expect(scaledS.recipe.adjustments.backdrop?.replace_color).toBe("#AA3355");
    expect(scaledS.recipe.adjustments.backdrop?.gradient_edge_darken).toBeCloseTo(0.73, 2);
    expect(scaledS.recipe.adjustments.restore?.face_restore_strength).toBeCloseTo(74.5, 1);
  });

  it("does not leak natural_portrait classic defaults when editing 1-2 portrait sliders on a neutral photo and applying a Scene preset", () => {
    const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const edited = {
      ...neutral,
      preset: "natural_portrait",
      strength_overrides: {
        ...neutral.strength_overrides,
        skin_smoothing: 0.42,
        teeth_whitening: 0.25,
      },
    };
    const scenePreset = makePresetV2({
      id: "user:scene:warm_film",
      kind: "scene",
      name: "暖胶片",
      scopes: ["scene.tone_color"],
      payload: {
        strengths: {},
        adjustments: {
          color: { exposure: 0.2, temperature: 12 },
        },
      },
    });

    const applied = applyPresetV2ToRecipe(edited, createEmptyPresetStack(), scenePreset);
    expect(applied.recipe.strength_overrides.skin_smoothing).toBeCloseTo(0.42, 4);
    expect(applied.recipe.strength_overrides.teeth_whitening).toBeCloseTo(0.25, 4);
    // Classic natural_portrait defaults must NOT leak!
    expect(applied.recipe.strength_overrides.blemish_removal).toBe(0);
    expect(applied.recipe.strength_overrides.eye_bag_removal).toBe(0);
    expect(applied.recipe.strength_overrides.skin_whitening).toBe(0);
  });

  it("ignores zero-effect metadata fields in computeCategoryDirtyMap and lights dots only for real visual edits", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const zeroEffectRecipe = {
      ...base,
      strength_overrides: {
        ...base.strength_overrides,
        lipstick: 0,
        lipstick_shade: "crimson" as const,
        lipstick_finish: "gloss" as const,
        blush: 0,
        blush_shade: "rose" as const,
        contact_lens_tint: 0,
        contact_lens_shade: "amber_brown" as const,
      },
      adjustments: {
        ...base.adjustments,
        framing: {
          ...base.adjustments.framing,
          aspect_ratio: "free" as const,
          crop_box: [0, 0, 1, 1] as [number, number, number, number],
        },
        color_grading: {
          ...defaultColorGrading(),
          blending: 80,
          balance: 25,
        },
        relight: {
          ...defaultRelightSettings(),
          preset: "studio_left" as const,
          strength: 0,
          ambient_dim: 0,
          shadow_contrast: 0,
          key_light: makeLight({ enabled: false, intensity: 80 }),
        },
        restore: {
          ...defaultRestoreSettings(),
          mode: "denoise" as const,
          strength: 0,
          face_restore_enabled: true,
          face_restore_strength: 0,
        },
        lut: {
          asset_id: "lut_unused",
          strength: 0,
        },
        depth_blur: {
          enabled: true,
          background_blur: 0,
          foreground_blur: 0,
          focus_point: [0.5, 0.5] as [number, number],
          bokeh_shape: "circular" as const,
          cat_eye: 0,
          highlight_bloom: 0,
          depth_feather: 0.35,
          focus_band: 0.25,
        },
        vignette_amount: 0,
        vignette_midpoint: 20,
        vignette_feather: 85,
        color_match: {
          enabled: true,
          reference_id: "ref_1",
          strength: 0,
          preserve_skin: true,
        },
      },
    };

    const dirty = computeCategoryDirtyMap(zeroEffectRecipe, base, {});
    expect(dirty.makeup).toBe(false);
    expect(dirty.crop).toBe(false);
    expect(dirty.color).toBe(false);
    expect(dirty.generative).toBe(false);

    // Turning on actual visible effects marks the right categories dirty
    const activeRecipe = {
      ...zeroEffectRecipe,
      strength_overrides: {
        ...zeroEffectRecipe.strength_overrides,
        lipstick: 0.45,
      },
      adjustments: {
        ...zeroEffectRecipe.adjustments,
        lut: { asset_id: "lut_real", strength: 0.5 },
        restore: { ...zeroEffectRecipe.adjustments.restore, strength: 40 },
      },
    };
    const activeDirty = computeCategoryDirtyMap(activeRecipe, base, {});
    expect(activeDirty.makeup).toBe(true);
    expect(activeDirty.color).toBe(true);
    expect(activeDirty.generative).toBe(true);
  });
});

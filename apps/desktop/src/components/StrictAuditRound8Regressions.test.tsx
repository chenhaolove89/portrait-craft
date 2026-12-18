import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LocalGradientOverlay } from "./LocalGradientOverlay";
import { __setNativeSessionBindingForTests } from "../services/client";
import { CollaborationClient } from "../services/collaboration";
import {
  buildEffectiveCullView,
  EMPTY_MANUAL_OVERRIDES,
  mergePathsIntoBurstGroup,
} from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { createLocalLayer } from "../services/local";
import { normalizeRetouchStrengths } from "../services/parameterRegistry";
import {
  applyPresetV2ToRecipe,
  computeSlotBaselineRecipe,
  createEmptyPresetStack,
  detectChangedScopes,
  isRecipeUnretouched,
  reconcileStackForRecipeChange,
} from "../services/presetStack";
import { projectWorkspaceToAppInitialState } from "../services/projectWorkspaceAdapter";
import {
  createNeutralRecipe,
  defaultRelightSettings,
  fromPreset,
  normalizeRecipe,
} from "../services/recipes";
import { createHistory, syncPhotoHistories } from "../services/useEditHistory";
import type { EditPreview, PresetV2, WorkbenchRecipe } from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

describe("Strict Audit Round 8 regression tests", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    __setNativeSessionBindingForTests(undefined, undefined);
  });

  it("clamps all signed & unsigned RetouchStrengths and strictly validates export_quality, export_max_edge, tiff_compression, repairs, mask_corrections, and face_edits", () => {
    const clamped = normalizeRetouchStrengths({
      skin_smoothing: 2.5,
      blemish_removal: -0.4,
      eye_size: -3.2,
      warmth_shift: 4.5,
      leg_length: 2.0,
    });
    expect(clamped.skin_smoothing).toBe(1);
    expect(clamped.blemish_removal).toBe(0);
    expect(clamped.eye_size).toBe(-1);
    expect(clamped.warmth_shift).toBe(1);
    expect(clamped.leg_length).toBe(1);

    const base = fromPreset(FALLBACK_PRESETS[0]);
    const malformed = structuredClone(base) as unknown as Record<string, unknown>;
    malformed.export_quality = "95";
    malformed.export_max_edge = "2048";
    malformed.tiff_compression = "bogus_algo";
    malformed.face_edits = [
      { face_index: 0, overrides: { skin_smoothing: 3.0, eye_size: -2.0, unknown_key: 1 } },
      { face_index: 0, overrides: { skin_smoothing: 0.2 } }, // duplicate face_index dropped
      { face_index: 99, overrides: { skin_smoothing: 0.5 } }, // out of range dropped
    ];
    const adj = malformed.adjustments as Record<string, unknown>;
    adj.repairs = [
      { kind: "clone", source: null, size: 0.05, feather: 0.5, flow: 1, points: [[0.5, 0.5]] }, // missing clone source dropped
      { kind: "heal", size: 5.0, feather: 0.5, flow: 0, points: [[0.2, 0.3]], extra_bad: true },
    ];
    adj.mask_corrections = {
      skin: [{ mode: "paint", size: 0.1, feather: 0.5, flow: 1, points: [[0.2, 0.2]], extra_bad: true }],
      hairline: [{ mode: "paint", size: 0.1, feather: 0.5, flow: 1, points: [[2.5, 0.2]] }], // out-of-range point dropped
      protect: [],
    };

    const normalized = normalizeRecipe(malformed as unknown as WorkbenchRecipe);
    expect(normalized.export_quality).toBe(95);
    expect(normalized.export_max_edge).toBeNull();
    expect(normalized.tiff_compression).toBe("none");
    expect(normalized.face_edits).toHaveLength(1);
    expect(normalized.face_edits[0].overrides.skin_smoothing).toBe(1);
    expect(normalized.face_edits[0].overrides.eye_size).toBe(-1);
    expect("unknown_key" in (normalized.face_edits[0].overrides as Record<string, unknown>)).toBe(false);
    expect(normalized.adjustments.repairs).toHaveLength(1);
    expect(normalized.adjustments.repairs[0].kind).toBe("heal");
    expect(normalized.adjustments.repairs[0].size).toBe(0.5);
    expect(normalized.adjustments.repairs[0].flow).toBeGreaterThan(0);
    expect("extra_bad" in (normalized.adjustments.repairs[0] as unknown as Record<string, unknown>)).toBe(false);
    expect(normalized.adjustments.mask_corrections.skin).toHaveLength(1);
    expect("extra_bad" in (normalized.adjustments.mask_corrections.skin[0] as unknown as Record<string, unknown>)).toBe(false);
    expect(normalized.adjustments.mask_corrections.hairline).toHaveLength(0);
  });

  it("detaches incompatible portrait V2 slot across child_safe preset boundary in sync/reconcile while preserving scene slot", () => {
    const adultRecipe = fromPreset(FALLBACK_PRESETS[0]);
    const childRecipe = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "child_safe") ?? FALLBACK_PRESETS[0]);
    childRecipe.preset = "child_safe";

    const adultPortrait: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "p_adult",
      name: "成人棚拍",
      kind: "portrait",
      category: "人像",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "test" },
      origin: { source: "native" },
      child_safe: false,
      scopes: ["portrait.skin"],
      default_strength: 1,
      payload: { strengths: { skin_smoothing: 0.6 }, adjustments: {} },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };
    const scenePreset: PresetV2 = {
      ...adultPortrait,
      id: "s_warm",
      name: "暖阳胶片",
      kind: "scene",
      scopes: ["scene.tone_color"],
      payload: { strengths: {}, adjustments: { color: { temperature: 0.2 } } },
    };

    const step1 = applyPresetV2ToRecipe(adultRecipe, createEmptyPresetStack(), adultPortrait);
    const step2 = applyPresetV2ToRecipe(step1.recipe, step1.stack, scenePreset);
    expect(step2.stack.portrait?.childSafe).toBe(false);
    expect(step2.stack.scene?.presetId).toBe("s_warm");

    // Syncing child_safe presetBase onto adult photo must detach portrait slot and keep scene slot
    const histories = {
      "a.jpg": createHistory(childRecipe, "2026-12-18T00:00:00Z"),
      "b.jpg": createHistory(step2.recipe, "2026-12-18T00:00:00Z", step2.stack),
    };
    const synced = syncPhotoHistories(histories, {
      sourcePath: "a.jpg",
      targets: ["b.jpg"],
      sourceRecipe: childRecipe,
      fields: ["presetBase"],
      defaultRecipe: adultRecipe,
    });
    const bLatest = synced.histories["b.jpg"].entries[synced.histories["b.jpg"].index];
    expect(bLatest.recipe.preset).toBe("child_safe");
    expect(bLatest.preset_stack?.portrait).toBeNull();
    expect(bLatest.preset_stack?.scene?.presetId).toBe("s_warm");

    // Reverse direction: child_safe V2 portrait slot -> adult recipe must also detach portrait slot
    const childStack = {
      portrait: { ...step2.stack.portrait!, childSafe: true },
      scene: null,
    };
    const reverseStack = reconcileStackForRecipeChange(childRecipe, adultRecipe, childStack);
    expect(reverseStack.portrait).toBeNull();
  });

  it("resets stale classic SCENE_SCOPES in computeSlotBaselineRecipe and detects mask_corrections, freeze strokes, and zero-strength ambient_dim relight", () => {
    const commercial = FALLBACK_PRESETS.find((p) => p.name === "commercial_portrait") ?? FALLBACK_PRESETS[0];
    const commercialDefault = fromPreset(commercial);
    commercialDefault.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "studio_left",
      strength: 50,
    };
    const portraitOnlyPreset: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "p_clean",
      name: "纯净质感",
      kind: "portrait",
      category: "人像",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "test" },
      origin: { source: "native" },
      child_safe: false,
      scopes: ["portrait.skin"],
      default_strength: 1,
      payload: { strengths: { skin_smoothing: 0.3 }, adjustments: {} },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };
    const applied = applyPresetV2ToRecipe(commercialDefault, createEmptyPresetStack(), portraitOnlyPreset);
    const baseline = computeSlotBaselineRecipe(commercialDefault, applied.stack);
    expect(baseline.adjustments.relight?.preset).toBe("none");
    expect(baseline.adjustments.relight?.strength).toBe(0);

    // isRecipeUnretouched checks mask_corrections and liquify_freeze_strokes
    const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    expect(isRecipeUnretouched(neutral)).toBe(true);

    const withProtect = structuredClone(neutral);
    withProtect.adjustments.mask_corrections.protect = [
      { mode: "paint", size: 0.05, feather: 0.4, flow: 0.8, points: [[0.5, 0.5]] },
    ];
    expect(isRecipeUnretouched(withProtect)).toBe(false);

    const withFreeze = structuredClone(neutral);
    withFreeze.adjustments.liquify_freeze_strokes = [
      { mode: "paint", size: 0.05, feather: 0.4, flow: 0.8, points: [[0.5, 0.5]] },
    ];
    expect(isRecipeUnretouched(withFreeze)).toBe(false);

    // detectChangedScopes recognizes zero-strength relight when ambient_dim > 0
    const withAmbientDim = structuredClone(neutral);
    withAmbientDim.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "direct_flash",
      strength: 0,
      ambient_dim: 35,
    };
    expect(detectChangedScopes(withAmbientDim)).toContain("scene.lighting_backdrop");
    expect(isRecipeUnretouched(withAmbientDim)).toBe(false);
  });

  it("does not fabricate fake 100-score AI analyses or bogus 75 avg_score when manually grouping photos before AI cull", () => {
    const imgs = [
      { path: "D:/shoot/01.jpg", filename: "01.jpg" },
      { path: "D:/shoot/02.jpg", filename: "02.jpg" },
      { path: "D:/shoot/03.jpg", filename: "03.jpg" },
    ];
    const mergedGroups = mergePathsIntoBurstGroup(imgs, [], {}, new Set(["D:/shoot/01.jpg", "D:/shoot/02.jpg"]));
    expect(mergedGroups[0].avg_score).toBe(0);
    const view = buildEffectiveCullView(imgs, [], {}, {
      ...EMPTY_MANUAL_OVERRIDES,
      customGroups: mergedGroups,
    });
    expect(Object.keys(view.aiByPath)).toHaveLength(0);
    const burst = view.groups.find((g) => g.is_burst);
    expect(burst?.photo_paths).toEqual(["D:/shoot/01.jpg", "D:/shoot/02.jpg"]);
    expect(burst?.backup_paths).toEqual(["D:/shoot/02.jpg"]);
  });

  it("preserves newer mobile-synced edits when hydrating a project photo that already has saved desktop history", () => {
    const v1 = fromPreset(FALLBACK_PRESETS[0]);
    v1.adjustments.color.exposure = 0.1;
    const v2 = fromPreset(FALLBACK_PRESETS[0]);
    v2.adjustments.color.exposure = 0.85;

    const project: ProjectSummary = {
      project_id: "proj_mobile_sync",
      project_name: "移动同步测试",
      input_dir: "D:/shoot",
      output_dir: "D:/exports",
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T02:00:00Z",
      versions: [],
    };
    const ws: ProjectWorkspaceState = {
      schema_version: 1,
      project_id: "proj_mobile_sync",
      input_dir: "D:/shoot",
      source_dirs: ["D:/shoot"],
      output_dir: "D:/exports",
      compute_mode: "hybrid",
      selected_path: "D:/shoot/p1.jpg",
      import_scope: "folder",
      active_recipe: v1 as unknown as Record<string, unknown>,
      photos: {
        "D:/shoot/p1.jpg": {
          source_path: "D:/shoot/p1.jpg",
          filename: "p1.jpg",
          origin: "mobile_upload",
          recipe: v2 as unknown as Record<string, unknown>,
          culling: {},
          history: {
            entries: [
              { id: "init_1", label: "手机同步初始配方", created_at: "2026-12-18T01:00:00Z", recipe: v1 },
            ],
            index: 0,
            updated_at: "2026-12-18T01:00:00Z",
          },
          mobile_synced_at: "2026-12-18T02:00:00Z",
          updated_at: "2026-12-18T02:00:00Z",
        },
      },
      offline_paths: [],
      updated_at: "2026-12-18T02:00:00Z",
    };

    const hydrated = projectWorkspaceToAppInitialState(project, ws);
    const hist = hydrated.workspace.histories["D:/shoot/p1.jpg"];
    expect(hist.entries).toHaveLength(2);
    expect(hist.index).toBe(1);
    expect(hist.entries[1].label).toBe("手机同步更新");
    expect(hist.entries[1].recipe.adjustments.color.exposure).toBeCloseTo(0.85, 4);
    expect(hydrated.workspace.active_recipe.adjustments.color.exposure).toBeCloseTo(0.85, 4);
  });

  it("renders source-pixel gradientTransform matrix on diagonal linearGradient in non-square frames", () => {
    const preview: EditPreview = {
      before: "data:image/png;base64,AA==",
      after: "data:image/png;base64,AA==",
      histogram: [],
      faces: 0,
      face_regions: [],
      bodies: 0,
      body_face_indices: [],
      source_size: [1800, 1200],
      framed_size: [1800, 1200],
      clothing_coverage: null,
      clothing_mask: null,
    };
    const layer = {
      ...createLocalLayer("lin-diag", 0, "linear_gradient"),
      linear_gradient: { start: [0.1, 0.2] as [number, number], end: [0.8, 0.9] as [number, number] },
    };
    const html = renderToStaticMarkup(
      <LocalGradientOverlay
        preview={preview}
        framing={fromPreset(FALLBACK_PRESETS[0]).adjustments.framing}
        layer={layer}
        showMask={true}
        suspended={false}
        onUpdateLayer={vi.fn()}
      />,
    );
    expect(html).toContain('gradientTransform="matrix(');
  });

  it("sends X-Review-Admin-Token on CollaborationClient.bootstrap only for local desktop API origin", async () => {
    __setNativeSessionBindingForTests("http://127.0.0.1:8765", "secret-local-token");
    const fetchMock = vi.fn().mockImplementation(async () =>
      new Response(
        JSON.stringify({
          token: "tok",
          expires_at: "2026-12-19T00:00:00Z",
          user: { user_id: "u1", username: "admin", display_name: "Admin", is_admin: true },
        }),
        { status: 201, headers: { "Content-Type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    const localClient = new CollaborationClient("http://127.0.0.1:8765");
    await localClient.bootstrap({ username: "admin", display_name: "Admin", password: "password123" });
    const localHeaders = (fetchMock.mock.calls[0][1] as RequestInit).headers as Record<string, string>;
    expect(localHeaders["X-Review-Admin-Token"]).toBe("secret-local-token");

    const remoteClient = new CollaborationClient("https://collab.example.com");
    await remoteClient.bootstrap({ username: "admin", display_name: "Admin", password: "password123" });
    const remoteHeaders = (fetchMock.mock.calls[1][1] as RequestInit).headers as Record<string, string>;
    expect(remoteHeaders["X-Review-Admin-Token"]).toBeUndefined();
  });
});

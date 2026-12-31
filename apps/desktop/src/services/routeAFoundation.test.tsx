import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ColorMatchPanel } from "../components/ColorMatchPanel";
import { EditWorkbench } from "../components/EditWorkbench";
import { analyzeAutoPilot, exportColorMatchLut } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { applyAutoPilot, autoPilotTargetKey } from "./useAutoPilot";
import { createEmptyPresetStack, isRecipeUnretouched, isSceneDomainNeutral } from "./presetStack";
import { createNeutralRecipe, effectiveColorMatchStrength, fromPreset, normalizeRecipe, setColorMatchStrengths } from "./recipes";
import { createHistory, syncPhotoHistories, undoPhotoSync } from "./useEditHistory";
import { buildColorMatchGpuKey, computeDarkroomGpuDelta } from "./webglDarkroom";
import type { AutoPilotResponse, ColorMatchSettings, ExportColorMatchLutResponse } from "../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("AI Auto-Pilot pending edits", () => {
  const analysis: AutoPilotResponse = {
    exposure: 0.32,
    contrast: 0.08,
    highlights: -0.45,
    shadows: 0.52,
    whites: -0.15,
    blacks: -0.04,
    temperature: -0.06,
    tint: 0.02,
    recommended_preset: "backlit_warm",
    auto_subject_adaptation: true,
    scene_kind: "backlit",
    scene_diagnosis: "检测到逆光人像，已自动压暗高光并提亮人物阴影。",
    faces_detected: 1,
    face_luma_median: 0.41,
    background_luma_median: 0.84,
  };
  function target() {
    return {
      source: "a.jpg", projectId: "p", copyId: "master", mode: "edit", isTrialActive: false,
      presetStack: createEmptyPresetStack(), recipe: fromPreset(FALLBACK_PRESETS[0]),
    };
  }

  it("invalidates a reply when any setting that it would replace changes", () => {
    const initial = target();
    const key = autoPilotTargetKey(initial);
    for (const field of ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temperature", "tint"] as const) {
      const edited = structuredClone(initial);
      edited.recipe.adjustments.color[field] += 0.01;
      expect(autoPilotTargetKey(edited)).not.toBe(key);
    }
    const changed = structuredClone(initial);
    changed.recipe.strength_overrides.auto_subject_adaptation = !changed.recipe.strength_overrides.auto_subject_adaptation;
    expect(autoPilotTargetKey(changed)).not.toBe(key);
    initial.recipe.adjustments.ai_color = { ...analysis, strength: 35 };
    const mixKey = autoPilotTargetKey(initial);
    expect(mixKey).not.toBe(key);
    initial.recipe.adjustments.ai_color.tint += 0.1;
    expect(autoPilotTargetKey(initial)).not.toBe(mixKey);
  });

  it("separates trial, copy, project, photo, cleanup and preset destinations", () => {
    const initial = target();
    const key = autoPilotTargetKey(initial);
    for (const change of [
      { source: "b.jpg" }, { copyId: "alt" }, { projectId: "q" }, { isTrialActive: true }, { mode: "delivery" },
    ]) expect(autoPilotTargetKey({ ...initial, ...change })).not.toBe(key);
    initial.recipe.adjustments.cleanup_id = "b".repeat(64);
    expect(autoPilotTargetKey(initial)).not.toBe(key);
    const second = target();
    second.recipe.preset = "alternate";
    expect(autoPilotTargetKey(second)).not.toBe(key);
  });

  it("keeps unrelated edits and applies only the analyzed fields to the latest recipe", () => {
    const initial = target();
    initial.recipe.adjustments.ai_color = { ...analysis, strength: 50 };
    const edited = structuredClone(initial);
    edited.recipe.adjustments.detail.clarity = 0.3;
    edited.recipe.adjustments.color.saturation = 0.4;
    edited.recipe.export_quality = 90;
    expect(autoPilotTargetKey(edited)).toBe(autoPilotTargetKey(initial));
    const applied = applyAutoPilot(edited.recipe, analysis);
    expect(applied.adjustments.ai_color).toBeUndefined();
    expect(edited.recipe.adjustments.ai_color?.strength).toBe(50);
    expect(applied.adjustments.detail.clarity).toBe(0.3);
    expect(applied.export_quality).toBe(90);
    expect(applied.strength_overrides.auto_subject_adaptation).toBe(true);
    expect(applied.adjustments.color).toEqual({
      ...edited.recipe.adjustments.color,
      exposure: 0.32, contrast: 0.08, highlights: -0.45, shadows: 0.52,
      whites: -0.15, blacks: -0.04, temperature: -0.06, tint: 0.02,
    });
  });
});

describe("Route A desktop foundation (3D LUT color match & AI Auto-Pilot)", () => {
  it("renders 3D semantic color match mode switcher and LUT export buttons, and normalizes method", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const recipe = normalizeRecipe({
      ...base,
      color_match: {
        reference_path: "D:\\Photos\\cinema_ref.jpg",
        strength: 0.8,
        histogram_match: false,
        protect_skin: true,
        region_match: true,
        method: "lut_3d",
      },
    });
    expect(recipe.color_match?.method).toBe("lut_3d");

    // Unknown imported method safely falls back to reinhard
    const normalizedUnknown = normalizeRecipe({
      ...base,
      color_match: {
        reference_path: "D:\\Photos\\cinema_ref.jpg",
        strength: 0.8,
        histogram_match: false,
        protect_skin: true,
        method: "unknown_future_mode" as ColorMatchSettings["method"],
      },
    });
    expect(normalizedUnknown.color_match?.method).toBe("reinhard");

    const html = renderToStaticMarkup(
      <ColorMatchPanel
        recipe={recipe}
        onChange={vi.fn()}
        inputPath="D:\\Photos\\portrait.arw"
      />,
    );
    expect(html).toContain('aria-label="追色模式"');
    expect(html).toContain("3D 智能追色");
    expect(html).toContain("经典色彩匹配");
    expect(html).toContain("存入 LUT 库");
    expect(html).toContain("导出 .cube");
    expect(html).toMatch(/aria-pressed="true"[^>]*>3D 智能追色/);
  });

  const linked: ColorMatchSettings = {
    reference_path: "D:/refs/studio.png", method: "lut_3d", strength: 0.75,
    histogram_match: false, protect_skin: true, region_match: false,
  };

  it("keeps the single slider for legacy recipes and can relink without hidden overrides", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const html = (color_match: ColorMatchSettings) => renderToStaticMarkup(
      <ColorMatchPanel recipe={{ ...base, color_match }} onChange={vi.fn()} />,
    );
    const legacy = html(linked);
    expect(legacy).toContain('aria-label="追色强度"');
    expect(legacy).not.toContain('aria-label="影调强度"');
    expect(legacy).toContain("分开调节");
    const separate = setColorMatchStrengths(linked, { tone: 0.75, color: 0.75, split: true });
    expect(setColorMatchStrengths(separate, { tone: 0.75, color: 0.75, split: false })).toStrictEqual(linked);
    const colorOnly = setColorMatchStrengths(separate, { tone: 0, color: 0.84, split: true });
    expect(colorOnly).toMatchObject({ tone_strength: 0, color_strength: 0.84, strength: 0.42 });
    const split = html(colorOnly);
    expect(split).toContain('aria-label="影调强度" aria-valuetext="0%"');
    expect(split).toContain('aria-label="色彩强度" aria-valuetext="84%"');
    expect(split).not.toContain('aria-label="追色强度"');
    expect(setColorMatchStrengths(colorOnly, { tone: 0, color: 0.84, split: false }))
      .toStrictEqual({ ...linked, strength: 0.42 });
    expect(colorOnly.tone_strength).toBe(0);
    expect(setColorMatchStrengths(linked, { tone: 0.29, color: 0, split: false }).strength).toBe(0.15);
    expect(setColorMatchStrengths(linked, { tone: 0.001, color: 0, split: false }).strength).toBe(0.0005);
  });

  it("validates the two axes independently and treats an explicit zero as a value", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const normalized = (tone: unknown, color: unknown) => normalizeRecipe({
      ...base, color_match: { ...linked, tone_strength: tone, color_strength: color } as ColorMatchSettings,
    }).color_match;
    expect(normalized(null, undefined)).toStrictEqual(linked);
    expect(normalized(NaN, "1")).toStrictEqual(linked);
    expect(normalized(2, -1)).toStrictEqual({ ...linked, tone_strength: 1, color_strength: 0 });
    expect(normalized(0, Infinity)).toStrictEqual({ ...linked, tone_strength: 0 });
    expect(effectiveColorMatchStrength(normalized(0, undefined))).toBe(0.75);
    expect(effectiveColorMatchStrength(normalized(undefined, 0))).toBe(0.75);
    const off = { ...base, color_match: normalized(0, 0) };
    expect(effectiveColorMatchStrength(off.color_match)).toBe(0);
    expect(isSceneDomainNeutral(off)).toBe(true);
    expect(isRecipeUnretouched(off)).toBe(true);
    const toneOnly = { ...base, color_match: { ...linked, strength: 0, tone_strength: 0.4 } };
    expect(isSceneDomainNeutral(toneOnly)).toBe(false);
    expect(isRecipeUnretouched(toneOnly)).toBe(false);
  });

  it("does not reuse a global single-strength GPU LUT across split axes or spatial matching", () => {
    const rendered = { ...fromPreset(FALLBACK_PRESETS[0]), color_match: linked };
    const colorMatchKey = buildColorMatchGpuKey(linked);
    expect(colorMatchKey).toBeTruthy();
    const currentSlider = { ...rendered, color_match: { ...linked, strength: 0.27 } };
    const options = { hasColorMatchLut3D: true, colorMatchKey, hasColorMatchMask: true };
    expect(computeDarkroomGpuDelta(currentSlider, rendered, options)).toMatchObject({
      usesColorMatchMask: true, needsLocalMask: true, localDelta: null, colorMatchLutParams: [0.75, 0.27, 1],
    });
    expect(computeDarkroomGpuDelta(currentSlider, rendered, { ...options, hasColorMatchMask: false }))
      .toMatchObject({ usesColorMatchMask: false, needsLocalMask: false });
    expect(buildColorMatchGpuKey({ ...linked, tone_strength: null, color_strength: null })).toBe(colorMatchKey);
    for (const patch of [{ tone_strength: 0 }, { color_strength: 0.75 }, { region_match: true }]) {
      const current = { ...rendered, color_match: { ...linked, ...patch } };
      expect(buildColorMatchGpuKey(current.color_match)).toBeNull();
      expect(computeDarkroomGpuDelta(current, rendered, { hasColorMatchLut3D: true, colorMatchKey })).toBeNull();
    }
  });

  it("keeps local matching scoped across reload, selective sync and undo", () => {
    const original = { ...fromPreset(FALLBACK_PRESETS[0]), color_match: linked };
    const display = (recipe: typeof original) => renderToStaticMarkup(
      <ColorMatchPanel recipe={recipe} onChange={vi.fn()} />,
    );
    expect(display(original)).not.toContain('aria-label="追色范围"');
    for (const match_area of ["subject", "background"] as const) {
      const cm = { ...linked, match_area, region_match: true, tone_strength: 0, color_strength: 0.82 };
      const recipe = { ...original, color_match: cm };
      const markup = display(recipe);
      expect(markup).toContain('aria-label="追色范围"');
      expect(markup).toContain("仅人物");
      expect(markup).toContain("仅背景");
      expect(markup).toContain("局部追色依赖照片蒙版");
      expect(buildColorMatchGpuKey({ ...linked, match_area })).toBeNull();
      const reload = normalizeRecipe(JSON.parse(JSON.stringify(recipe)));
      expect(reload.color_match).toStrictEqual(cm);
      expect(normalizeRecipe({ ...recipe, color_match: { ...cm, region_match: false } }).color_match)
        .toStrictEqual(cm);
      const histories = { src: createHistory(recipe), dst: createHistory(original) };
      const { histories: synced, batch } = syncPhotoHistories(histories, {
        sourcePath: "src", sourceRecipe: recipe, targets: ["dst"],
        fields: ["colorAndRegions"], defaultRecipe: original,
      });
      expect(synced.dst.entries[synced.dst.index].recipe.color_match).toStrictEqual(cm);
      const { histories: undone } = undoPhotoSync(synced, batch!);
      expect(undone.dst.entries[undone.dst.index].recipe.color_match).toStrictEqual(linked);
    }
    expect(normalizeRecipe({ ...original, color_match: { ...linked, match_area: "all" } }).color_match)
      .toStrictEqual(linked);
    expect(normalizeRecipe({ ...original, color_match: { ...linked, match_area: "unknown" } as unknown as ColorMatchSettings }).color_match)
      .toBeNull();
  });

  it("syncs, reloads and undoes separate tone and color as part of the selected color group", () => {
    const prev = { ...fromPreset(FALLBACK_PRESETS[0]), color_match: linked };
    const next = { ...prev, color_match: { ...linked, tone_strength: 0, color_strength: 0.92 } };
    const original = { first: createHistory(next), second: createHistory(prev) };
    const { histories, batch } = syncPhotoHistories(original, {
      sourcePath: "first", sourceRecipe: next, targets: ["second"],
      fields: ["colorAndRegions"], defaultRecipe: prev,
    });
    expect(batch).toBeTruthy();
    const synced = histories.second.entries[histories.second.index].recipe;
    expect(normalizeRecipe(JSON.parse(JSON.stringify(synced))).color_match).toEqual(next.color_match);
    const { histories: undone } = undoPhotoSync(histories, batch!);
    expect(undone.second.entries[undone.second.index].recipe.color_match).toStrictEqual(linked);
  });

  it("renders AI Auto-Pilot trigger in EditWorkbench when onRunAutoPilot is supplied", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={recipe}
        presetDefaults={recipe}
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
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={false}
        onSelectFace={vi.fn()}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: true,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
        }}
        onLocalEditorState={vi.fn()}
        onLocalSettings={vi.fn()}
        manualRepair={{
          state: {
            tool: null,
            brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
            cloneSource: null,
            showMask: true,
            healEngine: "auto",
          },
          onState: vi.fn(),
          onUndo: vi.fn(),
          onClear: vi.fn(),
        }}
        previewReady={true}
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
        onRunAutoPilot={vi.fn()}
      />,
    );
    expect(html).toContain("AI 智能初修");
  });

  it("calls /api/edit/autopilot and /api/color-match/export-lut with expected payloads", async () => {
    const calls: Array<{ url: string; method?: string; body?: string }> = [];
    const mockAutoPilot: AutoPilotResponse = {
      exposure: 0.32,
      contrast: 0.08,
      highlights: -0.45,
      shadows: 0.52,
      whites: -0.15,
      blacks: -0.04,
      temperature: -0.06,
      tint: 0.02,
      recommended_preset: "backlit_warm",
      auto_subject_adaptation: true,
      scene_kind: "backlit",
      scene_diagnosis: "检测到逆光人像，已自动压暗高光并提亮人物阴影。",
      faces_detected: 1,
      face_luma_median: 0.41,
      background_luma_median: 0.84,
    };
    const mockExport: ExportColorMatchLutResponse = {
      filename: "cinematic.cube",
      cube_content: "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
      asset: {
        id: "a".repeat(64),
        name: "Cinematic",
        size: 17,
        title: "Cinematic",
        domain_min: [0, 0, 0],
        domain_max: [1, 1, 1],
        created_at: "2026-01-01T00:00:00Z",
      },
    };

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({
        url,
        method: init?.method,
        body: typeof init?.body === "string" ? init.body : undefined,
      });
      const payload = url.includes("/api/edit/autopilot") ? mockAutoPilot : mockExport;
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;

    const ap = await analyzeAutoPilot("D:\\Shoot\\backlit.arw");
    expect(ap.scene_kind).toBe("backlit");
    expect(ap.shadows).toBe(0.52);

    const exported = await exportColorMatchLut({
      color_match: {
        reference_path: "D:\\Shoot\\ref.jpg",
        strength: 0.85,
        histogram_match: false,
        protect_skin: true,
        region_match: false,
        method: "lut_3d",
      },
      input_path: "D:\\Shoot\\backlit.arw",
      name: "Cinematic",
      save_to_library: true,
    });
    expect(exported.asset?.size).toBe(17);

    expect(calls).toHaveLength(2);
    expect(calls[0].url).toContain("/api/edit/autopilot");
    expect(calls[0].method).toBe("POST");
    expect(JSON.parse(calls[0].body ?? "{}")).toEqual({ input_path: "D:\\Shoot\\backlit.arw" });

    expect(calls[1].url).toContain("/api/color-match/export-lut");
    expect(calls[1].method).toBe("POST");
    expect(JSON.parse(calls[1].body ?? "{}")).toMatchObject({
      input_path: "D:\\Shoot\\backlit.arw",
      name: "Cinematic",
      save_to_library: true,
      color_match: { method: "lut_3d", protect_skin: true },
    });
    expect(JSON.parse(calls[1].body ?? "{}")).not.toHaveProperty("source_recipe");

    const source = fromPreset(FALLBACK_PRESETS[0]);
    source.adjustments.color.exposure = 0.85;
    const settings: ColorMatchSettings = {
      reference_path: "D:\\Shoot\\reference.tif",
      method: "reinhard",
      strength: 0,
      tone_strength: 0.64,
      color_strength: 0,
      histogram_match: true,
      protect_skin: false,
      region_match: false,
    };
    await exportColorMatchLut({
      color_match: settings,
      source_recipe: source,
      input_path: "D:\\Shoot\\studio.arw",
      save_to_library: false,
    });
    const saved = JSON.parse(calls[2].body ?? "{}");
    expect(saved.color_match).toEqual(settings);
    expect(saved.source_recipe).toEqual({
      preset: source.preset,
      strength_overrides: source.strength_overrides,
      adjustments: source.adjustments,
      face_edits: source.face_edits,
    });
    expect(saved.source_recipe.adjustments.color.exposure).toBe(0.85);

    await exportColorMatchLut({ color_match: settings, source_recipe: source, input_path: null });
    expect(JSON.parse(calls[3].body ?? "{}")).not.toHaveProperty("source_recipe");
  });
});

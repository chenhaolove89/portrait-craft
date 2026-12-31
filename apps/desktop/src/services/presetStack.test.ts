import { describe, expect, it } from "vitest";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "./fallbackPresetsV2";
import {
  applyPresetV2ToRecipe,
  clearPresetSlot,
  computeSlotBaselineRecipe,
  createEmptyPresetStack,
  detectChangedScopes,
  enforceChildSafeOnRecipe,
  extractPresetPayloadFromRecipe,
  isRecipeUnretouched,
  reconcileManualEdit,
  resetPresetSlotToBaseline,
  resetScopesToNeutral,
  setPresetSlotStrength,
  togglePresetSlotEnabled,
} from "./presetStack";
import { appendHistory, createHistory, jumpHistory, syncPhotoHistories } from "./useEditHistory";
import { parseWorkspace } from "./workspace";
import { fromPreset, createNeutralRecipe } from "./recipes";
import { parseXmpToPresetV2 } from "./xmpPresetImporter";
import type { PresetV2 } from "../types/api";

const lookup = new Map<string, PresetV2>(FALLBACK_PRESETS_V2.map((item) => [item.id, item]));

function initialRecipe() {
  return fromPreset(FALLBACK_PRESETS.find((p) => p.name === "natural_portrait") ?? FALLBACK_PRESETS[0]);
}

describe("presetStack white-box composable engine", () => {
  it("keeps portrait and scene slots strictly orthogonal without overwriting each other", () => {
    const start = initialRecipe();
    const stack0 = createEmptyPresetStack();

    const commercialPortrait = lookup.get("builtin:portrait:commercial_glamour")!;
    const fujiScene = lookup.get("builtin:scene:fuji_classic_chrome")!;
    const hkScene = lookup.get("builtin:scene:retro_hk_film")!;

    // 1. Apply portrait preset -> writes real portrait sliders, leaves scene color untouched
    const step1 = applyPresetV2ToRecipe(start, stack0, commercialPortrait, lookup);
    expect(step1.stack.portrait?.presetId).toBe(commercialPortrait.id);
    expect(step1.stack.scene).toBeNull();
    expect(step1.recipe.strength_overrides.neutral_gray).toBeCloseTo(0.46, 3);
    expect(step1.recipe.strength_overrides.body_skin_tone).toBeCloseTo(0.84, 3);
    expect(step1.recipe.adjustments.color.contrast).toBe(start.adjustments.color.contrast);

    // 2. Stack scene preset -> writes real color/HSL/grading sliders, preserves portrait values 100%
    const step2 = applyPresetV2ToRecipe(step1.recipe, step1.stack, fujiScene, lookup);
    expect(step2.stack.portrait?.presetId).toBe(commercialPortrait.id);
    expect(step2.stack.scene?.presetId).toBe(fujiScene.id);
    expect(step2.recipe.strength_overrides.neutral_gray).toBeCloseTo(0.46, 3);
    expect(step2.recipe.strength_overrides.body_skin_tone).toBeCloseTo(0.84, 3);
    expect(step2.recipe.adjustments.color.contrast).toBeCloseTo(0.10, 3);
    expect(step2.recipe.adjustments.color.hsl.green?.hue).toBeCloseTo(18, 3);
    expect(step2.recipe.adjustments.color_grading?.shadows.hue).toBeCloseTo(186, 3);

    // 3. Switch scene preset -> clears Fuji green/blue HSL & writes Retro HK, still preserves portrait 100%
    const step3 = applyPresetV2ToRecipe(step2.recipe, step2.stack, hkScene, lookup);
    expect(step3.recipe.strength_overrides.neutral_gray).toBeCloseTo(0.46, 3);
    expect(step3.recipe.strength_overrides.jaw_slim).toBeCloseTo(0.32, 3);
    expect(step3.recipe.adjustments.color.hsl.blue).toBeUndefined();
    expect(step3.recipe.adjustments.color.hsl.red?.saturation).toBeCloseTo(0.16, 3);
    expect(step3.recipe.adjustments.vignette_amount).toBeCloseTo(-22, 3);
  });

  it("applies formula V_k = clamp(N_k + (B_k - N_k) * s + delta_k) while preserving manual edits", () => {
    const start = initialRecipe();
    const customScene: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "user:scene:test_exposure",
      kind: "scene",
      name: "暖调测试",
      category: "测试",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "Tester" },
      origin: { source: "native" },
      scopes: ["scene.tone_color"],
      default_strength: 1.0,
      child_safe: false,
      payload: {
        strengths: {},
        adjustments: {
          color: {
            exposure: 0.3,
            contrast: 0.2,
            highlights: 0,
            shadows: 0,
            whites: 0,
            blacks: 0,
            temperature: 0.1,
            tint: 0,
            vibrance: 0,
            saturation: 0,
            black_point: 0,
            white_point: 1,
            gamma: 1,
            curve: [0, 0.25, 0.5, 0.75, 1],
            curve_red: [0, 0.25, 0.5, 0.75, 1],
            curve_green: [0, 0.25, 0.5, 0.75, 1],
            curve_blue: [0, 0.25, 0.5, 0.75, 1],
            hsl: {},
          },
        },
      },
      created_at: "2026-12-09T00:00:00Z",
      updated_at: "2026-12-09T00:00:00Z",
    };

    const applied = applyPresetV2ToRecipe(start, createEmptyPresetStack(), customScene);
    expect(applied.recipe.adjustments.color.exposure).toBeCloseTo(0.3, 4);
    expect(applied.stack.scene?.modified).toBe(false);

    // User manually raises exposure from +0.30 to +0.50 (delta = +0.20)
    const manualRecipe = {
      ...applied.recipe,
      adjustments: {
        ...applied.recipe.adjustments,
        color: {
          ...applied.recipe.adjustments.color,
          exposure: 0.5,
        },
      },
    };
    const reconciledStack = reconcileManualEdit(applied.recipe, manualRecipe, applied.stack);
    expect(reconciledStack.scene?.modified).toBe(true);
    expect(reconciledStack.scene?.manualDelta["a.color.exposure"]).toBeCloseTo(0.2, 4);

    // Lower scene slot strength to 50% -> exposure becomes 0.30 * 0.5 + 0.20 = 0.35, contrast becomes 0.20 * 0.5 = 0.10
    const scaled = setPresetSlotStrength(manualRecipe, reconciledStack, "scene", 0.5);
    expect(scaled.recipe.adjustments.color.exposure).toBeCloseTo(0.35, 4);
    expect(scaled.recipe.adjustments.color.contrast).toBeCloseTo(0.1, 4);

    // Disable scene slot temporarily -> exposure keeps manual +0.20 delta, contrast drops to 0
    const disabled = togglePresetSlotEnabled(scaled.recipe, scaled.stack, "scene", false);
    expect(disabled.recipe.adjustments.color.exposure).toBeCloseTo(0.2, 4);
    expect(disabled.recipe.adjustments.color.contrast).toBeCloseTo(0, 4);

    // Re-enable & reset slot baseline -> drops manual delta, restores 50% baseline (exposure 0.15)
    const reenabled = togglePresetSlotEnabled(disabled.recipe, disabled.stack, "scene", true);
    const reset = resetPresetSlotToBaseline(reenabled.recipe, reenabled.stack, "scene");
    expect(reset.stack.scene?.modified).toBe(false);
    expect(reset.recipe.adjustments.color.exposure).toBeCloseTo(0.15, 4);
  });

  it("expands combo presets transparently into independent portrait and scene slots", () => {
    const start = initialRecipe();
    const combo = lookup.get("builtin:combo:forest_wedding_suite")!;

    const applied = applyPresetV2ToRecipe(start, createEmptyPresetStack(), combo, lookup);
    expect(applied.stack.portrait?.presetId).toBe("builtin:portrait:bridal_radiance");
    expect(applied.stack.scene?.presetId).toBe("builtin:scene:forest_wedding");
    expect(applied.recipe.strength_overrides.body_skin_tone).toBeCloseTo(0.72, 3);
    expect(applied.recipe.adjustments.background.hsl.green?.hue).toBeCloseTo(22, 3);

    // Clearing scene slot leaves bridal portrait intact
    const clearedScene = clearPresetSlot(applied.recipe, applied.stack, "scene");
    expect(clearedScene.stack.scene).toBeNull();
    expect(clearedScene.stack.portrait?.presetId).toBe("builtin:portrait:bridal_radiance");
    expect(clearedScene.recipe.strength_overrides.body_skin_tone).toBeCloseTo(0.72, 3);
    expect(clearedScene.recipe.adjustments.background.hsl.green).toBeUndefined();
  });

  it("enforces child-safe ceilings even when portrait slot strength is boosted to 150%", () => {
    const start = initialRecipe();
    const childPortrait = lookup.get("builtin:portrait:child_safe")!;

    const applied = applyPresetV2ToRecipe(start, createEmptyPresetStack(), childPortrait, lookup);
    expect(applied.recipe.preset).toBe("child_safe");

    const boosted = setPresetSlotStrength(applied.recipe, applied.stack, "portrait", 1.5);
    expect(boosted.recipe.strength_overrides.allow_liquify).toBe(false);
    expect(boosted.recipe.strength_overrides.allow_face_reshape).toBe(false);
    expect(boosted.recipe.strength_overrides.allow_body_reshape).toBe(false);
    expect(boosted.recipe.strength_overrides.skin_smoothing).toBeLessThanOrEqual(0.35);
    expect(boosted.recipe.strength_overrides.skin_whitening).toBeLessThanOrEqual(0.25);
  });

  it("detects changed scopes and extracts clean portable payloads without single-photo masks", () => {
    const start = initialRecipe();
    const combo = lookup.get("builtin:combo:commercial_studio_flagship")!;
    const applied = applyPresetV2ToRecipe(start, createEmptyPresetStack(), combo, lookup);

    const detected = detectChangedScopes(applied.recipe);
    expect(detected).toContain("portrait.skin");
    expect(detected).toContain("portrait.makeup");
    expect(detected).toContain("scene.regions");
    expect(detected).toContain("scene.lighting_backdrop");

    const sceneOnly = extractPresetPayloadFromRecipe(applied.recipe, ["scene.regions", "scene.lighting_backdrop"]);
    expect(Object.keys(sceneOnly.strengths)).toHaveLength(0);
    expect(sceneOnly.adjustments.relight?.preset).toBe("soft_fill");
    expect("local_adjustments" in sceneOnly.adjustments).toBe(false);
  });

  it("imports Lightroom .xmp directly as a pure white-box scene PresetV2 without touching portrait retouch", () => {
    const xmp = `
      <x:xmpmeta xmlns:x="adobe:ns:meta/">
        <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Exposure2012="+0.45"
            crs:Highlights2012="-30"
            crs:Shadows2012="+25"
            crs:HueAdjustmentGreen="+20"
            crs:SaturationAdjustmentGreen="-35"
            crs:GrainAmount="18"
            crs:PostCropVignetteAmount="-15">
            <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">LR 森系测试</rdf:li></rdf:Alt></crs:Name>
          </rdf:Description>
        </rdf:RDF>
      </x:xmpmeta>
    `;

    const parsed = parseXmpToPresetV2(xmp, "forest.xmp");
    expect(parsed.payload.kind).toBe("scene");
    expect(parsed.payload.name).toBe("LR 森系测试");
    expect(parsed.payload.origin?.source).toBe("lightroom_xmp");
    expect(parsed.payload.scopes).toEqual(["scene.tone_color", "scene.hsl_grading", "scene.detail_effects"]);
    expect(Object.keys(parsed.payload.payload.strengths)).toHaveLength(0);
    expect(parsed.payload.payload.adjustments.color?.exposure).toBeCloseTo(0.45, 3);
    expect(parsed.payload.payload.adjustments.detail?.grain).toBeCloseTo(0.18, 3);
  });

  it("atomically snapshots & restores preset_stack across undo/redo and coalesces strength drags", () => {
    const start = initialRecipe();
    const t0 = "2026-12-09T10:00:00.000Z";
    const t1 = "2026-12-09T10:00:02.000Z";
    const t2 = "2026-12-09T10:00:02.200Z";
    const t3 = "2026-12-09T10:00:02.400Z";

    let hist = createHistory(start, t0);
    const fuji = lookup.get("builtin:scene:fuji_classic_chrome")!;
    const applied = applyPresetV2ToRecipe(start, createEmptyPresetStack(), fuji, lookup);
    hist = appendHistory(hist, applied.recipe, applied.label, t1, false, applied.stack);

    // Simulate rapid strength drags within 700ms with stable label -> coalesced into one undo entry
    const s1 = setPresetSlotStrength(applied.recipe, applied.stack, "scene", 0.7);
    hist = appendHistory(hist, s1.recipe, "场景色彩强度", t2, true, s1.stack);
    const s2 = setPresetSlotStrength(s1.recipe, s1.stack, "scene", 0.5);
    hist = appendHistory(hist, s2.recipe, "场景色彩强度", t3, true, s2.stack);

    expect(hist.entries).toHaveLength(3);
    expect(hist.entries[hist.index].preset_stack?.scene?.strength).toBeCloseTo(0.5, 4);

    // Undo once -> strength returns to 1.0 (before drag)
    hist = jumpHistory(hist, hist.index - 1);
    expect(hist.entries[hist.index].preset_stack?.scene?.strength).toBeCloseTo(1.0, 4);

    // Undo again -> back to initial state with NO ghost scene slot lingering
    hist = jumpHistory(hist, hist.index - 1);
    expect(hist.entries[hist.index].preset_stack).toBeUndefined();

    // Redo back to end -> both recipe and 50% slot state return together
    hist = jumpHistory(hist, 2);
    expect(hist.entries[hist.index].preset_stack?.scene?.presetId).toBe(fuji.id);
    expect(hist.entries[hist.index].preset_stack?.scene?.strength).toBeCloseTo(0.5, 4);
  });

  it("strips stale legacy scene grading & vivid look when entering a portrait preset from a classic preset", () => {
    const baseHk = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "vintage_hk")!);
    const classicWithBg = {
      ...baseHk,
      adjustments: {
        ...baseHk.adjustments,
        background: {
          ...baseHk.adjustments.background,
          exposure: -0.25,
          temperature: -0.18,
        },
        vignette_amount: -22,
      },
    };
    const porcelain = lookup.get("builtin:portrait:porcelain_glow")!;
    const applied = applyPresetV2ToRecipe(classicWithBg, createEmptyPresetStack(), porcelain, lookup);

    // Selecting a portrait preset from a classic preset must NOT leave stale classic background grading or vivid look!
    expect(applied.recipe.preset).toBe("natural_portrait");
    expect(applied.recipe.adjustments.background.exposure).toBe(0);
    expect(applied.recipe.adjustments.background.temperature).toBe(0);
    expect(applied.recipe.adjustments.vignette_amount).toBe(0);
    expect(applied.stack.portrait?.presetId).toBe(porcelain.id);
    expect(applied.stack.scene).toBeNull();
  });

  it("createNeutralRecipe cancels all retouching and records cleanly in undo history", () => {
    const start = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "commercial_portrait")!);
    const hist0 = createHistory(start, "2026-12-10T10:00:00.000Z");
    const reset = createNeutralRecipe(start);
    expect(isRecipeUnretouched(reset)).toBe(true);
    expect(isRecipeUnretouched(start)).toBe(false);
    expect(reset.preset).toBe("natural_portrait");
    expect(reset.strength_overrides.skin_smoothing).toBe(0);
    expect(reset.strength_overrides.skin_whitening).toBe(0);
    expect(reset.strength_overrides.allow_face_reshape).toBe(false);
    expect(reset.adjustments.relight?.preset).toBe("none");
    expect(reset.adjustments.facial_details.flyaway_removal.enabled).toBe(false);

    const hist1 = appendHistory(hist0, reset, "重置全部修图", "2026-12-10T10:00:02.000Z", false, createEmptyPresetStack());
    expect(hist1.index).toBe(1);
    const undone = jumpHistory(hist1, hist1.index - 1);
    expect(undone.index).toBe(0);
    expect(undone.entries[undone.index].recipe.preset).toBe("commercial_portrait");
  });

  it("strips stale legacy scene grading & vivid look when switching from vintage_hk to a v2 scene preset", () => {
    const baseHk = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "vintage_hk")!);
    // Hydrate the backend vintage_hk grading fields onto the recipe (offline FALLBACK_PRESETS omits adjustments)
    const vintageHk = {
      ...baseHk,
      adjustments: {
        ...baseHk.adjustments,
        vignette_amount: -22,
        color: {
          ...baseHk.adjustments.color,
          hsl: {
            red: { hue: -4, saturation: 0.16, lightness: -0.04, saturation_limit: 0.82 },
          },
        },
        color_grading: {
          shadows: { hue: 162, saturation: 20, luminance: -3 },
          midtones: { hue: 40, saturation: 8, luminance: 0 },
          highlights: { hue: 38, saturation: 16, luminance: 2 },
          blending: 58,
          balance: 0,
        },
      },
    };
    expect(vintageHk.adjustments.vignette_amount).toBe(-22);
    expect(vintageHk.adjustments.color_grading.shadows.saturation).toBeGreaterThan(15);

    const studioGrey = lookup.get("builtin:scene:studio_grey")!;
    const applied = applyPresetV2ToRecipe(vintageHk, createEmptyPresetStack(), studioGrey, lookup);

    // Implicit vivid look & stale vintage_hk vignette/color_grading/HSL must be cleared cleanly
    expect(applied.recipe.preset).toBe("natural_portrait");
    expect(applied.recipe.adjustments.vignette_amount).toBe(0);
    expect(applied.recipe.adjustments.color_grading?.shadows.saturation).toBe(0);
    expect(applied.recipe.adjustments.color.hsl.red).toBeUndefined();
    // New studio_grey fields are written
    expect(applied.recipe.adjustments.backdrop?.cleanup_strength).toBeCloseTo(0.35, 3);
    // Portrait fields from vintage_hk stay completely intact
    expect(applied.recipe.strength_overrides.lip_color).toBeCloseTo(vintageHk.strength_overrides.lip_color, 3);
  });

  it("computes active slot baseline for double-click reset and tracks restore manual deltas", () => {
    const start = initialRecipe();
    const fuji = lookup.get("builtin:scene:fuji_classic_chrome")!;
    const applied = applyPresetV2ToRecipe(start, createEmptyPresetStack(), fuji, lookup);
    const scaled = setPresetSlotStrength(applied.recipe, applied.stack, "scene", 0.5);

    const manuallyTweaked = {
      ...scaled.recipe,
      adjustments: {
        ...scaled.recipe.adjustments,
        color: { ...scaled.recipe.adjustments.color, contrast: 0.45 },
        restore: {
          mode: "denoise" as const,
          strength: 40,
          detail_preserve: 35,
          face_restore_enabled: false,
          face_restore_fidelity: 0.8,
          face_restore_strength: 65,
        },
      },
    };
    const reconciled = reconcileManualEdit(scaled.recipe, manuallyTweaked, scaled.stack);
    expect(reconciled.scene?.modified).toBe(true);
    expect(reconciled.scene?.manualDelta["a.restore.mode"]).toBe("denoise");
    expect(reconciled.scene?.manualDelta["a.restore.strength"]).toBe(40);

    // Changing scene strength preserves user's manual restore tweak
    const boosted = setPresetSlotStrength(manuallyTweaked, reconciled, "scene", 1.0);
    expect(boosted.recipe.adjustments.restore?.mode).toBe("denoise");
    expect(boosted.recipe.adjustments.restore?.strength).toBe(40);

    // Double-click baseline returns 100% Fuji contrast (0.10), not user's manual 0.45 nor neutral 0
    const baseline = computeSlotBaselineRecipe(start, boosted.stack);
    expect(baseline.adjustments.color.contrast).toBeCloseTo(0.10, 4);
  });

  it("sanitizes corrupt persisted preset_stack safely and preserves 3D relight/depth & batch-sync edits", () => {
    const start = initialRecipe();
    const studioGrey = lookup.get("builtin:scene:studio_grey")!;
    const applied = applyPresetV2ToRecipe(start, createEmptyPresetStack(), studioGrey, lookup);

    // 1) Corrupt preset_stack in localStorage must never crash parseWorkspace
    const restored = parseWorkspace({
      version: 1,
      input_dir: "D:/photos",
      output_dir: "D:/out",
      compute_mode: "local",
      preview_path: "D:/photos/a.jpg",
      active_recipe: applied.recipe,
      histories: {
        "D:/photos/a.jpg": {
          index: 0,
          updated_at: "2026-12-09T10:00:00Z",
          entries: [
            {
              id: "e1",
              label: "corrupt",
              created_at: "2026-12-09T10:00:00Z",
              recipe: applied.recipe,
              preset_stack: { portrait: { broken: true }, scene: { presetId: 123 } },
            },
          ],
        },
      },
    });
    expect(restored).not.toBeNull();
    expect(restored?.histories["D:/photos/a.jpg"].entries[0].preset_stack).toBeUndefined();

    // 2) Manual 3D virtual light drag & depth aperture tweak survive scene strength changes
    const withCustomLight = {
      ...applied.recipe,
      adjustments: {
        ...applied.recipe.adjustments,
        depth_aperture: 0.25,
        relight: {
          ...applied.recipe.adjustments.relight!,
          preset: "custom" as const,
          key_light: {
            enabled: true, x: 0.8, y: 0.2, z: 0.5, intensity: 72,
            cone_angle: 50, falloff: 40, warmth: 15, tint: 0, color_hex: null,
          },
        },
      },
    };
    const reconciled = reconcileManualEdit(applied.recipe, withCustomLight, applied.stack);
    const scaled = setPresetSlotStrength(withCustomLight, reconciled, "scene", 0.5);
    expect(scaled.recipe.adjustments.depth_aperture).toBeCloseTo(0.25, 3);
    expect(scaled.recipe.adjustments.relight?.key_light?.x).toBeCloseTo(0.8, 3);

    // 3) Batch sync into a target photo with an active scene slot marks target slot modified
    const sourcePhoto = {
      ...start,
      adjustments: {
        ...start.adjustments,
        color: { ...start.adjustments.color, exposure: 0.8 },
      },
    };
    const targetHist = createHistory(applied.recipe, "2026-12-09T10:00:00Z", applied.stack);
    const { histories } = syncPhotoHistories(
      { "D:/a.jpg": createHistory(sourcePhoto), "D:/b.jpg": targetHist },
      {
        sourcePath: "D:/a.jpg",
        sourceRecipe: sourcePhoto,
        targets: ["D:/b.jpg"],
        fields: ["colorAndRegions"],
        defaultRecipe: start,
      },
    );
    const targetLatest = histories["D:/b.jpg"].entries[histories["D:/b.jpg"].index];
    expect(targetLatest.recipe.adjustments.color.exposure).toBeCloseTo(0.8, 3);
    expect(targetLatest.preset_stack?.scene?.presetId).toBe(studioGrey.id);
  });

  it("handles adjustments.ai_skin across detectChangedScopes, extract, materialize, reset, preset switch, and child_safe", () => {
    const base = createNeutralRecipe(initialRecipe());
    const withAiSkin = {
      ...base,
      adjustments: { ...base.adjustments, ai_skin: 60 },
    };

    // 1. detectChangedScopes & extractPresetPayloadFromRecipe capture ai_skin under portrait.skin
    expect(detectChangedScopes(withAiSkin)).toContain("portrait.skin");
    const extracted = extractPresetPayloadFromRecipe(withAiSkin, ["portrait.skin"]);
    expect(extracted.adjustments.ai_skin).toBe(60);

    // 2. resetScopesToNeutral clears ai_skin for portrait.skin
    const reset = resetScopesToNeutral(withAiSkin, ["portrait.skin"]);
    expect(reset.adjustments.ai_skin).toBeUndefined();

    // 3. enforceChildSafeOnRecipe clears ai_skin
    const childEnforced = enforceChildSafeOnRecipe(withAiSkin, true);
    expect(childEnforced.adjustments.ai_skin).toBeUndefined();

    // 4. Materializing a portrait preset v2 with ai_skin writes, scales, reconciles manual edits, and clears when switched
    const aiSkinPreset: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "user:portrait:ai_skin_test",
      kind: "portrait",
      name: "AI 肤质测试预设",
      category: "测试",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "Tester" },
      origin: { source: "native" },
      scopes: ["portrait.skin"],
      default_strength: 1.0,
      child_safe: false,
      payload: extracted,
      created_at: "2026-12-25T00:00:00Z",
      updated_at: "2026-12-25T00:00:00Z",
    };

    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), aiSkinPreset);
    expect(applied.recipe.adjustments.ai_skin).toBe(60);

    // Scaling slot strength to 50% scales ai_skin to 30
    const half = setPresetSlotStrength(applied.recipe, applied.stack, "portrait", 0.5);
    expect(half.recipe.adjustments.ai_skin).toBe(30);

    // Manual edit +20 delta survives strength rescaling
    const manual = {
      ...half.recipe,
      adjustments: { ...half.recipe.adjustments, ai_skin: 50 },
    };
    const reconciled = reconcileManualEdit(half.recipe, manual, half.stack);
    expect(reconciled.portrait?.modified).toBe(true);
    const fullWithDelta = setPresetSlotStrength(manual, reconciled, "portrait", 1.0);
    expect(fullWithDelta.recipe.adjustments.ai_skin).toBe(80);

    // Switching to another portrait preset without ai_skin leaves zero residue
    const commercial = lookup.get("builtin:portrait:commercial_glamour")!;
    const switched = applyPresetV2ToRecipe(fullWithDelta.recipe, fullWithDelta.stack, commercial, lookup);
    expect(switched.recipe.adjustments.ai_skin).toBeUndefined();

    // Switching directly from ai_skin recipe to child_safe portrait preset v2 clears ai_skin
    const childPortrait = lookup.get("builtin:portrait:child_safe")!;
    const switchedChild = applyPresetV2ToRecipe(applied.recipe, applied.stack, childPortrait, lookup);
    expect(switchedChild.recipe.preset).toBe("child_safe");
    expect(switchedChild.recipe.adjustments.ai_skin).toBeUndefined();
  });
});

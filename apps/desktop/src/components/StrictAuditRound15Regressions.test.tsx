import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { LocalBrushControls } from "./LocalBrushControls";
import { buildDefaultCapturesDir, cleanTetherDirInput } from "./TetherPanel";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { createLocalLayer } from "../services/local";
import { isRelightEffective } from "../services/parameterRegistry";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  detectChangedScopes,
  isRecipeUnretouched,
  reconcileManualEdit,
  setPresetSlotStrength,
} from "../services/presetStack";
import {
  createNeutralRecipe,
  defaultColorGrading,
  defaultRelightSettings,
  defaultRestoreSettings,
  fromPreset,
} from "../services/recipes";
import { loadReviewDraft } from "../services/reviewDrafts";
import {
  createVirtualCopy,
  deleteVirtualCopy,
  reconcileVirtualCopyFromHistory,
  switchVirtualCopy,
} from "../services/virtualCopies";
import type {
  CommercialParamMap,
  PresetV2,
  VirtualLightSource,
} from "../types/api";
import type { ReviewPublicGallery } from "../types/review";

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

describe("Strict Audit Round 15 regressions", () => {
  it("re-materializes deleted virtual copies on undo without clobbering surviving copies and avoids overwriting detached stored copies", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const editedA = structuredClone(base);
    editedA.adjustments.color.exposure = 1.25;
    const editedB = structuredClone(base);
    editedB.adjustments.color.exposure = -0.8;

    const { store: s1, created: copyA } = createVirtualCopy({}, "/photo/1.jpg", base, "副本 A");
    const s2 = reconcileVirtualCopyFromHistory(s1, "/photo/1.jpg", copyA.id, editedA);
    const { store: s3, created: copyB } = createVirtualCopy(s2, "/photo/1.jpg", editedA, "副本 B");
    const s4 = reconcileVirtualCopyFromHistory(s3, "/photo/1.jpg", copyB.id, editedB);

    // Delete copy A while copy B is active
    const { store: afterDelete } = deleteVirtualCopy(s4, "/photo/1.jpg", copyA.id);
    expect(afterDelete["/photo/1.jpg"].copies.some((c) => c.id === copyA.id)).toBe(false);

    // Undo steps history back onto deleted copyA.id with editedA recipe
    const afterUndo = reconcileVirtualCopyFromHistory(afterDelete, "/photo/1.jpg", copyA.id, editedA);
    expect(afterUndo["/photo/1.jpg"].activeId).toBe(copyA.id);
    const restoredA = afterUndo["/photo/1.jpg"].copies.find((c) => c.id === copyA.id);
    const survivingB = afterUndo["/photo/1.jpg"].copies.find((c) => c.id === copyB.id);
    const masterCopy = afterUndo["/photo/1.jpg"].copies.find((c) => c.id === "master");
    expect(restoredA?.recipe.adjustments.color.exposure).toBe(1.25);
    expect(survivingB?.recipe.adjustments.color.exposure).toBe(-0.8);
    expect(masterCopy?.recipe.adjustments.color.exposure).toBe(0);

    // Trigger B: detached history-free photo with stored active copyB -> switching to master with saveCurrent: false preserves copyB
    const switched = switchVirtualCopy(s4, "/photo/1.jpg", base, "master", undefined, { saveCurrent: false });
    expect(switched.store["/photo/1.jpg"].copies.find((c) => c.id === copyB.id)?.recipe.adjustments.color.exposure).toBe(-0.8);
    const branched = createVirtualCopy(s4, "/photo/1.jpg", base, "副本 C", undefined, { saveCurrent: false });
    expect(branched.store["/photo/1.jpg"].copies.find((c) => c.id === copyB.id)?.recipe.adjustments.color.exposure).toBe(-0.8);
  });

  it("cleans whitespace and Windows surrounding quotes in tether directory inputs and capture paths", () => {
    expect(cleanTetherDirInput('  "D:\\Studio\\Tether In"  ')).toBe("D:\\Studio\\Tether In");
    expect(cleanTetherDirInput("  /Users/studio/captures  ")).toBe("/Users/studio/captures");
    expect(buildDefaultCapturesDir('"D:\\Exports\\"')).toBe("D:\\Exports\\captures");
    expect(buildDefaultCapturesDir(" /Users/studio/out/ ")).toBe("/Users/studio/out/captures");
  });

  it("treats dual-3D relight with all lights disabled or zero-intensity as inactive across parameterRegistry, presetStack, and InspectorCategoryRail", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const darkLightsRecipe = structuredClone(base);
    darkLightsRecipe.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "custom",
      strength: 85,
      shadow_lift: 0,
      warmth: 0,
      ambient_dim: 0,
      key_light: makeLight({ enabled: false, intensity: 80 }),
      rim_light: makeLight({ enabled: true, intensity: 0 }),
    };

    expect(isRelightEffective(darkLightsRecipe.adjustments.relight)).toBe(false);
    expect(detectChangedScopes(darkLightsRecipe)).toEqual([]);
    expect(isRecipeUnretouched(darkLightsRecipe)).toBe(true);
    expect(computeCategoryDirtyMap(darkLightsRecipe, base, {}).color).toBe(false);

    // Turning on key light makes relight active everywhere
    const litRecipe = structuredClone(darkLightsRecipe);
    litRecipe.adjustments.relight!.key_light = makeLight({ enabled: true, intensity: 60 });
    expect(isRelightEffective(litRecipe.adjustments.relight)).toBe(true);
    expect(detectChangedScopes(litRecipe)).toContain("scene.lighting_backdrop");
    expect(isRecipeUnretouched(litRecipe)).toBe(false);
    expect(computeCategoryDirtyMap(litRecipe, base, {}).color).toBe(true);
  });

  it("excludes zero-effect balance, face_restore_strength=0, facial_details strength=0, and disabled face/body warp fields from scopes and dirty dots", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const zeroEffect = structuredClone(base);
    zeroEffect.adjustments.color_grading = { ...defaultColorGrading(), balance: 45 };
    zeroEffect.adjustments.restore = {
      ...defaultRestoreSettings(),
      face_restore_enabled: true,
      face_restore_strength: 0,
    };
    zeroEffect.adjustments.facial_details.teeth_whitening = { enabled: true, strength: 0 };
    zeroEffect.adjustments.facial_details.catchlight = { enabled: true, strength: 0 };
    zeroEffect.adjustments.facial_details.catchlight_style = "ring";
    zeroEffect.strength_overrides.allow_face_reshape = false;
    zeroEffect.strength_overrides.jaw_slim = 0.45;
    zeroEffect.strength_overrides.eye_size = 0.25;
    zeroEffect.strength_overrides.allow_body_reshape = false;
    zeroEffect.strength_overrides.waist_slim = 0.4;
    zeroEffect.strength_overrides.leg_length = 0.3;

    expect(detectChangedScopes(zeroEffect)).toEqual([]);
    expect(isRecipeUnretouched(zeroEffect)).toBe(true);
    const dirty = computeCategoryDirtyMap(zeroEffect, base, {});
    expect(dirty.color).toBe(false);
    expect(dirty.portrait).toBe(false);

    // double_chin_removal with allow_face_reshape=false maps only to portrait.wrinkle_detail (not portrait.face_reshape)
    const chinOnly = structuredClone(base);
    chinOnly.strength_overrides.allow_face_reshape = false;
    chinOnly.strength_overrides.double_chin_removal = 0.25;
    expect(detectChangedScopes(chinOnly)).toEqual(["portrait.wrinkle_detail"]);

    // accessory_breast_removal stays active independently of allow_body_reshape
    const accessoryOnly = structuredClone(base);
    accessoryOnly.strength_overrides.allow_body_reshape = false;
    accessoryOnly.strength_overrides.accessory_breast_removal = 0.35;
    expect(detectChangedScopes(accessoryOnly)).toEqual(["portrait.body_reshape"]);
    expect(computeCategoryDirtyMap(accessoryOnly, base, {}).portrait).toBe(true);
  });

  it("does not corrupt active Scene preset wheel hue to 0 deg when dragging saturation to neutral center", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const scenePreset = makePresetV2({
      id: "user:scene:cool_shadows",
      kind: "scene",
      name: "冷暗调",
      scopes: ["scene.hsl_grading"],
      payload: {
        strengths: {},
        adjustments: {
          color_grading: {
            ...defaultColorGrading(),
            shadows: { hue: 210, saturation: 25, luminance: 0 },
          },
        },
      },
    });

    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), scenePreset);
    const centered = structuredClone(applied.recipe);
    centered.adjustments.color_grading = {
      ...(centered.adjustments.color_grading ?? defaultColorGrading()),
      shadows: { hue: 0, saturation: 0, luminance: 0 },
    };

    const reconciled = reconcileManualEdit(applied.recipe, centered, applied.stack);
    const boosted = setPresetSlotStrength(centered, reconciled, "scene", 1.5);
    expect(boosted.recipe.adjustments.color_grading?.shadows.saturation).toBeCloseTo(12.5, 1);
    expect(boosted.recipe.adjustments.color_grading?.shadows.hue).toBe(210);
  });

  it("aligns LocalBrushControls semantic feather slider defaultValue with createLocalLayer defaults", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const subjectLayer = createLocalLayer("l_subj", 0, "subject");
    const interactiveLayer = createLocalLayer("l_ai", 1, "interactive_ai");
    const skinLayer = createLocalLayer("l_skin", 2, "face_skin");

    for (const layer of [subjectLayer, interactiveLayer, skinLayer]) {
      const html = renderToStaticMarkup(
        <LocalBrushControls
          settings={{ ...base.adjustments, local_adjustments: [layer] }}
          state={{
            layerId: layer.id,
            toolActive: false,
            showMask: false,
            brush: { mode: "paint", size: 0.06, feather: 0.5, flow: 1 },
          }}
          previewReady
          onState={vi.fn()}
          onChange={vi.fn()}
        />,
      );
      expect(html).toContain("语义边缘羽化");
      expect(html).not.toContain("slider-modified");
    }
  });

  it("rejects array and mismatched/duplicate-key selections in loadReviewDraft and falls back cleanly", () => {
    const gallery: ReviewPublicGallery = {
      title: "样片选片",
      expires_at: "2026-12-31T00:00:00Z",
      images: [
        {
          image_id: "img1",
          filename: "01.jpg",
          photographer_rating: 4,
          photographer_flag: "keep",
          width: 1200,
          height: 1600,
          preview_url: "/p/1",
        },
        {
          image_id: "img2",
          filename: "02.jpg",
          photographer_rating: 3,
          photographer_flag: "none",
          width: 1200,
          height: 1600,
          preview_url: "/p/2",
        },
      ],
      submission: null,
    };

    const makeStorage = (raw: string) =>
      ({
        getItem: () => raw,
        setItem: vi.fn(),
        removeItem: vi.fn(),
        clear: vi.fn(),
        key: () => null,
        length: 1,
      }) as unknown as Storage;

    const validSel1 = { image_id: "img1", rating: 5, flag: "keep", comment: "great" };
    // Malformed array payload
    const fromArray = loadReviewDraft(
      "tok",
      "cid",
      gallery,
      makeStorage(JSON.stringify({ clientName: "A", baseVersion: 1, selections: [validSel1, validSel1] })),
    );
    expect(fromArray.selections.img1.rating).toBe(4);
    expect(fromArray.selections.img2.rating).toBe(3);

    // Malformed duplicate/mismatched key payload missing img2
    const fromDuplicateKey = loadReviewDraft(
      "tok",
      "cid",
      gallery,
      makeStorage(
        JSON.stringify({
          clientName: "A",
          baseVersion: 1,
          selections: { img1: validSel1, bad_key: validSel1 },
        }),
      ),
    );
    expect(fromDuplicateKey.selections.img2).toBeDefined();
    expect(fromDuplicateKey.selections.img2.flag).toBe("none");
  });

  it("aligns CommercialParamMap type with backend pixcake_param_map.json shape", () => {
    const sample: CommercialParamMap = {
      schema: "portrait-craft.commercial-param-map",
      version: 1,
      description: "open map",
      rules: [
        {
          id: "saturation",
          software: ["pixcake", "generic"],
          aliases: ["饱和度", "Saturation"],
          target_domain: "adjustments.color",
          target_field: "saturation",
          target_label: "饱和度",
          scope: "scene.tone_color",
          source_range: [-100, 100],
          target_range: [-0.85, 0.85],
          gamma: 1,
          child_safe_sensitive: false,
        },
      ],
    };
    expect(sample.version).toBe(1);
    expect(sample.rules[0].source_range).toEqual([-100, 100]);
  });
});

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { buildBatchPayload, buildDeliveryPlan } from "../services/delivery";
import { planSharedImage } from "../services/collaborationSync";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  reconcileManualEdit,
} from "../services/presetStack";
import {
  createNeutralRecipe,
  defaultRelightSettings,
  defaultWatermarkSettings,
  fromPreset,
  normalizeRecipe,
} from "../services/recipes";
import { makeRecipe } from "../services/testFixtures";
import type { PresetV2, WorkbenchRecipe } from "../types/api";
import type { CollaborationUser, SharedImage } from "../types/collaboration";
import { DeliveryArtFrameCard } from "./DeliveryArtFrameCard";
import { DeliveryWatermarkNamingCard } from "./DeliveryWatermarkNamingCard";
import { DarkroomAiEnhancePanels } from "./workbench/DarkroomAiEnhancePanels";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { PortraitRetouchSections } from "./workbench/PortraitRetouchSections";

function makeBaseRecipe(): WorkbenchRecipe {
  return createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
}

function makeModifierPreset(partial: Partial<PresetV2>): PresetV2 {
  return {
    ...structuredClone(FALLBACK_PRESETS_V2[0]),
    id: "mod-test",
    name: "Test Modifier",
    kind: "modifier",
    category: "scene",
    scopes: ["scene.tone_color"],
    tags: [],
    child_safe: false,
    default_strength: 1,
    payload: {
      strengths: {},
      adjustments: {},
    },
    ...partial,
  };
}

describe("Strict Audit Round 19 regressions", () => {
  it("strips Windows Copy-as-path quotes from watermark logo_path across UI, normalizeRecipe, and delivery builders", () => {
    const base = makeBaseRecipe();
    const quotedLogo = '"D:\\Brand\\studio-logo.png"';
    const withQuotedLogo: WorkbenchRecipe = {
      ...base,
      watermark: {
        ...defaultWatermarkSettings(),
        enabled: true,
        kind: "logo",
        logo_path: quotedLogo,
      },
    };

    const normalized = normalizeRecipe(withQuotedLogo);
    expect(normalized.watermark?.logo_path).toBe("D:\\Brand\\studio-logo.png");

    const plan = buildDeliveryPlan(
      [{ path: "/photos/a.jpg", filename: "a.jpg", is_raw: false }],
      {},
      {},
      withQuotedLogo,
      "all",
    );
    expect(plan.items[0]?.recipe.watermark?.logo_path).toBe("D:\\Brand\\studio-logo.png");

    const batch = buildBatchPayload({
      importScope: "folder",
      inputDir: "/photos",
      images: [{ path: "/photos/a.jpg" }],
      outputDir: "/exports",
      recipe: withQuotedLogo,
      computeMode: "local",
      recursive: false,
    });
    expect(batch.watermark?.logo_path).toBe("D:\\Brand\\studio-logo.png");

    const html = renderToStaticMarkup(
      <DeliveryWatermarkNamingCard
        recipe={withQuotedLogo}
        previewItems={[{ path: "/photos/a.jpg", presetName: "natural", rating: 0 }]}
        onRecipe={vi.fn()}
      />,
    );
    expect(html).toContain(">studio-logo.png<");
    expect(html).not.toContain(">studio-logo.png&quot;<");
  });

  it("treats empty quoted outputDir as empty in DeliveryArtFrameCard export button guard", () => {
    const base = makeBaseRecipe();
    const htmlEmptyQuotes = renderToStaticMarkup(
      <DeliveryArtFrameCard
        recipe={base}
        currentPhotoPath="/photos/a.jpg"
        outputDir='""'
        onRecipe={vi.fn()}
      />,
    );
    const btnStart = htmlEmptyQuotes.lastIndexOf("<button", htmlEmptyQuotes.indexOf("一键直出单张"));
    const btnChunk = htmlEmptyQuotes.slice(btnStart, htmlEmptyQuotes.indexOf("一键直出单张") + 20);
    expect(btnChunk).toContain("disabled");

    const htmlValidQuotes = renderToStaticMarkup(
      <DeliveryArtFrameCard
        recipe={base}
        currentPhotoPath="/photos/a.jpg"
        outputDir='"D:\\Studio\\Exports"'
        onRecipe={vi.fn()}
      />,
    );
    const validBtnStart = htmlValidQuotes.lastIndexOf("<button", htmlValidQuotes.indexOf("一键直出单张"));
    const validBtnChunk = htmlValidQuotes.slice(validBtnStart, htmlValidQuotes.indexOf("一键直出单张") + 20);
    expect(validBtnChunk).not.toContain("disabled");
  });

  it("enforces preset.scopes on modifier HSL/relight patches and clamps modifier HSL hue to [-45, 45]", () => {
    const base = makeBaseRecipe();
    base.adjustments.color.hsl = {
      orange: { hue: 5, saturation: 0.1, lightness: 0.05, saturation_limit: 1 },
    };
    base.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "custom",
      strength: 60,
      key_light: { enabled: true, x: 0.25, y: 0.3, z: 0.7, intensity: 0.9, cone_angle: 55, falloff: 1.5, warmth: 0, tint: 0 },
      rim_light: { enabled: true, x: 0.8, y: 0.2, z: 0.5, intensity: 0.4, cone_angle: 45, falloff: 1.8, warmth: 0, tint: 0 },
    };

    // Out-of-scope HSL and relight patches must not touch recipe.color.hsl or custom 3D lights
    const outOfScopeMod = makeModifierPreset({
      scopes: ["scene.tone_color"],
      payload: {
        strengths: {},
        adjustments: {
          color: {
            exposure: 0.3,
            hsl: {
              orange: { hue: -20, saturation: 0.5, lightness: 0, saturation_limit: 1 },
            },
          } as WorkbenchRecipe["adjustments"]["color"],
          relight: {
            ...defaultRelightSettings(),
            preset: "none",
          },
        },
      },
    });
    const resOut = applyPresetV2ToRecipe(base, createEmptyPresetStack(), outOfScopeMod);
    expect(resOut.recipe.adjustments.color.exposure).toBeCloseTo(0.3, 4);
    expect(resOut.recipe.adjustments.color.hsl?.orange?.hue).toBe(5);
    expect(resOut.recipe.adjustments.relight?.preset).toBe("custom");
    expect(resOut.recipe.adjustments.relight?.key_light?.x).toBeCloseTo(0.25, 4);

    // In-scope HSL modifier must clamp hue to [-45, 45]
    const inScopeHslMod = makeModifierPreset({
      scopes: ["scene.hsl_grading"],
      default_strength: 1.5,
      payload: {
        strengths: {},
        adjustments: {
          color: {
            hsl: {
              red: { hue: 40, saturation: 0.2, lightness: 0, saturation_limit: 1 },
            },
          } as WorkbenchRecipe["adjustments"]["color"],
        },
      },
    });
    const resHsl = applyPresetV2ToRecipe(base, createEmptyPresetStack(), inScopeHslMod);
    expect(resHsl.recipe.adjustments.color.hsl?.red?.hue).toBeLessThanOrEqual(45);
  });

  it("propagates seeded activation flags for sparse modifiers and prevents key_light/rim_light on relight preset='none'", () => {
    const base = makeBaseRecipe();
    const sparseMod = makeModifierPreset({
      scopes: ["portrait.wrinkle_detail", "scene.detail_effects", "scene.lighting_backdrop"],
      payload: {
        strengths: {},
        adjustments: {
          facial_details: {
            catchlight: { strength: 0.65 },
          } as unknown as WorkbenchRecipe["adjustments"]["facial_details"],
          restore: {
            face_restore_strength: 75,
          } as unknown as WorkbenchRecipe["adjustments"]["restore"],
          relight: {
            strength: 65,
            key_light: { enabled: true, x: 0.3, y: 0.25, z: 0.8, intensity: 0.85, cone_angle: 55, falloff: 1.5, warmth: 0, tint: 0 },
          } as unknown as WorkbenchRecipe["adjustments"]["relight"],
        },
      },
    });

    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), sparseMod).recipe;
    expect(applied.adjustments.facial_details.catchlight.enabled).toBe(true);
    expect(applied.adjustments.facial_details.catchlight.strength).toBeCloseTo(0.65, 3);
    expect(applied.adjustments.restore?.face_restore_enabled).toBe(true);
    expect(applied.adjustments.restore?.face_restore_strength).toBeCloseTo(75, 2);
    expect(applied.adjustments.relight?.preset).toBe("custom");
    expect(applied.adjustments.relight?.key_light?.x).toBeCloseTo(0.3, 3);

    // normalizeRecipe must never attach key_light/rim_light when preset === "none"
    const noneRelight = normalizeRecipe({
      ...base,
      adjustments: {
        ...base.adjustments,
        relight: {
          ...defaultRelightSettings(),
          preset: "none",
          key_light: { enabled: true, x: 0.3, y: 0.3, z: 0.7, intensity: 0.8, cone_angle: 55, falloff: 1.5, warmth: 0, tint: 0 },
        },
      },
    });
    expect(noneRelight.adjustments.relight?.key_light).toBeUndefined();
    expect(noneRelight.adjustments.relight?.rim_light).toBeUndefined();

    // DarkroomAiEnhancePanels must not render dual-light controls when preset === "none"
    const brokenNoneRecipe = structuredClone(base);
    brokenNoneRecipe.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "none",
      key_light: { enabled: true, x: 0.3, y: 0.3, z: 0.7, intensity: 0.8, cone_angle: 55, falloff: 1.5, warmth: 0, tint: 0 },
    };
    const htmlNone = renderToStaticMarkup(
      <DarkroomAiEnhancePanels
        recipe={brokenNoneRecipe}
        presetDefaults={base}
        acceleration={null}
        onChange={vi.fn()}
      />,
    );
    expect(htmlNone).not.toContain("画布拖灯");
  });

  it("ignores contact_lens_shade in child_safe slot reconciliation and reshape toggles in child_safe dirty/mod checks", () => {
    const childPreset = FALLBACK_PRESETS.find((p) => p.child_safe) ?? FALLBACK_PRESETS[0];
    const childDefaults = createNeutralRecipe(fromPreset(childPreset));
    childDefaults.preset = "child_safe";

    const stack = {
      portrait: {
        presetId: "child-custom",
        name: "护童定制",
        kind: "portrait" as const,
        scopes: ["portrait.skin", "portrait.makeup", "portrait.face_reshape"] as PresetV2["scopes"],
        strength: 1,
        enabled: true,
        childSafe: true,
        baseline: {
          strengths: structuredClone(childDefaults.strength_overrides),
          adjustments: structuredClone(childDefaults.adjustments),
        },
        manualDelta: {},
        modified: false,
      },
      scene: null,
    };

    const nextWithLens = structuredClone(childDefaults);
    nextWithLens.strength_overrides.contact_lens_shade = "amber_brown";
    const reconciled = reconcileManualEdit(childDefaults, nextWithLens, stack);
    expect(reconciled.portrait?.modified).toBe(false);
    expect(reconciled.portrait?.manualDelta).toEqual({});

    // Dirty map & PortraitRetouchSections must ignore allow_*_reshape / allow_liquify under child_safe
    const withStaleToggles = structuredClone(childDefaults);
    withStaleToggles.strength_overrides.allow_face_reshape = true;
    withStaleToggles.strength_overrides.allow_body_reshape = true;
    withStaleToggles.strength_overrides.allow_liquify = true;

    expect(computeCategoryDirtyMap(withStaleToggles, childDefaults, {}).portrait).toBe(false);

    const htmlChild = renderToStaticMarkup(
      <PortraitRetouchSections
        activeCategory="portrait"
        recipe={withStaleToggles}
        presetDefaults={childDefaults}
        onSelectPreset={vi.fn()}
        geometryAvailable={false}
        bodyToneAvailable={true}
        selectedFace={null}
        onSelectFace={vi.fn()}
        faceRegions={[]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        previewReady={true}
        onChange={vi.fn()}
      />,
    );
    expect(htmlChild).not.toContain("subtab-mod-dot");
  });

  it("treats clean unedited local paths (!local) as clean in planSharedImage without bogus local_changes conflict", () => {
    const actor: CollaborationUser = {
      user_id: "a".repeat(32),
      username: "editor",
      display_name: "修图师",
      is_admin: false,
    };
    const rev1: SharedImage = {
      image_id: "b".repeat(32),
      filename: "portrait.jpg",
      source_sha256: "a".repeat(64),
      source_size_bytes: 1234,
      original_available: false,
      recipe: makeRecipe(0.5),
      rating: 4,
      flag: "keep",
      comment: "好图",
      revision: 1,
      updated_by: actor,
      updated_at: "2026-12-21T10:00:00Z",
    };

    // Previously matched to /dir1/a.jpg, then re-matched to clean /dir2/a.jpg (local === undefined)
    const plan = planSharedImage(
      { server: rev1, base: rev1, localPath: undefined },
      rev1,
      "/dir2/a.jpg",
      undefined,
    );
    expect(plan.apply).toBe(true);
    expect(plan.state.pending).toBeUndefined();
    expect(plan.state.base?.revision).toBe(1);
    expect(plan.state.localPath).toBe("/dir2/a.jpg");
  });
});

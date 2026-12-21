import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CenterViewport } from "./CenterViewport";
import { LocalBrushControls } from "./LocalBrushControls";
import { DarkroomAiEnhancePanels } from "./workbench/DarkroomAiEnhancePanels";
import { DarkroomTonePanel } from "./workbench/DarkroomTonePanel";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { PortraitRetouchSections } from "./workbench/PortraitRetouchSections";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { isFaceOverrideEffective, isRelightDual3DMode } from "../services/parameterRegistry";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  detectChangedScopes,
  enforceChildSafeOnRecipe,
} from "../services/presetStack";
import {
  createNeutralRecipe,
  defaultBackdropSettings,
  defaultRelightSettings,
  defaultRestoreSettings,
  fromPreset,
  setFaceStrength,
} from "../services/recipes";
import type { EditPreview, PresetV2, VirtualLightSource } from "../types/api";

function makePresetV2(
  overrides: Partial<PresetV2> & Pick<PresetV2, "id" | "kind" | "name" | "scopes" | "payload">,
): PresetV2 {
  const now = "2026-12-21T00:00:00Z";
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

function makeLight(overrides: Partial<VirtualLightSource> = {}): VirtualLightSource {
  return {
    enabled: true,
    x: 0.25,
    y: 0.3,
    z: 0.7,
    intensity: 85,
    cone_angle: 55,
    falloff: 40,
    softness: 55,
    warmth: 8,
    tint: 0,
    ...overrides,
  };
}

describe("Strict Audit Round 18 regressions", () => {
  it("disables WebGL live GPU delta during staged AI previews so the staged proposal is never visually inverted", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const stagedProposal = structuredClone(base);
    stagedProposal.adjustments.color.exposure = 0.85;
    stagedProposal.adjustments.color.temperature = 18;

    const preview = {
      source_path: "/photos/p1.jpg",
      source_size: [1200, 1600],
      framed_size: [1200, 1600],
      preview_size: [900, 1200],
      before_image: "data:image/jpeg;base64,AAA",
      after_image: "data:image/jpeg;base64,BBB",
      face_regions: [],
    } as unknown as EditPreview;

    const htmlStaged = renderToStaticMarkup(
      <CenterViewport
        sourcePath="/photos/p1.jpg"
        fitPreview={preview}
        editPreview={preview}
        renderedFraming={base.adjustments.framing}
        previewReady={false}
        previewCurrent={true}
        stagedPreviewActive={true}
        previewBusy={false}
        previewError={null}
        livePreview={true}
        onLivePreview={vi.fn()}
        onPreview={vi.fn()}
        zoomMode="fit"
        onZoomMode={vi.fn()}
        holdingBefore={false}
        onHoldingBefore={vi.fn()}
        panKeyActive={false}
        onRequestRoi={vi.fn()}
        onDropFiles={vi.fn()}
        recipe={base}
        renderedRecipe={stagedProposal}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: false,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
        }}
        showClothingMask={false}
        onLocalStroke={vi.fn()}
        repairEditor={{
          tool: null,
          brush: { mode: "paint", size: 0.04, feather: 0.6, flow: 1 },
          cloneSource: null,
          showMask: false,
        }}
        onRepairStroke={vi.fn()}
        onPickCloneSource={vi.fn()}
        selectedFace={null}
        onSelectFace={vi.fn()}
      />,
    );
    expect(htmlStaged).not.toContain("GPU 60fps 实时预览");
  });

  it("gates backdrop cleanup_strength and edge_extend on replace_mode === 'none' in dirty check and UI", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const solidDefault = structuredClone(base);
    solidDefault.adjustments.backdrop = {
      ...defaultBackdropSettings(),
      replace_mode: "solid",
      cleanup_strength: 0,
      edge_extend: 0,
    };
    const solidEdited = structuredClone(solidDefault);
    solidEdited.adjustments.backdrop!.cleanup_strength = 0.85;
    solidEdited.adjustments.backdrop!.edge_extend = 0.65;
    expect(computeCategoryDirtyMap(solidEdited, solidDefault, {}).color).toBe(false);

    const htmlSolid = renderToStaticMarkup(
      <DarkroomTonePanel
        recipe={solidDefault}
        presetDefaults={base}
        scope="background"
        previewReady={true}
        wbEyedropperActive={false}
        acceleration={null}
        onChange={vi.fn()}
        updateColor={vi.fn()}
        updateFraming={vi.fn()}
      />,
    );
    const cleanupStart = htmlSolid.indexOf("背景祛瑕疵匀净");
    const edgeStart = htmlSolid.indexOf("背景穿帮自动延展");
    const modeStart = htmlSolid.indexOf("背景替换模式");
    expect(cleanupStart).toBeGreaterThan(-1);
    expect(edgeStart).toBeGreaterThan(cleanupStart);
    expect(modeStart).toBeGreaterThan(edgeStart);
    expect(htmlSolid.slice(cleanupStart, edgeStart)).toContain("disabled");
    expect(htmlSolid.slice(edgeStart, modeStart)).toContain("disabled");
  });

  it("gates relight shadow_contrast on dual-3D relight mode in dirty check and UI", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const classicDefault = structuredClone(base);
    classicDefault.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "studio_left",
      strength: 50,
      shadow_contrast: 35,
    };
    expect(isRelightDual3DMode(classicDefault.adjustments.relight)).toBe(false);

    const classicEdited = structuredClone(classicDefault);
    classicEdited.adjustments.relight!.shadow_contrast = 90;
    expect(computeCategoryDirtyMap(classicEdited, classicDefault, {}).color).toBe(false);

    const dualDefault = structuredClone(base);
    dualDefault.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "softbox_key",
      strength: 50,
      shadow_contrast: 35,
    };
    expect(isRelightDual3DMode(dualDefault.adjustments.relight)).toBe(true);
    const dualEdited = structuredClone(dualDefault);
    dualEdited.adjustments.relight!.shadow_contrast = 90;
    expect(computeCategoryDirtyMap(dualEdited, dualDefault, {}).color).toBe(true);

    const htmlClassic = renderToStaticMarkup(
      <DarkroomAiEnhancePanels
        recipe={classicDefault}
        presetDefaults={base}
        acceleration={null}
        onChange={vi.fn()}
      />,
    );
    const shadowContrastBlock = htmlClassic.slice(
      htmlClassic.indexOf("深度微阴影反差"),
      htmlClassic.indexOf("选择编辑的 3D 虚拟光源"),
    );
    expect(shadowContrastBlock).toContain("disabled");
  });

  it("enforces all backend child_safe zeroed fields, capped fields, and outer_flyaway_removal across presetStack, dirty map, face overrides, and UI", () => {
    const baseChild = createNeutralRecipe(fromPreset(FALLBACK_PRESETS.find((p) => p.name === "child_safe")!));
    baseChild.preset = "child_safe";

    const polluted = structuredClone(baseChild);
    polluted.strength_overrides.mole_removal = 0.7;
    polluted.strength_overrides.gummy_smile_reduce = 0.6;
    polluted.strength_overrides.hair_part_fill = 0.5;
    polluted.strength_overrides.aegyo_sal = 0.8;
    polluted.strength_overrides.eyebrow_fill = 0.6;
    polluted.strength_overrides.contact_lens_tint = 0.75;
    polluted.strength_overrides.contact_lens_shade = "amber_brown";
    polluted.strength_overrides.dewy_skin_highlight = 0.5;
    polluted.strength_overrides.skin_tone_unify = 0.9;
    polluted.strength_overrides.teeth_neatness = 0.9;
    polluted.strength_overrides.neck_wrinkle_removal = 0.9;
    polluted.strength_overrides.hair_shine = 0.9;
    polluted.strength_overrides.lip_wrinkle_smooth = 0.9;
    polluted.strength_overrides.iris_clarity = 0.9;
    polluted.adjustments.facial_details.outer_flyaway_removal = { enabled: true, strength: 0.9 };

    // Dirty map & scope detection ignore locked child_safe fields
    const lockedOnly = structuredClone(baseChild);
    lockedOnly.strength_overrides.mole_removal = 0.5;
    lockedOnly.strength_overrides.contact_lens_tint = 0.6;
    lockedOnly.strength_overrides.contact_lens_shade = "amber_brown";
    lockedOnly.strength_overrides.aegyo_sal = 0.4;
    expect(detectChangedScopes(lockedOnly)).toEqual([]);
    const dirtyLocked = computeCategoryDirtyMap(lockedOnly, baseChild, {});
    expect(dirtyLocked.portrait).toBe(false);
    expect(dirtyLocked.makeup).toBe(false);

    // Face overrides for locked child_safe fields are ineffective
    const faceLocked = setFaceStrength(baseChild, 0, "contact_lens_tint", 0.5);
    expect(isFaceOverrideEffective(faceLocked, faceLocked.face_edits[0], "contact_lens_tint")).toBe(false);

    // enforceChildSafeOnRecipe zeroes all locked fields and clamps all caps
    const enforced = enforceChildSafeOnRecipe(polluted, true);
    expect(enforced.strength_overrides.mole_removal).toBe(0);
    expect(enforced.strength_overrides.gummy_smile_reduce).toBe(0);
    expect(enforced.strength_overrides.hair_part_fill).toBe(0);
    expect(enforced.strength_overrides.aegyo_sal).toBe(0);
    expect(enforced.strength_overrides.eyebrow_fill).toBe(0);
    expect(enforced.strength_overrides.contact_lens_tint).toBe(0);
    expect(enforced.strength_overrides.dewy_skin_highlight).toBe(0);
    expect(enforced.strength_overrides.skin_tone_unify).toBeCloseTo(0.35, 4);
    expect(enforced.strength_overrides.teeth_neatness).toBeCloseTo(0.35, 4);
    expect(enforced.strength_overrides.neck_wrinkle_removal).toBeCloseTo(0.25, 4);
    expect(enforced.strength_overrides.hair_shine).toBeCloseTo(0.2, 4);
    expect(enforced.strength_overrides.lip_wrinkle_smooth).toBeCloseTo(0.25, 4);
    expect(enforced.strength_overrides.iris_clarity).toBeCloseTo(0.25, 4);
    expect(enforced.adjustments.facial_details.outer_flyaway_removal.strength).toBeCloseTo(0.45, 4);

    // PortraitRetouchSections shows child-safe caps on outer_flyaway_removal & iris_clarity and locks contact_lens_tint
    const htmlChild = renderToStaticMarkup(
      <PortraitRetouchSections
        activeCategory="all"
        recipe={enforced}
        presetDefaults={baseChild}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady={true}
        faceRegions={[]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={false}
        onSelectFace={vi.fn()}
      />,
    );
    expect(htmlChild).toContain("护童 ≤45");
    expect(htmlChild).toContain("护童 ≤25");
    expect(htmlChild).toContain("护童锁定");
  });

  it("preserves unpatched sibling fields when applying sparse kind === 'modifier' presets", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    base.adjustments.restore = {
      ...defaultRestoreSettings(),
      mode: "denoise",
      strength: 40,
      detail_preserve: 70,
      face_restore_enabled: true,
      face_restore_fidelity: 0.85,
      face_restore_strength: 30,
    };
    base.adjustments.facial_details.catchlight = { enabled: true, strength: 0.4 };
    base.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "softbox_key",
      strength: 60,
    };
    base.adjustments.color.hsl = {
      red: { hue: 15, saturation: 0.1, lightness: 0.2, saturation_limit: 1 },
    };

    const patchedKey = makeLight();
    const modifier = makePresetV2({
      id: "modifier:sparse-r18",
      kind: "modifier",
      name: "Sparse Patch",
      scopes: [
        "scene.detail_effects",
        "portrait.wrinkle_detail",
        "scene.lighting_backdrop",
        "scene.hsl_grading",
      ],
      payload: {
        strengths: {},
        adjustments: {
          restore: { face_restore_strength: 80 } as unknown as PresetV2["payload"]["adjustments"] extends infer A
            ? A extends { restore?: infer R } ? R : never
            : never,
          facial_details: {
            catchlight: { strength: 0.8 },
          } as unknown as NonNullable<PresetV2["payload"]["adjustments"]>["facial_details"],
          relight: {
            key_light: patchedKey,
          } as unknown as NonNullable<PresetV2["payload"]["adjustments"]>["relight"],
          color: {
            hsl: {
              red: { saturation: 0.35 },
            },
          } as unknown as NonNullable<PresetV2["payload"]["adjustments"]>["color"],
        },
      },
    });

    const applied = applyPresetV2ToRecipe(base, createEmptyPresetStack(), modifier);
    // 1. restore sibling fields preserved & face_restore_strength updated to 80
    expect(applied.recipe.adjustments.restore?.face_restore_enabled).toBe(true);
    expect(applied.recipe.adjustments.restore?.detail_preserve).toBe(70);
    expect(applied.recipe.adjustments.restore?.face_restore_strength).toBe(80);
    // 2. facial_details.catchlight enabled preserved & strength updated to 0.8
    expect(applied.recipe.adjustments.facial_details.catchlight).toEqual({ enabled: true, strength: 0.8 });
    // 3. relight.preset & strength preserved & key_light applied
    expect(applied.recipe.adjustments.relight?.preset).toBe("softbox_key");
    expect(applied.recipe.adjustments.relight?.strength).toBe(60);
    expect(applied.recipe.adjustments.relight?.key_light?.intensity).toBe(85);
    // 4. color.hsl.red sibling channels preserved & saturation updated to 0.35
    expect(applied.recipe.adjustments.color.hsl?.red).toEqual({
      hue: 15,
      saturation: 0.35,
      lightness: 0.2,
      saturation_limit: 1,
    });
  });

  it("renders compact shortLabel inside 4-column semantic mask buttons while preserving full aria-label", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const html = renderToStaticMarkup(
      <LocalBrushControls
        settings={base.adjustments}
        state={{
          layerId: null,
          toolActive: false,
          showMask: false,
          brush: { mode: "paint", size: 0.06, feather: 0.5, flow: 1 },
        }}
        previewReady={true}
        onState={vi.fn()}
        onChange={vi.fn()}
      />,
    );
    expect(html).toContain(">面肤<");
    expect(html).toContain(">体肤<");
    expect(html).toContain(">眼眸<");
    expect(html).toContain('aria-label="新增虹膜与眼白AI语义蒙版"');
  });
});

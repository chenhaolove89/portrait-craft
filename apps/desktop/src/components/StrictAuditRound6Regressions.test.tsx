import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CenterViewport } from "./CenterViewport";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { localImageContent, planSharedImage } from "../services/collaborationSync";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { createLocalLayer } from "../services/local";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  setPresetSlotStrength,
} from "../services/presetStack";
import {
  defaultColorGrading,
  defaultRelightSettings,
  fromPreset,
  normalizeRecipe,
} from "../services/recipes";
import type { EditPreview, PresetV2, WorkbenchRecipe } from "../types/api";
import type { CollaborationUser, SharedImage } from "../types/collaboration";

const SAMPLE_PREVIEW: EditPreview = {
  before: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  after: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==",
  histogram: new Array(64).fill(0),
  faces: 1,
  face_regions: [{ face_index: 0, x: 0.3, y: 0.2, width: 0.25, height: 0.3 }],
  bodies: 1,
  body_face_indices: [0],
  source_size: [1600, 1200],
  framed_size: [1600, 1200],
  clothing_coverage: null,
  clothing_mask: null,
  local_mask: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  local_mask_layer_id: "grad-1",
};

function makeViewportProps(recipe: WorkbenchRecipe) {
  return {
    sourcePath: "D:/shoot/IMG_0001.JPG",
    editPreview: SAMPLE_PREVIEW,
    fitPreview: SAMPLE_PREVIEW,
    renderedFraming: recipe.adjustments.framing,
    previewBusy: true,
    previewCurrent: false,
    previewReady: false,
    stagedPreviewActive: false,
    livePreview: true,
    onLivePreview: vi.fn(),
    onPreview: vi.fn(),
    zoomMode: "fit" as const,
    onZoomMode: vi.fn(),
    holdingBefore: false,
    onHoldingBefore: vi.fn(),
    panKeyActive: false,
    onRequestRoi: vi.fn(),
    onDropFiles: vi.fn(),
    recipe,
    renderedRecipe: recipe,
    localEditorState: {
      layerId: null as string | null,
      toolActive: false,
      showMask: true,
      brushRefine: false,
      colorRangePicker: false,
      brush: { mode: "paint" as const, size: 0.08, feather: 0.5, flow: 0.7 },
    },
    showClothingMask: false,
    onLocalStroke: vi.fn(),
    repairEditor: {
      tool: null,
      brush: { mode: "paint" as const, size: 0.02, feather: 0.4, flow: 1 },
      cloneSource: null,
      showMask: true,
    },
    onRepairStroke: vi.fn(),
    onPickCloneSource: vi.fn(),
    selectedFace: null,
    onSelectFace: vi.fn(),
    onQuickToolAction: vi.fn(),
  };
}

describe("Strict Audit Round 6 regression tests", () => {
  it("keeps RelightGizmoOverlay mounted while previewReady is transiently false during drag, and hides it during stagedPreviewActive", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    recipe.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "studio_left",
      strength: 60,
    };

    const draggingHtml = renderToStaticMarkup(
      <CenterViewport
        {...makeViewportProps(recipe)}
        relightGizmoVisible={true}
        onUpdateRelight={vi.fn()}
      />,
    );
    expect(draggingHtml).toContain("relight-gizmo-overlay");

    const stagedHtml = renderToStaticMarkup(
      <CenterViewport
        {...makeViewportProps(recipe)}
        stagedPreviewActive={true}
        relightGizmoVisible={true}
        onUpdateRelight={vi.fn()}
      />,
    );
    expect(stagedHtml).not.toContain("relight-gizmo-overlay");
  });

  it("switches from stale backend local_mask image to live LocalGradientOverlay mask while gradient handle moves ahead of renderedRecipe", () => {
    const rendered = fromPreset(FALLBACK_PRESETS[0]);
    const baseLayer = {
      ...createLocalLayer("grad-1", 0, "linear_gradient"),
      linear_gradient: { start: [0.5, 0.2] as [number, number], end: [0.5, 0.8] as [number, number] },
    };
    rendered.adjustments.local_adjustments = [baseLayer];

    const matchingProps = makeViewportProps(rendered);
    matchingProps.previewBusy = false;
    matchingProps.previewCurrent = true;
    matchingProps.previewReady = true;
    matchingProps.localEditorState = {
      ...matchingProps.localEditorState,
      layerId: "grad-1",
      toolActive: true,
      showMask: true,
    };
    const freshHtml = renderToStaticMarkup(
      <CenterViewport
        {...matchingProps}
        renderedRecipe={rendered}
        onLocalUpdateLayer={vi.fn()}
      />,
    );
    expect(freshHtml).toContain('alt="复合局部蒙版预览"');

    const dragged = structuredClone(rendered);
    dragged.adjustments.local_adjustments[0].linear_gradient = {
      start: [0.25, 0.15],
      end: [0.75, 0.85],
    };
    const draggedHtml = renderToStaticMarkup(
      <CenterViewport
        {...matchingProps}
        recipe={dragged}
        renderedRecipe={rendered}
        previewBusy={true}
        previewCurrent={false}
        previewReady={false}
        onLocalUpdateLayer={vi.fn()}
      />,
    );
    expect(draggedHtml).not.toContain('alt="复合局部蒙版预览"');
    expect(draggedHtml).toContain("local-gradient-overlay");
    expect(draggedHtml).toContain("linearGradient");
  });

  it("normalizes malformed color_match objects without throwing and preserves valid color_match settings", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);

    for (const bad of [
      { reference_path: 12345 },
      { reference_path: "" },
      { reference_path: "\\\\server\\share\\ref.jpg" },
      "not-an-object",
      ["array"],
    ]) {
      const candidate = structuredClone(base) as unknown as Record<string, unknown>;
      candidate.color_match = bad;
      expect(normalizeRecipe(candidate as unknown as WorkbenchRecipe).color_match).toBeNull();
    }

    const valid = structuredClone(base) as unknown as Record<string, unknown>;
    valid.color_match = {
      reference_path: "  D:/ref/look.jpg  ",
      strength: 1.8,
      histogram_match: true,
      protect_skin: false,
      region_match: true,
      method: "neural_lut",
    };
    expect(normalizeRecipe(valid as unknown as WorkbenchRecipe).color_match).toEqual({
      reference_path: "D:/ref/look.jpg",
      strength: 1,
      histogram_match: true,
      protect_skin: false,
      region_match: true,
      method: "neural_lut",
    });
  });

  it("compares color wheel hue modulo 360 so hue 360 and 0 do not falsely mark color dirty", () => {
    const presetBase = fromPreset(FALLBACK_PRESETS[0]);
    presetBase.adjustments.color_grading = {
      ...defaultColorGrading(),
      shadows: { hue: 0, saturation: 20, luminance: 0 },
    };
    const equivalent = structuredClone(presetBase);
    equivalent.adjustments.color_grading = {
      ...defaultColorGrading(),
      shadows: { hue: 360, saturation: 20, luminance: 0 },
    };
    expect(computeCategoryDirtyMap(equivalent, presetBase, {}).color).toBe(false);

    const changed = structuredClone(presetBase);
    changed.adjustments.color_grading = {
      ...defaultColorGrading(),
      shadows: { hue: 15, saturation: 20, luminance: 0 },
    };
    expect(computeCategoryDirtyMap(changed, presetBase, {}).color).toBe(true);
  });

  it("clamps per-face face_edits under child-safe V2 presets and propagates childSafe on modifier presets", () => {
    const adultPortrait: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "adult-portrait",
      name: "成人棚拍人像",
      kind: "portrait",
      category: "人像精修",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "tester" },
      origin: { source: "native" },
      child_safe: false,
      scopes: ["portrait.skin"],
      default_strength: 1.0,
      payload: {
        strengths: { skin_smoothing: 0.7, skin_whitening: 0.5 },
        adjustments: {},
      },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };

    const childModifier: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "child-mod",
      name: "幼童专项柔护",
      kind: "modifier",
      category: "专项微调",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "tester" },
      origin: { source: "native" },
      child_safe: true,
      scopes: ["portrait.skin"],
      default_strength: 1.0,
      payload: {
        strengths: { skin_smoothing: 0.3 },
        adjustments: {},
      },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };

    const startRecipe = fromPreset(FALLBACK_PRESETS[0]);
    startRecipe.face_edits = [
      {
        face_index: 0,
        overrides: {
          skin_smoothing: 0.9,
          fine_wrinkle_removal: 0.8,
          smile_line_sculpt: 0.75,
          skin_whitening: 0.65,
          smooth_face_contour: 0.5,
        },
      },
    ];

    const step1 = applyPresetV2ToRecipe(startRecipe, createEmptyPresetStack(), adultPortrait);
    expect(step1.stack.portrait?.childSafe).toBe(false);

    const step2 = applyPresetV2ToRecipe(step1.recipe, step1.stack, childModifier);
    expect(step2.recipe.preset).toBe("child_safe");
    expect(step2.stack.portrait?.childSafe).toBe(true);
    expect(step2.recipe.face_edits[0].overrides).toEqual({
      skin_smoothing: 0.35,
      fine_wrinkle_removal: 0.45,
      smile_line_sculpt: 0.45,
      skin_whitening: 0.25,
      smooth_face_contour: 0,
    });

    // Adjusting portrait slot strength afterward must keep child_safe active.
    const step3 = setPresetSlotStrength(step2.recipe, step2.stack, "portrait", 1.2);
    expect(step3.recipe.preset).toBe("child_safe");
    expect(step3.recipe.strength_overrides.skin_smoothing).toBeLessThanOrEqual(0.35);
    expect(step3.recipe.face_edits[0].overrides.skin_smoothing).toBeLessThanOrEqual(0.35);
  });

  it("does not falsely flag unsaved local edits at the synced base revision as a collaboration conflict", () => {
    const actor: CollaborationUser = {
      user_id: "a".repeat(32),
      username: "editor",
      display_name: "修图师甲",
      is_admin: false,
    };
    const baseRecipe = fromPreset(FALLBACK_PRESETS[0]);
    const synced: SharedImage = {
      image_id: "b".repeat(32),
      filename: "portrait.jpg",
      source_sha256: "a".repeat(64),
      source_size_bytes: 2048,
      original_available: true,
      recipe: baseRecipe,
      rating: 0,
      flag: "none",
      comment: "",
      revision: 3,
      updated_by: actor,
      updated_at: "2026-12-18T12:00:00Z",
    };
    const path = "D:\\Photos\\portrait.jpg";
    const editedRecipe = structuredClone(baseRecipe);
    editedRecipe.adjustments.color.exposure = 0.65;
    const localDirty = localImageContent(editedRecipe, {}, path);

    // Same server revision (3 === base revision 3): normal unsaved local edits must NOT create a conflict.
    const rematch = planSharedImage(
      { base: synced, server: synced, localPath: path },
      synced,
      path,
      localDirty,
    );
    expect(rematch.apply).toBe(false);
    expect(rematch.state.pending).toBeUndefined();
    expect(rematch.state.base?.revision).toBe(3);

    // Newer server revision (4 > base revision 3) with local edits MUST still flag a conflict.
    const remoteNewer: SharedImage = {
      ...synced,
      revision: 4,
      recipe: { ...baseRecipe, adjustments: { ...baseRecipe.adjustments, color: { ...baseRecipe.adjustments.color, exposure: -0.4 } } },
    };
    const conflict = planSharedImage(rematch.state, remoteNewer, path, localDirty);
    expect(conflict.apply).toBe(false);
    expect(conflict.state.pending?.reason).toBe("local_changes");
  });
});

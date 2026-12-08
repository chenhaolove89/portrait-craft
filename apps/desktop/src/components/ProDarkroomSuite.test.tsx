import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CenterViewport } from "./CenterViewport";
import { ColorGradingWheels, pointerToWheelHueSat, wheelDotPosition } from "./ColorGradingWheels";
import { EditWorkbench } from "./EditWorkbench";
import { LocalBrushControls } from "./LocalBrushControls";
import type { LocalEditorState } from "./LocalBrushControls";
import { analyzeClippingPixels, srgbToLab } from "../services/colorMath";
import { normalizeFraming, toFramedPoint, toSourcePoint } from "../services/framing";
import { createLocalLayer, normalizeLocalLayers, resolveBrushCanvasActive } from "../services/local";
import {
  defaultCameraCalibration,
  defaultColorGrading,
  defaultDefringe,
  isNetworkOrDevicePath,
  normalizeRecipe,
} from "../services/recipes";
import { resolveEditorKeyDown } from "../services/shortcuts";
import { makeRecipe } from "../services/testFixtures";
import {
  createVirtualCopy,
  deleteVirtualCopy,
  ensurePhotoVirtualCopies,
  renameVirtualCopy,
  switchVirtualCopy,
} from "../services/virtualCopies";
import type { EditPreview } from "../types/api";

const SAMPLE_PREVIEW: EditPreview = {
  before: "data:image/jpeg;base64,AAA",
  after: "data:image/jpeg;base64,BBB",
  histogram: Array.from({ length: 64 }, () => 12),
  faces: 1,
  face_regions: [{ face_index: 0, x: 0.3, y: 0.2, width: 0.35, height: 0.42 }],
  bodies: 1,
  body_face_indices: [0],
  source_size: [1440, 960],
  framed_size: [1440, 960],
  clothing_coverage: null,
  clothing_mask: null,
  local_mask: "data:image/png;base64,CCC",
  local_mask_layer_id: "grad-1",
};

describe("Pro Manual Darkroom Suite (P1) — Wheels, Calibration, Lens, Composite Masks, HUD & Virtual Copies", () => {
  it("maps pointer drag positions to accurate wheel hue/saturation and renders dark glass 3-way wheels", () => {
    const rect = { left: 0, top: 0, width: 100, height: 100 };
    // Top center (50, 4) -> 0 deg, saturation 100
    expect(pointerToWheelHueSat(50, 4, rect)).toEqual({ hue: 0, saturation: 100 });
    // Right center (96, 50) -> 90 deg, saturation 100
    expect(pointerToWheelHueSat(96, 50, rect)).toEqual({ hue: 90, saturation: 100 });
    // Bottom center (50, 96) -> 180 deg, saturation 100
    expect(pointerToWheelHueSat(50, 96, rect)).toEqual({ hue: 180, saturation: 100 });
    // Exact center -> saturation 0
    expect(pointerToWheelHueSat(50, 50, rect)).toEqual({ hue: 0, saturation: 0 });

    const pos = wheelDotPosition(90, 50, 40);
    expect(pos.x).toBeCloseTo(20, 4);
    expect(pos.y).toBeCloseTo(0, 4);

    const grading = defaultColorGrading();
    grading.shadows = { hue: 215, saturation: 42, luminance: -8 };
    grading.highlights = { hue: 42, saturation: 30, luminance: 6 };
    const html = renderToStaticMarkup(
      <ColorGradingWheels value={grading} onChange={vi.fn()} />,
    );
    expect(html).toContain("颜色分级三色轮");
    expect(html).toContain("阴影色轮");
    expect(html).toContain("混合 (Blending)");
    expect(html).toContain("平衡 (Balance)");
  });

  it("accurately converts sRGB to D65 CIE Lab and flags highlight/shadow clipping pixels", () => {
    expect(srgbToLab(0, 0, 0)).toEqual({ l: 0, a: 0, b: 0 });
    const white = srgbToLab(255, 255, 255);
    expect(white.l).toBeCloseTo(100, 0);
    expect(Math.abs(white.a)).toBeLessThan(0.2);
    expect(Math.abs(white.b)).toBeLessThan(0.2);

    // Warm portrait skin tone
    const skin = srgbToLab(218, 176, 154);
    expect(skin.l).toBeGreaterThan(72);
    expect(skin.l).toBeLessThan(77);
    expect(skin.a).toBeGreaterThan(10);
    expect(skin.b).toBeGreaterThan(13);

    const src = new Uint8ClampedArray([
      254, 240, 230, 255, // clipped highlight
      1, 10, 12, 255, // crushed shadow
      128, 128, 128, 255, // neutral midtone
    ]);
    const out = new Uint8ClampedArray(src.length);
    const stats = analyzeClippingPixels(src, out);
    expect(stats).toEqual({ highlightPixels: 1, shadowPixels: 1, totalPixels: 3 });
    expect(out[0]).toBeGreaterThan(200);
    expect(out[3]).toBeGreaterThan(0);
    expect(out[6]).toBeGreaterThan(200);
    expect(out[7]).toBeGreaterThan(0);
    expect(out[11]).toBe(0);
  });

  it("maps the J shortcut to toggle highlight/shadow clipping warning and preserves distortion coordinate round-trip", () => {
    const action = resolveEditorKeyDown(
      { key: "j", code: "KeyJ", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false },
      { isEditingText: false, isRangeSlider: false, isInteractiveControl: false, hasModalOpen: false, mode: "edit" },
    );
    expect(action).toEqual({ type: "toggle_clipping_warning" });

    const framing = normalizeFraming({ lens_distortion: 60, straighten_angle: 3 });
    expect(framing.lens_distortion).toBe(60);
    const srcPt = toSourcePoint([0.35, 0.65], [1440, 960], framing);
    const roundTrip = toFramedPoint(srcPt, [1440, 960], framing);
    expect(roundTrip[0]).toBeCloseTo(0.35, 2);
    expect(roundTrip[1]).toBeCloseTo(0.65, 2);
  });

  it("supports composite subject/background/gradient masks with brush refine and range masks", () => {
    const recipe = makeRecipe();
    const gradLayer = createLocalLayer("grad-1", 0, "linear_gradient");
    gradLayer.range_mask = {
      mode: "color",
      min_luma: 0,
      max_luma: 100,
      target_rgb: [0.22, 0.62, 0.25],
      tolerance: 32,
      smoothness: 25,
    };
    const subjectLayer = createLocalLayer("subj-1", 1, "subject");
    const bgLayer = createLocalLayer("bg-1", 2, "background");
    const normalized = normalizeLocalLayers([gradLayer, subjectLayer, bgLayer]);
    expect(normalized.map((l) => l.mask_type)).toEqual(["linear_gradient", "subject", "background"]);
    expect(normalized[0].range_mask?.mode).toBe("color");

    // Non-brush layer can engage brush canvas when brushRefineMode is enabled
    expect(
      resolveBrushCanvasActive({
        panKeyActive: false,
        isPanning: false,
        repairActive: false,
        canRepair: false,
        localActive: true,
        localLayerVisible: true,
        localStrokeCount: 0,
        localMaskType: "linear_gradient",
        brushRefineMode: false,
      }),
    ).toBe(false);
    expect(
      resolveBrushCanvasActive({
        panKeyActive: false,
        isPanning: false,
        repairActive: false,
        canRepair: false,
        localActive: true,
        localLayerVisible: true,
        localStrokeCount: 0,
        localMaskType: "linear_gradient",
        brushRefineMode: true,
      }),
    ).toBe(true);

    const state: LocalEditorState = {
      layerId: gradLayer.id,
      toolActive: true,
      showMask: true,
      brush: { mode: "erase", size: 0.08, feather: 0.5, flow: 0.7 },
      brushRefine: true,
      colorRangePicker: false,
    };
    const html = renderToStaticMarkup(
      <LocalBrushControls
        settings={{ ...recipe.adjustments, local_adjustments: normalized }}
        state={state}
        onState={vi.fn()}
        onChange={vi.fn()}
        previewReady
      />,
    );
    expect(html).toContain("新增主体局部蒙版");
    expect(html).toContain("新增背景局部蒙版");
    expect(html).toContain("笔刷扣除");
    expect(html).toContain("画布吸管取色");
    expect(html).toContain("颜色范围");
  });

  it("manages A/B virtual copies cleanly, normalizes legacy recipes, and renders Reference View & HUD controls", () => {
    const baseRecipe = makeRecipe();
    const legacy = structuredClone(baseRecipe) as unknown as Record<string, unknown>;
    delete (legacy.adjustments as Record<string, unknown>).color_grading;
    delete (legacy.adjustments as Record<string, unknown>).camera_calibration;
    delete (legacy.adjustments as Record<string, unknown>).defringe;
    const restored = normalizeRecipe(legacy as unknown as typeof baseRecipe);
    expect(restored.adjustments.color_grading).toEqual(defaultColorGrading());
    expect(restored.adjustments.camera_calibration).toEqual(defaultCameraCalibration());
    expect(restored.adjustments.defringe).toEqual(defaultDefringe());

    // Reference View UNC / device path security guard
    expect(isNetworkOrDevicePath("\\\\attacker\\share\\ref.jpg")).toBe(true);
    expect(isNetworkOrDevicePath("//attacker/share/ref.jpg")).toBe(true);
    expect(isNetworkOrDevicePath("\\\\.\\PhysicalDrive0")).toBe(true);
    expect(isNetworkOrDevicePath("D:/photos/ref.jpg")).toBe(false);

    // Virtual copies lifecycle (lightweight recipe snapshots without duplicating source files)
    const photo = "D:/photos/IMG_0001.jpg";
    const initial = ensurePhotoVirtualCopies({}, photo, restored);
    expect(initial.copies).toHaveLength(1);
    expect(initial.copies[0].name).toBe("原方案");

    const { store: s1, created } = createVirtualCopy({}, photo, restored, "副本 A · 日系通透");
    expect(s1[photo].copies).toHaveLength(2);
    expect(s1[photo].activeId).toBe(created.id);

    const modifiedA = {
      ...restored,
      adjustments: {
        ...restored.adjustments,
        color: { ...restored.adjustments.color, exposure: 0.75 },
      },
    };
    const toMaster = switchVirtualCopy(s1, photo, modifiedA, "master");
    expect(toMaster.recipe?.adjustments.color.exposure).toBe(0);
    const backToA = switchVirtualCopy(toMaster.store, photo, toMaster.recipe!, created.id);
    expect(backToA.recipe?.adjustments.color.exposure).toBe(0.75);

    const renamed = renameVirtualCopy(backToA.store, photo, created.id, "副本 A · 胶片青橙");
    expect(renamed[photo].copies.find((c) => c.id === created.id)?.name).toBe("副本 A · 胶片青橙");

    const deleted = deleteVirtualCopy(renamed, photo, created.id);
    expect(deleted.store[photo].copies).toHaveLength(1);
    expect(deleted.nextRecipe?.adjustments.color.exposure).toBe(0);

    // Render CenterViewport with clippingWarning enabled + reference button
    const viewportHtml = renderToStaticMarkup(
      <CenterViewport
        sourcePath={photo}
        editPreview={SAMPLE_PREVIEW}
        fitPreview={SAMPLE_PREVIEW}
        renderedFraming={restored.adjustments.framing}
        previewBusy={false}
        previewCurrent
        previewReady
        livePreview
        onLivePreview={vi.fn()}
        onPreview={vi.fn()}
        zoomMode="fit"
        onZoomMode={vi.fn()}
        holdingBefore={false}
        onHoldingBefore={vi.fn()}
        panKeyActive={false}
        onRequestRoi={vi.fn()}
        onDropFiles={vi.fn()}
        recipe={restored}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: true,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
        }}
        showClothingMask={false}
        onLocalStroke={vi.fn()}
        repairEditor={{
          tool: null,
          brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
          cloneSource: null,
          showMask: true,
          healEngine: "auto",
        }}
        onRepairStroke={vi.fn()}
        onPickCloneSource={vi.fn()}
        selectedFace={null}
        onSelectFace={vi.fn()}
        clippingWarning
        onToggleClippingWarning={vi.fn()}
        referencePath="D:/photos/ref.jpg"
        onChangeReferencePath={vi.fn()}
      />,
    );
    expect(viewportHtml).toContain("高光阴影剪裁警示");
    expect(viewportHtml).toContain("参考");
    expect(viewportHtml).toContain("过曝");
    expect(viewportHtml).toContain("死黑");

    // Render EditWorkbench with Virtual Copies bar, Calibration & Lens panels
    const workbenchHtml = renderToStaticMarkup(
      <EditWorkbench
        recipe={restored}
        presetDefaults={restored}
        presets={[]}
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
        bodyToneAvailable={false}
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
        previewReady
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
        virtualCopies={renamed[photo].copies}
        activeVirtualCopyId={created.id}
        onCreateVirtualCopy={vi.fn()}
        onSelectVirtualCopy={vi.fn()}
        onRenameVirtualCopy={vi.fn()}
        onDeleteVirtualCopy={vi.fn()}
      />,
    );
    expect(workbenchHtml).toContain("虚拟副本 (A/B)");
    expect(workbenchHtml).toContain("副本 A · 胶片青橙");
    expect(workbenchHtml).toContain("颜色分级三色轮");
    expect(workbenchHtml).toContain("相机三原色校准");
    expect(workbenchHtml).toContain("镜头光学与去紫边");
  });
});

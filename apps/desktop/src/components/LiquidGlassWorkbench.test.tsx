import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CenterViewport } from "./CenterViewport";
import { CropFloatingBar, CropStraightenOverlay } from "./CropStraightenOverlay";
import { EditWorkbench } from "./EditWorkbench";
import { LocalBrushControls } from "./LocalBrushControls";
import { ManualLiquifyControls } from "./ManualLiquifyControls";
import { RecipeSyncDialog } from "./RecipeSyncDialog";
import { ShortcutsDialog } from "./ShortcutsDialog";
import { ToneCurveEditor, evaluatePchipCurve } from "./ToneCurveEditor";
import { WorkbenchHeader } from "./WorkbenchPanels";
import { fromPreset } from "../services/recipes";
import type { EditPreview, PresetConfig } from "../types/api";

const SAMPLE_PRESET: PresetConfig = {
  name: "commercial_portrait",
  display_name: "Commercial Glamour",
  description: "Flagship commercial finish",
  strengths: {
    skin_smoothing: 0.36,
    blemish_removal: 0.6,
    under_eye_cleanup: 0.38,
    dodge_burn: 0.38,
    warmth_shift: 0.06,
    highlight_recovery: 0.26,
    shadow_lift: 0.26,
    preserve_texture: 0.95,
    neutral_gray: 0.56,
    skin_whitening: 0.74,
    skin_tone_unify: 0.84,
    body_skin_tone: 0.88,
    body_skin_smoothing: 0.34,
    body_skin_evenness: 0.48,
    underarm_cleanup: 0.52,
    clothing_dewrinkle: 0.38,
    shine_removal: 0.54,
    eye_bag_removal: 0.76,
    nasolabial_fold: 0.74,
    fine_wrinkle_removal: 0.9,
    smile_line_sculpt: 0.84,
    eye_white: 0,
    teeth_whitening: 0,
    lip_color: 0.16,
    eyebrow_detail: 0,
    eye_size: 0,
    nose_width: 0,
    mouth_width: 0,
    jaw_slim: 0.46,
    head_scale: 0,
    shoulder_width: 0,
    waist_slim: 0,
    arm_slim: 0,
    hip_width: 0,
    leg_slim: 0,
    leg_length: 0,
    allow_body_reshape: false,
    allow_liquify: false,
    allow_face_reshape: true,
  },
  look: "natural",
  child_safe: false,
  export_format: "jpg",
  export_bit_depth: 8,
  tiff_compression: "none",
  export_quality: 95,
  create_psd: true,
  create_proof: true,
  recommended_compute: "local",
};

describe("Liquid Glass UI architecture and controls", () => {
  it("renders a single floating glass topbar with material selector and no duplicate edit export CTA", () => {
    const html = renderToStaticMarkup(
      <WorkbenchHeader
        mode="edit"
        onMode={vi.fn()}
        assistantOpen={false}
        onToggleAssistant={vi.fn()}
        pendingJobs={0}
        offline={false}
        health={null}
        healthError={null}
        onRefreshHealth={vi.fn()}
        currentFileLabel="DSC07403.jpg"
        resolutionLabel="4896×3672"
        colorSpaceLabel="sRGB 16-bit"
        facesCount={2}
        roiStatusLabel="1:1 原生高清"
        roiStatusTone="hd"
        canUndo
        canRedo={false}
        onUndo={vi.fn()}
        onRedo={vi.fn()}
        syncCount={3}
        onOpenSync={vi.fn()}
        onOpenShortcuts={vi.fn()}
        onOpenFiles={vi.fn()}
        onOpenFolder={vi.fn()}
        onNotice={vi.fn()}
        glassMaterial="liquid"
        effectiveGlassMaterial="liquid"
        reducedTransparency={false}
        onChangeGlassMaterial={vi.fn()}
      />,
    );

    expect(html).toContain("pc-glass-l2");
    expect(html).toContain("DSC07403.jpg");
    expect(html).toContain("4896×3672");
    expect(html).toContain("液态毛玻璃");
    expect(html).not.toContain("导出成片");
  });

  it("renders floating canvas pill without legacy viewer-toolbar and uses camera corner face markers", () => {
    const recipe = fromPreset(SAMPLE_PRESET);
    const preview: EditPreview = {
      before: "data:image/jpeg;base64,AA==",
      after: "data:image/jpeg;base64,BB==",
      histogram: [10, 20, 30],
      faces: 1,
      face_regions: [{ face_index: 0, x: 0.3, y: 0.25, width: 0.2, height: 0.28 }],
      bodies: 1,
      body_face_indices: [0],
      source_size: [4896, 3672],
      framed_size: [1440, 1080],
      clothing_coverage: null,
      clothing_mask: null,
    };

    const html = renderToStaticMarkup(
      <CenterViewport
        sourcePath="D:\\Shoot\\DSC07403.jpg"
        editPreview={preview}
        fitPreview={preview}
        renderedFraming={recipe.adjustments.framing}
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
        recipe={recipe}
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
        }}
        onRepairStroke={vi.fn()}
        onPickCloneSource={vi.fn()}
        selectedFace={0}
        onSelectFace={vi.fn()}
        onQuickToolAction={vi.fn()}
      />,
    );

    expect(html).not.toContain("viewer-toolbar");
    expect(html).toContain("floating-canvas-pill pc-glass-l2");
    expect(html).toContain("抓手平移");
    expect(html).toContain("face-corner tl");
    expect(html).toContain("face-corner br");
  });

  it("renders EditWorkbench without numbered questionnaire headings, colorful slider badges, or preset watermarks", () => {
    const recipe = fromPreset(SAMPLE_PRESET);
    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={recipe}
        presetDefaults={recipe}
        presets={[SAMPLE_PRESET]}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        onReset={vi.fn()}
        historyEntries={[]}
        historyIndex={0}
        onHistorySelect={vi.fn()}
        presetLibraryControls={<div />}
        colorMatchControls={<div />}
        faceRegions={[{ face_index: 0, x: 0.3, y: 0.25, width: 0.2, height: 0.28 }]}
        faceDiagnostics={[
          {
            face_index: 0,
            box: { face_index: 0, x: 0.3, y: 0.25, width: 0.2, height: 0.28 },
            l_med: 67.6,
            ita_deg: 55.9,
            skin_tone_tier: "light",
            effective_whitening_gain: 1,
            whitening_hint: "清透提亮 · 护妆匀净",
          },
        ]}
        bodyFaceIndices={[0]}
        bodyToneAvailable
        selectedFace={null}
        geometryAvailable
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
          },
          onState: vi.fn(),
          onClear: vi.fn(),
        }}
        previewReady
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={2}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
      />,
    );

    expect(html).not.toContain("1. 一键预设");
    expect(html).not.toContain("2. 人脸快捷");
    expect(html).not.toContain("3. 皮肤与");
    expect(html).not.toContain("range-badge");
    expect(html).not.toContain("preset-tier-tag");
    expect(html).toContain("pc-optical-range");
    expect(html).toContain("pc-slider-zero-tick");
    expect(html).toContain("atelier-icon-rail");
    expect(html).toContain("精修功能分类栏");
    expect(html).toContain("人像美化");
    expect(html).toContain("精致妆容");
    expect(html).toContain("色彩调色");
    expect(html).toContain("构图与证件照");
    expect(html).toContain("商业旗舰");
    expect(html).toContain("导出成片");
    // Opens directly into Presets tab (not Portrait) with explicit Back (返回) and Reset (重置) actions
    expect(html).toContain('<h2 class="inspector-title">风格预设</h2>');
    expect(html).toContain('<div class="inspector-category-pane workbench-preset">');
    expect(html).toContain('aria-label="返回上一步"');
    expect(html).toContain(">返回</span>");
    expect(html).toContain('aria-label="重置全部参数"');
    expect(html).toContain(">重置</span>");
  });

  it("applies Liquid Glass modal class to sync and shortcuts dialogs", () => {
    const syncHtml = renderToStaticMarkup(
      <RecipeSyncDialog
        sourceName="test.jpg"
        targetCount={2}
        onClose={vi.fn()}
        onSync={vi.fn()}
      />,
    );
    const shortcutsHtml = renderToStaticMarkup(<ShortcutsDialog onClose={vi.fn()} />);

    expect(syncHtml).toContain("recipe-sync-dialog pc-glass-dialog");
    expect(shortcutsHtml).toContain("shortcuts-dialog pc-glass-dialog");
  });

  it("renders P0 manual tooling controls cleanly inside Liquid Glass tokens", () => {
    const recipe = fromPreset(SAMPLE_PRESET);
    const wbHtml = renderToStaticMarkup(
      <EditWorkbench
        recipe={recipe}
        presetDefaults={recipe}
        presets={[SAMPLE_PRESET]}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        onReset={vi.fn()}
        historyEntries={[]}
        historyIndex={0}
        onHistorySelect={vi.fn()}
        presetLibraryControls={<div />}
        colorMatchControls={<div />}
        faceRegions={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={false}
        selectedFace={null}
        geometryAvailable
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
          state: { tool: null, brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 }, cloneSource: null, showMask: true },
          onState: vi.fn(),
          onClear: vi.fn(),
        }}
        previewReady
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={1}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
        wbEyedropperActive={false}
        onToggleWbEyedropper={vi.fn()}
        cropMode={false}
        onToggleCropMode={vi.fn()}
        liquifyState={{ active: false, mode: "push", radius: 0.06, strength: 0.45, showFreezeMask: true }}
        onLiquifyState={vi.fn()}
      />,
    );

    expect(wbHtml).toContain("白平衡吸管");
    expect(wbHtml).toContain("去雾与暗角");
    expect(wbHtml).toContain("暗角强度");
    expect(wbHtml).toContain("RGB");
    expect(wbHtml).toContain("色阶与 RGB 四通道曲线");

    const liquifyHtml = renderToStaticMarkup(
      <ManualLiquifyControls
        settings={recipe.adjustments}
        state={{ active: true, mode: "push", radius: 0.06, strength: 0.45, showFreezeMask: true }}
        previewReady
        onState={vi.fn()}
        onUndoLiquify={vi.fn()}
        onUndoFreeze={vi.fn()}
        onClearLiquify={vi.fn()}
        onClearFreeze={vi.fn()}
      />,
    );
    expect(liquifyHtml).toContain("冻结保护");
    expect(liquifyHtml).toContain("重建");

    const viewportHtml = renderToStaticMarkup(
      <CenterViewport
        sourcePath="D:/photo.jpg"
        editPreview={{
          before: "data:image/jpeg;base64,AA==",
          after: "data:image/jpeg;base64,AA==",
          histogram: [],
          faces: 0,
          face_regions: [],
          bodies: 0,
          body_face_indices: [],
          source_size: [1000, 800],
          clothing_coverage: null,
          clothing_mask: null,
        }}
        fitPreview={null}
        renderedFraming={recipe.adjustments.framing}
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
        recipe={recipe}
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
        }}
        onRepairStroke={vi.fn()}
        onPickCloneSource={vi.fn()}
        selectedFace={null}
        onSelectFace={vi.fn()}
        onQuickToolAction={vi.fn()}
      />,
    );
    expect(viewportHtml).toContain("裁切拉直");
    expect(viewportHtml).toContain("手工液化");
    expect(viewportHtml).toContain("白平衡吸管");

    const curvePts = evaluatePchipCurve([0, 0.25, 0.75, 0.85, 1], 16);
    expect(curvePts).toHaveLength(17);
    expect(curvePts[0][1]).toBeCloseTo(0, 5);
    expect(curvePts[16][1]).toBeCloseTo(1, 5);

    const curveHtml = renderToStaticMarkup(
      <ToneCurveEditor color={recipe.adjustments.color} defaultColor={recipe.adjustments.color} onChange={vi.fn()} />,
    );
    expect(curveHtml).toContain("tone-curve-editor");

    const cropOverlayHtml = renderToStaticMarkup(
      <CropStraightenOverlay sourceSize={[1200, 900]} draftFraming={recipe.adjustments.framing} onDraftChange={vi.fn()} />,
    );
    const cropBarHtml = renderToStaticMarkup(
      <CropFloatingBar
        sourceSize={[1200, 900]}
        draftFraming={recipe.adjustments.framing}
        onDraftChange={vi.fn()}
        onConfirm={vi.fn()}
        onCancel={vi.fn()}
        onReset={vi.fn()}
      />,
    );
    expect(cropOverlayHtml).toContain("crop-thirds-grid");
    expect(cropBarHtml).toContain("crop-floating-bar pc-glass-l2");
    expect(cropBarHtml).toContain("水平透视");

    const localHtml = renderToStaticMarkup(
      <LocalBrushControls
        settings={recipe.adjustments}
        state={{ layerId: null, toolActive: false, showMask: true, brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 } }}
        onState={vi.fn()}
        onChange={vi.fn()}
        previewReady
      />,
    );
    expect(localHtml).toContain("新增线性渐变图层");
    expect(localHtml).toContain("新增径向渐变图层");
  });
});

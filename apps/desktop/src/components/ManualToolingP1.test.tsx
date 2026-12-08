import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CenterViewport } from "./CenterViewport";
import { DeliveryWatermarkNamingCard } from "./DeliveryWatermarkNamingCard";
import { EditWorkbench } from "./EditWorkbench";
import { ManualDodgeBurnControls } from "./ManualDodgeBurnControls";
import { ManualRepairControls } from "./ManualRepairControls";
import { buildDeliveryPlan } from "../services/delivery";
import { hasManualEdits, maskForTool, withoutManualEdits } from "../services/manualRepair";
import { fromPreset, normalizeRecipe, setFaceStrength } from "../services/recipes";
import { syncRecipeFields } from "../services/recipeSync";
import { makeRecipe } from "../services/testFixtures";
import type { EditPreview, PresetConfig } from "../types/api";

const ADULT_STUDIO_PRESET: PresetConfig = {
  name: "studio_portrait",
  display_name: "Studio Portrait",
  description: "Adult studio preset",
  strengths: {
    ...makeRecipe().strength_overrides,
    allow_face_reshape: true,
    allow_body_reshape: false,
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
};

describe("P1 Manual Tooling & Delivery UI", () => {
  it("normalizes legacy recipes safely and strips P1 manual strokes via withoutManualEdits", () => {
    const base = fromPreset(ADULT_STUDIO_PRESET);
    const legacy = structuredClone(base) as unknown as Record<string, unknown>;
    delete legacy.watermark;
    delete legacy.filename_template;
    delete (legacy.adjustments as Record<string, unknown>).dodge_burn_strokes;
    delete ((legacy.adjustments as Record<string, unknown>).mask_corrections as Record<string, unknown>).protect;

    const normalized = normalizeRecipe(legacy as unknown as typeof base);
    expect(normalized.watermark?.enabled).toBe(false);
    expect(normalized.filename_template?.enabled).toBe(false);
    expect(normalized.adjustments.mask_corrections.protect).toEqual([]);
    expect(normalized.adjustments.dodge_burn_strokes).toEqual([]);
    expect(normalized.strength_overrides.cheekbone_slim).toBe(0);
    expect(normalized.strength_overrides.lipstick_shade).toBe("bean_paste");
    expect(maskForTool("protect")).toBe("protect");

    normalized.adjustments.mask_corrections.protect.push({
      mode: "paint",
      size: 0.05,
      feather: 0.4,
      flow: 1,
      points: [[0.4, 0.5]],
    });
    normalized.adjustments.dodge_burn_strokes = [
      { mode: "dodge", radius: 0.04, feather: 0.65, flow: 0.35, range: "midtones", points: [[0.5, 0.5]] },
    ];
    expect(hasManualEdits(normalized.adjustments)).toBe(true);
    expect(hasManualEdits(withoutManualEdits(normalized.adjustments))).toBe(false);
  });

  it("supports per-face overrides and recipeSync for 6 advanced face sliders & 4 makeup controls", () => {
    const source = fromPreset(ADULT_STUDIO_PRESET);
    source.strength_overrides.cheekbone_slim = 0.42;
    source.strength_overrides.smile_lift = 0.35;
    source.strength_overrides.lipstick = 0.6;
    source.strength_overrides.lipstick_shade = "crimson";
    source.strength_overrides.blush = 0.4;
    source.strength_overrides.blush_shade = "rose";
    source.strength_overrides.eyeshadow = 0.3;
    source.strength_overrides.contour = 0.45;

    const withFace = setFaceStrength(source, 0, "lipstick_shade", "brick_red");
    expect(withFace.face_edits[0]?.overrides.lipstick_shade).toBe("brick_red");

    const target = fromPreset(ADULT_STUDIO_PRESET);
    const synced = syncRecipeFields(target, source, ["reshape", "wrinklesAndDetails"]);
    expect(synced.strength_overrides.cheekbone_slim).toBe(0.42);
    expect(synced.strength_overrides.smile_lift).toBe(0.35);
    expect(synced.strength_overrides.lipstick).toBe(0.6);
    expect(synced.strength_overrides.lipstick_shade).toBe("crimson");
    expect(synced.strength_overrides.contour).toBe(0.45);
  });

  it("renders protect brush, manual Dodge & Burn controls, and canvas toolbar entries", () => {
    const recipe = fromPreset(ADULT_STUDIO_PRESET);
    recipe.adjustments.mask_corrections.protect = [
      { mode: "paint", size: 0.04, feather: 0.4, flow: 1, points: [[0.3, 0.4]] },
    ];
    recipe.adjustments.dodge_burn_strokes = [
      { mode: "dodge", radius: 0.04, feather: 0.65, flow: 0.35, range: "midtones", points: [[0.5, 0.4]] },
      { mode: "burn", radius: 0.04, feather: 0.65, flow: 0.35, range: "shadows", points: [[0.6, 0.6]] },
    ];

    const repairHtml = renderToStaticMarkup(
      <ManualRepairControls
        state={{ tool: "protect", brush: { mode: "paint", size: 0.04, feather: 0.4, flow: 1 }, cloneSource: null, showMask: true }}
        onState={vi.fn()}
        onUndo={vi.fn()}
        onClear={vi.fn()}
        settings={recipe.adjustments}
        previewReady={true}
        faceCount={1}
      />,
    );
    expect(repairHtml).toContain("护痣保护");
    expect(repairHtml).toContain("AI 误修");
    expect(repairHtml).toContain("单笔撤销");

    const dbHtml = renderToStaticMarkup(
      <ManualDodgeBurnControls
        settings={recipe.adjustments}
        state={{ active: true, mode: "dodge", range: "midtones", radius: 0.04, feather: 0.65, flow: 0.35, showOverlay: true }}
        previewReady={true}
        onState={vi.fn()}
        onUndo={vi.fn()}
        onClear={vi.fn()}
      />,
    );
    expect(dbHtml).toContain("减淡 1 · 加深 1");
    expect(dbHtml).toContain("减淡提亮 (Dodge)");
    expect(dbHtml).toContain("加深修容 (Burn)");
    expect(dbHtml).toContain("中间调");

    const viewportHtml = renderToStaticMarkup(
      <CenterViewport
        sourcePath="D:/photos/portrait.jpg"
        editPreview={SAMPLE_PREVIEW}
        fitPreview={SAMPLE_PREVIEW}
        renderedFraming={recipe.adjustments.framing}
        previewBusy={false}
        previewCurrent={true}
        previewReady={true}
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
        recipe={recipe}
        localEditorState={{ layerId: null, toolActive: false, showMask: true, brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 } }}
        showClothingMask={false}
        onLocalStroke={vi.fn()}
        repairEditor={{ tool: null, brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 }, cloneSource: null, showMask: true }}
        onRepairStroke={vi.fn()}
        onPickCloneSource={vi.fn()}
        selectedFace={null}
        onSelectFace={vi.fn()}
        onQuickToolAction={vi.fn()}
        dodgeBurnState={{ active: true, mode: "dodge", range: "midtones", radius: 0.04, feather: 0.65, flow: 0.35, showOverlay: true }}
        onDodgeBurnStroke={vi.fn()}
      />,
    );
    expect(viewportHtml).toContain("画布中性灰加深减淡交互层");
    expect(viewportHtml).toContain("中性灰加深减淡");
    expect(viewportHtml).toContain("护痣保护画笔");
  });

  it("renders all 6 new face reshape sliders and 4 makeup sliders with shade chips", () => {
    const recipe = fromPreset(ADULT_STUDIO_PRESET);
    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={recipe}
        presetDefaults={recipe}
        presets={[ADULT_STUDIO_PRESET]}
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
        geometryAvailable={true}
        onSelectFace={vi.fn()}
        localEditorState={{ layerId: null, toolActive: false, showMask: true, brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 } }}
        onLocalEditorState={vi.fn()}
        onLocalSettings={vi.fn()}
        manualRepair={{
          state: { tool: null, brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 }, cloneSource: null, showMask: true },
          onState: vi.fn(),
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
      />,
    );

    for (const label of ["流畅轮廓", "瘦颧骨", "下巴长短", "整体小脸", "微笑唇角", "发际线高低", "眼距微调"]) {
      expect(html).toContain(label);
    }
    for (const label of ["手调彩妆与立体修容", "唇色增强", "温柔豆沙", "复古正红", "腮红提气色", "蜜桃元气", "眼影加深立体", "立体修容 / 鼻影高光"]) {
      expect(html).toContain(label);
    }
  });

  it("renders watermark preview, naming token chips, and first 3 output filenames in DeliveryWatermarkNamingCard", () => {
    const recipe = fromPreset(ADULT_STUDIO_PRESET);
    recipe.watermark = {
      enabled: true,
      kind: "text",
      text: "© Studio Alpha",
      logo_path: null,
      font_scale: 0.04,
      color: "#D6B88D",
      opacity: 0.65,
      position: "bottom_right",
      margin_ratio: 0.04,
      rotation: 0,
    };
    recipe.filename_template = {
      enabled: true,
      pattern: "{date}_{preset}_{rating}_{seq:03}_{orig}",
      seq_start: 1,
      date_str: "20261208",
    };

    const html = renderToStaticMarkup(
      <DeliveryWatermarkNamingCard
        recipe={recipe}
        onRecipe={vi.fn()}
        previewItems={[
          { path: "D:/photos/IMG_101.ARW", presetName: "studio_portrait", rating: 5 },
          { path: "D:/photos/IMG_102.ARW", presetName: "studio_portrait", rating: 4 },
          { path: "D:/photos/IMG_103.ARW", presetName: "studio_portrait", rating: 5 },
        ]}
      />,
    );
    expect(html).toContain("水印设置");
    expect(html).toContain("© Studio Alpha");
    expect(html).toContain("批量文件命名模板");
    expect(html).toContain("20261208_studio_portrait_5star_001_IMG_101.jpg");
    expect(html).toContain("20261208_studio_portrait_4star_002_IMG_102.jpg");
    expect(html).toContain("20261208_studio_portrait_5star_003_IMG_103.jpg");

    const plan = buildDeliveryPlan(
      [{ filename: "IMG_101.ARW", path: "D:/photos/IMG_101.ARW", is_raw: true }],
      {},
      {},
      recipe,
      "all",
    );
    expect(plan.items[0]?.recipe.watermark?.enabled).toBe(true);
    expect(plan.items[0]?.recipe.filename_template?.enabled).toBe(true);
  });

  it("supports v5 smooth_face_contour backward compatibility, adult sync, and child-safe zeroing", () => {
    const base = fromPreset(ADULT_STUDIO_PRESET);
    const legacy = structuredClone(base) as unknown as Record<string, unknown>;
    delete (legacy.strength_overrides as Record<string, unknown>).smooth_face_contour;
    const normalized = normalizeRecipe(legacy as unknown as typeof base);
    expect(normalized.strength_overrides.smooth_face_contour).toBe(0);

    const source = fromPreset(ADULT_STUDIO_PRESET);
    source.strength_overrides.smooth_face_contour = 0.56;
    const adultTarget = fromPreset(ADULT_STUDIO_PRESET);
    const syncedAdult = syncRecipeFields(adultTarget, source, ["reshape"]);
    expect(syncedAdult.strength_overrides.smooth_face_contour).toBe(0.56);

    const childTarget = makeRecipe();
    childTarget.preset = "child_safe";
    const syncedChild = syncRecipeFields(childTarget, source, ["reshape"]);
    expect(syncedChild.strength_overrides.smooth_face_contour).toBe(0);
    expect(syncedChild.strength_overrides.allow_face_reshape).toBe(false);
  });
});

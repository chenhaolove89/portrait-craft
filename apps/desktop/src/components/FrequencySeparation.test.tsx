import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CenterViewport } from "./CenterViewport";
import {
  DEFAULT_FREQ_SEP_STATE,
  FrequencySeparationCanvas,
  isHighFreqTool,
} from "./FrequencySeparationCanvas";
import { FrequencySeparationControls } from "./FrequencySeparationControls";
import { previewEdits } from "../services/client";
import { hasManualEdits, withoutManualEdits } from "../services/manualRepair";
import { defaultFrequencySeparation, normalizeRecipe } from "../services/recipes";
import { resolveEditorKeyDown } from "../services/shortcuts";
import { makeRecipe } from "../services/testFixtures";
import type { EditPreview } from "../types/api";

const SAMPLE_PREVIEW: EditPreview = {
  before: "data:image/jpeg;base64,AAA",
  after: "data:image/jpeg;base64,BBB",
  histogram: Array.from({ length: 64 }, () => 16),
  faces: 1,
  face_regions: [{ face_index: 0, x: 0.3, y: 0.2, width: 0.35, height: 0.42 }],
  bodies: 1,
  body_face_indices: [0],
  source_size: [1440, 960],
  framed_size: [1440, 960],
  clothing_coverage: null,
  clothing_mask: null,
};

describe("P2 Manual Frequency Separation UI & Services", () => {
  it("normalizes legacy recipes, drops invalid high_clone strokes without source, and strips strokes cleanly", () => {
    const base = makeRecipe();
    const legacy = structuredClone(base) as unknown as Record<string, unknown>;
    delete (legacy.adjustments as Record<string, unknown>).frequency_separation;

    const normalized = normalizeRecipe(legacy as unknown as typeof base);
    expect(normalized.adjustments.frequency_separation).toEqual(defaultFrequencySeparation());
    expect(hasManualEdits(normalized.adjustments)).toBe(false);

    // Inject valid low/high strokes plus an invalid high_clone missing source
    const rawWithStrokes = structuredClone(normalized);
    rawWithStrokes.adjustments.frequency_separation = {
      method: "gaussian",
      split_radius: 0.012,
      radius_px: null,
      low_strokes: [
        { mode: "mixer_smooth", radius: 0.05, feather: 0.7, flow: 0.5, sample_point: null, points: [[0.4, 0.5]] },
      ],
      high_strokes: [
        { mode: "high_clone", radius: 0.02, feather: 0.4, flow: 0.9, source: null, points: [[0.5, 0.5]] },
        { mode: "high_clone", radius: 0.02, feather: 0.4, flow: 0.9, source: [0.3, 0.4], points: [[0.5, 0.5]] },
      ],
    };
    const cleaned = normalizeRecipe(rawWithStrokes);
    expect(cleaned.adjustments.frequency_separation?.method).toBe("gaussian");
    expect(cleaned.adjustments.frequency_separation?.low_strokes).toHaveLength(1);
    expect(cleaned.adjustments.frequency_separation?.high_strokes).toHaveLength(1);
    expect(hasManualEdits(cleaned.adjustments)).toBe(true);

    const stripped = withoutManualEdits(cleaned.adjustments);
    expect(hasManualEdits(stripped)).toBe(false);
    expect(stripped.frequency_separation?.method).toBe("gaussian");
    expect(stripped.frequency_separation?.low_strokes).toEqual([]);
    expect(stripped.frequency_separation?.high_strokes).toEqual([]);
  });

  it("maps F shortcut to frequency_separation tool and distinguishes low vs high tool helpers", () => {
    const action = resolveEditorKeyDown(
      { key: "f", code: "KeyF", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false },
      { isEditingText: false, isRangeSlider: false, hasModalOpen: false, mode: "edit" },
    );
    expect(action).toEqual({ type: "tool", tool: "frequency_separation" });
    expect(isHighFreqTool("mixer_smooth")).toBe(false);
    expect(isHighFreqTool("low_sample_paint")).toBe(false);
    expect(isHighFreqTool("high_clone")).toBe(true);
    expect(isHighFreqTool("high_heal")).toBe(true);
  });

  it("renders FrequencySeparationControls with split kernels, solo view tabs, 4 brush tools, and separate undo", () => {
    const recipe = makeRecipe();
    recipe.adjustments.frequency_separation = {
      method: "median_bilateral",
      split_radius: 0.009,
      radius_px: null,
      low_strokes: [
        { mode: "mixer_smooth", radius: 0.045, feather: 0.72, flow: 0.48, sample_point: null, points: [[0.4, 0.5]] },
      ],
      high_strokes: [
        { mode: "high_clone", radius: 0.018, feather: 0.45, flow: 0.88, source: [0.35, 0.45], points: [[0.52, 0.48]] },
        { mode: "high_heal", radius: 0.015, feather: 0.4, flow: 0.85, source: null, points: [[0.6, 0.5]] },
      ],
    };

    const html = renderToStaticMarkup(
      <FrequencySeparationControls
        settings={recipe.adjustments}
        state={{
          ...DEFAULT_FREQ_SEP_STATE,
          active: true,
          tool: "high_clone",
          soloView: "high",
          cloneSource: [0.35, 0.45],
        }}
        previewReady={true}
        onState={vi.fn()}
        onUpdateConfig={vi.fn()}
        onUndoLow={vi.fn()}
        onUndoHigh={vi.fn()}
        onClearAll={vi.fn()}
      />,
    );

    expect(html).toContain("低频 1 · 高频 2");
    expect(html).toContain("退出高低频 (F)");
    expect(html).toContain("合成效果");
    expect(html).toContain("仅低频光影");
    expect(html).toContain("仅高频纹理");
    expect(html).toContain("保边无光晕");
    expect(html).toContain("标准高斯");
    expect(html).toContain("柔笔匀光影 (Mixer)");
    expect(html).toContain("低频吸色柔涂");
    expect(html).toContain("高频克隆图章 (Alt取源)");
    expect(html).toContain("高频祛瑕疵 / 碎发");
    expect(html).toContain("已锁定高频纹理源点");
    expect(html).toContain("撤低频");
    expect(html).toContain("撤高频");
    expect(html).toContain("清空全部");
  });

  it("renders high-frequency clone source reticle and CenterViewport toolbar button + solo badge", () => {
    const recipe = makeRecipe();
    const canvasHtml = renderToStaticMarkup(
      <FrequencySeparationCanvas
        preview={SAMPLE_PREVIEW}
        framing={recipe.adjustments.framing}
        lowStrokes={[]}
        highStrokes={[]}
        state={{
          ...DEFAULT_FREQ_SEP_STATE,
          active: true,
          tool: "high_clone",
          soloView: "high",
          cloneSource: [0.38, 0.42],
        }}
        suspended={false}
        onLowStroke={vi.fn()}
        onHighStroke={vi.fn()}
        onPickCloneSource={vi.fn()}
        onPickLowSample={vi.fn()}
      />,
    );
    expect(canvasHtml).toContain("freq-sep-source-reticle is-high");
    expect(canvasHtml).toContain("高频克隆纹理源点十字准星");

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
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: false,
          brushRefine: false,
          colorRangePicker: false,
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
        freqSepState={{
          ...DEFAULT_FREQ_SEP_STATE,
          active: true,
          tool: "high_clone",
          soloView: "high",
          cloneSource: [0.38, 0.42],
        }}
        onFreqSepLowStroke={vi.fn()}
        onFreqSepHighStroke={vi.fn()}
        onFreqSepPickCloneSource={vi.fn()}
        onFreqSepPickLowSample={vi.fn()}
        onFreqSepSoloView={vi.fn()}
      />,
    );

    expect(viewportHtml).toContain('aria-label="高低频 (F)"');
    expect(viewportHtml).toContain("高低频 · 高频 · 克隆图章 (Alt取源) · 仅高频纹理 (50%灰)");
    expect(viewportHtml).toContain("切回合成");
    expect(viewportHtml).not.toContain('data-testid="retouch-loading-mask"');

    const busyViewportHtml = renderToStaticMarkup(
      <CenterViewport
        sourcePath="D:/photos/portrait.jpg"
        editPreview={SAMPLE_PREVIEW}
        fitPreview={SAMPLE_PREVIEW}
        renderedFraming={recipe.adjustments.framing}
        previewBusy={true}
        previewCurrent={false}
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
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: false,
          brushRefine: false,
          colorRangePicker: false,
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
    expect(busyViewportHtml).not.toContain('data-testid="retouch-loading-mask"');
    expect(busyViewportHtml).toContain("正在精修渲染…");

    const initialLoadingHtml = renderToStaticMarkup(
      <CenterViewport
        sourcePath="D:/photos/portrait.jpg"
        editPreview={null}
        fitPreview={null}
        renderedFraming={recipe.adjustments.framing}
        previewBusy={true}
        previewCurrent={false}
        previewReady={false}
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
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: false,
          brushRefine: false,
          colorRangePicker: false,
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
    expect(initialLoadingHtml).toContain('data-testid="retouch-loading-mask"');
    expect(initialLoadingHtml).toContain("正在分析人像与加载预览…");
  });

  it("forwards freq_sep_view in previewEdits POST request body", async () => {
    const fetchMock = vi.fn(async () => ({
      ok: true,
      json: async () => SAMPLE_PREVIEW,
    }));
    vi.stubGlobal("fetch", fetchMock);
    try {
      await previewEdits("D:/photos/p.jpg", makeRecipe(), { freqSepView: "high" });
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
      const parsed = JSON.parse(String(init.body)) as { freq_sep_view: string };
      expect(parsed.freq_sep_view).toBe("high");
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

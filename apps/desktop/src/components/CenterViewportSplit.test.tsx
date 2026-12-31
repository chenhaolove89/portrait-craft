import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { createNeutralRecipe, fromPreset } from "../services/recipes";
import type { EditPreview } from "../types/api";
import { CenterViewport } from "./CenterViewport";
import { WorkbenchHeader } from "./WorkbenchPanels";

const SAMPLE_PRESET = FALLBACK_PRESETS[0];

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
};

function baseViewportProps() {
  const recipe = fromPreset(SAMPLE_PRESET);
  return {
    sourcePath: "D:/shoot/IMG_0001.JPG",
    editPreview: null as EditPreview | null,
    fitPreview: null as EditPreview | null,
    renderedFraming: recipe.adjustments.framing,
    previewBusy: false,
    previewCurrent: false,
    previewReady: false,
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
    localEditorState: {
      layerId: null,
      toolActive: false,
      showMask: false,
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

describe("CenterViewport engine startup, offline, error, and split states", () => {
  it("shows engine-starting loading mask when backend is connecting and preview has not arrived", () => {
    const html = renderToStaticMarkup(
      <CenterViewport
        {...baseViewportProps()}
        backendState="connecting"
      />,
    );
    expect(html).toContain('data-testid="retouch-loading-mask"');
    expect(html).toContain("正在启动本地修图引擎…");
    expect(html).toContain("正在启动本地引擎，就绪后即可开启卷帘对比");
  });

  it("shows interactive offline retry card when backend is offline and preview is unavailable", () => {
    const html = renderToStaticMarkup(
      <CenterViewport
        {...baseViewportProps()}
        backendState="offline"
        previewError="Backend unavailable"
        onRetryBackend={vi.fn()}
      />,
    );
    expect(html).toContain('data-testid="backend-offline-mask"');
    expect(html).toContain("本地修图引擎未连接");
    expect(html).toContain("重新连接");
  });

  it("shows preview error retry card when initial preview fails while backend is ready", () => {
    const html = renderToStaticMarkup(
      <CenterViewport
        {...baseViewportProps()}
        backendState="ready"
        previewError="Unsupported RAW format"
      />,
    );
    expect(html).toContain('data-testid="preview-error-mask"');
    expect(html).toContain("预览渲染失败");
    expect(html).toContain("重试渲染");
  });

  it("shows initial preview analysis mask immediately before first preview completes", () => {
    const html = renderToStaticMarkup(
      <CenterViewport
        {...baseViewportProps()}
        backendState="ready"
        livePreview={true}
      />,
    );
    expect(html).toContain('data-testid="retouch-loading-mask"');
    expect(html).toContain("正在分析人像与加载预览…");
  });

  it("bounds only the Mac desktop waiting image and keeps it separate from the actual preview", () => {
    const props = baseViewportProps();
    const render = () => renderToStaticMarkup(<CenterViewport {...props} previewBusy />);
    try {
      vi.stubGlobal("location", { protocol: "tauri:" });
      vi.stubGlobal("navigator", { platform: "MacIntel" });
      const initial = render();
      expect(initial).toContain("max_edge=1200");
      expect(initial).toContain('alt="原图预览"');
      expect(initial).not.toContain('alt="精修效果预览"');
      expect(initial).toContain('data-testid="retouch-loading-mask"');
      const ready = renderToStaticMarkup(
        <CenterViewport {...props} fitPreview={SAMPLE_PREVIEW} editPreview={SAMPLE_PREVIEW} previewCurrent previewReady />,
      );
      expect(ready).not.toContain("max_edge=1200");
      expect(ready).not.toContain("原图 · 正在精修");
      expect(ready).toContain('alt="精修效果预览"');
      vi.stubGlobal("location", { protocol: "https:" });
      expect(render()).not.toContain("max_edge=1200");
      vi.stubGlobal("location", { protocol: "tauri:" });
      vi.stubGlobal("navigator", { platform: "Win32" });
      expect(render()).not.toContain("max_edge=1200");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("hides loading masks when preview is ready and exposes split curtain button", () => {
    const base = baseViewportProps();
    const html = renderToStaticMarkup(
      <CenterViewport
        {...base}
        recipe={createNeutralRecipe(base.recipe)}
        editPreview={SAMPLE_PREVIEW}
        fitPreview={SAMPLE_PREVIEW}
        previewCurrent={true}
        previewReady={true}
        backendState="ready"
      />,
    );
    expect(html).not.toContain('data-testid="retouch-loading-mask"');
    expect(html).not.toContain('data-testid="backend-offline-mask"');
    expect(html).toContain("开启可拖动卷帘分屏对比（左右拖动中线或点击画面）");
  });

  it("renders WorkbenchHeader starting indicator instead of green online dot before health arrives", () => {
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
        canUndo={false}
        canRedo={false}
        onUndo={vi.fn()}
        onRedo={vi.fn()}
        syncCount={0}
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
    expect(html).toContain("header-dot starting");
    expect(html).toContain("引擎启动中…");
    expect(html).not.toContain("header-dot online");
  });
});

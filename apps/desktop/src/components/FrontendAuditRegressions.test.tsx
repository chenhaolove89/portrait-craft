import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  analyzeAutoPilot,
  analyzeAutoUpright,
  autoFrameIdPhoto,
  fetchAutoLensProfile,
  sampleWhiteBalance,
} from "../services/client";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { fromPreset } from "../services/recipes";
import { RecipeSyncDialog } from "./RecipeSyncDialog";
import { RightAgentDrawer } from "./RightAgentDrawer";
import { ShortcutsDialog } from "./ShortcutsDialog";
import { ToneCurveEditor } from "./ToneCurveEditor";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("Frontend audit regression checks", () => {
  it("forwards AbortSignal on all async photo-scoped edit actions to prevent photo-switch races", async () => {
    const signals: Array<AbortSignal | null | undefined> = [];
    const bodies: Array<Record<string, unknown>> = [];
    globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      signals.push(init?.signal);
      bodies.push(init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {});
      return Response.json({});
    });

    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const c1 = new AbortController();
    const c2 = new AbortController();
    const c3 = new AbortController();
    const c4 = new AbortController();
    const c5 = new AbortController();

    await analyzeAutoPilot("a.jpg", c1.signal, "cleanup-1");
    await sampleWhiteBalance("a.jpg", recipe, [0.5, 0.5], "framed", c2.signal);
    await analyzeAutoUpright("a.jpg", c3.signal, "cleanup-1");
    await fetchAutoLensProfile("a.jpg", c4.signal);
    await autoFrameIdPhoto({ input_path: "a.jpg", spec_id: "one_inch" }, c5.signal);

    expect(signals).toEqual([c1.signal, c2.signal, c3.signal, c4.signal, c5.signal]);
    expect(bodies[0]).toMatchObject({ input_path: "a.jpg", cleanup_id: "cleanup-1" });
    expect(bodies[2]).toMatchObject({ input_path: "a.jpg", cleanup_id: "cleanup-1" });
    expect(bodies[3]).toMatchObject({ input_path: "a.jpg" });
    expect(bodies[4]).toMatchObject({ input_path: "a.jpg", spec_id: "one_inch" });
  });

  it("renders RightAgentDrawer cleanly in both closed and open states with refresh reconnect control", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const closedHtml = renderToStaticMarkup(
      <RightAgentDrawer
        open={false}
        health={null}
        healthError={null}
        onRefreshHealth={vi.fn()}
        inputPath="a.jpg"
        recipe={recipe}
        onPrepareEdit={vi.fn(async () => {})}
        onApplyEdit={vi.fn(() => true)}
      />,
    );
    expect(closedHtml).toContain("修图助手");
    expect(closedHtml).toContain("未连接");
    expect(closedHtml).toContain("刷新连接");

    const openHtml = renderToStaticMarkup(
      <RightAgentDrawer
        open={true}
        health={null}
        healthError={null}
        onRefreshHealth={vi.fn()}
        inputPath="a.jpg"
        recipe={recipe}
        onPrepareEdit={vi.fn(async () => {})}
        onApplyEdit={vi.fn(() => true)}
      />,
    );
    expect(openHtml).toContain("正在检查后端连接…");
  });

  it("renders ToneCurveEditor, ShortcutsDialog, and RecipeSyncDialog cleanly", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const curveHtml = renderToStaticMarkup(
      <ToneCurveEditor
        color={recipe.adjustments.color}
        defaultColor={recipe.adjustments.color}
        onChange={vi.fn()}
      />,
    );
    expect(curveHtml).toContain("RGB 影调曲线编辑器");
    expect(curveHtml).toContain("RGB曲线 中间调");

    const shortcutsHtml = renderToStaticMarkup(<ShortcutsDialog onClose={vi.fn()} />);
    expect(shortcutsHtml).toContain("shortcuts-dialog");
    expect(shortcutsHtml).toContain("快捷键");

    const syncHtml = renderToStaticMarkup(
      <RecipeSyncDialog
        sourceName="IMG_0001.JPG"
        targetCount={3}
        onClose={vi.fn()}
        onSync={vi.fn()}
      />,
    );
    expect(syncHtml).toContain("recipe-sync-dialog");
    expect(syncHtml).toContain("同步到 3 张");
  });

  it("renders neutral capTitle on OpticalSlider when omitted and honors custom capTitle when provided", async () => {
    const { OpticalSlider } = await import("./OpticalSlider");
    const neutralHtml = renderToStaticMarkup(
      <OpticalSlider
        label="焦平面深度"
        value={0.78}
        min={0}
        max={1}
        disabled
        capLabel="需安装 Depth V2"
        onChange={vi.fn()}
      />,
    );
    expect(neutralHtml).toContain("当前受限：需安装 Depth V2");
    expect(neutralHtml).not.toContain("幼童柔护");

    const customHtml = renderToStaticMarkup(
      <OpticalSlider
        label="焦平面深度"
        value={0.78}
        min={0}
        max={1}
        disabled
        capLabel="需安装 Depth V2"
        capTitle="需先在 AI 模型中心安装 Depth V2 3D 景深模型后启用"
        onChange={vi.fn()}
      />,
    );
    expect(customHtml).toContain("需先在 AI 模型中心安装 Depth V2 3D 景深模型后启用");
    expect(customHtml).not.toContain("幼童柔护");
  });
});

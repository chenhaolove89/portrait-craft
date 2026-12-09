import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ColorMatchPanel } from "../components/ColorMatchPanel";
import { EditWorkbench } from "../components/EditWorkbench";
import { analyzeAutoPilot, exportColorMatchLut } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { fromPreset, normalizeRecipe } from "./recipes";
import type { AutoPilotResponse, ColorMatchSettings, ExportColorMatchLutResponse } from "../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("Route A desktop foundation (3D LUT color match & AI Auto-Pilot)", () => {
  it("renders 3D semantic color match mode switcher and LUT export buttons, and normalizes method", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const recipe = normalizeRecipe({
      ...base,
      color_match: {
        reference_path: "D:\\Photos\\cinema_ref.jpg",
        strength: 0.8,
        histogram_match: false,
        protect_skin: true,
        region_match: true,
        method: "lut_3d",
      },
    });
    expect(recipe.color_match?.method).toBe("lut_3d");

    // Unknown imported method safely falls back to reinhard
    const normalizedUnknown = normalizeRecipe({
      ...base,
      color_match: {
        reference_path: "D:\\Photos\\cinema_ref.jpg",
        strength: 0.8,
        histogram_match: false,
        protect_skin: true,
        method: "unknown_future_mode" as ColorMatchSettings["method"],
      },
    });
    expect(normalizedUnknown.color_match?.method).toBe("reinhard");

    const html = renderToStaticMarkup(
      <ColorMatchPanel
        recipe={recipe}
        onChange={vi.fn()}
        inputPath="D:\\Photos\\portrait.arw"
      />,
    );
    expect(html).toContain('aria-label="仿色算法模式"');
    expect(html).toContain("3D 语义追色");
    expect(html).toContain("经典统计仿色");
    expect(html).toContain("存入 LUT 库");
    expect(html).toContain("导出 .cube");
    expect(html).toMatch(/aria-pressed="true"[^>]*>3D 语义追色/);
  });

  it("renders AI Auto-Pilot trigger in EditWorkbench when onRunAutoPilot is supplied", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={recipe}
        presetDefaults={recipe}
        presets={FALLBACK_PRESETS}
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
        previewReady={true}
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
        onRunAutoPilot={vi.fn()}
      />,
    );
    expect(html).toContain("AI 智能初修");
  });

  it("calls /api/edit/autopilot and /api/color-match/export-lut with expected payloads", async () => {
    const calls: Array<{ url: string; method?: string; body?: string }> = [];
    const mockAutoPilot: AutoPilotResponse = {
      exposure: 0.32,
      contrast: 0.08,
      highlights: -0.45,
      shadows: 0.52,
      whites: -0.15,
      blacks: -0.04,
      temperature: -0.06,
      tint: 0.02,
      recommended_preset: "backlit_warm",
      auto_subject_adaptation: true,
      scene_kind: "backlit",
      scene_diagnosis: "检测到逆光人像，已自动压暗高光并提亮人物阴影。",
      faces_detected: 1,
      face_luma_median: 0.41,
      background_luma_median: 0.84,
    };
    const mockExport: ExportColorMatchLutResponse = {
      filename: "cinematic.cube",
      cube_content: "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
      asset: {
        id: "a".repeat(64),
        name: "Cinematic",
        size: 17,
        title: "Cinematic",
        domain_min: [0, 0, 0],
        domain_max: [1, 1, 1],
        created_at: "2026-01-01T00:00:00Z",
      },
    };

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({
        url,
        method: init?.method,
        body: typeof init?.body === "string" ? init.body : undefined,
      });
      const payload = url.includes("/api/edit/autopilot") ? mockAutoPilot : mockExport;
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;

    const ap = await analyzeAutoPilot("D:\\Shoot\\backlit.arw");
    expect(ap.scene_kind).toBe("backlit");
    expect(ap.shadows).toBe(0.52);

    const exported = await exportColorMatchLut({
      color_match: {
        reference_path: "D:\\Shoot\\ref.jpg",
        strength: 0.85,
        histogram_match: false,
        protect_skin: true,
        region_match: false,
        method: "lut_3d",
      },
      input_path: "D:\\Shoot\\backlit.arw",
      name: "Cinematic",
      save_to_library: true,
    });
    expect(exported.asset?.size).toBe(17);

    expect(calls).toHaveLength(2);
    expect(calls[0].url).toContain("/api/edit/autopilot");
    expect(calls[0].method).toBe("POST");
    expect(JSON.parse(calls[0].body ?? "{}")).toEqual({ input_path: "D:\\Shoot\\backlit.arw" });

    expect(calls[1].url).toContain("/api/color-match/export-lut");
    expect(calls[1].method).toBe("POST");
    expect(JSON.parse(calls[1].body ?? "{}")).toMatchObject({
      input_path: "D:\\Shoot\\backlit.arw",
      name: "Cinematic",
      save_to_library: true,
      color_match: { method: "lut_3d", protect_skin: true },
    });
  });
});

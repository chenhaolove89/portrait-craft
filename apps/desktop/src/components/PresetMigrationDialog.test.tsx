import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PresetMigrationDialog } from "./PresetMigrationDialog";
import { PresetStackPanel } from "./PresetStackPanel";
import {
  decomposeLutAsset,
  extractHaldClutPreset,
  fetchCommercialParamMap,
  getHaldClutDownloadUrl,
  inferPresetsFromImagePair,
  parseCommercialPanel,
} from "../services/client";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import { fromPreset } from "../services/recipes";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Phase 4 Commercial Preset Migration Wizard & Client API", () => {
  it("renders nothing when closed and renders 3-tab white-box migration wizard when open", () => {
    const closedHtml = renderToStaticMarkup(
      <PresetMigrationDialog open={false} onClose={vi.fn()} onPresetsImported={vi.fn()} />,
    );
    expect(closedHtml).toBe("");

    const openHtml = renderToStaticMarkup(
      <PresetMigrationDialog open onClose={vi.fn()} onPresetsImported={vi.fn()} />,
    );
    expect(openHtml).toContain("迁移像素蛋糕 / 封闭商业软件预设");
    expect(openHtml).toContain("色卡 1:1 克隆色彩");
    expect(openHtml).toContain("双图样片反推人物/色彩");
    expect(openHtml).toContain("参数截图 / 配方映射");
    expect(openHtml).toContain("Level 6 (216×216 · 通用)");
    expect(openHtml).toContain("Level 8 (512×512 · 超精)");
    expect(openHtml).toContain("白盒拆解为可调滑块");
    expect(openHtml).toContain("已有 3D LUT 一键白盒拆解");
    expect(openHtml).not.toContain("preset-tier-tag");
  });

  it("exposes commercial migration entry button inside PresetStackPanel", () => {
    const html = renderToStaticMarkup(
      <PresetStackPanel
        recipe={fromPreset(FALLBACK_PRESETS[0])}
        stack={{ portrait: null, scene: null }}
        presetsV2={FALLBACK_PRESETS_V2}
        onApplyPresetV2={vi.fn()}
        onSetSlotStrength={vi.fn()}
        onToggleSlotEnabled={vi.fn()}
        onResetSlot={vi.fn()}
        onClearSlot={vi.fn()}
        onPresetsChanged={vi.fn()}
        onApplyLegacyRecipe={vi.fn()}
      />,
    );
    expect(html).toContain("迁移像素蛋糕 / 其他软件预设");
    expect(html).not.toContain("preset-tier-tag");
  });

  it("constructs correct migration API requests for Hald CLUT, LUT decompose, pair infer, and panel map", async () => {
    expect(getHaldClutDownloadUrl(6, true)).toContain("/api/presets/v2/migration/hald-clut?level=6&markers=true");
    expect(getHaldClutDownloadUrl(8, false)).toContain("/api/presets/v2/migration/hald-clut?level=8&markers=false");

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/migration/hald-clut/extract")) {
        const body = init?.body as FormData;
        expect(body.get("name")).toBe("暖胶片色卡");
        expect(body.get("decompose_whitebox")).toBe("true");
        expect(body.get("keep_residual_lut")).toBe("true");
        return new Response(
          JSON.stringify({
            saved: true,
            preset: null,
            draft_preset: { kind: "scene", name: "暖胶片色卡", scopes: ["scene.tone_color"], payload: { strengths: {}, adjustments: {} } },
            lut_asset_id: "lut_123",
            detected_level: 6,
            marker_detected: true,
            compression_noise: 0.001,
            warnings: [],
            decomposition: {
              whitebox_delta_e: 1.8,
              whitebox_r2: 0.985,
              combined_delta_e: 0.45,
              combined_r2: 0.999,
              residual_energy: 0.008,
              mapped_summary: ["基础影调与白平衡"],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/migration/decompose-lut")) {
        const payload = JSON.parse(String(init?.body)) as Record<string, unknown>;
        expect(payload.asset_id).toBe("lut_abc");
        expect(payload.keep_residual_lut).toBe(true);
        return new Response(
          JSON.stringify({
            saved: true,
            preset: null,
            draft_preset: { kind: "scene", name: "拆解LUT", scopes: ["scene.tone_color"], payload: { strengths: {}, adjustments: {} } },
            residual_lut_asset_id: "lut_res",
            decomposition: {
              whitebox_delta_e: 1.9,
              whitebox_r2: 0.98,
              combined_delta_e: 0.6,
              combined_r2: 0.998,
              residual_energy: 0.01,
              mapped_summary: ["基础影调与白平衡"],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/migration/pair-infer")) {
        const body = init?.body as FormData;
        expect(body.get("mode")).toBe("both");
        expect(body.get("child_safe")).toBe("true");
        expect(body.get("name_prefix")).toBe("儿童样片");
        return new Response(
          JSON.stringify({
            saved: false,
            face_detected_before: true,
            face_detected_after: true,
            portrait_preset: null,
            scene_preset: null,
            portrait_draft: { kind: "portrait", name: "儿童样片 · 人物预设", scopes: ["portrait.skin"], child_safe: true, payload: { strengths: {}, adjustments: {} } },
            scene_draft: null,
            metrics: { skin_hf_attenuation: 0.35 },
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/migration/panel-parse")) {
        const body = init?.body as FormData;
        expect(body.get("software")).toBe("pixcake");
        expect(body.get("child_safe")).toBe("true");
        expect(body.get("recipe_text")).toContain("中性灰磨皮 55");
        return new Response(
          JSON.stringify({
            software: "pixcake",
            ocr_engine: "text_only",
            extracted_text: "中性灰磨皮 55\n瘦脸 45",
            mapped_rows: [
              {
                source_label: "中性灰磨皮",
                source_value: 55,
                target_domain: "strengths",
                target_field: "neutral_gray",
                target_label: "中性灰磨皮",
                scope: "portrait.skin",
                mapped_value: 0.44,
                child_safe_clamped: false,
              },
            ],
            unmatched_items: [],
            detected_slider_bars: 0,
            warnings: [],
            draft_preset: null,
            saved: false,
            preset: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/migration/param-map")) {
        return new Response(
          JSON.stringify({
            schema: "portrait-craft.commercial-param-map",
            version: "1.0.0",
            description: "open calibration map",
            rules: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const pngBlob = new File([new Uint8Array([137, 80, 78, 71])], "hald.png", { type: "image/png" });
    const haldRes = await extractHaldClutPreset({ file: pngBlob, name: "暖胶片色卡" });
    expect(haldRes.detected_level).toBe(6);
    expect(haldRes.decomposition?.combined_delta_e).toBeLessThan(1.0);

    const decRes = await decomposeLutAsset({ assetId: "lut_abc" });
    expect(decRes.residual_lut_asset_id).toBe("lut_res");

    const pairRes = await inferPresetsFromImagePair({
      before: pngBlob,
      after: pngBlob,
      mode: "both",
      childSafe: true,
      namePrefix: "儿童样片",
    });
    expect(pairRes.portrait_draft?.child_safe).toBe(true);

    const panelRes = await parseCommercialPanel({
      recipeText: "中性灰磨皮 55\n瘦脸 45",
      software: "pixcake",
      childSafe: true,
    });
    expect(panelRes.mapped_rows).toHaveLength(1);

    const mapRes = await fetchCommercialParamMap();
    expect(mapRes.schema).toBe("portrait-craft.commercial-param-map");
    expect(fetchMock).toHaveBeenCalledTimes(5);
  });
});

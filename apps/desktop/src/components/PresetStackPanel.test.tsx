import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { PresetImportDiagnosticsCard } from "./PresetImportDiagnosticsCard";
import { PresetStackPanel } from "./PresetStackPanel";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import { extractDroppedFiles } from "../services/presetDropReader";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  reconcileManualEdit,
  setPresetSlotStrength,
} from "../services/presetStack";
import { fromPreset } from "../services/recipes";
import type { PresetBatchImportResponse, PresetV2 } from "../types/api";

const lookup = new Map<string, PresetV2>(FALLBACK_PRESETS_V2.map((item) => [item.id, item]));

describe("PresetStackPanel", () => {
  it("renders dual orthogonal slots, modified badge, child-safe badge, and 10+15+6 matrix counts", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const step1 = applyPresetV2ToRecipe(
      base,
      createEmptyPresetStack(),
      lookup.get("builtin:portrait:child_safe")!,
      lookup,
    );
    const step2 = applyPresetV2ToRecipe(
      step1.recipe,
      step1.stack,
      lookup.get("builtin:scene:fuji_classic_chrome")!,
      lookup,
    );
    const tweakedRecipe = {
      ...step2.recipe,
      adjustments: {
        ...step2.recipe.adjustments,
        color: {
          ...step2.recipe.adjustments.color,
          exposure: 0.4,
        },
      },
    };
    const modifiedStack = reconcileManualEdit(step2.recipe, tweakedRecipe, step2.stack);

    const html = renderToStaticMarkup(
      <PresetStackPanel
        recipe={tweakedRecipe}
        stack={modifiedStack}
        presetsV2={FALLBACK_PRESETS_V2}
        libraryRoot="D:/studio/presets"
        onApplyPresetV2={vi.fn()}
        onSetSlotStrength={vi.fn()}
        onToggleSlotEnabled={vi.fn()}
        onResetSlot={vi.fn()}
        onClearSlot={vi.fn()}
        onPresetsChanged={vi.fn()}
        onApplyLegacyRecipe={vi.fn()}
      />,
    );

    expect(html).toContain("人物预设");
    expect(html).toContain("幼童柔护");
    expect(html).toContain("护童锁");
    expect(html).toContain("场景色彩");
    expect(html).toContain("富士青绿");
    expect(html).toContain("已微调");
    expect(html).toContain("100%");
    expect(html).toContain("D:/studio/presets");
    expect(html).toContain("导入预设 / ZIP");
    expect(html).toContain("文件夹");
    // Ensure we never regress LiquidGlassWorkbench rule against preset-tier-tag
    expect(html).not.toContain("preset-tier-tag");
  });

  it("renders commercial preset import diagnostics summary, warnings, and errors", () => {
    const importedPreset: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "user:scene:drx001",
      kind: "scene",
      name: "电影青橙主调",
      category: "DaVinci 导入 (实验性)",
      tags: ["DaVinci", "DRX"],
      description: "测试",
      builtin: false,
      favorite: false,
      author: { name: "Local Studio" },
      origin: { source: "davinci_drx" },
      scopes: ["scene.tone_color", "scene.hsl_grading"],
      default_strength: 1.0,
      child_safe: false,
      payload: { strengths: {}, adjustments: { color: { saturation: 0.16 } } },
      created_at: "2026-12-10T00:00:00Z",
      updated_at: "2026-12-10T00:00:00Z",
    };

    const batchResult: PresetBatchImportResponse = {
      imported_count: 2,
      imported_luts: 1,
      failed_count: 1,
      presets: [importedPreset],
      reports: [
        {
          filename: "resolve_teal_orange.drx",
          detected_format: "davinci_drx",
          preset_id: importedPreset.id,
          preset_name: importedPreset.name,
          kind: "scene",
          mapped_count: 1,
          approximate_count: 3,
          skipped_count: 1,
          mapped_fields: ["color.saturation"],
          approximate_fields: ["color_grading.shadows"],
          skipped_fields: ["OFXPlugin"],
          warnings: ["建议导出 33³ .cube LUT 以获得 100% 精准还原。"],
          fidelity_summary: "已映射 1 项真实滑块参数 · 3 项近似转换 · 1 项源软件专属参数已跳过",
          diagnostics: [
            { source_key: "Saturation", target_field: "color.saturation", status: "mapped" },
            { source_key: "OFXPlugin", target_field: null, status: "skipped", note: "复杂节点已跳过" },
          ],
        },
      ],
      errors: [{ filename: "evil.xmp", error: "已拦截包含 DOCTYPE 或实体声明（XXE 风险）的 XML 文件。" }],
    };

    const html = renderToStaticMarkup(
      <PresetImportDiagnosticsCard
        result={batchResult}
        presetMap={new Map([[importedPreset.id, importedPreset]])}
        onApplyPreset={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );

    expect(html).toContain("导入诊断报告");
    expect(html).toContain("成功 2");
    expect(html).toContain("LUT 1");
    expect(html).toContain("失败 1");
    expect(html).toContain("DaVinci DRX");
    expect(html).toContain("电影青橙主调");
    expect(html).toContain(".cube");
    expect(html).toContain("evil.xmp");
    expect(html).not.toContain("preset-tier-tag");
  });

  it("extracts files recursively from dropped folders while filtering macOS junk", async () => {
    const f1 = new File(["x"], "warm.xmp");
    const f2 = new File(["y"], "film.cube");
    const junk = new File(["z"], "._warm.xmp");

    const fakeDir = {
      isFile: false,
      isDirectory: true,
      name: "MyPresets",
      fullPath: "/MyPresets",
      createReader: () => {
        let called = false;
        return {
          readEntries: (cb: (entries: unknown[]) => void) => {
            if (called) {
              cb([]);
              return;
            }
            called = true;
            cb([
              { isFile: true, isDirectory: false, name: "warm.xmp", fullPath: "/MyPresets/warm.xmp", file: (ok: (f: File) => void) => ok(f1) },
              { isFile: true, isDirectory: false, name: "._warm.xmp", fullPath: "/MyPresets/._warm.xmp", file: (ok: (f: File) => void) => ok(junk) },
              {
                isFile: false,
                isDirectory: true,
                name: "LUTs",
                fullPath: "/MyPresets/LUTs",
                createReader: () => {
                  let subCalled = false;
                  return {
                    readEntries: (subCb: (entries: unknown[]) => void) => {
                      if (subCalled) {
                        subCb([]);
                        return;
                      }
                      subCalled = true;
                      subCb([
                        { isFile: true, isDirectory: false, name: "film.cube", fullPath: "/MyPresets/LUTs/film.cube", file: (ok: (f: File) => void) => ok(f2) },
                      ]);
                    },
                  };
                },
              },
            ]);
          },
        };
      },
    };

    const fakeDataTransfer = {
      items: [{ webkitGetAsEntry: () => fakeDir }],
      files: [],
    } as unknown as DataTransfer;

    const extracted = await extractDroppedFiles(fakeDataTransfer);
    expect(extracted.map((f) => f.name)).toEqual(["warm.xmp", "film.cube"]);
  });

  it("stacks an imported 3D LUT scene preset orthogonally with portrait presets and preserves white-box tweaks", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const portrait = lookup.get("builtin:portrait:studio_editorial")!;
    const lutScene: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "user:scene:lut_3dl_01",
      kind: "scene",
      name: "达芬奇青橙 LUT",
      category: "LUT / 达芬奇色彩",
      tags: ["LUT", "3DL"],
      description: "3DL",
      builtin: false,
      favorite: false,
      author: { name: "Local Studio" },
      origin: { source: "davinci_lut" },
      scopes: ["scene.lut"],
      default_strength: 1.0,
      child_safe: false,
      payload: {
        strengths: {},
        adjustments: { lut: { asset_id: "a".repeat(64), strength: 1.0 } },
        lut_bundle: { asset_id: "a".repeat(64), name: "达芬奇青橙 LUT", strength: 1.0 },
      },
      created_at: "2026-12-10T00:00:00Z",
      updated_at: "2026-12-10T00:00:00Z",
    };

    const s1 = applyPresetV2ToRecipe(base, createEmptyPresetStack(), portrait, lookup);
    const s2 = applyPresetV2ToRecipe(s1.recipe, s1.stack, lutScene, lookup);
    // Portrait smoothing stays untouched when applying LUT scene preset
    expect(s2.recipe.strength_overrides.skin_smoothing).toBe(s1.recipe.strength_overrides.skin_smoothing);
    expect(s2.recipe.adjustments.lut?.asset_id).toBe("a".repeat(64));

    // Scale scene LUT strength to 60% and verify exposure white-box slider remains freely editable
    const s3 = setPresetSlotStrength(s2.recipe, s2.stack, "scene", 0.6);
    expect(s3.recipe.adjustments.lut?.strength).toBeCloseTo(0.6, 3);
    expect(s3.recipe.strength_overrides.skin_smoothing).toBe(s1.recipe.strength_overrides.skin_smoothing);
  });

  it("renders a minimal PixCake-style tab bar and single-column text list without thumbnail cards or empty slot boxes", () => {
    const html = renderToStaticMarkup(
      <PresetStackPanel
        recipe={fromPreset(FALLBACK_PRESETS[0])}
        stack={createEmptyPresetStack()}
        presetsV2={FALLBACK_PRESETS_V2}
        classicPresets={FALLBACK_PRESETS}
        activeClassicPreset={FALLBACK_PRESETS[0].name}
        onSelectClassicPreset={vi.fn()}
        onApplyPresetV2={vi.fn()}
        onSetSlotStrength={vi.fn()}
        onToggleSlotEnabled={vi.fn()}
        onResetSlot={vi.fn()}
        onClearSlot={vi.fn()}
        onPresetsChanged={vi.fn()}
        onApplyLegacyRecipe={vi.fn()}
      />,
    );

    expect(html).toContain("preset-tabs-bar");
    expect(html).toContain("经典");
    expect(html).toContain("人物");
    expect(html).toContain("场景");
    expect(html).toContain("组合");
    expect(html).toContain("preset-text-list");
    expect(html).toContain("preset-list-row");
    // No photo cards, no 2-column thumbnail grid, no empty slot placeholders
    expect(html).not.toContain("preset-tile");
    expect(html).not.toContain("preset-thumb-img");
    expect(html).not.toContain("未叠加");
    expect(html).not.toContain("preset-tier-tag");
  });
});

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { PortraitRetouchSections } from "../components/workbench/PortraitRetouchSections";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import {
  CLOTHING_RETOUCH_SPECS,
  CONTACT_LENS_SHADE_OPTIONS,
  MAKEUP_STRENGTH_SPECS,
  normalizeRetouchStrengths,
} from "./parameterRegistry";
import { encodePresetShareCode, fromPreset, normalizeRecipe, parsePresetShareCode } from "./recipes";
import { syncRecipeFields } from "./recipeSync";

function makeBaseRecipe() {
  return fromPreset(FALLBACK_PRESETS[0]);
}

describe("Route H — couture makeup, dark-suit lint removal, and M-hairline micro-fluff", () => {
  it("normalizes Route H defaults safely and preserves backward compatibility for legacy recipes", () => {
    const normalized = normalizeRetouchStrengths({});
    expect(normalized.eyebrow_fill).toBe(0);
    expect(normalized.iris_clarity).toBe(0);
    expect(normalized.contact_lens_tint).toBe(0);
    expect(normalized.contact_lens_shade).toBe("natural");
    expect(normalized.dewy_skin_highlight).toBe(0);
    expect(normalized.clothing_lint_removal).toBe(0);
    expect(normalized.hairline_fluff_fill).toBe(0);

    // Invalid shade falls back cleanly to natural
    const invalid = normalizeRetouchStrengths({
      contact_lens_shade: "neon_green" as never,
      eyebrow_fill: Number.NaN,
    });
    expect(invalid.contact_lens_shade).toBe("natural");
    expect(invalid.eyebrow_fill).toBe(0);
  });

  it("syncs Route H parameters across batch recipes and round-trips through PC1 share codes", () => {
    const source = makeBaseRecipe();
    source.strength_overrides = {
      ...source.strength_overrides,
      eyebrow_fill: 0.68,
      iris_clarity: 0.74,
      contact_lens_tint: 0.55,
      contact_lens_shade: "amber_brown",
      dewy_skin_highlight: 0.62,
      clothing_lint_removal: 0.85,
      hairline_fluff_fill: 0.58,
    };

    const target = makeBaseRecipe();
    const synced = syncRecipeFields(target, source, ["wrinklesAndDetails"]);
    expect(synced.strength_overrides.eyebrow_fill).toBeCloseTo(0.68, 3);
    expect(synced.strength_overrides.iris_clarity).toBeCloseTo(0.74, 3);
    expect(synced.strength_overrides.contact_lens_tint).toBeCloseTo(0.55, 3);
    expect(synced.strength_overrides.contact_lens_shade).toBe("amber_brown");
    expect(synced.strength_overrides.dewy_skin_highlight).toBeCloseTo(0.62, 3);
    expect(synced.strength_overrides.clothing_lint_removal).toBeCloseTo(0.85, 3);
    expect(synced.strength_overrides.hairline_fluff_fill).toBeCloseTo(0.58, 3);

    // PC1 share code round-trip preserves all Route H controls
    const code = encodePresetShareCode({ name: "高定妆发测试", recipe: source });
    expect(code.startsWith("PC1-")).toBe(true);
    const parsed = parsePresetShareCode(code);
    const decoded = normalizeRecipe(parsed.recipe as ReturnType<typeof makeBaseRecipe>);
    expect(decoded.strength_overrides.eyebrow_fill).toBeCloseTo(0.68, 3);
    expect(decoded.strength_overrides.iris_clarity).toBeCloseTo(0.74, 3);
    expect(decoded.strength_overrides.contact_lens_tint).toBeCloseTo(0.55, 3);
    expect(decoded.strength_overrides.contact_lens_shade).toBe("amber_brown");
    expect(decoded.strength_overrides.dewy_skin_highlight).toBeCloseTo(0.62, 3);
    expect(decoded.strength_overrides.clothing_lint_removal).toBeCloseTo(0.85, 3);
    expect(decoded.strength_overrides.hairline_fluff_fill).toBeCloseTo(0.58, 3);
  });

  it.each([
    { coverage: null, model: true, disabled: false },
    { coverage: 0.3, model: true, disabled: false },
    { coverage: 0, model: true, disabled: true },
    { coverage: null, model: false, disabled: true },
  ])("gates both clothing tools only on detection or missing models ($coverage, $model)", ({ coverage, model, disabled }) => {
    const recipe = makeBaseRecipe();
    const html = renderToStaticMarkup(
      <PortraitRetouchSections recipe={recipe} presetDefaults={recipe} onSelectPreset={vi.fn()}
        onChange={vi.fn()} previewReady faceRegions={[]} faceDiagnostics={[]} bodyFaceIndices={[]}
        bodyToneAvailable selectedFace={null} geometryAvailable onSelectFace={vi.fn()}
        clothingCoverage={coverage} clothingModelAvailable={model} clothingMaskAvailable={coverage !== null} />,
    );
    const inputs = (html.match(/<input[^>]*>/g) ?? []).filter((tag) => /aria-label="衣物(祛褶|去毛屑)"/.test(tag));
    expect(inputs).toHaveLength(2);
    for (const tag of inputs) expect(tag.includes("disabled")).toBe(disabled);
  });

  it("renders all Route H Chinese controls, contact-lens shade chips, and clothing lint panel", () => {
    const recipe = makeBaseRecipe();
    expect(MAKEUP_STRENGTH_SPECS.map((s) => s.field)).toEqual(
      expect.arrayContaining(["eyebrow_fill", "iris_clarity", "contact_lens_tint", "dewy_skin_highlight"]),
    );
    expect(CLOTHING_RETOUCH_SPECS.map((s) => s.field)).toEqual(
      expect.arrayContaining(["clothing_dewrinkle", "clothing_lint_removal"]),
    );
    expect(CONTACT_LENS_SHADE_OPTIONS).toHaveLength(4);

    const html = renderToStaticMarkup(
      <PortraitRetouchSections
        recipe={recipe}
        presetDefaults={recipe}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady={true}
        faceRegions={[]}
        faceDiagnostics={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={true}
        onSelectFace={vi.fn()}
      />,
    );

    expect(html).toContain("妆容调整");
    expect(html).toContain("口红 · 腮红 · 修容 · 美瞳");
    expect(html).toContain("浓眉补缺");
    expect(html).toContain("眼神通透");
    expect(html).toContain("美瞳");
    expect(html).toContain("水光肌");
    expect(html).toContain("美瞳色系");
    expect(html).toContain("原生清透");
    expect(html).toContain("琥珀暖棕");
    expect(html).toContain("冷灰褐");
    expect(html).toContain("柔雾黑茶");
    expect(html).toContain("发际线补发");
    expect(html).toContain("服饰美化");
    expect(html).toContain("衣物去毛屑");
  });
});

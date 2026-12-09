import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { PortraitRetouchSections } from "../components/workbench/PortraitRetouchSections";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { CATCHLIGHT_STYLE_OPTIONS } from "./parameterRegistry";
import { fromPreset, normalizeRecipe } from "./recipes";
import type { CatchlightStyle } from "../types/api";

describe("Route B commercial portrait retouch UI & normalization", () => {
  it("normalizes catchlight_style safely and renders all Route B pro controls", () => {
    const studioPreset = FALLBACK_PRESETS.find((p) => p.name === "studio_portrait")!;
    const base = fromPreset(studioPreset);

    const validRecipe = normalizeRecipe({
      ...base,
      strength_overrides: {
        ...base.strength_overrides,
        allow_face_reshape: true,
        allow_body_reshape: true,
        swan_neck: 0.4,
        full_body_height: 0.5,
        eye_symmetry: 0.6,
        freckle_reduction: 0.35,
      },
      adjustments: {
        ...base.adjustments,
        facial_details: {
          ...base.adjustments.facial_details,
          catchlight: { enabled: true, strength: 0.55 },
          catchlight_style: "octabox",
        },
      },
    });
    expect(validRecipe.adjustments.facial_details.catchlight_style).toBe("octabox");
    expect(validRecipe.strength_overrides.swan_neck).toBe(0.4);
    expect(validRecipe.strength_overrides.mole_removal).toBe(0);

    // Invalid imported catchlight_style falls back cleanly to natural
    const invalidRecipe = normalizeRecipe({
      ...base,
      adjustments: {
        ...base.adjustments,
        facial_details: {
          ...base.adjustments.facial_details,
          catchlight_style: "alien_laser" as CatchlightStyle,
        },
      },
    });
    expect(invalidRecipe.adjustments.facial_details.catchlight_style).toBe("natural");

    const html = renderToStaticMarkup(
      <PortraitRetouchSections
        recipe={validRecipe}
        presetDefaults={base}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        previewReady={true}
        faceRegions={[]}
        faceDiagnostics={[]}
        bodyFaceIndices={[0]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={true}
        onSelectFace={vi.fn()}
      />,
    );

    // 3-way blemish classification controls
    expect(html).toContain("祛痘与痘印");
    expect(html).toContain("淡化雀斑 / 晒斑");
    expect(html).toContain("真痣消除");

    // Eye redness, multi-shape catchlight & oral care
    expect(html).toContain("眼白去红血丝");
    expect(html).toContain("牙缝修补与规整");
    expect(html).toContain("露龈笑自然收敛");
    expect(html).toContain('aria-label="眼神光形态"');
    for (const opt of CATCHLIGHT_STYLE_OPTIONS) {
      expect(html).toContain(opt.label);
    }
    expect(html).toMatch(/aria-pressed="true"[^>]*><span>八角柔光箱<\/span>/);

    // Facial symmetry & head tilt
    expect(html).toContain("大小眼对称校准");
    expect(html).toContain("高低眉对称校准");
    expect(html).toContain("歪头姿态摆正");

    // Commercial body sculpting & background-locked height
    expect(html).toContain("天鹅颈拉长");
    expect(html).toContain("斜方肌下压（直角肩）");
    expect(html).toContain("副乳消除与紧致");
    expect(html).toContain("高低肩自动摆正");
    expect(html).toContain("防弯背景全身增高");
  });
});

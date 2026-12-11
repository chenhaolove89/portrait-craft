import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DarkroomHistogram } from "../components/workbench/DarkroomHistogram";
import { DarkroomTonePanel } from "../components/workbench/DarkroomTonePanel";
import type { LensProfileMatch, PhotoExifSummary, RgbHistogram256 } from "../types/api";
import { fetchAutoLensProfile, fetchPreviewSemanticMask, previewEdits } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { formatKelvinLabel, kelvinToRelativeTemp, relativeTempToKelvin } from "./kelvinScale";
import { defaultColorGrading, fromPreset } from "./recipes";
import { computeDarkroomGpuDelta } from "./webglDarkroom";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

function makeBaseRecipe() {
  return fromPreset(FALLBACK_PRESETS[0]);
}

describe("Route E — 256-bin RGB/skin histogram, EXIF lens calibration & full-scope WebGL2 60fps", () => {
  it("requests fit pixels separately from the semantic mask and keeps legacy requests inline", async () => {
    const fetcher = vi.fn(async (_url: string, _init: RequestInit) =>
      new Response(JSON.stringify({ semantic_mask: null }), { status: 200 }),
    );
    globalThis.fetch = fetcher as typeof fetch;
    const recipe = makeBaseRecipe();
    const source = "D:/photos/portrait.jpg";
    await previewEdits(source, recipe, { includeSemanticMask: false });
    await fetchPreviewSemanticMask(source, recipe, "a".repeat(64));
    await previewEdits(source, recipe);
    expect(new URL(fetcher.mock.calls[0][0]).searchParams.get("include_semantic_mask")).toBe("false");
    expect(new URL(fetcher.mock.calls[1][0]).pathname).toBe("/edit/semantic-mask");
    expect(JSON.parse(String(fetcher.mock.calls[1][1].body))).toMatchObject({
      input_path: source,
      semantic_mask_key: "a".repeat(64),
    });
    expect(new URL(fetcher.mock.calls[2][0]).search).toBe("");
  });

  it("converts between normalized temperature and physical Kelvin scale accurately", () => {
    expect(relativeTempToKelvin(0)).toBe(5500);
    expect(formatKelvinLabel(0)).toBe("5500K");
    expect(kelvinToRelativeTemp(5500)).toBe(0);

    for (const targetK of [3800, 4600, 6500, 8200]) {
      const rel = kelvinToRelativeTemp(targetK);
      const roundTrip = relativeTempToKelvin(rel);
      expect(Math.abs(roundTrip - targetK)).toBeLessThanOrEqual(50);
    }
  });

  it("computes WebGL2 GPU deltas for 8-band HSL, 3-way Color Grading, and semantic-masked Subject/Background/Clothing", () => {
    const rendered = makeBaseRecipe();

    // 1) 8-band HSL change triggers GPU HSL delta without needing semantic mask
    const hslEdited = {
      ...rendered,
      adjustments: {
        ...rendered.adjustments,
        color: {
          ...rendered.adjustments.color,
          hsl: {
            ...rendered.adjustments.color.hsl,
            orange: { hue: -5, saturation: -0.2, lightness: 0.15, saturation_limit: 0.9 },
          },
        },
      },
    };
    const hslDelta = computeDarkroomGpuDelta(hslEdited, rendered);
    expect(hslDelta).not.toBeNull();
    expect(hslDelta!.hasHslDelta).toBe(true);
    expect(hslDelta!.needsSemanticMask).toBe(false);
    // orange is index 1 in HUE_ORDER
    expect(hslDelta!.globalHslDelta[4]).toBeCloseTo(-5, 3);
    expect(hslDelta!.globalHslDelta[5]).toBeCloseTo(-0.2, 3);
    expect(hslDelta!.globalHslDelta[6]).toBeCloseTo(0.15, 3);

    // 2) 3-way Color Grading change triggers GPU grading delta
    const cg = defaultColorGrading();
    const cgEdited = {
      ...rendered,
      adjustments: {
        ...rendered.adjustments,
        color_grading: {
          ...cg,
          shadows: { hue: 215, saturation: 28, luminance: -10 },
          highlights: { hue: 40, saturation: 20, luminance: 5 },
        },
      },
    };
    const cgDelta = computeDarkroomGpuDelta(cgEdited, rendered);
    expect(cgDelta).not.toBeNull();
    expect(cgDelta!.hasColorGradingDelta).toBe(true);
    expect(cgDelta!.newGrading.shadows[0]).toBeLessThan(0);

    // 3) Subject exposure change returns null when semantic mask is missing, and populates Row 1 LUT when ready
    const subjEdited = {
      ...rendered,
      adjustments: {
        ...rendered.adjustments,
        subject: { ...rendered.adjustments.subject, exposure: 0.8 },
      },
    };
    expect(computeDarkroomGpuDelta(subjEdited, rendered, { hasSemanticMask: false })).toBeNull();

    const subjDelta = computeDarkroomGpuDelta(subjEdited, rendered, { hasSemanticMask: true });
    expect(subjDelta).not.toBeNull();
    expect(subjDelta!.hasSubjectDelta).toBe(true);
    expect(subjDelta!.needsSemanticMask).toBe(true);
    // Row 0 (global) midtone stays identity (128); Row 1 (subject) midtone brightens (> 128)
    expect(subjDelta!.lutRgba256x4[128 * 4]).toBe(128);
    expect(subjDelta!.lutRgba256x4[256 * 4 + 128 * 4]).toBeGreaterThan(138);

    // 4) Non-GPU spatial adjustments (detail.clarity / dehaze) must safely return null
    const dehazeEdited = {
      ...rendered,
      adjustments: { ...rendered.adjustments, dehaze: 25 },
    };
    expect(computeDarkroomGpuDelta(dehazeEdited, rendered, { hasSemanticMask: true })).toBeNull();
  });

  it("renders 256-bin RGB histogram SVG, portrait skin-tone anchor, and EXIF shooting bar", () => {
    const histRgb: RgbHistogram256 = {
      r: Array.from({ length: 256 }, (_, i) => (i === 180 ? 500 : 10)),
      g: Array.from({ length: 256 }, (_, i) => (i === 150 ? 480 : 10)),
      b: Array.from({ length: 256 }, (_, i) => (i === 120 ? 460 : 10)),
      l: Array.from({ length: 256 }, (_, i) => (i === 160 ? 490 : 10)),
      highlight_clip_pct: 2.3,
      shadow_clip_pct: 0.4,
      skin_luma_pct: 68.5,
      skin_hue_deg: 21.0,
    };
    const exif: PhotoExifSummary = {
      camera_make: "Sony",
      camera_model: "ILCE-7M4",
      lens_model: "FE 85mm F1.4 GM",
      focal_length_mm: 85,
      focal_length_35mm: 85,
      aperture_f: 1.4,
      shutter_display: "1/500s",
      iso: 100,
      captured_at: null,
      display_line: "Sony ILCE-7M4 · FE 85mm F1.4 GM · 85mm · f/1.4 · 1/500s · ISO 100",
    };

    const html = renderToStaticMarkup(
      <DarkroomHistogram histogramRgb={histRgb} exif={exif} />,
    );
    expect(html).toContain("256 级 RGB 三通道叠加直方图");
    expect(html).toContain("hist-ch-r");
    expect(html).toContain("hist-ch-g");
    expect(html).toContain("hist-ch-b");
    expect(html).toContain("hist-skin-needle");
    expect(html).toContain("肤色 L 69%");
    expect(html).toContain("标准暖肤");
    expect(html).toContain("Sony ILCE-7M4 · FE 85mm F1.4 GM");
  });

  it("renders Kelvin readout on temperature slider and EXIF Auto Lens Calibration control in DarkroomTonePanel", async () => {
    const recipe = makeBaseRecipe();
    const lensProfile: LensProfileMatch = {
      matched: true,
      profile_name: "Sony FE 85mm F1.4 GM",
      match_kind: "exact",
      lens_distortion: -5,
      vignette_amount: 26,
      vignette_midpoint: 55,
      vignette_feather: 72,
      purple_defringe: 28,
      green_defringe: 14,
    };
    const html = renderToStaticMarkup(
      <DarkroomTonePanel
        recipe={recipe}
        presetDefaults={recipe}
        scope="color"
        previewReady={true}
        wbEyedropperActive={false}
        autoLensProfile={lensProfile}
        inputPath="D:\\photos\\portrait.arw"
        acceleration={null}
        onChange={vi.fn()}
        updateColor={vi.fn()}
        updateFraming={vi.fn()}
      />,
    );

    expect(html).toContain("色温 (5500K)");
    expect(html).toContain("EXIF 自动镜头校正");
    expect(html).toContain("Sony FE 85mm F1.4 GM");

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({ exif: { display_line: "Sony" }, profile: lensProfile }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const apiResult = await fetchAutoLensProfile("D:\\photos\\portrait.arw");
    expect(apiResult.profile.profile_name).toBe("Sony FE 85mm F1.4 GM");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain("/api/edit/lens-profile");
    expect(init.method).toBe("POST");
  });
});

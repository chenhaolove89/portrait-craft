import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PresetLibrary } from "../components/PresetLibrary";
import { installFoundationModels } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { fromPreset } from "./recipes";
import { isLikelyXmpPreset, parseXmpPresetToRecipe } from "./xmpPresetImporter";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

function makeBaseRecipe() {
  return fromPreset(FALLBACK_PRESETS[0]);
}

const SAMPLE_LR_ATTR_XMP = `<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
      crs:PresetType="Normal"
      crs:Exposure2012="+0.65"
      crs:Contrast2012="+18"
      crs:Highlights2012="-35"
      crs:Shadows2012="+28"
      crs:Whites2012="+12"
      crs:Blacks2012="-10"
      crs:Temperature="6500"
      crs:Tint="+12"
      crs:Vibrance="+22"
      crs:Saturation="-8"
      crs:Clarity2012="+14"
      crs:Texture="+10"
      crs:Sharpness="55"
      crs:LuminanceSmoothing="20"
      crs:GrainAmount="15"
      crs:Dehaze="+18"
      crs:PostCropVignetteAmount="-24"
      crs:PostCropVignetteMidpoint="45"
      crs:PostCropVignetteFeather="65"
      crs:HueAdjustmentOrange="-10"
      crs:SaturationAdjustmentOrange="-15"
      crs:LuminanceAdjustmentOrange="+12"
      crs:HueAdjustmentBlue="+20"
      crs:ColorGradeShadowHue="215"
      crs:ColorGradeShadowSat="25"
      crs:ColorGradeShadowLum="-8"
      crs:ColorGradeHighlightHue="42"
      crs:ColorGradeHighlightSat="18"
      crs:ColorGradeBlending="60"
      crs:RedHue="+8"
      crs:BlueSaturation="-12">
      <crs:Name>
        <rdf:Alt>
          <rdf:li xml:lang="x-default">日系胶片清透人像</rdf:li>
        </rdf:Alt>
      </crs:Name>
      <crs:Group>
        <rdf:Alt>
          <rdf:li xml:lang="x-default">胶片美学</rdf:li>
        </rdf:Alt>
      </crs:Group>
      <crs:ToneCurvePV2012>
        <rdf:Seq>
          <rdf:li>0, 18</rdf:li>
          <rdf:li>128, 138</rdf:li>
          <rdf:li>255, 248</rdf:li>
        </rdf:Seq>
      </crs:ToneCurvePV2012>
      <crs:ToneCurvePV2012Blue>
        <rdf:Seq>
          <rdf:li>0, 12</rdf:li>
          <rdf:li>255, 240</rdf:li>
        </rdf:Seq>
      </crs:ToneCurvePV2012Blue>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>`;

const SAMPLE_ACR_ELEMENT_XMP = `<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
      <crs:Exposure2012>-0.40</crs:Exposure2012>
      <crs:IncrementalTemperature>-25</crs:IncrementalTemperature>
      <crs:IncrementalTint>+8</crs:IncrementalTint>
      <crs:SplitToningShadowHue>210</crs:SplitToningShadowHue>
      <crs:SplitToningShadowSaturation>30</crs:SplitToningShadowSaturation>
      <crs:SplitToningBalance>-15</crs:SplitToningBalance>
      <crs:ParametricDarks>-20</crs:ParametricDarks>
      <crs:ParametricLights>+15</crs:ParametricLights>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>`;

describe("Route D — Lightroom XMP importer & Foundation Model installer", () => {
  it("detects XMP preset files by extension or XML namespace", () => {
    expect(isLikelyXmpPreset("{}", "film.xmp")).toBe(true);
    expect(isLikelyXmpPreset(SAMPLE_LR_ATTR_XMP, "unknown.xml")).toBe(true);
    expect(isLikelyXmpPreset('{"presets": []}', "bundle.json")).toBe(false);
  });

  it("parses attribute-style Lightroom Classic XMP with full tone, curves, HSL, grading & calibration", () => {
    const base = makeBaseRecipe();
    const parsed = parseXmpPresetToRecipe(SAMPLE_LR_ATTR_XMP, base, "fallback.xmp");

    expect(parsed.name).toBe("日系胶片清透人像");
    expect(parsed.category).toBe("胶片美学");
    expect(parsed.mappedFields.length).toBeGreaterThan(15);

    const adj = parsed.recipe.adjustments;
    expect(adj.color.exposure).toBeCloseTo(0.65, 3);
    expect(adj.color.contrast).toBeCloseTo(0.18, 3);
    expect(adj.color.highlights).toBeCloseTo(-0.35, 3);
    expect(adj.color.shadows).toBeCloseTo(0.28, 3);
    expect(adj.color.whites).toBeCloseTo(0.12, 3);
    expect(adj.color.blacks).toBeCloseTo(-0.1, 3);
    // 6500K is warmer than 5500K daylight reference
    expect(adj.color.temperature).toBeGreaterThan(0.15);
    expect(adj.color.temperature).toBeLessThan(0.5);
    expect(adj.color.tint).toBeCloseTo(0.12, 3);
    expect(adj.color.vibrance).toBeCloseTo(0.22, 3);
    expect(adj.color.saturation).toBeCloseTo(-0.08, 3);

    // 5-point luma and blue channel curves resampled from XMP points
    expect(adj.color.curve[0]).toBeCloseTo(18 / 255, 3);
    expect(adj.color.curve[2]).toBeGreaterThan(0.52);
    expect(adj.color.curve[4]).toBeCloseTo(248 / 255, 3);
    expect(adj.color.curve_blue?.[0]).toBeCloseTo(12 / 255, 3);
    expect(adj.color.curve_blue?.[4]).toBeCloseTo(240 / 255, 3);

    // 8-band HSL
    expect(adj.color.hsl.orange?.hue).toBeCloseTo(-4.5, 3);
    expect(adj.color.hsl.orange?.saturation).toBeCloseTo(-0.15, 3);
    expect(adj.color.hsl.orange?.lightness).toBeCloseTo(0.12, 3);
    expect(adj.color.hsl.blue?.hue).toBeCloseTo(9, 3);

    // Color Grading wheels
    expect(adj.color_grading?.shadows.hue).toBe(215);
    expect(adj.color_grading?.shadows.saturation).toBe(25);
    expect(adj.color_grading?.shadows.luminance).toBe(-8);
    expect(adj.color_grading?.highlights.hue).toBe(42);
    expect(adj.color_grading?.blending).toBe(60);

    // Detail, Dehaze, Vignette & Camera Calibration
    expect(adj.detail.clarity).toBeCloseTo(0.19, 3);
    expect(adj.detail.sharpening).toBeCloseTo(0.3, 3);
    expect(adj.detail.noise_reduction).toBeCloseTo(0.2, 3);
    expect(adj.detail.grain).toBeCloseTo(0.15, 3);
    expect(adj.dehaze).toBe(18);
    expect(adj.vignette_amount).toBe(-24);
    expect(adj.vignette_midpoint).toBe(45);
    expect(adj.vignette_feather).toBe(65);
    expect(adj.camera_calibration?.red_hue).toBe(8);
    expect(adj.camera_calibration?.blue_saturation).toBe(-12);
  });

  it("parses element-style ACR XMP with incremental WB, legacy SplitToning & parametric curves", () => {
    const base = makeBaseRecipe();
    const parsed = parseXmpPresetToRecipe(SAMPLE_ACR_ELEMENT_XMP, base, "C:\\presets\\CoolStudio.xmp");

    expect(parsed.name).toBe("CoolStudio");
    expect(parsed.category).toBe("Lightroom 导入");
    expect(parsed.recipe.adjustments.color.exposure).toBeCloseTo(-0.4, 3);
    expect(parsed.recipe.adjustments.color.temperature).toBeCloseTo(-0.25, 3);
    expect(parsed.recipe.adjustments.color.tint).toBeCloseTo(0.08, 3);
    expect(parsed.recipe.adjustments.color_grading?.shadows.hue).toBe(210);
    expect(parsed.recipe.adjustments.color_grading?.shadows.saturation).toBe(30);
    expect(parsed.recipe.adjustments.color_grading?.balance).toBe(-15);
    // ParametricDarks=-20 lowers shadow quarter, ParametricLights=+15 lifts highlight quarter
    expect(parsed.recipe.adjustments.color.curve[1]).toBeLessThan(0.25);
    expect(parsed.recipe.adjustments.color.curve[3]).toBeGreaterThan(0.75);
  });

  it("throws descriptive Chinese error for empty or non-Camera-Raw XML", () => {
    const base = makeBaseRecipe();
    expect(() => parseXmpPresetToRecipe("", base)).toThrow("为空");
    expect(() => parseXmpPresetToRecipe("<root><hello>world</hello></root>", base)).toThrow(
      "Lightroom / Camera Raw",
    );
  });

  it("renders PresetLibrary file picker accepting both .json and .xmp", () => {
    const html = renderToStaticMarkup(
      <PresetLibrary recipe={makeBaseRecipe()} onApply={vi.fn()} />,
    );
    expect(html).toContain(".xmp");
    expect(html).toContain("导入 (.json / .xmp)");
  });

  it("calls POST /api/models/install-foundation from installFoundationModels client", async () => {
    const fetchMock = vi.fn().mockImplementation(() =>
      Promise.resolve(
        new Response(
          JSON.stringify({
            all_installed: true,
            target_dir: "C:\\models",
            total_size_bytes: 25770035,
            models: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const res = await installFoundationModels();
    expect(res.all_installed).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain("/api/models/install-foundation");
    expect(url).not.toContain("force=true");
    expect(init.method).toBe("POST");

    await installFoundationModels(true);
    const [urlForce] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(urlForce).toContain("/api/models/install-foundation?force=true");
  });
});

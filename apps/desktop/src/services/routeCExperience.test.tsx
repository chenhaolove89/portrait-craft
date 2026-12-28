import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_ID_PHOTO_SPECS,
  DEFAULT_PRINT_SHEETS,
  IdPhotoPanel,
  estimateSheetLayout,
} from "../components/IdPhotoPanel";
import { WebglDarkroomCanvas } from "../components/WebglDarkroomCanvas";
import { autoFrameIdPhoto, exportIdPhotoSheet, fetchIdPhotoSpecs } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { fromPreset } from "./recipes";
import { computeDarkroomGpuDelta, createWebglDarkroomRenderer } from "./webglDarkroom";
import { needsBackendRetouchPreview } from "./retouchPreview";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

function makeBaseRecipe() {
  return fromPreset(FALLBACK_PRESETS[0]);
}

describe("Route C — WebGL2 60fps darkroom preview & ID photo print suite", () => {
  it("returns null GPU delta when rendered recipe is null, identical, or framing/preset changed", () => {
    const base = makeBaseRecipe();
    expect(computeDarkroomGpuDelta(base, null)).toBeNull();
    expect(computeDarkroomGpuDelta(base, base)).toBeNull();

    const differentPreset = { ...base, preset: "commercial_portrait" };
    expect(computeDarkroomGpuDelta(differentPreset, base)).toBeNull();

    const differentFraming = {
      ...base,
      adjustments: {
        ...base.adjustments,
        color: { ...base.adjustments.color, exposure: 0.45 },
        framing: {
          ...base.adjustments.framing,
          crop_box: [0.1, 0.1, 0.9, 0.9] as [number, number, number, number],
        },
      },
    };
    expect(computeDarkroomGpuDelta(differentFraming, base)).toBeNull();
  });

  it("computes monotonic Tone LUT and WB/Saturation/Vignette deltas for live darkroom slider drags", () => {
    const rendered = makeBaseRecipe();
    const brighter = {
      ...rendered,
      adjustments: {
        ...rendered.adjustments,
        vignette_amount: -25,
        color: {
          ...rendered.adjustments.color,
          exposure: rendered.adjustments.color.exposure + 0.65,
          temperature: rendered.adjustments.color.temperature + 0.25,
          tint: rendered.adjustments.color.tint - 0.1,
          vibrance: rendered.adjustments.color.vibrance + 0.3,
        },
      },
    };
    const cleaned = { ...brighter, adjustments: { ...brighter.adjustments, cleanup_id: "b".repeat(64) } };
    expect(computeDarkroomGpuDelta(cleaned, rendered)).toBeNull();
    expect(computeDarkroomGpuDelta(rendered, cleaned)).toBeNull();
    const deltaUp = computeDarkroomGpuDelta(brighter, rendered);
    expect(deltaUp).not.toBeNull();
    expect(deltaUp!.hasToneDelta).toBe(true);
    expect(deltaUp!.hasWbDelta).toBe(true);
    expect(deltaUp!.hasSatDelta).toBe(true);
    expect(deltaUp!.hasVignetteDelta).toBe(true);
    expect(deltaUp!.dTemp).toBeCloseTo(0.25, 4);
    expect(deltaUp!.dTint).toBeCloseTo(-0.1, 4);

    // Midtone L*=50 (index 128) must brighten when exposure increases
    expect(deltaUp!.lutRgba256[128 * 4]).toBeGreaterThan(128);
    // LUT must stay monotonically non-decreasing
    for (let i = 1; i < 256; i += 1) {
      expect(deltaUp!.lutRgba256[i * 4]).toBeGreaterThanOrEqual(deltaUp!.lutRgba256[(i - 1) * 4]);
    }

    const darker = {
      ...rendered,
      adjustments: {
        ...rendered.adjustments,
        color: {
          ...rendered.adjustments.color,
          exposure: rendered.adjustments.color.exposure - 0.65,
        },
      },
    };
    const deltaDown = computeDarkroomGpuDelta(darker, rendered);
    expect(deltaDown).not.toBeNull();
    expect(deltaDown!.lutRgba256[128 * 4]).toBeLessThan(128);
  });

  it.each([
    "blemish_removal", "freckle_reduction", "mole_removal", "eye_bag_removal",
    "nasolabial_fold", "neck_wrinkle_removal", "body_skin_tone", "clothing_lint_removal",
  ])("uses the fit renderer instead of a global skin approximation for %s", (key) => {
    const base = makeBaseRecipe();
    const rendered = { ...base, strength_overrides: { ...base.strength_overrides, [key]: 0 } };
    const next = { ...base, strength_overrides: { ...base.strength_overrides, [key]: 0.2 } };
    expect(needsBackendRetouchPreview(next, rendered)).toBe(true);
    expect(needsBackendRetouchPreview(rendered, next)).toBe(true);
    for (const hasSemanticMask of [true, false]) {
      expect(computeDarkroomGpuDelta(next, rendered, { hasBeforeImage: true, hasSemanticMask })).toBeNull();
    }
  });

  it("enables 60fps GPU live retouch blending for skin smoothing/neutral gray/whitening while blocking geometry reshape", () => {
    const base = makeBaseRecipe();
    const rendered = {
      ...base,
      strength_overrides: {
        ...base.strength_overrides,
        skin_smoothing: 0.45,
        neutral_gray: 0.35,
        skin_whitening: 0.15,
      },
    };

    // Increasing smoothing & whitening enables bilateral smoothLift + whitenLift
    const stronger = {
      ...rendered,
      strength_overrides: {
        ...rendered.strength_overrides,
        skin_smoothing: 0.85,
        neutral_gray: 0.65,
        skin_whitening: 0.45,
      },
    };
    expect(needsBackendRetouchPreview(stronger, rendered)).toBe(false);
    const upDelta = computeDarkroomGpuDelta(stronger, rendered, {
      hasBeforeImage: true,
      hasSemanticMask: true,
    });
    expect(upDelta).not.toBeNull();
    expect(upDelta!.retouchDelta).not.toBeNull();
    expect(upDelta!.retouchDelta!.smoothLift).toBeGreaterThan(0.2);
    expect(upDelta!.retouchDelta!.blendFactor).toBeGreaterThan(1.0);
    expect(upDelta!.retouchDelta!.whitenLift).toBeCloseTo(0.3, 4);
    expect(upDelta!.retouchDelta!.useSemanticMask).toBe(true);

    // Decreasing smoothing pulls blendFactor < 1.0 when before frame is ready, otherwise falls back safely
    const softer = {
      ...rendered,
      strength_overrides: {
        ...rendered.strength_overrides,
        skin_smoothing: 0.05,
        neutral_gray: 0.05,
      },
    };
    expect(computeDarkroomGpuDelta(softer, rendered, { hasBeforeImage: false })).toBeNull();
    const downDelta = computeDarkroomGpuDelta(softer, rendered, { hasBeforeImage: true });
    expect(downDelta).not.toBeNull();
    expect(downDelta!.needsBeforeImage).toBe(true);
    expect(downDelta!.retouchDelta!.blendFactor).toBeLessThan(1.0);
    expect(downDelta!.retouchDelta!.smoothLift).toBe(0);
    const cleaned = { ...rendered.adjustments, cleanup_id: "a".repeat(64) };
    expect(computeDarkroomGpuDelta(
      { ...softer, adjustments: cleaned }, { ...rendered, adjustments: cleaned }, { hasBeforeImage: true },
    )).toBeNull();

    // Geometric face/body reshape or boolean toggle MUST still fall back to authoritative backend
    const jawEdited = {
      ...rendered,
      strength_overrides: { ...rendered.strength_overrides, jaw_slim: 0.4 },
    };
    expect(computeDarkroomGpuDelta(jawEdited, rendered, { hasBeforeImage: true })).toBeNull();

    const flagEdited = {
      ...rendered,
      strength_overrides: { ...rendered.strength_overrides, allow_liquify: true },
    };
    expect(computeDarkroomGpuDelta(flagEdited, rendered, { hasBeforeImage: true })).toBeNull();
  });

  it("gracefully degrades WebGL2 renderer and canvas when WebGL2 context is unavailable", () => {
    const fakeCanvas = {
      getContext: vi.fn(() => null),
    } as unknown as HTMLCanvasElement;
    expect(createWebglDarkroomRenderer(fakeCanvas)).toBeNull();

    const throwingCanvas = {
      getContext: vi.fn(() => {
        throw new Error("WebGL2 unavailable");
      }),
    } as unknown as HTMLCanvasElement;
    expect(createWebglDarkroomRenderer(throwingCanvas)).toBeNull();

    const base = makeBaseRecipe();
    const edited = {
      ...base,
      adjustments: {
        ...base.adjustments,
        color: { ...base.adjustments.color, exposure: base.adjustments.color.exposure + 0.5 },
      },
    };
    const delta = computeDarkroomGpuDelta(edited, base);
    const html = renderToStaticMarkup(
      <WebglDarkroomCanvas baseSrc="data:image/jpeg;base64,abc" delta={delta} />,
    );
    expect(html).toContain('data-webgl-darkroom="idle"');
  });

  it("renders all standard ID photo specs, backdrop chips, and 6-inch sheet capacity preview", () => {
    const oneInch = DEFAULT_ID_PHOTO_SPECS.find((s) => s.id === "one_inch")!;
    const sheet6 = DEFAULT_PRINT_SHEETS.find((s) => s.id === "6_inch")!;
    const estimated = estimateSheetLayout(oneInch, sheet6);
    expect(estimated.count).toBeGreaterThanOrEqual(8);
    expect(estimated.columns * estimated.rows).toBe(estimated.count);

    const html = renderToStaticMarkup(
      <IdPhotoPanel
        recipe={makeBaseRecipe()}
        inputPath="D:\\photos\\portrait.jpg"
        outputDir="D:\\exports"
        previewReady={true}
        onChange={vi.fn()}
        onNotice={vi.fn()}
      />,
    );

    expect(html).toContain('aria-label="证件照规格"');
    expect(html).toContain("标准一寸");
    expect(html).toContain("标准二寸");
    expect(html).toContain("中国护照签证");
    expect(html).toContain("居民身份证");
    expect(html).toContain("美国签证");
    expect(html).toContain("职场形象照");
    expect(html).toContain("智能瞳孔构图");
    expect(html).toContain("导出 300DPI 证件照 + 冲印排版");
    expect(html).toContain("冲印裁切引导线");
    expect(html).toContain("原背景");
  });

  it("sends well-formed client requests for ID photo specs, smart auto-frame, and 300 DPI sheet export", async () => {
    const calls: Array<{ url: string; method: string; body?: string }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      calls.push({ url, method, body: typeof init?.body === "string" ? init.body : undefined });

      if (url.includes("/api/id-photo/specs")) {
        return new Response(
          JSON.stringify({
            specs: DEFAULT_ID_PHOTO_SPECS,
            sheets: DEFAULT_PRINT_SHEETS,
            backdrops: [{ id: "blue", name: "政务浅蓝", hex: "#438EDB" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/id-photo/auto-frame")) {
        return new Response(
          JSON.stringify({
            spec: DEFAULT_ID_PHOTO_SPECS[0],
            framing: {
              aspect_ratio: "free",
              rotation: 0,
              flip_horizontal: false,
              flip_vertical: false,
              straighten_angle: -2.4,
              perspective_horizontal: 0,
              perspective_vertical: 0,
              lens_distortion: 0,
              crop_box: [0.15, 0.08, 0.85, 0.92],
            },
            backdrop: {
              cleanup_strength: 0.35,
              replace_mode: "solid",
              replace_color: "#438EDB",
              gradient_edge_darken: 0.25,
              decontaminate_edges: 0.75,
              edge_match_strength: 0.32,
            },
            face_detected: true,
            straighten_angle: -2.4,
            eye_center_norm: [0.5, 0.43],
            notes: "已按标准一寸完成智能瞳孔构图",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/id-photo/export-sheet")) {
        return new Response(
          JSON.stringify({
            spec: DEFAULT_ID_PHOTO_SPECS[0],
            layout: {
              sheet_id: "6_inch",
              sheet_name: "六寸冲印相纸 (4R)",
              canvas_width_px: 1800,
              canvas_height_px: 1200,
              columns: 5,
              rows: 2,
              photo_count: 10,
              dpi: 300,
            },
            single_output_path: "D:\\exports\\portrait_one_inch_300dpi.jpg",
            sheet_output_path: "D:\\exports\\portrait_one_inch_6_inch_sheet_300dpi.jpg",
            sheet_preview: "data:image/jpeg;base64,mockpreview",
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    }) as typeof fetch;

    const catalog = await fetchIdPhotoSpecs();
    expect(catalog.specs).toHaveLength(8);
    expect(catalog.sheets).toHaveLength(2);

    const framed = await autoFrameIdPhoto({
      input_path: "D:\\photos\\portrait.jpg",
      spec_id: "one_inch",
      auto_straighten: true,
      backdrop_color: "#438EDB",
    });
    expect(framed.framing.straighten_angle).toBe(-2.4);
    expect(framed.backdrop?.replace_color).toBe("#438EDB");

    const exported = await exportIdPhotoSheet({
      input_path: "D:\\photos\\portrait.jpg",
      output_dir: "D:\\exports",
      recipe: makeBaseRecipe(),
      spec_id: "one_inch",
      sheet_id: "6_inch",
      cut_guides: true,
      export_format: "jpg",
    });
    expect(exported.layout.photo_count).toBe(10);
    expect(exported.layout.dpi).toBe(300);

    expect(calls).toHaveLength(3);
    expect(calls[1].url).toContain("/api/id-photo/auto-frame");
    expect(JSON.parse(calls[1].body ?? "{}")).toMatchObject({
      input_path: "D:\\photos\\portrait.jpg",
      spec_id: "one_inch",
      backdrop_color: "#438EDB",
    });
    expect(calls[2].url).toContain("/api/id-photo/export-sheet");
    expect(JSON.parse(calls[2].body ?? "{}")).toMatchObject({
      input_path: "D:\\photos\\portrait.jpg",
      output_dir: "D:\\exports",
      spec_id: "one_inch",
      sheet_id: "6_inch",
      cut_guides: true,
      export_format: "jpg",
    });
  });

  it("hardens WebGL2 renderer with preserveDrawingBuffer, D3D11 safePow/NaN guards, and gl.getError fallback", async () => {
    const { CenterViewport } = await import("../components/CenterViewport");
    let capturedCtxOpts: Record<string, unknown> | undefined;
    let capturedFragSource = "";
    let injectedError = 0;

    const fakeGl = {
      VERTEX_SHADER: 35633,
      FRAGMENT_SHADER: 35632,
      COMPILE_STATUS: 35713,
      LINK_STATUS: 35714,
      ARRAY_BUFFER: 34962,
      STATIC_DRAW: 35044,
      FLOAT: 5126,
      TEXTURE_2D: 3553,
      TEXTURE_3D: 32879,
      TEXTURE_MIN_FILTER: 10241,
      TEXTURE_MAG_FILTER: 10240,
      TEXTURE_WRAP_S: 10242,
      TEXTURE_WRAP_T: 10243,
      TEXTURE_WRAP_R: 32882,
      LINEAR: 9729,
      NEAREST: 9728,
      CLAMP_TO_EDGE: 33071,
      RGBA: 6408,
      UNSIGNED_BYTE: 5121,
      TEXTURE0: 33984,
      TEXTURE1: 33985,
      TEXTURE2: 33986,
      TEXTURE3: 33987,
      TEXTURE4: 33988,
      TEXTURE5: 33989,
      TEXTURE6: 33990,
      UNPACK_FLIP_Y_WEBGL: 37440,
      UNPACK_ALIGNMENT: 3317,
      TRIANGLE_STRIP: 5,
      NO_ERROR: 0,
      createShader: vi.fn((type: number) => ({ type })),
      shaderSource: vi.fn((shader: { type: number }, src: string) => {
        if (shader.type === 35632) capturedFragSource = src;
      }),
      compileShader: vi.fn(),
      getShaderParameter: vi.fn(() => true),
      deleteShader: vi.fn(),
      createProgram: vi.fn(() => ({})),
      attachShader: vi.fn(),
      linkProgram: vi.fn(),
      getProgramParameter: vi.fn(() => true),
      deleteProgram: vi.fn(),
      createVertexArray: vi.fn(() => ({})),
      bindVertexArray: vi.fn(),
      deleteVertexArray: vi.fn(),
      createBuffer: vi.fn(() => ({})),
      bindBuffer: vi.fn(),
      bufferData: vi.fn(),
      deleteBuffer: vi.fn(),
      getAttribLocation: vi.fn(() => 0),
      enableVertexAttribArray: vi.fn(),
      vertexAttribPointer: vi.fn(),
      createTexture: vi.fn(() => ({})),
      bindTexture: vi.fn(),
      deleteTexture: vi.fn(),
      activeTexture: vi.fn(),
      texParameteri: vi.fn(),
      texImage2D: vi.fn(),
      texImage3D: vi.fn(),
      pixelStorei: vi.fn(),
      getUniformLocation: vi.fn(() => ({})),
      viewport: vi.fn(),
      useProgram: vi.fn(),
      uniform1i: vi.fn(),
      uniform1f: vi.fn(),
      uniform2f: vi.fn(),
      uniform3f: vi.fn(),
      uniform4f: vi.fn(),
      uniform3fv: vi.fn(),
      uniform4fv: vi.fn(),
      uniformMatrix3fv: vi.fn(),
      drawArrays: vi.fn(),
      isContextLost: vi.fn(() => false),
      getError: vi.fn(() => {
        const err = injectedError;
        injectedError = 0;
        return err;
      }),
    };

    const fakeCanvas = {
      width: 0,
      height: 0,
      getContext: vi.fn((_kind: string, opts?: Record<string, unknown>) => {
        capturedCtxOpts = opts;
        return fakeGl;
      }),
    } as unknown as HTMLCanvasElement;

    const renderer = createWebglDarkroomRenderer(fakeCanvas);
    expect(renderer).not.toBeNull();
    expect(capturedCtxOpts?.preserveDrawingBuffer).toBe(true);
    expect(capturedFragSource).toContain("safePow3");
    expect(capturedFragSource).toContain("isnan(rgb.r)");

    const base = makeBaseRecipe();
    const edited = {
      ...base,
      adjustments: {
        ...base.adjustments,
        color: { ...base.adjustments.color, exposure: base.adjustments.color.exposure + 0.4 },
      },
    };
    const delta = computeDarkroomGpuDelta(edited, base)!;
    expect(renderer!.uploadBaseImage({} as TexImageSource, 640, 480)).toBe(true);
    expect(renderer!.render(delta)).toBe(true);

    // Simulate a WebGL driver error during drawArrays (e.g. D3D11 INVALID_OPERATION = 0x0502)
    fakeGl.drawArrays.mockImplementationOnce(() => {
      injectedError = 0x0502;
    });
    expect(renderer!.render(delta)).toBe(false);
    renderer!.dispose();

    // Base preview <img> in CenterViewport must use crossOrigin="anonymous" to match WebglDarkroomCanvas
    const viewportHtml = renderToStaticMarkup(
      <CenterViewport
        sourcePath="D:\\photos\\portrait.jpg"
        fitPreview={{
          before: "http://127.0.0.1:8765/api/preview/frame/before1",
          after: "http://127.0.0.1:8765/api/preview/frame/after1",
          faces: 1,
          bodies: 1,
          body_face_indices: [0],
          clothing_coverage: 0.25,
          clothing_mask: null,
          source_size: [800, 1200],
          framed_size: [800, 1200],
          histogram: [],
          face_regions: [],
        }}
        editPreview={null}
        renderedFraming={base.adjustments.framing}
        recipe={edited}
        renderedRecipe={base}
        previewError="Backend failed"
        previewBusy={false}
        previewCurrent={false}
        previewReady={false}
        livePreview={true}
        onLivePreview={vi.fn()}
        onPreview={vi.fn()}
        holdingBefore={false}
        onHoldingBefore={vi.fn()}
        panKeyActive={false}
        zoomMode="fit"
        onZoomMode={vi.fn()}
        onRequestRoi={vi.fn()}
        onDropFiles={vi.fn()}
        showClothingMask={false}
        repairEditor={{
          tool: null,
          brush: { mode: "paint", size: 0.04, feather: 0.5, flow: 1 },
          cloneSource: null,
          showMask: false,
        }}
        onRepairStroke={vi.fn()}
        onPickCloneSource={vi.fn()}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: false,
          brushRefine: false,
          colorRangePicker: false,
          brush: { mode: "paint", size: 0.08, feather: 0.6, flow: 1 },
        }}
        onLocalStroke={vi.fn()}
        selectedFace={null}
        onSelectFace={vi.fn()}
      />,
    );
    expect(viewportHtml).toContain('class="viewer-photo viewer-base-photo"');
    expect(viewportHtml).toContain('crossorigin="anonymous"');
    expect(viewportHtml).toContain('data-webgl-darkroom="idle"');
  });
});

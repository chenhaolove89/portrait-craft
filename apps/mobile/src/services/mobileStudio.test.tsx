import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import { CameraFolderDiffTracker } from "./cameraAutoImport";
import {
  buildBackendEditPayload,
  buildHomeRigHeaders,
  buildHomeTetherWsUrl,
  connectWithPairingCode,
  encodePairingCode,
  parsePairingCode,
} from "./homeRigClient";
import { MobileProjectStore } from "./mobileProjectStore";
import {
  decodeRawBufferLocally,
  formatRawExifBadge,
  isRawFilename,
} from "./rawLocalDecoder";
import {
  classifyVideoDevice,
  renderSimulatedZve10Frame,
  sortUvcDevicesFirst,
} from "./uvcCameraMonitor";
import {
  buildToneCurveLut,
  kelvinToRelativeTemp,
  MobileWebglRenderer,
  relativeTempToKelvin,
} from "./mobileWebgl";
import { parseLightroomXmp } from "./xmpMobile";
import {
  computeAdaptivePreviewMaxEdge,
  computeNormalizedRoiCropRect,
} from "./viewportAdaptive";
import {
  createDefaultColorRecipe,
  createDefaultPortraitStrengths,
  createDefaultReshapeStrengths,
  createDefaultSceneAiSettings,
} from "../types/mobile";

describe("Portrait Craft Mobile pairing & home rig client", () => {
  it("round-trips PCM1 pairing codes and rejects malformed strings", () => {
    const token = "home_workstation_token_1234567890abcdef";
    const code = encodePairingCode({
      v: 1,
      urls: ["http://192.168.1.25:8765/", "http://100.64.10.2:8765"],
      token,
      host: "Studio-RTX4090",
    });
    expect(code.startsWith("PCM1:")).toBe(true);

    const parsed = parsePairingCode(code);
    expect(parsed.v).toBe(1);
    expect(parsed.urls).toEqual(["http://192.168.1.25:8765", "http://100.64.10.2:8765"]);
    expect(parsed.token).toBe(token);
    expect(parsed.host).toBe("Studio-RTX4090");

    expect(() => parsePairingCode("INVALID:abc")).toThrow();
    expect(() => parsePairingCode("PCM1:!!!")).toThrow();
  });

  it("injects both Bearer and X-Review-Admin-Token headers", () => {
    const headers = buildHomeRigHeaders("secret_token_value", { "Content-Type": "application/json" });
    expect(headers.Authorization).toBe("Bearer secret_token_value");
    expect(headers["X-Review-Admin-Token"]).toBe("secret_token_value");
    expect(headers["Content-Type"]).toBe("application/json");
  });

  it("maps mobile recipe & portrait strengths into strict backend EditSettings payload", () => {
    const recipe = createDefaultColorRecipe();
    recipe.exposure = 0.5;
    recipe.vignette = -18;
    recipe.hsl.orange = { hue: 4, saturation: -0.1, lightness: 0.12 };

    const strengths = createDefaultPortraitStrengths();
    strengths.skin_smoothing = 0.25;
    strengths.backdrop_edge_extend = 0.4;

    const payload = buildBackendEditPayload(recipe, strengths, "cool_glow_portrait");
    expect(payload.preset).toBe("cool_glow_portrait");
    expect(payload.strength_overrides.skin_smoothing).toBe(0.25);
    expect("backdrop_edge_extend" in payload.strength_overrides).toBe(false);
    expect(payload.adjustments.vignette_amount).toBe(-18);
    expect((payload.adjustments.backdrop as { edge_extend: number }).edge_extend).toBe(0.4);

    // Enabling face/body reshape or high smoothing on a child_safe preset auto-upgrades to studio_portrait.
    const reshape = createDefaultReshapeStrengths();
    reshape.jaw_slim = 0.28;
    reshape.waist_slim = 0.22;
    const sceneAi = createDefaultSceneAiSettings();
    sceneAi.relightPreset = "soft_fill";
    sceneAi.relightStrength = 40;
    sceneAi.colorMatchRefPath = "D:/inbox/ref.jpg";
    sceneAi.repairs = [
      { kind: "heal", size: 0.03, feather: 0.5, flow: 0.85, points: [[0.5, 0.4]], engine: "auto" },
    ];
    const upgraded = buildBackendEditPayload(recipe, { ...strengths, skin_smoothing: 0.5 }, {
      backendPreset: "natural_family",
      reshape,
      sceneAi,
      perFaceOverrides: { 0: { skin_whitening: 0.4, backdrop_edge_extend: 0.5 } },
    });
    expect(upgraded.preset).toBe("studio_portrait");
    expect(upgraded.strength_overrides.allow_face_reshape).toBe(true);
    expect(upgraded.strength_overrides.allow_body_reshape).toBe(true);
    expect(upgraded.face_edits).toHaveLength(1);
    expect("backdrop_edge_extend" in upgraded.face_edits[0].overrides).toBe(false);
    expect((upgraded.adjustments.relight as { preset: string }).preset).toBe("soft_fill");
    expect((upgraded.adjustments.repairs as unknown[]).length).toBe(1);
    expect((upgraded.color_match as { reference_path: string }).reference_path).toBe("D:/inbox/ref.jpg");
  });

  it("adapts preview resolution to phone screen DPR and computes valid 1:1 ROI crop boxes", () => {
    const small = computeAdaptivePreviewMaxEdge(360, 640, 1.5);
    const phone = computeAdaptivePreviewMaxEdge(412, 915, 2.5);
    const tablet = computeAdaptivePreviewMaxEdge(1024, 1366, 2.0);
    expect(small).toBeGreaterThanOrEqual(768);
    expect(small).toBeLessThan(phone);
    expect(phone).toBeLessThanOrEqual(1600);
    expect(tablet).toBe(1600);

    expect(
      computeNormalizedRoiCropRect({
        zoom: 1.2,
        panX: 0,
        panY: 0,
        stageWidth: 400,
        stageHeight: 500,
        mediaWidth: 1200,
        mediaHeight: 900,
      }),
    ).toBeNull();

    const roi = computeNormalizedRoiCropRect({
      zoom: 2.5,
      panX: -40,
      panY: 30,
      stageWidth: 400,
      stageHeight: 500,
      mediaWidth: 1200,
      mediaHeight: 900,
    });
    expect(roi).not.toBeNull();
    expect(roi!.x).toBeGreaterThanOrEqual(0);
    expect(roi!.y).toBeGreaterThanOrEqual(0);
    expect(roi!.x + roi!.width).toBeLessThanOrEqual(1);
    expect(roi!.y + roi!.height).toBeLessThanOrEqual(1);
    expect(roi!.width).toBeLessThan(0.65);
  });

  it("fails over across candidate URLs in a PCM1 pairing code", async () => {
    const code = encodePairingCode({
      v: 1,
      urls: ["http://192.168.1.99:8765", "http://100.64.22.5:8765"],
      token: "fallback_secret_token_0123456789abcdef",
    });

    const mockFetch = vi.fn().mockImplementation((input: string | URL) => {
      const url = String(input);
      if (url.includes("192.168.1.99")) {
        return Promise.reject(new Error("EHOSTUNREACH"));
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            hostname: "Home-Rig",
            version: "0.2.0",
            gpu_name: "NVIDIA GeForce RTX 4080",
            vram_total_mb: 16384,
            effective_tier: "ultra",
            foundation_ready: true,
            mobile_inbox_dir: "D:/Workspace/_mobile_remote/inbox",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });

    const conn = await connectWithPairingCode(code, mockFetch as unknown as typeof fetch);
    expect(conn.connected).toBe(true);
    expect(conn.baseUrl).toBe("http://100.64.22.5:8765");
    expect(conn.nodeInfo?.gpu_name).toContain("RTX 4080");
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });
});

describe("Portrait Craft Mobile offline WebGL2 math & XMP importer", () => {
  it("converts Kelvin temperature bijectively across [2000K, 10000K]", () => {
    expect(relativeTempToKelvin(0)).toBe(5500);
    expect(relativeTempToKelvin(-1)).toBe(2000);
    expect(relativeTempToKelvin(1)).toBe(10000);

    for (const kelvin of [2500, 3800, 5500, 6800, 9200]) {
      const rel = kelvinToRelativeTemp(kelvin);
      expect(Math.abs(relativeTempToKelvin(rel) - kelvin)).toBeLessThanOrEqual(1);
    }
  });

  it("builds monotonic tone curve LUTs and degrades gracefully without WebGL2 context", () => {
    const neutral = createDefaultColorRecipe();
    const identityLut = buildToneCurveLut(neutral);
    expect(identityLut.length).toBe(256);
    expect(identityLut[0]).toBeCloseTo(0, 5);
    expect(identityLut[128]).toBeCloseTo(128 / 255, 5);
    expect(identityLut[255]).toBeCloseTo(1, 5);

    const graded = {
      ...neutral,
      exposure: 0.75,
      contrast: 0.35,
      shadows: 0.4,
      highlights: -0.35,
    };
    const gradedLut = buildToneCurveLut(graded);
    for (let i = 1; i < gradedLut.length; i++) {
      expect(gradedLut[i]).toBeGreaterThanOrEqual(gradedLut[i - 1]);
    }
    expect(gradedLut[128]).toBeGreaterThan(identityLut[128]);

    // Simulate headless / unsupported canvas without WebGL2 context.
    const fakeCanvas = {
      width: 100,
      height: 100,
      getContext: () => null,
    } as unknown as HTMLCanvasElement;
    const renderer = new MobileWebglRenderer(fakeCanvas);
    expect(renderer.isWebglReady).toBe(false);
    expect(renderer.render(graded, { focusPeaking: true, zebra: true })).toBe(false);
    renderer.dispose();
  });

  it("prioritizes Sony ZV-E10 and USB UVC devices ahead of built-in cameras", () => {
    const raw = [
      classifyVideoDevice({ deviceId: "cam-front", label: "Front Camera" }, 0),
      classifyVideoDevice({ deviceId: "uvc-hdmi", label: "USB3.0 HDMI Capture (MS2130)" }, 1),
      classifyVideoDevice({ deviceId: "sony-zve10", label: "Sony ZV-E10 (USB Video)" }, 2),
      classifyVideoDevice({ deviceId: "cam-back", label: "Back Triple Camera" }, 3),
    ];
    const sorted = sortUvcDevicesFirst(raw);
    expect(sorted[0].deviceId).toBe("sony-zve10");
    expect(sorted[0].isSonyCamera).toBe(true);
    expect(sorted[0].isExternalUvc).toBe(true);
    expect(sorted[1].deviceId).toBe("uvc-hdmi");
    expect(sorted[1].isExternalUvc).toBe(true);
    expect(sorted[2].isExternalUvc).toBe(false);
  });

  it("builds authenticated WebSocket URLs and handles simulated ZV-E10 frames safely", () => {
    const wsUrl = buildHomeTetherWsUrl(
      { baseUrl: "http://192.168.1.20:8765/", token: "tok+123" },
      "sess_01",
    );
    expect(wsUrl).toBe("ws://192.168.1.20:8765/ws/tether/sess_01?admin_token=tok%2B123");

    const wssUrl = buildHomeTetherWsUrl(
      { baseUrl: "https://home.example.ts.net", token: "abc" },
      "sess_02",
    );
    expect(wssUrl).toBe("wss://home.example.ts.net/ws/tether/sess_02?admin_token=abc");

    const headlessCanvas = {
      width: 320,
      height: 180,
      getContext: () => null,
    } as unknown as HTMLCanvasElement;
    expect(() => renderSimulatedZve10Frame(headlessCanvas, 1000)).not.toThrow();
  });

  it("parses Lightroom .xmp color, Kelvin temperature, vignette, and 8-band HSL", () => {
    const xmp = `
      <x:xmpmeta xmlns:x="adobe:ns:meta/">
        <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Exposure2012="+0.65"
            crs:Contrast2012="+20"
            crs:Highlights2012="-30"
            crs:Shadows2012="+40"
            crs:Temperature="6400"
            crs:Vibrance="+25"
            crs:PostCropVignetteAmount="-18"
            crs:HueAdjustmentOrange="-10"
            crs:LuminanceAdjustmentOrange="+20">
            <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Sunset Portrait</rdf:li></rdf:Alt></crs:Name>
          </rdf:Description>
        </rdf:RDF>
      </x:xmpmeta>
    `;
    const result = parseLightroomXmp(xmp);
    expect(result.name).toBe("Sunset Portrait");
    expect(result.color.exposure).toBeCloseTo(0.65, 3);
    expect(result.color.contrast).toBeCloseTo(0.2, 3);
    expect(result.color.highlights).toBeCloseTo(-0.3, 3);
    expect(result.color.shadows).toBeCloseTo(0.4, 3);
    expect(result.color.temperature).toBeGreaterThan(0.15);
    expect(result.color.vignette).toBe(-18);
    expect(result.color.hsl?.orange.lightness).toBeCloseTo(0.2, 3);
    expect(result.mappedFields).toContain("8色HSL");
  });
});

describe("Portrait Craft Mobile offline RAW decoder, auto-import & shoot projects", () => {
  function buildSyntheticSonyArwBuffer(): ArrayBuffer {
    // Minimal Little-Endian TIFF with IFD0 (Make, Model, Orientation, JPEG offset/len, ExifIFD) + ExifIFD (ISO).
    const fakeJpeg = new Uint8Array(256);
    fakeJpeg[0] = 0xff;
    fakeJpeg[1] = 0xd8;
    fakeJpeg[2] = 0xff;
    fakeJpeg[3] = 0xe0;
    fakeJpeg[254] = 0xff;
    fakeJpeg[255] = 0xd9;

    const totalSize = 1024;
    const buf = new ArrayBuffer(totalSize);
    const view = new DataView(buf);
    const bytes = new Uint8Array(buf);

    // TIFF header (II, 42, IFD0 at offset 8)
    bytes[0] = 0x49;
    bytes[1] = 0x49;
    view.setUint16(2, 42, true);
    view.setUint32(4, 8, true);

    const makeOffset = 200;
    const modelOffset = 220;
    const exifIfdOffset = 260;
    const jpegOffset = 400;

    const writeStr = (off: number, str: string) => {
      for (let i = 0; i < str.length; i++) bytes[off + i] = str.charCodeAt(i);
      bytes[off + str.length] = 0;
    };
    writeStr(makeOffset, "SONY");
    writeStr(modelOffset, "ZV-E10");
    bytes.set(fakeJpeg, jpegOffset);

    // IFD0: 6 entries at offset 8
    const writeEntry = (pos: number, tag: number, type: number, count: number, value: number) => {
      view.setUint16(pos, tag, true);
      view.setUint16(pos + 2, type, true);
      view.setUint32(pos + 4, count, true);
      view.setUint32(pos + 8, value, true);
    };
    view.setUint16(8, 6, true);
    writeEntry(10, 0x010f, 2, 5, makeOffset); // Make = "SONY\0"
    writeEntry(22, 0x0110, 2, 7, modelOffset); // Model = "ZV-E10\0"
    writeEntry(34, 0x0112, 3, 1, 6); // Orientation = 6 (90deg CW vertical portrait)
    writeEntry(46, 0x0201, 4, 1, jpegOffset); // JPEGInterchangeFormat
    writeEntry(58, 0x0202, 4, 1, fakeJpeg.length); // JPEGInterchangeFormatLength
    writeEntry(70, 0x8769, 4, 1, exifIfdOffset); // ExifIFD
    view.setUint32(82, 0, true); // nextIFD = 0

    // ExifIFD: 1 entry (ISO = 100)
    view.setUint16(exifIfdOffset, 1, true);
    writeEntry(exifIfdOffset + 2, 0x8827, 3, 1, 100);
    view.setUint32(exifIfdOffset + 14, 0, true);

    return buf;
  }

  function buildSyntheticUncompressedDngBuffer(): ArrayBuffer {
    const buf = new ArrayBuffer(512);
    const view = new DataView(buf);
    const bytes = new Uint8Array(buf);
    bytes[0] = 0x49;
    bytes[1] = 0x49;
    view.setUint16(2, 42, true);
    view.setUint32(4, 8, true);

    const pixelOffset = 256;
    // 2x2 RGB 8-bit pixels (12 bytes)
    bytes.set([240, 180, 140, 200, 160, 120, 100, 140, 210, 80, 120, 190], pixelOffset);

    const writeEntry = (pos: number, tag: number, type: number, count: number, value: number) => {
      view.setUint16(pos, tag, true);
      view.setUint16(pos + 2, type, true);
      view.setUint32(pos + 4, count, true);
      view.setUint32(pos + 8, value, true);
    };
    view.setUint16(8, 7, true);
    writeEntry(10, 0x0100, 4, 1, 2); // Width = 2
    writeEntry(22, 0x0101, 4, 1, 2); // Height = 2
    writeEntry(34, 0x0102, 3, 1, 8); // BitsPerSample = 8
    writeEntry(46, 0x0103, 3, 1, 1); // Compression = 1 (uncompressed)
    writeEntry(58, 0x0111, 4, 1, pixelOffset); // StripOffsets
    writeEntry(70, 0x0115, 3, 1, 3); // SamplesPerPixel = 3
    writeEntry(82, 0x0117, 4, 1, 12); // StripByteCounts
    view.setUint32(94, 0, true);
    return buf;
  }

  it("decodes Sony .ARW embedded preview & EXIF and soft-decodes uncompressed .DNG offline", async () => {
    expect(isRawFilename("DSC00123.ARW")).toBe(true);
    expect(isRawFilename("portrait.cr3")).toBe(true);
    expect(isRawFilename("photo.jpg")).toBe(false);

    const arwDecoded = decodeRawBufferLocally(buildSyntheticSonyArwBuffer(), "DSC00123.ARW");
    expect(arwDecoded.decoderPath).toBe("tiff_ifd_jpeg");
    expect(arwDecoded.previewMime).toBe("image/jpeg");
    expect(arwDecoded.embeddedByteLength).toBe(256);
    expect(arwDecoded.exif.make).toBe("SONY");
    expect(arwDecoded.exif.model).toBe("ZV-E10");
    expect(arwDecoded.exif.iso).toBe(100);
    expect(arwDecoded.exif.orientation).toBe(6);
    expect(formatRawExifBadge(arwDecoded.exif)).toContain("SONY ZV-E10");
    expect(formatRawExifBadge(arwDecoded.exif)).toContain("ISO 100");

    const dngDecoded = decodeRawBufferLocally(buildSyntheticUncompressedDngBuffer(), "LINEAR.DNG");
    expect(dngDecoded.decoderPath).toBe("tiff_uncompressed_raster");
    expect(dngDecoded.previewMime).toBe("image/bmp");
    const bmpHead = new Uint8Array(await dngDecoded.previewBlob.arrayBuffer());
    expect(bmpHead[0]).toBe(0x42); // 'B'
    expect(bmpHead[1]).toBe(0x4d); // 'M'
  });

  it("tracks camera folder diffs with two-poll stability gating and skips pre-existing photos", () => {
    const tracker = new CameraFolderDiffTracker();
    const existing = [
      { key: "DCIM/100MSDCF/DSC00001.ARW", filename: "DSC00001.ARW", sizeBytes: 24_000_000, modifiedMs: 1000 },
      { key: "DCIM/100MSDCF/DSC00002.ARW", filename: "DSC00002.ARW", sizeBytes: 24_100_000, modifiedMs: 2000 },
    ];
    expect(tracker.seedExisting(existing, 0)).toEqual([]);

    // Poll 1: New photo still being written by camera (4MB).
    const writing1 = [
      ...existing,
      { key: "DCIM/100MSDCF/DSC00003.ARW", filename: "DSC00003.ARW", sizeBytes: 4_000_000, modifiedMs: 3000 },
    ];
    expect(tracker.poll(writing1)).toEqual([]);

    // Poll 2: Size grew to 24.5MB -> still writing, wait one more tick.
    const writing2 = [
      ...existing,
      { key: "DCIM/100MSDCF/DSC00003.ARW", filename: "DSC00003.ARW", sizeBytes: 24_500_000, modifiedMs: 3100 },
    ];
    expect(tracker.poll(writing2)).toEqual([]);

    // Poll 3: Size stable at 24.5MB -> emit exactly once.
    const ready = tracker.poll(writing2);
    expect(ready).toHaveLength(1);
    expect(ready[0].filename).toBe("DSC00003.ARW");

    // Poll 4: Already imported, must never duplicate.
    expect(tracker.poll(writing2)).toEqual([]);
  });

  it("isolates shoot projects and syncs recipes across one project without affecting others", async () => {
    const store = new MobileProjectStore(true);
    const projA = await store.createProject("外景客片 A", "japanese_airy");
    const projB = await store.createProject("棚拍测试 B", null);

    const recipeA = { ...createDefaultColorRecipe(), exposure: 0.45 };
    const recipeB = { ...createDefaultColorRecipe(), exposure: -0.3 };
    const strengths = createDefaultPortraitStrengths();

    await store.upsertProjectPhoto({
      id: "p1",
      projectId: projA.id,
      name: "DSC001.ARW",
      origin: "camera_watch",
      isRaw: true,
      recipe: recipeA,
      strengths,
      presetId: "japanese_airy",
      backendPreset: "cool_glow_portrait",
      addedAt: "2026-12-09T01:00:00Z",
    });
    await store.upsertProjectPhoto({
      id: "p2",
      projectId: projA.id,
      name: "DSC002.ARW",
      origin: "camera_watch",
      isRaw: true,
      recipe: createDefaultColorRecipe(),
      strengths,
      presetId: null,
      backendPreset: "natural_family",
      addedAt: "2026-12-09T01:01:00Z",
    });
    await store.upsertProjectPhoto({
      id: "p3",
      projectId: projB.id,
      name: "STUDIO_01.JPG",
      origin: "phone_local",
      isRaw: false,
      recipe: recipeB,
      strengths,
      presetId: null,
      backendPreset: "natural_family",
      addedAt: "2026-12-09T01:02:00Z",
    });

    const syncedA = { ...createDefaultColorRecipe(), exposure: 0.85, contrast: 0.2 };
    await store.syncRecipeToAllProjectPhotos(
      projA.id,
      syncedA,
      strengths,
      "golden_film",
      "warm_editorial",
    );

    const photosA = await store.loadProjectPhotos(projA.id);
    const photosB = await store.loadProjectPhotos(projB.id);
    expect(photosA).toHaveLength(2);
    expect(photosA.every((p) => p.recipe.exposure === 0.85 && p.presetId === "golden_film")).toBe(true);
    expect(photosB).toHaveLength(1);
    expect(photosB[0].recipe.exposure).toBe(-0.3);
  });
});

describe("Portrait Craft Mobile SSR UI smoke test", () => {
  it("renders the darkroom shell, project switcher, camera monitor button, and 4 bottom touch tabs", () => {
    const html = renderToStaticMarkup(React.createElement(App));
    expect(html).toContain("默认拍摄项目");
    expect(html).toContain("相机取景");
    expect(html).toContain("RAW 原片");
    expect(html).toContain("配对家里电脑算力");
    expect(html).toContain("预设");
    expect(html).toContain("光影");
    expect(html).toContain("色彩");
    expect(html).toContain("美颜");
    expect(html).toContain("美型·光效");
  });
});

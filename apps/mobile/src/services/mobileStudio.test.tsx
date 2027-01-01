import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import { setLanguage } from "../i18n";
import {
  buildPatchedMainActivityKt,
  computeAndroidVersionCode,
  listNativeBridgeKotlinFiles,
  patchAndroidManifestXml,
  patchAppBuildGradleKts,
  patchFilePathsXml,
  patchTauriProperties,
  rewriteKotlinPackage,
} from "../../scripts/prepare_android_project.mjs";
import {
  GITHUB_LATEST_RELEASE_API,
  GITHUB_RELEASES_LIST_API,
  checkMobileAppUpdate,
  isNewerMobileVersion,
  isPrereleaseMobileVersion,
  selectRecommendedApkAsset,
} from "./mobileUpdater";
import {
  buildSonyCaptureFileUrl,
  buildSonyLiveFrameUrl,
  connectSonyUsbCamera,
  DEFAULT_SONY_USB_STATUS,
  drainPendingSonyCapturesInOrder,
  formatCameraProtocolLabel,
  getSonyUsbStatus,
  matchesImportFormat,
  normalizeUsbStatus,
  normalizeWirelessFtpStatus,
  setAndroidKeepScreenOn,
  setSonyCaptureFormatFilter,
  setSonyLiveViewEnabled,
  type SonyPendingCaptureItem,
} from "./sonyUsbCamera";
import { HomeRigConnectSheet } from "../components/HomeRigConnectSheet";
import { MobileBottomControls } from "../components/MobileBottomControls";
import { computeSliderFillGeometry } from "../components/PixCakeTickSlider";
import { CameraFolderDiffTracker } from "./cameraAutoImport";
import {
  buildBackendEditPayload,
  buildHomeRigHeaders,
  buildHomeTetherWsUrl,
  connectWithManualP2p,
  connectWithPairingCode,
  encodePairingCode,
  fetchHomeRigPresetsV2,
  ingestPhotoToHomeProject,
  parsePairingCode,
  reconnectSavedHomeRig,
  refreshHomeRigP2pStatus,
  requestHomeRigWebpPreview,
  syncMobileProjectToHomeRig,
  uploadMobilePhotoToHomeRig,
} from "./homeRigClient";
import {
  encodeUnifiedPairingCode,
  formatHomeRigRouteBadge,
  isUnifiedPairingCode,
  logoutEmbeddedTsnetClient,
  parseUnifiedPairingCode,
  startEmbeddedTsnetClient,
} from "./tsnetTunnelClient";
import {
  encodeP2pPairingCode,
  formatEndpointFingerprint,
  isP2pPairingCode,
  parseP2pPairingCode,
} from "./p2pTunnelClient";
import { formatDateProjectName, MobileProjectStore } from "./mobileProjectStore";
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
import { MOBILE_BUILTIN_PRESETS, parseLightroomXmp } from "./xmpMobile";
import {
  computeAdaptivePreviewMaxEdge,
  computeNormalizedRoiCropRect,
} from "./viewportAdaptive";
import {
  createDefaultColorRecipe,
  createDefaultMonitorAssist,
  createDefaultPortraitStrengths,
  createDefaultReshapeStrengths,
  createDefaultSceneAiSettings,
} from "../types/mobile";

// Preserve the legacy Chinese UI assertions explicitly.
setLanguage("zh-CN");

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

    // Regular presets (e.g. cool_glow_portrait) stay on their own look even with whitening > 0.25.
    const coolPayload = buildBackendEditPayload(
      recipe,
      { ...strengths, skin_whitening: 0.65 },
      { backendPreset: "cool_glow_portrait" },
    );
    expect(coolPayload.preset).toBe("cool_glow_portrait");
    expect(coolPayload.strength_overrides.skin_whitening).toBe(0.65);

    // Enabling face/body reshape or high smoothing on the dedicated child_safe preset auto-upgrades to studio_portrait.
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
      backendPreset: "child_safe",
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

    const flashScene = createDefaultSceneAiSettings();
    flashScene.relightPreset = "direct_flash";
    flashScene.relightStrength = 60;
    const flashPayload = buildBackendEditPayload(recipe, strengths, {
      backendPreset: "studio_portrait",
      sceneAi: flashScene,
    });
    expect((flashPayload.adjustments.relight as { preset: string; ambient_dim?: number }).preset).toBe(
      "direct_flash",
    );
    expect(
      (flashPayload.adjustments.relight as { preset: string; ambient_dim?: number }).ambient_dim,
    ).toBe(35);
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

  it("saves edit fields without rewriting capture metadata or another project", async () => {
    const store = new MobileProjectStore(true);
    const first = await store.createProject("外景");
    const second = await store.createProject("棚拍");
    const recipe = createDefaultColorRecipe();
    const strengths = createDefaultPortraitStrengths();
    const addedAt = "2026-12-09T01:00:00Z";
    await store.upsertProjectPhoto({
      id: "capture", projectId: first.id, name: "capture.JPG", origin: "phone_local", isRaw: false,
      recipe, strengths, presetId: null, backendPreset: "natural_family", addedAt,
      persistedPreviewDataUrl: "data:image/jpeg;base64,preview",
    });

    const edits = { recipe: { ...recipe, exposure: 0.6 }, strengths, presetId: null, backendPreset: "natural_family" };
    expect(await store.savePhotoEdits(second.id, "capture", edits)).toBeNull();
    const updated = await store.savePhotoEdits(first.id, "capture", edits);
    expect(updated).toMatchObject({ photoCount: 1, coverThumbUrl: "data:image/jpeg;base64,preview" });
    expect(await store.loadProjectPhotos(first.id)).toMatchObject([{
      name: "capture.JPG", addedAt, persistedPreviewDataUrl: "data:image/jpeg;base64,preview", recipe: edits.recipe,
    }]);
  });
});

describe("Portrait Craft Mobile QUIC P2P hole-punching (PCM2)", () => {
  const SAMPLE_ENDPOINT_ID =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

  it("round-trips PCM2 pairing codes, validates 64-char hex EndpointId, and formats fingerprints", () => {
    const token = "home_p2p_secret_token_0123456789abcdef";
    const code = encodeP2pPairingCode({
      v: 2,
      endpointId: SAMPLE_ENDPOINT_ID.toUpperCase(),
      token,
      relayUrl: "https://relay.example.com/",
      directAddrs: ["192.168.1.20:51234"],
      host: "Home-RTX4090",
    });
    expect(isP2pPairingCode(code)).toBe(true);

    const parsed = parseP2pPairingCode(code);
    expect(parsed.v).toBe(2);
    expect(parsed.endpointId).toBe(SAMPLE_ENDPOINT_ID);
    expect(parsed.token).toBe(token);
    expect(parsed.relayUrl).toBe("https://relay.example.com/");
    expect(parsed.directAddrs).toEqual(["192.168.1.20:51234"]);
    expect(parsed.host).toBe("Home-RTX4090");
    expect(formatEndpointFingerprint(SAMPLE_ENDPOINT_ID)).toBe("01234567…abcdef");

    expect(() =>
      encodeP2pPairingCode({ v: 2, endpointId: "not_hex", token }),
    ).toThrow();
    expect(() => parseP2pPairingCode("PCM1:invalid")).toThrow();
  });

  it("routes PCM2 pairing codes through native P2P tunnel opener with custom relay and probes node info", async () => {
    const token = "home_p2p_secret_token_9999888877776666";
    const code = encodeP2pPairingCode({
      v: 2,
      endpointId: SAMPLE_ENDPOINT_ID,
      token,
      relayUrl: "https://default.relay.example/",
      host: "Home-RTX4090",
    });

    const opener = vi.fn(async () => ({
      active: true,
      localProxyUrl: "http://127.0.0.1:54321",
      targetEndpointId: SAMPLE_ENDPOINT_ID,
      clientEndpointId: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
      routeMode: "p2p_direct" as const,
      selectedRemoteAddr: "203.0.113.10:4433",
      rttMs: 19,
      relayUrl: "https://custom.relay.example/",
    }));

    const fetchMock = vi.fn(async (url: string | URL | Request) => {
      expect(String(url)).toBe("http://127.0.0.1:54321/api/remote/node-info");
      return new Response(
        JSON.stringify({
          hostname: "Home-RTX4090",
          version: "0.2.0",
          gpu_name: "RTX 4090",
          vram_total_mb: 24576,
          effective_tier: "ultra",
          foundation_ready: true,
          mobile_inbox_dir: "D:/inbox",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const conn = await connectWithPairingCode(code, fetchMock as unknown as typeof fetch, {
      customRelayUrl: "https://custom.relay.example/",
      p2pOpener: opener,
    });

    expect(opener).toHaveBeenCalledWith(
      expect.objectContaining({
        endpointId: SAMPLE_ENDPOINT_ID,
        token,
        customRelayUrl: "https://custom.relay.example/",
      }),
    );
    expect(conn.connected).toBe(true);
    expect(conn.baseUrl).toBe("http://127.0.0.1:54321");
    expect(conn.transportMode).toBe("p2p_hole_punch");
    expect(conn.p2pRouteMode).toBe("p2p_direct");
    expect(conn.p2pEndpointId).toBe(SAMPLE_ENDPOINT_ID);
    expect(conn.latencyMs).toBe(19);
  });

  it("re-punches a fresh ephemeral P2P tunnel port on cold start via reconnectSavedHomeRig", async () => {
    const store = new Map<string, string>();
    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => store.set(k, v),
        removeItem: (k: string) => store.delete(k),
      },
    };

    try {
      const token = "saved_p2p_token_1234567890abcdef";
      let nextPort = 51001;
      const opener = vi.fn(async () => ({
        active: true,
        localProxyUrl: `http://127.0.0.1:${nextPort++}`,
        targetEndpointId: SAMPLE_ENDPOINT_ID,
        clientEndpointId: SAMPLE_ENDPOINT_ID,
        routeMode: "encrypted_relay" as const,
        selectedRemoteAddr: "https://relay.example.com/",
        rttMs: 42,
        relayUrl: "https://relay.example.com/",
      }));
      const fetchMock = vi.fn(async () =>
        new Response(
          JSON.stringify({
            hostname: "Home-Studio",
            version: "0.2.0",
            gpu_name: "RTX 4080",
            vram_total_mb: 16384,
            effective_tier: "high",
            foundation_ready: true,
            mobile_inbox_dir: "D:/inbox",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

      const first = await connectWithManualP2p(
        {
          endpointId: SAMPLE_ENDPOINT_ID,
          token,
          customRelayUrl: "https://relay.example.com/",
        },
        fetchMock as unknown as typeof fetch,
        opener,
      );
      expect(first.baseUrl).toBe("http://127.0.0.1:51001");

      const restored = await reconnectSavedHomeRig(
        fetchMock as unknown as typeof fetch,
        opener,
      );
      expect(restored).not.toBeNull();
      expect(restored?.baseUrl).toBe("http://127.0.0.1:51002");
      expect(restored?.transportMode).toBe("p2p_hole_punch");
      expect(restored?.p2pRouteMode).toBe("encrypted_relay");
      expect(opener).toHaveBeenCalledTimes(2);
    } finally {
      if (prevWindow === undefined) {
        delete (globalThis as { window?: unknown }).window;
      } else {
        (globalThis as { window?: unknown }).window = prevWindow;
      }
    }
  });
});

describe("PixCake-style precision tick slider & bottom console UI", () => {
  it("computes unipolar and bipolar fill geometry around the zero anchor", () => {
    const neutral = computeSliderFillGeometry(0, -3, 3, 0);
    expect(neutral.isBipolar).toBe(true);
    expect(neutral.anchorPercent).toBe(50);
    expect(neutral.widthPercent).toBe(0);
    expect(neutral.isModified).toBe(false);

    const positive = computeSliderFillGeometry(1.5, -3, 3, 0);
    expect(positive.leftPercent).toBe(50);
    expect(positive.widthPercent).toBe(25);
    expect(positive.isModified).toBe(true);

    const negative = computeSliderFillGeometry(-1.5, -3, 3, 0);
    expect(negative.leftPercent).toBe(25);
    expect(negative.widthPercent).toBe(25);
    expect(negative.isModified).toBe(true);

    const unipolar = computeSliderFillGeometry(0.4, 0, 1, 0);
    expect(unipolar.isBipolar).toBe(false);
    expect(unipolar.leftPercent).toBe(0);
    expect(unipolar.widthPercent).toBe(40);
    expect(unipolar.isModified).toBe(true);
  });

  it("renders streamlined 2-tab bottom console (联机 / 预设) with integrated host retouching & 20 offline presets", () => {
    const fixedDate = new Date(2026, 11, 9); // 2026-12-09
    expect(formatDateProjectName(fixedDate, [])).toBe("2026-12-09");
    expect(formatDateProjectName(fixedDate, ["2026-12-09"])).toBe("2026-12-09 (2)");
    expect(formatDateProjectName(fixedDate, ["2026-12-09", "2026-12-09 (2)"])).toBe("2026-12-09 (3)");
    expect(MOBILE_BUILTIN_PRESETS.length).toBe(20);

    const baseProps = {
      onTabChange: () => {},
      drawerCollapsed: false,
      onToggleDrawerCollapsed: () => {},
      onBackFromBar: () => {},
      presets: MOBILE_BUILTIN_PRESETS,
      activePresetId: "golden_film",
      previewThumbUrl: "/assets/sample-portrait.jpg",
      onApplyPreset: () => {},
      onClearPreset: () => {},
      onImportXmpClick: () => {},
      sonyUsbStatus: DEFAULT_SONY_USB_STATUS,
      liveMonitorOpen: false,
      assist: createDefaultMonitorAssist(),
      onToggleAssist: () => {},
      onToggleLiveMonitor: () => {},
      onConnectSonyUsb: () => {},
      onTriggerShutter: () => {},
      nextPhotoEffect: "sync_previous" as const,
      onCycleNextPhotoEffect: () => {},
      followLatestPhoto: true,
      onToggleFollowLatestPhoto: () => {},
      importFormat: "raw_and_jpeg" as const,
      onCycleImportFormat: () => {},
    };

    const tetherHtml = renderToStaticMarkup(
      React.createElement(MobileBottomControls, {
        ...baseProps,
        activeTab: "tether",
      }),
    );
    expect(tetherHtml).toContain("联机");
    expect(tetherHtml).toContain("预设");
    expect(tetherHtml).not.toContain("修图功能即将上线");
    expect(tetherHtml).toContain("下一张照片的效果");
    expect(tetherHtml).toContain("同步上一张照片的效果");
    expect(tetherHtml).toContain("预览设置");
    expect(tetherHtml).toContain("定位到最新的照片");
    expect(tetherHtml).toContain("导入照片的格式");
    expect(tetherHtml).toContain("RAW + JPEG");
    expect(tetherHtml).not.toContain("60fps");

    const presetOfflineHtml = renderToStaticMarkup(
      React.createElement(MobileBottomControls, {
        ...baseProps,
        activeTab: "presets",
      }),
    );
    expect(presetOfflineHtml).toContain("暖阳胶片");
    expect(presetOfflineHtml).toContain("富士 NC 负片");
    expect(presetOfflineHtml).toContain("中式秀禾红");
    expect(presetOfflineHtml).toContain("导入 XMP");
    expect(presetOfflineHtml).toContain("离线预览 · 20 套内置预设");
    expect(presetOfflineHtml).not.toContain("60fps");

    const presetConnectedHtml = renderToStaticMarkup(
      React.createElement(MobileBottomControls, {
        ...baseProps,
        activeTab: "presets",
        homeRigConnected: true,
        homeRigLabel: "RTX 4090",
        hasActivePhoto: true,
        hasRemotePhoto: false,
        onSendCurrentPhotoToHost: () => {},
        remotePresetsV2: [
          {
            id: "builtin:combo:xiuhe_wedding_grand",
            kind: "combo",
            name: "中式秀禾大婚",
            category: "婚纱婚礼",
            tags: ["秀禾"],
            description: "秀禾组合",
            builtin: true,
            favorite: false,
            swatch: "vintage_hk",
            child_safe: false,
            origin_source: "native",
            combo_refs: {
              portrait_id: "builtin:portrait:chinese_bridal_xiuhe",
              scene_id: "builtin:scene:wedding_xiuhe_crimson",
            },
            preview_color: { exposure: 0.06, contrast: 0.1 },
          },
          {
            id: "user:scene:pixcake_demo",
            kind: "scene",
            name: "我的像素蛋糕导入",
            category: "自定义",
            tags: ["像素蛋糕"],
            description: "导入预设",
            builtin: false,
            favorite: true,
            swatch: "film_editorial",
            child_safe: false,
            origin_source: "lightroom_xmp",
            preview_color: { temperature: 0.1 },
          },
        ],
      }),
    );
    expect(presetConnectedHtml).toContain("主机精修 · RTX 4090");
    expect(presetConnectedHtml).toContain("发回主机精修");
    expect(presetConnectedHtml).toContain("一键组合 (1)");
    expect(presetConnectedHtml).toContain("我的导入 (1)");
    expect(presetConnectedHtml).toContain("中式秀禾大婚");
  });
});

describe("Android project manifest & gradle patcher", () => {
  it("idempotently injects camera, USB OTG, media permissions, and release cleartext loopback flag", () => {
    const sampleManifest = `<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
    <uses-permission android:name="android.permission.INTERNET" />
    <application
        android:usesCleartextTraffic="\${usesCleartextTraffic}"
        android:label="Portrait Craft Mobile">
        <activity android:name=".MainActivity">
        </activity>
    </application>
</manifest>`;

    const once = patchAndroidManifestXml(sampleManifest);
    const twice = patchAndroidManifestXml(once);
    expect(twice).toBe(once);
    expect(once).toContain('android:name="android.permission.CAMERA"');
    expect(once).toContain('android:name="android.permission.ACCESS_NETWORK_STATE"');
    expect(once).toContain('android:name="android.permission.ACCESS_WIFI_STATE"');
    expect(once).toContain('android:name="android.permission.READ_MEDIA_IMAGES"');
    expect(once).toContain('android:name="android.permission.REQUEST_INSTALL_PACKAGES"');
    expect(once).toContain('android:name="android.hardware.usb.host"');
    expect(once).toContain('android:usesCleartextTraffic="true"');
    expect(once).toContain('android:launchMode="singleTask"');
    expect(once).toContain('android:name="android.hardware.usb.action.USB_DEVICE_ATTACHED"');
    expect(once).toContain('android:resource="@xml/usb_device_filter"');
    expect(once).not.toContain('${usesCleartextTraffic}');
    expect(once.match(/android\.permission\.INTERNET/g)?.length).toBe(1);

    const standardLaunchManifest = sampleManifest.replace(
      '<activity android:name=".MainActivity">',
      '<activity android:name=".MainActivity" android:launchMode="standard">',
    );
    const patchedStandard = patchAndroidManifestXml(standardLaunchManifest);
    expect(patchedStandard).toContain('android:launchMode="singleTask"');
    expect(patchedStandard).not.toContain('android:launchMode="standard"');

    const sampleGradle = `buildTypes {
      getByName("release") {
        manifestPlaceholders["usesCleartextTraffic"] = "false"
      }
    }`;
    const patchedGradle = patchAppBuildGradleKts(sampleGradle);
    expect(patchedGradle).toContain('manifestPlaceholders["usesCleartextTraffic"] = "true"');

    const fp = patchFilePathsXml('<paths><external-path name="ext" path="." /></paths>');
    expect(fp).toContain("<cache-path");
    expect(fp).toContain("<files-path");

    const mainKt = buildPatchedMainActivityKt("dev.portraitcraft.mobile");
    expect(mainKt).toContain("package dev.portraitcraft.mobile");
    expect(mainKt).toContain("private fun ensureBridge()");
    expect(mainKt).toContain("override fun onWebViewCreate(webView: WebView)");
    expect(mainKt).toContain("ensureBridge().attachWebView(webView)");
    expect(mainKt).toContain("setIntent(intent)");

    expect(rewriteKotlinPackage("package foo.bar\nclass X {}", "dev.portraitcraft.mobile")).toContain(
      "package dev.portraitcraft.mobile",
    );
  });

  it("checks GitHub Release SemVer updates, selects arm64 APK, and builds Sony loopback URLs", async () => {
    expect(isNewerMobileVersion("v0.2.1", "0.2.0")).toBe(true);
    expect(isNewerMobileVersion("0.3.0", "0.2.0")).toBe(true);
    expect(isNewerMobileVersion("v0.2.0", "0.2.0")).toBe(false);
    expect(isNewerMobileVersion("0.2.0-rc.1", "0.2.0")).toBe(false);

    const picked = selectRecommendedApkAsset([
      {
        name: "Portrait.Craft_0.3.0_x64-setup.exe",
        browser_download_url: "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.3.0/setup.exe",
        size: 300_000_000,
      },
      {
        name: "Portrait-Craft-Mobile-android-arm64.apk",
        browser_download_url: "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.3.0/Portrait-Craft-Mobile-android-arm64.apk",
        size: 31_000_000,
      },
      {
        name: "Portrait-Craft-Mobile_0.3.0_arm64-v8a.apk",
        browser_download_url: "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.3.0/Portrait-Craft-Mobile_0.3.0_arm64-v8a.apk",
        size: 31_250_000,
      },
    ]);
    expect(picked.name).toBe("Portrait-Craft-Mobile_0.3.0_arm64-v8a.apk");
    expect(picked.sizeBytes).toBe(31_250_000);

    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        tag_name: "v0.3.0",
        name: "Portrait Craft v0.3.0",
        html_url: "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.3.0",
        published_at: "2026-12-10T00:00:00Z",
        body: "- Sony PC Remote USB LiveView",
        assets: [
          {
            name: "Portrait-Craft-Mobile_0.3.0_arm64-v8a.apk",
            browser_download_url: "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.3.0/Portrait-Craft-Mobile_0.3.0_arm64-v8a.apk",
            size: 31_500_000,
          },
        ],
      }),
    }) as unknown as typeof fetch;

    const checked = await checkMobileAppUpdate("0.2.0", mockFetch);
    expect(checked.updateAvailable).toBe(true);
    expect(checked.latestVersion).toBe("0.3.0");
    expect(checked.apkName).toBe("Portrait-Craft-Mobile_0.3.0_arm64-v8a.apk");

    expect(buildSonyLiveFrameUrl(45123, 7)).toBe("http://127.0.0.1:45123/sony/live.jpg?seq=7");
    expect(buildSonyCaptureFileUrl(45123, "abc123")).toBe(
      "http://127.0.0.1:45123/sony/capture/abc123",
    );
    expect(getSonyUsbStatus().state).toBe("idle");
  });

  it("isolates stable vs beta mobile update channels and computes monotonic Android versionCodes", async () => {
    // 1) Monotonic Android versionCode across v0.4.0 -> beta -> rc -> stable
    const seq = [
      computeAndroidVersionCode("0.4.1-beta.1"),
      computeAndroidVersionCode("0.5.0-alpha.1"),
      computeAndroidVersionCode("0.5.0-beta.1"),
      computeAndroidVersionCode("0.5.0-beta.2"),
      computeAndroidVersionCode("0.5.0-beta.10"),
      computeAndroidVersionCode("0.5.0-rc.1"),
      computeAndroidVersionCode("0.5.0"),
      computeAndroidVersionCode("1.0.0-beta.1"),
      computeAndroidVersionCode("1.0.0"),
    ];
    expect(seq[0]).toBeGreaterThan(4000); // Strictly newer than legacy v0.4.0 versionCode
    for (let i = 1; i < seq.length; i++) {
      expect(seq[i]).toBeGreaterThan(seq[i - 1]);
    }

    const props = patchTauriProperties("tauri.android.versionCode=4000\ntauri.android.versionName=0.4.0\n", "0.5.0-beta.2");
    expect(props).toContain(`tauri.android.versionCode=${computeAndroidVersionCode("0.5.0-beta.2")}`);
    expect(props).toContain("tauri.android.versionName=0.5.0-beta.2");

    const sampleGradle = `android {\n  defaultConfig {\n    versionCode = tauriProperties.getProperty("tauri.android.versionCode", "1").toInt()\n    versionName = tauriProperties.getProperty("tauri.android.versionName", "1.0")\n  }\n}\n`;
    const pinnedGradle = patchAppBuildGradleKts(sampleGradle, {
      versionCode: computeAndroidVersionCode("0.5.0-beta.2"),
      versionName: "0.5.0-beta.2",
    });
    expect(pinnedGradle).toContain(`versionCode = ${computeAndroidVersionCode("0.5.0-beta.2")}`);
    expect(pinnedGradle).toContain('versionName = "0.5.0-beta.2"');

    // 2) SemVer prerelease numeric comparison
    expect(isPrereleaseMobileVersion("0.5.0-beta.2")).toBe(true);
    expect(isPrereleaseMobileVersion("0.5.0")).toBe(false);
    expect(isNewerMobileVersion("v0.5.0-beta.10", "0.5.0-beta.2")).toBe(true);
    expect(isNewerMobileVersion("v0.5.0-rc.1", "0.5.0-beta.10")).toBe(true);
    expect(isNewerMobileVersion("v0.5.0", "0.5.0-rc.1")).toBe(true);

    // 3) Stable build only hits /releases/latest; beta build hits /releases list and follows beta -> stable
    const seenUrls: string[] = [];
    const channelFetch = vi.fn(async (url: string) => {
      seenUrls.push(String(url));
      if (String(url) === GITHUB_LATEST_RELEASE_API) {
        return {
          ok: true,
          json: async () => ({ tag_name: "v0.4.0", prerelease: false, assets: [] }),
        };
      }
      return {
        ok: true,
        json: async () => [
          { tag_name: "v0.5.0-beta.99", draft: true, prerelease: true, assets: [] },
          {
            tag_name: "v0.5.0-beta.10",
            draft: false,
            prerelease: true,
            html_url: "https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.5.0-beta.10",
            assets: [
              {
                name: "Portrait-Craft-Mobile_0.5.0-beta.10_arm64-v8a.apk",
                browser_download_url: "https://github.com/chenhaolove89/portrait-craft/releases/download/v0.5.0-beta.10/Portrait-Craft-Mobile_0.5.0-beta.10_arm64-v8a.apk",
                size: 54_000_000,
              },
            ],
          },
          { tag_name: "v0.4.0", draft: false, prerelease: false, assets: [] },
        ],
      };
    }) as unknown as typeof fetch;

    const stableRes = await checkMobileAppUpdate("0.4.0", channelFetch);
    expect(seenUrls[0]).toBe(GITHUB_LATEST_RELEASE_API);
    expect(stableRes.updateAvailable).toBe(false);

    const betaRes = await checkMobileAppUpdate("0.5.0-beta.2", channelFetch);
    expect(seenUrls[1]).toBe(GITHUB_RELEASES_LIST_API);
    expect(betaRes.updateAvailable).toBe(true);
    expect(betaRes.latestVersion).toBe("0.5.0-beta.10");
    expect(betaRes.apkName).toBe("Portrait-Craft-Mobile_0.5.0-beta.10_arm64-v8a.apk");
  });

  it("drains OTG burst captures strictly in order, skips filtered formats before HTTP fetch, and only acks after ingest", async () => {
    expect(matchesImportFormat(true, "raw_and_jpeg")).toBe(true);
    expect(matchesImportFormat(true, "jpeg_only")).toBe(false);
    expect(matchesImportFormat(false, "raw_only")).toBe(false);

    const pending: SonyPendingCaptureItem[] = [
      { captureId: "c1", filename: "DSC0001.ARW", sizeBytes: 24_000_000, isRaw: true, createdAtMs: 100 },
      { captureId: "c2", filename: "DSC0001.JPG", sizeBytes: 4_000_000, isRaw: false, createdAtMs: 101 },
      { captureId: "c3", filename: "DSC0002.JPG", sizeBytes: 4_200_000, isRaw: false, createdAtMs: 102 },
    ];

    // 1. Format filtering ("jpeg_only"): skips RAW without fetching over HTTP, acks it, imports only JPEGs in order.
    const fetchedIds: string[] = [];
    const ingestedOrder: string[] = [];
    const ackedIds: string[] = [];
    const retries = new Map<string, number>();

    const res1 = await drainPendingSonyCapturesInOrder({
      port: 45123,
      pendingCaptures: pending,
      importFormat: "jpeg_only",
      retryCounts: retries,
      fetchFile: async (_port, item) => {
        fetchedIds.push(item.captureId);
        // Simulate slower first JPEG so concurrent code would reorder, whereas sequential preserves order.
        if (item.captureId === "c2") {
          await new Promise((r) => setTimeout(r, 15));
        }
        return new File([new Uint8Array([0xff, 0xd8])], item.filename, { type: "image/jpeg" });
      },
      onIngestFile: async (file) => {
        ingestedOrder.push(file.name);
        return true;
      },
      onAck: (id) => {
        ackedIds.push(id);
        return true;
      },
    });

    expect(fetchedIds).toEqual(["c2", "c3"]);
    expect(ingestedOrder).toEqual(["DSC0001.JPG", "DSC0002.JPG"]);
    expect(ackedIds).toEqual(["c1", "c2", "c3"]);
    expect(res1).toEqual({ importedCount: 2, skippedCount: 1, failedCount: 0 });

    // 2. Crash-safety: when ingestion throws transiently, capture must NOT be acked/deleted until retry succeeds.
    const retryAcked: string[] = [];
    const retryMap = new Map<string, number>();
    let failOnce = true;

    const firstTry = await drainPendingSonyCapturesInOrder({
      port: 45123,
      pendingCaptures: [pending[0]],
      importFormat: "raw_and_jpeg",
      retryCounts: retryMap,
      fetchFile: async (_port, item) =>
        new File([new Uint8Array([1, 2, 3])], item.filename, { type: "application/octet-stream" }),
      onIngestFile: async () => {
        if (failOnce) {
          failOnce = false;
          throw new Error("transient decode failure");
        }
        return true;
      },
      onAck: (id) => {
        retryAcked.push(id);
        return true;
      },
    });
    expect(firstTry.failedCount).toBe(1);
    expect(retryAcked).toEqual([]);

    const secondTry = await drainPendingSonyCapturesInOrder({
      port: 45123,
      pendingCaptures: [pending[0]],
      importFormat: "raw_and_jpeg",
      retryCounts: retryMap,
      fetchFile: async (_port, item) =>
        new File([new Uint8Array([1, 2, 3])], item.filename, { type: "application/octet-stream" }),
      onIngestFile: async () => true,
      onAck: (id) => {
        retryAcked.push(id);
        return true;
      },
    });
    expect(secondTry.importedCount).toBe(1);
    expect(retryAcked).toEqual(["c1"]);
  });

  it("bridges liveView toggle, format filter, keepScreenOn, force reconnect, and generic PTP tether status UI", () => {
    const prevWindow = (globalThis as { window?: unknown }).window;
    const calls: string[] = [];
    const mockBridge = {
      getBridgeInfo: () => JSON.stringify({ bridgeVersion: 2, localHttpPort: 41234, appVersionName: "0.2.1", canInstallPackages: true }),
      getUsbStatus: () =>
        JSON.stringify({
          state: "connected",
          protocolMode: "generic_ptp",
          supportsLiveView: false,
          liveViewEnabled: false,
          captureFormatFilter: "jpeg_only",
          model: "Canon EOS R6",
          vendorId: 1193,
          productId: 13000,
          isSony: false,
          hasPermission: true,
          pcRemoteActive: true,
          liveViewReady: false,
          fps: 0,
          frameSeq: 0,
          hintMessage: "已连接 Canon EOS R6（OTG 拍一张传一张模式）",
          lastError: "",
          pendingCaptures: [],
        }),
      connectUsbCamera: () => {
        calls.push("connect");
        return mockBridge.getUsbStatus();
      },
      reconnectUsbCamera: () => {
        calls.push("reconnect");
        return mockBridge.getUsbStatus();
      },
      disconnectUsbCamera: () => JSON.stringify(DEFAULT_SONY_USB_STATUS),
      setLiveViewEnabled: (enabled: boolean) => {
        calls.push(`lv:${enabled}`);
        return mockBridge.getUsbStatus();
      },
      setCaptureFormatFilter: (mode: string) => {
        calls.push(`fmt:${mode}`);
        return mockBridge.getUsbStatus();
      },
      setKeepScreenOn: (enabled: boolean) => {
        calls.push(`wake:${enabled}`);
        return JSON.stringify({ ok: true });
      },
      triggerCameraShutter: () => JSON.stringify({ ok: true }),
      ackCapture: () => JSON.stringify({ ok: true }),
      startApkUpdateDownload: () => "{}",
      getApkUpdateStatus: () => "{}",
      installDownloadedApk: () => "{}",
      openExternalBrowser: () => "{}",
    };

    (globalThis as { window?: unknown }).window = {
      __PORTRAIT_CRAFT_ANDROID__: mockBridge,
    };

    try {
      const st = connectSonyUsbCamera(false);
      expect(st.protocolMode).toBe("generic_ptp");
      expect(st.supportsLiveView).toBe(false);
      expect(st.pcRemoteActive).toBe(true);

      connectSonyUsbCamera(true);
      setSonyLiveViewEnabled(true);
      setSonyCaptureFormatFilter("jpeg_only");
      expect(setAndroidKeepScreenOn(true)).toBe(true);
      expect(calls).toEqual(["connect", "reconnect", "lv:true", "fmt:jpeg_only", "wake:true"]);

      const genericTetherHtml = renderToStaticMarkup(
        React.createElement(MobileBottomControls, {
          activeTab: "tether",
          onTabChange: () => {},
          drawerCollapsed: false,
          onToggleDrawerCollapsed: () => {},
          onBackFromBar: () => {},
          presets: MOBILE_BUILTIN_PRESETS,
          activePresetId: null,
          previewThumbUrl: "/assets/sample-portrait.jpg",
          onApplyPreset: () => {},
          onClearPreset: () => {},
          onImportXmpClick: () => {},
          sonyUsbStatus: st,
          liveMonitorOpen: false,
          assist: createDefaultMonitorAssist(),
          onToggleAssist: () => {},
          onToggleLiveMonitor: () => {},
          onConnectSonyUsb: () => {},
          onTriggerShutter: () => {},
          nextPhotoEffect: "sync_previous",
          onCycleNextPhotoEffect: () => {},
          followLatestPhoto: true,
          onToggleFollowLatestPhoto: () => {},
          importFormat: "jpeg_only",
          onCycleImportFormat: () => {},
        }),
      );
      expect(genericTetherHtml).toContain("Canon EOS R6");
      expect(genericTetherHtml).toContain("拍一张传一张");
    } finally {
      if (prevWindow === undefined) {
        delete (globalThis as { window?: unknown }).window;
      } else {
        (globalThis as { window?: unknown }).window = prevWindow;
      }
    }
  });
});

describe("Portrait Craft Mobile SSR UI smoke test", () => {
  it("opens on minimalist Projects Home with today's date, dual hero cards, preset showcase, and zero verbose copy", () => {
    const todayName = formatDateProjectName(new Date(), []);
    const html = renderToStaticMarkup(React.createElement(App));
    expect(html).toContain("创建项目");
    expect(html).toContain("联机拍摄");
    expect(html).toContain("最近项目");
    expect(html).toContain("风格预设");
    expect(html).toContain("首页");
    expect(html).toContain("项目");
    expect(html).toContain("联机");
    expect(html).toContain(todayName);
    expect(html).not.toContain("60fps");
    expect(html).not.toContain("WebGL2");
    expect(html).not.toContain("离线暗房");
    expect(html).not.toContain("pc-topbar");
  });

  it("persists and restores full original photo files across project reopen and cascades deletion (P1-2)", async () => {
    const store = new MobileProjectStore(true);
    const project = await store.createProject("外景人像原片持久化");
    const rawBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4, 5]);
    const originalFile = new File([rawBytes], "DSC09876.JPG", { type: "image/jpeg" });

    await store.savePhotoOriginalBlob("photo_orig_1", project.id, originalFile, originalFile.name);
    await store.upsertProjectPhoto({
      id: "photo_orig_1",
      projectId: project.id,
      name: originalFile.name,
      origin: "camera_watch",
      isRaw: false,
      sizeBytes: rawBytes.byteLength,
      hasPersistedOriginal: true,
      persistedPreviewDataUrl: "data:image/jpeg;base64,/9j/4AAQ",
      recipe: createDefaultColorRecipe(),
      strengths: createDefaultPortraitStrengths(),
      presetId: null,
      backendPreset: "natural_family",
      addedAt: new Date().toISOString(),
    });

    const loadedRecords = await store.loadProjectPhotos(project.id);
    expect(loadedRecords).toHaveLength(1);
    expect(loadedRecords[0].hasPersistedOriginal).toBe(true);

    const restored = await store.loadPhotoOriginalFile("photo_orig_1");
    expect(restored).not.toBeNull();
    expect(restored!.name).toBe("DSC09876.JPG");
    expect(restored!.size).toBe(rawBytes.byteLength);

    await store.deleteProject(project.id);
    expect(await store.hasPhotoOriginalBlob("photo_orig_1")).toBe(false);
    expect(await store.loadPhotoOriginalFile("photo_orig_1")).toBeNull();
  });

  it("never acks or deletes native USB capture cache before durable persistence succeeds (P1-2)", async () => {
    const pending: SonyPendingCaptureItem[] = [
      {
        captureId: "cap_durable_1",
        filename: "DSC00099.ARW",
        sizeBytes: 24_000_000,
        isRaw: true,
        createdAtMs: Date.now(),
      },
    ];
    const events: string[] = [];
    const acked: string[] = [];
    const retryMap = new Map<string, number>();

    // Failure during persistence must NOT ack native cache even after exceeding maxRetries
    const failedRun = await drainPendingSonyCapturesInOrder({
      port: 45123,
      pendingCaptures: pending,
      importFormat: "raw_and_jpeg",
      retryCounts: retryMap,
      maxRetries: 0,
      fetchFile: async (_port, item) =>
        new File([new Uint8Array([9, 8, 7])], item.filename, { type: "application/octet-stream" }),
      onIngestFile: async () => {
        events.push("persist_failed");
        throw new Error("IndexedDB quota exceeded");
      },
      onAck: (id) => {
        acked.push(id);
        return true;
      },
    });
    expect(failedRun.failedCount).toBe(1);
    expect(acked).toEqual([]);

    // Returning false (not persisted) must also NOT ack native cache
    const skippedRun = await drainPendingSonyCapturesInOrder({
      port: 45123,
      pendingCaptures: pending,
      importFormat: "raw_and_jpeg",
      retryCounts: new Map<string, number>(),
      fetchFile: async (_port, item) =>
        new File([new Uint8Array([9, 8, 7])], item.filename, { type: "application/octet-stream" }),
      onIngestFile: async () => false,
      onAck: (id) => {
        acked.push(id);
        return true;
      },
    });
    expect(skippedRun.skippedCount).toBe(1);
    expect(acked).toEqual([]);

    // Success strictly orders persist completion BEFORE ack
    const okRun = await drainPendingSonyCapturesInOrder({
      port: 45123,
      pendingCaptures: pending,
      importFormat: "raw_and_jpeg",
      retryCounts: new Map<string, number>(),
      fetchFile: async (_port, item) =>
        new File([new Uint8Array([9, 8, 7])], item.filename, { type: "application/octet-stream" }),
      onIngestFile: async () => {
        events.push("persisted_ok");
        return true;
      },
      onAck: (id) => {
        events.push(`ack:${id}`);
        acked.push(id);
        return true;
      },
    });
    expect(okRun.importedCount).toBe(1);
    expect(acked).toEqual(["cap_durable_1"]);
    expect(events).toEqual(["persist_failed", "persisted_ok", "ack:cap_durable_1"]);
  });
});

describe("PCM3 unified multi-channel routing, embedded tsnet & resumable chunk upload", () => {
  const SAMPLE_NODE_INFO = {
    hostname: "Studio-RTX4090",
    version: "0.2.2",
    gpu_name: "NVIDIA GeForce RTX 4090",
    vram_total_mb: 24576,
    effective_tier: "ultra",
    foundation_ready: true,
    mobile_inbox_dir: "D:/Inbox",
  };

  const SAMPLE_V3_TICKET = {
    v: 3 as const,
    host: "Studio-RTX4090",
    token: "unified_pcm3_token_0123456789abcdef0123456789ab",
    lanUrls: ["http://192.168.1.88:8765"],
    tailscale: {
      hostname: "portrait-craft-pc",
      dnsName: "portrait-craft-pc.tail9999.ts.net",
      ips: ["100.88.12.34"],
      port: 8765,
      controlUrl: null,
      embeddedTsnet: true,
    },
    iroh: {
      endpointId: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      relayUrl: "https://relay.example.com/",
      directAddrs: ["192.168.1.88:51234"],
    },
  };

  it("round-trips PCM3 unified pairing tickets and validates malformed codes", () => {
    const code = encodeUnifiedPairingCode(SAMPLE_V3_TICKET);
    expect(isUnifiedPairingCode(code)).toBe(true);
    const decoded = parseUnifiedPairingCode(code);
    expect(decoded.v).toBe(3);
    expect(decoded.lanUrls).toEqual(["http://192.168.1.88:8765"]);
    expect(decoded.tailscale?.ips).toEqual(["100.88.12.34"]);
    expect(decoded.iroh?.endpointId).toBe(SAMPLE_V3_TICKET.iroh.endpointId);
    expect(() => parseUnifiedPairingCode("PCM2:invalid")).toThrow();
  });

  it("prefers LAN direct -> System Tailscale -> Embedded tsnet -> Backup iroh via Happy Eyeballs", async () => {
    const code = encodeUnifiedPairingCode(SAMPLE_V3_TICKET);

    // 1. Same Wi-Fi -> hits lan_direct immediately without touching tsnet or iroh
    const tsnetSpy = vi.fn();
    const irohSpy = vi.fn();
    const lanFetch = vi.fn(async (url: string | URL) => {
      if (String(url).includes("192.168.1.88")) {
        return new Response(JSON.stringify(SAMPLE_NODE_INFO), { status: 200 });
      }
      throw new Error("unreachable");
    });
    const lanConn = await connectWithPairingCode(code, lanFetch as unknown as typeof fetch, {
      tsnetStarter: tsnetSpy,
      p2pOpener: irohSpy,
      directProbeTimeoutMs: 200,
    });
    expect(lanConn.transportMode).toBe("lan_direct");
    expect(formatHomeRigRouteBadge(lanConn)).toContain("局域网直连");
    expect(tsnetSpy).not.toHaveBeenCalled();
    expect(irohSpy).not.toHaveBeenCalled();

    // 2. Outside LAN, system Tailscale active -> hits system_tailscale
    const sysTsFetch = vi.fn(async (url: string | URL) => {
      if (String(url).includes("100.88.12.34")) {
        return new Response(JSON.stringify(SAMPLE_NODE_INFO), { status: 200 });
      }
      throw new Error("timeout");
    });
    const sysConn = await connectWithPairingCode(code, sysTsFetch as unknown as typeof fetch, {
      tsnetStarter: tsnetSpy,
      p2pOpener: irohSpy,
      directProbeTimeoutMs: 200,
    });
    expect(sysConn.transportMode).toBe("system_tailscale");
    expect(formatHomeRigRouteBadge(sysConn)).toContain("系统 Tailscale");
    expect(tsnetSpy).not.toHaveBeenCalled();

    // 3. Outside LAN without system Tailscale -> activates embedded tsnet & surfaces real DERP region
    const tsnetStarter = vi.fn(async () => ({
      available: true,
      active: true,
      backendState: "Running",
      needsLogin: false,
      localProxyUrl: "http://127.0.0.1:41234",
      tailscaleIps: ["100.88.12.99"],
      routeMode: "tailscale_derp" as const,
      derpRegion: "HKG",
      rttMs: 68,
    }));
    const tsProxyFetch = vi.fn(async (url: string | URL) => {
      if (String(url).startsWith("http://127.0.0.1:41234")) {
        return new Response(JSON.stringify(SAMPLE_NODE_INFO), { status: 200 });
      }
      throw new Error("unreachable");
    });
    const tsConn = await connectWithPairingCode(code, tsProxyFetch as unknown as typeof fetch, {
      tsnetStarter,
      p2pOpener: irohSpy,
      directProbeTimeoutMs: 200,
    });
    expect(tsConn.transportMode).toBe("embedded_tsnet");
    expect(tsConn.tsnetRouteMode).toBe("tailscale_derp");
    expect(tsConn.tsnetDerpRegion).toBe("HKG");
    expect(formatHomeRigRouteBadge(tsConn)).toBe("Tailscale DERP 中继 (HKG) · 68ms");

    // 4. Embedded tsnet unavailable -> cleanly falls back to backup iroh channel
    const failingTsnet = vi.fn(async () => {
      throw new Error("aar not bundled");
    });
    const backupIroh = vi.fn(async () => ({
      active: true,
      localProxyUrl: "http://127.0.0.1:42222",
      targetEndpointId: SAMPLE_V3_TICKET.iroh.endpointId,
      clientEndpointId: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
      routeMode: "p2p_direct" as const,
      selectedRemoteAddr: "114.22.10.5:51234",
      rttMs: 32,
      relayUrl: "https://relay.example.com/",
    }));
    const irohProxyFetch = vi.fn(async (url: string | URL) => {
      if (String(url).startsWith("http://127.0.0.1:42222")) {
        return new Response(JSON.stringify(SAMPLE_NODE_INFO), { status: 200 });
      }
      throw new Error("unreachable");
    });
    const fallbackConn = await connectWithPairingCode(
      code,
      irohProxyFetch as unknown as typeof fetch,
      {
        tsnetStarter: failingTsnet,
        p2pOpener: backupIroh,
        directProbeTimeoutMs: 200,
      },
    );
    expect(fallbackConn.transportMode).toBe("p2p_hole_punch");
    expect(formatHomeRigRouteBadge(fallbackConn)).toBe("备用 iroh P2P · 32ms");
  });

  it("injects portrait_tsnet.aar dependency idempotently in app/build.gradle.kts", () => {
    const sampleGradle = `android {\n  defaultConfig {\n    manifestPlaceholders["usesCleartextTraffic"] = "false"\n  }\n}\ndependencies {\n    implementation("androidx.core:core-ktx:1.13.1")\n}\n`;
    const once = patchAppBuildGradleKts(sampleGradle, { includeTsnetAar: true });
    expect(once).toContain('manifestPlaceholders["usesCleartextTraffic"] = "true"');
    expect(once).toContain('implementation(files("libs/portrait_tsnet.aar"))');
    const twice = patchAppBuildGradleKts(once, { includeTsnetAar: true });
    expect(twice).toBe(once);
  });

  it("retries failed chunks on transient 5G jitter and completes resumable upload", async () => {
    const totalBytes = 256 * 1024;
    const raw = new Uint8Array(totalBytes);
    for (let i = 0; i < totalBytes; i += 1) raw[i] = i % 251;
    const bigFile = new File([raw], "DSC01234.ARW", { type: "application/octet-stream" });

    const receivedChunks = new Map<number, Uint8Array>();
    let chunk1Failures = 0;
    const progressEvents: number[] = [];

    const mockFetch = vi.fn(async (input: string | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/remote/upload/init")) {
        return new Response(
          JSON.stringify({ upload_id: "up_test_01", chunk_size: 64 * 1024, total_chunks: 4 }),
          { status: 200 },
        );
      }
      if (url.includes("/api/remote/upload/up_test_01/chunk")) {
        const idx = Number(new URL(url).searchParams.get("index"));
        if (idx === 1 && chunk1Failures < 2) {
          chunk1Failures += 1;
          throw new Error("5G packet drop");
        }
        const bytes = new Uint8Array(init?.body as ArrayBuffer);
        receivedChunks.set(idx, bytes);
        return new Response(JSON.stringify({ ok: true, index: idx, size: bytes.length }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/remote/upload/up_test_01/complete")) {
        expect(receivedChunks.size).toBe(4);
        let assembledLen = 0;
        for (let i = 0; i < 4; i += 1) assembledLen += receivedChunks.get(i)!.length;
        expect(assembledLen).toBe(totalBytes);
        return new Response(
          JSON.stringify({
            staged_path: "D:/Inbox/DSC01234_abc.arw",
            filename: "DSC01234_abc.arw",
            size_bytes: totalBytes,
            sha256: "deadbeef",
            is_raw: true,
          }),
          { status: 200 },
        );
      }
      return new Response("not found", { status: 404 });
    });

    const result = await uploadMobilePhotoToHomeRig(
      { baseUrl: "http://127.0.0.1:41234", token: "tok_1234567890" },
      bigFile,
      mockFetch as unknown as typeof fetch,
      {
        chunkThresholdBytes: 100 * 1024,
        chunkSizeBytes: 64 * 1024,
        maxChunkRetries: 3,
        retryBaseDelayMs: 0,
        onProgress: (p) => progressEvents.push(p.percent),
      },
    );

    expect(chunk1Failures).toBe(2);
    expect(result.staged_path).toBe("D:/Inbox/DSC01234_abc.arw");
    expect(result.is_raw).toBe(true);
    expect(progressEvents[progressEvents.length - 1]).toBe(100);
  });
});

describe("Mobile <-> Desktop project auto-sync & edit ingest", () => {
  const DESKTOP_PROJ_ID = "0123456789abcdef";
  const CONN = { baseUrl: "http://127.0.0.1:41234", token: "mobile_sync_token_123456" };

  it("idempotently syncs a mobile shoot project and persists desktopProjectId in MobileProjectStore", async () => {
    const store = new MobileProjectStore(true);
    const localProj = await store.createProject("2026-12-10 外景写真", "golden_film");
    expect(localProj.desktopProjectId).toBeNull();

    let capturedBody: Record<string, unknown> | null = null;
    const mockFetch = vi.fn(async (input: string | URL, init?: RequestInit) => {
      expect(String(input)).toBe("http://127.0.0.1:41234/api/remote/projects/sync");
      expect(init?.method).toBe("POST");
      capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(
        JSON.stringify({
          created: true,
          project: {
            project_id: DESKTOP_PROJ_ID,
            project_name: "2026-12-10 外景写真",
            status: "retouching",
            source: "mobile_tether",
            mobile_project_id: localProj.id,
            photo_count: 0,
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const synced = await syncMobileProjectToHomeRig(
      CONN,
      {
        mobileProjectId: localProj.id,
        projectName: localProj.name,
        autoPresetId: localProj.autoPresetId,
        backendPreset: "warm_editorial",
      },
      mockFetch as unknown as typeof fetch,
    );

    expect(synced.created).toBe(true);
    expect(synced.project.project_id).toBe(DESKTOP_PROJ_ID);
    expect(capturedBody).toMatchObject({
      mobile_project_id: localProj.id,
      project_name: "2026-12-10 外景写真",
      auto_preset_id: "golden_film",
      backend_preset: "warm_editorial",
    });

    const updated = await store.setProjectDesktopId(localProj.id, synced.project.project_id);
    expect(updated?.desktopProjectId).toBe(DESKTOP_PROJ_ID);
    const reloaded = (await store.listProjects()).find((p) => p.id === localProj.id);
    expect(reloaded?.desktopProjectId).toBe(DESKTOP_PROJ_ID);
  });

  it("forwards valid 16-hex project_id on both single and chunked uploads while ignoring invalid IDs", async () => {
    const singleBodies: Array<Record<string, unknown>> = [];
    const singleFetch = vi.fn(async (input: string | URL, init?: RequestInit) => {
      expect(String(input)).toBe("http://127.0.0.1:41234/api/remote/upload");
      singleBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      return new Response(
        JSON.stringify({
          staged_path: `D:/Inbox/${DESKTOP_PROJ_ID}/shot1.jpg`,
          filename: "shot1.jpg",
          size_bytes: 16,
          sha256: "a".repeat(64),
          is_raw: false,
        }),
        { status: 200 },
      );
    });

    await uploadMobilePhotoToHomeRig(
      CONN,
      { name: "shot1.jpg", dataBase64: "data:image/jpeg;base64,/9j/4AAQ" },
      singleFetch as unknown as typeof fetch,
      { projectId: DESKTOP_PROJ_ID },
    );
    await uploadMobilePhotoToHomeRig(
      CONN,
      { name: "shot2.jpg", dataBase64: "data:image/jpeg;base64,/9j/4AAQ" },
      singleFetch as unknown as typeof fetch,
      { projectId: "../bad_id" },
    );
    expect(singleBodies[0].project_id).toBe(DESKTOP_PROJ_ID);
    expect(singleBodies[1].project_id).toBeUndefined();

    // Chunked init path also forwards project_id
    let initBody: Record<string, unknown> | null = null;
    const chunkedFile = new File([new Uint8Array(128 * 1024)], "DSC09999.ARW");
    const chunkedFetch = vi.fn(async (input: string | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/remote/upload/init")) {
        initBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return new Response(
          JSON.stringify({ upload_id: "up_proj_01", chunk_size: 64 * 1024, total_chunks: 2 }),
          { status: 200 },
        );
      }
      if (url.includes("/chunk")) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response(
        JSON.stringify({
          staged_path: `D:/Inbox/${DESKTOP_PROJ_ID}/DSC09999.arw`,
          filename: "DSC09999.arw",
          size_bytes: 128 * 1024,
          sha256: "b".repeat(64),
          is_raw: true,
        }),
        { status: 200 },
      );
    });

    await uploadMobilePhotoToHomeRig(CONN, chunkedFile, chunkedFetch as unknown as typeof fetch, {
      projectId: DESKTOP_PROJ_ID,
      chunkThresholdBytes: 64 * 1024,
      chunkSizeBytes: 64 * 1024,
      retryBaseDelayMs: 0,
    });
    expect(initBody).toMatchObject({
      filename: "DSC09999.ARW",
      project_id: DESKTOP_PROJ_ID,
    });
  });

  it("ingests uploaded photo with color grading, portrait retouch, reshape, scene AI, per-face edits, and preset info", async () => {
    const recipe = createDefaultColorRecipe();
    recipe.exposure = 0.45;
    recipe.temperature = 0.2;
    recipe.vignette = -18;
    recipe.hsl.orange = { hue: 4, saturation: -0.1, lightness: 0.15 };

    const strengths = createDefaultPortraitStrengths();
    strengths.skin_smoothing = 0.55;
    strengths.blemish_removal = 0.7;

    const reshape = createDefaultReshapeStrengths();
    reshape.jaw_slim = 0.25;

    const sceneAi = createDefaultSceneAiSettings();
    sceneAi.relightPreset = "warm_sunset";
    sceneAi.relightStrength = 40;

    let ingestBody: Record<string, unknown> | null = null;
    const mockFetch = vi.fn(async (input: string | URL, init?: RequestInit) => {
      expect(String(input)).toBe(
        `http://127.0.0.1:41234/api/remote/projects/${DESKTOP_PROJ_ID}/ingest`,
      );
      expect(init?.method).toBe("POST");
      ingestBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(
        JSON.stringify({
          project: {
            project_id: DESKTOP_PROJ_ID,
            project_name: "2026-12-10 外景写真",
            status: "retouching",
            photo_count: 1,
          },
          staged_path: `D:/Inbox/${DESKTOP_PROJ_ID}/DSC09999.arw`,
          imported: true,
          preserved_desktop_edits: false,
        }),
        { status: 200 },
      );
    });

    const result = await ingestPhotoToHomeProject(
      CONN,
      DESKTOP_PROJ_ID,
      {
        stagedPath: `D:/Inbox/${DESKTOP_PROJ_ID}/DSC09999.arw`,
        mobilePhotoId: "camera_watch_001",
        filename: "DSC09999.ARW",
        sourceSha256: "c".repeat(64),
        recipe,
        strengths,
        reshape,
        sceneAi,
        perFaceOverrides: { 0: { skin_smoothing: 0.65, eye_size: 0.12 } },
        presetId: "golden_film",
        presetName: "暖阳胶片",
        backendPreset: "warm_editorial",
      },
      mockFetch as unknown as typeof fetch,
    );

    expect(result.imported).toBe(true);
    expect(result.preserved_desktop_edits).toBe(false);
    expect(ingestBody).not.toBeNull();
    const body = ingestBody as unknown as Record<string, unknown>;
    expect(body).toMatchObject({
      staged_path: `D:/Inbox/${DESKTOP_PROJ_ID}/DSC09999.arw`,
      mobile_photo_id: "camera_watch_001",
      filename: "DSC09999.ARW",
      source_sha256: "c".repeat(64),
      preset: "warm_editorial",
      mobile_preset_id: "golden_film",
      mobile_preset_name: "暖阳胶片",
    });
    expect(body.strength_overrides).toMatchObject({
      skin_smoothing: 0.55,
      blemish_removal: 0.7,
      jaw_slim: 0.25,
      allow_face_reshape: true,
    });
    expect(body.face_edits).toEqual([
      { face_index: 0, overrides: { skin_smoothing: 0.65, eye_size: 0.12 } },
    ]);
    const adj = body.adjustments as Record<string, unknown>;
    expect((adj.color as Record<string, unknown>).exposure).toBe(0.45);
    expect(adj.vignette_amount).toBe(-18);
    expect((adj.relight as Record<string, unknown>).preset).toBe("warm_sunset");
  });

  it("fetches workstation Preset v2 catalog and forwards v2_combo_id / portrait+scene slots to preview & ingest", async () => {
    const fetchCatalog = vi.fn(async (input: string | URL) => {
      expect(String(input)).toBe("http://127.0.0.1:41234/api/remote/presets/v2");
      return new Response(
        JSON.stringify({
          count: 1,
          presets: [
            {
              id: "builtin:combo:hk_night_flash_suite",
              kind: "combo",
              name: "港风闪光夜景",
              category: "夜景氛围",
              tags: ["港风"],
              description: "港风闪光夜景",
              builtin: true,
              favorite: false,
              swatch: "vintage_hk",
              child_safe: false,
              origin_source: "native",
            },
          ],
        }),
        { status: 200 },
      );
    });
    const list = await fetchHomeRigPresetsV2(CONN, fetchCatalog as unknown as typeof fetch);
    expect(list).toHaveLength(1);
    expect(list[0].id).toBe("builtin:combo:hk_night_flash_suite");

    let previewPayload: Record<string, unknown> | null = null;
    const fetchPreview = vi.fn(async (input: string | URL, init?: RequestInit) => {
      expect(String(input)).toBe("http://127.0.0.1:41234/api/remote/preview-webp");
      previewPayload = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(
        JSON.stringify({
          before: "data:image/webp;base64,AA==",
          after: "data:image/webp;base64,BB==",
          faces: 1,
          source_size: [1000, 1500],
          framed_size: [800, 1200],
        }),
        { status: 200 },
      );
    });
    await requestHomeRigWebpPreview(
      CONN,
      "D:/Inbox/shot.jpg",
      createDefaultColorRecipe(),
      createDefaultPortraitStrengths(),
      {
        v2Selection: {
          portraitId: "builtin:portrait:hk_vintage_bone",
          sceneId: "builtin:scene:night_flash_hk",
        },
      },
      fetchPreview as unknown as typeof fetch,
    );
    expect(previewPayload).toMatchObject({
      v2_portrait_id: "builtin:portrait:hk_vintage_bone",
      v2_scene_id: "builtin:scene:night_flash_hk",
    });
  });

  it("discovers all 12 native Kotlin camera/FTP bridge files and renders multi-brand + wireless FTP controls", () => {
    const ktFiles = listNativeBridgeKotlinFiles();
    expect(ktFiles.length).toBeGreaterThanOrEqual(12);
    expect(ktFiles).toContain("PtpIoChannel.kt");
    expect(ktFiles).toContain("PtpTransport.kt");
    expect(ktFiles).toContain("CameraSessionAdapter.kt");
    expect(ktFiles).toContain("SonySdioAdapter.kt");
    expect(ktFiles).toContain("CanonEosAdapter.kt");
    expect(ktFiles).toContain("NikonMtpAdapter.kt");
    expect(ktFiles).toContain("FujifilmPtpAdapter.kt");
    expect(ktFiles).toContain("PanasonicLumixAdapter.kt");
    expect(ktFiles).toContain("GenericPtpAdapter.kt");
    expect(ktFiles).toContain("EmbeddedFtpReceiver.kt");
    expect(ktFiles).toContain("SonyPtpUsbDriver.kt");
    expect(ktFiles).toContain("PortraitCraftAndroidBridge.kt");

    const canonStatus = normalizeUsbStatus(
      JSON.stringify({
        state: "connected",
        brand: "canon",
        protocolMode: "canon_eos",
        supportsLiveView: true,
        supportsRemoteShutter: true,
        pcRemoteActive: true,
        model: "Canon EOS R5",
        vendorId: 0x04a9,
      }),
    );
    expect(canonStatus.protocolMode).toBe("canon_eos");
    expect(formatCameraProtocolLabel(canonStatus)).toBe("Canon EOS");

    const nikonStatus = normalizeUsbStatus(
      JSON.stringify({
        state: "connected",
        brand: "nikon",
        protocolMode: "nikon_mtp",
        supportsLiveView: true,
        supportsRemoteShutter: true,
        pcRemoteActive: true,
        model: "Nikon Z 8",
      }),
    );
    expect(formatCameraProtocolLabel(nikonStatus)).toBe("Nikon MTP");

    const fujiNoLvStatus = normalizeUsbStatus(
      JSON.stringify({
        state: "connected",
        brand: "fujifilm",
        protocolMode: "fujifilm_tether",
        supportsLiveView: false,
        supportsRemoteShutter: false,
        pcRemoteActive: true,
        model: "FUJIFILM X-T5",
      }),
    );
    expect(formatCameraProtocolLabel(fujiNoLvStatus)).toBe("Fujifilm");

    const ftpStatus = normalizeWirelessFtpStatus(
      JSON.stringify({
        running: true,
        port: 2121,
        hostIps: ["192.168.43.1"],
        username: "pc",
        password: "482910",
        receivedCount: 3,
        lastFilename: "EOS_0003.CR3",
      }),
    );
    expect(ftpStatus.running).toBe(true);
    expect(ftpStatus.hostIps[0]).toBe("192.168.43.1");

    const html = renderToStaticMarkup(
      React.createElement(MobileBottomControls, {
        activeTab: "tether",
        onTabChange: () => {},
        drawerCollapsed: false,
        onToggleDrawerCollapsed: () => {},
        onBackFromBar: () => {},
        presets: MOBILE_BUILTIN_PRESETS,
        activePresetId: null,
        previewThumbUrl: "/assets/sample-portrait.jpg",
        onApplyPreset: () => {},
        onClearPreset: () => {},
        onImportXmpClick: () => {},
        sonyUsbStatus: fujiNoLvStatus,
        wirelessFtpStatus: ftpStatus,
        wirelessFtpSupported: true,
        onToggleWirelessFtp: () => {},
        onCopyWirelessFtpConfig: () => {},
        onCopyCameraDiagnostics: () => {},
        liveMonitorOpen: false,
        assist: createDefaultMonitorAssist(),
        onToggleAssist: () => {},
        onToggleLiveMonitor: () => {},
        onConnectSonyUsb: () => {},
        onTriggerShutter: () => {},
        nextPhotoEffect: "sync_previous",
        onCycleNextPhotoEffect: () => {},
        followLatestPhoto: true,
        onToggleFollowLatestPhoto: () => {},
        importFormat: "raw_and_jpeg",
        onCycleImportFormat: () => {},
      }),
    );
    expect(html).toContain("FUJIFILM X-T5");
    expect(html).toContain("Fujifilm · 已连接");
    expect(html).toContain("诊断");
    expect(html).toContain("无线 FTP 直传");
    expect(html).toContain("运行中 · 已收 3 张");
    expect(html).toContain("192.168.43.1:2121");
    expect(html).toContain("pc / 482910");
    // Fujifilm status explicitly reported supportsLiveView=false & supportsRemoteShutter=false
    expect(html).not.toContain(">取景<");
    expect(html).not.toContain(">快门<");

    // Audit F6 regression: when wireless FTP is active and USB is unplugged (no_device),
    // hide noisy "no USB device" warning so wireless-only photographers get a clean panel.
    const wirelessOnlyHtml = renderToStaticMarkup(
      React.createElement(MobileBottomControls, {
        activeTab: "tether",
        onTabChange: () => {},
        drawerCollapsed: false,
        onToggleDrawerCollapsed: () => {},
        onBackFromBar: () => {},
        presets: MOBILE_BUILTIN_PRESETS,
        activePresetId: null,
        previewThumbUrl: "/assets/sample-portrait.jpg",
        onApplyPreset: () => {},
        onClearPreset: () => {},
        onImportXmpClick: () => {},
        sonyUsbStatus: {
          ...DEFAULT_SONY_USB_STATUS,
          state: "no_device",
          hintMessage: "未检测到外接 USB 相机",
        },
        wirelessFtpStatus: ftpStatus,
        wirelessFtpSupported: true,
        onToggleWirelessFtp: () => {},
        liveMonitorOpen: false,
        assist: createDefaultMonitorAssist(),
        onToggleAssist: () => {},
        onToggleLiveMonitor: () => {},
        onConnectSonyUsb: () => {},
        onTriggerShutter: () => {},
        nextPhotoEffect: "sync_previous",
        onCycleNextPhotoEffect: () => {},
        followLatestPhoto: true,
        onToggleFollowLatestPhoto: () => {},
        importFormat: "raw_and_jpeg",
        onCycleImportFormat: () => {},
      }),
    );
    expect(wirelessOnlyHtml).toContain("192.168.43.1:2121");
    expect(wirelessOnlyHtml).not.toContain("未检测到外接 USB 相机");
  });

  it("uses non-blocking Android async callback bridge for tsnet start/logout with legacy sync fallback", async () => {
    const prevWindow = (globalThis as { window?: unknown }).window;
    const syncStartSpy = vi.fn();
    const syncLogoutSpy = vi.fn();
    const asyncStartSpy = vi.fn((_cfg: string, cbId: string) => {
      setTimeout(() => {
        const win = (globalThis as { window?: { __PORTRAIT_CRAFT_TSNET_RESOLVE__?: (id: string, json: string) => void } }).window;
        win?.__PORTRAIT_CRAFT_TSNET_RESOLVE__?.(
          cbId,
          JSON.stringify({
            available: true,
            active: true,
            backendState: "Running",
            needsLogin: false,
            localProxyUrl: "http://127.0.0.1:45555",
            tailscaleIps: ["100.88.12.99"],
            routeMode: "tailscale_p2p",
            rttMs: 14,
          }),
        );
      }, 0);
    });
    const asyncLogoutSpy = vi.fn((cbId: string) => {
      setTimeout(() => {
        const win = (globalThis as { window?: { __PORTRAIT_CRAFT_TSNET_RESOLVE__?: (id: string, json: string) => void } }).window;
        win?.__PORTRAIT_CRAFT_TSNET_RESOLVE__?.(
          cbId,
          JSON.stringify({
            available: true,
            active: false,
            backendState: "Stopped",
            needsLogin: false,
            tailscaleIps: [],
            routeMode: "disconnected",
          }),
        );
      }, 0);
    });

    try {
      (globalThis as { window?: unknown }).window = {
        __PORTRAIT_CRAFT_ANDROID__: {
          startTsnetClient: syncStartSpy,
          startTsnetClientAsync: asyncStartSpy,
          logoutTsnetClient: syncLogoutSpy,
          logoutTsnetClientAsync: asyncLogoutSpy,
        },
      };

      const started = await startEmbeddedTsnetClient({
        targetHost: "100.88.12.34",
        targetPort: 8765,
        token: "test_token_1234567890",
      });
      expect(asyncStartSpy).toHaveBeenCalledTimes(1);
      expect(syncStartSpy).not.toHaveBeenCalled();
      expect(started.active).toBe(true);
      expect(started.localProxyUrl).toBe("http://127.0.0.1:45555");

      const loggedOut = await logoutEmbeddedTsnetClient();
      expect(asyncLogoutSpy).toHaveBeenCalledTimes(1);
      expect(syncLogoutSpy).not.toHaveBeenCalled();
      expect(loggedOut.active).toBe(false);
      expect(loggedOut.backendState).toBe("Stopped");

      // Legacy native bridge exposing only synchronous methods still works transparently.
      const legacySyncStart = vi.fn(() =>
        JSON.stringify({
          available: true,
          active: true,
          backendState: "Running",
          needsLogin: false,
          localProxyUrl: "http://127.0.0.1:46666",
          tailscaleIps: ["100.88.12.100"],
          routeMode: "tailscale_derp",
        }),
      );
      (globalThis as { window?: unknown }).window = {
        __PORTRAIT_CRAFT_ANDROID__: {
          startTsnetClient: legacySyncStart,
        },
      };
      const legacyStarted = await startEmbeddedTsnetClient({
        targetHost: "100.88.12.34",
        targetPort: 8765,
        token: "test_token_1234567890",
      });
      expect(legacySyncStart).toHaveBeenCalledTimes(1);
      expect(legacyStarted.localProxyUrl).toBe("http://127.0.0.1:46666");
    } finally {
      if (prevWindow === undefined) {
        delete (globalThis as { window?: unknown }).window;
      } else {
        (globalThis as { window?: unknown }).window = prevWindow;
      }
    }
  });

  it("enables HomeRigConnectSheet upload button when photo original is persisted in IndexedDB without live File ref", () => {
    const baseConnection = {
      baseUrl: "http://127.0.0.1:41234",
      token: "tok_1234567890abcdef",
      connected: true,
      latencyMs: 12,
      nodeInfo: {
        hostname: "Studio-RTX4090",
        version: "0.4.1",
        gpu_name: "RTX 4090",
        vram_total_mb: 24576,
        effective_tier: "ultra",
        foundation_ready: true,
        mobile_inbox_dir: "D:/Inbox",
      },
      lastError: null,
      transportMode: "embedded_tsnet" as const,
      tsnetRouteMode: "tailscale_p2p" as const,
    };

    const noopAsync = async () => {};
    const persistedOnlyHtml = renderToStaticMarkup(
      React.createElement(HomeRigConnectSheet, {
        open: true,
        onClose: () => {},
        connection: baseConnection,
        computeSource: "home_rig",
        currentPhoto: {
          id: "p_reopened_raw",
          name: "DSC00777.ARW",
          origin: "camera_watch",
          localPreviewUrl: "data:image/jpeg;base64,AA==",
          localFile: null,
          hasPersistedOriginal: true,
          remotePath: null,
          remoteAfterUrl: null,
          remoteBeforeUrl: null,
          isRaw: true,
        },
        uploadMode: "original_raw",
        onChangeUploadMode: () => {},
        onConnectPairingCode: noopAsync,
        onConnectManualP2p: noopAsync,
        onConnectManual: noopAsync,
        onRefreshP2pStatus: noopAsync,
        onDisconnect: () => {},
        onSwitchComputeSource: () => {},
        onUploadCurrentPhoto: noopAsync,
        onBrowseHomeFolder: async () => [],
        onSelectRemoteImage: noopAsync,
        activeTether: null,
        onStartRemoteTether: noopAsync,
        onStopRemoteTether: noopAsync,
      }),
    );
    expect(persistedOnlyHtml).toContain("发送 DSC00777.ARW");
    expect(persistedOnlyHtml).not.toMatch(/<button[^>]*disabled=""[^>]*><span>发送 DSC00777\.ARW<\/span><\/button>/);

    const missingOriginalHtml = renderToStaticMarkup(
      React.createElement(HomeRigConnectSheet, {
        open: true,
        onClose: () => {},
        connection: baseConnection,
        computeSource: "home_rig",
        currentPhoto: {
          id: "p_thumb_only",
          name: "THUMB.JPG",
          origin: "phone_local",
          localPreviewUrl: "data:image/jpeg;base64,AA==",
          localFile: null,
          hasPersistedOriginal: false,
          remotePath: null,
          remoteAfterUrl: null,
          remoteBeforeUrl: null,
          isRaw: false,
        },
        uploadMode: "smart_preview",
        onChangeUploadMode: () => {},
        onConnectPairingCode: noopAsync,
        onConnectManualP2p: noopAsync,
        onConnectManual: noopAsync,
        onRefreshP2pStatus: noopAsync,
        onDisconnect: () => {},
        onSwitchComputeSource: () => {},
        onUploadCurrentPhoto: noopAsync,
        onBrowseHomeFolder: async () => [],
        onSelectRemoteImage: noopAsync,
        activeTether: null,
        onStartRemoteTether: noopAsync,
        onStopRemoteTether: noopAsync,
      }),
    );
    expect(missingOriginalHtml).toContain("本地原片缺失，请重新导入");
    expect(missingOriginalHtml).toContain("disabled");
  });

  it("marks connection offline with error details instead of swallowing refresh probe failures", async () => {
    const onlineNode = {
      hostname: "Studio-PC",
      version: "0.4.1",
      gpu_name: "RTX 4090",
      vram_total_mb: 24576,
      effective_tier: "ultra",
      foundation_ready: true,
      mobile_inbox_dir: "D:/Inbox",
    };

    // 1. Direct LAN probe failure must NOT keep connected: true.
    const failingFetch = vi.fn(async () => {
      throw new Error("ECONNREFUSED");
    });
    const lanAfter = await refreshHomeRigP2pStatus(
      {
        baseUrl: "http://192.168.1.88:8765",
        token: "tok_1234567890",
        connected: true,
        latencyMs: 8,
        nodeInfo: onlineNode,
        lastError: null,
        transportMode: "lan_direct",
      },
      undefined,
      undefined,
      failingFetch as unknown as typeof fetch,
      { verifyReachability: true },
    );
    expect(lanAfter.connected).toBe(false);
    expect(lanAfter.latencyMs).toBeNull();
    expect(lanAfter.lastError).toContain("ECONNREFUSED");

    // 2. Inactive P2P tunnel must transition to disconnected with error detail.
    const p2pAfter = await refreshHomeRigP2pStatus(
      {
        baseUrl: "http://127.0.0.1:42000",
        token: "tok_1234567890",
        connected: true,
        latencyMs: 22,
        nodeInfo: onlineNode,
        lastError: null,
        transportMode: "p2p_hole_punch",
        p2pRouteMode: "p2p_direct",
      },
      async () => ({
        active: false,
        localProxyUrl: null,
        targetEndpointId: null,
        clientEndpointId: null,
        routeMode: "disconnected",
        selectedRemoteAddr: null,
        rttMs: null,
        relayUrl: null,
      }),
    );
    expect(p2pAfter.connected).toBe(false);
    expect(p2pAfter.p2pRouteMode).toBe("disconnected");
    expect(p2pAfter.lastError).toBeTruthy();

    // 3. Embedded tsnet manual refresh with verifyReachability probes upstream and reports error on 502/network failure.
    const tsnetAfter = await refreshHomeRigP2pStatus(
      {
        baseUrl: "http://127.0.0.1:41234",
        token: "tok_1234567890",
        connected: true,
        latencyMs: 18,
        nodeInfo: onlineNode,
        lastError: null,
        transportMode: "embedded_tsnet",
        tsnetRouteMode: "tailscale_p2p",
      },
      undefined,
      async () => ({
        available: true,
        active: true,
        backendState: "Running",
        needsLogin: false,
        localProxyUrl: "http://127.0.0.1:41234",
        tailscaleIps: ["100.88.12.99"],
        routeMode: "tailscale_p2p",
        rttMs: 18,
      }),
      failingFetch as unknown as typeof fetch,
      { verifyReachability: true },
    );
    expect(tsnetAfter.connected).toBe(false);
    expect(tsnetAfter.lastError).toContain("ECONNREFUSED");
  });
});

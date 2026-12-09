import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import {
  buildBackendEditPayload,
  buildHomeRigHeaders,
  buildHomeTetherWsUrl,
  connectWithPairingCode,
  encodePairingCode,
  parsePairingCode,
} from "./homeRigClient";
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
  createDefaultColorRecipe,
  createDefaultPortraitStrengths,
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

describe("Portrait Craft Mobile SSR UI smoke test", () => {
  it("renders the darkroom shell, empty onboarding, and 4 bottom touch tabs", () => {
    const html = renderToStaticMarkup(React.createElement(App));
    expect(html).toContain("Portrait Craft");
    expect(html).toContain("相机取景");
    expect(html).toContain("打开手机相册照片");
    expect(html).toContain("配对家里电脑算力");
    expect(html).toContain("预设");
    expect(html).toContain("光影");
    expect(html).toContain("色彩");
    expect(html).toContain("AI 精修");
  });
});

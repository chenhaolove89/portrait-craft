import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import backendPresetV2Py from "../../../../backend/src/portrait_craft/core/preset_v2.py?raw";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { LOCAL_TONE_DEFAULTS } from "../services/local";
import {
  startMobileTsnetHost,
  type DesktopTsnetHostStatus,
} from "../services/mobileP2pHost";
import {
  extractDroppedFilesWithMeta,
  isIgnoredPresetMetadataFile,
} from "../services/presetDropReader";
import { defaultBackdropSettings, fromPreset } from "../services/recipes";
import usePresetV2StackSrc from "../services/usePresetV2Stack.ts?raw";
import { computeDarkroomGpuDelta } from "../services/webglDarkroom";
import type { LocalAdjustment } from "../types/api";
import { MobileP2pDialog } from "./MobileP2pDialog";
import mobileP2pDialogSrc from "./MobileP2pDialog.tsx?raw";
import { GenerativeStudioPanel } from "./workbench/GenerativeStudioPanel";
import generativeStudioPanelSrc from "./workbench/GenerativeStudioPanel.tsx?raw";

function makeBaseRecipe() {
  return fromPreset(FALLBACK_PRESETS[0]);
}

function makeLocalLayer(id: string, name: string, saturation = 0): LocalAdjustment {
  return {
    id,
    name,
    visible: true,
    opacity: 1,
    feather: 0.25,
    invert: false,
    strokes: [],
    adjustments: { ...LOCAL_TONE_DEFAULTS, saturation },
  };
}

const IDLE_TSNET_STATUS: DesktopTsnetHostStatus = {
  sidecarAvailable: true,
  sidecarPath: "binaries/portrait-craft-tsnet",
  running: false,
  backendState: "Stopped",
  needsLogin: false,
  authUrl: null,
  hostname: "studio-pc",
  dnsName: null,
  tailscaleIps: [],
  listenPort: 8765,
  controlUrl: "https://hs.example.com",
  backendAddr: "127.0.0.1:8765",
  backendReachable: true,
  autoStart: true,
  usingEnvToken: false,
  activeStreams: 0,
  authenticatedRequests: 0,
  rejectedAttempts: 0,
  peers: [],
  lanUrls: ["http://192.168.1.20:8765"],
  systemTailscale: { installed: false, running: false, ips: [] },
  unifiedPairingCode: null,
  unifiedQrSvgDataUrl: null,
  lastError: null,
};

describe("Strict Audit Round 22 Regressions", () => {
  it("R22-P2-1: uses multiplicative satScale for local WebGL2 saturation delta and falls back when baked saturation <= -0.85", () => {
    const base = makeBaseRecipe();
    const layer = makeLocalLayer("layer-sat", "局部饱和度", 1.0);

    const rendered = {
      ...base,
      adjustments: {
        ...base.adjustments,
        local_adjustments: [layer],
      },
    };
    const toNeutral = structuredClone(rendered);
    toNeutral.adjustments.local_adjustments[0].adjustments.saturation = 0.0;

    const deltaNeutral = computeDarkroomGpuDelta(toNeutral, rendered, {
      hasLocalMask: true,
      localMaskLayerId: "layer-sat",
    });
    expect(deltaNeutral).not.toBeNull();
    // (1 + 0.0) / (1 + 1.0) = 0.5x instead of additive 1 + (-1.0) = 0.0 monochrome flash
    expect(deltaNeutral!.localDelta!.satScale).toBeCloseTo(0.5, 4);

    // Dragging +0.5 -> -0.5 yields 0.5 / 1.5 = 0.3333x
    const renderedHalf = structuredClone(rendered);
    renderedHalf.adjustments.local_adjustments[0].adjustments.saturation = 0.5;
    const toMinusHalf = structuredClone(renderedHalf);
    toMinusHalf.adjustments.local_adjustments[0].adjustments.saturation = -0.5;
    const deltaHalf = computeDarkroomGpuDelta(toMinusHalf, renderedHalf, {
      hasLocalMask: true,
      localMaskLayerId: "layer-sat",
    });
    expect(deltaHalf!.localDelta!.satScale).toBeCloseTo(1 / 3, 4);

    // Dragging -0.8 -> 0.0 yields 1.0 / 0.2 = 5.0x
    const renderedLow = structuredClone(rendered);
    renderedLow.adjustments.local_adjustments[0].adjustments.saturation = -0.8;
    const toZeroFromLow = structuredClone(renderedLow);
    toZeroFromLow.adjustments.local_adjustments[0].adjustments.saturation = 0.0;
    const deltaLow = computeDarkroomGpuDelta(toZeroFromLow, renderedLow, {
      hasLocalMask: true,
      localMaskLayerId: "layer-sat",
    });
    expect(deltaLow!.localDelta!.satScale).toBeCloseTo(5.0, 4);

    // Deeply desaturated baked layer (<= -0.85) falls back to authoritative 16-bit backend
    const renderedGray = structuredClone(rendered);
    renderedGray.adjustments.local_adjustments[0].adjustments.saturation = -0.9;
    const toZeroFromGray = structuredClone(renderedGray);
    toZeroFromGray.adjustments.local_adjustments[0].adjustments.saturation = 0.0;
    expect(
      computeDarkroomGpuDelta(toZeroFromGray, renderedGray, {
        hasLocalMask: true,
        localMaskLayerId: "layer-sat",
      }),
    ).toBeNull();

    // Non-saturation local edit keeps satScale neutral (1.0)
    const expOnly = structuredClone(renderedHalf);
    expOnly.adjustments.local_adjustments[0].adjustments.exposure = 0.4;
    const deltaExp = computeDarkroomGpuDelta(expOnly, renderedHalf, {
      hasLocalMask: true,
      localMaskLayerId: "layer-sat",
    });
    expect(deltaExp!.localDelta!.satScale).toBe(1);
  });

  it("R22-P2-2: disallows u_beforeTex pullback over replaced backdrops, non-neutral background grading, and geometrically warped portraits", () => {
    const base = makeBaseRecipe();

    // 1) Replaced backdrop: pulling background_blur down must fall back (null), while increasing blur still runs on GPU
    const replacedBackdrop = structuredClone(base);
    replacedBackdrop.adjustments.backdrop = {
      ...defaultBackdropSettings(),
      replace_mode: "solid",
      replace_color: "#ffffff",
    };
    replacedBackdrop.adjustments.background_blur = 0.5;

    const blurDown = structuredClone(replacedBackdrop);
    blurDown.adjustments.background_blur = 0.1;
    expect(
      computeDarkroomGpuDelta(blurDown, replacedBackdrop, {
        hasSemanticMask: true,
        hasBeforeImage: true,
      }),
    ).toBeNull();

    const blurUp = structuredClone(replacedBackdrop);
    blurUp.adjustments.background_blur = 0.8;
    expect(
      computeDarkroomGpuDelta(blurUp, replacedBackdrop, {
        hasSemanticMask: true,
        hasBeforeImage: true,
      }),
    ).not.toBeNull();

    // 2) Non-neutral baked global color (e.g. monochrome): pulling background_blur down must fall back
    const monoBaked = structuredClone(base);
    monoBaked.adjustments.color.saturation = -1.0;
    monoBaked.adjustments.background_blur = 0.5;
    const monoBlurDown = structuredClone(monoBaked);
    monoBlurDown.adjustments.background_blur = 0.1;
    expect(
      computeDarkroomGpuDelta(monoBlurDown, monoBaked, {
        hasSemanticMask: true,
        hasBeforeImage: true,
      }),
    ).toBeNull();

    // 3) Geometrically warped portrait (face reshape): pulling smoothing down falls back, while increasing smoothing still runs bilateral smoothLift without u_beforeTex
    const warped = structuredClone(base);
    warped.strength_overrides.allow_face_reshape = true;
    warped.strength_overrides.jaw_slim = 0.25;
    warped.strength_overrides.skin_smoothing = 0.5;
    warped.adjustments.background_blur = 0.5;

    const warpedSofter = structuredClone(warped);
    warpedSofter.strength_overrides.skin_smoothing = 0.1;
    expect(
      computeDarkroomGpuDelta(warpedSofter, warped, {
        hasSemanticMask: true,
        hasBeforeImage: true,
      }),
    ).toBeNull();

    const warpedBlurDown = structuredClone(warped);
    warpedBlurDown.adjustments.background_blur = 0.1;
    expect(
      computeDarkroomGpuDelta(warpedBlurDown, warped, {
        hasSemanticMask: true,
        hasBeforeImage: true,
      }),
    ).toBeNull();

    const warpedStronger = structuredClone(warped);
    warpedStronger.strength_overrides.skin_smoothing = 0.85;
    const strongerDelta = computeDarkroomGpuDelta(warpedStronger, warped, {
      hasSemanticMask: true,
      hasBeforeImage: true,
    });
    expect(strongerDelta).not.toBeNull();
    expect(strongerDelta!.needsBeforeImage).toBe(false);
    expect(strongerDelta!.retouchDelta!.hasBeforeImage).toBe(false);
    expect(strongerDelta!.retouchDelta!.blendFactor).toBe(1);
    expect(strongerDelta!.retouchDelta!.smoothLift).toBeGreaterThan(0.2);

    // 4) Manual liquify strokes also disallow u_beforeTex pullback
    const liquified = structuredClone(base);
    liquified.strength_overrides.skin_smoothing = 0.5;
    liquified.adjustments.liquify_strokes = [
      { mode: "push", radius: 0.08, strength: 0.4, points: [[0.4, 0.4], [0.42, 0.42]] },
    ];
    const liquifiedSofter = structuredClone(liquified);
    liquifiedSofter.strength_overrides.skin_smoothing = 0.1;
    expect(
      computeDarkroomGpuDelta(liquifiedSofter, liquified, {
        hasSemanticMask: true,
        hasBeforeImage: true,
      }),
    ).toBeNull();
  });

  it("R22-P3-1: GenerativeStudioPanel keys abort-cleanup effect by serialized faceEditsKey instead of unstable array identity", () => {
    const html = renderToStaticMarkup(
      <GenerativeStudioPanel
        inputPath="/photos/p1.jpg"
        cleanupId={"a".repeat(64)}
        faceEdits={[]}
        onApply={vi.fn()}
      />,
    );
    expect(html).toContain("移除消除图层");
    expect(generativeStudioPanelSrc).toContain(
      "const faceEditsKey = useMemo(() => JSON.stringify(faceEdits), [faceEdits]);",
    );
    expect(generativeStudioPanelSrc).toContain("[inputPath, cleanupId, faceEditsKey, disabled]");
    expect(generativeStudioPanelSrc).not.toContain("[inputPath, cleanupId, faceEdits, disabled]");
  });

  it("R22-P3-2: usePresetV2Thumbnails tracks updatedAt per cached thumbnail so updated presets re-fetch", () => {
    expect(usePresetV2StackSrc).toContain(
      "if (existing[item.id]?.updatedAt === item.updated_at) return false;",
    );
    expect(usePresetV2StackSrc).not.toContain(
      "if (item.kind !== activeTab || existing[item.id] || item.thumbnail) return false;",
    );
  });

  it("R22-P3-3: backend SCOPE_STRENGTH_FIELDS['portrait.face_reshape'] excludes double_chin_removal to match frontend", () => {
    expect(backendPresetV2Py).toContain(
      '*(f for f in FACE_GEOMETRY_FIELDS if f != "double_chin_removal")',
    );
  });

  it("R22-P4-1 & R22-P4-2: MobileP2pDialog disables start/apply/auto-start until hydrated, preserves omitted controlUrl, and isolates tsAuthKey", async () => {
    // 1) Unhydrated dialog disables Start / autoStart / retry controls
    const unhydratedHtml = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        loaders={{ isSupported: () => true }}
      />,
    );
    expect(unhydratedHtml).toMatch(
      /<button[^>]*disabled=""[^>]*>[\s\S]*?一键开启内嵌 Tailscale 异地联机/,
    );
    expect(unhydratedHtml).toContain("重试读取状态");

    // 2) Hydrated idle dialog enables Start button
    const hydratedHtml = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        initialTsnetStatus={IDLE_TSNET_STATUS}
        loaders={{ isSupported: () => true }}
      />,
    );
    expect(hydratedHtml).toContain("一键开启内嵌 Tailscale 异地联机");
    expect(hydratedHtml).not.toContain("重试读取状态");

    // 3) startMobileTsnetHost sends null when controlUrl is omitted vs "" when explicitly cleared
    const invokeMock = vi.fn(async () => IDLE_TSNET_STATUS);
    await startMobileTsnetHost(
      { hostname: "studio-pc" },
      invokeMock as unknown as <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>,
    );
    expect(invokeMock).toHaveBeenLastCalledWith("mobile_tsnet_start", {
      options: {
        hostname: "studio-pc",
        controlUrl: null,
        authKey: null,
        autoStart: null,
      },
    });

    await startMobileTsnetHost(
      { controlUrl: "" },
      invokeMock as unknown as <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>,
    );
    expect(invokeMock).toHaveBeenLastCalledWith("mobile_tsnet_start", {
      options: {
        hostname: null,
        controlUrl: "",
        authKey: null,
        autoStart: null,
      },
    });

    // 4) Structural guard: tsAuthKey cleared on open/close and excluded from autoStart toggle
    expect(mobileP2pDialogSrc).toContain("includeAuthKey: false");
    expect(mobileP2pDialogSrc).toContain('setTsAuthKey("");');
  });

  it("R22-P4-3: filters macOS metadata files before slicing and reports omitted file truncation count", async () => {
    expect(isIgnoredPresetMetadataFile({ name: ".DS_Store" })).toBe(true);
    expect(isIgnoredPresetMetadataFile({ name: "._warm.xmp" })).toBe(true);
    expect(
      isIgnoredPresetMetadataFile({
        name: "warm.xmp",
        webkitRelativePath: "__MACOSX/pack/warm.xmp",
      }),
    ).toBe(true);
    expect(
      isIgnoredPresetMetadataFile({
        name: "warm.xmp",
        webkitRelativePath: "pack/warm.xmp",
      }),
    ).toBe(false);

    // Directory drop with 5 valid files + 2 macOS metadata files and maxFiles=3
    const validFiles = [1, 2, 3, 4, 5].map(
      (i) => new File(["x"], `look_${i}.xmp`, { type: "application/xml" }),
    );
    const dirEntries = [
      { isFile: true, isDirectory: false, name: ".DS_Store", fullPath: "/Pack/.DS_Store" },
      { isFile: true, isDirectory: false, name: "._look_1.xmp", fullPath: "/Pack/._look_1.xmp" },
      ...validFiles.map((f) => ({
        isFile: true,
        isDirectory: false,
        name: f.name,
        fullPath: `/Pack/${f.name}`,
        file: (ok: (file: File) => void) => ok(f),
      })),
    ];
    let readOnce = false;
    const fakeDir = {
      isFile: false,
      isDirectory: true,
      name: "Pack",
      fullPath: "/Pack",
      createReader: () => ({
        readEntries: (cb: (entries: unknown[]) => void) => {
          if (readOnce) {
            cb([]);
            return;
          }
          readOnce = true;
          cb(dirEntries);
        },
      }),
    };
    const resDir = await extractDroppedFilesWithMeta(
      { items: [{ webkitGetAsEntry: () => fakeDir }], files: [] } as unknown as DataTransfer,
      3,
    );
    expect(resDir.files.map((f) => f.name)).toEqual(["look_1.xmp", "look_2.xmp", "look_3.xmp"]);
    expect(resDir.truncatedCount).toBe(2);

    // Fallback dataTransfer.files path also filters metadata before slicing and reports truncation
    const dsStore = new File([""], ".DS_Store");
    const resFallback = await extractDroppedFilesWithMeta(
      { items: [], files: [dsStore, ...validFiles] } as unknown as DataTransfer,
      3,
    );
    expect(resFallback.files.map((f) => f.name)).toEqual(["look_1.xmp", "look_2.xmp", "look_3.xmp"]);
    expect(resFallback.truncatedCount).toBe(2);
  });
});

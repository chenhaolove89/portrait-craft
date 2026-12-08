import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AIModelCenterDialog } from "./AIModelCenterDialog";
import { ManualRepairControls } from "./ManualRepairControls";
import { WorkbenchHeader } from "./WorkbenchPanels";
import {
  deleteAIModel,
  downloadAIModel,
  fetchAccelerationStatus,
  fetchAIModels,
  installRecommendedPack,
  precomputeEditMaps,
  unloadVramModels,
  updateAccelerationConfig,
  verifyAIModel,
} from "../services/client";
import { normalizeRecipe } from "../services/recipes";
import { makeRecipe } from "../services/testFixtures";
import type { AccelerationStatus } from "../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function buildAcceleration(): AccelerationStatus {
  const proProfile = {
    tier: "pro" as const,
    tier_code: "T2" as const,
    label: "专业高画质档",
    summary: "8~12GB 独显 · BiRefNet-portrait + 19类FaceParsing + Depth V2 + LaMa",
    vram_budget_mb: 5632,
    max_loaded_models: 3,
    keep_resident: false,
    tile_size: 768,
    recommended_models: {
      matte: "birefnet-portrait-fp16",
      face_parsing: "segformer-b5-face-parsing-fp16",
      depth: "depth-anything-v2-base-fp16",
      inpaint: "lama-inpaint-large",
    },
  };
  return {
    hardware: {
      os_name: "Windows",
      arch: "AMD64",
      cpu_count: 16,
      ram_total_mb: 32768,
      ram_available_mb: 22000,
      gpu: {
        name: "NVIDIA GeForce RTX 2080",
        vendor: "nvidia",
        vram_total_mb: 8192,
        vram_free_mb: 7200,
        discrete: true,
        compute_capability: "7.5",
        fp16_supported: true,
        bf16_supported: false,
        backend: "cuda",
      },
      ort_available: true,
      ort_version: "1.32.0",
      available_providers: ["CUDAExecutionProvider", "CPUExecutionProvider"],
      selected_provider: "CUDAExecutionProvider",
      recommended_tier: "pro",
      effective_tier: "pro",
      tier_override: "auto",
      active_profile: proProfile,
      profiles: {
        lite: { ...proProfile, tier: "lite", tier_code: "T0", label: "轻量兼容档", vram_budget_mb: 512 },
        standard: { ...proProfile, tier: "standard", tier_code: "T1", label: "均衡标准档", vram_budget_mb: 3276 },
        pro: proProfile,
        ultra: {
          ...proProfile,
          tier: "ultra",
          tier_code: "T3",
          label: "旗舰满血档",
          vram_budget_mb: 16384,
          keep_resident: true,
        },
      },
    },
    runtime_config: {
      tier_override: "auto",
      slot_overrides: {},
      idle_unload_seconds: 180,
    },
    models_dir: "C:\\Users\\Demo\\AppData\\Local\\PortraitCraft\\models",
    slots: {
      matte: {
        slot: "matte",
        target_model_id: "birefnet-portrait-fp16",
        override_model_id: null,
        active_model_id: "birefnet-portrait-fp16",
        active_model_name: "BiRefNet Portrait FP16",
        installed: true,
        loaded_in_vram: true,
        fallback_engine: "v3-mediapipe-opencv",
      },
      face_parsing: {
        slot: "face_parsing",
        target_model_id: "segformer-b5-face-parsing-fp16",
        override_model_id: null,
        active_model_id: null,
        active_model_name: null,
        installed: false,
        loaded_in_vram: false,
        fallback_engine: "v3-mediapipe-opencv",
      },
      depth: {
        slot: "depth",
        target_model_id: "depth-anything-v2-base-fp16",
        override_model_id: null,
        active_model_id: "depth-anything-v2-base-fp16",
        active_model_name: "Depth Anything V2 Base FP16",
        installed: true,
        loaded_in_vram: false,
        fallback_engine: "v3-mediapipe-opencv",
      },
      inpaint: {
        slot: "inpaint",
        target_model_id: "lama-inpaint-large",
        override_model_id: null,
        active_model_id: null,
        active_model_name: null,
        installed: false,
        loaded_in_vram: false,
        fallback_engine: "v3-mediapipe-opencv",
      },
    },
    pool: {
      vram_budget_mb: 5632,
      used_vram_mb: 1800,
      max_loaded_models: 3,
      keep_resident: false,
      idle_unload_seconds: 180,
      loaded_count: 1,
      loaded_models: [
        {
          model_id: "birefnet-portrait-fp16",
          slot: "matte",
          tier: "pro",
          est_vram_mb: 1800,
          provider: "CUDAExecutionProvider",
          use_count: 2,
          idle_seconds: 1.4,
        },
      ],
      oom_events: 0,
      evictions: 0,
      last_fallback_reason: null,
    },
    map_cache: {
      entries: 2,
      max_entries: 24,
      disk_bytes: 1024000,
      max_disk_bytes: 1073741824,
      cache_dir: "C:\\Users\\Demo\\AppData\\Local\\PortraitCraft\\cache",
    },
  };
}

describe("Heavy AI v4.1 UI, recipes and API client", () => {
  it("renders Dark Liquid Glass AIModelCenterDialog with GPU hardware profile, T0-T3 tier selector and slots", () => {
    const accel = buildAcceleration();
    const html = renderToStaticMarkup(
      <AIModelCenterDialog open onClose={() => undefined} acceleration={accel} />,
    );

    expect(html).toContain("pc-glass-dialog");
    expect(html).toContain("本地重型 AI 引擎与模型中心");
    expect(html).toContain("NVIDIA GeForce RTX 2080");
    expect(html).toContain("1800 MB / 5632 MB 预算上限");
    expect(html).toContain("BiRefNet Portrait FP16");
    expect(html).toContain("T0");
    expect(html).toContain("T1");
    expect(html).toContain("T2");
    expect(html).toContain("T3");
    expect(html).toContain("回退 v3");
  });

  it("renders AI tier chip inside WorkbenchHeader without breaking Dark Glass header constraints", () => {
    const accel = buildAcceleration();
    const html = renderToStaticMarkup(
      <WorkbenchHeader
        mode="edit"
        onMode={() => undefined}
        assistantOpen={false}
        onToggleAssistant={() => undefined}
        pendingJobs={0}
        offline={false}
        health={null}
        healthError={null}
        onRefreshHealth={() => undefined}
        canUndo={false}
        canRedo={false}
        onUndo={() => undefined}
        onRedo={() => undefined}
        syncCount={0}
        onOpenShortcuts={() => undefined}
        onOpenFiles={() => undefined}
        onOpenFolder={() => undefined}
        onNotice={() => undefined}
        glassMaterial="liquid"
        effectiveGlassMaterial="liquid"
        reducedTransparency={false}
        onChangeGlassMaterial={() => undefined}
        acceleration={accel}
        onOpenModelCenter={() => undefined}
      />,
    );

    expect(html).toContain("AI T2");
    expect(html).not.toContain("导出成片");
  });

  it("renders LaMa AI structure inpaint controls and migrates 3D depth recipe fields cleanly", () => {
    const base = makeRecipe();
    expect(base.adjustments.background_blur_mode).toBe("depth_3d");
    expect(base.adjustments.depth_auto_focus).toBe(true);
    expect(base.adjustments.depth_focal_plane).toBe(0.78);
    expect(base.adjustments.depth_aperture).toBe(0.65);

    const clamped = normalizeRecipe({
      ...base,
      adjustments: {
        ...base.adjustments,
        background_blur_mode: "gaussian_2d",
        depth_focal_plane: 1.5,
        depth_aperture: -0.3,
        depth_auto_focus: false,
      },
    });
    expect(clamped.adjustments.background_blur_mode).toBe("gaussian_2d");
    expect(clamped.adjustments.depth_focal_plane).toBe(1);
    expect(clamped.adjustments.depth_aperture).toBe(0);
    expect(clamped.adjustments.depth_auto_focus).toBe(false);

    const repairHtml = renderToStaticMarkup(
      <ManualRepairControls
        state={{
          tool: "heal",
          brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
          cloneSource: null,
          showMask: false,
          healEngine: "ai",
        }}
        onState={() => undefined}
        onClear={() => undefined}
        settings={base.adjustments}
        previewReady
        faceCount={1}
        aiInpaintAvailable
        aiInpaintModelName="LaMa Large Inpaint"
      />,
    );

    expect(repairHtml).toContain("AI 结构消除 (LaMa)");
    expect(repairHtml).toContain("LaMa Large Inpaint");
    expect(repairHtml).toContain("智能自适应");
  });

  it("calls v4 acceleration and model center API endpoints with expected paths and methods", async () => {
    const calls: Array<{ url: string; method: string }> = [];
    globalThis.fetch = vi.fn(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";
      calls.push({ url, method });
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;

    await fetchAccelerationStatus();
    await updateAccelerationConfig({ tier_override: "pro" });
    await unloadVramModels();
    await fetchAIModels();
    await downloadAIModel("birefnet-portrait-fp16");
    await installRecommendedPack("pro");
    await verifyAIModel("birefnet-portrait-fp16");
    await deleteAIModel("birefnet-portrait-fp16");
    await precomputeEditMaps("D:/photos/demo.jpg");

    expect(calls.map((c) => `${c.method} ${new URL(c.url).pathname}`)).toEqual([
      "GET /api/system/acceleration",
      "POST /api/system/acceleration",
      "POST /api/system/acceleration/unload",
      "GET /api/models",
      "POST /api/models/download",
      "POST /api/models/install-recommended",
      "POST /api/models/birefnet-portrait-fp16/verify",
      "DELETE /api/models/birefnet-portrait-fp16",
      "POST /api/edit/precompute",
    ]);
  });
});

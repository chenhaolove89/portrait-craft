import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AIModelCenterDialog } from "./AIModelCenterDialog";
import { EditWorkbench } from "./EditWorkbench";
import { ManualRepairControls } from "./ManualRepairControls";
import { WorkbenchHeader } from "./WorkbenchPanels";
import {
  deleteAIModel,
  downloadAIModel,
  fetchAccelerationStatus,
  fetchAIModels,
  fetchCloudComputeConfig,
  installRecommendedPack,
  precomputeEditMaps,
  testCloudComputeConnection,
  unloadVramModels,
  updateAccelerationConfig,
  updateCloudComputeConfig,
  verifyAIModel,
} from "../services/client";
import { normalizeRecipe } from "../services/recipes";
import {
  getDownloadableRecommendedModels,
  summarizeModelDownloads,
} from "../services/aiModelStatus";
import { makeRecipe } from "../services/testFixtures";
import type { AccelerationStatus, AIModelSpec } from "../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function buildAcceleration(): AccelerationStatus {
  const recModels: AccelerationStatus["hardware"]["active_profile"]["recommended_models"] = {
    matte: "birefnet-portrait-fp16",
    face_parsing: null,
    human_parsing: "schp-atr-18-int8",
    face_detector: "yunet-face-detector",
    demographics: "fairface-age-vit-fp16",
    scene_parsing: "upernet-convnext-tiny-ade20k",
    depth: "depth-anything-v3-small-int8",
    inpaint: "lama-inpaint-large",
    relight: "metric3d-v2-vits-normal-fp16",
    restore: "scunet-psnr-denoise",
    face_restore: null,
    face_embed: null,
    body_pose: null,
    interactive_seg: "sam2-1-hiera-tiny",
    generative_retouch: null,
    generative_edit: null,
    generative_relight: null,
    neural_color_match: null,
    culling_iq: "siglip2-base-vision-fp16",
    vlm_agent: "gemma-4-e4b-q4km",
  };
  const proProfile = {
    tier: "pro" as const,
    tier_code: "T2" as const,
    label: "专业 8GB 档",
    summary: "8GB 独显 · BiRefNet-portrait + DA3-Small + Metric3D v2 + LaMa + SAM 2.1",
    vram_budget_mb: 6144,
    max_loaded_models: 3,
    keep_resident: false,
    tile_size: 768,
    recommended_models: recModels,
  };
  const emptySlot = (slot: keyof typeof recModels, fallback: string) => ({
    slot,
    target_model_id: recModels[slot],
    override_model_id: null,
    active_model_id: null,
    active_model_name: null,
    installed: false,
    loaded_in_vram: false,
    fallback_engine: fallback,
  });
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
      ultra_memory_class: null,
      active_profile: proProfile,
      profiles: {
        lite: { ...proProfile, tier: "lite", tier_code: "T0", label: "轻量兼容档", vram_budget_mb: 512 },
        standard: { ...proProfile, tier: "standard", tier_code: "T1", label: "均衡标准档", vram_budget_mb: 3276 },
        pro: proProfile,
        pro_max: { ...proProfile, tier: "pro_max", tier_code: "T3", label: "专业进阶 12GB 档", vram_budget_mb: 9728 },
        ultra: {
          ...proProfile,
          tier: "ultra",
          tier_code: "T4",
          label: "旗舰 16-24GB 档",
          vram_budget_mb: 14336,
          keep_resident: true,
          ultra_memory_class: "16gb",
        },
        cloud_studio: {
          ...proProfile,
          tier: "cloud_studio",
          tier_code: "T5",
          label: "云端工作室 40-48GB",
          vram_budget_mb: 40000,
          keep_resident: true,
          is_cloud: true,
        },
        cloud_flagship: {
          ...proProfile,
          tier: "cloud_flagship",
          tier_code: "T6",
          label: "云端旗舰 80-96GB+",
          vram_budget_mb: 88000,
          keep_resident: true,
          is_cloud: true,
        },
      },
    },
    runtime_config: {
      tier_override: "auto",
      slot_overrides: {},
      idle_unload_seconds: 180,
      commercial_only: true,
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
      face_parsing: emptySlot("face_parsing", "v3-mediapipe-opencv"),
      human_parsing: emptySlot("human_parsing", "v3-mediapipe-multiclass"),
      face_detector: emptySlot("face_detector", "v3-mediapipe-facemesh"),
      demographics: emptySlot("demographics", "v3-geometric-demographics"),
      scene_parsing: emptySlot("scene_parsing", "v4-depth-color-sky"),
      depth: {
        slot: "depth",
        target_model_id: "depth-anything-v3-small-int8",
        override_model_id: null,
        active_model_id: "depth-anything-v3-small-int8",
        active_model_name: "Depth Anything 3 Small INT8",
        installed: true,
        loaded_in_vram: false,
        fallback_engine: "v3-mediapipe-opencv",
      },
      inpaint: emptySlot("inpaint", "v3-mediapipe-opencv"),
      relight: {
        slot: "relight",
        target_model_id: "metric3d-v2-vits-normal-fp16",
        override_model_id: null,
        active_model_id: "metric3d-v2-vits-normal-fp16",
        active_model_name: "Metric3D v2 ViT-Small 3D 法线 (FP16)",
        installed: true,
        loaded_in_vram: false,
        fallback_engine: "v4-depth-physics-relight",
      },
      restore: {
        slot: "restore",
        target_model_id: "scunet-psnr-denoise",
        override_model_id: null,
        active_model_id: "scunet-psnr-denoise",
        active_model_name: "SCUNet-PSNR 高保真去噪",
        installed: true,
        loaded_in_vram: false,
        fallback_engine: "v3-guided-denoise",
      },
      face_restore: emptySlot("face_restore", "v3-unsharp-preserve"),
      face_embed: emptySlot("face_embed", "v3-geometric-identity"),
      body_pose: emptySlot("body_pose", "v3-mediapipe-pose-full"),
      interactive_seg: emptySlot("interactive_seg", "v3-edge-guided-brush"),
      generative_retouch: emptySlot("generative_retouch", "v3-multiband-skin-sculpt"),
      generative_edit: emptySlot("generative_edit", "v3-local-adjustments"),
      generative_relight: emptySlot("generative_relight", "v4-depth-physics-relight"),
      neural_color_match: emptySlot("neural_color_match", "v3-3d-lut-color-match"),
      culling_iq: emptySlot("culling_iq", "v3-sharpness-blink-heuristic"),
      vlm_agent: emptySlot("vlm_agent", "v3-rule-based-diagnostics"),
    },
    pool: {
      vram_budget_mb: 6144,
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
  it("uses Apple unified memory for the tier display and locks constrained Macs to serial", () => {
    const accel = buildAcceleration();
    accel.hardware.ram_total_mb = 16384;
    Object.assign(accel.hardware.gpu, {
      name: "Apple M2", vendor: "apple", backend: "coreml", vram_total_mb: 10649,
    });
    Object.assign(accel.hardware.active_profile, {
      tier: "pro", tier_code: "T2", label: "T2 · 专业档", summary: "建议 16 GB 统一内存",
    });
    accel.runtime_config.execution_mode = "resident";
    accel.pool.loaded_models[0]!.provider = "MLXExecutionProvider";
    const html = renderToStaticMarkup(
      <AIModelCenterDialog open onClose={() => undefined} acceleration={accel} />,
    );
    expect(html).toContain("统一内存 16.0 GB");
    expect(html).toContain("释放内存");
    expect(html).toContain("硬件加速与统一内存状态");
    expect(html).toContain("MLX · Metal");
    expect(html).toContain("内存调度模式");
    expect(html).not.toContain("显存驻留");
    expect(html).toContain("建议 16 GB 统一内存");
    expect(html).toMatch(/aria-pressed="false" disabled=""[^>]*><span[^>]*>RESIDENT/);
    expect(html).not.toContain("RTX 2080/4060");
  });

  it("renders Dark Liquid Glass AIModelCenterDialog with GPU hardware profile, T0-T6 tier selector and slots", () => {
    const accel = buildAcceleration();
    const html = renderToStaticMarkup(
      <AIModelCenterDialog open onClose={() => undefined} acceleration={accel} />,
    );

    expect(html).toContain("pc-glass-dialog");
    expect(html).toContain("模型管理");
    expect(html).toMatch(/aria-pressed="true"[^>]*>质量优先<\/button>/);
    expect(html).toMatch(/aria-pressed="false"[^>]*>效率优先<\/button>/);
    expect(html).toContain("NVIDIA GeForce RTX 2080");
    expect(html).toContain("1800 MB / 6144 MB 预算上限");
    expect(html).toContain("BiRefNet Portrait FP16");
    expect(html).toContain("显存调度模式");
    expect(html).toContain("严格串行");
    expect(html).toContain("仅商用合规权重");
    expect(html).toContain("完整扩展 / 个人叠加权重");
    expect(html).toContain("自带云算力");
    expect(html).toContain("纯本地 · 配置");
    expect(html).toContain("T0");
    expect(html).toContain("T1");
    expect(html).toContain("T2");
    expect(html).toContain("T3");
    expect(html).toContain("T4");
    expect(html).toContain("T5");
    expect(html).toContain("T6");
    expect(html).toContain("回退 v3");
    expect(html).toContain("AI 核心能力模型");
    expect(html).toContain("Metric3D v2 3D 表面法线重打光");
    expect(html).toContain("SCUNet / NAFNet 降噪去模糊");
    expect(html).not.toMatch(/SeedVR2|CodeFormer|换装|指令精修/);
    expect(html).toContain("SAM 2.1 交互式选区抠图");
    expect(html).toContain("SigLIP 2 智能选片与语义聚类");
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
        onOpenCleanup={() => undefined}
      />,
    );

    expect(repairHtml).toContain("AI 局部消除");
    expect(repairHtml).not.toContain("修复引擎模式");
  });

  it("calls v4 acceleration and model center API endpoints with expected paths and methods", async () => {
    const calls: Array<{ url: string; method: string; body: BodyInit | null | undefined }> = [];
    globalThis.fetch = vi.fn(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";
      calls.push({ url, method, body: init?.body });
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;

    await fetchAccelerationStatus();
    await updateAccelerationConfig({
      tier_override: "pro",
      model_preference: "efficiency",
      execution_mode: "serial",
    });
    await unloadVramModels();
    await fetchAIModels();
    await downloadAIModel("birefnet-portrait-fp16");
    await installRecommendedPack("pro");
    await verifyAIModel("birefnet-portrait-fp16");
    await deleteAIModel("birefnet-portrait-fp16");
    await precomputeEditMaps("D:/photos/demo.jpg");

    expect(calls[1].body).toBe(
      JSON.stringify({
        tier_override: "pro",
        model_preference: "efficiency",
        execution_mode: "serial",
      }),
    );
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

  it("normalizes v4.2 relight & restore recipe fields safely and renders Dark Glass v4.2 workbench panels", () => {
    const base = makeRecipe();
    expect(base.adjustments.relight?.preset).toBe("none");
    expect(base.adjustments.relight?.strength).toBe(0);
    expect(base.adjustments.restore?.mode).toBe("off");
    expect(base.adjustments.restore?.face_restore_enabled).toBe(false);
    expect(base.adjustments.restore?.face_restore_fidelity).toBe(0.8);

    const clamped = normalizeRecipe({
      ...base,
      adjustments: {
        ...base.adjustments,
        relight: {
          preset: "warm_sunset",
          strength: 140,
          warmth: -180,
          shadow_lift: -20,
          preserve_background: 120,
        },
        restore: {
          mode: "denoise",
          strength: 130,
          detail_preserve: -10,
          face_restore_enabled: true,
          face_restore_fidelity: 0.4,
          face_restore_strength: 150,
        },
      },
    });
    expect(clamped.adjustments.relight).toEqual({
      preset: "warm_sunset",
      strength: 100,
      warmth: -100,
      shadow_lift: 0,
      preserve_background: 100,
    });
    expect(clamped.adjustments.restore).toEqual({
      mode: "denoise",
      strength: 100,
      detail_preserve: 0,
      face_restore_enabled: true,
      face_restore_fidelity: 0.65,
      face_restore_strength: 100,
    });

    const accel = buildAcceleration();
    accel.slots.face_restore = {
      ...accel.slots.face_restore,
      target_model_id: "codeformer-fp16",
      active_model_id: "codeformer-fp16",
      active_model_name: "CodeFormer 人脸挽救 (FP16)",
      installed: true,
    };
    const html = renderToStaticMarkup(
      <EditWorkbench
        recipe={clamped}
        presetDefaults={base}
        presets={[]}
        onSelectPreset={() => undefined}
        onChange={() => undefined}
        onReset={() => undefined}
        historyEntries={[]}
        historyIndex={0}
        onHistorySelect={() => undefined}
        presetLibraryControls={null}
        colorMatchControls={null}
        faceRegions={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={false}
        selectedFace={null}
        geometryAvailable={false}
        onSelectFace={() => undefined}
        localEditorState={{
          layerId: null,
          toolActive: false,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
          showMask: false,
        }}
        onLocalEditorState={() => undefined}
        onLocalSettings={() => undefined}
        manualRepair={{
          state: {
            tool: null,
            brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
            cloneSource: null,
            showMask: false,
            healEngine: "auto",
          },
          onState: () => undefined,
          onClear: () => undefined,
          onUndo: () => undefined,
        }}
        previewReady
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={() => undefined}
        syncAvailableCount={0}
        onOpenSync={() => undefined}
        onGoDelivery={() => undefined}
        acceleration={accel}
      />,
    );

    expect(html).toContain("3D 立体补光（保留原生肤质）");
    expect(html).toContain("机顶直闪");
    expect(html).toContain("方形柔光箱");
    expect(html).toContain("八角美妆光");
    expect(html).toContain("双侧轮廓光");
    expect(html).toContain("环形无影光");
    expect(html).toContain("环境压暗（闪光压背景）");
    expect(html).toContain("深度微阴影反差");
    expect(html).toContain("光线柔硬度");
    expect(html).toContain("肌肤高光光泽");
    expect(html).toContain("左侧棚拍");
    expect(html).toContain("暖金夕阳");
    expect(html).toContain("背景隔离保护");
    expect(html).toContain("AI 画质修复（降噪 / 清晰化）");
    expect(html).toContain("AI 高保真去噪");
    expect(html).toContain("模糊人脸清晰化");
    expect(html).toContain("原貌保真度");
    expect(html).toContain("原图细节增强");
    expect(html).not.toContain("CodeFormer");
  });

  it("calls optional BYO cloud GPU endpoints cleanly", async () => {
    const calls: Array<{ url: string; method: string; body: BodyInit | null | undefined }> = [];
    globalThis.fetch = vi.fn(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";
      calls.push({ url, method, body: init?.body });
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;

    await fetchCloudComputeConfig();
    await updateCloudComputeConfig({
      enabled: true,
      provider_kind: "gcp_cloud_run",
      base_url: "https://portrait-craft-gpu.a.run.app",
    });
    await testCloudComputeConnection({ base_url: "https://portrait-craft-gpu.a.run.app" });

    expect(calls.map((c) => `${c.method} ${new URL(c.url).pathname}`)).toEqual([
      "GET /api/system/cloud-compute",
      "PUT /api/system/cloud-compute",
      "POST /api/system/cloud-compute/test",
    ]);
  });

  it("uses 3-tab progressive disclosure, surfaces live download progress and failed retry banner, and excludes cloud_slot from local pack count", () => {
    const accel = buildAcceleration();
    const makeModel = (overrides: Partial<AIModelSpec>): AIModelSpec => ({
      id: "demo-model",
      name: "Demo Model",
      slot: "depth",
      tier: "pro",
      recommended_tiers: ["pro"],
      min_vram_gb: 4,
      est_vram_mb: 1200,
      size_mb: 100,
      size_bytes: 100 * 1024 * 1024,
      license: "Apache-2.0",
      license_tier: "commercial_safe",
      commercial_ok: true,
      sha256: "a".repeat(64),
      url: "https://huggingface.co/example/model.onnx",
      filename: "model.onnx",
      runtime: "onnx",
      input_size: 512,
      precision: "fp16",
      description: "Test model",
      installed: false,
      disk_bytes: 0,
      local_path: null,
      loaded_in_vram: false,
      recommended_for_current_tier: true,
      active_for_slot: false,
      download: null,
      ...overrides,
    });

    const models: AIModelSpec[] = [
      makeModel({
        id: "birefnet-portrait-fp16",
        name: "BiRefNet Portrait FP16",
        slot: "matte",
        installed: true,
        active_for_slot: true,
        loaded_in_vram: true,
      }),
      makeModel({
        id: "schp-atr-18-int8",
        name: "SCHP ATR-18 (INT8)",
        slot: "human_parsing",
        size_bytes: 69 * 1024 * 1024,
        download: {
          model_id: "schp-atr-18-int8",
          status: "downloading",
          downloaded_bytes: 24 * 1024 * 1024,
          total_bytes: 69 * 1024 * 1024,
          progress: 0.3478,
          error: null,
          verified_sha256: null,
        },
      }),
      makeModel({
        id: "sam2-1-hiera-tiny",
        name: "SAM 2.1 Hiera-Tiny",
        slot: "interactive_seg",
        size_bytes: 130 * 1024 * 1024,
        download: {
          model_id: "sam2-1-hiera-tiny",
          status: "queued",
          downloaded_bytes: 0,
          total_bytes: 130 * 1024 * 1024,
          progress: 0,
          error: null,
          verified_sha256: null,
        },
      }),
      makeModel({
        id: "siglip2-base-vision-fp16",
        name: "SigLIP 2 Base Vision",
        slot: "culling_iq",
        download: {
          model_id: "siglip2-base-vision-fp16",
          status: "failed",
          downloaded_bytes: 0,
          total_bytes: 186 * 1024 * 1024,
          progress: 0,
          error: "ReadTimeout: timed out",
          verified_sha256: null,
        },
      }),
      makeModel({
        id: "gemma-4-e4b-q4km",
        name: "Gemma 4 E4B",
        slot: "vlm_agent",
        runtime: "cloud_slot",
      }),
    ];

    // cloud_slot must not inflate local T2 recommended download count.
    const localRecs = getDownloadableRecommendedModels(models, "pro");
    expect(localRecs.map((m) => m.id)).not.toContain("gemma-4-e4b-q4km");
    expect(localRecs).toHaveLength(4);

    const summary = summarizeModelDownloads(models);
    expect(summary.activeCount).toBe(2);
    expect(summary.failedCount).toBe(1);

    const html = renderToStaticMarkup(
      <AIModelCenterDialog
        open
        onClose={() => undefined}
        acceleration={accel}
        initialModels={models}
      />,
    );

    // Older-tier models can keep every slot usable while the new pack is still downloading.
    const upgraded = buildAcceleration();
    upgraded.hardware.gpu.vendor = "apple";
    for (const slot of Object.values(upgraded.slots)) {
      if (slot.target_model_id) slot.installed = true;
    }
    const upgradeHtml = renderToStaticMarkup(
      <AIModelCenterDialog open onClose={() => undefined} acceleration={upgraded} initialModels={models} />,
    );
    expect(upgradeHtml).toContain("推荐模型已安装 1 / 4");
    expect(upgradeHtml).not.toContain("项核心 AI 能力已生效");
    expect(upgradeHtml).not.toContain("推荐包已就绪");
    expect(html).not.toContain("推荐模型已安装");

    // Default tab is capabilities; settings & generative panels are hidden by default.
    expect(html).toMatch(/id="ai-tab-capabilities"[^>]*aria-selected="true"/);
    expect(html).toMatch(/id="ai-tab-settings"[^>]*aria-selected="false"/);
    expect(html).toMatch(/id="ai-tab-generative"[^>]*aria-selected="false"/);
    expect(html).toMatch(/id="ai-panel-settings"[^>]*hidden=""/);
    expect(html).toMatch(/id="ai-panel-generative"[^>]*hidden=""/);

    // Clear applied status & live download tray with mirror recovery.
    expect(html).toContain("当前生效：BiRefNet Portrait FP16（修图时自动调用）");
    expect(html).toContain("显存驻留 · 已生效");
    expect(html).toContain("正在后台下载 2 个模型");
    expect(html).toContain("关闭窗口也会继续下载，完成后自动生效");
    expect(html).toContain("排队等待中…");
    expect(html).toContain("有 1 个模型下载失败");
    expect(html).toContain("切国内镜像并重试");

    // Top bar shows background download progress when downloads are active.
    const headerDownloadingHtml = renderToStaticMarkup(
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
        aiDownloadSummary={summary}
        onOpenModelCenter={() => undefined}
      />,
    );
    expect(headerDownloadingHtml).toContain("AI 下载中 12%");
    expect(headerDownloadingHtml).toContain("正在后台下载 2 个 AI 模型");
  });

  it("clarifies same-slot upgrade downloads alongside active lower-tier models and shows live speed/ETA", () => {
    const accel = buildAcceleration();
    const models: AIModelSpec[] = [
      {
        id: "metric3d-v2-vits-normal-fp16",
        name: "Metric3D v2 ViT-Small 3D 法线 (FP16)",
        slot: "relight",
        tier: "standard",
        recommended_tiers: ["standard", "pro"],
        min_vram_gb: 2,
        est_vram_mb: 900,
        size_mb: 72.3,
        size_bytes: 75778144,
        license: "BSD-2-Clause",
        license_tier: "commercial_safe",
        commercial_ok: true,
        sha256: "b".repeat(64),
        url: "https://huggingface.co/onnx-community/metric3d-vit-small/resolve/main/onnx/model_fp16.onnx",
        filename: "metric3d_v2_vits_fp16.onnx",
        runtime: "onnx",
        input_size: 518,
        precision: "fp16",
        description: "ViT-S",
        installed: true,
        disk_bytes: 75778144,
        local_path: "C:\\models\\metric3d_v2_vits_fp16.onnx",
        loaded_in_vram: false,
        recommended_for_current_tier: false,
        active_for_slot: true,
        download: null,
      },
      {
        id: "metric3d-v2-vitl-normal-fp16",
        name: "Metric3D v2 ViT-L 3D 表面法线 (FP16)",
        slot: "relight",
        tier: "pro_max",
        recommended_tiers: ["pro_max"],
        min_vram_gb: 6,
        est_vram_mb: 2600,
        size_mb: 787,
        size_bytes: 825204259,
        license: "BSD-2-Clause",
        license_tier: "commercial_safe",
        commercial_ok: true,
        sha256: "c".repeat(64),
        url: "https://huggingface.co/onnx-community/metric3d-vit-large/resolve/main/onnx/model_fp16.onnx",
        filename: "metric3d_v2_vitl_fp16.onnx",
        runtime: "onnx",
        input_size: 518,
        precision: "fp16",
        description: "ViT-L",
        installed: false,
        disk_bytes: 0,
        local_path: null,
        loaded_in_vram: false,
        recommended_for_current_tier: true,
        active_for_slot: false,
        download: {
          model_id: "metric3d-v2-vitl-normal-fp16",
          status: "downloading",
          downloaded_bytes: 412602129,
          total_bytes: 825204259,
          progress: 0.5,
          speed_bytes_per_sec: 12.5 * 1024 * 1024,
          eta_seconds: 31,
          active_source: "hf-mirror.com",
          error: null,
          verified_sha256: null,
        },
      },
    ];

    const summary = summarizeModelDownloads(models);
    expect(summary.totalSpeedBytesPerSec).toBeCloseTo(12.5 * 1024 * 1024, 0);
    expect(summary.etaSeconds).toBeGreaterThan(25);

    const html = renderToStaticMarkup(
      <AIModelCenterDialog
        open
        onClose={() => undefined}
        acceleration={accel}
        initialModels={models}
      />,
    );

    expect(html).toContain("当前生效：Metric3D v2 ViT-Small 3D 法线 (FP16)（修图时自动调用）");
    expect(html).toContain("升级下载 50%");
    expect(html).toContain("正在下载升级版：Metric3D v2 ViT-L 3D 表面法线 (FP16)");
    expect(html).toContain("12.5 MB/s");
    expect(html).toContain("hf-mirror.com");
    expect(html).toContain("切国内镜像加速");
  });

  it("shows a calm startup loading banner instead of a raw error when the local AI engine is still booting", () => {
    const html = renderToStaticMarkup(
      <AIModelCenterDialog open engineStarting onClose={() => undefined} />,
    );

    expect(html).toContain("本地 AI 引擎正在启动中");
    expect(html).not.toContain("Failed to fetch");
  });
});

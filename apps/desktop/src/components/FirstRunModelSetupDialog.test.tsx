import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FirstRunModelSetupDialog } from "./FirstRunModelSetupDialog";
import { ProjectHubView } from "./ProjectHubView";
import {
  getExcludedHeavyRecommendedModels,
  getFirstRunRecommendedModels,
  resolveRecommendedPackStats,
} from "../services/aiModelStatus";
import { cancelAIModelDownloads, installRecommendedPack } from "../services/client";
import type { AccelerationStatus, AIModelSpec } from "../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function makeModel(overrides: Partial<AIModelSpec>): AIModelSpec {
  return {
    id: "model-x",
    name: "Model X",
    slot: "matte",
    tier: "ultra",
    recommended_tiers: ["ultra"],
    min_vram_gb: 8,
    est_vram_mb: 2000,
    size_mb: 100,
    size_bytes: 100 * 1024 * 1024,
    license: "MIT",
    commercial_ok: true,
    sha256: "a".repeat(64),
    url: "https://huggingface.co/example/model.onnx",
    filename: "model.onnx",
    runtime: "onnx",
    input_size: 1024,
    precision: "fp16",
    description: "test model",
    installed: false,
    disk_bytes: 0,
    local_path: null,
    loaded_in_vram: false,
    recommended_for_current_tier: true,
    active_for_slot: false,
    download: null,
    ...overrides,
  };
}

function makeAcceleration(overrides?: Partial<AccelerationStatus>): AccelerationStatus {
  const emptyRec = {} as AccelerationStatus["hardware"]["active_profile"]["recommended_models"];
  return {
    hardware: {
      os_name: "Windows",
      arch: "AMD64",
      cpu_count: 16,
      ram_total_mb: 32768,
      ram_available_mb: 24000,
      gpu: {
        name: "NVIDIA GeForce RTX 4090",
        vendor: "nvidia",
        vram_total_mb: 24576,
        vram_free_mb: 22000,
        discrete: true,
        compute_capability: "8.9",
        fp16_supported: true,
        bf16_supported: true,
        backend: "cuda",
      },
      ort_available: true,
      ort_version: "1.20.0",
      available_providers: ["CUDAExecutionProvider", "CPUExecutionProvider"],
      selected_provider: "CUDAExecutionProvider",
      recommended_tier: "ultra",
      effective_tier: "ultra",
      tier_override: "auto",
      active_profile: {
        tier: "ultra",
        tier_code: "T4",
        label: "T4 · 旗舰满血档",
        summary: "16-32 GB 独显",
        vram_budget_mb: 21504,
        max_loaded_models: 6,
        keep_resident: true,
        tile_size: 1024,
        recommended_models: emptyRec,
      },
      profiles: {} as AccelerationStatus["hardware"]["profiles"],
    },
    runtime_config: {
      tier_override: "auto",
      model_preference: "quality",
      execution_mode: "serial",
      slot_overrides: {},
      idle_unload_seconds: 180,
      download_mirror: "auto",
      commercial_only: false,
    },
    models_dir: "C:\\Users\\demo\\AppData\\Local\\PortraitCraft\\models",
    disk_free_bytes: 50 * 1024 * 1024 * 1024,
    disk_total_bytes: 500 * 1024 * 1024 * 1024,
    slots: {} as AccelerationStatus["slots"],
    pool: {
      vram_budget_mb: 21504,
      used_vram_mb: 0,
      max_loaded_models: 6,
      keep_resident: true,
      serial_mode: true,
      idle_unload_seconds: 180,
      loaded_count: 0,
      loaded_models: [],
      oom_events: 0,
      evictions: 0,
      last_fallback_reason: null,
    },
    map_cache: {
      entries: 0,
      max_entries: 64,
      disk_bytes: 0,
      max_disk_bytes: 1024,
      cache_dir: "C:\\cache",
    },
    ...overrides,
  };
}

describe("First-run GPU-matched model setup", () => {
  it("shows total unified memory and the Mac tier during initial setup", () => {
    const accel = makeAcceleration();
    accel.hardware.ram_total_mb = 16384;
    Object.assign(accel.hardware.gpu, {
      name: "Apple M2", vendor: "apple", backend: "coreml", vram_total_mb: 10649,
    });
    Object.assign(accel.hardware.active_profile, {
      tier: "pro", tier_code: "T2", label: "T2 · 专业档", summary: "建议 16 GB 统一内存",
    });
    accel.hardware.effective_tier = "pro";
    const noop = () => {};
    const html = renderToStaticMarkup(
      <FirstRunModelSetupDialog
        open models={[makeModel({recommended_tiers: ["pro"]})]} acceleration={accel}
        selectedMirror="official" onChangeMirror={noop} onStartDownload={noop}
        onPauseDownload={noop} onRetryFailed={noop} onContinueInBackground={noop}
        onSkip={noop} onCompleteClose={noop} onOpenModelCenter={noop}
      />,
    );
    expect(html).toContain("统一内存 16 GB");
    expect(html).toContain("T2 · 专业档");
    expect(html).not.toContain("10 GB");
  });

  it.each([
    ["pro", "codeformer-fp16"],
    ["ultra", "codeformer-fp32"],
  ] as const)("finishes the %s editor pack without downloading optional face restoration", (tier, id) => {
    const models = [
      makeModel({ id: "matte", tier, slot: "matte", installed: true }),
      makeModel({ id: "restore", tier, slot: "restore", installed: true }),
      makeModel({ id, tier, slot: "face_restore", installed: false }),
    ];
    const stats = resolveRecommendedPackStats(models, tier);
    expect(stats.models.map((item) => item.id)).toEqual(["matte", "restore"]);
    expect(stats.allInstalled).toBe(true);
    expect(stats.overallProgress).toBe(1);
    expect(stats.pendingModels).toHaveLength(0);
    expect(stats.totalBytes).toBe(200 * 1024 * 1024);
  });

  it("excludes cloud_slot and sdcpp_gguf from first-run recommended pack and aggregates progress smoothly", () => {
    const models: AIModelSpec[] = [
      makeModel({
        id: "birefnet-hr-matting",
        slot: "matte",
        size_bytes: 500 * 1024 * 1024,
        installed: true,
      }),
      makeModel({
        id: "depth-anything-v3-mono-large-fp16",
        slot: "depth",
        size_bytes: 500 * 1024 * 1024,
        download: {
          model_id: "depth-anything-v3-mono-large-fp16",
          status: "downloading",
          downloaded_bytes: 250 * 1024 * 1024,
          total_bytes: 500 * 1024 * 1024,
          progress: 0.5,
          speed_bytes_per_sec: 10 * 1024 * 1024,
          error: null,
          verified_sha256: null,
        },
      }),
      makeModel({
        id: "qwen-image-edit-2511-q4km",
        name: "Qwen-Image-Edit-2511 (20B GGUF Q4_K_M)",
        slot: "generative_edit",
        runtime: "sdcpp_gguf",
        size_bytes: 12 * 1024 * 1024 * 1024,
      }),
      makeModel({
        id: "gemma-4-26b-a4b-q4km",
        slot: "vlm_agent",
        runtime: "cloud_slot",
        size_bytes: 16 * 1024 * 1024 * 1024,
      }),
    ];

    const firstRun = getFirstRunRecommendedModels(models, "ultra");
    expect(firstRun.map((m) => m.id)).toEqual([
      "birefnet-hr-matting",
      "depth-anything-v3-mono-large-fp16",
    ]);
    expect(getExcludedHeavyRecommendedModels(models).map((m) => m.id)).toEqual([
      "qwen-image-edit-2511-q4km",
    ]);

    const stats = resolveRecommendedPackStats(models, "ultra");
    expect(stats.installedModels).toHaveLength(1);
    expect(stats.pendingModels).toHaveLength(1);
    expect(stats.activeCount).toBe(1);
    expect(stats.overallProgress).toBeCloseTo(0.75, 2);
  });

  it("renders confirmation, insufficient disk warning, downloading, failed, and completed states", () => {
    const models: AIModelSpec[] = [
      makeModel({
        id: "birefnet-hr-matting",
        slot: "matte",
        size_bytes: 800 * 1024 * 1024,
      }),
      makeModel({
        id: "qwen-image-edit-2511-q4km",
        name: "Qwen-Image-Edit-2511",
        slot: "generative_edit",
        runtime: "sdcpp_gguf",
        size_bytes: 12 * 1024 * 1024 * 1024,
      }),
    ];
    const noop = () => {};

    const confirmHtml = renderToStaticMarkup(
      <FirstRunModelSetupDialog
        open
        models={models}
        acceleration={makeAcceleration()}
        selectedMirror="hf_mirror"
        onChangeMirror={noop}
        onStartDownload={noop}
        onPauseDownload={noop}
        onRetryFailed={noop}
        onContinueInBackground={noop}
        onSkip={noop}
        onCompleteClose={noop}
        onOpenModelCenter={noop}
      />,
    );
    expect(confirmHtml).toContain("NVIDIA GeForce RTX 4090");
    expect(confirmHtml).toContain("T4 · 旗舰满血档");
    expect(confirmHtml).toContain("完整扩展权重");
    expect(confirmHtml).toContain("一键下载整套推荐模型");
    expect(confirmHtml).toContain("暂不下载，先体验");
    expect(confirmHtml).toContain("已默认跳过");

    const lowDiskHtml = renderToStaticMarkup(
      <FirstRunModelSetupDialog
        open
        models={models}
        acceleration={makeAcceleration({ disk_free_bytes: 200 * 1024 * 1024 })}
        selectedMirror="hf_mirror"
        onChangeMirror={noop}
        onStartDownload={noop}
        onPauseDownload={noop}
        onRetryFailed={noop}
        onContinueInBackground={noop}
        onSkip={noop}
        onCompleteClose={noop}
        onOpenModelCenter={noop}
      />,
    );
    expect(lowDiskHtml).toContain("目标磁盘可用空间不足");

    const downloadingHtml = renderToStaticMarkup(
      <FirstRunModelSetupDialog
        open
        models={[
          makeModel({
            id: "birefnet-hr-matting",
            slot: "matte",
            size_bytes: 400 * 1024 * 1024,
            download: {
              model_id: "birefnet-hr-matting",
              status: "downloading",
              downloaded_bytes: 200 * 1024 * 1024,
              total_bytes: 400 * 1024 * 1024,
              progress: 0.5,
              speed_bytes_per_sec: 12 * 1024 * 1024,
              error: null,
              verified_sha256: null,
            },
          }),
        ]}
        acceleration={makeAcceleration()}
        selectedMirror="hf_mirror"
        onChangeMirror={noop}
        onStartDownload={noop}
        onPauseDownload={noop}
        onRetryFailed={noop}
        onContinueInBackground={noop}
        onSkip={noop}
        onCompleteClose={noop}
        onOpenModelCenter={noop}
      />,
    );
    expect(downloadingHtml).toContain("50%");
    expect(downloadingHtml).toContain("12.0 MB/s");
    expect(downloadingHtml).toContain("转到后台继续");
    expect(downloadingHtml).toContain("暂停下载");

    const failedHtml = renderToStaticMarkup(
      <FirstRunModelSetupDialog
        open
        models={[
          makeModel({
            id: "birefnet-hr-matting",
            slot: "matte",
            download: {
              model_id: "birefnet-hr-matting",
              status: "failed",
              downloaded_bytes: 100 * 1024 * 1024,
              total_bytes: 400 * 1024 * 1024,
              progress: 0.25,
              error: "timeout",
              verified_sha256: null,
            },
          }),
        ]}
        acceleration={makeAcceleration()}
        selectedMirror="auto"
        onChangeMirror={noop}
        onStartDownload={noop}
        onPauseDownload={noop}
        onRetryFailed={noop}
        onContinueInBackground={noop}
        onSkip={noop}
        onCompleteClose={noop}
        onOpenModelCenter={noop}
      />,
    );
    expect(failedHtml).toContain("切国内镜像重试");

    const doneHtml = renderToStaticMarkup(
      <FirstRunModelSetupDialog
        open
        models={[makeModel({ id: "birefnet-hr-matting", slot: "matte", installed: true })]}
        acceleration={makeAcceleration()}
        selectedMirror="hf_mirror"
        onChangeMirror={noop}
        onStartDownload={noop}
        onPauseDownload={noop}
        onRetryFailed={noop}
        onContinueInBackground={noop}
        onSkip={noop}
        onCompleteClose={noop}
        onOpenModelCenter={noop}
      />,
    );
    expect(doneHtml).toContain("AI 修图引擎已就绪");
    expect(doneHtml).toContain("推荐模型已校验通过，可离线修图");
    expect(doneHtml).toContain("开始使用");
  });

  it("shows background progress pill inside ProjectHubView topbar", () => {
    const html = renderToStaticMarkup(
      <ProjectHubView
        projects={[]}
        loading={false}
        openingProjectId={null}
        error={null}
        lastProjectId={null}
        autoOpenLastProject={false}
        mobileP2pActive={false}
        onToggleAutoOpenLast={() => {}}
        onRefresh={() => {}}
        onOpenCreate={() => {}}
        onOpenProject={() => {}}
        onOpenSettings={() => {}}
        onChangeStatus={async () => {}}
        onDeleteProject={async () => {}}
        onOpenMobileP2p={() => {}}
        modelPackProgress={{
          activeCount: 2,
          failedCount: 0,
          overallProgress: 0.42,
          installedCount: 5,
          totalCount: 13,
          speedBytesPerSec: 8 * 1024 * 1024,
        }}
      />,
    );
    expect(html).toContain("AI 42%");
  });

  it("sends include_heavy_generative and cancel requests via client helpers", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ tasks: [], cancelled: [] }),
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await installRecommendedPack("ultra", true, { includeHeavyGenerative: false });
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining("/api/models/install-recommended"),
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          tier: "ultra",
          commercial_only: true,
          include_heavy_generative: false,
        }),
      }),
    );

    await cancelAIModelDownloads();
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining("/api/models/cancel"),
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({}),
      }),
    );
  });
});

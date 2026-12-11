import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PersonalMaxQualityPanel } from "./PersonalMaxQualityPanel";
import {
  configurePersonalCloud,
  configurePersonalSdCpp,
  fetchPersonalCatalog,
  fetchPersonalCloudStatus,
  fetchPersonalSdCppStatus,
  previewPersonalCloudSlot,
  unloadPersonalCloudModels,
} from "../services/client";
import type {
  PersonalCatalogResponse,
  PersonalCloudStatus,
  SdCppEngineStatus,
} from "../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function buildSampleCatalog(): PersonalCatalogResponse {
  return {
    version: 1,
    local_tier: "pro",
    local_tier_code: "T2",
    local_gpu: {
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
    turing_guard_active: true,
    cloud_tier: "cloud_flagship",
    license_summary: {
      commercial_safe: 8,
      conditional_community: 10,
      personal_non_commercial: 10,
    },
    recommended_matrix: {
      matte: {
        model_id: "birefnet-v2-4k-cloud",
        name: "BiRefNet-V2 4K Matting",
        runtime: "cloud_slot",
        precision: "bf16",
        license: "DINOv3 License",
        license_tier: "conditional_community",
        commercial_ok: false,
        conditional_commercial: true,
        fusion_mode: "alpha_matte",
        execution_target: "cloud",
        turing_notes: "",
      },
      restore: {
        model_id: "seedvr2-7b-fp16-cloud",
        name: "SeedVR2-7B 2K/4K Restore",
        runtime: "cloud_slot",
        precision: "fp16",
        license: "Apache-2.0",
        license_tier: "commercial_safe",
        commercial_ok: true,
        conditional_commercial: false,
        fusion_mode: "identity_gated_restore",
        execution_target: "cloud",
        turing_notes: "",
      },
      generative_relight: {
        model_id: "lbm-relighting-fp16-cloud",
        name: "LBM Relighting (1-Step)",
        runtime: "cloud_slot",
        precision: "fp16",
        license: "CC-BY-NC-4.0",
        license_tier: "personal_non_commercial",
        commercial_ok: false,
        conditional_commercial: false,
        fusion_mode: "illumination_ratio",
        execution_target: "cloud",
        turing_notes: "",
      },
    },
    models: [],
  };
}

function buildSampleSdCpp(): SdCppEngineStatus {
  return {
    state: "ready",
    runtime_dir: "C:\\AI\\sdcpp",
    weights_dir: "C:\\AI\\weights",
    cli_path: "C:\\AI\\sdcpp\\sd-cli.exe",
    hardware_plan: {
      backend: "cuda0",
      params_backend: "disk",
      max_vram: "7.2G",
      max_ram: "16G",
      use_mmap: true,
      vae_tiling: true,
      attention_arg: "auto",
      turing_guard_active: true,
    },
    recipes: [
      {
        model_id: "qwen-image-2.1-7b-q4",
        recipe_id: "qwen-image-2.1-7b-q4",
        name: "Qwen-Image-2.1 (7B Q4_K_M · RGBA)",
        slot: "generative_edit",
        license: "Qwen-Image-2.1 Non-Commercial",
        license_tier: "personal_non_commercial",
        commercial_ok: false,
        fusion_mode: "multiband_skin",
        runtime_ready: true,
        weights_ready: true,
        ready: true,
        missing_weights: [],
        default_size: 1024,
        supports_ref_images: 4,
        supports_rgba_output: true,
        turing_notes: "Turing RTX 2080 8GB: Q4_K_M + disk offload",
      },
      {
        model_id: "seedvr2-3b-q4",
        recipe_id: "seedvr2-3b-q4",
        name: "SeedVR2-3B One-Step Restore (Q4)",
        slot: "restore",
        license: "Apache-2.0",
        license_tier: "commercial_safe",
        commercial_ok: true,
        fusion_mode: "identity_gated_restore",
        runtime_ready: true,
        weights_ready: false,
        ready: false,
        missing_weights: ["seedvr2/seedvr2_ema_3b-Q4_K_M.gguf"],
        default_size: 1024,
        supports_ref_images: 1,
        supports_rgba_output: false,
        turing_notes: "",
      },
    ],
  };
}

function buildSampleCloud(): PersonalCloudStatus {
  return {
    configured: true,
    base_url: "https://colab-g4.trycloudflare.com",
    has_token: true,
    status: "ready",
    error: null,
    capabilities: {
      status: "ok",
      gpu_name: "NVIDIA RTX PRO 6000 Blackwell",
      vram_total_mb: 98304,
      vram_free_mb: 90112,
      cloud_tier: "cloud_flagship",
      tier_code: "T6",
      commercial_only: false,
      resident_mode: true,
      worker_version: "0.1.0",
      slots: [
        {
          slot: "matte",
          model_id: "birefnet-v2-4k-cloud",
          name: "BiRefNet-V2 4K Matting",
          precision: "bf16",
          license: "DINOv3 License",
          license_tier: "conditional_community",
          commercial_ok: false,
          loaded_in_vram: true,
          max_input_size: 4096,
        },
        {
          slot: "generative_relight",
          model_id: "lbm-relighting-fp16-cloud",
          name: "LBM Relighting (1-Step)",
          precision: "fp16",
          license: "CC-BY-NC-4.0",
          license_tier: "personal_non_commercial",
          commercial_ok: false,
          loaded_in_vram: false,
          max_input_size: 1024,
        },
      ],
    },
  };
}

describe("PersonalMaxQualityPanel", () => {
  it("renders T6 Colab G4 cloud status, RTX 2080 Turing guard, and 3-tier license badges", () => {
    const html = renderToStaticMarkup(
      <PersonalMaxQualityPanel
        photoPath="/photos/portrait.jpg"
        initialCatalog={buildSampleCatalog()}
        initialSdCpp={buildSampleSdCpp()}
        initialCloud={buildSampleCloud()}
      />,
    );

    expect(html).toContain("Google AI Ultra / 云端 GPU 直连");
    expect(html).toContain("T6 · NVIDIA RTX PRO 6000 Blackwell · 96GB · 热驻留");
    expect(html).toContain("剩余显存 88.0 GB");
    expect(html).toContain("释放云端显存");
    expect(html).toContain("一键本机 RTX 2080 体检");
    expect(html).toContain("深度校验 SHA-256");
    expect(html).toContain("云端预览");
    expect(html).toContain("Turing 安全护栏 · auto · disk offload");
    expect(html).toContain("原生 RGBA");
    expect(html).toContain("纯商用 · Apache-2.0");
    expect(html).toContain("条件社区 · DINOv3 License");
    expect(html).toContain("个人非商 · CC-BY-NC-4.0");
    expect(html).toContain("已启用 RTX 2080 / Turing 兼容过滤");
  });

  it("shows actionable license-policy guidance when cloud is ready under commercialOnly mode and avoids mask-less preview on inpaint", () => {
    const cloudWithInpaint = buildSampleCloud();
    cloudWithInpaint.capabilities?.slots.push({
      slot: "inpaint",
      model_id: "objectclear-cvpr26-cloud",
      name: "ObjectClear",
      precision: "fp16",
      license: "NTU S-Lab License 1.0",
      license_tier: "personal_non_commercial",
      commercial_ok: false,
      loaded_in_vram: false,
      max_input_size: 1024,
    });
    const html = renderToStaticMarkup(
      <PersonalMaxQualityPanel
        photoPath="/photos/portrait.jpg"
        commercialOnly={true}
        initialCatalog={buildSampleCatalog()}
        initialSdCpp={buildSampleSdCpp()}
        initialCloud={cloudWithInpaint}
      />,
    );

    expect(html).toContain("当前处于「仅商用安全权重」模式");
    expect(html).toContain("ALL · 扩展协议");
    expect(html).toContain("常规管线受商用策略过滤");
    expect(html).toContain("需涂抹掩码 · 消除笔刷自动调用");
  });

  it("wires personal catalog, sd-cli, cloud config, cloud unload, and cloud slot preview client helpers", async () => {
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/models/personal/catalog")) {
        return new Response(JSON.stringify(buildSampleCatalog()), { status: 200 });
      }
      if (url.endsWith("/api/models/personal/sdcpp")) {
        return new Response(JSON.stringify(buildSampleSdCpp()), { status: 200 });
      }
      if (url.endsWith("/api/models/personal/cloud/unload")) {
        return new Response(
          JSON.stringify({
            ok: true,
            unloaded: ["birefnet-v2-4k-cloud"],
            vram_free_mb: 96256,
            vram_total_mb: 98304,
            message: "已释放 1 个云端驻留模型",
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/models/personal/cloud/slots/generative_relight/preview")) {
        const body = JSON.parse(String(init?.body ?? "{}"));
        expect(body.input_path).toBe("/photos/a.jpg");
        expect(body.strength).toBe(0.8);
        return new Response(
          JSON.stringify({
            applied: true,
            slot: "generative_relight",
            model_id: "lbm-relighting-fp16-cloud",
            fusion_mode: "illumination_ratio",
            elapsed_ms: 420.5,
            message: null,
            baseline: "data:image/png;base64,AAA",
            evaluated: "data:image/png;base64,BBB",
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/models/personal/cloud")) {
        return new Response(JSON.stringify(buildSampleCloud()), { status: 200 });
      }
      return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    const cat = await fetchPersonalCatalog({ commercialOnly: true, cloudTier: "cloud_flagship" });
    expect(cat.local_tier_code).toBe("T2");
    expect(mockFetch.mock.calls[0]?.[0]).toContain("commercial_only=true");
    expect(mockFetch.mock.calls[0]?.[0]).toContain("cloud_tier=cloud_flagship");

    const sd = await fetchPersonalSdCppStatus();
    expect(sd.hardware_plan.turing_guard_active).toBe(true);

    const sdCfg = await configurePersonalSdCpp("C:\\AI\\sdcpp", "C:\\AI\\weights");
    expect(sdCfg.state).toBe("ready");

    const cloudStatus = await fetchPersonalCloudStatus(true);
    expect(cloudStatus.capabilities?.tier_code).toBe("T6");

    const cloudCfg = await configurePersonalCloud("https://colab-g4.trycloudflare.com", "secret");
    expect(cloudCfg.status).toBe("ready");

    const unloadRes = await unloadPersonalCloudModels();
    expect(unloadRes.ok).toBe(true);
    expect(unloadRes.unloaded).toEqual(["birefnet-v2-4k-cloud"]);

    const preview = await previewPersonalCloudSlot("generative_relight", "/photos/a.jpg", {
      modelId: "lbm-relighting-fp16-cloud",
      strength: 0.8,
    });
    expect(preview.applied).toBe(true);
    expect(preview.fusion_mode).toBe("illumination_ratio");
    expect(preview.evaluated).toBe("data:image/png;base64,BBB");
  });
});

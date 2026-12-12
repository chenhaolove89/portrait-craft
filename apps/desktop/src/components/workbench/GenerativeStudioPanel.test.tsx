import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GenerativeStudioPanel } from "./GenerativeStudioPanel";
import {
  cancelPersonalGenerativeEdit,
  downloadPersonalGenerativePng,
  exportPersonalGenerativePsd,
  fetchPersonalDoctor,
  runPersonalGenerativeEdit,
  savePersonalGenerativeLayer,
} from "../../services/client";
import type {
  PersonalCloudStatus,
  PersonalGenerativeRunResult,
  SdCppEngineStatus,
} from "../../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function buildCloudStatus(): PersonalCloudStatus {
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
      vram_free_mb: 90000,
      cloud_tier: "cloud_flagship",
      tier_code: "T6",
      commercial_only: false,
      resident_mode: true,
      worker_version: "1.1.0",
      slots: [
        {
          slot: "generative_edit",
          model_id: "minimax-h3-image-33b-cloud",
          name: "MiniMax H3-Image (33.1B)",
          precision: "fp8",
          license: "MiniMax Community",
          license_tier: "conditional_community",
          commercial_ok: false,
          loaded_in_vram: true,
          max_input_size: 4096,
        },
      ],
    },
  };
}

function buildSdCppStatus(): SdCppEngineStatus {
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
        turing_notes: "",
      },
    ],
  };
}

describe("GenerativeStudioPanel", () => {
  it("renders Cloud T6 + local sd-cli status, multiband_skin, local mask, split curtain, lightbox, ArcFace gate, RGBA and PSD export", () => {
    const rgbaResult: PersonalGenerativeRunResult = {
      result_id: "fullres-cache-token-001",
      applied: true,
      backend_used: "sdcpp",
      slot: "generative_edit",
      model_id: "qwen-image-2.1-7b-q4",
      fusion_mode: "rgba_layer",
      has_alpha: true,
      ref_count: 2,
      elapsed_ms: 8120,
      identity_gate: {
        status: "pass",
        similarity: 0.914,
        blend_weight: 1.0,
        pass_threshold: 0.85,
        reject_threshold: 0.72,
        message: "身份一致性校验通过",
      },
      saved_layer_path: "/exports/portrait-qwen-image-2.1-7b-q4-s42-layer.png",
      baseline: "data:image/png;base64,AAA",
      evaluated: "data:image/png;base64,BBB",
      message: null,
    };

    const html = renderToStaticMarkup(
      <GenerativeStudioPanel
        inputPath="/photos/portrait.jpg"
        outputDir="/exports"
        initialCloud={buildCloudStatus()}
        initialSdCpp={buildSdCppStatus()}
        initialRefPaths={["/refs/dress.jpg", "/refs/studio-bg.jpg"]}
        initialResult={rgbaResult}
      />,
    );

    expect(html).toContain("云端 T6 · 96GB 就绪");
    expect(html).toContain("本机 sd-cli (1 配方就绪)");
    expect(html).toContain("刷新状态");
    expect(html).toContain("dress.jpg");
    expect(html).toContain("studio-bg.jpg");
    expect(html).toContain("3-Band CIE-LAB 锁毛孔皮肤融合");
    expect(html).toContain("上传灰度掩码 PNG");
    expect(html).toContain("卷帘对比");
    expect(html).toContain("100% / 200% 审片灯箱");
    expect(html).toContain("高清审片灯箱");
    expect(html).toContain("原生 RGBA 透明通道");
    expect(html).toContain("ai-rgba-checkerboard");
    expect(html).toContain("clip-path:inset(0 0 0 50%)");
    expect(html).toContain("ArcFace 身份门控通过");
    expect(html).toContain("0.914");
    expect(html).toContain("写入透明 RGBA 图层文件");
    expect(html).toContain("导出多层 PSD");
    expect(html).toContain("下载原尺寸 PNG");
    expect(html).not.toContain('href="data:image/png');
    expect(html).toContain("已落盘图层：/exports/portrait-qwen-image-2.1-7b-q4-s42-layer.png");
  });

  it("renders ArcFace face-drift interception alert cleanly when blocked", () => {
    const blockedResult: PersonalGenerativeRunResult = {
      applied: false,
      backend_used: "cloud",
      slot: "generative_edit",
      model_id: "minimax-h3-image-33b-cloud",
      fusion_mode: "none",
      has_alpha: false,
      ref_count: 1,
      elapsed_ms: 1500,
      identity_gate: {
        status: "blocked",
        similarity: 0.61,
        blend_weight: 0.0,
        pass_threshold: 0.85,
        reject_threshold: 0.72,
        message: "检测到换脸漂移",
      },
      saved_layer_path: null,
      baseline: "data:image/png;base64,AAA",
      evaluated: "data:image/png;base64,BBB",
      message: null,
    };

    const html = renderToStaticMarkup(
      <GenerativeStudioPanel
        inputPath="/photos/portrait.jpg"
        initialResult={blockedResult}
      />,
    );

    expect(html).toContain("已拦截换脸漂移");
    expect(html).toContain("0.610");
    expect(html).not.toContain("导出多层 PSD");
    expect(html).not.toContain("下载原尺寸 PNG");
  });

  it("downloads only the source-bound native result and reports expired results", async () => {
    const mock = vi.fn()
      .mockResolvedValueOnce(new Response(new Uint8Array([137, 80, 78, 71]), { headers: { "Content-Type": "image/png" } }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "原尺寸结果已过期" }), { status: 422 }));
    globalThis.fetch = mock;
    const png = await downloadPersonalGenerativePng("a.jpg", "native-result");
    expect(png.type).toBe("image/png");
    expect(String(mock.mock.calls[0][0])).toMatch(/generative\/download-png$/);
    expect(JSON.parse(mock.mock.calls[0][1].body)).toEqual({ source_path: "a.jpg", result_id: "native-result" });
    await expect(downloadPersonalGenerativePng("a.jpg", "expired-id")).rejects.toThrow("原尺寸结果已过期");
  });

  it("calls generative run, cancel, save-layer, export-psd, and doctor client endpoints", async () => {
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/models/personal/generative/run")) {
        const body = JSON.parse(String(init?.body ?? "{}"));
        expect(body.ref_paths).toEqual(["/refs/1.png", "/refs/2.png"]);
        expect(body.fusion_mode).toBe("multiband_skin");
        expect(body.enforce_identity_gate).toBe(true);
        return new Response(
          JSON.stringify({
            applied: true,
            backend_used: "cloud",
            slot: "generative_retouch",
            model_id: "flux2-dev-32b-bf16-cloud",
            fusion_mode: "multiband_skin",
            has_alpha: false,
            ref_count: 2,
            elapsed_ms: 900,
            result_id: "fullres-cache-token-001",
            identity_gate: {
              status: "pass",
              similarity: 0.93,
              blend_weight: 1.0,
              pass_threshold: 0.85,
              reject_threshold: 0.72,
              message: "ok",
            },
            saved_layer_path: null,
            baseline: "data:image/png;base64,A",
            evaluated: "data:image/png;base64,B",
            message: null,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/models/personal/generative/cancel")) {
        return new Response(JSON.stringify({ cancelled: true, message: "已中止" }), { status: 200 });
      }
      if (url.endsWith("/api/models/personal/generative/save-layer")) {
        const body = JSON.parse(String(init?.body ?? "{}"));
        expect(body.result_id).toBe("fullres-cache-token-001");
        return new Response(
          JSON.stringify({
            saved: true,
            path: "/exports/portrait-qwen21-rgba.png",
            width: 6000,
            height: 4000,
            has_alpha: true,
            size_bytes: 123456,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/models/personal/generative/export-psd")) {
        const body = JSON.parse(String(init?.body ?? "{}"));
        expect(body.result_id).toBe("fullres-cache-token-001");
        return new Response(
          JSON.stringify({
            exported: true,
            format: "psd",
            path: "/exports/portrait-flux2.psd",
            layer_png_path: null,
            placed_layers: 2,
            size_bytes: 654321,
            message: "已导出多层 PSD",
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/models/personal/doctor")) {
        return new Response(
          JSON.stringify({
            gpu_name: "NVIDIA GeForce RTX 2080",
            vram_total_mb: 8192,
            compute_capability: "7.5",
            local_tier: "pro",
            local_tier_code: "T2",
            turing_guard_active: true,
            hardware_plan: buildSdCppStatus().hardware_plan,
            sdcpp_runtime_dir: "C:\\AI\\sdcpp",
            sdcpp_weights_dir: "C:\\AI\\weights",
            sdcpp_cli_path: "C:\\AI\\sdcpp\\sd-cli.exe",
            sdcpp_runtime_ready: true,
            runtime_manifest_present: true,
            runtime_manifest_ok: true,
            runtime_error: null,
            arcface: { ready: true, model_path: "C:\\AI\\models\\glintr100.onnx", searched_paths: [] },
            cloud_configured: true,
            cloud_base_url: "https://colab-g4.trycloudflare.com",
            cloud_status: "ready",
            cloud_tier_code: "T6",
            cloud_gpu_name: "NVIDIA RTX PRO 6000 Blackwell",
            cloud_error: null,
            recipes: [],
            recommendations: [],
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    const runRes = await runPersonalGenerativeEdit({
      input_path: "/photos/portrait.jpg",
      slot: "generative_retouch",
      fusion_mode: "multiband_skin",
      ref_paths: ["/refs/1.png", "/refs/2.png"],
      enforce_identity_gate: true,
    });
    expect(runRes.applied).toBe(true);
    expect(runRes.ref_count).toBe(2);
    expect(runRes.fusion_mode).toBe("multiband_skin");
    expect(runRes.result_id).toBe("fullres-cache-token-001");

    const cancelRes = await cancelPersonalGenerativeEdit();
    expect(cancelRes.cancelled).toBe(true);

    const saveRes = await savePersonalGenerativeLayer({
      source_path: "/photos/portrait.jpg",
      result_id: runRes.result_id,
      image_data_url: "data:image/png;base64,BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB",
      output_dir: "/exports",
      suffix: "qwen21-rgba",
    });
    expect(saveRes.saved).toBe(true);
    expect(saveRes.width).toBe(6000);
    expect(saveRes.has_alpha).toBe(true);

    const psdRes = await exportPersonalGenerativePsd({
      source_path: "/photos/portrait.jpg",
      result_id: runRes.result_id,
      image_data_url: "data:image/png;base64,BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB",
      output_dir: "/exports",
      layer_name: "AI Layer",
    });
    expect(psdRes.exported).toBe(true);
    expect(psdRes.format).toBe("psd");

    const doc = await fetchPersonalDoctor({ verifySha256: true, probeCloud: true });
    expect(doc.turing_guard_active).toBe(true);
    expect(doc.arcface.ready).toBe(true);
    expect(mockFetch.mock.calls[4]?.[0]).toContain("verify_sha256=true");
    expect(mockFetch.mock.calls[4]?.[0]).toContain("probe_cloud=true");
  });
});

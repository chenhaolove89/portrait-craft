import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GenerativeStudioPanel, cleanupPoint } from "./GenerativeStudioPanel";
import {
  applyCleanup,
  loadCleanupBase,
  remapCleanupFaces,
  downloadPersonalGenerativePng,
  exportPersonalGenerativePsd,
  fetchPersonalDoctor,
  runPersonalGenerativeEdit,
  savePersonalGenerativeLayer,
} from "../../services/client";
import type {
  SdCppEngineStatus,
} from "../../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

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
  it("offers local removal only and requires ending a preset trial", () => {
    const html = renderToStaticMarkup(
      <GenerativeStudioPanel inputPath="a.jpg" onApply={vi.fn()} disabled />,
    );
    expect(html).toContain("AI 局部消除");
    expect(html).toContain("结束预设试看");
    expect(html).toContain("disabled");
    expect(html).not.toMatch(/提示词|参考图|重打光|换脸|生成式美颜|换装/);
    const applied = renderToStaticMarkup(
      <GenerativeStudioPanel inputPath="a.jpg" cleanupId={"e".repeat(64)} onApply={vi.fn()} />,
    );
    expect(applied).toContain("继续消除");
    expect(applied).toContain("移除消除图层");
  });

  it("keeps per-person adjustments attached when the left bystander disappears", async () => {
    const source = { input_path: "a.jpg", cleanup_id: null };
    const key = "b".repeat(64);
    const edits = [{ face_index: 1, overrides: { dodge_burn: 0.5 } }];
    const signal = new AbortController().signal;
    const mock = vi.fn().mockResolvedValueOnce(Response.json([0])).mockResolvedValueOnce(Response.json([]));
    globalThis.fetch = mock;
    expect(await remapCleanupFaces(source, key, [], signal)).toEqual([]);
    expect(mock).not.toHaveBeenCalled();
    expect(await remapCleanupFaces(source, key, edits, signal)).toEqual([{ ...edits[0], face_index: 0 }]);
    expect(JSON.parse(mock.mock.calls[0][1].body)).toEqual({ ...source, next_cleanup_id: key, face_indices: [1] });
    await expect(remapCleanupFaces(source, key, edits, signal)).rejects.toThrow("逐人精修归属");
    expect(edits[0].face_index).toBe(1);
  });

  it("converts pointer coordinates on a scaled photo and clips to the image", () => {
    const rect = { left: 180, top: 47, width: 760, height: 380 };
    expect(cleanupPoint(560, 142, rect)).toEqual([0.5, 0.25]);
    expect(cleanupPoint(-1, 500, rect)).toEqual([0, 1]);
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

  it("calls masked preview, explicit apply, save-layer, export-psd, and doctor client endpoints", async () => {
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/generative/base")) {
        return Response.json({ baseline: "base", source_sha256: "a".repeat(64), model_id: "lama" });
      }
      if (url.endsWith("/generative/run")) {
        const body = JSON.parse(String(init?.body));
        expect(body.target).toBe("object");
        expect(body.strokes).toHaveLength(1);
        expect(body.source_sha256).toBe("a".repeat(64));
        expect(body.prompt).toBeUndefined();
        expect(body.ref_paths).toBeUndefined();
        return Response.json({ result_id: "fullres-cache-token-001", model_id: "lama", evaluated: "preview" });
      }
      if (url.endsWith("/generative/apply")) {
        expect(JSON.parse(String(init?.body))).toEqual({
          input_path: "/photos/portrait.jpg", result_id: "fullres-cache-token-001", cleanup_id: null,
        });
        return Response.json({ cleanup_id: "b".repeat(64) });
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

    const source = { input_path: "/photos/portrait.jpg", cleanup_id: null };
    const base = await loadCleanupBase(source);
    const runRes = await runPersonalGenerativeEdit({
      ...source, target: "object", source_sha256: base.source_sha256,
      strokes: [{ mode: "paint", size: 0.07, flow: 1, feather: 0, points: [[0.3, 0.7]] }],
    });
    expect(mockFetch).toHaveBeenCalledTimes(2);
    const layer = await applyCleanup(source, runRes.result_id);
    expect(layer.cleanup_id).toBe("b".repeat(64));

    const saveRes = await savePersonalGenerativeLayer({
      source_path: "/photos/portrait.jpg",
      result_id: runRes.result_id,
      output_dir: "/exports",
      suffix: "qwen21-rgba",
    });
    expect(saveRes.saved).toBe(true);
    expect(saveRes.width).toBe(6000);
    expect(saveRes.has_alpha).toBe(true);

    const psdRes = await exportPersonalGenerativePsd({
      source_path: "/photos/portrait.jpg",
      result_id: runRes.result_id,
      output_dir: "/exports",
      layer_name: "AI Layer",
    });
    expect(psdRes.exported).toBe(true);
    expect(psdRes.format).toBe("psd");

    const doc = await fetchPersonalDoctor({ verifySha256: true, probeCloud: true });
    expect(doc.turing_guard_active).toBe(true);
    expect(doc.arcface.ready).toBe(true);
    expect(mockFetch.mock.calls[5]?.[0]).toContain("verify_sha256=true");
    expect(mockFetch.mock.calls[5]?.[0]).toContain("probe_cloud=true");
  });
});

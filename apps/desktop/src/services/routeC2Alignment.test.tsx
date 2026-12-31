import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DeliveryJobs } from "../components/DeliveryJobs";
import { DeliveryPanel } from "../components/DeliveryPanel";
import { ExportSettings } from "../components/EditWorkbench";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { LocalGradientOverlay } from "../components/LocalGradientOverlay";
import { cancelJob, connectJobWebSocket, retryJob } from "./client";
import { buildBatchPayload } from "./delivery";
import { defaultBackdropSettings, fromPreset, normalizeRecipe } from "./recipes";
import { syncRecipeFields } from "./recipeSync";
import type { BatchJobStatus, EditPreview, LocalAdjustment, PresetConfig } from "../types/api";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function makePreset(childSafe = false): PresetConfig {
  return {
    name: childSafe ? "child_safe" : "commercial_portrait",
    display_name: childSafe ? "Child Safe" : "Commercial Portrait",
    description: "Test preset",
    child_safe: childSafe,
    export_format: "jpg",
    export_bit_depth: 8,
    export_color_space: "display_p3",
    preserve_exif: true,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
    strengths: {
      skin_smoothing: 0.25,
      neutral_gray: 0.1,
      skin_whitening: 0.15,
      skin_tone_unify: 0.2,
      body_skin_tone: 0.2,
      blemish_removal: 0.4,
      shine_removal: 0.15,
      eyeglass_glare_removal: 0.3,
      eye_bag_removal: 0.2,
      nasolabial_fold: 0.2,
      fine_wrinkle_removal: 0.2,
      smile_line_sculpt: 0.2,
      double_chin_removal: 0.25,
      neck_wrinkle_removal: 0.2,
      under_eye_cleanup: 0.15,
      dodge_burn: 0.2,
      warmth_shift: 0.05,
      highlight_recovery: 0.25,
      shadow_lift: 0.15,
      preserve_texture: 0.9,
      eye_white: 0.1,
      teeth_whitening: 0.1,
      lip_color: 0.1,
      eyebrow_detail: 0.1,
      eye_size: 0.05,
      nose_width: 0,
      mouth_width: 0,
      jaw_slim: 0.1,
      hair_part_fill: 0.35,
      hair_shine: 0.28,
      hair_volume: 0.22,
      lipstick: 0.2,
      lipstick_shade: "bean_paste",
      lipstick_finish: "gloss",
      aegyo_sal: 0.32,
      body_skin_smoothing: 0,
      body_skin_evenness: 0,
      underarm_cleanup: 0,
      clothing_dewrinkle: 0,
      head_scale: 0,
      shoulder_width: 0,
      waist_slim: 0,
      arm_slim: 0,
      hip_width: 0,
      leg_slim: 0,
      leg_length: 0,
      allow_liquify: false,
      allow_face_reshape: true,
      allow_body_reshape: false,
      auto_subject_adaptation: true,
    },
  };
}

describe("Route C2 full-stack parameter alignment & UX guarantees", () => {
  it("normalizes all M2/M3/C1 recipe parameters with safe defaults and clamping", () => {
    const base = fromPreset(makePreset(false));
    expect(base.export_color_space).toBe("display_p3");
    expect(base.preserve_exif).toBe(true);
    expect(base.strength_overrides.eyeglass_glare_removal).toBe(0.3);
    expect(base.strength_overrides.lipstick_finish).toBe("gloss");
    expect(base.strength_overrides.aegyo_sal).toBe(0.32);
    expect(base.strength_overrides.auto_subject_adaptation).toBe(true);
    expect(base.adjustments.backdrop).toEqual(defaultBackdropSettings());

    const sanitized = normalizeRecipe({
      ...base,
      export_color_space: "invalid_space" as unknown as "srgb",
      strength_overrides: {
        ...base.strength_overrides,
        lipstick_finish: "neon" as unknown as "satin",
      },
      adjustments: {
        ...base.adjustments,
        backdrop: {
          cleanup_strength: 1.8,
          replace_mode: "studio_gradient",
          replace_color: "#abc123",
          gradient_edge_darken: -0.5,
          decontaminate_edges: 0.9,
          edge_match_strength: 0.4,
        },
      },
    });
    expect(sanitized.export_color_space).toBe("srgb");
    expect(sanitized.strength_overrides.lipstick_finish).toBe("satin");
    expect(sanitized.adjustments.backdrop).toEqual({
      cleanup_strength: 1,
      edge_extend: 0,
      replace_mode: "studio_gradient",
      replace_color: "#ABC123",
      gradient_edge_darken: 0,
      decontaminate_edges: 0.9,
      edge_match_strength: 0.4,
    });
  });

  it("syncs M2/M3 portrait parameters, relight/restore/backdrop, and lens_distortion without overriding target crop_box", () => {
    const source = fromPreset(makePreset(false));
    source.strength_overrides.highlight_recovery = 0.66;
    source.strength_overrides.eyeglass_glare_removal = 0.55;
    source.strength_overrides.double_chin_removal = 0.42;
    source.strength_overrides.neck_wrinkle_removal = 0.38;
    source.strength_overrides.hair_part_fill = 0.48;
    source.strength_overrides.hair_shine = 0.44;
    source.strength_overrides.hair_volume = 0.36;
    source.strength_overrides.aegyo_sal = 0.31;
    source.strength_overrides.lipstick_finish = "matte";
    source.strength_overrides.auto_subject_adaptation = true;
    source.adjustments.relight = {
      preset: "studio_left",
      strength: 62,
      warmth: 12,
      shadow_lift: 20,
      preserve_background: 88,
    };
    source.adjustments.restore = {
      mode: "denoise",
      strength: 45,
      detail_preserve: 50,
      face_restore_enabled: true,
      face_restore_fidelity: 0.85,
      face_restore_strength: 60,
    };
    source.adjustments.backdrop = {
      cleanup_strength: 0.6,
      replace_mode: "solid",
      replace_color: "#4378B8",
      gradient_edge_darken: 0.2,
      decontaminate_edges: 0.8,
      edge_match_strength: 0.35,
    };
    source.adjustments.framing.lens_distortion = 18;
    source.adjustments.framing.crop_box = [0.1, 0.1, 0.9, 0.9];

    const target = fromPreset(makePreset(false));
    target.strength_overrides.highlight_recovery = 0;
    target.strength_overrides.eyeglass_glare_removal = 0;
    target.strength_overrides.hair_volume = 0;
    target.strength_overrides.lipstick_finish = "satin";
    target.strength_overrides.auto_subject_adaptation = false;
    target.adjustments.framing.crop_box = [0.2, 0.2, 0.8, 0.8];

    const synced = syncRecipeFields(target, source, [
      "skinAndWhitening",
      "wrinklesAndDetails",
      "reshape",
      "colorAndRegions",
    ]);

    expect(synced.strength_overrides.highlight_recovery).toBe(0.66);
    expect(synced.strength_overrides.eyeglass_glare_removal).toBe(0.55);
    expect(synced.strength_overrides.double_chin_removal).toBe(0.42);
    expect(synced.strength_overrides.neck_wrinkle_removal).toBe(0.38);
    expect(synced.strength_overrides.hair_part_fill).toBe(0.48);
    expect(synced.strength_overrides.hair_shine).toBe(0.44);
    expect(synced.strength_overrides.hair_volume).toBe(0.36);
    expect(synced.strength_overrides.aegyo_sal).toBe(0.31);
    expect(synced.strength_overrides.lipstick_finish).toBe("matte");
    expect(synced.strength_overrides.auto_subject_adaptation).toBe(true);
    expect(synced.adjustments.relight).toEqual(source.adjustments.relight);
    expect(synced.adjustments.restore).toEqual(source.adjustments.restore);
    expect(synced.adjustments.backdrop).toEqual(source.adjustments.backdrop);
    expect(synced.adjustments.framing.lens_distortion).toBe(18);
    expect(synced.adjustments.framing.crop_box).toEqual([0.2, 0.2, 0.8, 0.8]);
  });

  it("wires cancelJob, retryJob, and session_exposure_wb_sync in batch payloads", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ job_id: "job_1", status: "cancelled" }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ job_id: "job_2", status: "queued", total_images: 2 }),
      });
    vi.stubGlobal("fetch", fetchMock);

    const cancelled = await cancelJob("job_1");
    expect(cancelled.status).toBe("cancelled");
    expect(fetchMock.mock.calls[0][0]).toMatch(/\/jobs\/job_1\/cancel$/);
    expect(fetchMock.mock.calls[0][1]?.method).toBe("POST");

    const retried = await retryJob("job_1");
    expect(retried.job_id).toBe("job_2");
    expect(fetchMock.mock.calls[1][0]).toMatch(/\/jobs\/job_1\/retry$/);
    expect(fetchMock.mock.calls[1][1]?.method).toBe("POST");

    const payload = buildBatchPayload({
      importScope: "folder",
      inputDir: "D:/shoot",
      images: [{ path: "D:/shoot/a.jpg" }],
      outputDir: "D:/out",
      recipe: fromPreset(makePreset(false)),
      computeMode: "hybrid",
      recursive: false,
      sessionToneConsistency: true,
      sessionExposureWbSync: true,
      sessionExposureWbStrength: 0.7,
    });
    expect(payload.compute_mode).toBe("hybrid");
    expect(payload.session_tone_consistency).toBe(true);
    expect(payload.session_exposure_wb_sync).toBe(true);
    expect(payload.session_exposure_wb_strength).toBe(0.7);
  });

  it("reconnects Job WebSocket automatically on unexpected drop and stops once terminal", () => {
    vi.useFakeTimers();
    const instances: Array<{
      onopen: (() => void) | null;
      onmessage: ((e: { data: string }) => void) | null;
      onclose: (() => void) | null;
      close: () => void;
    }> = [];
    class FakeWebSocket {
      onopen: (() => void) | null = null;
      onmessage: ((e: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      constructor(public url: string) {
        instances.push(this);
      }
      close() {
        this.onclose?.();
      }
    }
    vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);

    const updates: string[] = [];
    const onClose = vi.fn();
    const handle = connectJobWebSocket("job_ws_1", (job) => updates.push(job.status), onClose);
    expect(instances).toHaveLength(1);

    instances[0].onclose?.();
    expect(onClose).not.toHaveBeenCalled();
    vi.advanceTimersByTime(650);
    expect(instances).toHaveLength(2);

    instances[1].onmessage?.({ data: JSON.stringify({ job_id: "job_ws_1", status: "completed" }) });
    expect(updates).toEqual(["completed"]);
    instances[1].onclose?.();
    vi.advanceTimersByTime(10000);
    expect(instances).toHaveLength(2);
    expect(onClose).toHaveBeenCalledTimes(1);
    handle.close();
  });

  it("renders rotated elliptical gradientTransform in LocalGradientOverlay", () => {
    const preview: EditPreview = {
      before: "",
      after: "",
      histogram: [],
      faces: 0,
      face_regions: [],
      bodies: 0,
      body_face_indices: [],
      source_size: [1000, 1000],
      clothing_coverage: null,
      clothing_mask: null,
    };
    const layer: LocalAdjustment = {
      id: "rad1",
      name: "径向提亮",
      visible: true,
      opacity: 1,
      mask_type: "radial_gradient",
      adjustments: { exposure: 0.4, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0 },
      strokes: [],
      radial_gradient: { center: [0.4, 0.5], radii: [0.3, 0.15], angle: 32, feather: 0.5 },
    };
    const markup = renderToStaticMarkup(
      <LocalGradientOverlay
        preview={preview}
        framing={{ rotation: 0, flip_horizontal: false, aspect_ratio: "original" }}
        layer={layer}
        showMask
        suspended={false}
        onUpdateLayer={vi.fn()}
      />,
    );
    expect(markup).toContain("translate(40 50) rotate(32) scale(30 15)");
  });

  it("exposes cancel/retry controls on DeliveryJobs, session WB sync on DeliveryPanel, and ICC/EXIF on ExportSettings", () => {
    const baseJob: BatchJobStatus = {
      job_id: "job_ctrl",
      kind: "batch",
      status: "running",
      preset: "commercial_portrait",
      compute_mode: "local",
      color_match: null,
      input_target: "D:/in",
      output_dir: "D:/out",
      total_images: 2,
      completed_images: 1,
      succeeded_images: 1,
      failed_images: 0,
      current_file: "D:/in/b.jpg",
      results: [],
      error: null,
      delivery_manifest_path: null,
      created_at: "2026-12-08T00:00:00Z",
      updated_at: "2026-12-08T00:00:01Z",
    };

    const runningMarkup = renderToStaticMarkup(
      <DeliveryJobs
        jobs={[baseJob]}
        activeJob={baseJob}
        onSelectJob={vi.fn()}
        onOpenInPhotoCraft={vi.fn()}
        onEdit={vi.fn()}
        onCancelJob={vi.fn()}
        onRetryJob={vi.fn()}
      />,
    );
    expect(runningMarkup).toContain("取消任务");
    expect(runningMarkup).not.toContain("重试失败项");

    const failedJob: BatchJobStatus = { ...baseJob, status: "partial_failed", failed_images: 1 };
    const failedMarkup = renderToStaticMarkup(
      <DeliveryJobs
        jobs={[failedJob]}
        activeJob={failedJob}
        onSelectJob={vi.fn()}
        onOpenInPhotoCraft={vi.fn()}
        onEdit={vi.fn()}
        onCancelJob={vi.fn()}
        onRetryJob={vi.fn()}
      />,
    );
    expect(failedMarkup).toContain("重试失败项");
    expect(failedMarkup).not.toContain("取消任务");

    const pendingManifest: BatchJobStatus = {
      ...baseJob, kind: "selection", status: "failed", delivery_manifest_path: "out/manifest.json",
      completed_images: baseJob.total_images, succeeded_images: baseJob.total_images,
    };
    const recovery = renderToStaticMarkup(
      <DeliveryJobs jobs={[pendingManifest]} activeJob={pendingManifest}
        onSelectJob={vi.fn()} onOpenInPhotoCraft={vi.fn()} onEdit={vi.fn()} onRetryJob={vi.fn()} />,
    );
    expect(recovery).toContain("恢复清单");
    expect(recovery).not.toContain("重试失败项");

    const exportMarkup = renderToStaticMarkup(
      <ExportSettings recipe={fromPreset(makePreset(false))} onChange={vi.fn()} />,
    );
    expect(exportMarkup).toContain("Display P3");
    expect(exportMarkup).toContain("Adobe RGB");
    expect(exportMarkup).toContain("保留 EXIF 元数据");

    const deliveryPanelMarkup = renderToStaticMarkup(
      <DeliveryPanel
        images={[]}
        culling={{}}
        histories={{}}
        fallbackRecipe={fromPreset(makePreset(false))}
        selectedPaths={new Set()}
        rule="keep"
        onRule={vi.fn()}
        isSubmitting={false}
        canExport
        sessionToneConsistency
        onSessionToneConsistency={vi.fn()}
        sessionExposureWbSync
        onSessionExposureWbSync={vi.fn()}
        job={null}
        verification={null}
        onExport={vi.fn()}
        onVerify={vi.fn()}
        onApplyReview={vi.fn()}
        onNotice={vi.fn()}
      />,
    );
    expect(deliveryPanelMarkup).toContain("同场次曝光与白平衡自动统一");
  });

  it("derives fallback state cleanly in ErrorBoundary and renders recovery view", () => {
    const derived = ErrorBoundary.getDerivedStateFromError(new Error("渲染异常测试"));
    expect(derived).toEqual({ hasError: true, message: "渲染异常测试" });

    const boundary = new ErrorBoundary({ title: "工作台异常边界", children: <div>正常界面</div> });
    boundary.state = derived;
    const fallbackMarkup = renderToStaticMarkup(boundary.render() as React.ReactElement);
    expect(fallbackMarkup).toContain("工作台异常边界");
    expect(fallbackMarkup).toContain("渲染异常测试");
    expect(fallbackMarkup).toContain("尝试恢复视图");
    expect(fallbackMarkup).toContain("重新载入工作台");
  });
});

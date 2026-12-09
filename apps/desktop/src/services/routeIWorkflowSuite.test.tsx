import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { BurstEyeMatrixView } from "../components/BurstEyeMatrixView";
import { DeliveryArtFrameCard } from "../components/DeliveryArtFrameCard";
import { TetherPanel } from "../components/TetherPanel";
import { ExportSettings } from "../components/workbench/ExportSettings";
import { buildBurstEyeMatrix } from "./culling";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { NeighborPrefetchScheduler, resolveAdjacentNeighborPaths } from "./previewPrefetch";
import { defaultArtFrameSettings, fromPreset, normalizeRecipe } from "./recipes";
import { renderSoftProofPixels } from "./softProof";
import type { BurstGroup, PhotoCullAnalysis, PreviewPrefetchResponse } from "../types/api";

describe("Route I1: Neighbor ±1 Preemptible Prefetch & Live Auto-Grade Tether", () => {
  it("resolves adjacent ±1 neighbor paths prioritizing idx+1 then idx-1", () => {
    const list = ["/a.jpg", "/b.jpg", "/c.jpg", "/d.jpg"];
    expect(resolveAdjacentNeighborPaths(list, "/b.jpg")).toEqual(["/c.jpg", "/a.jpg"]);
    expect(resolveAdjacentNeighborPaths(list, "/a.jpg")).toEqual(["/b.jpg"]);
    expect(resolveAdjacentNeighborPaths(list, "/d.jpg")).toEqual(["/c.jpg"]);
  });

  it("enforces strict concurrency=1 and aborts in-flight prefetch on foreground preemption", async () => {
    let inFlight = 0;
    let maxInFlight = 0;
    const abortedSignals: boolean[] = [];
    const startedPaths: string[] = [];

    const resolvers: Array<() => void> = [];
    const scheduler = new NeighborPrefetchScheduler(
      (path, signal) => new Promise<PreviewPrefetchResponse>((resolve, reject) => {
        startedPaths.push(path);
        inFlight += 1;
        maxInFlight = Math.max(maxInFlight, inFlight);
        signal.addEventListener("abort", () => {
          abortedSignals.push(true);
          inFlight -= 1;
          reject(new DOMException("Aborted", "AbortError"));
        });
        resolvers.push(() => {
          if (signal.aborted) return;
          inFlight -= 1;
          resolve({
            input_path: path,
            warmed: true,
            cached: false,
            cancelled: false,
            faces: 1,
            duration_ms: 12,
          });
        });
      }),
      { idleDelayMs: 0 },
    );

    const queued = scheduler.scheduleNeighbors(["/p0.jpg", "/p1.jpg", "/p2.jpg"], "/p1.jpg");
    expect(queued).toEqual(["/p2.jpg", "/p0.jpg"]);
    // Only the first neighbor (/p2.jpg) should start while the queue waits (concurrency === 1).
    expect(startedPaths).toEqual(["/p2.jpg"]);
    expect(maxInFlight).toBe(1);

    // Foreground interaction cancels immediately via AbortController before /p0.jpg ever launches.
    scheduler.cancelAll();
    expect(abortedSignals).toEqual([true]);
    expect(startedPaths).toEqual(["/p2.jpg"]);
    expect(scheduler.getStats().cancelled).toBe(1);

    // Re-scheduling finishes both neighbors strictly one at a time.
    scheduler.scheduleNeighbors(["/p0.jpg", "/p1.jpg", "/p2.jpg"], "/p1.jpg");
    expect(startedPaths).toEqual(["/p2.jpg", "/p2.jpg"]);
    resolvers[1]();
    await Promise.resolve();
    await Promise.resolve();
    expect(startedPaths).toEqual(["/p2.jpg", "/p2.jpg", "/p0.jpg"]);
    resolvers[2]();
    await Promise.resolve();
    await Promise.resolve();
    expect(maxInFlight).toBe(1);
    expect(scheduler.isWarmed("/p2.jpg")).toBe(true);
    expect(scheduler.isWarmed("/p0.jpg")).toBe(true);
  });

  it("renders Live Auto-Grade & Auto-Advance controls in TetherPanel", () => {
    const html = renderToStaticMarkup(
      <TetherPanel
        inputDir="D:\\CameraHot"
        outputDir="D:\\Exports"
        session={{
          session_id: "sess_01",
          status: "watching",
          watch_dir: "D:\\CameraHot",
          session_dir: "D:\\Exports\\captures",
          recursive: false,
          auto_grade: true,
          auto_advance: true,
          live_preset: "commercial_portrait",
          captured_count: 3,
          failed_count: 0,
          last_error: null,
          created_at: "2026-12-09T12:00:00Z",
        }}
        isStarting={false}
        presets={FALLBACK_PRESETS}
        currentPresetName="commercial_portrait"
        liveConfig={{ autoGrade: true, autoAdvance: false, gradeSource: "current_recipe" }}
        lastCapture={{
          capture_id: "cap_1",
          filename: "DSC0001.JPG",
          source_path: "D:\\CameraHot\\DSC0001.JPG",
          imported_path: "D:\\Exports\\captures\\cap_1_DSC0001.JPG",
          size_bytes: 4096,
          sha256: "a".repeat(64),
          is_raw: false,
          captured_at: "2026-12-09T12:01:00Z",
          auto_graded: true,
          grade_preset: "commercial_portrait",
          preview_warmed: true,
        }}
        onStart={vi.fn()}
        onStop={vi.fn()}
      />,
    );
    expect(html).toContain("联机即拍即修");
    expect(html).toContain("自动套配方即拍即修");
    expect(html).toContain("新片自动上屏 (Auto-Advance)");
    expect(html).toContain("DSC0001.JPG");
    expect(html).toContain("首帧已预热");
  });
});

describe("Route I2: Burst Multi-Person 100% Eye & Expression Matrix", () => {
  const images = [
    { filename: "IMG_01.jpg", path: "/burst/IMG_01.jpg", is_raw: false },
    { filename: "IMG_02.jpg", path: "/burst/IMG_02.jpg", is_raw: false },
  ];
  const groups: BurstGroup[] = [{
    group_id: "g_1",
    label: "连拍组 #1",
    photo_paths: ["/burst/IMG_01.jpg", "/burst/IMG_02.jpg"],
    best_path: "/burst/IMG_02.jpg",
    backup_paths: ["/burst/IMG_01.jpg"],
    reject_paths: [],
    reason: "第 2 帧双人全员睁眼合焦",
    avg_score: 84,
    is_burst: true,
  }];
  const aiByPath: Record<string, PhotoCullAnalysis> = {
    "/burst/IMG_01.jpg": {
      path: "/burst/IMG_01.jpg",
      filename: "IMG_01.jpg",
      is_raw: false,
      width: 2000,
      height: 1500,
      captured_at: null,
      overall_score: 62,
      eye_open_score: 48,
      focus_score: 80,
      expression_score: 70,
      exposure_composition_score: 82,
      face_count: 2,
      closed_eye_faces: [1],
      blurry_eye_faces: [],
      awkward_mouth_faces: [],
      has_closed_eye: true,
      has_blurry_eye: false,
      has_awkward_mouth: false,
      burst_group_id: "g_1",
      burst_rank: 2,
      burst_role: "backup",
      recommended_flag: "none",
      recommended_rating: 3,
      recommendation_reason: "人物 B 闭眼",
      tags: ["闭眼预警"],
      faces: [
        {
          face_index: 0,
          label: "人物 1",
          face_box: [0.15, 0.2, 0.22, 0.3],
          eye_crop_box: [0.17, 0.26, 0.16, 0.08],
          left_eye_box: [0.18, 0.27, 0.05, 0.04],
          right_eye_box: [0.27, 0.27, 0.05, 0.04],
          ear_left: 0.31,
          ear_right: 0.32,
          ear_effective: 0.31,
          eye_status: "open",
          pupil_contrast: 0.72,
          eye_sharpness: 86,
          focus_status: "sharp",
          smile_score: 0.78,
          mouth_open_ratio: 0.14,
          awkward_mouth: false,
          gaze_score: 0.9,
          overexposed_ratio: 0.01,
          underexposed_ratio: 0.02,
          edge_clipped: false,
          yaw_deg: 2,
          pitch_deg: 1,
          face_score: 88,
          issues: [],
        },
        {
          face_index: 1,
          label: "人物 2",
          face_box: [0.58, 0.22, 0.22, 0.3],
          eye_crop_box: [0.60, 0.28, 0.16, 0.08],
          left_eye_box: [0.61, 0.29, 0.05, 0.04],
          right_eye_box: [0.70, 0.29, 0.05, 0.04],
          ear_left: 0.11,
          ear_right: 0.12,
          ear_effective: 0.11,
          eye_status: "closed",
          pupil_contrast: 0.28,
          eye_sharpness: 74,
          focus_status: "sharp",
          smile_score: 0.65,
          mouth_open_ratio: 0.12,
          awkward_mouth: false,
          gaze_score: 0.6,
          overexposed_ratio: 0.01,
          underexposed_ratio: 0.02,
          edge_clipped: false,
          yaw_deg: 3,
          pitch_deg: 0,
          face_score: 48,
          issues: ["闭眼"],
        },
      ],
      cached: false,
      duration_ms: 40,
    },
    "/burst/IMG_02.jpg": {
      path: "/burst/IMG_02.jpg",
      filename: "IMG_02.jpg",
      is_raw: false,
      width: 2000,
      height: 1500,
      captured_at: null,
      overall_score: 91,
      eye_open_score: 94,
      focus_score: 92,
      expression_score: 88,
      exposure_composition_score: 86,
      face_count: 2,
      closed_eye_faces: [],
      blurry_eye_faces: [],
      awkward_mouth_faces: [],
      has_closed_eye: false,
      has_blurry_eye: false,
      has_awkward_mouth: false,
      burst_group_id: "g_1",
      burst_rank: 1,
      burst_role: "recommended_best",
      recommended_flag: "keep",
      recommended_rating: 5,
      recommendation_reason: "双人全员睁眼且眼部锐利",
      tags: ["全员睁眼"],
      faces: [
        {
          face_index: 0,
          label: "人物 1",
          face_box: [0.16, 0.2, 0.22, 0.3],
          eye_crop_box: [0.18, 0.26, 0.16, 0.08],
          left_eye_box: [0.19, 0.27, 0.05, 0.04],
          right_eye_box: [0.28, 0.27, 0.05, 0.04],
          ear_left: 0.33,
          ear_right: 0.34,
          ear_effective: 0.33,
          eye_status: "open",
          pupil_contrast: 0.82,
          eye_sharpness: 93,
          focus_status: "sharp",
          smile_score: 86,
          mouth_open_ratio: 0.16,
          awkward_mouth: false,
          gaze_score: 0.94,
          overexposed_ratio: 0.01,
          underexposed_ratio: 0.01,
          edge_clipped: false,
          yaw_deg: 1,
          pitch_deg: 0,
          face_score: 92,
          issues: [],
        },
        {
          face_index: 1,
          label: "人物 2",
          face_box: [0.59, 0.22, 0.22, 0.3],
          eye_crop_box: [0.61, 0.28, 0.16, 0.08],
          left_eye_box: [0.62, 0.29, 0.05, 0.04],
          right_eye_box: [0.71, 0.29, 0.05, 0.04],
          ear_left: 0.32,
          ear_right: 0.31,
          ear_effective: 0.31,
          eye_status: "open",
          pupil_contrast: 0.8,
          eye_sharpness: 91,
          focus_status: "sharp",
          smile_score: 0.89,
          mouth_open_ratio: 0.15,
          awkward_mouth: false,
          gaze_score: 0.93,
          overexposed_ratio: 0.01,
          underexposed_ratio: 0.01,
          edge_clipped: false,
          yaw_deg: 1,
          pitch_deg: 1,
          face_score: 91,
          issues: [],
        },
      ],
      cached: false,
      duration_ms: 42,
    },
  };

  it("aligns multiple subjects across burst columns and marks closed eyes & best frame", () => {
    const model = buildBurstEyeMatrix(images, "/burst/IMG_01.jpg", groups, aiByPath, {});
    expect(model.columns).toHaveLength(2);
    expect(model.rows).toHaveLength(2);
    expect(model.rows[0].personLabel).toBe("人物 A");
    expect(model.rows[1].personLabel).toBe("人物 B");
    expect(model.rows[1].closedCount).toBe(1);
    expect(model.columns[0].closedEyeCount).toBe(1);
    expect(model.columns[1].allClear).toBe(true);
    expect(model.rows[1].cells[1].isRowBest).toBe(true);
  });

  it("renders BurstEyeMatrixView with eye warnings, sharpness scores and one-click best controls", () => {
    const html = renderToStaticMarkup(
      <BurstEyeMatrixView
        visibleImages={images}
        currentPath="/burst/IMG_02.jpg"
        groups={groups}
        aiByPath={aiByPath}
        culling={{}}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onCull={vi.fn()}
        onSetManualBest={vi.fn()}
      />,
    );
    expect(html).toContain("连拍 100% 眼部/表情同屏矩阵");
    expect(html).toContain("人物 A");
    expect(html).toContain("人物 B");
    expect(html).toContain("闭眼预警");
    expect(html).toContain("合焦锐利");
    expect(html).toContain("表情 86%");
    expect(html).not.toContain("8600%");
    expect(html).toContain("设最佳");
    expect(html).toContain("P 留片");
    expect(html).toContain("X 淘汰");
  });
});

describe("Route I3: Soft Proofing, WebP+ICC Export & Master EXIF Art Frames", () => {
  it("flags vivid crimson pixels as out-of-gamut in sRGB soft proofing without touching neutral gray", () => {
    const src = new Uint8ClampedArray([
      128, 128, 128, 255, // neutral gray
      255, 0, 0, 255,     // vivid crimson red (out of sRGB gamut hull)
    ]);
    const out = new Uint8ClampedArray(src.length);
    const stats = renderSoftProofPixels(src, out, {
      mode: "srgb",
      gamutWarning: true,
    });
    expect(stats.totalPixels).toBe(2);
    expect(stats.outOfGamutPixels).toBe(1);
    expect(stats.outOfGamutPct).toBe(50);
    // Out-of-gamut pixel should be strongly blended toward fluorescent cyan (high green/blue).
    expect(out[5]).toBeGreaterThan(150);
    expect(out[6]).toBeGreaterThan(140);
    // Neutral gray stays balanced.
    expect(Math.abs(out[0] - out[1])).toBeLessThanOrEqual(2);
  });

  it("normalizes WebP lossless, art_frame and before/after recipe fields cleanly", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const normalized = normalizeRecipe({
      ...base,
      export_format: "webp",
      export_bit_depth: 16,
      webp_lossless: true,
      art_frame: {
        ...defaultArtFrameSettings(),
        enabled: true,
        style: "film_strip",
        signature: "陈浩工作室",
        border_scale: 2.5,
      },
      export_before_after: true,
      before_after_layout: "side_by_side",
    });
    expect(normalized.export_format).toBe("webp");
    expect(normalized.export_bit_depth).toBe(8);
    expect(normalized.webp_lossless).toBe(true);
    expect(normalized.art_frame?.style).toBe("film_strip");
    expect(normalized.art_frame?.border_scale).toBe(1.6);
    expect(normalized.export_before_after).toBe(true);
    expect(normalized.before_after_layout).toBe("side_by_side");
  });

  it("renders WebP options in ExportSettings and EXIF gallery frames in DeliveryArtFrameCard", () => {
    const recipe = normalizeRecipe({
      ...fromPreset(FALLBACK_PRESETS[0]),
      export_format: "webp",
      webp_lossless: true,
      art_frame: {
        ...defaultArtFrameSettings(),
        enabled: true,
        style: "gallery_white",
      },
      export_before_after: true,
    });
    const exportHtml = renderToStaticMarkup(
      <ExportSettings recipe={recipe} onChange={vi.fn()} />,
    );
    expect(exportHtml).toContain("WebP 8-bit（高画质 · 含 ICC）");
    expect(exportHtml).toContain("WebP 无损压缩");

    const frameHtml = renderToStaticMarkup(
      <DeliveryArtFrameCard
        recipe={recipe}
        onRecipe={vi.fn()}
        currentPhotoPath="D:\\Photos\\sample.jpg"
        outputDir="D:\\Exports"
      />,
    );
    expect(frameHtml).toContain("纯白艺廊留白");
    expect(frameHtml).toContain("暗黑极简影廊");
    expect(frameHtml).toContain("底部胶片参数条");
    expect(frameHtml).toContain("Before / After");
  });
});

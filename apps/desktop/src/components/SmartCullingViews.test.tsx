import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { BurstGroup, CullAnalyzeReport, FolderInspection, PhotoCullAnalysis } from "../types/api";
import { EyeLoupePanel, buildEyeCropKey } from "./EyeLoupePanel";
import { PhotoLibrary } from "./PhotoLibrary";

function sampleAnalysis(path: string, overrides: Partial<PhotoCullAnalysis> = {}): PhotoCullAnalysis {
  return {
    path,
    filename: path.split(/[\\/]/).pop() ?? path,
    is_raw: false,
    width: 4000,
    height: 3000,
    captured_at: "2026-12-07T10:00:00",
    overall_score: 91,
    eye_open_score: 95,
    focus_score: 90,
    expression_score: 84,
    exposure_composition_score: 93,
    face_count: 1,
    closed_eye_faces: [],
    blurry_eye_faces: [],
    awkward_mouth_faces: [],
    has_closed_eye: false,
    has_blurry_eye: false,
    has_awkward_mouth: false,
    burst_group_id: "burst_1",
    burst_rank: 1,
    burst_role: "recommended_best",
    recommended_flag: "keep",
    recommended_rating: 5,
    recommendation_reason: "组内 2 张中唯一全员睁眼且眼部合焦最锐",
    tags: ["全员睁眼", "眼部锐利"],
    faces: [
      {
        face_index: 0,
        label: "人物 1",
        face_box: [0.3, 0.2, 0.25, 0.35],
        eye_crop_box: [0.34, 0.28, 0.16, 0.06],
        left_eye_box: [0.43, 0.29, 0.05, 0.03],
        right_eye_box: [0.35, 0.29, 0.05, 0.03],
        ear_left: 0.34,
        ear_right: 0.35,
        ear_effective: 0.34,
        eye_status: "open",
        pupil_contrast: 0.92,
        eye_sharpness: 90.4,
        focus_status: "sharp",
        smile_score: 78,
        mouth_open_ratio: 0.02,
        awkward_mouth: false,
        gaze_score: 94,
        overexposed_ratio: 0,
        underexposed_ratio: 0,
        edge_clipped: false,
        yaw_deg: 2,
        pitch_deg: -1,
        face_score: 91,
        issues: [],
      },
    ],
    cached: false,
    duration_ms: 85,
    ...overrides,
  };
}

describe("Smart Culling library views and Eye Loupe panel", () => {
  const images: FolderInspection["images"] = [
    { filename: "shot_1.jpg", path: "D:\\Shoot\\shot_1.jpg", is_raw: false },
    { filename: "shot_2.jpg", path: "D:\\Shoot\\shot_2.jpg", is_raw: false },
  ];
  const a1 = sampleAnalysis(images[0].path);
  const a2 = sampleAnalysis(images[1].path, {
    overall_score: 45,
    eye_open_score: 12,
    has_closed_eye: true,
    closed_eye_faces: [0],
    burst_rank: 2,
    burst_role: "reject_candidate",
    recommended_flag: "reject",
    recommended_rating: 1,
    recommendation_reason: "检测到闭眼（人物1），建议弃片",
    tags: ["人物1闭眼"],
    faces: [
      {
        ...a1.faces[0],
        eye_status: "closed",
        ear_effective: 0.11,
        issues: ["闭眼"],
      },
    ],
  });
  const group: BurstGroup = {
    group_id: "burst_1",
    label: "连拍组 #1",
    photo_paths: [images[0].path, images[1].path],
    best_path: images[0].path,
    backup_paths: [],
    reject_paths: [images[1].path],
    reason: "组内 2 张中唯一全员睁眼且眼部合焦最锐",
    avg_score: 68,
    is_burst: true,
  };
  const report: CullAnalyzeReport = {
    target: "D:\\Shoot",
    photos: [a1, a2],
    groups: [group],
    summary: {
      total_photos: 2,
      burst_groups: 1,
      recommended_keep: 1,
      recommended_reject: 1,
      closed_eye_count: 1,
      blurry_count: 0,
      avg_score: 68,
    },
    duration_ms: 170,
  };

  it("renders burst groups, AI badges, strategy toolbar, and compare view", () => {
    const burstHtml = renderToStaticMarkup(
      <PhotoLibrary
        images={images}
        currentPath={images[0].path}
        selectedPaths={new Set([images[0].path])}
        culling={{ [images[0].path]: { rating: 5, flag: "keep", updated_at: "" } }}
        filter="all"
        viewMode="burst"
        cullReport={report}
        aiByPath={{ [images[0].path]: a1, [images[1].path]: a2 }}
        canUndoAi
        onFilter={vi.fn()}
        onCull={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        onRunAiCull={vi.fn()}
        onApplyAiStrategy={vi.fn()}
        onUndoAiApply={vi.fn()}
        onSendKeptToEdit={vi.fn()}
        onSetManualBest={vi.fn()}
        onDismissAi={vi.fn()}
        onRestoreAi={vi.fn()}
        onMergeSelectedToBurst={vi.fn()}
        onSplitFromBurst={vi.fn()}
      />,
    );
    expect(burstHtml).toContain("AI 智能选片");
    expect(burstHtml).toContain("连拍组 #1");
    expect(burstHtml).toContain("最佳");
    expect(burstHtml).toContain("闭眼");
    expect(burstHtml).toContain("一键采纳建议");
    expect(burstHtml).toContain("撤销 AI 标记");
    expect(burstHtml).toContain("将留片送入精修台");
    expect(burstHtml).toContain("红标");
    expect(burstHtml).toContain("紫标");
    expect(burstHtml).toContain("手工设为组内最佳");
    expect(burstHtml).toContain("拆分为独立组");

    const compareHtml = renderToStaticMarkup(
      <PhotoLibrary
        images={images}
        currentPath={images[0].path}
        selectedPaths={new Set([images[0].path])}
        culling={{}}
        filter="all"
        viewMode="compare"
        cullReport={report}
        aiByPath={{ [images[0].path]: a1, [images[1].path]: a2 }}
        onFilter={vi.fn()}
        onCull={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
      />,
    );
    expect(compareHtml).toContain("组内并排对比视图");
    expect(compareHtml).toContain("/api/culling/eye-crop");
    expect(compareHtml).toContain("组内冠军");
    expect(compareHtml).toContain("建议弃片");
  });

  it("renders Face & Eye 100% Loupe diagnostics panel with native eye-crop URL", () => {
    const loupeHtml = renderToStaticMarkup(
      <EyeLoupePanel
        photoPath={images[1].path}
        filename="shot_2.jpg"
        analysis={a2}
        group={group}
        onSetManualBest={vi.fn()}
        onDismissAi={vi.fn()}
        onSplitFromGroup={vi.fn()}
      />,
    );
    expect(loupeHtml).toContain("眼部 100% 检视与诊断");
    expect(loupeHtml).toContain("/api/culling/eye-crop");
    expect(loupeHtml).toContain("100% 原生眼部");
    expect(loupeHtml).toContain("0.11");
    expect(loupeHtml).toContain("90.4");
    expect(loupeHtml).toContain("人物 1");
    expect(loupeHtml).toContain("设为组内最佳");
    expect(loupeHtml).toContain("取消 AI 标签");
    expect(loupeHtml).toContain("拆分为独立组");
    expect(loupeHtml).toContain("btn-glass-accent");
    expect(loupeHtml).not.toContain("btn-platinum");
    expect(loupeHtml).toContain('class="eye-crop-img is-loading"');
    expect(loupeHtml).toContain('data-loaded="false"');
    expect(loupeHtml).toContain("载入 100% 眼部特写");
  });

  it("resets EyeLoupePanel crop key and blocks stale analysis when photoPath switches", () => {
    const key1 = buildEyeCropKey(images[0].path, a1.faces[0]);
    const key2 = buildEyeCropKey(images[1].path, a2.faces[0]);
    expect(key1).not.toBe(key2);

    const htmlShot1 = renderToStaticMarkup(
      <EyeLoupePanel photoPath={images[0].path} filename="shot_1.jpg" analysis={a1} group={group} />,
    );
    const htmlShot2 = renderToStaticMarkup(
      <EyeLoupePanel photoPath={images[1].path} filename="shot_2.jpg" analysis={a2} group={group} />,
    );
    expect(htmlShot1).toContain("shot_1.jpg");
    expect(htmlShot1).not.toContain("shot_2.jpg");
    expect(htmlShot2).toContain("shot_2.jpg");
    expect(htmlShot2).not.toContain("shot_1.jpg");
    expect(htmlShot2).toContain("is-loading");

    // When photoPath changes before async analysis matches, stale photo-1 eyes must not render
    const staleHtml = renderToStaticMarkup(
      <EyeLoupePanel photoPath={images[1].path} filename="shot_2.jpg" analysis={a1} group={group} />,
    );
    expect(staleHtml).toContain("尚未对当前照片执行 AI 智能选片");
    expect(staleHtml).not.toContain(encodeURIComponent(images[0].path));
  });
});

import { useState } from "react";
import {
  AlertTriangle,
  Check,
  Crown,
  Eye,
  EyeOff,
  Focus,
  ScanFace,
  Smile,
  Sparkles,
  Star,
  X,
} from "lucide-react";
import { getEyeCropUrl } from "../services/client";
import { buildBurstEyeMatrix, normalizeSmilePercent } from "../services/culling";
import type { CullingPatch, CullingState } from "../services/culling";
import type { SelectionModifiers } from "../services/photoSelection";
import type { BurstGroup, FolderInspection, PhotoCullAnalysis } from "../types/api";
import { PhotoThumbnail } from "./PhotoLibrary";

export interface BurstEyeMatrixViewProps {
  visibleImages: FolderInspection["images"];
  currentPath: string;
  groups: readonly BurstGroup[];
  aiByPath: Record<string, PhotoCullAnalysis>;
  culling: CullingState;
  manualBestPaths?: ReadonlySet<string>;
  selectedGroupId?: string | null;
  onSelectGroupId?: (groupId: string | null) => void;
  onSelect: (path: string, modifiers: SelectionModifiers) => void;
  onEdit: (path: string) => void;
  onCull: (path: string, patch: CullingPatch) => void;
  onSetManualBest?: (groupId: string, photoPath: string) => void;
  onRunAiCull?: () => void;
  aiAnalyzing?: boolean;
}

type CropInspectMode = "eyes" | "face";

export function BurstEyeMatrixView({
  visibleImages,
  currentPath,
  groups,
  aiByPath,
  culling,
  manualBestPaths,
  selectedGroupId = null,
  onSelectGroupId,
  onSelect,
  onEdit,
  onCull,
  onSetManualBest,
  onRunAiCull,
  aiAnalyzing = false,
}: BurstEyeMatrixViewProps) {
  const [cropMode, setCropMode] = useState<CropInspectMode>("eyes");

  const matrix = buildBurstEyeMatrix(
    visibleImages,
    currentPath,
    groups,
    aiByPath,
    culling,
    {
      groupId: selectedGroupId,
      maxColumns: 6,
      manualBestPaths,
    },
  );

  const multiGroups = matrix.availableGroups.filter((g) => g.photo_paths.length > 1);
  const activeGroup = matrix.activeGroup;
  const selectableGroups = multiGroups.length > 0
    ? (activeGroup && !multiGroups.some((g) => g.group_id === activeGroup.group_id)
      ? [activeGroup, ...multiGroups]
      : multiGroups)
    : matrix.availableGroups;
  const colStyle = {
    gridTemplateColumns: `128px repeat(${Math.max(1, matrix.columns.length)}, minmax(220px, 290px))`,
  };

  return (
    <section className="eye-matrix-board" aria-label="连拍多人 100% 眼部与表情同屏矩阵对比">
      <header className="eye-matrix-toolbar">
        <div className="eye-matrix-toolbar-left">
          <strong className="eye-matrix-title">
            <Eye size={14} aria-hidden="true" /> 连拍 100% 眼部/表情同屏矩阵
          </strong>
          {selectableGroups.length > 0 && (
            <select
              aria-label="切换连拍组"
              className="eye-matrix-group-select"
              value={activeGroup?.group_id ?? ""}
              onChange={(event) => onSelectGroupId?.(event.target.value || null)}
            >
              {selectableGroups.map((group) => (
                <option key={group.group_id} value={group.group_id}>
                  {group.label}（{group.photo_paths.length} 张{group.avg_score > 0 ? ` · 均分 ${group.avg_score}` : ""}）
                </option>
              ))}
            </select>
          )}
          <span className="eye-matrix-count-pill">
            {matrix.columns.length} 张候选 × {matrix.rows.length} 位人物
          </span>
        </div>

        <div className="eye-matrix-toolbar-right">
          <div className="eye-matrix-mode-switch" role="group" aria-label="特写裁切视角">
            <button
              type="button"
              className={cropMode === "eyes" ? "active" : ""}
              aria-pressed={cropMode === "eyes"}
              onClick={() => setCropMode("eyes")}
            >
              <Eye size={12} aria-hidden="true" /> 100% 眼部特写
            </button>
            <button
              type="button"
              className={cropMode === "face" ? "active" : ""}
              aria-pressed={cropMode === "face"}
              onClick={() => setCropMode("face")}
            >
              <ScanFace size={12} aria-hidden="true" /> 全脸表情特写
            </button>
          </div>
          <div className="eye-matrix-legend" aria-hidden="true">
            <span className="legend-dot is-ok">睁眼合焦</span>
            <span className="legend-dot is-warn">眯眼 / 偏软</span>
            <span className="legend-dot is-bad">闭眼 / 跑焦预警</span>
          </div>
        </div>
      </header>

      <div className="eye-matrix-scroll">
        <div className="eye-matrix-grid">
          {/* Header Row: Photo Columns */}
          <div className="eye-matrix-row eye-matrix-head-row" style={colStyle}>
            <div className="eye-matrix-corner">
              <span>人物 \ 候选帧</span>
              <small>点列头一键设最佳 / 留弃 / 评星</small>
            </div>
            {matrix.columns.map((col) => {
              const { image, analysis, culling: entry, isBest, isManualBest, allClear } = col;
              const isCurrent = image.path === currentPath;
              const groupIdForBest =
                activeGroup && activeGroup.group_id !== "ungrouped" && activeGroup.photo_paths.length > 1
                  ? activeGroup.group_id
                  : null;
              return (
                <article
                  key={image.path}
                  className={`eye-matrix-col-head ${isCurrent ? "is-current" : ""} ${isBest ? "is-best" : ""} flag-${entry.flag}`}
                >
                  <div className="eye-matrix-col-badges">
                    {isBest ? (
                      <span className="compare-rank is-best">
                        <Crown size={11} aria-hidden="true" /> {isManualBest ? "手工最佳" : "本组最佳"}
                      </span>
                    ) : allClear ? (
                      <span className="compare-rank is-clear">
                        <Check size={11} aria-hidden="true" /> 全员睁眼
                      </span>
                    ) : col.closedEyeCount > 0 ? (
                      <span className="compare-rank is-reject">
                        <EyeOff size={11} aria-hidden="true" /> {col.closedEyeCount} 人闭眼
                      </span>
                    ) : (
                      <span className="compare-rank">#{analysis?.burst_rank ?? "-"} 候选</span>
                    )}
                    {analysis && analysis.overall_score > 0 && (
                      <span className={`compare-score ${analysis.overall_score >= 76 ? "high" : analysis.overall_score >= 54 ? "mid" : "low"}`}>
                        {Math.round(analysis.overall_score)} 分
                      </span>
                    )}
                  </div>

                  <button
                    type="button"
                    className="eye-matrix-col-thumb"
                    onClick={(event) => onSelect(image.path, event)}
                    onDoubleClick={() => onEdit(image.path)}
                    title={`单击选中 ${image.filename} · 双击进入精修`}
                  >
                    <PhotoThumbnail path={image.path} edge={480} />
                    {entry.flag !== "none" && (
                      <span className={`flag-badge flag-${entry.flag}`}>
                        {entry.flag === "keep" ? <Check size={11} /> : <X size={11} />}
                      </span>
                    )}
                  </button>

                  <div className="eye-matrix-col-name" title={image.filename}>
                    {image.filename}
                  </div>

                  <div className="eye-matrix-col-stars" role="group" aria-label={`${image.filename} 星级`}>
                    {([1, 2, 3, 4, 5] as const).map((star) => (
                      <button
                        key={star}
                        type="button"
                        aria-label={`${image.filename} ${star} 星`}
                        aria-pressed={entry.rating === star}
                        onClick={() => onCull(image.path, { rating: entry.rating === star ? 0 : star })}
                      >
                        <Star size={11} fill={star <= entry.rating ? "currentColor" : "none"} />
                      </button>
                    ))}
                  </div>

                  <div className="eye-matrix-col-actions">
                    <button
                      type="button"
                      className={`btn btn-xs ${entry.flag === "keep" ? "btn-glass-accent" : "btn-glass"}`}
                      aria-label={`留片 ${image.filename}`}
                      onClick={() => onCull(image.path, { flag: entry.flag === "keep" ? "none" : "keep" })}
                    >
                      <Check size={11} aria-hidden="true" /> P 留片
                    </button>
                    <button
                      type="button"
                      className={`btn btn-xs ${entry.flag === "reject" ? "btn-danger-soft" : "btn-glass"}`}
                      aria-label={`淘汰 ${image.filename}`}
                      onClick={() => onCull(image.path, { flag: entry.flag === "reject" ? "none" : "reject" })}
                    >
                      <X size={11} aria-hidden="true" /> X 淘汰
                    </button>
                    {groupIdForBest && onSetManualBest && (
                      <button
                        type="button"
                        className={`btn btn-xs ${isBest ? "btn-accent" : "btn-secondary"}`}
                        disabled={isBest && isManualBest}
                        aria-label={`设为本组最佳 ${image.filename}`}
                        onClick={() => {
                          onSetManualBest(groupIdForBest, image.path);
                          onCull(image.path, { flag: "keep", rating: Math.max(entry.rating, 4) as 4 | 5 });
                        }}
                      >
                        <Crown size={11} aria-hidden="true" /> {isBest ? "已最佳" : "设最佳"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-xs btn-glass"
                      onClick={() => onEdit(image.path)}
                    >
                      精修
                    </button>
                  </div>
                </article>
              );
            })}
          </div>

          {/* Person Rows: Aligned 100% Eye & Expression Crops */}
          {matrix.rows.length > 0 ? (
            matrix.rows.map((row) => (
              <div key={row.slotIndex} className="eye-matrix-row" style={colStyle}>
                <div className="eye-matrix-person-label">
                  <strong>{row.personLabel}</strong>
                  <small>
                    {row.closedCount > 0 ? `${row.closedCount} 帧闭眼` : "全部睁眼"} · {row.sharpCount} 帧合焦
                  </small>
                </div>

                {row.cells.map((cell) => {
                  const face = cell.face;
                  if (!face) {
                    return (
                      <div key={cell.photoPath} className="eye-matrix-cell is-empty">
                        <span>该帧未检出此人物</span>
                      </div>
                    );
                  }
                  const cropBox = cropMode === "face" && face.face_box ? face.face_box : face.eye_crop_box;
                  const eyeText = face.eye_status === "closed"
                    ? "闭眼预警"
                    : face.eye_status === "squint"
                      ? "眯眼"
                      : "睁眼";
                  const focusText = face.focus_status === "sharp"
                    ? "合焦锐利"
                    : face.focus_status === "soft"
                      ? "略软"
                      : "跑焦";
                  const smilePct = normalizeSmilePercent(face.smile_score);
                  return (
                    <div
                      key={cell.photoPath}
                      className={`eye-matrix-cell status-${face.eye_status} focus-${face.focus_status} ${cell.isRowBest ? "is-row-best" : ""}`}
                    >
                      <button
                        type="button"
                        className="eye-matrix-crop-btn"
                        onClick={(event) => onSelect(cell.photoPath, event)}
                        onDoubleClick={() => onEdit(cell.photoPath)}
                        title="单击选中该帧 · 双击精修"
                      >
                        <img
                          src={getEyeCropUrl(cell.photoPath, cropBox, 360)}
                          alt={`${row.personLabel} ${cropMode === "eyes" ? "100% 眼部" : "全脸表情"}特写`}
                          loading="lazy"
                        />
                        {cell.isRowBest && (
                          <span className="eye-matrix-best-tag">此人最佳</span>
                        )}
                      </button>

                      <div className="eye-matrix-metrics">
                        <span className={`eye-pill status-${face.eye_status}`}>
                          {face.eye_status === "closed" ? <EyeOff size={10} /> : <Eye size={10} />}
                          {eyeText} {face.ear_effective.toFixed(2)}
                        </span>
                        <span className={`eye-pill focus-${face.focus_status}`}>
                          <Focus size={10} /> {focusText} {Math.round(face.eye_sharpness)}
                        </span>
                        {face.awkward_mouth ? (
                          <span className="eye-pill status-closed">
                            <AlertTriangle size={10} /> 张嘴 / 说话中
                          </span>
                        ) : (
                          <span className="eye-pill is-smile">
                            <Smile size={10} /> 表情 {smilePct}%
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            ))
          ) : (
            <div className="eye-matrix-empty">
              <Sparkles size={22} aria-hidden="true" />
              <p>当前候选照片尚未生成逐脸眼部与表情分析结果</p>
              {onRunAiCull && (
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={aiAnalyzing}
                  onClick={onRunAiCull}
                >
                  <Sparkles size={13} aria-hidden="true" />
                  {aiAnalyzing ? "正在识别逐脸眼部…" : "立即运行 AI 智能选片分析眼部"}
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

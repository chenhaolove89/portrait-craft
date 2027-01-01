import { tr, photoUnit } from "../i18n";
import { cullLabel } from "../services/cullPresentation";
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
    <section className="eye-matrix-board" aria-label={tr("burstEyeMatrixView.compareFacesEyesAndExpressionsAt")}>
      <header className="eye-matrix-toolbar">
        <div className="eye-matrix-toolbar-left">
          <strong className="eye-matrix-title">
            <Eye size={14} aria-hidden="true" /> {tr("burstEyeMatrixView.burstEyesAndExpressionsAt100")}
          </strong>
          {selectableGroups.length > 0 && (
            <select
              aria-label={tr("burstEyeMatrixView.switchBurst")}
              className="eye-matrix-group-select"
              value={activeGroup?.group_id ?? ""}
              onChange={(event) => onSelectGroupId?.(event.target.value || null)}
            >
              {selectableGroups.map((group) => (
                <option key={group.group_id} value={group.group_id}>
                  {cullLabel(group.label)}（{group.photo_paths.length} {photoUnit(group.photo_paths.length)}{group.avg_score > 0 ? " " + tr("burstEyeMatrixView.avg", { avg_score: group.avg_score }) : ""}）
                </option>
              ))}
            </select>
          )}
          <span className="eye-matrix-count-pill">
            {matrix.columns.length} {tr("burstEyeMatrixView.frames")} {matrix.rows.length} {tr("burstEyeMatrixView.people")}
          </span>
        </div>

        <div className="eye-matrix-toolbar-right">
          <div className="eye-matrix-mode-switch" role="group" aria-label={tr("burstEyeMatrixView.cropView")}>
            <button
              type="button"
              className={cropMode === "eyes" ? "active" : ""}
              aria-pressed={cropMode === "eyes"}
              onClick={() => setCropMode("eyes")}
            >
              <Eye size={12} aria-hidden="true" /> {tr("burstEyeMatrixView.eyesAt100")}
            </button>
            <button
              type="button"
              className={cropMode === "face" ? "active" : ""}
              aria-pressed={cropMode === "face"}
              onClick={() => setCropMode("face")}
            >
              <ScanFace size={12} aria-hidden="true" /> {tr("burstEyeMatrixView.fullFace")}
            </button>
          </div>
          <div className="eye-matrix-legend" aria-hidden="true">
            <span className="legend-dot is-ok">{tr("burstEyeMatrixView.openAndSharp")}</span>
            <span className="legend-dot is-warn">{tr("burstEyeMatrixView.squintSoft")}</span>
            <span className="legend-dot is-bad">{tr("burstEyeMatrixView.blinkOutOfFocus")}</span>
          </div>
        </div>
      </header>

      <div className="eye-matrix-scroll">
        <div className="eye-matrix-grid">
          {/* Header Row: Photo Columns */}
          <div className="eye-matrix-row eye-matrix-head-row" style={colStyle}>
            <div className="eye-matrix-corner">
              <span>{tr("burstEyeMatrixView.personFrame")}</span>
              <small>{tr("burstEyeMatrixView.useHeadersToChooseBestFlag")}</small>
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
                        <Crown size={11} aria-hidden="true" /> {isManualBest ? tr("burstEyeMatrixView.manualBest") : tr("burstEyeMatrixView.bestInBurst")}
                      </span>
                    ) : allClear ? (
                      <span className="compare-rank is-clear">
                        <Check size={11} aria-hidden="true" /> {tr("burstEyeMatrixView.allEyesOpen")}
                      </span>
                    ) : col.closedEyeCount > 0 ? (
                      <span className="compare-rank is-reject">
                        <EyeOff size={11} aria-hidden="true" /> {col.closedEyeCount} {tr("burstEyeMatrixView.blinking")}
                      </span>
                    ) : (
                      <span className="compare-rank">#{analysis?.burst_rank ?? "-"} {tr("burstEyeMatrixView.candidate")}</span>
                    )}
                    {analysis && analysis.overall_score > 0 && (
                      <span className={`compare-score ${analysis.overall_score >= 76 ? "high" : analysis.overall_score >= 54 ? "mid" : "low"}`}>
                        {Math.round(analysis.overall_score)} {tr("burstEyeMatrixView.pts")}
                      </span>
                    )}
                  </div>

                  <button
                    type="button"
                    className="eye-matrix-col-thumb"
                    onClick={(event) => onSelect(image.path, event)}
                    onDoubleClick={() => onEdit(image.path)}
                    title={tr("burstEyeMatrixView.clickToSelectDoubleClickTo", { filename: image.filename })}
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

                  <div className="eye-matrix-col-stars" role="group" aria-label={tr("burstEyeMatrixView.rate", { filename: image.filename })}>
                    {([1, 2, 3, 4, 5] as const).map((star) => (
                      <button
                        key={star}
                        type="button"
                        aria-label={tr("burstEyeMatrixView.stars", { filename: image.filename, star })}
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
                      aria-label={tr("burstEyeMatrixView.pick", { filename: image.filename })}
                      onClick={() => onCull(image.path, { flag: entry.flag === "keep" ? "none" : "keep" })}
                    >
                      <Check size={11} aria-hidden="true" /> {tr("burstEyeMatrixView.pPick")}
                    </button>
                    <button
                      type="button"
                      className={`btn btn-xs ${entry.flag === "reject" ? "btn-danger-soft" : "btn-glass"}`}
                      aria-label={tr("burstEyeMatrixView.reject", { filename: image.filename })}
                      onClick={() => onCull(image.path, { flag: entry.flag === "reject" ? "none" : "reject" })}
                    >
                      <X size={11} aria-hidden="true" /> {tr("burstEyeMatrixView.xReject")}
                    </button>
                    {groupIdForBest && onSetManualBest && (
                      <button
                        type="button"
                        className={`btn btn-xs ${isBest ? "btn-accent" : "btn-secondary"}`}
                        disabled={isBest && isManualBest}
                        aria-label={tr("burstEyeMatrixView.setAsBest", { filename: image.filename })}
                        onClick={() => {
                          onSetManualBest(groupIdForBest, image.path);
                          onCull(image.path, { flag: "keep", rating: Math.max(entry.rating, 4) as 4 | 5 });
                        }}
                      >
                        <Crown size={11} aria-hidden="true" /> {isBest ? tr("burstEyeMatrixView.best") : tr("burstEyeMatrixView.setBest")}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-xs btn-glass"
                      onClick={() => onEdit(image.path)}
                    >
                      {tr("burstEyeMatrixView.retouch")}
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
                  <strong>{cullLabel(row.personLabel)}</strong>
                  <small>
                    {row.closedCount > 0 ? tr("burstEyeMatrixView.blinks", { closedCount: row.closedCount }) : tr("burstEyeMatrixView.eyesOpenThroughout")} · {row.sharpCount} {tr("burstEyeMatrixView.inFocus")}
                  </small>
                </div>

                {row.cells.map((cell) => {
                  const face = cell.face;
                  if (!face) {
                    return (
                      <div key={cell.photoPath} className="eye-matrix-cell is-empty">
                        <span>{tr("burstEyeMatrixView.personNotDetectedInThisFrame")}</span>
                      </div>
                    );
                  }
                  const cropBox = cropMode === "face" && face.face_box ? face.face_box : face.eye_crop_box;
                  const eyeText = face.eye_status === "closed"
                    ? tr("burstEyeMatrixView.blinkWarning")
                    : face.eye_status === "squint"
                      ? tr("burstEyeMatrixView.squint")
                      : tr("burstEyeMatrixView.open");
                  const focusText = face.focus_status === "sharp"
                    ? tr("burstEyeMatrixView.sharp")
                    : face.focus_status === "soft"
                      ? tr("burstEyeMatrixView.soft")
                      : tr("burstEyeMatrixView.outOfFocus");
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
                        title={tr("burstEyeMatrixView.clickToSelectDoubleClickTo2")}
                      >
                        <img
                          src={getEyeCropUrl(cell.photoPath, cropBox, 360)}
                          alt={tr("burstEyeMatrixView.closeUp", { cullLabel: cullLabel(row.personLabel), value: cropMode === "eyes" ? tr("burstEyeMatrixView.eyesAt1002") : tr("burstEyeMatrixView.fullFace2") })}
                          loading="lazy"
                        />
                        {cell.isRowBest && (
                          <span className="eye-matrix-best-tag">{tr("burstEyeMatrixView.bestForThisPerson")}</span>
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
                            <AlertTriangle size={10} /> {tr("burstEyeMatrixView.mouthOpenTalking")}
                          </span>
                        ) : (
                          <span className="eye-pill is-smile">
                            <Smile size={10} /> {tr("burstEyeMatrixView.expression")} {smilePct}%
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
              <p>{tr("burstEyeMatrixView.noPerFaceAnalysisForThe")}</p>
              {onRunAiCull && (
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={aiAnalyzing}
                  onClick={onRunAiCull}
                >
                  <Sparkles size={13} aria-hidden="true" />
                  {aiAnalyzing ? tr("burstEyeMatrixView.detectingEyes") : tr("burstEyeMatrixView.analyzeEyesWithAiCulling")}
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

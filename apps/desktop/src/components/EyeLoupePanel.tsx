import { tr } from "../i18n";
import { hasIssue } from "../i18n/cullLegacy";
import { cullLabel, recommendation, describe, cullTags } from "../services/cullPresentation";
import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Crown,
  Eraser,
  Eye,
  Focus,
  RotateCcw,
  Scissors,
  Sparkles,
} from "lucide-react";
import { getEyeCropUrl } from "../services/client";
import type { BurstGroup, FaceCullMetrics, PhotoCullAnalysis } from "../types/api";

interface EyeLoupePanelProps {
  photoPath: string;
  filename?: string;
  analysis?: PhotoCullAnalysis;
  group?: BurstGroup;
  analyzing?: boolean;
  isManualBest?: boolean;
  isAiDismissed?: boolean;
  onRunAiCull?: () => void;
  onSetManualBest?: () => void;
  onDismissAi?: () => void;
  onRestoreAi?: () => void;
  onSplitFromGroup?: () => void;
}

export function buildEyeCropKey(photoPath: string, face: Pick<FaceCullMetrics, "face_index" | "eye_crop_box">): string {
  return `${photoPath}::${face.face_index}::${face.eye_crop_box.join(",")}`;
}

function isSamePhotoPath(a?: string | null, b?: string | null): boolean {
  if (!a || !b) return false;
  const normalize = (value: string) => value.trim().replace(/\\/g, "/").toLowerCase();
  return normalize(a) === normalize(b);
}

export function EyeCropPreview({
  photoPath,
  face,
}: {
  photoPath: string;
  face: FaceCullMetrics;
}) {
  const src = getEyeCropUrl(photoPath, face.eye_crop_box, 360);
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const loaded = loadedSrc === src;
  const failed = failedSrc === src;

  if (failed) {
    return (
      <div key={src} className="eye-loupe-crop-fallback">
        <Eye size={16} />
        <span>{tr("eyeLoupePanel.fullSizeEyeCropUnavailable")}</span>
      </div>
    );
  }
  return (
    <>
      {!loaded && (
        <div className="eye-crop-loading" role="status" aria-label={tr("eyeLoupePanel.loading100EyeCrop")}>
          <span className="eye-crop-shimmer" aria-hidden="true" />
          <span>{tr("eyeLoupePanel.loadingEyesAt100")}</span>
        </div>
      )}
      <img
        key={src}
        src={src}
        data-photo-path={photoPath}
        data-loaded={loaded ? "true" : "false"}
        className={`eye-crop-img ${loaded ? "is-loaded" : "is-loading"}`}
        alt={tr("eyeLoupePanel.eyesAt100", { cullLabel: cullLabel(face.label) })}
        loading="eager"
        decoding="async"
        onLoad={() => setLoadedSrc(src)}
        onError={() => setFailedSrc(src)}
      />
    </>
  );
}

function scoreTone(score: number): "high" | "mid" | "low" {
  if (score >= 76) return "high";
  if (score >= 54) return "mid";
  return "low";
}

function eyeStatusLabel(status: FaceCullMetrics["eye_status"]): string {
  if (status === "closed") return tr("eyeLoupePanel.eyesClosed");
  if (status === "squint") return tr("eyeLoupePanel.smilingSquint");
  return tr("burstEyeMatrixView.open");
}

function focusStatusLabel(status: FaceCullMetrics["focus_status"]): string {
  if (status === "blurry") return tr("eyeLoupePanel.outOfFocus");
  if (status === "soft") return tr("eyeLoupePanel.slightlySoft");
  return tr("eyeLoupePanel.sharpEyes");
}

export function EyeLoupePanel({
  photoPath,
  filename,
  analysis,
  group,
  analyzing = false,
  isManualBest = false,
  isAiDismissed = false,
  onRunAiCull,
  onSetManualBest,
  onDismissAi,
  onRestoreAi,
  onSplitFromGroup,
}: EyeLoupePanelProps) {
  if (!photoPath) return null;

  const isMultiPhotoBurst = Boolean(
    group && group.group_id !== "ungrouped" && group.photo_paths.length > 1,
  );
  const canSplit = Boolean(isMultiPhotoBurst && onSplitFromGroup);
  const canSetBest = Boolean(
    isMultiPhotoBurst && group!.best_path !== photoPath && onSetManualBest,
  );
  const showBestChip = Boolean(
    isManualBest || (isMultiPhotoBurst && group!.best_path === photoPath),
  );
  const matchedAnalysis = analysis && isSamePhotoPath(analysis.path, photoPath) ? analysis : undefined;

  if (!matchedAnalysis) {
    return (
      <section className="inspector-card eye-loupe-card" aria-label={tr("eyeLoupePanel.eyeInspectionAt100AndAi")}>
        <div className="eye-loupe-head">
          <h2 className="inspector-title">
            <Eye size={15} className="accent-icon" aria-hidden="true" />
            <span>{tr("eyeLoupePanel.inspectEyesAt100")}</span>
          </h2>
          {showBestChip && (
            <span className="loupe-role-chip role-recommended_best">
              {group?.is_burst ? `${cullLabel(group.label)} · ` : ""}
              {isManualBest ? tr("burstEyeMatrixView.manualBest") : tr("burstEyeMatrixView.bestInBurst")}
            </span>
          )}
        </div>
        <p className="eye-loupe-empty-note">
          {tr("eyeLoupePanel.runAiCullingToCheckEyes")}
        </p>
        <div className="loupe-manual-actions">
          {onRunAiCull && (
            <button
              type="button"
              className="btn btn-primary btn-xs eye-loupe-trigger"
              disabled={analyzing}
              onClick={onRunAiCull}
            >
              <Sparkles size={13} aria-hidden="true" />
              <span>{analyzing ? tr("eyeLoupePanel.analyzingLibrary") : tr("eyeLoupePanel.startAiCulling")}</span>
            </button>
          )}
          {canSetBest && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onSetManualBest}
              title={tr("eyeLoupePanel.chooseThisPhotoAsBestIn")}
            >
              <Crown size={12} aria-hidden="true" /> {tr("eyeLoupePanel.setAsBest")}
            </button>
          )}
          {canSplit && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onSplitFromGroup}
              title={tr("eyeLoupePanel.separatePhotoFromBurst")}
            >
              <Scissors size={12} aria-hidden="true" /> {tr("eyeLoupePanel.splitOff")}
            </button>
          )}
        </div>
      </section>
    );
  }

  const tone = scoreTone(matchedAnalysis.overall_score);
  const groupTotal = group?.photo_paths.length ?? 1;
  const roleLabel = isManualBest
    ? tr("burstEyeMatrixView.manualBest")
    : isAiDismissed
      ? tr("eyeLoupePanel.aiTagsDismissed")
      : matchedAnalysis.burst_role === "recommended_best"
        ? tr("eyeLoupePanel.bestInGroup")
        : matchedAnalysis.burst_role === "reject_candidate"
          ? tr("eyeLoupePanel.suggestedReject")
          : tr("eyeLoupePanel.alternate");

  return (
    <section className="inspector-card eye-loupe-card" aria-label={tr("eyeLoupePanel.eyeInspectionAt100AndAi")}>
      <div className="eye-loupe-head">
        <h2 className="inspector-title">
          <Eye size={15} className="accent-icon" aria-hidden="true" />
          <span>{tr("eyeLoupePanel.eyeDiagnosticsAt100")}</span>
        </h2>
        <span className={`loupe-role-chip role-${matchedAnalysis.burst_role}`}>
          {group?.is_burst ? `${cullLabel(group.label)} · #${matchedAnalysis.burst_rank}/${groupTotal}` : tr("eyeLoupePanel.single")} · {roleLabel}
        </span>
      </div>

      <div className="loupe-score-hero">
        <div className={`loupe-score-ring tone-${tone}`}>
          <strong>{Math.round(matchedAnalysis.overall_score)}</strong>
          <span>{tr("eyeLoupePanel.aiScore")}</span>
        </div>
        <div className="loupe-score-summary">
          <div className="loupe-filename" title={photoPath}>{filename || matchedAnalysis.filename}</div>
          <p className="loupe-reason">{recommendation(matchedAnalysis)}</p>
          {matchedAnalysis.tags.length > 0 && (
            <div className="loupe-tags">
              {cullTags(matchedAnalysis, true).map((tag) => (
                <span
                  key={tag.text}
                  className={`loupe-tag is-${tag.tone}`}
                >
                  {tag.text}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Human takeover override controls */}
      <div className="loupe-manual-actions" role="group" aria-label={tr("eyeLoupePanel.manualOverrides")}>
        {onSetManualBest && isMultiPhotoBurst && !isManualBest && matchedAnalysis.burst_role !== "recommended_best" && (
          <button
            type="button"
            className="btn btn-glass-accent btn-xs"
            onClick={onSetManualBest}
            title={tr("eyeLoupePanel.overrideAiRankingAndSetAs")}
          >
            <Crown size={12} aria-hidden="true" /> {tr("eyeLoupePanel.setAsBest")}
          </button>
        )}
        {!isAiDismissed && onDismissAi && (matchedAnalysis.tags.length > 0 || hasIssue(matchedAnalysis, "closed_eye") || hasIssue(matchedAnalysis, "blurry_eye") || matchedAnalysis.recommended_flag !== "none") && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={onDismissAi}
            title={tr("eyeLoupePanel.dismissAiPicksAndWarningsFor")}
          >
            <Eraser size={12} aria-hidden="true" /> {tr("eyeLoupePanel.dismissAiTags")}
          </button>
        )}
        {isAiDismissed && onRestoreAi && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={onRestoreAi}
            title={tr("eyeLoupePanel.restoreOriginalAiTags")}
          >
            <RotateCcw size={12} aria-hidden="true" /> {tr("eyeLoupePanel.restoreAiRating")}
          </button>
        )}
        {canSplit && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={onSplitFromGroup}
            title={tr("eyeLoupePanel.makeThisPhotoASingleShot")}
          >
            <Scissors size={12} aria-hidden="true" /> {tr("eyeLoupePanel.splitOff")}
          </button>
        )}
      </div>

      <div className="loupe-breakdown" aria-label={tr("eyeLoupePanel.scores")}>
        {[
          { label: tr("eyeLoupePanel.eyeOpenness"), val: matchedAnalysis.eye_open_score },
          { label: tr("eyeLoupePanel.eyeSharpness"), val: matchedAnalysis.focus_score },
          { label: tr("eyeLoupePanel.expression"), val: matchedAnalysis.expression_score },
          { label: tr("eyeLoupePanel.exposureAndComposition"), val: matchedAnalysis.exposure_composition_score },
        ].map((item) => (
          <div key={item.label} className="loupe-metric-row">
            <span>{item.label}</span>
            <div className="loupe-metric-bar">
              <div
                className={`loupe-metric-fill tone-${scoreTone(item.val)}`}
                style={{ width: `${Math.max(4, Math.min(100, item.val))}%` }}
              />
            </div>
            <strong>{Math.round(item.val)}</strong>
          </div>
        ))}
      </div>

      {matchedAnalysis.faces.length === 0 ? (
        <div className="eye-loupe-no-face">
          <Focus size={14} />
          <span>{tr("eyeLoupePanel.noClearFaceScoringTheCenter")}{Math.round(matchedAnalysis.focus_score)} {tr("eyeLoupePanel.pts")}</span>
        </div>
      ) : (
        <div className="eye-loupe-faces">
          {matchedAnalysis.faces.map((face) => (
            <article
              key={`${photoPath}::${face.face_index}`}
              className={`eye-face-card ${
                face.eye_status === "closed"
                  ? "is-closed"
                  : face.focus_status === "blurry"
                    ? "is-blurry"
                    : "is-ok"
              }`}
            >
              <header className="eye-face-header">
                <strong>{cullLabel(face.label)}</strong>
                <div className="eye-face-lights">
                  <span className={`status-light light-${face.eye_status}`}>
                    {face.eye_status === "closed" ? <AlertTriangle size={11} /> : <CheckCircle2 size={11} />}
                    {eyeStatusLabel(face.eye_status)}
                  </span>
                  <span className={`status-light light-${face.focus_status}`}>
                    {focusStatusLabel(face.focus_status)}
                  </span>
                </div>
              </header>

              <div className="eye-crop-frame">
                <EyeCropPreview
                  key={buildEyeCropKey(photoPath, face)}
                  photoPath={photoPath}
                  face={face}
                />
                <span className="eye-crop-badge">{tr("eyeLoupePanel.nativeEyesAt100")}</span>
              </div>

              <div className="eye-face-stats">
                <div>
                  <span>{tr("eyeLoupePanel.opennessEar")}</span>
                  <strong>{face.ear_effective.toFixed(2)}</strong>
                </div>
                <div>
                  <span>{tr("eyeLoupePanel.eyeSharpness")}</span>
                  <strong>{face.eye_sharpness.toFixed(1)}</strong>
                </div>
                <div>
                  <span>{tr("eyeLoupePanel.smileGaze")}</span>
                  <strong>{Math.round(face.smile_score)} / {Math.round(face.gaze_score)}</strong>
                </div>
              </div>

              {face.issues.length > 0 && (
                <div className="eye-face-issues">
                  {face.issues.map((issue, index) => (
                    <span key={issue}>{describe(issue, face.reason_codes?.[index])}</span>
                  ))}
                </div>
              )}
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

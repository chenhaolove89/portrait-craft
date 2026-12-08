import { useEffect, useState } from "react";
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

function EyeCropPreview({
  photoPath,
  face,
}: {
  photoPath: string;
  face: FaceCullMetrics;
}) {
  const [failed, setFailed] = useState(false);
  const src = getEyeCropUrl(photoPath, face.eye_crop_box, 360);
  useEffect(() => setFailed(false), [src]);

  if (failed) {
    return (
      <div className="eye-loupe-crop-fallback">
        <Eye size={16} />
        <span>眼部原像素裁图暂不可用</span>
      </div>
    );
  }
  return (
    <img
      src={src}
      alt={`${face.label} 眼部 100% 特写`}
      loading="eager"
      onError={() => setFailed(true)}
    />
  );
}

function scoreTone(score: number): "high" | "mid" | "low" {
  if (score >= 76) return "high";
  if (score >= 54) return "mid";
  return "low";
}

function eyeStatusLabel(status: FaceCullMetrics["eye_status"]): string {
  if (status === "closed") return "闭眼";
  if (status === "squint") return "微笑眯眼";
  return "睁眼";
}

function focusStatusLabel(status: FaceCullMetrics["focus_status"]): string {
  if (status === "blurry") return "跑焦失焦";
  if (status === "soft") return "轻微柔焦";
  return "眼部锐利";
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

  const canSplit = Boolean(group && group.photo_paths.length > 1 && onSplitFromGroup);

  if (!analysis) {
    return (
      <section className="inspector-card eye-loupe-card" aria-label="人物眼部 100% 检视与 AI 诊断">
        <div className="eye-loupe-head">
          <h2 className="inspector-title">
            <Eye size={15} className="accent-icon" aria-hidden="true" />
            <span>人物眼部 100% 检视</span>
          </h2>
        </div>
        <p className="eye-loupe-empty-note">
          尚未对当前照片执行 AI 智能选片。点击下方按钮自动评估睁眼度、眼部合焦锐度、表情与连拍组冠军；也可直接使用快捷键或色标手工选片。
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
              <span>{analyzing ? "正在分析图库…" : "开始 AI 智能选片"}</span>
            </button>
          )}
          {canSplit && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onSplitFromGroup}
              title="将当前照片从连拍组拆分为独立单拍"
            >
              <Scissors size={12} aria-hidden="true" /> 拆分为独立组
            </button>
          )}
        </div>
      </section>
    );
  }

  const tone = scoreTone(analysis.overall_score);
  const groupTotal = group?.photo_paths.length ?? 1;
  const roleLabel = isManualBest
    ? "手工最佳"
    : isAiDismissed
      ? "已取消 AI 标签"
      : analysis.burst_role === "recommended_best"
        ? "组内最佳"
        : analysis.burst_role === "reject_candidate"
          ? "建议弃片"
          : "优质备选";

  return (
    <section className="inspector-card eye-loupe-card" aria-label="人物眼部 100% 检视与 AI 诊断">
      <div className="eye-loupe-head">
        <h2 className="inspector-title">
          <Eye size={15} className="accent-icon" aria-hidden="true" />
          <span>眼部 100% 检视与诊断</span>
        </h2>
        <span className={`loupe-role-chip role-${analysis.burst_role}`}>
          {group?.is_burst ? `${group.label} · #${analysis.burst_rank}/${groupTotal}` : "单拍"} · {roleLabel}
        </span>
      </div>

      <div className="loupe-score-hero">
        <div className={`loupe-score-ring tone-${tone}`}>
          <strong>{Math.round(analysis.overall_score)}</strong>
          <span>AI 综合</span>
        </div>
        <div className="loupe-score-summary">
          <div className="loupe-filename" title={photoPath}>{filename || analysis.filename}</div>
          <p className="loupe-reason">{analysis.recommendation_reason}</p>
          {analysis.tags.length > 0 && (
            <div className="loupe-tags">
              {analysis.tags.map((tag) => (
                <span
                  key={tag}
                  className={`loupe-tag ${
                    tag.includes("闭眼") || tag.includes("跑焦") || tag.includes("过曝") || tag.includes("截断")
                      ? "is-warn"
                      : tag.includes("张嘴")
                        ? "is-info"
                        : "is-ok"
                  }`}
                >
                  {tag}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Human takeover override controls */}
      <div className="loupe-manual-actions" role="group" aria-label="人工接管与覆盖">
        {onSetManualBest && analysis.burst_role !== "recommended_best" && (
          <button
            type="button"
            className="btn btn-platinum btn-xs"
            onClick={onSetManualBest}
            title="忽略 AI 排序，强制将此照片设为组内最佳"
          >
            <Crown size={12} aria-hidden="true" /> 设为组内最佳
          </button>
        )}
        {!isAiDismissed && onDismissAi && (analysis.tags.length > 0 || analysis.has_closed_eye || analysis.has_blurry_eye || analysis.recommended_flag !== "none") && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={onDismissAi}
            title="取消当前照片的 AI 推荐及警告标签，改由人工判断"
          >
            <Eraser size={12} aria-hidden="true" /> 取消 AI 标签
          </button>
        )}
        {isAiDismissed && onRestoreAi && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={onRestoreAi}
            title="恢复 AI 原先分析的推荐标签"
          >
            <RotateCcw size={12} aria-hidden="true" /> 恢复 AI 判定
          </button>
        )}
        {canSplit && (
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={onSplitFromGroup}
            title="将此照片从连拍组拆分为独立单拍"
          >
            <Scissors size={12} aria-hidden="true" /> 拆分为独立组
          </button>
        )}
      </div>

      <div className="loupe-breakdown" aria-label="分项评分">
        {[
          { label: "睁眼度", val: analysis.eye_open_score },
          { label: "眼部锐度", val: analysis.focus_score },
          { label: "表情自然", val: analysis.expression_score },
          { label: "曝光构图", val: analysis.exposure_composition_score },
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

      {analysis.faces.length === 0 ? (
        <div className="eye-loupe-no-face">
          <Focus size={14} />
          <span>未检测到前景清晰人脸，已启用画面中心主体锐度评估（{Math.round(analysis.focus_score)} 分）。</span>
        </div>
      ) : (
        <div className="eye-loupe-faces">
          {analysis.faces.map((face) => (
            <article
              key={face.face_index}
              className={`eye-face-card ${
                face.eye_status === "closed"
                  ? "is-closed"
                  : face.focus_status === "blurry"
                    ? "is-blurry"
                    : "is-ok"
              }`}
            >
              <header className="eye-face-header">
                <strong>{face.label}</strong>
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
                <EyeCropPreview photoPath={photoPath} face={face} />
                <span className="eye-crop-badge">100% 原生眼部</span>
              </div>

              <div className="eye-face-stats">
                <div>
                  <span>睁眼度 (EAR)</span>
                  <strong>{face.ear_effective.toFixed(2)}</strong>
                </div>
                <div>
                  <span>眼部锐度</span>
                  <strong>{face.eye_sharpness.toFixed(1)}</strong>
                </div>
                <div>
                  <span>微笑 / 视线</span>
                  <strong>{Math.round(face.smile_score)} / {Math.round(face.gaze_score)}</strong>
                </div>
              </div>

              {face.issues.length > 0 && (
                <div className="eye-face-issues">
                  {face.issues.map((issue) => (
                    <span key={issue}>{issue}</span>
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

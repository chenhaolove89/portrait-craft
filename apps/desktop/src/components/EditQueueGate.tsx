import { ArrowLeft, CheckCircle2, Layers, SlidersHorizontal, Sparkles } from "lucide-react";

export interface EditQueueGateProps {
  totalCount: number;
  nonRejectedCount: number;
  rejectedCount: number;
  aiRecommendedCount: number;
  onGoLibrary: () => void;
  onSendAllToEdit: () => void;
  onSendAiKeptToEdit?: () => void;
}

export function EditQueueGate({
  totalCount,
  nonRejectedCount,
  rejectedCount,
  aiRecommendedCount,
  onGoLibrary,
  onSendAllToEdit,
  onSendAiKeptToEdit,
}: EditQueueGateProps) {
  return (
    <div className="edit-queue-gate" role="region" aria-label="精修池尚未精选照片">
      <div className="edit-queue-gate-card pc-glass-l2">
        <div className="edit-queue-steps" aria-hidden="true">
          <span className="eq-step is-done">
            <Layers size={13} />
            图库原片 {totalCount} 张
          </span>
          <span className="eq-step-arrow">→</span>
          <span className="eq-step is-current">
            <SlidersHorizontal size={13} />
            精修池 0 张
          </span>
          <span className="eq-step-arrow">→</span>
          <span className="eq-step">
            <CheckCircle2 size={13} />
            成片交付
          </span>
        </div>

        <h2>请先在图库精选照片再进入精修</h2>
        <p className="edit-queue-desc">
          当前图库共有 <strong>{totalCount}</strong> 张原片
          {rejectedCount > 0 ? `（已淘汰 ${rejectedCount} 张）` : ""}
          。在图库按 <kbd>P</kbd> 键、点卡片对勾或用 AI 选片标记「留片」后，精修台只会载入你精选的照片，避免混入连拍废片。
        </p>

        <div className="edit-queue-actions">
          <button type="button" className="btn btn-primary" onClick={onGoLibrary}>
            <ArrowLeft size={14} aria-hidden="true" />
            <span>返回图库选片</span>
          </button>

          {aiRecommendedCount > 0 && onSendAiKeptToEdit && (
            <button type="button" className="btn btn-glass-accent" onClick={onSendAiKeptToEdit}>
              <Sparkles size={14} aria-hidden="true" />
              <span>采纳 AI 推荐进入精修 ({aiRecommendedCount} 张)</span>
            </button>
          )}

          {nonRejectedCount > 0 && (
            <button type="button" className="btn btn-glass" onClick={onSendAllToEdit}>
              <span>跳过选片，全部送入精修 ({nonRejectedCount} 张)</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

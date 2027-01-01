import { tr, photoUnit } from "../i18n";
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
    <div className="edit-queue-gate" role="region" aria-label={tr("editQueueGate.noPicksToRetouchYet")}>
      <div className="edit-queue-gate-card pc-glass-l2">
        <div className="edit-queue-steps" aria-hidden="true">
          <span className="eq-step is-done">
            <Layers size={13} />
            {tr("deliveryPanel.originals")} {totalCount} {photoUnit(totalCount)}
          </span>
          <span className="eq-step-arrow">→</span>
          <span className="eq-step is-current">
            <SlidersHorizontal size={13} />
            {tr("editQueueGate.retouchQueue0")}
          </span>
          <span className="eq-step-arrow">→</span>
          <span className="eq-step">
            <CheckCircle2 size={13} />
            {tr("editQueueGate.deliverPhotos")}
          </span>
        </div>

        <h2>{tr("editQueueGate.pickPhotosInTheLibraryTo")}</h2>
        <p className="edit-queue-desc">
          {tr("editQueueGate.libraryContains")} <strong>{totalCount}</strong> {tr("editQueueGate.originals")}
          {rejectedCount > 0 ? tr("editQueueGate.rejected", { rejectedCount }) : ""}
          {tr("editQueueGate.press")} <kbd>P</kbd> {tr("editQueueGate.clickTheCheckmarkOrUseAi")}
        </p>

        <div className="edit-queue-actions">
          <button type="button" className="btn btn-primary" onClick={onGoLibrary}>
            <ArrowLeft size={14} aria-hidden="true" />
            <span>{tr("deliveryPanel.backToLibrary")}</span>
          </button>

          {aiRecommendedCount > 0 && onSendAiKeptToEdit && (
            <button type="button" className="btn btn-glass-accent" onClick={onSendAiKeptToEdit}>
              <Sparkles size={14} aria-hidden="true" />
              <span>{tr("editQueueGate.useAiPicks")}{aiRecommendedCount} {tr("deliveryPanel.photos")}</span>
            </button>
          )}

          {nonRejectedCount > 0 && (
            <button type="button" className="btn btn-glass" onClick={onSendAllToEdit}>
              <span>{tr("editQueueGate.skipCullingAndRetouchAll")}{nonRejectedCount} {tr("deliveryPanel.photos")}</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

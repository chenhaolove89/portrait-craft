import { tr, photoUnit } from "../i18n";
import { useMemo, useState } from "react";
import { ArrowLeft, CheckCircle2, Layers, PackageCheck, ShieldCheck, SlidersHorizontal, Sparkles } from "lucide-react";
import { buildDeliveryPlan } from "../services/delivery";
import type { DeliveryRule } from "../services/delivery";
import { isPhotoEdited, resolveWorkflowCounts } from "../services/workflowPipeline";
import type { ReviewApplyItem } from "../types/review";
import { PhotoThumbnail } from "./PhotoLibrary";
import { ReviewSharePanel } from "./ReviewSharePanel";
import "../styles/review-share.css";
import type { CullingState } from "../services/culling";
import type { ImageEditHistory } from "../services/workspace";
import type {
  BatchJobStatus,
  DeliveryItem,
  DeliveryVerification,
  FolderInspection,
  WorkbenchRecipe,
} from "../types/api";

export interface DeliveryPanelProps {
  images: FolderInspection["images"];
  culling: CullingState;
  histories: Record<string, ImageEditHistory>;
  fallbackRecipe: WorkbenchRecipe;
  selectedPaths: ReadonlySet<string>;
  rule: DeliveryRule;
  onRule: (rule: DeliveryRule) => void;
  isSubmitting: boolean;
  canExport: boolean;
  sessionToneConsistency?: boolean;
  onSessionToneConsistency?: (enabled: boolean) => void;
  sessionExposureWbSync?: boolean;
  onSessionExposureWbSync?: (enabled: boolean) => void;
  job: BatchJobStatus | null;
  verification: DeliveryVerification | null;
  onExport: (items: DeliveryItem[]) => void;
  onVerify: () => void;
  onApplyReview: (items: ReviewApplyItem[]) => void;
  onNotice: (message: string) => void;
  onEditPhoto?: (path: string) => void;
  onGoLibrary?: () => void;
  onGoEdit?: () => void;
  isTrialActive?: boolean;
  onDiscardTrial?: () => void;
}

const PREVIEW_LIMIT = 36;

export function DeliveryPanel({
  images, culling, histories, fallbackRecipe, selectedPaths, rule, onRule,
  isSubmitting, canExport, sessionToneConsistency = false, onSessionToneConsistency,
  sessionExposureWbSync = false, onSessionExposureWbSync,
  job, verification, onExport, onVerify, onApplyReview, onNotice,
  onEditPhoto, onGoLibrary, onGoEdit, isTrialActive = false, onDiscardTrial,
}: DeliveryPanelProps) {
  const [showAllQueue, setShowAllQueue] = useState(false);
  const plan = buildDeliveryPlan(images, culling, histories, fallbackRecipe, rule, selectedPaths);
  const counts = useMemo(
    () => resolveWorkflowCounts(images, culling, histories),
    [images, culling, histories],
  );
  const imageMetaByPath = useMemo(() => {
    const map = new Map<string, FolderInspection["images"][number]>();
    for (const img of images) map.set(img.path, img);
    return map;
  }, [images]);
  const selectedInFolderCount = useMemo(
    () => images.reduce((acc, img) => acc + (selectedPaths.has(img.path) ? 1 : 0), 0),
    [images, selectedPaths],
  );

  const deliveryJob = job?.kind === "selection" ? job : null;
  const editedCount = plan.items.filter((item) => isPhotoEdited(histories, item.input_path)).length;
  const displayedItems = showAllQueue ? plan.items : plan.items.slice(0, PREVIEW_LIMIT);

  return (
    <section className="inspector-card delivery-selection">
      {/* Three-Stage Funnel Progress Summary */}
      <div className="delivery-funnel-bar" role="status" aria-label={tr("deliveryPanel.workflowTotals")}>
        <div className="delivery-funnel-step">
          <Layers size={13} aria-hidden="true" />
          <span>{tr("deliveryPanel.originals")}</span>
          <strong className="tnum">{counts.total}</strong>
        </div>
        <span className="delivery-funnel-sep" aria-hidden="true">→</span>
        <div className="delivery-funnel-step">
          <SlidersHorizontal size={13} aria-hidden="true" />
          <span>{tr("deliveryPanel.retouchQueue")}</span>
          <strong className="tnum">{counts.kept}</strong>
          {counts.kept > 0 && (
            <small className="tnum">{tr("deliveryPanel.edited")} {counts.editedInPool}</small>
          )}
        </div>
        <span className="delivery-funnel-sep" aria-hidden="true">→</span>
        <div className="delivery-funnel-step is-highlight">
          <CheckCircle2 size={13} aria-hidden="true" />
          <span>{tr("deliveryPanel.toExport")}</span>
          <strong className="tnum">{plan.items.length}</strong>
        </div>
      </div>

      <h2 className="inspector-title">{tr("deliveryPanel.exportBySelection")}</h2>
      {isTrialActive && (
        <div className="delivery-trial-warn" role="alert">
          <span>{tr("deliveryPanel.thisPresetIsOnTrialExport")}</span>
          <div className="delivery-empty-actions">
            {onGoEdit && (
              <button type="button" className="btn btn-glass-accent btn-xs" onClick={onGoEdit}>
                {tr("deliveryPanel.returnToEditorToInstall")}
              </button>
            )}
            {onDiscardTrial && (
              <button type="button" className="btn btn-glass btn-xs" onClick={onDiscardTrial}>
                {tr("communityPlazaView.endTrial")}
              </button>
            )}
          </div>
        </div>
      )}
      <div className="delivery-controls">
        <label>
          <span>{tr("deliveryPanel.exportScope")}</span>
          <select aria-label={tr("deliveryPanel.exportScope")} value={rule} onChange={(event) => onRule(event.target.value as DeliveryRule)}>
            <option value="keep">{tr("deliveryPanel.picksRetouchQueue")}{counts.kept} {tr("deliveryPanel.photos")}</option>
            <option value="edited">{tr("deliveryPanel.editedOnly")}{counts.editedTotal} {tr("deliveryPanel.photos")}</option>
            <option value="selected">{tr("deliveryPanel.selected")}{selectedInFolderCount} {tr("deliveryPanel.photos")}</option>
            <option value="fourPlus">{tr("deliveryPanel.4StarsOrMore")}</option>
            <option value="five">{tr("deliveryPanel.5Stars")}</option>
            <option value="all">{tr("deliveryPanel.allExceptRejects")} {counts.nonRejected} {tr("deliveryPanel.photos2")}</option>
          </select>
        </label>
        <button
          type="button"
          className="btn btn-primary"
          disabled={!canExport || isSubmitting || plan.items.length === 0}
          onClick={() => onExport(plan.items)}
        >
          <PackageCheck size={14} /> {tr("deliveryPanel.export")} {plan.items.length} {photoUnit(plan.items.length)}
        </button>
      </div>

      <p className="delivery-note">
        {plan.items.length > 0
          ? tr("deliveryPanel.useIndividualEditsUseCurrentSettings", { savedRecipes: plan.savedRecipes, defaultRecipes: plan.defaultRecipes })
          : tr("deliveryPanel.noPhotosInThisRangePick")}
      </p>

      {/* Visual Delivery Queue Confirmation Strip */}
      {plan.items.length > 0 ? (
        <div className="delivery-queue-wrap" aria-label={tr("deliveryPanel.reviewDeliveryQueue")}>
          <div className="delivery-queue-head">
            <span>{tr("deliveryPanel.deliveryListClickToRetouch")}</span>
            <span className="tnum">
              {tr("deliveryPanel.retouched")} {editedCount} / {plan.items.length}
            </span>
          </div>
          <div className="delivery-queue-grid">
            {displayedItems.map((item) => {
              const meta = imageMetaByPath.get(item.input_path);
              const name = meta?.filename || item.input_path.split(/[\\/]/).pop() || item.input_path;
              const edited = isPhotoEdited(histories, item.input_path);
              return (
                <button
                  key={item.input_path}
                  type="button"
                  className={`delivery-queue-card ${edited ? "is-edited" : "is-pending"}`}
                  title={tr("deliveryPanel.clickToRetouch", { name, value: edited ? tr("deliveryPanel.individuallyRetouched") : tr("deliveryPanel.uneditedWillUseDefaults") })}
                  onClick={() => onEditPhoto?.(item.input_path)}
                >
                  <div className="delivery-queue-thumb">
                    <PhotoThumbnail path={item.input_path} edge={180} />
                    <span className={`delivery-queue-badge ${edited ? "is-edited" : "is-default"}`}>
                      {edited ? <><Sparkles size={9} aria-hidden="true" /> {tr("deliveryPanel.edited")}</> : tr("appSettingsDialog.default")}
                    </span>
                  </div>
                  <span className="delivery-queue-name">{name}</span>
                </button>
              );
            })}
          </div>
          {plan.items.length > PREVIEW_LIMIT && (
            <button
              type="button"
              className="btn btn-glass btn-xs delivery-queue-more"
              onClick={() => setShowAllQueue((open) => !open)}
            >
              {showAllQueue ? tr("deliveryPanel.collapseList") : tr("deliveryPanel.showAllPhotos", { count: plan.items.length })}
            </button>
          )}
        </div>
      ) : (
        (onGoLibrary || onGoEdit) && (
          <div className="delivery-empty-guide">
            <p>{tr("deliveryPanel.pickAndEditPhotosInThe")}</p>
            <div className="delivery-empty-actions">
              {onGoLibrary && (
                <button type="button" className="btn btn-glass-accent btn-xs" onClick={onGoLibrary}>
                  <ArrowLeft size={13} aria-hidden="true" /> {tr("deliveryPanel.backToLibrary")}
                </button>
              )}
              {onGoEdit && counts.kept > 0 && (
                <button type="button" className="btn btn-glass btn-xs" onClick={onGoEdit}>
                  <SlidersHorizontal size={13} aria-hidden="true" /> {tr("deliveryPanel.openRetouchQueue")}{counts.kept})
                </button>
              )}
            </div>
          </div>
        )
      )}

      {onSessionToneConsistency && (
        <label className="geometry-toggle atelier-switch-row delivery-consistency-toggle">
          <span>{tr("deliveryPanel.matchEachPersonSSkinTone")}</span>
          <input
            type="checkbox"
            checked={sessionToneConsistency}
            onChange={(event) => onSessionToneConsistency(event.target.checked)}
          />
        </label>
      )}
      {onSessionExposureWbSync && (
        <label className="geometry-toggle atelier-switch-row delivery-consistency-toggle">
          <span>{tr("deliveryPanel.matchExposureAndWhiteBalanceAcross")}</span>
          <input
            type="checkbox"
            checked={sessionExposureWbSync}
            onChange={(event) => onSessionExposureWbSync(event.target.checked)}
          />
        </label>
      )}
      {deliveryJob && (
        <div className="delivery-status">
          <button type="button" className="btn btn-secondary" disabled={!deliveryJob.delivery_manifest_path}
            onClick={onVerify}><ShieldCheck size={13} /> {tr("deliveryPanel.verifyDeliveryFiles")}</button>
          {deliveryJob.delivery_manifest_path && <span className="delivery-manifest mono" title={deliveryJob.delivery_manifest_path}>{deliveryJob.delivery_manifest_path}</span>}
        </div>
      )}
      {verification && deliveryJob?.job_id === verification.job_id && (
        <div className={`delivery-verification ${verification.valid ? "valid" : "invalid"}`} role="status">
          {verification.valid ? tr("deliveryPanel.filesPassedSha256Verification", { checked_files: verification.checked_files }) :
            tr("deliveryPanel.verificationFailed", { value: verification.issues.join(" ") })}
        </div>
      )}
      <ReviewSharePanel items={plan.items} onApply={onApplyReview} onNotice={onNotice} />
    </section>
  );
}

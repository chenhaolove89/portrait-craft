import { useState } from "react";
import { PackageCheck, ShieldCheck } from "lucide-react";
import { buildDeliveryPlan } from "../services/delivery";
import type { DeliveryRule } from "../services/delivery";
import type { ReviewApplyItem } from "../types/review";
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
  isSubmitting: boolean;
  job: BatchJobStatus | null;
  verification: DeliveryVerification | null;
  onExport: (items: DeliveryItem[]) => void;
  onVerify: () => void;
  onApplyReview: (items: ReviewApplyItem[]) => void;
  onNotice: (message: string) => void;
}

export function DeliveryPanel({
  images, culling, histories, fallbackRecipe, isSubmitting, job, verification, onExport, onVerify, onApplyReview, onNotice,
}: DeliveryPanelProps) {
  const [rule, setRule] = useState<DeliveryRule>("keep");
  const plan = buildDeliveryPlan(images, culling, histories, fallbackRecipe, rule);
  const deliveryJob = job?.kind === "selection" ? job : null;
  return (
    <details className="delivery-panel">
      <summary><PackageCheck size={14} /> Client selection delivery <span>{plan.items.length} selected</span></summary>
      <div className="delivery-controls">
        <label>
          <span>Export set (rejected photos excluded)</span>
          <select aria-label="Delivery selection" value={rule} onChange={(event) => setRule(event.target.value as DeliveryRule)}>
            <option value="keep">Kept photos</option>
            <option value="fourPlus">4 stars & up</option>
            <option value="five">5 stars</option>
            <option value="all">All except rejected</option>
          </select>
        </label>
        <button type="button" className="btn btn-accent" disabled={isSubmitting || plan.items.length === 0 || plan.items.length > 500}
          onClick={() => onExport(plan.items)}>
          <PackageCheck size={14} /> Export {plan.items.length} {plan.items.length === 1 ? "photo" : "photos"}
        </button>
      </div>
      <p className="delivery-note">
        {plan.savedRecipes} saved {plan.savedRecipes === 1 ? "edit" : "edits"}; {plan.defaultRecipes} use current defaults.
        Brush masks are included only for photos with their own saved edits.
      </p>
      {plan.items.length > 500 && <p className="delivery-error">Deliver at most 500 photos per job; narrow the selection.</p>}
      {deliveryJob && (
        <div className="delivery-status">
          <span><strong>{deliveryJob.status}</strong> · {deliveryJob.completed_images}/{deliveryJob.total_images} exported</span>
          <button type="button" className="btn btn-secondary" disabled={!deliveryJob.delivery_manifest_path}
            onClick={onVerify}><ShieldCheck size={13} /> Verify delivered files</button>
          {deliveryJob.delivery_manifest_path && <span className="delivery-manifest mono" title={deliveryJob.delivery_manifest_path}>{deliveryJob.delivery_manifest_path}</span>}
        </div>
      )}
      {verification && deliveryJob?.job_id === verification.job_id && (
        <div className={`delivery-verification ${verification.valid ? "valid" : "invalid"}`} role="status">
          {verification.valid ? `Verified: ${verification.checked_files} delivered files match their SHA-256 checksums.` :
            `Verification failed: ${verification.issues.join(" ")}`}
        </div>
      )}
      <ReviewSharePanel items={plan.items} onApply={onApplyReview} onNotice={onNotice} />
    </details>
  );
}

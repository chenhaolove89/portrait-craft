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
}

export function DeliveryPanel({
  images, culling, histories, fallbackRecipe, selectedPaths, rule, onRule,
  isSubmitting, canExport, sessionToneConsistency = false, onSessionToneConsistency,
  sessionExposureWbSync = false, onSessionExposureWbSync,
  job, verification, onExport, onVerify, onApplyReview, onNotice,
}: DeliveryPanelProps) {
  const plan = buildDeliveryPlan(images, culling, histories, fallbackRecipe, rule, selectedPaths);
  const deliveryJob = job?.kind === "selection" ? job : null;
  return (
    <section className="inspector-card delivery-selection">
      <h2 className="inspector-title">按选片导出</h2>
      <div className="delivery-controls">
        <label>
          <span>导出范围</span>
          <select aria-label="导出范围" value={rule} onChange={(event) => onRule(event.target.value as DeliveryRule)}>
            <option value="selected">当前选中 ({selectedPaths.size} 张)</option>
            <option value="keep">已保留</option>
            <option value="fourPlus">四星及以上</option>
            <option value="five">五星</option>
            <option value="all">全部（排除淘汰）</option>
          </select>
        </label>
        <button type="button" className="btn btn-accent" disabled={!canExport || isSubmitting || plan.items.length === 0 || plan.items.length > 500}
          onClick={() => onExport(plan.items)}>
          <PackageCheck size={14} /> 导出 {plan.items.length} 张
        </button>
      </div>
      <p className="delivery-note">
        {plan.savedRecipes} 张沿用各自的修图记录，{plan.defaultRecipes} 张采用当前统一参数。
      </p>
      {onSessionToneConsistency && (
        <label className="geometry-toggle delivery-consistency-toggle">
          <input
            type="checkbox"
            checked={sessionToneConsistency}
            onChange={(event) => onSessionToneConsistency(event.target.checked)}
          />
          同场次人物肤色一致（跨图自动聚类对齐 L* / ITA°）
        </label>
      )}
      {onSessionExposureWbSync && (
        <label className="geometry-toggle delivery-consistency-toggle">
          <input
            type="checkbox"
            checked={sessionExposureWbSync}
            onChange={(event) => onSessionExposureWbSync(event.target.checked)}
          />
          同场次曝光与白平衡自动统一（跨图拉齐明暗与色温）
        </label>
      )}
      {plan.items.length > 500 && <p className="delivery-error">单次最多导出 500 张，请缩小范围。</p>}
      {deliveryJob && (
        <div className="delivery-status">
          <button type="button" className="btn btn-secondary" disabled={!deliveryJob.delivery_manifest_path}
            onClick={onVerify}><ShieldCheck size={13} /> 校验交付文件</button>
          {deliveryJob.delivery_manifest_path && <span className="delivery-manifest mono" title={deliveryJob.delivery_manifest_path}>{deliveryJob.delivery_manifest_path}</span>}
        </div>
      )}
      {verification && deliveryJob?.job_id === verification.job_id && (
        <div className={`delivery-verification ${verification.valid ? "valid" : "invalid"}`} role="status">
          {verification.valid ? `已通过 ${verification.checked_files} 个文件的 SHA-256 校验。` :
            `校验失败。${verification.issues.join(" ")}`}
        </div>
      )}
      <ReviewSharePanel items={plan.items} onApply={onApplyReview} onNotice={onNotice} />
    </section>
  );
}

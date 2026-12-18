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
      <div className="delivery-funnel-bar" role="status" aria-label="工作流阶段统计">
        <div className="delivery-funnel-step">
          <Layers size={13} aria-hidden="true" />
          <span>图库原片</span>
          <strong className="tnum">{counts.total}</strong>
        </div>
        <span className="delivery-funnel-sep" aria-hidden="true">→</span>
        <div className="delivery-funnel-step">
          <SlidersHorizontal size={13} aria-hidden="true" />
          <span>精修池</span>
          <strong className="tnum">{counts.kept}</strong>
          {counts.kept > 0 && (
            <small className="tnum">已修 {counts.editedInPool}</small>
          )}
        </div>
        <span className="delivery-funnel-sep" aria-hidden="true">→</span>
        <div className="delivery-funnel-step is-highlight">
          <CheckCircle2 size={13} aria-hidden="true" />
          <span>待导出</span>
          <strong className="tnum">{plan.items.length}</strong>
        </div>
      </div>

      <h2 className="inspector-title">按选片导出</h2>
      {isTrialActive && (
        <div className="delivery-trial-warn" role="alert">
          <span>当前照片正处于「社区预设试看」状态（尚未安装应用），按选片导出将使用试看前的已保存参数。</span>
          <div className="delivery-empty-actions">
            {onGoEdit && (
              <button type="button" className="btn btn-glass-accent btn-xs" onClick={onGoEdit}>
                返回精修台确认安装
              </button>
            )}
            {onDiscardTrial && (
              <button type="button" className="btn btn-glass btn-xs" onClick={onDiscardTrial}>
                退出试看
              </button>
            )}
          </div>
        </div>
      )}
      <div className="delivery-controls">
        <label>
          <span>导出范围</span>
          <select aria-label="导出范围" value={rule} onChange={(event) => onRule(event.target.value as DeliveryRule)}>
            <option value="keep">已保留 · 精修池 ({counts.kept} 张)</option>
            <option value="edited">仅已精修成片 ({counts.editedTotal} 张)</option>
            <option value="selected">当前选中 ({selectedInFolderCount} 张)</option>
            <option value="fourPlus">四星及以上</option>
            <option value="five">五星</option>
            <option value="all">全部（排除淘汰 {counts.nonRejected} 张）</option>
          </select>
        </label>
        <button
          type="button"
          className="btn btn-primary"
          disabled={!canExport || isSubmitting || plan.items.length === 0}
          onClick={() => onExport(plan.items)}
        >
          <PackageCheck size={14} /> 导出 {plan.items.length} 张
        </button>
      </div>

      <p className="delivery-note">
        {plan.items.length > 0
          ? `${plan.savedRecipes} 张沿用各自的修图记录，${plan.defaultRecipes} 张采用当前统一参数。`
          : "当前导出范围内暂无照片，请先在图库标记留片或在上方切换导出范围。"}
      </p>

      {/* Visual Delivery Queue Confirmation Strip */}
      {plan.items.length > 0 ? (
        <div className="delivery-queue-wrap" aria-label="待交付成片确认队列">
          <div className="delivery-queue-head">
            <span>待交付清单（点击缩略图可直达精修微调）</span>
            <span className="tnum">
              已精修 {editedCount} / {plan.items.length}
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
                  title={`${name} · ${edited ? "已完成独立精修" : "尚未精修（导出将套用默认参数）"} · 点击前往精修`}
                  onClick={() => onEditPhoto?.(item.input_path)}
                >
                  <div className="delivery-queue-thumb">
                    <PhotoThumbnail path={item.input_path} edge={180} />
                    <span className={`delivery-queue-badge ${edited ? "is-edited" : "is-default"}`}>
                      {edited ? <><Sparkles size={9} aria-hidden="true" /> 已修</> : "默认"}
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
              {showAllQueue ? "收起清单" : `展开全部 ${plan.items.length} 张待导出照片`}
            </button>
          )}
        </div>
      ) : (
        (onGoLibrary || onGoEdit) && (
          <div className="delivery-empty-guide">
            <p>先在图库精选留片并精修，成片会自动汇集到这里等待一键交付。</p>
            <div className="delivery-empty-actions">
              {onGoLibrary && (
                <button type="button" className="btn btn-glass-accent btn-xs" onClick={onGoLibrary}>
                  <ArrowLeft size={13} aria-hidden="true" /> 返回图库选片
                </button>
              )}
              {onGoEdit && counts.kept > 0 && (
                <button type="button" className="btn btn-glass btn-xs" onClick={onGoEdit}>
                  <SlidersHorizontal size={13} aria-hidden="true" /> 前往精修池 ({counts.kept})
                </button>
              )}
            </div>
          </div>
        )
      )}

      {onSessionToneConsistency && (
        <label className="geometry-toggle atelier-switch-row delivery-consistency-toggle">
          <span>同场次人物肤色统一（跨照片自动对齐同一人物肤色）</span>
          <input
            type="checkbox"
            checked={sessionToneConsistency}
            onChange={(event) => onSessionToneConsistency(event.target.checked)}
          />
        </label>
      )}
      {onSessionExposureWbSync && (
        <label className="geometry-toggle atelier-switch-row delivery-consistency-toggle">
          <span>同场次曝光与白平衡自动统一（跨图拉齐明暗与色温）</span>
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

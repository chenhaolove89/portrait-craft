import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import {
  AlertTriangle,
  Award,
  Check,
  ChevronDown,
  ChevronRight,
  Columns2,
  Crown,
  Eraser,
  Eye,
  Focus,
  Grid2x2,
  Image as ImageIcon,
  Layers,
  LayoutGrid,
  Merge,
  MessageSquare,
  RotateCcw,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Star,
  Undo2,
  X,
} from "lucide-react";
import { getEyeCropUrl, getPreviewUrl } from "../services/client";
import {
  CULL_COLOR_LABELS,
  filterLibrary,
  getCulling,
  resolveBurstCompareCandidates,
  resolveBurstCompareSelection,
} from "../services/culling";
import type {
  CullColorLabel,
  CullFilter,
  CullingPatch,
  CullingState,
  LibraryViewMode,
} from "../services/culling";
import type { SelectionModifiers } from "../services/photoSelection";
import type {
  BurstGroup,
  CullAnalyzeReport,
  CullStrategy,
  FolderInspection,
  PhotoCullAnalysis,
} from "../types/api";
import { BurstEyeMatrixView } from "./BurstEyeMatrixView";

interface PhotoLibraryProps {
  images: FolderInspection["images"];
  currentPath: string;
  selectedPaths: ReadonlySet<string>;
  groupActions?: ReactNode;
  culling: CullingState;
  filter: CullFilter;
  onFilter: (filter: CullFilter) => void;
  onCull: (path: string, patch: CullingPatch) => void;
  onSelect: (path: string, modifiers: SelectionModifiers) => void;
  onEdit: (path: string) => void;
  // AI Smart Culling & Manual Takeover extensions
  viewMode?: LibraryViewMode;
  onViewMode?: (mode: LibraryViewMode) => void;
  cullReport?: CullAnalyzeReport | null;
  effectiveGroups?: BurstGroup[];
  aiByPath?: Record<string, PhotoCullAnalysis>;
  manualBestPaths?: ReadonlySet<string>;
  dismissedAiPaths?: ReadonlySet<string>;
  hasCustomGrouping?: boolean;
  aiAnalyzing?: boolean;
  aiProgress?: { completed: number; total: number; currentFile: string | null } | null;
  aiStrategy?: CullStrategy;
  onAiStrategyChange?: (strategy: CullStrategy) => void;
  canUndoAi?: boolean;
  onRunAiCull?: () => void;
  onApplyAiStrategy?: () => void;
  onUndoAiApply?: () => void;
  onSendKeptToEdit?: () => void;
  onSetManualBest?: (groupId: string, path: string) => void;
  onDismissAi?: (path: string) => void;
  onRestoreAi?: (path: string) => void;
  onMergeSelectedToBurst?: () => void;
  onSplitFromBurst?: (path: string) => void;
  onResetManualGroups?: () => void;
}

const FILTER_PILLS: Array<{ key: CullFilter; label: string }> = [
  { key: "all", label: "全部" },
  { key: "ai_keep", label: "AI 推荐留片" },
  { key: "ai_closed_eye", label: "闭眼警报" },
  { key: "ai_blurry", label: "跑焦糊片" },
  { key: "ai_reject", label: "建议弃片" },
  { key: "keep", label: "已标留片" },
];

const STRATEGY_OPTIONS: Array<{ value: CullStrategy; label: string }> = [
  { value: "best_per_burst", label: "每组精选最佳" },
  { value: "reject_blinks_and_blur", label: "自动标弃闭眼与糊片" },
  { value: "keep_above_score", label: "保留 80+ 高分" },
  { value: "balanced", label: "均衡保留优质备选" },
  { value: "strict", label: "严格精选（仅高分冠军）" },
];

export function PhotoThumbnail({ path, edge = 320 }: { path: string; edge?: number }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [path]);
  if (failed) {
    return (
      <div className="library-thumbnail-fallback">
        <ImageIcon size={25} />
        <span>无法预览</span>
      </div>
    );
  }
  return <img src={getPreviewUrl(path, edge)} alt="" loading="lazy" onError={() => setFailed(true)} />;
}

function AiScoreBadges({
  analysis,
  isManualBest = false,
  isGroupBest = false,
  isDismissed = false,
}: {
  analysis?: PhotoCullAnalysis;
  isManualBest?: boolean;
  isGroupBest?: boolean;
  isDismissed?: boolean;
}) {
  const isBest = isManualBest || analysis?.burst_role === "recommended_best" || (!analysis && isGroupBest);
  if (!analysis && !isBest && !isDismissed) return null;
  const scoreClass = !analysis
    ? "score-mid"
    : analysis.overall_score >= 76
      ? "score-high"
      : analysis.overall_score >= 54
        ? "score-mid"
        : "score-low";
  return (
    <div className="ai-card-badges" aria-label="AI 诊断角标">
      {isBest && (
        <span
          className={`ai-badge ${isManualBest ? "ai-badge-manual-best" : "ai-badge-best"}`}
          title={
            analysis?.recommendation_reason ??
            (isManualBest ? "人工已设为组内最佳" : "当前连拍组默认最佳")
          }
        >
          <Crown size={10} /> {isManualBest ? "手工最佳" : analysis ? "最佳" : "本组最佳"}
        </span>
      )}
      {analysis && !isDismissed && analysis.has_closed_eye && (
        <span className="ai-badge ai-badge-closed" title="检测到闭眼">
          闭眼
        </span>
      )}
      {analysis && !isDismissed && analysis.has_blurry_eye && (
        <span className="ai-badge ai-badge-blur" title="眼部跑焦/模糊">
          跑焦
        </span>
      )}
      {analysis && !isDismissed && analysis.has_awkward_mouth && (
        <span className="ai-badge ai-badge-mouth" title="非自然张嘴抓拍">
          张嘴
        </span>
      )}
      {isDismissed && (
        <span className="ai-badge ai-badge-manual-clear" title="已手工取消 AI 推荐标签">
          手工接管
        </span>
      )}
      {analysis && analysis.overall_score > 0 && (
        <span className={`ai-badge ai-score-pill ${scoreClass}`} title={`AI 综合评分 ${analysis.overall_score}`}>
          {Math.round(analysis.overall_score)}
        </span>
      )}
    </div>
  );
}

export function PhotoLibrary({
  images,
  currentPath,
  selectedPaths,
  groupActions,
  culling,
  filter,
  onFilter,
  onCull,
  onSelect,
  onEdit,
  viewMode = "burst",
  onViewMode,
  cullReport = null,
  effectiveGroups,
  aiByPath = {},
  manualBestPaths,
  dismissedAiPaths,
  hasCustomGrouping = false,
  aiAnalyzing = false,
  aiProgress = null,
  aiStrategy = "best_per_burst",
  onAiStrategyChange,
  canUndoAi = false,
  onRunAiCull,
  onApplyAiStrategy,
  onUndoAiApply,
  onSendKeptToEdit,
  onSetManualBest,
  onDismissAi,
  onRestoreAi,
  onMergeSelectedToBurst,
  onSplitFromBurst,
  onResetManualGroups,
}: PhotoLibraryProps) {
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});
  const [matrixGroupId, setMatrixGroupId] = useState<string | null>(null);
  const firstImagePath = images[0]?.path ?? "";
  useEffect(() => {
    setMatrixGroupId(null);
    setCollapsedGroups({});
  }, [cullReport, firstImagePath]);
  const groupsToUse = effectiveGroups ?? cullReport?.groups ?? [];
  const hasGroupStructure = groupsToUse.length > 0;
  const hasAiResults = Boolean(cullReport && cullReport.photos.length > 0);
  const effectiveViewMode: LibraryViewMode =
    viewMode === "burst" && !hasGroupStructure ? "grid" : viewMode;

  const visible = useMemo(
    () => filterLibrary(images, culling, filter, aiByPath),
    [images, culling, filter, aiByPath],
  );
  const kept = images.filter((image) => getCulling(culling, image.path).flag === "keep").length;
  const rejected = images.filter((image) => getCulling(culling, image.path).flag === "reject").length;

  const aiCounts = useMemo(() => {
    const values = Object.values(aiByPath);
    return {
      ai_keep: values.filter((v) => v.recommended_flag === "keep").length,
      ai_closed_eye: values.filter((v) => v.has_closed_eye).length,
      ai_blurry: values.filter((v) => v.has_blurry_eye).length,
      ai_reject: values.filter((v) => v.burst_role === "reject_candidate" || v.recommended_flag === "reject").length,
    };
  }, [aiByPath]);

  const colorCounts = useMemo(() => {
    const counts: Record<Exclude<CullColorLabel, "none">, number> = {
      red: 0,
      yellow: 0,
      green: 0,
      blue: 0,
      purple: 0,
    };
    for (const img of images) {
      const label = getCulling(culling, img.path).color_label;
      if (label && label !== "none") counts[label] += 1;
    }
    return counts;
  }, [images, culling]);

  const visibleByPath = useMemo(
    () => new Map(visible.map((img) => [img.path, img])),
    [visible],
  );

  const visibleGroups = useMemo(() => {
    if (!groupsToUse.length) return [];
    const grouped: Array<{ group: BurstGroup; items: FolderInspection["images"] }> = [];
    const used = new Set<string>();
    for (const group of groupsToUse) {
      const items = group.photo_paths
        .map((p) => visibleByPath.get(p))
        .filter((item): item is FolderInspection["images"][number] => Boolean(item));
      if (items.length > 0) {
        items.forEach((it) => used.add(it.path));
        grouped.push({ group, items });
      }
    }
    const leftovers = visible.filter((img) => !used.has(img.path));
    if (leftovers.length > 0) {
      grouped.push({
        group: {
          group_id: "ungrouped",
          label: "未分组照片",
          photo_paths: leftovers.map((img) => img.path),
          best_path: leftovers[0].path,
          backup_paths: [],
          reject_paths: [],
          reason: "可点击「AI 智能选片」或手动多选合并为连拍组",
          avg_score: 0,
          is_burst: false,
        },
        items: leftovers,
      });
    }
    return grouped;
  }, [groupsToUse, visible, visibleByPath]);

  const compareCandidates = useMemo(
    () =>
      resolveBurstCompareCandidates(
        visible,
        currentPath,
        groupsToUse,
        aiByPath,
        4,
      ),
    [visible, currentPath, groupsToUse, aiByPath],
  );

  const progressRatio =
    aiProgress && aiProgress.total > 0
      ? Math.round((aiProgress.completed / aiProgress.total) * 100)
      : 0;

  const renderCard = (image: FolderInspection["images"][number], groupContext?: BurstGroup) => {
    const entry = getCulling(culling, image.path);
    const ai = aiByPath[image.path];
    const current = currentPath === image.path;
    const selected = selectedPaths.has(image.path);
    const colorLabel = entry.color_label && entry.color_label !== "none" ? entry.color_label : "none";
    const isManualBest = Boolean(manualBestPaths?.has(image.path));
    const isDismissed = Boolean(dismissedAiPaths?.has(image.path));
    const rawGroupForPhoto = groupContext ?? groupsToUse.find((g) => g.photo_paths.includes(image.path));
    const groupForPhoto = rawGroupForPhoto && rawGroupForPhoto.group_id !== "ungrouped" ? rawGroupForPhoto : undefined;
    const canSplitHere = Boolean(groupForPhoto && groupForPhoto.photo_paths.length > 1 && onSplitFromBurst);
    const isPreAiGroupBest = Boolean(
      !ai && groupForPhoto && groupForPhoto.photo_paths.length > 1 && groupForPhoto.best_path === image.path,
    );
    const isChampion = isManualBest || ai?.burst_role === "recommended_best" || isPreAiGroupBest;
    const canSetBestHere = Boolean(
      groupForPhoto && groupForPhoto.photo_paths.length > 1 && !isChampion && onSetManualBest,
    );

    return (
      <article
        key={image.path}
        className={`library-card ${selected ? "selected" : ""} ${current ? "current" : ""} flag-${entry.flag} ${
          colorLabel !== "none" ? `color-label-${colorLabel}` : ""
        } ${isChampion ? "ai-champion" : ""}`}
      >
        <button
          type="button"
          className="library-thumbnail"
          aria-label={`选择 ${image.filename}`}
          aria-pressed={selected}
          aria-current={current ? "true" : undefined}
          onClick={(event) => onSelect(image.path, event)}
          onDoubleClick={(event) => {
            if (!event.ctrlKey && !event.metaKey && !event.shiftKey) onEdit(image.path);
          }}
          title="单击检视 · P 留片 · X 弃片 · U 取消 · 1-5 评星 · 6-0 色标 · 双击精修"
        >
          <PhotoThumbnail path={image.path} />
          {image.is_raw && <span className="raw-badge">RAW</span>}
          <AiScoreBadges
            analysis={ai}
            isManualBest={isManualBest}
            isGroupBest={isPreAiGroupBest}
            isDismissed={isDismissed}
          />
          {entry.flag !== "none" && (
            <span className={`flag-badge flag-${entry.flag}`}>
              {entry.flag === "keep" ? <Check size={12} /> : <X size={12} />}
            </span>
          )}
        </button>

        <div className="library-filename" title={ai?.recommendation_reason || entry.comment || image.path}>
          <span>{image.filename}</span>
          {entry.comment && (
            <MessageSquare className="library-comment" size={12} aria-label={`客户意见：${entry.comment}`} />
          )}
        </div>

        {ai && ai.tags.length > 0 && (
          <div className="library-ai-tags">
            {ai.tags.slice(0, 2).map((tag) => (
              <span
                key={tag}
                className={
                  tag.includes("闭眼") || tag.includes("跑焦")
                    ? "tag-warn"
                    : tag.includes("张嘴")
                      ? "tag-info"
                      : "tag-ok"
                }
              >
                {tag}
              </span>
            ))}
          </div>
        )}

        <div className="library-card-controls">
          <div className="library-stars" role="group" aria-label={`${image.filename} 评级`}>
            {([1, 2, 3, 4, 5] as const).map((rating) => (
              <button
                key={rating}
                type="button"
                aria-label={`${image.filename} ${rating} 星`}
                title={`${rating} 星，再点一次取消`}
                aria-pressed={entry.rating === rating}
                onClick={() => onCull(image.path, { rating: entry.rating === rating ? 0 : rating })}
              >
                <Star size={11} fill={rating <= entry.rating ? "currentColor" : "none"} />
              </button>
            ))}
          </div>
          <div className="library-flags" role="group" aria-label={`${image.filename} 选片标记`}>
            <button
              type="button"
              title="保留 (P)，再点一次取消"
              aria-label={`保留 ${image.filename}`}
              aria-pressed={entry.flag === "keep"}
              onClick={() => onCull(image.path, { flag: entry.flag === "keep" ? "none" : "keep" })}
            >
              <Check size={12} />
            </button>
            <button
              type="button"
              title="淘汰 (X)，再点一次取消"
              aria-label={`淘汰 ${image.filename}`}
              aria-pressed={entry.flag === "reject"}
              onClick={() => onCull(image.path, { flag: entry.flag === "reject" ? "none" : "reject" })}
            >
              <X size={12} />
            </button>
          </div>
        </div>

        <div className="library-card-subbar">
          <div className="library-color-dots" role="group" aria-label={`${image.filename} 色标`}>
            {CULL_COLOR_LABELS.map((item) => (
              <button
                key={item.value}
                type="button"
                className={`color-dot-btn ${colorLabel === item.value ? "active" : ""}`}
                style={{ "--dot-color": item.hex } as React.CSSProperties}
                title={`${item.label} (${item.shortcut})，再点取消`}
                aria-label={`${image.filename} ${item.label}`}
                aria-pressed={colorLabel === item.value}
                onClick={() =>
                  onCull(image.path, { color_label: colorLabel === item.value ? "none" : item.value })
                }
              />
            ))}
          </div>

          {(canSetBestHere || canSplitHere || (ai && !isDismissed && onDismissAi) || (isDismissed && onRestoreAi)) && (
            <div className="library-manual-micro-actions">
              {canSetBestHere && groupForPhoto && (
                <button
                  type="button"
                  title="手工设为组内最佳"
                  aria-label={`将 ${image.filename} 设为组内最佳`}
                  onClick={() => onSetManualBest?.(groupForPhoto.group_id, image.path)}
                >
                  <Crown size={11} />
                </button>
              )}
              {canSplitHere && (
                <button
                  type="button"
                  title="拆分为独立组"
                  aria-label={`将 ${image.filename} 拆分为独立组`}
                  onClick={() => onSplitFromBurst?.(image.path)}
                >
                  <Scissors size={11} />
                </button>
              )}
              {ai && !isDismissed && onDismissAi && (ai.tags.length > 0 || ai.has_closed_eye || ai.has_blurry_eye) && (
                <button
                  type="button"
                  title="取消 AI 推荐标签"
                  aria-label={`取消 ${image.filename} AI 标签`}
                  onClick={() => onDismissAi(image.path)}
                >
                  <Eraser size={11} />
                </button>
              )}
              {isDismissed && onRestoreAi && (
                <button
                  type="button"
                  title="恢复 AI 判定"
                  aria-label={`恢复 ${image.filename} AI 判定`}
                  onClick={() => onRestoreAi(image.path)}
                >
                  <RotateCcw size={11} />
                </button>
              )}
            </div>
          )}
        </div>
      </article>
    );
  };

  return (
    <section className="photo-library" aria-label="照片图库">
      <header className="library-header">
        <div className="library-title-block">
          <h1>
            智能选片工作台{" "}
            <small>{visible.length === images.length ? images.length : `${visible.length} / ${images.length}`} 张</small>
          </h1>
          <div className="library-shortcut-hint" aria-label="选片快捷键提示">
            <span><kbd>P</kbd> 留片</span>
            <span><kbd>X</kbd> 弃片</span>
            <span><kbd>U</kbd> 取消</span>
            <span><kbd>1–5</kbd> 评星</span>
            <span><kbd>6–0</kbd> 色标</span>
            <span><kbd>←/→</kbd> 切换</span>
          </div>
        </div>

        <div className="library-summary">
          <span className="summary-stat is-keep">留片 {kept}</span>
          <span className="summary-stat is-reject">弃片 {rejected}</span>
          <select
            aria-label="筛选照片"
            value={filter}
            onChange={(event) => onFilter(event.target.value as CullFilter)}
          >
            <option value="all">全部照片</option>
            <option value="ai_keep">AI 推荐留片</option>
            <option value="ai_closed_eye">闭眼警报</option>
            <option value="ai_blurry">跑焦糊片</option>
            <option value="ai_reject">建议弃片</option>
            <option value="keep">已标留片</option>
            <option value="reject">已标淘汰</option>
            <option value="unrated">未评级</option>
            <option value="fourPlus">四星及以上</option>
            <option value="five">五星</option>
            <option value="color_red">红标</option>
            <option value="color_yellow">黄标</option>
            <option value="color_green">绿标</option>
            <option value="color_blue">蓝标</option>
            <option value="color_purple">紫标</option>
          </select>
        </div>
      </header>

      {/* Top Smart Culling Control Bar */}
      <div className="cull-toolbar" role="region" aria-label="AI 智能选片控制条">
        <div className="cull-toolbar-row">
          <button
            type="button"
            className="btn btn-primary cull-run-btn"
            disabled={aiAnalyzing || images.length === 0 || !onRunAiCull}
            onClick={onRunAiCull}
          >
            <Sparkles size={14} />
            <span>
              {aiAnalyzing
                ? `AI 选片中 ${aiProgress ? `${aiProgress.completed}/${aiProgress.total}` : ""}`
                : hasAiResults
                  ? "重新 AI 选片"
                  : "AI 智能选片"}
            </span>
          </button>

          <div className="cull-view-switch" role="group" aria-label="图库视图切换">
            <button
              type="button"
              className={effectiveViewMode === "burst" ? "active" : ""}
              aria-pressed={effectiveViewMode === "burst"}
              onClick={() => onViewMode?.("burst")}
              title="按连拍组聚合展示，突出组内冠军"
            >
              <Layers size={13} /> 连拍分组
            </button>
            <button
              type="button"
              className={effectiveViewMode === "grid" ? "active" : ""}
              aria-pressed={effectiveViewMode === "grid"}
              onClick={() => onViewMode?.("grid")}
              title="平铺浏览全部照片"
            >
              <LayoutGrid size={13} /> 全部平铺
            </button>
            <button
              type="button"
              className={effectiveViewMode === "compare" ? "active" : ""}
              aria-pressed={effectiveViewMode === "compare"}
              onClick={() => onViewMode?.("compare")}
              title="组内并排对比 2–4 张候选图与 100% 眼部"
            >
              <Columns2 size={13} /> 组内对比
            </button>
            <button
              type="button"
              className={effectiveViewMode === "eye_matrix" ? "active" : ""}
              aria-pressed={effectiveViewMode === "eye_matrix"}
              onClick={() => {
                setMatrixGroupId(null);
                onViewMode?.("eye_matrix");
              }}
              title="连拍组多人 100% 眼部与表情对齐同屏矩阵对比"
            >
              <Grid2x2 size={13} /> 眼部矩阵
            </button>
          </div>

          <div className="cull-apply-group" role="group" aria-label="一键采纳策略">
            <select
              aria-label="选片采纳策略"
              value={aiStrategy}
              disabled={!hasAiResults || aiAnalyzing}
              onChange={(event) => onAiStrategyChange?.(event.target.value as CullStrategy)}
            >
              {STRATEGY_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={!hasAiResults || aiAnalyzing || !onApplyAiStrategy}
              onClick={onApplyAiStrategy}
            >
              <Award size={13} aria-hidden="true" /> 一键采纳建议
            </button>
            {canUndoAi && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                onClick={onUndoAiApply}
                title="完整恢复采纳 AI 建议前的手动标片状态"
              >
                <Undo2 size={13} aria-hidden="true" /> 撤销 AI 标记
              </button>
            )}
          </div>

          {selectedPaths.size >= 2 && onMergeSelectedToBurst && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onMergeSelectedToBurst}
              title="将当前选中的多张照片手动合并为一个连拍组"
            >
              <Merge size={13} aria-hidden="true" /> 合并为连拍组 ({selectedPaths.size})
            </button>
          )}
          {hasCustomGrouping && onResetManualGroups && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onResetManualGroups}
              title="撤销手工拆合，恢复 AI 自动连拍分组"
            >
              <RotateCcw size={12} aria-hidden="true" /> 重置分组
            </button>
          )}

          <button
            type="button"
            className="btn btn-glass-accent btn-xs cull-send-edit-btn"
            disabled={kept === 0 || !onSendKeptToEdit}
            onClick={onSendKeptToEdit}
            title="筛选留片并进入精修台胶片带开始精修"
          >
            <SlidersHorizontal size={13} aria-hidden="true" /> 将留片送入精修台 ({kept})
          </button>
        </div>

        {aiAnalyzing && aiProgress && (
          <div className="cull-progress-bar" role="progressbar" aria-valuenow={progressRatio} aria-valuemin={0} aria-valuemax={100}>
            <div className="cull-progress-track">
              <div className="cull-progress-fill" style={{ width: `${progressRatio}%` }} />
            </div>
            <span className="cull-progress-text">
              正在识别眼部锐度与闭眼状态：{aiProgress.completed}/{aiProgress.total}
              {aiProgress.currentFile ? ` · ${aiProgress.currentFile}` : ""}
            </span>
          </div>
        )}

        <div className="cull-filter-pills" role="group" aria-label="AI 智能快捷筛选与色标筛选">
          {FILTER_PILLS.map((pill) => {
            const count =
              pill.key === "all"
                ? images.length
                : pill.key === "keep"
                  ? kept
                  : aiCounts[pill.key as keyof typeof aiCounts] ?? 0;
            return (
              <button
                key={pill.key}
                type="button"
                className={`cull-pill ${filter === pill.key ? "active" : ""} ${
                  pill.key === "ai_closed_eye" && count > 0 ? "has-warn" : ""
                }`}
                aria-pressed={filter === pill.key}
                onClick={() => onFilter(pill.key)}
              >
                <span>{pill.label}</span>
                <small>{count}</small>
              </button>
            );
          })}

          <div className="cull-color-filters" role="group" aria-label="按色标筛选">
            {CULL_COLOR_LABELS.map((item) => {
              const filterKey = `color_${item.value}` as CullFilter;
              const active = filter === filterKey;
              return (
                <button
                  key={item.value}
                  type="button"
                  className={`color-filter-pill ${active ? "active" : ""}`}
                  style={{ "--dot-color": item.hex } as React.CSSProperties}
                  aria-pressed={active}
                  title={`按${item.label}筛选（再点取消筛选）`}
                  onClick={() => onFilter(active ? "all" : filterKey)}
                >
                  <span className="color-swatch" />
                  <small>{colorCounts[item.value]}</small>
                </button>
              );
            })}
          </div>

          {cullReport && (
            <span className="cull-summary-meta">
              {groupsToUse.length} 组 · 均分 {cullReport.summary.avg_score} ·{" "}
              {(cullReport.duration_ms / 1000).toFixed(1)}s
            </span>
          )}
        </div>
      </div>

      {groupActions}

      {visible.length === 0 ? (
        <div className="library-empty">
          <ImageIcon size={28} />
          <p>{images.length ? "没有符合筛选条件的照片" : "从上方或右侧载入照片文件夹开始智能选片"}</p>
        </div>
      ) : effectiveViewMode === "eye_matrix" ? (
        <BurstEyeMatrixView
          visibleImages={visible}
          currentPath={currentPath}
          groups={groupsToUse}
          aiByPath={aiByPath}
          culling={culling}
          manualBestPaths={manualBestPaths}
          selectedGroupId={matrixGroupId}
          onSelectGroupId={setMatrixGroupId}
          onSelect={onSelect}
          onEdit={onEdit}
          onCull={onCull}
          onSetManualBest={onSetManualBest}
          onRunAiCull={onRunAiCull}
          aiAnalyzing={aiAnalyzing}
        />
      ) : effectiveViewMode === "compare" ? (
        <div className="cull-compare-board" aria-label="组内并排对比视图">
          {compareCandidates.map((candidate) => {
            const entry = getCulling(culling, candidate.path);
            const ai = aiByPath[candidate.path];
            const isCurrent = candidate.path === currentPath;
            const isManualBest = Boolean(manualBestPaths?.has(candidate.path));
            const groupForCandidate = groupsToUse.find((g) => g.photo_paths.includes(candidate.path));
            const isBest =
              isManualBest ||
              ai?.burst_role === "recommended_best" ||
              (!ai &&
                Boolean(
                  groupForCandidate &&
                    groupForCandidate.group_id !== "ungrouped" &&
                    groupForCandidate.photo_paths.length > 1 &&
                    groupForCandidate.best_path === candidate.path,
                ));
            return (
              <article
                key={candidate.path}
                className={`cull-compare-col ${isCurrent ? "current" : ""} ${
                  isBest ? "champion" : ""
                }`}
              >
                <header className="cull-compare-head">
                  <div className="cull-compare-title">
                    {isBest ? (
                      <span className="compare-rank is-best">
                        <Crown size={12} /> {isManualBest ? "手工最佳" : ai ? "组内冠军" : "本组最佳"}
                      </span>
                    ) : ai?.burst_role === "reject_candidate" ? (
                      <span className="compare-rank is-reject"><AlertTriangle size={12} /> 建议弃片</span>
                    ) : (
                      <span className="compare-rank">#{ai?.burst_rank ?? "-"} 备选</span>
                    )}
                    <strong title={candidate.filename}>{candidate.filename}</strong>
                  </div>
                  {ai && ai.overall_score > 0 && (
                    <span className={`compare-score ${ai.overall_score >= 76 ? "high" : ai.overall_score >= 54 ? "mid" : "low"}`}>
                      {Math.round(ai.overall_score)} 分
                    </span>
                  )}
                </header>

                <button
                  type="button"
                  className="cull-compare-main-photo"
                  onClick={(event) => onSelect(candidate.path, event)}
                  onDoubleClick={() => onEdit(candidate.path)}
                  title="点击切换当前检视 · 双击精修"
                >
                  <PhotoThumbnail path={candidate.path} edge={960} />
                </button>

                <div className="cull-compare-eyes">
                  {ai && ai.faces.length > 0 ? (
                    ai.faces.slice(0, 3).map((face) => (
                      <div key={face.face_index} className="compare-eye-strip">
                        <div className="compare-eye-meta">
                          <span>{face.label}</span>
                          <span className={`eye-pill status-${face.eye_status}`}>
                            <Eye size={10} /> {face.eye_status === "closed" ? "闭眼" : face.eye_status === "squint" ? "眯眼" : "睁眼"}{" "}
                            {face.ear_effective.toFixed(2)}
                          </span>
                          <span className={`eye-pill focus-${face.focus_status}`}>
                            <Focus size={10} /> 锐度 {face.eye_sharpness.toFixed(0)}
                          </span>
                        </div>
                        <div className="compare-eye-crop">
                          <img
                            key={`${candidate.path}::${face.face_index}::${face.eye_crop_box.join(",")}`}
                            src={getEyeCropUrl(candidate.path, face.eye_crop_box, 320)}
                            alt={`${candidate.filename} ${face.label} 眼部对比`}
                            loading="lazy"
                          />
                        </div>
                      </div>
                    ))
                  ) : (
                    <div className="compare-eye-empty">
                      {ai && ai.focus_score > 0
                        ? `主体锐度 ${Math.round(ai.focus_score)} 分（未检出近景人脸）`
                        : "运行 AI 智能选片后显示 100% 眼部对比"}
                    </div>
                  )}
                </div>

                {ai && <p className="cull-compare-reason">{ai.recommendation_reason}</p>}

                <footer className="cull-compare-actions">
                  <button
                    type="button"
                    className={`btn btn-xs ${entry.flag === "keep" ? "btn-glass-accent" : "btn-glass"}`}
                    onClick={() => onCull(candidate.path, { flag: entry.flag === "keep" ? "none" : "keep" })}
                  >
                    <Check size={12} aria-hidden="true" /> 留片
                  </button>
                  <button
                    type="button"
                    className={`btn btn-xs ${entry.flag === "reject" ? "btn-danger-soft" : "btn-glass"}`}
                    onClick={() => onCull(candidate.path, { flag: entry.flag === "reject" ? "none" : "reject" })}
                  >
                    <X size={12} aria-hidden="true" /> 弃片
                  </button>
                  {groupForCandidate &&
                    groupForCandidate.group_id !== "ungrouped" &&
                    groupForCandidate.photo_paths.length > 1 &&
                    !isBest &&
                    onSetManualBest && (
                    <button
                      type="button"
                      className="btn btn-xs btn-secondary"
                      onClick={() => onSetManualBest(groupForCandidate.group_id, candidate.path)}
                      title="手工设为组内最佳"
                    >
                      <Crown size={12} /> 设最佳
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-xs btn-accent"
                    onClick={() => onEdit(candidate.path)}
                  >
                    精修
                  </button>
                </footer>
              </article>
            );
          })}
        </div>
      ) : effectiveViewMode === "burst" && visibleGroups.length > 0 ? (
        <div className="cull-burst-list" aria-label="连拍分组视图">
          {visibleGroups.map(({ group, items }) => {
            const collapsed = Boolean(collapsedGroups[group.group_id]);
            return (
              <section
                key={group.group_id}
                className={`cull-burst-group ${group.is_burst ? "is-multi" : "is-single"}`}
              >
                <header className="cull-burst-header">
                  <button
                    type="button"
                    className="cull-burst-toggle"
                    aria-expanded={!collapsed}
                    onClick={() =>
                      setCollapsedGroups((cur) => ({ ...cur, [group.group_id]: !collapsed }))
                    }
                  >
                    {collapsed ? <ChevronRight size={14} /> : <ChevronDown size={14} />}
                    <strong>{group.label}</strong>
                    <span className="burst-count-badge">{items.length} 张</span>
                    {group.is_burst && group.avg_score > 0 && (
                      <span className="burst-avg-badge">均分 {group.avg_score}</span>
                    )}
                  </button>
                  <span className="cull-burst-reason" title={group.reason}>
                    {group.reason}
                  </span>
                  {items.length > 1 && group.group_id !== "ungrouped" && (
                    <div className="cull-burst-header-actions">
                      <button
                        type="button"
                        className="btn btn-secondary btn-xs"
                        onClick={() => {
                          const compareTarget = resolveBurstCompareSelection(
                            group.best_path,
                            items.map((img) => img.path),
                          );
                          if (compareTarget) {
                            onSelect(compareTarget, {
                              ctrlKey: false,
                              metaKey: false,
                              shiftKey: false,
                            });
                          }
                          onViewMode?.("compare");
                        }}
                      >
                        <Columns2 size={12} /> 组内对比
                      </button>
                      <button
                        type="button"
                        className="btn btn-glass-accent btn-xs"
                        onClick={() => {
                          const compareTarget = resolveBurstCompareSelection(
                            group.best_path,
                            items.map((img) => img.path),
                          );
                          if (compareTarget) {
                            onSelect(compareTarget, {
                              ctrlKey: false,
                              metaKey: false,
                              shiftKey: false,
                            });
                          }
                          setMatrixGroupId(group.group_id);
                          onViewMode?.("eye_matrix");
                        }}
                      >
                        <Grid2x2 size={12} /> 眼部矩阵
                      </button>
                    </div>
                  )}
                </header>
                {!collapsed && (
                  <div className="library-grid">
                    {items.map((img) =>
                      renderCard(img, group.group_id === "ungrouped" ? undefined : group),
                    )}
                  </div>
                )}
              </section>
            );
          })}
        </div>
      ) : (
        <div className="library-grid">{visible.map((img) => renderCard(img))}</div>
      )}
    </section>
  );
}

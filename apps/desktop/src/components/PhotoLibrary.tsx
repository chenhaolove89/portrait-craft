import { tr, photoUnit, locale } from "../i18n";
import { hasIssue } from "../i18n/cullLegacy";
import { cullLabel, cullReason, recommendation, cullTags } from "../services/cullPresentation";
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
  { key: "all", get label() { return tr("aiModelCenterDialog.all"); } },
  { key: "ai_keep", get label() { return tr("photoLibrary.aiPicks"); } },
  { key: "ai_closed_eye", get label() { return tr("photoLibrary.blinkAlerts"); } },
  { key: "ai_blurry", get label() { return tr("photoLibrary.blurred"); } },
  { key: "ai_reject", get label() { return tr("eyeLoupePanel.suggestedReject"); } },
  { key: "keep", get label() { return tr("photoLibrary.picked"); } },
];

const STRATEGY_OPTIONS: Array<{ value: CullStrategy; label: string }> = [
  { value: "best_per_burst", get label() { return tr("photoLibrary.bestPerGroup"); } },
  { value: "reject_blinks_and_blur", get label() { return tr("photoLibrary.rejectBlinksAndBlur"); } },
  { value: "keep_above_score", get label() { return tr("photoLibrary.keepScoresOf80"); } },
  { value: "balanced", get label() { return tr("photoLibrary.balancedWithAlternates"); } },
  { value: "strict", get label() { return tr("photoLibrary.strictHighScoringWinnersOnly"); } },
];

export function PhotoThumbnail({ path, edge = 320 }: { path: string; edge?: number }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [path]);
  if (failed) {
    return (
      <div className="library-thumbnail-fallback">
        <ImageIcon size={25} />
        <span>{tr("photoLibrary.noPreview")}</span>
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
    <div className="ai-card-badges" aria-label={tr("photoLibrary.aiAssessmentBadges")}>
      {isBest && (
        <span
          className={`ai-badge ${isManualBest ? "ai-badge-manual-best" : "ai-badge-best"}`}
          title={
            (analysis ? recommendation(analysis) : undefined) ??
            (isManualBest ? tr("photoLibrary.manuallySelectedAsBest") : tr("photoLibrary.defaultBestInBurst"))
          }
        >
          <Crown size={10} /> {isManualBest ? tr("burstEyeMatrixView.manualBest") : analysis ? tr("photoLibrary.best") : tr("burstEyeMatrixView.bestInBurst")}
        </span>
      )}
      {analysis && !isDismissed && hasIssue(analysis, "closed_eye") && (
        <span className="ai-badge ai-badge-closed" title={tr("photoLibrary.closedEyesDetected")}>
          {tr("eyeLoupePanel.eyesClosed")}
        </span>
      )}
      {analysis && !isDismissed && hasIssue(analysis, "blurry_eye") && (
        <span className="ai-badge ai-badge-blur" title={tr("photoLibrary.softOrBlurredEyes")}>
          {tr("burstEyeMatrixView.outOfFocus")}
        </span>
      )}
      {analysis && !isDismissed && hasIssue(analysis, "awkward_mouth") && (
        <span className="ai-badge ai-badge-mouth" title={tr("photoLibrary.awkwardOpenMouth")}>
          {tr("photoLibrary.openMouth")}
        </span>
      )}
      {isDismissed && (
        <span className="ai-badge ai-badge-manual-clear" title={tr("photoLibrary.aiTagsDismissedManually")}>
          {tr("photoLibrary.manual")}
        </span>
      )}
      {analysis && analysis.overall_score > 0 && (
        <span className={`ai-badge ai-score-pill ${scoreClass}`} title={tr("photoLibrary.aiScore", { overall_score: analysis.overall_score })}>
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
      ai_closed_eye: values.filter((v) => hasIssue(v, "closed_eye")).length,
      ai_blurry: values.filter((v) => hasIssue(v, "blurry_eye")).length,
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
          label: tr("photoLibrary.ungrouped"),
          photo_paths: leftovers.map((img) => img.path),
          best_path: leftovers[0].path,
          backup_paths: [],
          reject_paths: [],
          reason: tr("photoLibrary.runAiCullingOrSelectPhotos"),
          avg_score: 0,
          is_burst: false,
        },
        items: leftovers,
      });
    }
    return grouped;
  }, [locale(), groupsToUse, visible, visibleByPath]);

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
          aria-label={tr("photoLibrary.select", { filename: image.filename })}
          aria-pressed={selected}
          aria-current={current ? "true" : undefined}
          onClick={(event) => onSelect(image.path, event)}
          onDoubleClick={(event) => {
            if (!event.ctrlKey && !event.metaKey && !event.shiftKey) onEdit(image.path);
          }}
          title={tr("photoLibrary.clickToInspectPPickX")}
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

        <div className="library-filename" title={(ai ? recommendation(ai) : undefined) || entry.comment || image.path}>
          <span>{image.filename}</span>
          {entry.comment && (
            <MessageSquare className="library-comment" size={12} aria-label={tr("photoLibrary.clientFeedback", { comment: entry.comment })} />
          )}
        </div>

        {ai && ai.tags.length > 0 && (
          <div className="library-ai-tags">
            {cullTags(ai).slice(0, 2).map((tag) => (
              <span
                key={tag.text}
                className={"tag-" + tag.tone}
              >
                {tag.text}
              </span>
            ))}
          </div>
        )}

        <div className="library-card-controls">
          <div className="library-stars" role="group" aria-label={tr("photoLibrary.ratingFor", { filename: image.filename })}>
            {([1, 2, 3, 4, 5] as const).map((rating) => (
              <button
                key={rating}
                type="button"
                aria-label={tr("burstEyeMatrixView.stars", { filename: image.filename, star: rating })}
                title={tr("photoLibrary.starsClickAgainToClear", { rating })}
                aria-pressed={entry.rating === rating}
                onClick={() => onCull(image.path, { rating: entry.rating === rating ? 0 : rating })}
              >
                <Star size={11} fill={rating <= entry.rating ? "currentColor" : "none"} />
              </button>
            ))}
          </div>
          <div className="library-flags" role="group" aria-label={tr("photoLibrary.flagsFor", { filename: image.filename })}>
            <button
              type="button"
              title={tr("photoLibrary.pickPClickAgainToClear")}
              aria-label={tr("photoLibrary.keep", { filename: image.filename })}
              aria-pressed={entry.flag === "keep"}
              onClick={() => onCull(image.path, { flag: entry.flag === "keep" ? "none" : "keep" })}
            >
              <Check size={12} />
            </button>
            <button
              type="button"
              title={tr("photoLibrary.rejectXClickAgainToClear")}
              aria-label={tr("burstEyeMatrixView.reject", { filename: image.filename })}
              aria-pressed={entry.flag === "reject"}
              onClick={() => onCull(image.path, { flag: entry.flag === "reject" ? "none" : "reject" })}
            >
              <X size={12} />
            </button>
          </div>
        </div>

        <div className="library-card-subbar">
          <div className="library-color-dots" role="group" aria-label={tr("photoLibrary.colorLabelFor", { filename: image.filename })}>
            {CULL_COLOR_LABELS.map((item) => (
              <button
                key={item.value}
                type="button"
                className={`color-dot-btn ${colorLabel === item.value ? "active" : ""}`}
                style={{ "--dot-color": item.hex } as React.CSSProperties}
                title={tr("photoLibrary.clickAgainToClear", { label: item.label, shortcut: item.shortcut })}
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
                  title={tr("photoLibrary.setBestManually")}
                  aria-label={tr("photoLibrary.setAsBestInGroup", { filename: image.filename })}
                  onClick={() => onSetManualBest?.(groupForPhoto.group_id, image.path)}
                >
                  <Crown size={11} />
                </button>
              )}
              {canSplitHere && (
                <button
                  type="button"
                  title={tr("eyeLoupePanel.splitOff")}
                  aria-label={tr("photoLibrary.splitIntoASeparateGroup", { filename: image.filename })}
                  onClick={() => onSplitFromBurst?.(image.path)}
                >
                  <Scissors size={11} />
                </button>
              )}
              {ai && !isDismissed && onDismissAi && (ai.tags.length > 0 || hasIssue(ai, "closed_eye") || hasIssue(ai, "blurry_eye")) && (
                <button
                  type="button"
                  title={tr("photoLibrary.clearAiSuggestions")}
                  aria-label={tr("photoLibrary.clearAiTagsFor", { filename: image.filename })}
                  onClick={() => onDismissAi(image.path)}
                >
                  <Eraser size={11} />
                </button>
              )}
              {isDismissed && onRestoreAi && (
                <button
                  type="button"
                  title={tr("eyeLoupePanel.restoreAiRating")}
                  aria-label={tr("photoLibrary.restoreAiDecisionFor", { filename: image.filename })}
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
    <section className="photo-library" aria-label={tr("photoLibrary.photoLibrary")}>
      <header className="library-header">
        <div className="library-title-block">
          <h1>
            {tr("photoLibrary.cullingWorkspace")}{" "}
            <small>{visible.length === images.length ? images.length : `${visible.length} / ${images.length}`} {photoUnit(images.length)}</small>
          </h1>
          <div className="library-shortcut-hint" aria-label={tr("photoLibrary.cullingShortcuts")}>
            <span><kbd>P</kbd> {tr("photoLibrary.pick")}</span>
            <span><kbd>X</kbd> {tr("photoLibrary.reject")}</span>
            <span><kbd>U</kbd> {tr("aiModelCenterDialog.cancel")}</span>
            <span><kbd>1–5</kbd> {tr("photoLibrary.rate")}</span>
            <span><kbd>6–0</kbd> {tr("photoLibrary.label")}</span>
            <span><kbd>←/→</kbd> {tr("photoLibrary.switch")}</span>
          </div>
        </div>

        <div className="library-summary">
          <span className="summary-stat is-keep">{tr("photoLibrary.pick")} {kept}</span>
          <span className="summary-stat is-reject">{tr("photoLibrary.reject")} {rejected}</span>
          <select
            aria-label={tr("photoLibrary.filterPhotos")}
            value={filter}
            onChange={(event) => onFilter(event.target.value as CullFilter)}
          >
            <option value="all">{tr("photoLibrary.allPhotos")}</option>
            <option value="ai_keep">{tr("photoLibrary.aiPicks")}</option>
            <option value="ai_closed_eye">{tr("photoLibrary.blinkAlerts")}</option>
            <option value="ai_blurry">{tr("photoLibrary.blurred")}</option>
            <option value="ai_reject">{tr("eyeLoupePanel.suggestedReject")}</option>
            <option value="keep">{tr("photoLibrary.picked")}</option>
            <option value="reject">{tr("photoLibrary.rejected")}</option>
            <option value="unrated">{tr("photoLibrary.unrated")}</option>
            <option value="fourPlus">{tr("deliveryPanel.4StarsOrMore")}</option>
            <option value="five">{tr("deliveryPanel.5Stars")}</option>
            <option value="color_red">{tr("photoLibrary.redLabel")}</option>
            <option value="color_yellow">{tr("photoLibrary.yellowLabel")}</option>
            <option value="color_green">{tr("photoLibrary.greenLabel")}</option>
            <option value="color_blue">{tr("photoLibrary.blueLabel")}</option>
            <option value="color_purple">{tr("photoLibrary.purpleLabel")}</option>
          </select>
        </div>
      </header>

      {/* Top Smart Culling Control Bar */}
      <div className="cull-toolbar" role="region" aria-label={tr("photoLibrary.aiCullingToolbar")}>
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
                ? tr("photoLibrary.aiCulling", { value: aiProgress ? `${aiProgress.completed}/${aiProgress.total}` : "" })
                : hasAiResults
                  ? tr("photoLibrary.rerunAiCulling")
                  : tr("photoLibrary.aiCulling2")}
            </span>
          </button>

          <div className="cull-view-switch" role="group" aria-label={tr("photoLibrary.libraryView")}>
            <button
              type="button"
              className={effectiveViewMode === "burst" ? "active" : ""}
              aria-pressed={effectiveViewMode === "burst"}
              onClick={() => onViewMode?.("burst")}
              title={tr("photoLibrary.groupBurstsAndHighlightTheBest")}
            >
              <Layers size={13} /> {tr("photoLibrary.bursts")}
            </button>
            <button
              type="button"
              className={effectiveViewMode === "grid" ? "active" : ""}
              aria-pressed={effectiveViewMode === "grid"}
              onClick={() => onViewMode?.("grid")}
              title={tr("photoLibrary.browseAllPhotosInAGrid")}
            >
              <LayoutGrid size={13} /> {tr("photoLibrary.grid")}
            </button>
            <button
              type="button"
              className={effectiveViewMode === "compare" ? "active" : ""}
              aria-pressed={effectiveViewMode === "compare"}
              onClick={() => onViewMode?.("compare")}
              title={tr("photoLibrary.compare24PhotosAndFull")}
            >
              <Columns2 size={13} /> {tr("photoLibrary.compare")}
            </button>
            <button
              type="button"
              className={effectiveViewMode === "eye_matrix" ? "active" : ""}
              aria-pressed={effectiveViewMode === "eye_matrix"}
              onClick={() => {
                setMatrixGroupId(null);
                onViewMode?.("eye_matrix");
              }}
              title={tr("photoLibrary.compareEachPersonSEyesAnd")}
            >
              <Grid2x2 size={13} /> {tr("photoLibrary.eyeMatrix")}
            </button>
          </div>

          <div className="cull-apply-group" role="group" aria-label={tr("photoLibrary.applyStrategy")}>
            <select
              aria-label={tr("photoLibrary.cullingStrategy")}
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
              <Award size={13} aria-hidden="true" /> {tr("photoLibrary.acceptSuggestions")}
            </button>
            {canUndoAi && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                onClick={onUndoAiApply}
                title={tr("photoLibrary.restoreAllManualFlagsFromBefore")}
              >
                <Undo2 size={13} aria-hidden="true" /> {tr("photoLibrary.undoAiFlags")}
              </button>
            )}
          </div>

          {selectedPaths.size >= 2 && onMergeSelectedToBurst && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onMergeSelectedToBurst}
              title={tr("photoLibrary.mergeSelectedPhotosIntoOneBurst")}
            >
              <Merge size={13} aria-hidden="true" /> {tr("photoLibrary.mergeBurst")}{selectedPaths.size})
            </button>
          )}
          {hasCustomGrouping && onResetManualGroups && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onResetManualGroups}
              title={tr("photoLibrary.undoManualGroupingAndRestoreAi")}
            >
              <RotateCcw size={12} aria-hidden="true" /> {tr("photoLibrary.resetGroups")}
            </button>
          )}

          <button
            type="button"
            className="btn btn-glass-accent btn-xs cull-send-edit-btn"
            disabled={kept === 0 || !onSendKeptToEdit}
            onClick={onSendKeptToEdit}
            title={tr("photoLibrary.sendOnlyPicksToTheRetouch")}
          >
            <SlidersHorizontal size={13} aria-hidden="true" /> {tr("photoLibrary.retouchPicks")}{kept})
          </button>
        </div>

        {aiAnalyzing && aiProgress && (
          <div className="cull-progress-bar" role="progressbar" aria-valuenow={progressRatio} aria-valuemin={0} aria-valuemax={100}>
            <div className="cull-progress-track">
              <div className="cull-progress-fill" style={{ width: `${progressRatio}%` }} />
            </div>
            <span className="cull-progress-text">
              {tr("photoLibrary.checkingSharpnessAndBlinks")} {aiProgress.completed}/{aiProgress.total}
              {aiProgress.currentFile ? ` · ${aiProgress.currentFile}` : ""}
            </span>
          </div>
        )}

        <div className="cull-filter-pills" role="group" aria-label={tr("photoLibrary.aiAndColorFilters")}>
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

          <div className="cull-color-filters" role="group" aria-label={tr("photoLibrary.filterByColor")}>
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
                  title={tr("photoLibrary.filterByClickAgainToClear", { label: item.label })}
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
              {groupsToUse.length} {tr("photoLibrary.groupsAvg")} {cullReport.summary.avg_score} ·{" "}
              {(cullReport.duration_ms / 1000).toFixed(1)}s
            </span>
          )}
        </div>
      </div>

      {groupActions}

      {visible.length === 0 ? (
        <div className="library-empty">
          <ImageIcon size={28} />
          <p>{images.length ? tr("photoLibrary.noMatchingPhotos") : tr("photoLibrary.openAFolderAboveOrOn")}</p>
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
        <div className="cull-compare-board" aria-label={tr("photoLibrary.sideBySideBurstView")}>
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
                        <Crown size={12} /> {isManualBest ? tr("burstEyeMatrixView.manualBest") : ai ? tr("photoLibrary.groupWinner") : tr("burstEyeMatrixView.bestInBurst")}
                      </span>
                    ) : ai?.burst_role === "reject_candidate" ? (
                      <span className="compare-rank is-reject"><AlertTriangle size={12} /> {tr("eyeLoupePanel.suggestedReject")}</span>
                    ) : (
                      <span className="compare-rank">#{ai?.burst_rank ?? "-"} {tr("photoLibrary.alternate")}</span>
                    )}
                    <strong title={candidate.filename}>{candidate.filename}</strong>
                  </div>
                  {ai && ai.overall_score > 0 && (
                    <span className={`compare-score ${ai.overall_score >= 76 ? "high" : ai.overall_score >= 54 ? "mid" : "low"}`}>
                      {Math.round(ai.overall_score)} {tr("burstEyeMatrixView.pts")}
                    </span>
                  )}
                </header>

                <button
                  type="button"
                  className="cull-compare-main-photo"
                  onClick={(event) => onSelect(candidate.path, event)}
                  onDoubleClick={() => onEdit(candidate.path)}
                  title={tr("photoLibrary.clickToInspectDoubleClickTo")}
                >
                  <PhotoThumbnail path={candidate.path} edge={960} />
                </button>

                <div className="cull-compare-eyes">
                  {ai && ai.faces.length > 0 ? (
                    ai.faces.slice(0, 3).map((face) => (
                      <div key={face.face_index} className="compare-eye-strip">
                        <div className="compare-eye-meta">
                          <span>{cullLabel(face.label)}</span>
                          <span className={`eye-pill status-${face.eye_status}`}>
                            <Eye size={10} /> {face.eye_status === "closed" ? tr("eyeLoupePanel.eyesClosed") : face.eye_status === "squint" ? tr("burstEyeMatrixView.squint") : tr("burstEyeMatrixView.open")}{" "}
                            {face.ear_effective.toFixed(2)}
                          </span>
                          <span className={`eye-pill focus-${face.focus_status}`}>
                            <Focus size={10} /> {tr("photoLibrary.sharpness")} {face.eye_sharpness.toFixed(0)}
                          </span>
                        </div>
                        <div className="compare-eye-crop">
                          <img
                            key={`${candidate.path}::${face.face_index}::${face.eye_crop_box.join(",")}`}
                            src={getEyeCropUrl(candidate.path, face.eye_crop_box, 320)}
                            alt={tr("photoLibrary.eyeComparison", { filename: candidate.filename, cullLabel: cullLabel(face.label) })}
                            loading="lazy"
                          />
                        </div>
                      </div>
                    ))
                  ) : (
                    <div className="compare-eye-empty">
                      {ai && ai.focus_score > 0
                        ? tr("photoLibrary.subjectSharpnessNoCloseFace", { value: Math.round(ai.focus_score) })
                        : tr("photoLibrary.runAiCullingToCompareEyes")}
                    </div>
                  )}
                </div>

                {ai && <p className="cull-compare-reason">{recommendation(ai)}</p>}

                <footer className="cull-compare-actions">
                  <button
                    type="button"
                    className={`btn btn-xs ${entry.flag === "keep" ? "btn-glass-accent" : "btn-glass"}`}
                    onClick={() => onCull(candidate.path, { flag: entry.flag === "keep" ? "none" : "keep" })}
                  >
                    <Check size={12} aria-hidden="true" /> {tr("photoLibrary.pick")}
                  </button>
                  <button
                    type="button"
                    className={`btn btn-xs ${entry.flag === "reject" ? "btn-danger-soft" : "btn-glass"}`}
                    onClick={() => onCull(candidate.path, { flag: entry.flag === "reject" ? "none" : "reject" })}
                  >
                    <X size={12} aria-hidden="true" /> {tr("photoLibrary.reject")}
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
                      title={tr("photoLibrary.setBestManually")}
                    >
                      <Crown size={12} /> {tr("burstEyeMatrixView.setBest")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-xs btn-accent"
                    onClick={() => onEdit(candidate.path)}
                  >
                    {tr("burstEyeMatrixView.retouch")}
                  </button>
                </footer>
              </article>
            );
          })}
        </div>
      ) : effectiveViewMode === "burst" && visibleGroups.length > 0 ? (
        <div className="cull-burst-list" aria-label={tr("photoLibrary.burstGroups")}>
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
                    <strong>{cullLabel(group.label)}</strong>
                    <span className="burst-count-badge">{items.length} {photoUnit(items.length)}</span>
                    {group.is_burst && group.avg_score > 0 && (
                      <span className="burst-avg-badge">{tr("photoLibrary.avg")} {group.avg_score}</span>
                    )}
                  </button>
                  <span className="cull-burst-reason" title={cullReason(group.reason, group.reason_code ?? group.reason_codes?.[0])}>
                    {cullReason(group.reason, group.reason_code ?? group.reason_codes?.[0])}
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
                        <Columns2 size={12} /> {tr("photoLibrary.compare")}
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
                        <Grid2x2 size={12} /> {tr("photoLibrary.eyeMatrix")}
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

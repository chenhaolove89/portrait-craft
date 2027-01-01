import { locale, tr } from "../i18n";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MutableRefObject } from "react";
import type { WorkbenchMode } from "../components/WorkbenchPanels";
import { analyzeCulling, applyCullingStrategy } from "./client";
import {
  applyAiDecisions,
  buildEffectiveCullView,
  EMPTY_MANUAL_OVERRIDES,
  getCulling,
  loadCulling,
  mergePathsIntoBurstGroup,
  mergeUndoSnapshot,
  reconcilePendingAiDecisions,
  resolveCullAnalyzeTarget,
  restoreCullingSnapshot,
  splitPathFromBurstGroup,
  storeCulling,
  toCullingDecisionSnapshots,
  updateCulling,
} from "./culling";
import { batchFlagPhotos } from "./workflowPipeline";
import type { CullFilter, CullingPatch, LibraryViewMode, ManualCullOverrides } from "./culling";
import type { ImportScope } from "./delivery";
import type {
  CullAnalyzeReport,
  CullingDecisionSnapshot,
  CullStrategy,
  FolderInspection,
  PhotoCullAnalysis,
} from "../types/api";

export interface UseSmartCullingWorkflowParams {
  images: FolderInspection["images"] | undefined;
  inspectionFolder: string | undefined;
  importScope: ImportScope;
  inputDir: string;
  recursive: boolean;
  previewSource: string;
  initialCulling?: ReturnType<typeof loadCulling>;
  persistToGlobalStorage?: boolean;
  inspectionVersionRef: MutableRefObject<number>;
  restoredSnapshotScopeRef: MutableRefObject<boolean>;
  setPreviewPath: (path: string) => void;
  setMode: (mode: WorkbenchMode) => void;
  clearSelection: () => void;
  setEditorFeedback: (message: string | null) => void;
}

export function useSmartCullingWorkflow({
  images,
  inspectionFolder,
  importScope,
  inputDir,
  recursive,
  previewSource,
  initialCulling,
  persistToGlobalStorage = true,
  inspectionVersionRef,
  restoredSnapshotScopeRef,
  setPreviewPath,
  setMode,
  clearSelection,
  setEditorFeedback,
}: UseSmartCullingWorkflowParams) {
  const [culling, setCulling] = useState(() => initialCulling ?? loadCulling());
  const cullingRef = useRef(culling);
  cullingRef.current = culling;
  const [cullFilter, setCullFilter] = useState<CullFilter>("all");
  const [libraryViewMode, setLibraryViewMode] = useState<LibraryViewMode>("burst");
  const [cullReport, setCullReport] = useState<CullAnalyzeReport | null>(null);
  const [aiAnalyzing, setAiAnalyzing] = useState(false);
  const [aiProgress, setAiProgress] = useState<{
    completed: number;
    total: number;
    currentFile: string | null;
  } | null>(null);
  const [aiStrategy, setAiStrategy] = useState<CullStrategy>("best_per_burst");
  const [aiUndoSnapshot, setAiUndoSnapshot] = useState<Record<string, CullingDecisionSnapshot> | null>(null);
  const [manualOverrides, setManualOverrides] = useState<ManualCullOverrides>(EMPTY_MANUAL_OVERRIDES);
  const cullAbortRef = useRef<AbortController | null>(null);
  const cullingPersistenceErrorShown = useRef(false);

  const rawAiByPath = useMemo(() => {
    const map: Record<string, PhotoCullAnalysis> = {};
    for (const item of cullReport?.photos ?? []) {
      map[item.path] = item;
    }
    return map;
  }, [cullReport]);

  const {
    groups: effectiveGroups,
    aiByPath,
    manualBestPaths,
    dismissedPaths: dismissedAiPaths,
  } = useMemo(
    () =>
      buildEffectiveCullView(
        images ?? [],
        cullReport?.groups ?? [],
        rawAiByPath,
        manualOverrides,
      ),
    [locale(), images, cullReport, rawAiByPath, manualOverrides],
  );

  const resetAiCullState = useCallback((options?: { resetFilter?: boolean }) => {
    cullAbortRef.current?.abort();
    if (options?.resetFilter) setCullFilter("all");
    setCullReport(null);
    setAiUndoSnapshot(null);
    setManualOverrides(EMPTY_MANUAL_OVERRIDES);
  }, []);

  const handleCull = useCallback((path: string, patch: CullingPatch) => {
    setCulling((current) => updateCulling(current, path, patch));
  }, []);

  const handleRunAiCull = useCallback(async () => {
    if (!images?.length || aiAnalyzing) return;
    cullAbortRef.current?.abort();
    const controller = new AbortController();
    cullAbortRef.current = controller;
    const requestInspectionVersion = inspectionVersionRef.current;
    setAiAnalyzing(true);
    setAiProgress({ completed: 0, total: images.length, currentFile: images[0]?.filename ?? null });
    setEditorFeedback(null);
    try {
      const report = await analyzeCulling({
        ...resolveCullAnalyzeTarget({
          importScope,
          inspectionFolder,
          inputDir,
          recursive,
          paths: images.map((img) => img.path),
          constrainToPaths: restoredSnapshotScopeRef.current,
        }),
        signal: controller.signal,
        onProgress: (progress) => setAiProgress(progress),
      });
      if (controller.signal.aborted || requestInspectionVersion !== inspectionVersionRef.current) return;
      setCullReport(report);
      setManualOverrides(EMPTY_MANUAL_OVERRIDES);
      setLibraryViewMode((currentMode) => (currentMode === "grid" ? "burst" : currentMode));
      const bestChampion = report.photos.find((item) => item.burst_role === "recommended_best");
      if ((!previewSource || !report.photos.some((p) => p.path === previewSource)) && bestChampion) {
        setPreviewPath(bestChampion.path);
      }
      setEditorFeedback(
        tr("useSmartCullingWorkflow.aiCullingCompletePhotosInGroups", { total_photos: report.summary.total_photos, burst_groups: report.summary.burst_groups })
        + tr("useSmartCullingWorkflow.recommendedPicks", { recommended_keep: report.summary.recommended_keep })
        + (report.summary.closed_eye_count ? tr("useSmartCullingWorkflow.withClosedEyes", { closed_eye_count: report.summary.closed_eye_count }) : "")
        + (report.summary.blurry_count ? tr("useSmartCullingWorkflow.outOfFocus", { blurry_count: report.summary.blurry_count }) : ""),
      );
    } catch (error) {
      if (controller.signal.aborted || requestInspectionVersion !== inspectionVersionRef.current) return;
      setEditorFeedback(tr("useSmartCullingWorkflow.aiCullingFailed", { value: error instanceof Error ? error.message : tr("useSmartCullingWorkflow.checkThatTheBackendIsOnline") }));
    } finally {
      if (cullAbortRef.current === controller) {
        setAiAnalyzing(false);
        setAiProgress(null);
      }
    }
  }, [
    aiAnalyzing,
    images,
    importScope,
    inputDir,
    inspectionFolder,
    inspectionVersionRef,
    previewSource,
    recursive,
    restoredSnapshotScopeRef,
    setEditorFeedback,
    setPreviewPath,
  ]);

  const handleApplyAiStrategy = useCallback(async () => {
    const currentImagePaths = new Set((images ?? []).map((img) => img.path));
    const activeAnalyses = Object.values(aiByPath).filter(
      (p) => currentImagePaths.has(p.path) && (p.manual_best || !dismissedAiPaths.has(p.path)),
    );
    if (!activeAnalyses.length) {
      setEditorFeedback(tr("useSmartCullingWorkflow.noPhotosEligibleForAiDecisions"));
      return;
    }
    const requestInspectionVersion = inspectionVersionRef.current;
    const paths = activeAnalyses.map((p) => p.path);
    const currentSnapshots = toCullingDecisionSnapshots(cullingRef.current, paths);
    try {
      const applied = await applyCullingStrategy({
        analyses: activeAnalyses,
        strategy: aiStrategy,
        currentCulling: currentSnapshots,
        scoreThreshold: aiStrategy === "keep_above_score" ? 80 : 75,
        overwriteManual: false,
      });
      if (requestInspectionVersion !== inspectionVersionRef.current) {
        return;
      }
      const reconciled = reconcilePendingAiDecisions(
        cullingRef.current,
        currentSnapshots,
        applied.updated,
        applied.previous_snapshot,
      );
      setAiUndoSnapshot((current) => mergeUndoSnapshot(current, reconciled.safePrevious));
      const safeEntries = Object.values(reconciled.safeUpdates);
      if (safeEntries.length === 0) {
        setEditorFeedback(
          reconciled.skippedConcurrentCount > 0
            ? tr("useSmartCullingWorkflow.manualMarksChangedDuringTheOperation")
            : tr("useSmartCullingWorkflow.allEligiblePhotosWereAlreadyMarked"),
        );
        return;
      }
      setCulling((current) => {
        const inner = reconcilePendingAiDecisions(
          current,
          currentSnapshots,
          reconciled.safeUpdates,
          reconciled.safePrevious,
        );
        return applyAiDecisions(current, inner.safeUpdates);
      });
      const safeKept = safeEntries.filter((item) => item.flag === "keep").length;
      const safeRejected = safeEntries.filter((item) => item.flag === "reject").length;
      setEditorFeedback(
        tr("useSmartCullingWorkflow.appliedAiPicksKeptRejectedManual", { safeKept, safeRejected }),
      );
    } catch (error) {
      setEditorFeedback(tr("useSmartCullingWorkflow.couldNotApplyAiDecisions", { value: error instanceof Error ? error.message : tr("app.tryAgain") }));
    }
  }, [aiByPath, aiStrategy, dismissedAiPaths, images, inspectionVersionRef, setEditorFeedback]);

  const handleSetManualBest = useCallback((groupId: string, path: string) => {
    setManualOverrides((cur) => {
      const nextDismissed = { ...cur.dismissedAiPaths };
      delete nextDismissed[path];
      return {
        ...cur,
        dismissedAiPaths: nextDismissed,
        forcedBestByGroup: { ...cur.forcedBestByGroup, [groupId]: path },
      };
    });
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(tr("useSmartCullingWorkflow.markedAsTheBestInIts", { name }));
  }, [setEditorFeedback]);

  const handleDismissAi = useCallback((path: string) => {
    setManualOverrides((cur) => ({
      ...cur,
      dismissedAiPaths: { ...cur.dismissedAiPaths, [path]: true },
    }));
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(tr("useSmartCullingWorkflow.dismissedAiRecommendationsAndWarningsFor", { name }));
  }, [setEditorFeedback]);

  const handleRestoreAi = useCallback((path: string) => {
    setManualOverrides((cur) => {
      const next = { ...cur.dismissedAiPaths };
      delete next[path];
      return { ...cur, dismissedAiPaths: next };
    });
  }, []);

  const handleMergeSelectedToBurst = useCallback((pathsToMerge: ReadonlySet<string>) => {
    if (!images?.length || pathsToMerge.size < 2) return;
    const nextGroups = mergePathsIntoBurstGroup(images, effectiveGroups, aiByPath, pathsToMerge);
    setManualOverrides((cur) => ({ ...cur, customGroups: nextGroups }));
    setLibraryViewMode("burst");
    setEditorFeedback(tr("useSmartCullingWorkflow.groupedSelectedPhotosIntoOneBurst", { count: pathsToMerge.size }));
  }, [aiByPath, effectiveGroups, images, setEditorFeedback]);

  const handleSplitFromBurst = useCallback((path: string) => {
    if (!images?.length) return;
    const nextGroups = splitPathFromBurstGroup(images, effectiveGroups, aiByPath, path);
    setManualOverrides((cur) => ({ ...cur, customGroups: nextGroups }));
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(tr("useSmartCullingWorkflow.removedFromItsBurstGroup", { name }));
  }, [aiByPath, effectiveGroups, images, setEditorFeedback]);

  const handleResetManualGroups = useCallback(() => {
    setManualOverrides((cur) => ({ ...cur, customGroups: null, forcedBestByGroup: {} }));
    setEditorFeedback(tr("useSmartCullingWorkflow.resetManualGroupingAndRestoredAi"));
  }, [setEditorFeedback]);

  const handleUndoAiApply = useCallback(() => {
    if (!aiUndoSnapshot) return;
    setCulling((current) => restoreCullingSnapshot(current, aiUndoSnapshot));
    setAiUndoSnapshot(null);
    setEditorFeedback(tr("useSmartCullingWorkflow.undidAiMarksAndRestoredThe"));
  }, [aiUndoSnapshot, setEditorFeedback]);

  const handleSendKeptToEdit = useCallback((onFocusPhoto: (path: string) => void) => {
    const keptImages = (images ?? []).filter((img) => getCulling(culling, img.path).flag === "keep");
    if (!keptImages.length) {
      setEditorFeedback(tr("useSmartCullingWorkflow.pickAtLeastOnePhotoWith"));
      return;
    }
    clearSelection();
    const target = keptImages.find((img) => img.path === previewSource) ?? keptImages[0];
    onFocusPhoto(target.path);
    setMode("edit");
    setEditorFeedback(tr("useSmartCullingWorkflow.retouchQueueReadyPicksLibraryFilters", { count: keptImages.length }));
  }, [clearSelection, culling, images, previewSource, setEditorFeedback, setMode]);

  const handlePromoteAndEdit = useCallback((paths: Iterable<string>, onFocusPhoto: (path: string) => void) => {
    const list = Array.from(new Set(Array.from(paths).filter(Boolean)));
    if (!list.length) return;
    setCulling((current) => batchFlagPhotos(current, list, "keep"));
    clearSelection();
    onFocusPhoto(list[0]);
    setMode("edit");
    if (list.length > 1) {
      setEditorFeedback(tr("useSmartCullingWorkflow.addedSelectedPhotosToTheRetouch", { count: list.length }));
    }
  }, [clearSelection, setEditorFeedback, setMode]);

  const handleSendAllToEdit = useCallback((onFocusPhoto: (path: string) => void) => {
    const candidates = (images ?? []).filter((img) => getCulling(culling, img.path).flag !== "reject");
    if (!candidates.length) {
      setEditorFeedback(tr("useSmartCullingWorkflow.noEligiblePhotosTheLibraryIs"));
      return;
    }
    const paths = candidates.map((img) => img.path);
    setCulling((current) => batchFlagPhotos(current, paths, "keep"));
    clearSelection();
    const target = candidates.find((img) => img.path === previewSource) ?? candidates[0];
    onFocusPhoto(target.path);
    setMode("edit");
    setEditorFeedback(tr("useSmartCullingWorkflow.skippedCullingAndQueuedNonRejected", { count: candidates.length }));
  }, [clearSelection, culling, images, previewSource, setEditorFeedback, setMode]);

  const handleSendAiKeptToEdit = useCallback((onFocusPhoto: (path: string) => void) => {
    const aiKept = (images ?? []).filter((img) => {
      const a = aiByPath[img.path];
      return a && a.recommended_flag === "keep" && (a.manual_best || !dismissedAiPaths.has(img.path));
    });
    if (!aiKept.length) return;
    setCulling((current) => batchFlagPhotos(current, aiKept.map((i) => i.path), "keep"));
    clearSelection();
    onFocusPhoto(aiKept[0].path);
    setMode("edit");
    setEditorFeedback(tr("useSmartCullingWorkflow.acceptedAiPicksAndOpenedThe", { count: aiKept.length }));
  }, [aiByPath, clearSelection, dismissedAiPaths, images, setEditorFeedback, setMode]);

  const handleRemoveFromEditPool = useCallback((path: string, onFocusPhoto: (path: string) => void) => {
    if (!path) return;
    const remaining = (images ?? []).filter(
      (img) => img.path !== path && getCulling(culling, img.path).flag === "keep",
    );
    setCulling((current) => updateCulling(current, path, { flag: "none" }));
    if (path === previewSource && remaining.length > 0) {
      const idx = (images ?? []).findIndex((img) => img.path === path);
      const next = remaining.find((img) => (images ?? []).findIndex((x) => x.path === img.path) > idx) ?? remaining[0];
      onFocusPhoto(next.path);
    }
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(tr("useSmartCullingWorkflow.removedFromRetouchingTheOriginalRemains", { name }));
  }, [culling, images, previewSource, setEditorFeedback]);

  useEffect(() => () => {
    cullAbortRef.current?.abort();
  }, []);

  useEffect(() => {
    if (!persistToGlobalStorage) return;
    try {
      storeCulling(culling);
    } catch {
      if (!cullingPersistenceErrorShown.current) {
        cullingPersistenceErrorShown.current = true;
        setEditorFeedback(tr("useSmartCullingWorkflow.cullingDecisionsCouldNotBeSaved"));
      }
    }
  }, [culling, persistToGlobalStorage, setEditorFeedback]);

  return {
    culling,
    setCulling,
    cullFilter,
    setCullFilter,
    libraryViewMode,
    setLibraryViewMode,
    cullReport,
    aiAnalyzing,
    aiProgress,
    aiStrategy,
    setAiStrategy,
    aiUndoSnapshot,
    manualOverrides,
    cullAbortRef,
    aiByPath,
    effectiveGroups,
    manualBestPaths,
    dismissedAiPaths,
    resetAiCullState,
    handleCull,
    handleRunAiCull,
    handleApplyAiStrategy,
    handleSetManualBest,
    handleDismissAi,
    handleRestoreAi,
    handleMergeSelectedToBurst,
    handleSplitFromBurst,
    handleResetManualGroups,
    handleUndoAiApply,
    handleSendKeptToEdit,
    handlePromoteAndEdit,
    handleSendAllToEdit,
    handleSendAiKeptToEdit,
    handleRemoveFromEditPool,
  };
}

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
    [images, cullReport, rawAiByPath, manualOverrides],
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
        `AI 智能选片完成：共 ${report.summary.total_photos} 张分 ${report.summary.burst_groups} 组`
        + `，建议留片 ${report.summary.recommended_keep} 张`
        + (report.summary.closed_eye_count ? `，检出 ${report.summary.closed_eye_count} 张闭眼` : "")
        + (report.summary.blurry_count ? `，检出 ${report.summary.blurry_count} 张跑焦` : ""),
      );
    } catch (error) {
      if (controller.signal.aborted || requestInspectionVersion !== inspectionVersionRef.current) return;
      setEditorFeedback(`AI 智能选片失败：${error instanceof Error ? error.message : "请确认后端在线"}`);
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
      setEditorFeedback("当前没有可应用 AI 策略的照片（已取消 AI 推荐标签的照片将保持人工判断）。");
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
            ? "检测到您在采纳期间已手工修改相关照片，已完整保留您的最新标记。"
            : "当前所有可应用照片均已有标记，未覆盖现有结果（保留原“撤销 AI 标记”记录）。",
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
        `已采纳 AI 策略：保留 ${safeKept} 张 · 淘汰 ${safeRejected} 张（已自动保留您的手工标记，可点击“撤销 AI 标记”还原）`,
      );
    } catch (error) {
      setEditorFeedback(`采纳 AI 选片建议失败：${error instanceof Error ? error.message : "请重试"}`);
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
    setEditorFeedback(`已手工将 ${name} 设为组内最佳。`);
  }, [setEditorFeedback]);

  const handleDismissAi = useCallback((path: string) => {
    setManualOverrides((cur) => ({
      ...cur,
      dismissedAiPaths: { ...cur.dismissedAiPaths, [path]: true },
    }));
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(`已取消 ${name} 的 AI 推荐及警告标签。`);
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
    setEditorFeedback(`已将所选 ${pathsToMerge.size} 张照片手工合并为连拍组。`);
  }, [aiByPath, effectiveGroups, images, setEditorFeedback]);

  const handleSplitFromBurst = useCallback((path: string) => {
    if (!images?.length) return;
    const nextGroups = splitPathFromBurstGroup(images, effectiveGroups, aiByPath, path);
    setManualOverrides((cur) => ({ ...cur, customGroups: nextGroups }));
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(`已将 ${name} 从连拍组拆分为独立照片。`);
  }, [aiByPath, effectiveGroups, images, setEditorFeedback]);

  const handleResetManualGroups = useCallback(() => {
    setManualOverrides((cur) => ({ ...cur, customGroups: null, forcedBestByGroup: {} }));
    setEditorFeedback("已重置手工拆合，恢复 AI 自动连拍分组。");
  }, [setEditorFeedback]);

  const handleUndoAiApply = useCallback(() => {
    if (!aiUndoSnapshot) return;
    setCulling((current) => restoreCullingSnapshot(current, aiUndoSnapshot));
    setAiUndoSnapshot(null);
    setEditorFeedback("已撤销 AI 批量选片标记，恢复至采纳前状态。");
  }, [aiUndoSnapshot, setEditorFeedback]);

  const handleSendKeptToEdit = useCallback((onFocusPhoto: (path: string) => void) => {
    const keptImages = (images ?? []).filter((img) => getCulling(culling, img.path).flag === "keep");
    if (!keptImages.length) {
      setEditorFeedback("请先标记至少 1 张留片（按 P 键或一键采纳 AI 建议）。");
      return;
    }
    setCullFilter("keep");
    clearSelection();
    const target = keptImages.find((img) => img.path === previewSource) ?? keptImages[0];
    onFocusPhoto(target.path);
    setMode("edit");
    setEditorFeedback(`已将 ${keptImages.length} 张留片送入精修台胶片带。`);
  }, [clearSelection, culling, images, previewSource, setEditorFeedback, setMode]);

  useEffect(() => {
    if (!persistToGlobalStorage) return;
    try {
      storeCulling(culling);
    } catch {
      if (!cullingPersistenceErrorShown.current) {
        cullingPersistenceErrorShown.current = true;
        setEditorFeedback("Culling decisions could not be saved. Keep this window open and free some browser storage.");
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
  };
}

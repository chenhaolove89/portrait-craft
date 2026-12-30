import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { ArrowRight, Copy, Undo2, Upload, X } from "lucide-react";
import { AIModelCenterDialog } from "./components/AIModelCenterDialog";
import { AppSettingsDialog } from "./components/AppSettingsDialog";
import type { AppSettingsTab } from "./components/AppSettingsDialog";
import { MobileP2pDialog } from "./components/MobileP2pDialog";
import { CollaborationPanel } from "./components/CollaborationPanel";
import { DeliveryJobs } from "./components/DeliveryJobs";
import { DeliveryPanel } from "./components/DeliveryPanel";
import { EditQueueGate } from "./components/EditQueueGate";
import { Filmstrip } from "./components/Filmstrip";
import { PhotoLibrary } from "./components/PhotoLibrary";
import { DeepLinkInstallDialog } from "./components/DeepLinkInstallDialog";
import { ProjectVersionPanel } from "./components/ProjectVersionPanel";
import { RecipeSyncDialog } from "./components/RecipeSyncDialog";
import type { SyncRunOptions } from "./components/RecipeSyncDialog";
import { ShortcutsDialog } from "./components/ShortcutsDialog";
import {
  fetchMobileP2pStatus,
  fetchMobileTsnetStatus,
  isDesktopP2pSupported,
} from "./services/mobileP2pHost";
import { TetherPanel } from "./components/TetherPanel";
import { DeliveryInspector, GalleryInspector, WorkbenchHeader } from "./components/WorkbenchPanels";
import type { WorkbenchMode } from "./components/WorkbenchPanels";
import { RightAgentDrawer } from "./components/RightAgentDrawer";
import {
  analyzeAutoPilot,
  fetchAccelerationStatus,
  fetchAIModels,
  fetchHealth,
  fetchPresets,
  inspectFolder,
  inspectPaths,
  inspectSessionIdentitiesForSync,
  listJobs,
  previewEdits,
} from "./services/client";
import { isModelAvailableInEditor, summarizeModelDownloads } from "./services/aiModelStatus";
import type { AIDownloadSummary } from "./services/aiModelStatus";
import { useNeighborPrefetch } from "./services/useNeighborPrefetch";
import { usePreviewSemanticMask } from "./services/usePreviewSemanticMask";
import { needsBackendRetouchPreview } from "./services/retouchPreview";
import { usePreviewSliderDrag } from "./services/usePreviewSliderDrag";
import { filterLibrary, getCulling, updateCulling } from "./services/culling";
import { batchFlagPhotos, withPhotoCleanup, recipeForNewPhoto, resolveWorkflowCounts, selectEditPoolImages } from "./services/workflowPipeline";
import type { AgentEditProposal } from "./services/agentEdits";
import type { CullFilter, CullingState } from "./services/culling";
import type { DeliveryRule, ImportScope } from "./services/delivery";
import { useWorkbenchPersistence } from "./services/useWorkbenchPersistence";
import { FALLBACK_PRESETS } from "./services/fallbackPresets";
import { computeSlotBaselineRecipe, createEmptyPresetStack, reconcileManualEdit, reconcileStackForRecipeChange } from "./services/presetStack";
import { usePresetV2Stack, usePresetV2Thumbnails } from "./services/usePresetV2Stack";
import { changePhotoSelection } from "./services/photoSelection";
import type { PhotoSelection, SelectionModifiers } from "./services/photoSelection";
import { syncRecipeFields } from "./services/recipeSync";
import type { SyncField } from "./services/recipeSync";
import { normalizeFraming } from "./services/framing";
import { presetVirtualLights } from "./services/parameterRegistry";
import { createNeutralRecipe, defaultRelightSettings, fromPreset, localizePresetName } from "./services/recipes";
import {
  createVirtualCopy,
  deleteVirtualCopy,
  ensurePhotoVirtualCopies,
  loadVirtualCopies,
  renameVirtualCopy,
  reconcileVirtualCopyFromHistory,
  saveVirtualCopies,
  switchVirtualCopy,
} from "./services/virtualCopies";
import type { VirtualCopiesStore } from "./services/virtualCopies";
import {
  applyGlassMaterialToDocument,
  loadGlassMaterial,
  prefersReducedTransparency,
  resolveEffectiveGlassMaterial,
  storeGlassMaterial,
} from "./services/glassMaterial";
import type { GlassMaterialMode } from "./services/glassMaterial";
import { maskForTool } from "./services/manualRepair";
import { useManualCanvasTools } from "./services/useManualCanvasTools";
import { useSmartCullingWorkflow } from "./services/useSmartCullingWorkflow";
import { useTetherAndDeliveryJobs } from "./services/useTetherAndDeliveryJobs";
import { useWorkbenchShortcuts } from "./services/useWorkbenchShortcuts";
import { isPreviewMaskPending, mergeRoiPreviewMetadata } from "./services/viewport";
import type { ZoomMode } from "./services/viewport";
import type { SoftProofMode } from "./services/softProof";
import { useSharedWorkspace } from "./services/useSharedWorkspace";
import { useEditHistory } from "./services/useEditHistory";
import { resolveWorkspaceRestoreAction, selectInspectedPreview } from "./services/workspace";
import type { PersistedWorkspace } from "./services/workspace";
import {
  inspectionFromSnapshot,
  mergeProjectCulling,
  mergeProjectHistories,
  projectPathKey,
  snapshotRestoreScope,
} from "./services/projectSnapshots";
import type { ProjectRestoreResult, ProjectStatus, ProjectSummary, ProjectWorkspacePhoto, ProjectWorkspaceUpdateRequest } from "./types/project";
import type {
  AccelerationStatus,
  AIModelSpec,
  ComputeMode,
  DeliveryItem,
  EditPreview,
  EditSettings,
  FaceDiagnostic,
  FaceRegion,
  FolderInspection,
  FreqSepSoloView,
  Framing,
  HealthReport,
  PresetConfig,
  PresetStackState,
  PreviewCropRect,
  RelightSettings,
  SessionFaceIdentity,
  SourcePoint,
  WorkbenchRecipe,
} from "./types/api";

const loadEditPanels = () => import("./components/editPanels");
const CenterViewport = lazy(async () => ({ default: (await loadEditPanels()).CenterViewport }));
const EditWorkbench = lazy(async () => ({ default: (await loadEditPanels()).EditWorkbench }));
const PresetStackPanel = lazy(async () => ({ default: (await loadEditPanels()).PresetStackPanel }));
const ColorMatchPanel = lazy(async () => ({ default: (await loadEditPanels()).ColorMatchPanel }));

interface RenderedPreview {
  clothingRequested?: boolean;
  modelKey: string;
  path: string;
  key: string;
  manualKey: string;
  framing: Framing;
}

function recipeRenderKey(recipe: WorkbenchRecipe): string {
  const { preset, strength_overrides, adjustments, face_edits, color_match } = recipe;
  return JSON.stringify([preset, strength_overrides, adjustments, face_edits, color_match]);
}

function cleanFolderPath(path: string): string {
  return path.trim().replace(/^"(.*)"$/, "$1");
}

function manualRenderKey(recipe: WorkbenchRecipe): string {
  const { repairs, mask_corrections, dodge_burn_strokes, frequency_separation, local_adjustments, liquify_strokes, liquify_freeze_strokes } = recipe.adjustments;
  return JSON.stringify([repairs, mask_corrections, dodge_burn_strokes, frequency_separation, local_adjustments, liquify_strokes, liquify_freeze_strokes]);
}

interface AppProps {
  initialWorkspace: PersistedWorkspace | null;
  workspaceError: string | null;
  activeProject?: ProjectSummary | null;
  initialProjectCulling?: CullingState;
  projectOfflinePaths?: string[];
  existingProjectPhotos?: Record<string, ProjectWorkspacePhoto>;
  onPersistProjectWorkspace?: (payload: ProjectWorkspaceUpdateRequest) => void;
  onBackToProjectHub?: () => void;
  onOpenProjectSettings?: () => void;
  onChangeProjectStatus?: (status: ProjectStatus) => void;
  onProjectUpdated?: (project: ProjectSummary) => void;
  initialAssistantOpen?: boolean;
}

export function App({
  initialWorkspace, workspaceError, activeProject = null, initialProjectCulling,
  projectOfflinePaths = [], existingProjectPhotos, onPersistProjectWorkspace, onBackToProjectHub, onOpenProjectSettings,
  onProjectUpdated, initialAssistantOpen,
}: AppProps) {
  const [initialRecipe] = useState(() => {
    const key = initialWorkspace?.preview_path || "__workspace__";
    const history = initialWorkspace?.histories[key];
    return history?.entries[history.index]?.recipe ?? initialWorkspace?.active_recipe ?? fromPreset(
      FALLBACK_PRESETS.find((preset) => preset.name === "natural_family") ?? FALLBACK_PRESETS[0],
    );
  });
  const [inputDir, setInputDir] = useState(initialWorkspace?.input_dir ?? "");
  const [outputDir, setOutputDir] = useState(initialWorkspace?.output_dir ?? "");
  const prevProjectOutputDirRef = useRef(activeProject?.output_dir);
  useEffect(() => {
    const nextOutput = activeProject?.output_dir;
    if (nextOutput !== prevProjectOutputDirRef.current) {
      prevProjectOutputDirRef.current = nextOutput;
      if (typeof nextOutput === "string") {
        setOutputDir(nextOutput);
      }
    }
  }, [activeProject?.output_dir]);
  const [mode, setMode] = useState<WorkbenchMode>("library");
  // Keep panel state (zoom, selected tool, scroll) across later mode switches.
  const [editorOpened, setEditorOpened] = useState(false);
  useEffect(() => { if (mode === "edit") setEditorOpened(true); }, [mode]);
  const mountEditor = mode === "edit" || editorOpened;
  const [assistantOpen, setAssistantOpen] = useState(Boolean(initialAssistantOpen));
  const [appSettingsOpen, setAppSettingsOpen] = useState(false);
  const [appSettingsTab, setAppSettingsTab] = useState<AppSettingsTab>("general");
  const [livePreview, setLivePreview] = useState(true);
  const [inspecting, setInspecting] = useState(false);
  const [recursive, setRecursive] = useState(() => Boolean(initialWorkspace?.recursive));
  const [importScope, setImportScope] = useState<ImportScope>(
    () => (initialWorkspace?.import_scope === "paths" && initialWorkspace.imported_paths?.length ? "paths" : "folder"),
  );
  const [importedPaths, setImportedPaths] = useState<string[]>(
    () => (initialWorkspace?.import_scope === "paths" ? (initialWorkspace.imported_paths ?? []) : []),
  );
  const [computeMode, setComputeMode] = useState<ComputeMode>(initialWorkspace?.compute_mode || "local");
  const [presets, setPresets] = useState<PresetConfig[]>(FALLBACK_PRESETS);
  const [inspection, setInspection] = useState<FolderInspection | null>(null);
  const activeInspectionFolderRef = useRef("");
  const restoredSnapshotScopeRef = useRef(false);
  activeInspectionFolderRef.current = inspection?.folder ?? "";
  const [selection, setSelection] = useState<PhotoSelection | null>(null);
  const [syncScope, setSyncScope] = useState<{ sourcePath: string; targets: string[] } | null>(null);
  const [syncBusy, setSyncBusy] = useState(false);
  const [sessionToneConsistency, setSessionToneConsistency] = useState(false);
  const [sessionExposureWbSync, setSessionExposureWbSync] = useState(false);
  const [deliveryRule, setDeliveryRule] = useState<DeliveryRule>("keep");
  const [health, setHealth] = useState<HealthReport | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [editorFeedback, setEditorFeedback] = useState<string | null>(workspaceError);
  const [previewPath, setPreviewPath] = useState(initialWorkspace?.preview_path || "");
  const [editPreview, setEditPreview] = useState<EditPreview | null>(null);
  const [fitPreview, setFitPreview] = useState<EditPreview | null>(null);
  const [renderedRecipeState, setRenderedRecipeState] = useState<{
    path: string;
    recipe: WorkbenchRecipe;
  } | null>(null);
  const [agentPreview, setAgentPreview] = useState<{
    id: string;
    baseRecipe: WorkbenchRecipe;
    preview: EditPreview;
  } | null>(null);
  const [showClothingMask, setShowClothingMask] = useState(false);
  const [clothingPanelActive, setClothingPanelActive] = useState(false);
  const [zoomMode, setZoomMode] = useState<ZoomMode>("fit");
  const [holdingBefore, setHoldingBefore] = useState(false);
  const [panKeyActive, setPanKeyActive] = useState(false);
  const [filmstripCollapsed, setFilmstripCollapsed] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [aiModelCenterOpen, setAiModelCenterOpen] = useState(false);
  const [mobileP2pOpen, setMobileP2pOpen] = useState(false);
  const [mobileP2pActive, setMobileP2pActive] = useState(false);

  useEffect(() => {
    if (!isDesktopP2pSupported()) return;
    let cancelled = false;
    void Promise.allSettled([fetchMobileTsnetStatus(), fetchMobileP2pStatus()])
      .then(([tsRes, irohRes]) => {
        if (cancelled) return;
        const tsOn = tsRes.status === "fulfilled" && tsRes.value.running && tsRes.value.backendState === "Running";
        const irohOn = irohRes.status === "fulfilled" && irohRes.value.running;
        setMobileP2pActive(tsOn || irohOn);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);
  const [acceleration, setAcceleration] = useState<AccelerationStatus | null>(null);
  const [aiModels, setAiModels] = useState<AIModelSpec[]>([]);
  const [aiDownloadSummary, setAiDownloadSummary] = useState<AIDownloadSummary | null>(null);
  const prevBgActiveDownloadsRef = useRef(0);
  const [glassMaterial, setGlassMaterial] = useState<GlassMaterialMode>(() => loadGlassMaterial());
  const [reducedTransparency, setReducedTransparency] = useState<boolean>(() => prefersReducedTransparency());
  const [draggingWindow, setDraggingWindow] = useState(false);
  const [clippingWarning, setClippingWarning] = useState(false);
  const [softProofMode, setSoftProofMode] = useState<SoftProofMode>("off");
  const [gamutWarning, setGamutWarning] = useState(false);
  const [referencePath, setReferencePath] = useState<string | null>(null);
  const [virtualCopiesStore, setVirtualCopiesStore] = useState<VirtualCopiesStore>(() => loadVirtualCopies(activeProject?.project_id));
  const [faceRegions, setFaceRegions] = useState<FaceRegion[]>([]);
  const [faceDiagnostics, setFaceDiagnostics] = useState<FaceDiagnostic[]>([]);
  const [bodyFaceIndices, setBodyFaceIndices] = useState<Array<number | null>>([]);
  const [selectedFace, setSelectedFace] = useState<number | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const previewVersion = useRef(0);
  const renderedPreview = useRef<RenderedPreview | null>(null);
  const requestedPreview = useRef<string | null>(null);
  const previewAbortRef = useRef<AbortController | null>(null);
  const roiAbortRef = useRef<AbortController | null>(null);
  const syncAbortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      previewVersion.current += 1;
      previewAbortRef.current?.abort();
      previewAbortRef.current = null;
      roiAbortRef.current?.abort();
      roiAbortRef.current = null;
      syncAbortRef.current?.abort();
      syncAbortRef.current = null;
    };
  }, []);
  const inspectionVersion = useRef(0);
  const activeInspection = useRef<number | null>(null);
  const copiedRecipeRef = useRef<WorkbenchRecipe | null>(null);
  const persistenceErrorShown = useRef(false);
  const persistenceTrimShown = useRef(false);
  const previewSource = previewPath;
  const [autoPilotBusy, setAutoPilotBusy] = useState(false);
  const [relightGizmoVisible, setRelightGizmoVisible] = useState(false);
  const images = inspection?.images;
  const clearSelection = useCallback(() => setSelection(null), []);
  const discardPreviewRef = useRef<() => void>(() => {});
  const setPreviewPathWithDiscard = useCallback((path: string) => {
    setPreviewPath(path);
    discardPreviewRef.current();
  }, []);
  const {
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
  } = useSmartCullingWorkflow({
    images,
    inspectionFolder: inspection?.folder,
    importScope,
    inputDir,
    recursive,
    previewSource,
    initialCulling: initialProjectCulling,
    persistToGlobalStorage: !activeProject,
    inspectionVersionRef: inspectionVersion,
    restoredSnapshotScopeRef,
    setPreviewPath: setPreviewPathWithDiscard,
    setMode,
    clearSelection,
    setEditorFeedback,
  });
  const libraryVisibleImages = useMemo(
    () => filterLibrary(images ?? [], culling, cullFilter, aiByPath),
    [images, culling, cullFilter, aiByPath],
  );
  const editPoolImages = useMemo(
    () => selectEditPoolImages(images ?? [], culling),
    [images, culling],
  );
  const filmstrip = mode === "edit" ? editPoolImages : libraryVisibleImages;
  const visiblePaths = useMemo(() => filmstrip.map((image) => image.path), [filmstrip]);
  const editPoolEmptyGate = mode === "edit" && (images?.length ?? 0) > 0 && editPoolImages.length === 0;
  const selectedPaths = useMemo(() => {
    const picked = new Set(selection?.paths ?? [previewSource]);
    return new Set(visiblePaths.filter((path) => picked.has(path)));
  }, [previewSource, selection, visiblePaths]);
  const [deliverySelection, setDeliverySelection] = useState<ReadonlySet<string>>(new Set());
  const enterDelivery = (paths: ReadonlySet<string> = selectedPaths) => {
    setDeliverySelection(paths);
    setMode("delivery");
  };
  const fallbackRecipeRef = useRef({ path: previewSource, recipe: initialRecipe });
  const fallback = fallbackRecipeRef.current;
  const activeVirtualCopyIdRef = useRef<string | undefined>(undefined);
  const {
    recipe, presetStack, committedRecipe, committedPresetStack, isTrialActive, setTrialPreview, clearTrialPreview,
    histories, historyEntries, historyIndex, canUndo, canRedo, commit, undo, redo, jump, replaceHistories,
    lastSync, syncNotice, syncSelected, undoLastSync,
  } = useEditHistory(previewSource, fallback.path === previewSource ? fallback.recipe : recipeForNewPhoto(fallback.recipe),
    initialWorkspace?.histories ?? {}, initialWorkspace?.last_sync, activeVirtualCopyIdRef);
  fallbackRecipeRef.current = { path: previewSource, recipe: committedRecipe };
  const historiesRef = useRef(histories);
  historiesRef.current = histories;
  const cullingRef = useRef(culling);
  cullingRef.current = culling;

  const commitOrTrial = useCallback((
    updated: WorkbenchRecipe,
    label = "Adjustments",
    coalesce = true,
    nextStack?: PresetStackState,
  ) => {
    if (isTrialActive) {
      const trialNextStack = nextStack ?? reconcileStackForRecipeChange(recipe, updated, presetStack);
      setTrialPreview(updated, trialNextStack, label);
      return;
    }
    commit(updated, label, coalesce, nextStack);
  }, [commit, isTrialActive, presetStack, recipe, setTrialPreview]);

  const {
    brushFocusRequest,
    setBrushFocusRequest,
    localEditorState,
    setLocalEditorState,
    updateLocalEditorState,
    handleLocalStroke,
    handleLocalUpdateLayer,
    handlePickRangeColor,
    repairEditor,
    setRepairEditor,
    updateRepairEditor,
    handleRepairStroke,
    undoRepairStroke,
    clearRepairStrokes,
    cropMode,
    setCropMode,
    draftFraming,
    setDraftFraming,
    enterCropMode,
    confirmCropMode,
    cancelCropMode,
    resetDraftCrop,
    liquifyState,
    setLiquifyState,
    updateLiquifyState,
    handleLiquifyStroke,
    handleFreezeStroke,
    handleUndoLiquify,
    handleUndoFreeze,
    handleClearLiquify,
    handleClearFreeze,
    dodgeBurnState,
    setDodgeBurnState,
    updateDodgeBurnState,
    handleDodgeBurnStroke,
    handleUndoDodgeBurn,
    handleClearDodgeBurn,
    freqSepState,
    setFreqSepState,
    updateFreqSepState,
    handleUpdateFreqSepConfig,
    handleFreqSepLowStroke,
    handleFreqSepHighStroke,
    handleUndoFreqSepLow,
    handleUndoFreqSepHigh,
    handleClearFreqSep,
    wbEyedropperActive,
    setWbEyedropperActive,
    handleSampleWhiteBalance,
    handleQuickToolAction,
    deactivateInteractiveTools,
    resetTransientCanvasTools,
    resetCanvasToolsOnPhotoChange,
  } = useManualCanvasTools({
    recipe,
    previewSource,
    commit: commitOrTrial,
    setZoomMode,
    setEditorFeedback,
  });

  const prefetchSchedulerRef = useRef<{ cancelAll: () => void; markWarmed: (path: string) => void; clearCache: () => void } | null>(null);
  const agentPreviewInFlightRef = useRef(false);
  const [agentPreviewInFlight, setAgentPreviewInFlight] = useState(false);

  const discardPreview = useCallback(() => {
    prefetchSchedulerRef.current?.cancelAll();
    previewVersion.current += 1;
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    agentPreviewInFlightRef.current = false;
    setAgentPreviewInFlight(false);
    roiAbortRef.current?.abort();
    roiAbortRef.current = null;
    renderedPreview.current = null;
    requestedPreview.current = null;
    setPreviewBusy(false);
    setPreviewError(null);
    setEditPreview(null);
    setFitPreview(null);
    setRenderedRecipeState(null);
    setAgentPreview(null);
    setShowClothingMask(false);
    setZoomMode("fit");
    resetTransientCanvasTools();
  }, [resetTransientCanvasTools]);
  discardPreviewRef.current = discardPreview;

  useEffect(() => {
    if ((mode !== "library" && mode !== "edit") || !visiblePaths.length) return;
    if (!visiblePaths.includes(previewSource)) {
      setPreviewPath(visiblePaths[0]);
      discardPreview();
    }
  }, [discardPreview, mode, previewSource, visiblePaths]);

  const handleAutoAdvanceCapture = useCallback((path: string) => {
    prefetchSchedulerRef.current?.cancelAll();
    setCulling((current) => batchFlagPhotos(current, [path], "keep"));
    setPreviewPath(path);
    discardPreview();
    setMode("edit");
  }, [discardPreview, setCulling]);

  const activeProjectDirs = useMemo(() => {
    if (!activeProject) return null;
    return [
      activeProject.input_dir,
      activeProject.output_dir,
      ...(activeProject.source_dirs ?? []),
    ].filter((dir): dir is string => Boolean(dir && dir.trim()));
  }, [activeProject]);

  const {
    jobs,
    setActiveJobId,
    activeJob,
    pendingJobs,
    isSubmitting,
    deliveryVerification,
    setDeliveryVerification,
    tetherSession,
    tetherStarting,
    tetherLiveConfig,
    lastTetherCapture,
    hydrateLoadedJobs,
    handleStartTether,
    handleUpdateTetherLiveConfig,
    handleStopTether,
    handleRunBatch,
    handleDelivery,
    handleVerifyDelivery,
    handleCancelJob,
    handleRetryJob,
    handleOpenInPhotoCraft,
  } = useTetherAndDeliveryJobs({
    inputDir,
    outputDir,
    activeProjectDirs,
    importScope,
    recursive,
    images,
    recipe: committedRecipe,
    presets,
    computeMode,
    sessionToneConsistency,
    sessionExposureWbSync,
    inspectionVersionRef: inspectionVersion,
    activeInspectionFolderRef,
    restoredSnapshotScopeRef,
    cullAbortRef,
    onResetAiCullForSwitch: () => {
      prefetchSchedulerRef.current?.clearCache();
      resetAiCullState();
    },
    setImportScope,
    setImportedPaths,
    setInputDir,
    setRecursive,
    setInspection,
    setPreviewPath,
    discardPreview,
    replaceHistories,
    onAutoAdvanceCapture: handleAutoAdvanceCapture,
    onCapturePrefetchWarmed: (path) => prefetchSchedulerRef.current?.markWarmed(path),
    setEditorFeedback,
  });

  const refreshHealth = useCallback(async (): Promise<boolean> => {
    try {
      const report = await fetchHealth();
      setHealth(report);
      setHealthError(null);
      return true;
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : "Backend unavailable");
      return false;
    }
  }, []);

  const hydrateContextRef = useRef({ commit, initialWorkspace, preset: recipe.preset });
  hydrateContextRef.current = { commit, initialWorkspace, preset: recipe.preset };

  const cancelPrefetch = useCallback(() => {
    prefetchSchedulerRef.current?.cancelAll();
  }, []);

  const presetV2 = usePresetV2Stack({
    recipe, activeStack: presetStack, committedRecipe, committedStack: committedPresetStack, isTrialActive,
    onSetTrialPreview: setTrialPreview, onClearTrialPreview: clearTrialPreview,
    onCancelPrefetch: cancelPrefetch, onCommitRecipe: commit, onNotice: setEditorFeedback,
  });

  const hydrateBackendData = useCallback(() => {
    void fetchPresets()
      .then((loaded) => {
        if (loaded.length > 0) {
          setPresets(loaded);
          const ctx = hydrateContextRef.current;
          if (!ctx.initialWorkspace && !loaded.some((preset) => preset.name === ctx.preset)) {
            ctx.commit(fromPreset(loaded[0]), `预设：${localizePresetName(loaded[0].name, loaded[0].display_name)}`);
          }
        }
      })
      .catch(() => {
        // retain fallback preset metadata while offline
      });
    presetV2.hydratePresetsV2();
    void listJobs()
      .then((loadedJobs) => {
        hydrateLoadedJobs(loadedJobs);
      })
      .catch(() => {
        // ignore initial offline state
      });
    void fetchAIModels()
      .then((res) => {
        const visibleModels = res.models.filter(isModelAvailableInEditor);
        setAcceleration(res.acceleration);
        setAiModels(visibleModels);
        const summary = summarizeModelDownloads(visibleModels);
        prevBgActiveDownloadsRef.current = summary.activeCount;
        setAiDownloadSummary(summary);
      })
      .catch(() => {
        void fetchAccelerationStatus()
          .then((status) => setAcceleration(status))
          .catch(() => {
            // ignore offline acceleration probe
          });
      });
  }, [hydrateLoadedJobs, presetV2.hydratePresetsV2]);

  useEffect(() => {
    if (aiModelCenterOpen || (aiDownloadSummary?.activeCount ?? 0) === 0) return undefined;
    let cancelled = false;
    let timer: number | null = null;
    const poll = async () => {
      try {
        const res = await fetchAIModels();
        if (cancelled) return;
        const visibleModels = res.models.filter(isModelAvailableInEditor);
        setAcceleration(res.acceleration);
        setAiModels(visibleModels);
        const summary = summarizeModelDownloads(visibleModels);
        const prevCount = prevBgActiveDownloadsRef.current;
        prevBgActiveDownloadsRef.current = summary.activeCount;
        setAiDownloadSummary(summary);
        if (prevCount > 0 && summary.activeCount === 0) {
          if (summary.failedCount > 0) {
            setEditorFeedback(
              `有 ${summary.failedCount} 个 AI 模型下载失败，点击右上角「AI 模型中心」可切国内镜像重试。`,
            );
          } else {
            setEditorFeedback("后台 AI 模型已下载完成并自动生效，当前预览已同步更新。");
          }
        }
      } catch {
        // ignore transient poll errors
      } finally {
        if (!cancelled) {
          timer = window.setTimeout(() => {
            void poll();
          }, 1500);
        }
      }
    };
    timer = window.setTimeout(() => {
      void poll();
    }, 1500);
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [aiModelCenterOpen, aiDownloadSummary?.activeCount]);

  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    let attempts = 0;

    const probe = async () => {
      const ok = await refreshHealth();
      if (!active) return;
      if (ok) {
        hydrateBackendData();
        return;
      }
      attempts += 1;
      const delay = attempts <= 25 ? 1200 : 5000;
      timer = window.setTimeout(() => {
        if (active) void probe();
      }, delay);
    };

    void probe();

    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [hydrateBackendData, refreshHealth]);

  const handleSharedChange = useCallback((path: string) => {
    if (path === previewSource) {
      clearTrialPreview();
      discardPreview();
    }
  }, [clearTrialPreview, discardPreview, previewSource]);
  const collaboration = useSharedWorkspace({
    imagePaths: inspection?.images.map((image) => image.path) ?? [],
    previewPath: previewSource,
    fallbackRecipe: committedRecipe,
    histories,
    culling,
    replaceHistories,
    onCulling: setCulling,
    onRemoteChange: handleSharedChange,
  });

  const changeRecipe = useCallback((updated: WorkbenchRecipe, label = "调节") => {
    prefetchSchedulerRef.current?.cancelAll();
    if (isTrialActive) {
      setTrialPreview(updated, reconcileManualEdit(recipe, updated, presetStack), label);
      return;
    }
    const nextStack = presetV2.computeReconciledStack(recipe, updated);
    commit(updated, label, true, nextStack);
  }, [commit, isTrialActive, presetStack, presetV2.computeReconciledStack, recipe, setTrialPreview]);

  const changeCommittedRecipe = useCallback((updated: WorkbenchRecipe, label = "导出设置") => {
    prefetchSchedulerRef.current?.cancelAll();
    const nextStack = presetV2.computeReconciledStack(committedRecipe, updated);
    commit(updated, label, true, nextStack);
  }, [commit, committedRecipe, presetV2.computeReconciledStack]);

  const changeLocalSettings = useCallback((settings: EditSettings, label = "Local adjustment") => {
    prefetchSchedulerRef.current?.cancelAll();
    const updated = { ...recipe, adjustments: settings };
    if (isTrialActive) {
      setTrialPreview(updated, reconcileManualEdit(recipe, updated, presetStack), label);
      return;
    }
    const nextStack = presetV2.computeReconciledStack(recipe, updated);
    commit(updated, label, true, nextStack);
  }, [commit, isTrialActive, presetStack, presetV2.computeReconciledStack, recipe, setTrialPreview]);

  const effectiveGlassMaterial = resolveEffectiveGlassMaterial(glassMaterial, reducedTransparency);

  useEffect(() => {
    applyGlassMaterialToDocument(effectiveGlassMaterial, reducedTransparency);
  }, [effectiveGlassMaterial, reducedTransparency]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-reduced-transparency: reduce)");
    const update = () => setReducedTransparency(mq.matches);
    update();
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", update);
      return () => mq.removeEventListener("change", update);
    }
    return undefined;
  }, []);

  const handleChangeGlassMaterial = useCallback((nextMode: GlassMaterialMode) => {
    setGlassMaterial(nextMode);
    storeGlassMaterial(nextMode);
  }, []);

  const selectPreset = (name: string) => {
    const selected = presets.find((preset) => preset.name === name);
    if (selected) {
      commit(
        withPhotoCleanup(fromPreset(selected), committedRecipe),
        `预设：${localizePresetName(selected.name, selected.display_name)}`,
        false,
        createEmptyPresetStack(),
      );
    }
  };

  const focusPhoto = (path: string) => {
    if (path === previewSource) return;
    setPreviewPath(path);
    discardPreview();
  };

  const selectPhoto = (path: string, modifiers: SelectionModifiers) => {
    if (!modifiers.ctrlKey && !modifiers.metaKey && !modifiers.shiftKey) {
      setSelection(null);
      focusPhoto(path);
    } else {
      setSelection((current) => changePhotoSelection(current, previewSource, path, visiblePaths, modifiers));
    }
  };

  const changeFilter = (filter: CullFilter) => {
    setCullFilter(filter);
    setSelection(null);
  };

  const editPhoto = (path: string) => {
    handlePromoteAndEdit([path], focusPhoto);
  };

  const handleInspect = useCallback(async (folder: string, includeSubfolders: boolean) => {
    const path = cleanFolderPath(folder);
    if (!path) return;
    const requestId = ++inspectionVersion.current;
    syncAbortRef.current?.abort();
    syncAbortRef.current = null;
    activeInspection.current = requestId;
    setInspecting(true);
    setEditorFeedback(null);
    try {
      const res = await inspectFolder(path, includeSubfolders);
      if (requestId !== inspectionVersion.current) return;
      if (!res.exists) {
        setEditorFeedback("找不到照片文件夹，请检查路径。");
        return;
      }
      setInputDir(res.folder);
      setRecursive(includeSubfolders);
      setImportScope("folder");
      setImportedPaths([]);
      restoredSnapshotScopeRef.current = false;
      setInspection(res);
      resetAiCullState({ resetFilter: true });
      setSelection(null);
      setSyncScope(null);
      const preserveRestored = restoredPreviewPending.current;
      restoredPreviewPending.current = false;
      setPreviewPath((current) => selectInspectedPreview(
        current, res.images.map((image) => image.path), preserveRestored,
      ));
      discardPreview();
    } catch (err) {
      if (requestId === inspectionVersion.current) {
        setEditorFeedback(err instanceof Error ? err.message : "无法载入照片文件夹。");
      }
    } finally {
      if (activeInspection.current === requestId) setInspecting(false);
    }
  }, [discardPreview, resetAiCullState]);

  const handleInspectPaths = useCallback(async (
    rawPaths: string[],
    options?: { restoring?: boolean; preservedOfflinePaths?: string[] },
  ) => {
    const cleaned = Array.from(new Set(rawPaths.map((p) => cleanFolderPath(p)).filter(Boolean)));
    if (!cleaned.length) return;
    const requestId = ++inspectionVersion.current;
    syncAbortRef.current?.abort();
    syncAbortRef.current = null;
    activeInspection.current = requestId;
    setInspecting(true);
    setEditorFeedback(null);
    try {
      const res = await inspectPaths(cleaned, false, Boolean(options?.restoring));
      if (requestId !== inspectionVersion.current) return;
      if (!res.images.length) {
        setEditorFeedback("未在传入路径中找到受支持的人像照片。");
        return;
      }
      const singleDroppedFolder =
        !options?.restoring &&
        cleaned.length === 1 &&
        Boolean(res.folder) &&
        projectPathKey(cleaned[0]) === projectPathKey(res.folder);
      setInputDir(res.folder);
      setRecursive(false);
      if (singleDroppedFolder) {
        setImportScope("folder");
        setImportedPaths([]);
      } else {
        setImportScope("paths");
        const resolvedPaths: string[] = [];
        const seenKeys = new Set<string>();
        for (const candidate of [
          ...res.images.map((image) => image.path),
          ...(options?.preservedOfflinePaths ?? []),
        ]) {
          const normalized = cleanFolderPath(candidate);
          if (!normalized) continue;
          const key = projectPathKey(normalized);
          if (seenKeys.has(key)) continue;
          seenKeys.add(key);
          resolvedPaths.push(normalized);
        }
        setImportedPaths(resolvedPaths);
      }
      restoredSnapshotScopeRef.current = false;
      setInspection(res);
      resetAiCullState({ resetFilter: true });
      setSelection(null);
      setSyncScope(null);
      const preserveRestored = Boolean(options?.restoring) && restoredPreviewPending.current;
      restoredPreviewPending.current = false;
      setPreviewPath((current) => selectInspectedPreview(
        current, res.images.map((image) => image.path), preserveRestored,
      ));
      discardPreview();
      if (!options?.restoring && res.images.length <= 2) {
        setCulling((current) => batchFlagPhotos(current, res.images.map((img) => img.path), "keep"));
        setMode("edit");
      }
    } catch (err) {
      if (requestId === inspectionVersion.current) {
        setEditorFeedback(err instanceof Error ? err.message : "无法载入所选照片或文件夹。");
      }
    } finally {
      if (activeInspection.current === requestId) setInspecting(false);
    }
  }, [discardPreview, resetAiCullState]);

  useEffect(() => {
    if (!isTauri()) return;
    let active = true;
    let unlisten: (() => void) | undefined;
    void import("@tauri-apps/api/webview")
      .then(async ({ getCurrentWebview }) => {
        if (!active) return;
        const stop = await getCurrentWebview().onDragDropEvent((event) => {
          if (!active) return;
          if (event.payload.type === "enter" || event.payload.type === "over") {
            setDraggingWindow(true);
          } else if (event.payload.type === "leave") {
            setDraggingWindow(false);
          } else if (event.payload.type === "drop") {
            setDraggingWindow(false);
            if (event.payload.paths.length) {
              void handleInspectPaths(event.payload.paths);
            }
          }
        });
        if (active) unlisten = stop;
        else stop();
      })
      .catch(() => {
        // Ignore in non-Tauri web runtime
      });
    return () => {
      active = false;
      unlisten?.();
    };
  }, [handleInspectPaths]);

  const restoredInputDir = useRef(false);
  const restoredPreviewPending = useRef(Boolean(initialWorkspace?.preview_path));
  useEffect(() => {
    if (restoredInputDir.current) return;
    const action = resolveWorkspaceRestoreAction(initialWorkspace);
    if (action.kind === "none") return;
    restoredInputDir.current = true;
    if (action.kind === "paths") {
      const offlineKeySet = new Set(projectOfflinePaths.map((p) => projectPathKey(p)));
      const onlinePaths: string[] = [];
      const preservedOfflinePaths: string[] = [];
      for (const path of action.paths) {
        if (offlineKeySet.has(projectPathKey(path))) {
          preservedOfflinePaths.push(path);
        } else {
          onlinePaths.push(path);
        }
      }
      if (onlinePaths.length > 0) {
        void handleInspectPaths(onlinePaths, { restoring: true, preservedOfflinePaths });
      } else if (preservedOfflinePaths.length > 0) {
        restoredPreviewPending.current = false;
        setEditorFeedback("当前项目的原片路径均已离线，请先在项目设置中重新链接原片目录。");
      }
    } else {
      setRecursive(action.recursive);
      void handleInspect(action.folder, action.recursive);
    }
  }, [handleInspect, handleInspectPaths, initialWorkspace, projectOfflinePaths]);

  useEffect(() => {
    setFaceRegions([]);
    setFaceDiagnostics([]);
    setBodyFaceIndices([]);
    setSelectedFace(null);
  }, [previewSource]);

  const previousPreviewSource = useRef(previewSource);
  useEffect(() => {
    if (previousPreviewSource.current === previewSource) return;
    previousPreviewSource.current = previewSource;
    resetCanvasToolsOnPhotoChange();
  }, [previewSource, resetCanvasToolsOnPhotoChange]);

  useWorkbenchPersistence({
    workspaceError, activeProject, existingProjectPhotos, onPersistProjectWorkspace,
    inputDir, outputDir, computeMode, previewSource, recursive, importScope, importedPaths,
    images, recipe: committedRecipe, histories, culling, lastSync, persistenceTrimShown, persistenceErrorShown, setEditorFeedback,
  });

  useEffect(() => {
    if (syncNotice) setEditorFeedback(syncNotice.text);
  }, [syncNotice]);

  useWorkbenchShortcuts({
    mode,
    editPoolEmptyGate,
    syncScopeOpen: Boolean(syncScope),
    shortcutsOpen,
    setShortcutsOpen,
    visiblePaths,
    previewSource,
    recipe: committedRecipe,
    presets,
    culling,
    copiedRecipeRef,
    canUndo,
    canRedo,
    undo,
    redo,
    commit,
    setSelection,
    setPreviewPath,
    discardPreview,
    handleCull,
    setEditorFeedback,
    setHoldingBefore,
    setPanKeyActive,
    setZoomMode,
    setClippingWarning,
    cropMode,
    setCropMode,
    setDraftFraming,
    enterCropMode,
    confirmCropMode,
    cancelCropMode,
    liquifyActive: liquifyState.active,
    setLiquifyState,
    dodgeBurnActive: dodgeBurnState.active,
    setDodgeBurnState,
    freqSepActive: freqSepState.active,
    freqSepSoloView: freqSepState.soloView,
    setFreqSepState,
    repairTool: repairEditor.tool,
    setRepairEditor,
    localToolActive: localEditorState.toolActive,
    localColorRangePicker: localEditorState.colorRangePicker,
    localBrushRefine: localEditorState.brushRefine,
    setLocalEditorState,
    wbEyedropperActive,
    setWbEyedropperActive,
    setBrushFocusRequest,
  });

  const effectivePreviewRecipe = useMemo(() => {
    if (!cropMode || !draftFraming) return recipe;
    return {
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        framing: {
          ...draftFraming,
          aspect_ratio: "free" as const,
          crop_box: null,
        },
      },
    };
  }, [cropMode, draftFraming, recipe]);

  const activeFreqSepView: FreqSepSoloView = cropMode ? "composite" : freqSepState.soloView;
  const renderKey = useMemo(
    () => (
      cropMode
        ? JSON.stringify([recipeRenderKey(effectivePreviewRecipe), "untrimmed"])
        : activeFreqSepView !== "composite"
          ? JSON.stringify([recipeRenderKey(recipe), `fs_${activeFreqSepView}`])
          : recipeRenderKey(recipe)
    ),
    [activeFreqSepView, cropMode, effectivePreviewRecipe, recipe],
  );
  const manualKey = useMemo(
    () => JSON.stringify([manualRenderKey(recipe), activeFreqSepView]),
    [activeFreqSepView, recipe],
  );
  const maskTarget = maskForTool(repairEditor.tool);
  const activeLocalLayer = useMemo(
    () => recipe.adjustments.local_adjustments.find((layer) => layer.id === localEditorState.layerId),
    [localEditorState.layerId, recipe.adjustments.local_adjustments],
  );
  const localMaskTargetId = useMemo(() => {
    if (!localEditorState.toolActive || !activeLocalLayer) return undefined;
    const isCompositeOrSemantic =
      (activeLocalLayer.mask_type && activeLocalLayer.mask_type !== "brush") ||
      (activeLocalLayer.range_mask && activeLocalLayer.range_mask.mode !== "none") ||
      Boolean(activeLocalLayer.modifiers && activeLocalLayer.modifiers.length > 0);
    if (localEditorState.showMask && isCompositeOrSemantic) {
      return activeLocalLayer.id;
    }
    const hasRenderableMask = isCompositeOrSemantic || activeLocalLayer.strokes.length > 0;
    return hasRenderableMask ? activeLocalLayer.id : undefined;
  }, [activeLocalLayer, localEditorState.showMask, localEditorState.toolActive]);
  const modelKey = useMemo(() => JSON.stringify([
    acceleration?.runtime_config.model_preference ?? "quality",
    acceleration?.runtime_config.execution_mode ?? "serial",
    acceleration?.runtime_config.commercial_only ?? true,
    acceleration?.hardware.effective_tier,
    Object.values(acceleration?.slots ?? {}).map((slot) => slot.active_model_id),
  ]), [acceleration]);
  const clothingModelAvailable = health?.compute.local.clothing_segmentation !== false;
  const requestClothing = (clothingPanelActive || showClothingMask) && clothingModelAvailable;
  const requestKey = useMemo(() => JSON.stringify([
    previewSource, renderKey, modelKey, maskTarget, localMaskTargetId, ...(requestClothing ? ["clothing"] : []),
  ]), [localMaskTargetId, maskTarget, modelKey, previewSource, renderKey, requestClothing]);
  const rendered = renderedPreview.current;
  const activePreview = rendered?.path === previewSource ? editPreview : null;
  const { preview: activeFitPreview, requestSemanticMask } = usePreviewSemanticMask(
    rendered?.path === previewSource ? fitPreview : null,
    renderedRecipeState?.path === previewSource ? renderedRecipeState : null,
    mode === "edit" && !cropMode && !previewBusy &&
      rendered?.modelKey === modelKey && agentPreview?.baseRecipe !== recipe,
  );
  const maskPending = isPreviewMaskPending(maskTarget, activePreview, activeFitPreview);
  const localMaskPending = Boolean(
    localMaskTargetId &&
    (activeFitPreview?.local_mask_layer_id !== localMaskTargetId || !activeFitPreview?.local_mask),
  );
  const clothingPending = requestClothing && !activeFitPreview?.clothing_mask && !rendered?.clothingRequested;
  const previewCurrent = !!activePreview && rendered?.key === renderKey && rendered.modelKey === modelKey
    && !maskPending && !localMaskPending && !clothingPending;
  const brushPending = !!activePreview && (rendered?.manualKey !== manualKey || maskPending || localMaskPending || clothingPending);
  const stagedPreview = agentPreview?.baseRecipe === recipe ? agentPreview : null;
  const previewReady = previewCurrent && !previewBusy && !stagedPreview;
  const sliderDragging = usePreviewSliderDrag(mode === "edit" ? previewSource : null);
  const backendRetouchPending = useMemo(() => needsBackendRetouchPreview(
    recipe, renderedRecipeState?.path === previewSource ? renderedRecipeState.recipe : null,
  ), [recipe, renderedRecipeState, previewSource]);

  const fitPreviewRef = useRef(fitPreview);
  fitPreviewRef.current = fitPreview;

  const handlePreview = useCallback(async () => {
    if (!previewSource) return;
    prefetchSchedulerRef.current?.cancelAll();
    previewAbortRef.current?.abort();
    agentPreviewInFlightRef.current = false;
    setAgentPreviewInFlight(false);
    roiAbortRef.current?.abort();
    const controller = new AbortController();
    previewAbortRef.current = controller;
    const requestId = ++previewVersion.current;
    requestedPreview.current = requestKey;
    setPreviewBusy(true);
    setAgentPreview(null);
    setPreviewError(null);
    try {
      const prevFit = fitPreviewRef.current;
      const needInitialSemanticMask =
        !prevFit || renderedPreview.current?.path !== previewSource;
      const preview = await previewEdits(previewSource, effectivePreviewRecipe, {
        portraitMask: maskTarget,
        localMaskLayerId: localMaskTargetId,
        untrimmedFraming: cropMode,
        freqSepView: activeFreqSepView,
        includeSemanticMask: needInitialSemanticMask,
        includeClothingMask: requestClothing,
        delivery: "url",
        signal: controller.signal,
      });
      if (requestId === previewVersion.current) {
        const samePhoto = renderedPreview.current?.path === previewSource;
        const mergedPreview =
          preview.semantic_mask == null &&
          samePhoto &&
          preview.semantic_mask_key &&
          prevFit?.semantic_mask_key === preview.semantic_mask_key &&
          prevFit.semantic_mask
            ? { ...preview, semantic_mask: prevFit.semantic_mask }
            : preview;
        renderedPreview.current = {
          clothingRequested: requestClothing,
          path: previewSource, key: renderKey, modelKey, manualKey, framing: effectivePreviewRecipe.adjustments.framing,
        };
        setRenderedRecipeState({ path: previewSource, recipe: effectivePreviewRecipe });
        setFitPreview((prev) => {
          if (
            mergedPreview.semantic_mask == null &&
            samePhoto &&
            mergedPreview.semantic_mask_key &&
            prev?.semantic_mask_key === mergedPreview.semantic_mask_key &&
            prev.semantic_mask
          ) {
            return { ...mergedPreview, semantic_mask: prev.semantic_mask };
          }
          return mergedPreview;
        });
        setEditPreview((prev) => {
          if (
            mergedPreview.semantic_mask == null &&
            samePhoto &&
            mergedPreview.semantic_mask_key &&
            prev?.semantic_mask_key === mergedPreview.semantic_mask_key &&
            prev.semantic_mask
          ) {
            return { ...mergedPreview, semantic_mask: prev.semantic_mask };
          }
          return mergedPreview;
        });
        prefetchSchedulerRef.current?.markWarmed(previewSource);
        setFaceRegions(mergedPreview.face_regions);
        setFaceDiagnostics(mergedPreview.face_diagnostics ?? []);
        setBodyFaceIndices(mergedPreview.body_face_indices ?? []);
        setSelectedFace((current) => current !== null &&
          mergedPreview.face_regions.some((region) => region.face_index === current) ? current : null);
      }
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") return;
      if (requestId === previewVersion.current) {
        requestedPreview.current = null;
        setPreviewError(err instanceof Error ? err.message : "无法生成预览。");
      }
    } finally {
      if (previewAbortRef.current === controller) previewAbortRef.current = null;
      if (requestId === previewVersion.current) setPreviewBusy(false);
    }
  }, [activeFreqSepView, cropMode, effectivePreviewRecipe, localMaskTargetId, manualKey, maskTarget, modelKey, previewSource, renderKey, requestClothing, requestKey]);

  const handleRequestRoi = useCallback((cropRect: PreviewCropRect) => {
    if (cropMode || mode !== "edit" || !previewSource || !health || healthError || stagedPreview) return;
    prefetchSchedulerRef.current?.cancelAll();
    roiAbortRef.current?.abort();
    const controller = new AbortController();
    roiAbortRef.current = controller;
    const expectedVersion = previewVersion.current;
    setPreviewBusy(true);
    setPreviewError(null);
    void previewEdits(previewSource, recipe, {
      portraitMask: maskTarget,
      cropRect,
      fullResolutionRoi: true,
      freqSepView: activeFreqSepView,
      delivery: "url",
      signal: controller.signal,
    })
      .then((roiPreview) => {
        if (roiAbortRef.current === controller && expectedVersion === previewVersion.current) {
          setEditPreview((current) => mergeRoiPreviewMetadata(current, roiPreview));
          setFaceRegions(roiPreview.face_regions);
          setFaceDiagnostics(roiPreview.face_diagnostics ?? []);
          setBodyFaceIndices(roiPreview.body_face_indices ?? []);
        }
      })
      .catch((err) => {
        if (err instanceof Error && err.name === "AbortError") return;
        if (roiAbortRef.current === controller && expectedVersion === previewVersion.current) {
          setPreviewError(err instanceof Error ? err.message : "无法生成 1:1 高清局部预览。");
        }
      })
      .finally(() => {
        if (roiAbortRef.current === controller) {
          roiAbortRef.current = null;
          if (expectedVersion === previewVersion.current && !previewAbortRef.current) {
            setPreviewBusy(false);
          }
        }
      });
  }, [activeFreqSepView, cropMode, health, healthError, maskTarget, mode, previewSource, recipe, stagedPreview]);

  useEffect(() => {
    const agentBusy = agentPreviewInFlightRef.current || agentPreviewInFlight;
    if (!agentBusy && (previewCurrent || (sliderDragging && activePreview)) && previewAbortRef.current && requestedPreview.current !== requestKey) {
      previewAbortRef.current.abort();
      previewAbortRef.current = null;
      previewVersion.current += 1;
      requestedPreview.current = previewCurrent ? requestKey : null;
      if (!roiAbortRef.current) setPreviewBusy(false);
      return;
    }
    const forceFramingRefresh = cropMode || !!rendered?.key?.includes('"untrimmed"');
    if (mode !== "edit" || editPoolEmptyGate || !health || healthError || !previewSource || stagedPreview ||
      agentBusy || previewCurrent || (sliderDragging && activePreview && !forceFramingRefresh) ||
      (!livePreview && !brushPending && !forceFramingRefresh)) return;
    const timer = window.setTimeout(() => {
      if (!agentPreviewInFlightRef.current && requestedPreview.current !== requestKey) void handlePreview();
    }, cropMode ? 110 : brushPending ? 70 : backendRetouchPending ? 90 : 160);
    return () => window.clearTimeout(timer);
  }, [activePreview, agentPreviewInFlight, backendRetouchPending, brushPending, cropMode, editPoolEmptyGate, handlePreview, health, healthError, livePreview, mode, sliderDragging,
    previewCurrent, previewSource, rendered, requestKey, stagedPreview]);

  prefetchSchedulerRef.current = useNeighborPrefetch({
    enabled: Boolean(health && !healthError),
    mode,
    previewSource,
    visiblePaths,
    previewBusy,
    previewCurrent,
    cropMode,
    hasStagedPreview: Boolean(stagedPreview),
  });

  const presetThumbs = usePresetV2Thumbnails({
    mode, previewSource, health, healthError, previewCurrent, previewBusy,
    presetsV2: presetV2.presetsV2, activeTab: presetV2.activeTab,
    enabled: false,
  });

  const prepareAgentEdit = useCallback(async (proposal: AgentEditProposal) => {
    if (proposal.sourcePath !== previewSource) {
      throw new Error("The selected photo changed before the AI preview started. Request the edit again.");
    }
    prefetchSchedulerRef.current?.cancelAll();
    previewAbortRef.current?.abort();
    const controller = new AbortController();
    previewAbortRef.current = controller;
    agentPreviewInFlightRef.current = true;
    setAgentPreviewInFlight(true);
    roiAbortRef.current?.abort();
    roiAbortRef.current = null;
    const requestId = ++previewVersion.current;
    setCulling((current) => batchFlagPhotos(current, [proposal.sourcePath], "keep"));
    setCropMode(false);
    setDraftFraming(null);
    setMode("edit");
    setPreviewBusy(true);
    setAgentPreview(null);
    setShowClothingMask(false);
    setEditorFeedback(null);
    const freqViewForRequest = freqSepState.soloView;
    try {
      const preview = await previewEdits(proposal.sourcePath, proposal.recipe, {
        portraitMask: maskTarget,
        localMaskLayerId: localMaskTargetId,
        freqSepView: freqViewForRequest,
        delivery: "url",
        signal: controller.signal,
      });
      if (requestId !== previewVersion.current) {
        throw new Error("This AI preview was superseded by a newer workspace change.");
      }
      const nextRenderKey = freqViewForRequest !== "composite"
        ? JSON.stringify([recipeRenderKey(proposal.recipe), `fs_${freqViewForRequest}`])
        : recipeRenderKey(proposal.recipe);
      const nextManualKey = JSON.stringify([manualRenderKey(proposal.recipe), freqViewForRequest]);
      renderedPreview.current = {
        path: proposal.sourcePath, key: nextRenderKey, modelKey,
        manualKey: nextManualKey, framing: proposal.recipe.adjustments.framing,
      };
      requestedPreview.current = JSON.stringify([
        proposal.sourcePath, nextRenderKey, modelKey, maskTarget, localMaskTargetId,
      ]);
      setRenderedRecipeState({ path: proposal.sourcePath, recipe: proposal.recipe });
      setEditPreview(preview);
      setFitPreview(preview);
      setAgentPreview({ id: proposal.id, baseRecipe: recipe, preview });
      setFaceRegions(preview.face_regions);
      setFaceDiagnostics(preview.face_diagnostics ?? []);
      setBodyFaceIndices(preview.body_face_indices ?? []);
      setSelectedFace(null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "AI preview render failed";
      if (requestId === previewVersion.current) {
        requestedPreview.current = null;
        setEditorFeedback(message);
      }
      throw err;
    } finally {
      if (previewAbortRef.current === controller) {
        previewAbortRef.current = null;
        agentPreviewInFlightRef.current = false;
        setAgentPreviewInFlight(false);
      }
      if (requestId === previewVersion.current) {
        agentPreviewInFlightRef.current = false;
        setAgentPreviewInFlight(false);
        setPreviewBusy(false);
      }
    }
  }, [freqSepState.soloView, localMaskTargetId, maskTarget, modelKey, previewSource, recipe, setCropMode, setCulling, setDraftFraming]);

  const autoPilotAbortRef = useRef<AbortController | null>(null);
  const autoPilotLatestRef = useRef({
    previewSource,
    recipe,
    commit,
    isTrialActive,
    presetStack,
    setTrialPreview,
  });
  autoPilotLatestRef.current = {
    previewSource,
    recipe,
    commit,
    isTrialActive,
    presetStack,
    setTrialPreview,
  };

  useEffect(() => {
    return () => {
      if (autoPilotAbortRef.current) {
        autoPilotAbortRef.current.abort();
        autoPilotAbortRef.current = null;
        setAutoPilotBusy(false);
      }
    };
  }, [previewSource, recipe.adjustments.cleanup_id]);

  const handleRunAutoPilot = useCallback(async () => {
    if (!previewSource || autoPilotBusy) return;
    const reqSource = previewSource;
    const reqCleanupId = recipe.adjustments.cleanup_id;
    autoPilotAbortRef.current?.abort();
    const controller = new AbortController();
    autoPilotAbortRef.current = controller;
    setAutoPilotBusy(true);
    try {
      const res = await analyzeAutoPilot(reqSource, controller.signal, reqCleanupId);
      const current = autoPilotLatestRef.current;
      if (
        controller.signal.aborted ||
        current.previewSource !== reqSource ||
        current.recipe.adjustments.cleanup_id !== reqCleanupId
      ) {
        return;
      }
      const nextRecipe: WorkbenchRecipe = {
        ...current.recipe,
        strength_overrides: {
          ...current.recipe.strength_overrides,
          auto_subject_adaptation: res.auto_subject_adaptation,
        },
        adjustments: {
          ...current.recipe.adjustments,
          ai_color: undefined,
          color: {
            ...current.recipe.adjustments.color,
            exposure: res.exposure,
            contrast: res.contrast,
            highlights: res.highlights,
            shadows: res.shadows,
            whites: res.whites,
            blacks: res.blacks,
            temperature: res.temperature,
            tint: res.tint,
          },
        },
      };
      if (current.isTrialActive) {
        current.setTrialPreview(
          nextRecipe,
          reconcileManualEdit(current.recipe, nextRecipe, current.presetStack),
          "AI 智能初修",
        );
      } else {
        current.commit(nextRecipe, "AI 智能初修");
      }
      setEditorFeedback(res.scene_diagnosis);
    } catch (err) {
      if (controller.signal.aborted) return;
      setEditorFeedback(err instanceof Error ? err.message : "AI 智能初修分析失败，请重试。");
    } finally {
      if (autoPilotAbortRef.current === controller) {
        autoPilotAbortRef.current = null;
        setAutoPilotBusy(false);
      }
    }
  }, [autoPilotBusy, previewSource, recipe.adjustments.cleanup_id]);

  const applyAgentEdit = useCallback((proposal: AgentEditProposal) => {
    if (proposal.sourcePath !== previewSource || stagedPreview?.id !== proposal.id) {
      setEditorFeedback("The AI preview is stale. Select its source photo and request the edit again.");
      return false;
    }
    const nextRenderKey = activeFreqSepView !== "composite"
      ? JSON.stringify([recipeRenderKey(proposal.recipe), `fs_${activeFreqSepView}`])
      : recipeRenderKey(proposal.recipe);
    const hasMissingMask =
      Boolean(maskTarget && !stagedPreview.preview.portrait_mask) ||
      Boolean(localMaskTargetId && stagedPreview.preview.local_mask_layer_id !== localMaskTargetId);
    const renderedMatchesCurrent =
      renderedPreview.current?.path === proposal.sourcePath &&
      renderedPreview.current?.key === nextRenderKey &&
      renderedPreview.current?.modelKey === modelKey;
    requestedPreview.current = (hasMissingMask || !renderedMatchesCurrent)
      ? null
      : JSON.stringify([proposal.sourcePath, nextRenderKey, modelKey, maskTarget, localMaskTargetId]);
    commitOrTrial(proposal.recipe, `AI: ${proposal.changes.join("; ").slice(0, 100)}`, false);
    setEditPreview(stagedPreview.preview);
    setAgentPreview(null);
    setEditorFeedback(
      isTrialActive
        ? "AI 建议已应用至当前试看画布（未写入撤销历史；安装并保存试看后生效）。"
        : "AI proposal added to undo history. Camera originals were not changed.",
    );
    return true;
  }, [activeFreqSepView, commitOrTrial, isTrialActive, localMaskTargetId, maskTarget, modelKey, previewSource, stagedPreview]);

  const handleRestoreProject = useCallback(async (result: ProjectRestoreResult) => {
    if (!result.can_restore) throw new Error("项目依赖检查未通过，当前工作台没有被替换。");
    if (activeProject && result.project.project_id !== activeProject.project_id) {
      throw new Error("仅可恢复当前项目的版本快照，请先返回项目中心切换至目标项目。");
    }
    const { snapshot } = result;
    const requestId = ++inspectionVersion.current;
    syncAbortRef.current?.abort();
    syncAbortRef.current = null;
    const scope = snapshotRestoreScope(snapshot);
    restoredPreviewPending.current = true;
    restoredSnapshotScopeRef.current = true;
    setImportScope(scope.importScope);
    setImportedPaths(scope.importedPaths);
    setInputDir(snapshot.input_dir);
    setOutputDir(snapshot.output_dir);
    setComputeMode(snapshot.compute_mode);
    setPreviewPath(snapshot.selected_path || snapshot.images[0].source_path);
    setDeliveryVerification(null);
    resetAiCullState({ resetFilter: true });
    setSelection(null);
    setSyncScope(null);
    clearTrialPreview();
    replaceHistories((current) => mergeProjectHistories(current, snapshot));
    setCulling((current) => mergeProjectCulling(current, snapshot));
    setInspection(inspectionFromSnapshot(snapshot));
    setFaceRegions([]);
    setBodyFaceIndices([]);
    setSelectedFace(null);
    resetCanvasToolsOnPhotoChange();
    discardPreview();
    setEditorFeedback(`已恢复第 ${snapshot.version} 版，正在刷新图库…`);
    try {
      const inspected = scope.importScope === "paths"
        ? await inspectPaths(scope.importedPaths, false, true)
        : await inspectFolder(snapshot.input_dir, recursive);
      if (requestId !== inspectionVersion.current) return;
      const restoredInspection = inspectionFromSnapshot(snapshot, inspected);
      setInspection(restoredInspection);
      setPreviewPath((current) => selectInspectedPreview(
        current, restoredInspection.images.map((image) => image.path), true,
      ));
      restoredPreviewPending.current = false;
      setEditorFeedback(`已恢复第 ${snapshot.version} 版；原图未修改，其他项目的本地历史已保留。`);
    } catch (error) {
      if (requestId === inspectionVersion.current) {
        restoredPreviewPending.current = false;
        setEditorFeedback(`版本已恢复，但图库刷新失败：${error instanceof Error ? error.message : "请重新检查目录"}`);
      }
    }
  }, [activeProject, clearTrialPreview, discardPreview, recursive, replaceHistories, resetAiCullState, resetCanvasToolsOnPhotoChange, setCulling, setDeliveryVerification]);

  const selectedPhoto = images?.find((image) => image.path === previewSource);
  const selectedCulling = getCulling(culling, previewSource);
  const canExport = !!cleanFolderPath(outputDir) && !!health && !healthError;
  const syncTargets = visiblePaths.filter((path) => path !== previewSource && selectedPaths.has(path));
  const canUndoSync = !!lastSync && !!images?.some((image) => image.path === lastSync.sourcePath);
  const defaultPhotoRecipe = useMemo(() => ({
    ...fromPreset(presets.find((preset) => preset.name === recipe.preset) ?? FALLBACK_PRESETS[0]),
    face_edits: [],
  }), [presets, recipe.preset]);
  const committedDefaultPhotoRecipe = useMemo(() => ({
    ...fromPreset(presets.find((preset) => preset.name === committedRecipe.preset) ?? FALLBACK_PRESETS[0]),
    face_edits: [],
  }), [presets, committedRecipe.preset]);
  const activePresetDefaults = useMemo(
    () => computeSlotBaselineRecipe(defaultPhotoRecipe, presetStack, recipe),
    [defaultPhotoRecipe, presetStack, recipe],
  );

  async function applyPhotoSync(
    fields: SyncField[],
    enqueueDelivery = false,
    options?: SyncRunOptions,
  ) {
    if (!syncScope || syncBusy) return;
    const { sourcePath, targets } = syncScope;
    if (!selectedPhoto || sourcePath !== previewSource || targets.some((path) => !selectedPaths.has(path))) {
      setSyncScope(null);
      setEditorFeedback("当前照片或选区已变化，请重新选择要同步的照片。");
      return;
    }
    const reqInspectionVersion = inspectionVersion.current;
    const sourceCommittedRecipe = committedRecipe;
    const wantIdentity = Boolean(options?.matchFaceByIdentity && sourceCommittedRecipe.face_edits.length > 0);
    let identityByPath: Record<string, SessionFaceIdentity[]> | undefined;
    if (wantIdentity) {
      syncAbortRef.current?.abort();
      const controller = new AbortController();
      syncAbortRef.current = controller;
      setSyncBusy(true);
      try {
        identityByPath = await inspectSessionIdentitiesForSync(sourcePath, targets, {
          signal: controller.signal,
        });
      } catch (err) {
        if (syncAbortRef.current === controller) syncAbortRef.current = null;
        if (!mountedRef.current || controller.signal.aborted || inspectionVersion.current !== reqInspectionVersion) {
          if (mountedRef.current) setSyncBusy(false);
          return;
        }
        setSyncBusy(false);
        setSyncScope(null);
        setEditorFeedback(`按身份匹配人脸失败：${err instanceof Error ? err.message : "请重试"}`);
        return;
      }
      if (syncAbortRef.current === controller) syncAbortRef.current = null;
      if (!mountedRef.current || controller.signal.aborted || inspectionVersion.current !== reqInspectionVersion) {
        if (mountedRef.current) setSyncBusy(false);
        return;
      }
      setSyncBusy(false);
    }

    setSyncScope(null);
    const nextSessionConsistency = options?.sessionToneConsistency ?? sessionToneConsistency;
    if (options?.sessionToneConsistency !== undefined) {
      setSessionToneConsistency(options.sessionToneConsistency);
    }
    const childSafePresets = new Set(presets.filter((preset) => preset.child_safe).map((preset) => preset.name));
    syncSelected({
      sourcePath,
      sourceRecipe: sourceCommittedRecipe,
      targets,
      fields,
      defaultRecipe: committedDefaultPhotoRecipe,
      childSafePresets,
      matchFaceByIdentity: wantIdentity,
      identityByPath,
    });
    if (enqueueDelivery) {
      const allPaths = [sourcePath, ...targets];
      setDeliveryRule("selected");
      enterDelivery(new Set(allPaths));
      if (canExport) {
        const latestHistories = historiesRef.current;
        const latestCulling = cullingRef.current;
        const sourceFaces = identityByPath?.[sourcePath];
        const items: DeliveryItem[] = allPaths.map((path) => {
          const hist = latestHistories[path];
          const existing = hist?.entries[hist.index]?.recipe ?? committedDefaultPhotoRecipe;
          const nextRecipe = path === sourcePath
            ? sourceCommittedRecipe
            : syncRecipeFields(existing, sourceCommittedRecipe, fields, undefined, {
                childSafePresets,
                ...(wantIdentity ? {
                  matchFaceByIdentity: true,
                  sourceFaceIdentities: sourceFaces,
                  targetFaceIdentities: identityByPath?.[path],
                } : {}),
              });
          const meta = getCulling(latestCulling, path);
          return { input_path: path, recipe: nextRecipe, rating: meta.rating, flag: meta.flag };
        });
        void handleDelivery(items, nextSessionConsistency);
      } else {
        setEditorFeedback(`已将参数同步至 ${targets.length} 张照片；请先指定导出文件夹后开始批量导出。`);
      }
    }
  }

  const activeHistoryEntry = historyEntries[historyIndex];
  const activeHistoryEntryId = activeHistoryEntry?.id;
  const activeHistoryCopyId = activeHistoryEntry ? (activeHistoryEntry.virtual_copy_id ?? "master") : undefined;

  const activePhotoCopies = useMemo(() => {
    if (!previewSource) return null;
    return ensurePhotoVirtualCopies(virtualCopiesStore, previewSource, committedRecipe, committedPresetStack);
  }, [previewSource, committedRecipe, committedPresetStack, virtualCopiesStore]);

  const storedPhotoCopies = previewSource ? virtualCopiesStore[previewSource] : undefined;
  const detachedFromStoredCopy = Boolean(!activeHistoryCopyId && storedPhotoCopies);
  const displayedActiveCopyId = activeHistoryCopyId ?? (detachedFromStoredCopy ? "" : activePhotoCopies?.activeId);
  activeVirtualCopyIdRef.current = activeHistoryCopyId ?? (detachedFromStoredCopy ? "master" : activePhotoCopies?.activeId);

  useEffect(() => {
    saveVirtualCopies(virtualCopiesStore, activeProject?.project_id);
  }, [activeProject?.project_id, virtualCopiesStore]);

  useEffect(() => {
    if (!previewSource) return;
    setVirtualCopiesStore((current) =>
      reconcileVirtualCopyFromHistory(
        current,
        previewSource,
        activeHistoryCopyId,
        committedRecipe,
        committedPresetStack,
      ),
    );
  }, [activeHistoryCopyId, activeHistoryEntryId, previewSource, committedRecipe, committedPresetStack]);

  const handleCreateVirtualCopy = useCallback(() => {
    if (!previewSource) return;
    const prevActiveId = activeVirtualCopyIdRef.current ?? activePhotoCopies?.activeId ?? "master";
    const prevCount = virtualCopiesStore[previewSource]?.copies.length ?? 1;
    const { store, created } = createVirtualCopy(
      virtualCopiesStore,
      previewSource,
      committedRecipe,
      undefined,
      committedPresetStack,
      { saveCurrent: !detachedFromStoredCopy },
    );
    const nextCount = store[previewSource]?.copies.length ?? prevCount;
    setVirtualCopiesStore(store);
    if (nextCount === prevCount) {
      setEditorFeedback("每张照片最多保留 12 个虚拟副本，请先删除不需要的副本后再新建。");
    } else {
      activeVirtualCopyIdRef.current = created.id;
      commit(committedRecipe, `新建虚拟副本 · ${created.name}`, false, committedPresetStack, {
        activeCopyId: created.id,
        prevCopyId: prevActiveId,
      });
      setEditorFeedback(`已创建虚拟副本「${created.name}」（轻量配方快照，不复制原片）。`);
    }
  }, [activePhotoCopies?.activeId, commit, committedPresetStack, committedRecipe, detachedFromStoredCopy, previewSource, virtualCopiesStore]);

  const handleSelectVirtualCopy = useCallback((copyId: string) => {
    if (!previewSource) return;
    const prevActiveId = activeVirtualCopyIdRef.current ?? activePhotoCopies?.activeId ?? "master";
    const { store, recipe: targetRecipe, presetStack: targetPresetStack, target } = switchVirtualCopy(
      virtualCopiesStore,
      previewSource,
      committedRecipe,
      copyId,
      committedPresetStack,
      { saveCurrent: !detachedFromStoredCopy },
    );
    if (!targetRecipe || !target) return;
    activeVirtualCopyIdRef.current = target.id;
    setVirtualCopiesStore(store);
    commit(targetRecipe, `切换虚拟副本 · ${target.name}`, false, targetPresetStack ?? createEmptyPresetStack(), {
      activeCopyId: target.id,
      prevCopyId: prevActiveId,
    });
  }, [activePhotoCopies?.activeId, commit, committedPresetStack, committedRecipe, detachedFromStoredCopy, previewSource, virtualCopiesStore]);

  const handleRenameVirtualCopy = useCallback((copyId: string, name: string) => {
    if (!previewSource) return;
    setVirtualCopiesStore((current) => renameVirtualCopy(current, previewSource, copyId, name));
  }, [previewSource]);

  const handleDeleteVirtualCopy = useCallback((copyId: string) => {
    if (!previewSource) return;
    const { store, nextRecipe, nextPresetStack } = deleteVirtualCopy(virtualCopiesStore, previewSource, copyId);
    const nextActiveId = store[previewSource]?.activeId ?? "master";
    setVirtualCopiesStore(store);
    if (nextRecipe) {
      activeVirtualCopyIdRef.current = nextActiveId;
      commit(nextRecipe, "删除虚拟副本并切回保留方案", false, nextPresetStack ?? createEmptyPresetStack(), {
        activeCopyId: nextActiveId,
        prevCopyId: copyId,
      });
    }
  }, [commit, previewSource, virtualCopiesStore]);

  const handleModelsSync = useCallback((syncedModels: Parameters<typeof summarizeModelDownloads>[0]) => {
    const visibleModels = syncedModels.filter(isModelAvailableInEditor);
    setAiModels(visibleModels);
    const summary = summarizeModelDownloads(visibleModels);
    prevBgActiveDownloadsRef.current = summary.activeCount;
    setAiDownloadSummary(summary);
  }, []);

  const headerFileLabel = previewSource ? (previewSource.split(/[\\/]/).pop() || previewSource) : undefined;
  const headerResolutionLabel = activePreview?.source_size
    ? `${activePreview.source_size[0]}×${activePreview.source_size[1]}`
    : undefined;
  const headerColorLabel = recipe.color_match?.reference_path ? "仿色激活 · sRGB" : headerResolutionLabel ? "sRGB 16-bit" : undefined;
  const headerFacesCount = activePreview?.faces ?? faceRegions.length ?? 0;
  const isHighZoom = zoomMode === "100" || zoomMode === "200";
  const roiStatusTone: "idle" | "hd" | "loading" = activePreview?.full_resolution_roi
    ? "hd"
    : previewBusy && isHighZoom
      ? "loading"
      : "idle";
  const roiStatusLabel = activePreview?.full_resolution_roi
    ? "1:1 原生高清"
    : previewBusy && isHighZoom
      ? "高清渲染中"
      : activePreview
        ? "适应全局"
        : undefined;

  const workflowCounts = useMemo(
    () => resolveWorkflowCounts(images ?? [], culling, histories),
    [images, culling, histories],
  );
  const aiRecommendedCount = useMemo(
    () =>
      Object.values(aiByPath).filter(
        (item) => item.recommended_flag === "keep" && (item.manual_best || !dismissedAiPaths.has(item.path)),
      ).length,
    [aiByPath, dismissedAiPaths],
  );

  const visibleNotice = previewError ?? editorFeedback;
  const groupActions = (selectedPaths.size > 1 || syncTargets.length > 0 || canUndoSync) && (
    <div className="photo-group-actions" aria-label="所选照片操作">
      <span className="tnum" aria-live="polite">已选 <strong>{selectedPaths.size}</strong> 张</span>
      {mode === "library" && selectedPaths.size > 0 && (
        <button
          type="button"
          className="btn btn-glass-accent btn-xs"
          onClick={() => handlePromoteAndEdit(selectedPaths, focusPhoto)}
          title="将选中的照片标记为留片并直接进入精修池"
        >
          <ArrowRight size={13} aria-hidden="true" /> 送入精修 ({selectedPaths.size})
        </button>
      )}
      <button type="button" className="btn btn-glass btn-xs" disabled={!selectedPhoto || !syncTargets.length}
        onClick={() => setSyncScope({ sourcePath: previewSource, targets: syncTargets })}>
        <Copy size={13} aria-hidden="true" /> 同步参数
      </button>
      {canUndoSync && <button type="button" className="btn btn-glass btn-xs" onClick={undoLastSync}>
        <Undo2 size={13} aria-hidden="true" /> 撤销上次同步
      </button>}
      <button type="button" className="btn btn-glass btn-xs" disabled={!selectedPaths.size}
        onClick={() => { setDeliveryRule("selected"); enterDelivery(); }}>
        <Upload size={13} aria-hidden="true" /> 导出选中
      </button>
    </div>
  );

  return (
    <div
      className="studio-workbench"
      data-mode={mode}
      data-filmstrip-collapsed={filmstripCollapsed ? "true" : "false"}
      data-glass-material={effectiveGlassMaterial}
    >
      <WorkbenchHeader
        mode={mode}
        onMode={(next) => next === "delivery" && mode !== next ? enterDelivery() : setMode(next)}
        assistantOpen={assistantOpen}
        onToggleAssistant={() => setAssistantOpen((open) => !open)}
        pendingJobs={pendingJobs}
        offline={!!healthError}
        health={health}
        healthError={healthError}
        onRefreshHealth={() => void refreshHealth()}
        currentFileLabel={headerFileLabel}
        resolutionLabel={headerResolutionLabel}
        colorSpaceLabel={headerColorLabel}
        facesCount={headerFacesCount}
        roiStatusLabel={roiStatusLabel}
        roiStatusTone={roiStatusTone}
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={undo}
        onRedo={redo}
        syncCount={syncTargets.length}
        onOpenSync={syncTargets.length ? () => setSyncScope({ sourcePath: previewSource, targets: syncTargets }) : undefined}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onOpenFiles={(paths) => void handleInspectPaths(paths)}
        onOpenFolder={(folder) => void handleInspect(folder, recursive)}
        onNotice={setEditorFeedback}
        glassMaterial={glassMaterial}
        effectiveGlassMaterial={effectiveGlassMaterial}
        reducedTransparency={reducedTransparency}
        onChangeGlassMaterial={handleChangeGlassMaterial}
        acceleration={acceleration}
        aiModels={aiModels}
        aiDownloadSummary={aiDownloadSummary}
        onOpenModelCenter={() => setAiModelCenterOpen(true)}
        mobileP2pActive={mobileP2pActive}
        onOpenMobileP2p={() => setMobileP2pOpen(true)}
        onOpenAppSettings={(tab = "general") => {
          setAppSettingsTab(tab);
          setAppSettingsOpen(true);
        }}
        activeProjectName={activeProject?.project_name}
        onBackToProjectHub={onBackToProjectHub}
        onOpenProjectSettings={onOpenProjectSettings}
        modeCounts={{
          library: workflowCounts.total,
          edit: workflowCounts.kept,
          delivery: workflowCounts.editedInPool > 0 ? workflowCounts.editedInPool : workflowCounts.kept,
        }}
        action={mode === "library" ? (
          workflowCounts.kept > 0 ? (
            <button type="button" className="btn btn-primary btn-xs"
              onClick={() => handleSendKeptToEdit(focusPhoto)}>
              进入精修 ({workflowCounts.kept}) <ArrowRight size={14} aria-hidden="true" />
            </button>
          ) : (
            <button type="button" className="btn btn-primary btn-xs" disabled={!selectedPhoto}
              onClick={() => selectedPhoto && handlePromoteAndEdit([selectedPhoto.path], focusPhoto)}>
              留片并精修 <ArrowRight size={14} aria-hidden="true" />
            </button>
          )
        ) : mode === "delivery" ? (
          <button type="button" className="btn btn-glass btn-xs" disabled={!previewSource || !canExport || isSubmitting}
            onClick={() => void handleDelivery([{
              input_path: previewSource, recipe: committedRecipe, rating: selectedCulling.rating, flag: selectedCulling.flag,
            }])}><Upload size={13} aria-hidden="true" /> 导出当前</button>
        ) : undefined}
      />

      {projectOfflinePaths.length > 0 && onOpenProjectSettings && (
        <div className="workbench-project-offline-banner" role="alert">
          <span>当前项目有 {projectOfflinePaths.length} 张原片路径离线（可能移动了文件夹或更换了盘符）。</span>
          <button type="button" className="btn btn-glass btn-xs" onClick={onOpenProjectSettings}>
            重新定位源目录
          </button>
        </div>
      )}

      {visibleNotice && <div className="workbench-notice">
        <span role="status">{visibleNotice}</span>
        <button type="button" className="link-btn icon-link" title="关闭提示" aria-label="关闭提示"
          onClick={() => { setPreviewError(null); setEditorFeedback(null); }}><X size={15} /></button>
      </div>}

      <div className="workbench-body">
        <main className="workbench-main">
          <div className="workbench-gallery" hidden={mode !== "library"}>
            <PhotoLibrary
              images={images ?? []}
              currentPath={previewSource}
              selectedPaths={selectedPaths}
              groupActions={groupActions}
              culling={culling}
              filter={cullFilter}
              onFilter={changeFilter}
              onCull={handleCull}
              onSelect={selectPhoto}
              onEdit={editPhoto}
              viewMode={libraryViewMode}
              onViewMode={setLibraryViewMode}
              cullReport={cullReport}
              effectiveGroups={effectiveGroups}
              aiByPath={aiByPath}
              manualBestPaths={manualBestPaths}
              dismissedAiPaths={dismissedAiPaths}
              hasCustomGrouping={Boolean(manualOverrides.customGroups)}
              aiAnalyzing={aiAnalyzing}
              aiProgress={aiProgress}
              aiStrategy={aiStrategy}
              onAiStrategyChange={setAiStrategy}
              canUndoAi={Boolean(aiUndoSnapshot)}
              onRunAiCull={() => void handleRunAiCull()}
              onApplyAiStrategy={() => void handleApplyAiStrategy()}
              onUndoAiApply={handleUndoAiApply}
              onSendKeptToEdit={() => handleSendKeptToEdit(focusPhoto)}
              onSetManualBest={handleSetManualBest}
              onDismissAi={handleDismissAi}
              onRestoreAi={handleRestoreAi}
              onMergeSelectedToBurst={() => handleMergeSelectedToBurst(selectedPaths)}
              onSplitFromBurst={handleSplitFromBurst}
              onResetManualGroups={handleResetManualGroups}
            />
          </div>
          <div className="workbench-editor" hidden={mode !== "edit"}>
            {mountEditor && <Suspense fallback={
              <div className="viewer-retouch-loading-mask" role="status" aria-label="加载精修工具">
                <span className="viewer-retouch-spinner" />
              </div>
            }>
            {editPoolEmptyGate ? (
              <EditQueueGate
                totalCount={workflowCounts.total}
                nonRejectedCount={workflowCounts.nonRejected}
                rejectedCount={workflowCounts.rejected}
                aiRecommendedCount={aiRecommendedCount}
                onGoLibrary={() => setMode("library")}
                onSendAllToEdit={() => handleSendAllToEdit(focusPhoto)}
                onSendAiKeptToEdit={aiRecommendedCount > 0 ? () => handleSendAiKeptToEdit(focusPhoto) : undefined}
              />
            ) : (
            <CenterViewport
              sourcePath={previewSource}
              editPreview={activePreview}
              fitPreview={activeFitPreview}
              renderedFraming={rendered?.framing ?? recipe.adjustments.framing}
              previewBusy={previewBusy}
              previewCurrent={previewCurrent || !!stagedPreview}
              previewReady={previewReady}
              stagedPreviewActive={Boolean(stagedPreview)}
              backendState={healthError ? "offline" : health ? "ready" : "connecting"}
              previewError={previewError ?? healthError}
              onRetryBackend={() => void refreshHealth()}
              livePreview={livePreview}
              onLivePreview={(enabled) => {
                if (enabled && !previewBusy) requestedPreview.current = null;
                setLivePreview(enabled);
              }}
              onPreview={() => void handlePreview()}
              zoomMode={zoomMode}
              onZoomMode={setZoomMode}
              holdingBefore={holdingBefore}
              onHoldingBefore={setHoldingBefore}
              panKeyActive={panKeyActive}
              onRequestRoi={handleRequestRoi}
              onRequestSemanticMask={requestSemanticMask}
              onDropFiles={(paths, rawFiles) => {
                if (paths.length) {
                  void handleInspectPaths(paths);
                } else if (rawFiles && rawFiles.length) {
                  setEditorFeedback(`浏览器沙箱未开放本地路径（${rawFiles[0].name}），请使用顶栏「打开文件 / 打开文件夹」或桌面端窗口拖放。`);
                }
              }}
              isDraggingOver={draggingWindow}
              recipe={recipe}
              renderedRecipe={renderedRecipeState?.path === previewSource ? renderedRecipeState.recipe : null}
              localEditorState={localEditorState}
              showClothingMask={showClothingMask}
              onLocalStroke={handleLocalStroke}
              repairEditor={repairEditor}
              onRepairStroke={handleRepairStroke}
              onPickCloneSource={(source: SourcePoint) => updateRepairEditor({ cloneSource: source })}
              selectedFace={selectedFace}
              onSelectFace={setSelectedFace}
              onQuickToolAction={handleQuickToolAction}
              cropMode={cropMode}
              draftFraming={draftFraming ?? recipe.adjustments.framing}
              onDraftFramingChange={setDraftFraming}
              onConfirmCrop={confirmCropMode}
              onCancelCrop={cancelCropMode}
              onResetCrop={resetDraftCrop}
              liquifyState={liquifyState}
              onLiquifyStroke={handleLiquifyStroke}
              onFreezeStroke={handleFreezeStroke}
              dodgeBurnState={dodgeBurnState}
              onDodgeBurnStroke={handleDodgeBurnStroke}
              freqSepState={freqSepState}
              onFreqSepLowStroke={handleFreqSepLowStroke}
              onFreqSepHighStroke={handleFreqSepHighStroke}
              onFreqSepPickCloneSource={(source: SourcePoint) => updateFreqSepState({ cloneSource: source })}
              onFreqSepPickLowSample={(sample: SourcePoint) => updateFreqSepState({ lowSamplePoint: sample })}
              onFreqSepSoloView={(view: FreqSepSoloView) => updateFreqSepState({ soloView: view })}
              onLocalUpdateLayer={handleLocalUpdateLayer}
              wbEyedropperActive={wbEyedropperActive}
              onSampleWhiteBalance={(pt) => void handleSampleWhiteBalance(pt)}
              clippingWarning={clippingWarning}
              onToggleClippingWarning={() => setClippingWarning((enabled) => !enabled)}
              softProofMode={softProofMode}
              onChangeSoftProofMode={setSoftProofMode}
              gamutWarning={gamutWarning}
              onToggleGamutWarning={() => setGamutWarning((enabled) => !enabled)}
              referencePath={referencePath}
              onChangeReferencePath={setReferencePath}
              onPickRangeColor={handlePickRangeColor}
              relightGizmoVisible={relightGizmoVisible}
              onToggleRelightGizmo={(visible) => {
                if (visible) {
                  const cur = recipe.adjustments.relight ?? defaultRelightSettings();
                  if (cur.preset === "none") {
                    const initLights = presetVirtualLights("studio_left");
                    const baseAdjustments = cropMode && draftFraming
                      ? { ...recipe.adjustments, framing: normalizeFraming(draftFraming) }
                      : recipe.adjustments;
                    deactivateInteractiveTools({ resetFreqSolo: true });
                    commitOrTrial(
                      {
                        ...recipe,
                        adjustments: {
                          ...baseAdjustments,
                          relight: {
                            ...cur,
                            preset: "custom",
                            strength: cur.strength > 0 ? cur.strength : 85,
                            key_light: initLights.key,
                            rim_light: initLights.rim,
                          },
                        },
                      },
                      "开启 3D 双光源画布追光",
                      false,
                    );
                  } else {
                    handleQuickToolAction("hand");
                  }
                }
                setRelightGizmoVisible(visible);
              }}
              onUpdateRelight={(nextRelight: RelightSettings, doCommit: boolean, label: string) => {
                commitOrTrial(
                  {
                    ...recipe,
                    adjustments: { ...recipe.adjustments, relight: nextRelight },
                  },
                  label,
                  !doCommit,
                );
              }}
              onNotice={setEditorFeedback}
            />
            )}
            </Suspense>}
            {mode === "edit" && !editPoolEmptyGate && <>
              {groupActions}
              <Filmstrip
                images={editPoolImages}
                totalLibraryCount={images?.length ?? 0}
                currentPath={previewSource}
                selectedPaths={selectedPaths}
                culling={culling}
                histories={histories}
                collapsed={filmstripCollapsed}
                onToggleCollapse={() => setFilmstripCollapsed((collapsed) => !collapsed)}
                onSelect={selectPhoto}
                onNavigate={focusPhoto}
                onSelectAll={() => visiblePaths.length && setSelection({
                  paths: visiblePaths,
                  anchor: previewSource || visiblePaths[0],
                })}
                onRemoveFromPool={(path) => handleRemoveFromEditPool(path, focusPhoto)}
                onBackToLibrary={() => setMode("library")}
              />
            </>}
          </div>
          <div className="delivery-board" hidden={mode !== "delivery"}>
            <header className="delivery-board-heading">
              <h1>导出与交付</h1>
              {previewSource && <span title={previewSource}>当前照片 · {previewSource.split(/[\\/]/).pop()}</span>}
            </header>
            <DeliveryPanel images={images ?? []} culling={culling} histories={histories}
              fallbackRecipe={committedRecipe}
              selectedPaths={deliverySelection} rule={deliveryRule} onRule={setDeliveryRule}
              isTrialActive={isTrialActive}
              onDiscardTrial={clearTrialPreview}
              sessionToneConsistency={sessionToneConsistency}
              onSessionToneConsistency={setSessionToneConsistency}
              sessionExposureWbSync={sessionExposureWbSync}
              onSessionExposureWbSync={setSessionExposureWbSync}
              canExport={canExport} isSubmitting={isSubmitting} job={activeJob} verification={deliveryVerification}
              onExport={(items) => void handleDelivery(items)} onVerify={() => void handleVerifyDelivery()}
              onApplyReview={(items) => setCulling((current) => items.reduce((updated, item) => updateCulling(
                updated, item.source_path, { rating: item.rating, flag: item.flag, comment: item.comment },
              ), current))} onNotice={setEditorFeedback}
              onEditPhoto={editPhoto}
              onGoLibrary={() => setMode("library")}
              onGoEdit={() => setMode("edit")} />
            <DeliveryJobs jobs={jobs} activeJob={activeJob} onSelectJob={setActiveJobId}
              onOpenInPhotoCraft={(path) => void handleOpenInPhotoCraft(path)} onEdit={editPhoto}
              onCancelJob={(id) => void handleCancelJob(id)}
              onRetryJob={(id) => void handleRetryJob(id)} />
          </div>
        </main>

        <aside className="workbench-inspector pc-glass-l1">
          <div className="inspector-page" hidden={mode !== "library"}>
            <GalleryInspector
              inputDir={inputDir}
              recursive={recursive}
              inspecting={inspecting}
              photo={selectedPhoto}
              analysis={previewSource ? aiByPath[previewSource] : undefined}
              burstGroup={
                previewSource
                  ? effectiveGroups.find((g) => g.photo_paths.includes(previewSource))
                  : undefined
              }
              aiAnalyzing={aiAnalyzing}
              isManualBest={Boolean(previewSource && manualBestPaths.has(previewSource))}
              isAiDismissed={Boolean(previewSource && dismissedAiPaths.has(previewSource))}
              onRunAiCull={() => void handleRunAiCull()}
              onSetManualBest={
                previewSource
                  ? () => {
                      const g = effectiveGroups.find((grp) => grp.photo_paths.includes(previewSource));
                      if (g) handleSetManualBest(g.group_id, previewSource);
                    }
                  : undefined
              }
              onDismissAi={previewSource ? () => handleDismissAi(previewSource) : undefined}
              onRestoreAi={previewSource ? () => handleRestoreAi(previewSource) : undefined}
              onSplitFromGroup={previewSource ? () => handleSplitFromBurst(previewSource) : undefined}
              outputDir={outputDir}
              onEyeSwapCreated={(newPath) => {
                const version = inspectionVersion.current;
                const existingPaths = (images ?? []).map((im) => im.path);
                const dirKey = projectPathKey(inputDir);
                void inspectPaths([newPath], false)
                  .then((res) => {
                    if (version !== inspectionVersion.current || !res.images.length) return;
                    const added = res.images[0];
                    const fileKey = projectPathKey(added.path);
                    const insideInputDir = Boolean(
                      dirKey && (fileKey === dirKey || fileKey.startsWith(`${dirKey}/`)),
                    );
                    setInspection((prev) => {
                      if (!prev) return res;
                      if (prev.images.some((im) => im.path === added.path)) return prev;
                      const nextImages = [...prev.images, added];
                      return {
                        ...prev,
                        images: nextImages,
                        supported_images: nextImages.length,
                        total_files: Math.max(prev.total_files, nextImages.length),
                      };
                    });
                    if (importScope === "paths") {
                      setImportedPaths((prev) => (prev.includes(added.path) ? prev : [...prev, added.path]));
                    } else if (!insideInputDir) {
                      setImportScope("paths");
                      setImportedPaths((prev) => {
                        const base = prev.length > 0 ? prev : existingPaths;
                        return base.includes(added.path) ? base : [...base, added.path];
                      });
                    }
                    setCulling((current) => batchFlagPhotos(current, [added.path], "keep"));
                    focusPhoto(added.path);
                  })
                  .catch(() => {});
              }}
              onInspect={(path, subfolders) => void handleInspect(path, subfolders)}
              onNotice={setEditorFeedback}
            >
              <TetherPanel
                inputDir={inputDir}
                outputDir={outputDir}
                activeProjectId={activeProject?.project_id}
                session={tetherSession}
                isStarting={tetherStarting}
                presets={presets}
                currentPresetName={recipe.preset}
                liveConfig={tetherLiveConfig}
                lastCapture={lastTetherCapture}
                onUpdateLiveConfig={(patch, opts) => void handleUpdateTetherLiveConfig(patch, opts)}
                onStart={(watchDir, sessionDir, recursiveWatch, liveOverride) =>
                  void handleStartTether(watchDir, sessionDir, recursiveWatch, liveOverride)}
                onStop={() => void handleStopTether()}
              />
              <ProjectVersionPanel activeProjectId={activeProject?.project_id} activeProjectName={activeProject?.project_name}
                inputDir={inputDir} outputDir={outputDir} computeMode={computeMode}
                images={images ?? []} culling={culling} histories={histories} fallbackRecipe={committedRecipe}
                previewPath={previewSource} onRestore={handleRestoreProject} onProjectUpdated={onProjectUpdated} onNotice={setEditorFeedback} />
              <CollaborationPanel workspace={collaboration} />
            </GalleryInspector>
          </div>
          <div className={`inspector-page edit-inspector ${editPoolEmptyGate ? "is-pool-empty" : ""}`} hidden={mode !== "edit"}>
            {mountEditor && <Suspense fallback={null}>
            <EditWorkbench
              recipe={recipe}
              onRequestSemanticMask={requestSemanticMask}
              presetDefaults={activePresetDefaults}
              presets={presets}
              presetThumbnails={presetThumbs.classicThumbs}
              presetThumbnailsLoading={presetThumbs.classicLoading}
              onSelectPreset={selectPreset}
              onChange={changeRecipe}
              canUndo={canUndo}
              onUndo={undo}
              onReset={() => {
                prefetchSchedulerRef.current?.cancelAll();
                commit(
                  createNeutralRecipe(committedRecipe),
                  "重置全部修图",
                  false,
                  createEmptyPresetStack(),
                );
                setEditorFeedback("已取消全部修图效果，恢复原图（点击「返回」可撤销）");
              }}
              historyEntries={historyEntries}
              historyIndex={historyIndex}
              onHistorySelect={jump}
              presetLibraryControls={null}
              activeSlotSummary={presetV2.activeSlotSummary || undefined}
              presetStackControls={
                <PresetStackPanel
                  recipe={recipe} stack={presetV2.activeStack} presetsV2={presetV2.presetsV2}
                  classicPresets={presets} activeClassicPreset={recipe.preset} onSelectClassicPreset={selectPreset}
                  libraryRoot={presetV2.libraryRoot || undefined} presetThumbnails={presetThumbs.v2Thumbs}
                  previewImage={activeFitPreview?.after ?? activePreview?.after}
                  onApplyPresetV2={presetV2.applyPresetV2}
                  onApplyPresetsV2Batch={presetV2.applyPresetsV2Batch}
                  onSetSlotStrength={presetV2.setSlotStrength}
                  onToggleSlotEnabled={presetV2.toggleSlotEnabled} onResetSlot={presetV2.resetSlot}
                  onClearSlot={presetV2.clearSlot} onPresetsChanged={presetV2.updatePresetsV2}
                  onApplyLegacyRecipe={(r, l) => commit(withPhotoCleanup(r, committedRecipe), l || "导入预设", false, createEmptyPresetStack())}
                  onActiveTabChange={presetV2.setActiveTab} community={presetV2.community}
                />
              }
              colorMatchControls={
                <ColorMatchPanel
                  recipe={recipe}
                  onChange={changeRecipe}
                  inputPath={previewSource}
                  activeVirtualCopyId={displayedActiveCopyId}
                  onNotice={setEditorFeedback}
                />
              }
              histogram={activeFitPreview?.histogram ?? activePreview?.histogram}
              histogramRgb={activeFitPreview?.histogram_rgb ?? activePreview?.histogram_rgb ?? null}
              exif={activeFitPreview?.exif ?? activePreview?.exif ?? null}
              autoLensProfile={activeFitPreview?.auto_lens_profile ?? activePreview?.auto_lens_profile ?? null}
              previewImage={activeFitPreview?.after ?? activePreview?.after}
              faceRegions={faceRegions}
              faceDiagnostics={faceDiagnostics}
              bodyFaceIndices={bodyFaceIndices}
              bodyToneAvailable={health?.compute.local.body_pose_model !== false &&
                health?.compute.local.clothing_segmentation !== false}
              selectedFace={selectedFace}
              geometryAvailable={!presetStack.portrait?.childSafe && presets.find((preset) => preset.name === recipe.preset)?.child_safe === false}
              onSelectFace={setSelectedFace}
              localEditorState={localEditorState}
              onLocalEditorState={updateLocalEditorState}
              onLocalSettings={changeLocalSettings}
              manualRepair={{
                state: repairEditor,
                onState: updateRepairEditor,
                onUndo: undoRepairStroke,
                onClear: clearRepairStrokes,
              }}
              clothingCoverage={activeFitPreview?.clothing_coverage ?? activePreview?.clothing_coverage ?? null}
              clothingMaskAvailable={!!(activeFitPreview?.clothing_mask ?? activePreview?.clothing_mask)}
              clothingModelAvailable={clothingModelAvailable}
              onClothingPanelActive={setClothingPanelActive}
              showClothingMask={showClothingMask}
              onShowClothingMask={setShowClothingMask}
              previewReady={previewReady}
              syncAvailableCount={syncTargets.length}
              onOpenSync={() => syncTargets.length && setSyncScope({ sourcePath: previewSource, targets: syncTargets })}
              onGoDelivery={() => {
                if (selectedPaths.size > 1) setDeliveryRule("selected");
                enterDelivery();
              }}
              brushFocusRequest={brushFocusRequest}
              wbEyedropperActive={wbEyedropperActive}
              onToggleWbEyedropper={() => handleQuickToolAction("eyedropper")}
              autoPilotBusy={autoPilotBusy}
              onRunAutoPilot={previewSource ? () => void handleRunAutoPilot() : undefined}
              cropMode={cropMode}
              draftFraming={draftFraming}
              onDraftFramingChange={setDraftFraming}
              onToggleCropMode={() => handleQuickToolAction("crop")}
              liquifyState={liquifyState}
              onLiquifyState={(patch) => {
                if (patch.active) {
                  setCropMode(false);
                  setDraftFraming(null);
                  setWbEyedropperActive(false);
                  setDodgeBurnState((current) => ({ ...current, active: false }));
                  setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
                  setRepairEditor((current) => ({ ...current, tool: null }));
                  setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
                }
                updateLiquifyState(patch);
              }}
              onUndoLiquify={handleUndoLiquify}
              onUndoFreeze={handleUndoFreeze}
              onClearLiquify={handleClearLiquify}
              onClearFreeze={handleClearFreeze}
              dodgeBurnState={dodgeBurnState}
              onDodgeBurnState={(patch) => {
                if (patch.active) {
                  setCropMode(false);
                  setDraftFraming(null);
                  setWbEyedropperActive(false);
                  setLiquifyState((current) => ({ ...current, active: false }));
                  setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
                  setRepairEditor((current) => ({ ...current, tool: null }));
                  setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
                }
                updateDodgeBurnState(patch);
              }}
              onUndoDodgeBurn={handleUndoDodgeBurn}
              onClearDodgeBurn={handleClearDodgeBurn}
              freqSepState={freqSepState}
              onFreqSepState={(patch) => {
                if (patch.active) {
                  setCropMode(false);
                  setDraftFraming(null);
                  setWbEyedropperActive(false);
                  setLiquifyState((current) => ({ ...current, active: false }));
                  setDodgeBurnState((current) => ({ ...current, active: false }));
                  setRepairEditor((current) => ({ ...current, tool: null }));
                  setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
                }
                updateFreqSepState(patch);
              }}
              onUpdateFreqSepConfig={handleUpdateFreqSepConfig}
              onUndoFreqSepLow={handleUndoFreqSepLow}
              onUndoFreqSepHigh={handleUndoFreqSepHigh}
              onClearFreqSep={handleClearFreqSep}
              acceleration={acceleration}
              relightGizmoVisible={relightGizmoVisible}
              onToggleRelightGizmo={(visible) => {
                if (visible) handleQuickToolAction("hand");
                setRelightGizmoVisible(visible);
              }}
              onOpenModelCenter={() => setAiModelCenterOpen(true)}
              virtualCopies={activePhotoCopies?.copies}
              activeVirtualCopyId={displayedActiveCopyId}
              onCreateVirtualCopy={handleCreateVirtualCopy}
              onSelectVirtualCopy={handleSelectVirtualCopy}
              onRenameVirtualCopy={handleRenameVirtualCopy}
              onDeleteVirtualCopy={handleDeleteVirtualCopy}
              inputPath={previewSource}
              outputDir={outputDir}
              cleanupDisabled={isTrialActive}
              onNotice={setEditorFeedback}
            />
            </Suspense>}
          </div>
          <div className="inspector-page" hidden={mode !== "delivery"}>
            <DeliveryInspector
              outputDir={outputDir}
              onOutputDir={setOutputDir}
              computeMode={computeMode}
              onComputeMode={setComputeMode}
              recipe={committedRecipe}
              onRecipe={changeCommittedRecipe}
              currentPhotoPath={previewSource}
              previewItems={(images ?? []).slice(0, 6).map((img) => {
                const entry = getCulling(culling, img.path);
                const hist = histories[img.path];
                const itemPreset = hist?.entries[hist.index]?.recipe.preset ?? committedRecipe.preset;
                return { path: img.path, presetName: itemPreset, rating: entry.rating };
              })}
              sessionToneConsistency={sessionToneConsistency}
              onSessionToneConsistency={setSessionToneConsistency}
              sessionExposureWbSync={sessionExposureWbSync}
              onSessionExposureWbSync={setSessionExposureWbSync}
              isSubmitting={isSubmitting}
              canRunBatch={canExport && (importScope === "paths" ? Boolean(images?.length) : !!inputDir)}
              onRunBatch={() => void handleRunBatch()}
              onNotice={setEditorFeedback}
            />
          </div>
        </aside>
      </div>

      {syncScope && <RecipeSyncDialog
        sourceName={syncScope.sourcePath.split(/[\\/]/).pop() || syncScope.sourcePath}
        targetCount={syncScope.targets.length}
        hasFaceEdits={committedRecipe.face_edits.length > 0}
        defaultSessionConsistency={sessionToneConsistency}
        busy={syncBusy}
        onClose={() => { if (!syncBusy) setSyncScope(null); }}
        onSync={(fields, enqueue, opts) => void applyPhotoSync(fields, enqueue, opts)}
      />}
      {shortcutsOpen && <ShortcutsDialog onClose={() => setShortcutsOpen(false)} />}
      <AIModelCenterDialog
        open={aiModelCenterOpen}
        onClose={() => setAiModelCenterOpen(false)}
        acceleration={acceleration}
        onAccelerationChange={setAcceleration}
        onModelsSync={handleModelsSync}
        onNotice={setEditorFeedback}
        photoPath={previewSource}
        recipe={recipe}
      />
      <MobileP2pDialog
        open={mobileP2pOpen}
        onClose={() => setMobileP2pOpen(false)}
        onAnyOnlineChange={setMobileP2pActive}
        onNotice={setEditorFeedback}
      />
      <AppSettingsDialog
        open={appSettingsOpen}
        initialTab={appSettingsTab}
        onClose={() => setAppSettingsOpen(false)}
        glassMaterial={glassMaterial}
        effectiveGlassMaterial={effectiveGlassMaterial}
        reducedTransparency={reducedTransparency}
        onChangeGlassMaterial={handleChangeGlassMaterial}
        health={health}
        healthError={healthError}
        onRefreshHealth={() => void refreshHealth()}
        acceleration={acceleration}
        onOpenModelCenter={() => setAiModelCenterOpen(true)}
        mobileP2pActive={mobileP2pActive}
        onOpenMobileP2p={() => setMobileP2pOpen(true)}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        activeProjectName={activeProject?.project_name}
        onOpenProjectSettings={onOpenProjectSettings}
        onNotice={setEditorFeedback}
      />
      <DeepLinkInstallDialog preview={presetV2.deepLink.preview} installing={presetV2.deepLink.installing} error={presetV2.deepLink.error} onConfirm={() => void presetV2.deepLink.confirmInstall()} onCancel={presetV2.deepLink.dismiss} />
      <div id="workbench-assistant" className="workbench-assistant pc-glass-l1" hidden={!assistantOpen}>
        <RightAgentDrawer open={assistantOpen} health={health} healthError={healthError} onRefreshHealth={() => void refreshHealth()}
          inputPath={previewSource} recipe={recipe} onPrepareEdit={prepareAgentEdit} onApplyEdit={applyAgentEdit} />
      </div>
    </div>
  );
}

export default App;

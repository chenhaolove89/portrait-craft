import { useCallback, useEffect, useRef, useState } from "react";
import { CenterViewport } from "./components/CenterViewport";
import { LeftControlPanel } from "./components/LeftControlPanel";
import { RightAgentDrawer } from "./components/RightAgentDrawer";
import type { LocalEditorState } from "./components/LocalBrushControls";
import {
  connectJobWebSocket,
  connectTetherWebSocket,
  fetchHealth,
  fetchPresets,
  inspectFolder,
  listJobs,
  listTetherSessions,
  openInPhotoCraft,
  previewEdits,
  submitBatchJob,
  submitDeliveryJob,
  startTetherSession,
  stopTetherSession,
  verifyDelivery,
} from "./services/client";
import { loadCulling, storeCulling, updateCulling } from "./services/culling";
import type { AgentEditProposal } from "./services/agentEdits";
import type { CullFilter, CullingPatch } from "./services/culling";
import { fromPreset } from "./services/recipes";
import { updateLocalLayer } from "./services/local";
import { useSharedWorkspace } from "./services/useSharedWorkspace";
import { useEditHistory } from "./services/useEditHistory";
import { loadWorkspace, selectInspectedPreview, storeWorkspace } from "./services/workspace";
import { inspectionFromSnapshot, mergeProjectCulling, mergeProjectHistories } from "./services/projectSnapshots";
import type { ProjectRestoreResult } from "./types/project";
import type {
  BatchJobStatus,
  BrushStroke,
  ComputeMode,
  DeliveryItem,
  DeliveryVerification,
  EditPreview,
  EditSettings,
  FaceRegion,
  FolderInspection,
  HealthReport,
  ImageTaskResult,
  PresetConfig,
  RetouchStrengths,
  TetherCapture,
  TetherSession,
  WorkbenchRecipe,
} from "./types/api";

function recipeRenderKey(recipe: WorkbenchRecipe): string {
  return JSON.stringify({
    ...recipe,
    adjustments: { ...recipe.adjustments, local_adjustments: [] },
  });
}

const ZERO_FEATURE_BODY_STRENGTHS: Pick<
  RetouchStrengths,
  | "eye_white"
  | "teeth_whitening"
  | "lip_color"
  | "eyebrow_detail"
  | "eye_size"
  | "nose_width"
  | "mouth_width"
  | "jaw_slim"
  | "body_skin_smoothing"
  | "body_skin_evenness"
  | "head_scale"
  | "shoulder_width"
  | "waist_slim"
  | "arm_slim"
  | "hip_width"
  | "leg_slim"
  | "leg_length"
  | "allow_body_reshape"
> = {
  eye_white: 0,
  teeth_whitening: 0,
  lip_color: 0,
  eyebrow_detail: 0,
  eye_size: 0,
  nose_width: 0,
  mouth_width: 0,
  jaw_slim: 0,
  body_skin_smoothing: 0,
  body_skin_evenness: 0,
  head_scale: 0,
  shoulder_width: 0,
  waist_slim: 0,
  arm_slim: 0,
  hip_width: 0,
  leg_slim: 0,
  leg_length: 0,
  allow_body_reshape: false,
};

const FALLBACK_PRESETS: PresetConfig[] = [
  {
    name: "vivid_portrait",
    display_name: "Vivid Portrait",
    description: "Deeper backgrounds, warmer skin, and a separate light adjustment for each face.",
    strengths: {
      skin_smoothing: 0.33,
      blemish_removal: 0.62,
      under_eye_cleanup: 0.24,
      dodge_burn: 0.58,
      warmth_shift: 0.16,
      highlight_recovery: 0.25,
      shadow_lift: 0.28,
      preserve_texture: 0.96,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    look: "vivid",
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "studio_portrait",
    display_name: "Studio Portrait",
    description: "Adult studio retouching with optional, explicitly enabled local face geometry.",
    strengths: {
      skin_smoothing: 0.28,
      blemish_removal: 0.5,
      under_eye_cleanup: 0.25,
      dodge_burn: 0.3,
      warmth_shift: 0.08,
      highlight_recovery: 0.3,
      shadow_lift: 0.2,
      preserve_texture: 0.92,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    look: "natural",
    child_safe: false,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "natural_family",
    display_name: "Natural Family",
    description:
      "Balanced family-documentary look with natural skin texture preservation.",
    strengths: {
      skin_smoothing: 0.22,
      blemish_removal: 0.45,
      under_eye_cleanup: 0.22,
      dodge_burn: 0.2,
      warmth_shift: 0.08,
      highlight_recovery: 0.3,
      shadow_lift: 0.2,
      preserve_texture: 0.88,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "child_safe",
    display_name: "Child Safe",
    description: "Conservative preset protecting children's skin texture and features.",
    strengths: {
      skin_smoothing: 0.08,
      blemish_removal: 0.15,
      under_eye_cleanup: 0.08,
      dodge_burn: 0.12,
      warmth_shift: 0.05,
      highlight_recovery: 0.25,
      shadow_lift: 0.18,
      preserve_texture: 0.95,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "backlit_warm",
    display_name: "Backlit Warm",
    description: "Recovers bright highlights and lifts golden-hour facial shadows.",
    strengths: {
      skin_smoothing: 0.25,
      blemish_removal: 0.45,
      under_eye_cleanup: 0.28,
      dodge_burn: 0.25,
      warmth_shift: 0.18,
      highlight_recovery: 0.45,
      shadow_lift: 0.42,
      preserve_texture: 0.85,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
];

export function App() {
  const [initialWorkspace] = useState(loadWorkspace);
  const [initialRecipe] = useState(() => {
    const key = initialWorkspace?.preview_path || "__workspace__";
    const history = initialWorkspace?.histories[key];
    return history?.entries[history.index]?.recipe ?? initialWorkspace?.active_recipe ?? fromPreset(
      FALLBACK_PRESETS.find((preset) => preset.name === "natural_family") ?? FALLBACK_PRESETS[0],
    );
  });
  const [inputDir, setInputDir] = useState(initialWorkspace?.input_dir || "D:\\Photos\\SampleShoot");
  const [outputDir, setOutputDir] = useState(
    initialWorkspace?.output_dir || "D:\\Exports\\SampleShoot_Retouched",
  );
  const [recursive, setRecursive] = useState(false);
  const [computeMode, setComputeMode] = useState<ComputeMode>(initialWorkspace?.compute_mode || "local");
  const [presets, setPresets] = useState<PresetConfig[]>(FALLBACK_PRESETS);
  const [inspection, setInspection] = useState<FolderInspection | null>(null);
  const [culling, setCulling] = useState(loadCulling);
  const [cullFilter, setCullFilter] = useState<CullFilter>("all");
  const [jobs, setJobs] = useState<BatchJobStatus[]>([]);
  const [deliveryVerification, setDeliveryVerification] = useState<DeliveryVerification | null>(null);
  const [tetherSession, setTetherSession] = useState<TetherSession | null>(null);
  const [tetherStarting, setTetherStarting] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [selectedResult, setSelectedResult] = useState<ImageTaskResult | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [health, setHealth] = useState<HealthReport | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [editorFeedback, setEditorFeedback] = useState<string | null>(null);
  const [previewPath, setPreviewPath] = useState(initialWorkspace?.preview_path || "");
  const [editPreview, setEditPreview] = useState<EditPreview | null>(null);
  const [agentPreview, setAgentPreview] = useState<{
    id: string;
    recipe: WorkbenchRecipe;
    preview: EditPreview;
  } | null>(null);
  const [showClothingMask, setShowClothingMask] = useState(false);
  const [localEditorState, setLocalEditorState] = useState<LocalEditorState>({
    layerId: null,
    toolActive: false,
    showMask: true,
    brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
  });
  const [faceRegions, setFaceRegions] = useState<FaceRegion[]>([]);
  const [bodyFaceIndices, setBodyFaceIndices] = useState<Array<number | null>>([]);
  const [selectedFace, setSelectedFace] = useState<number | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const previewVersion = useRef(0);
  const previewRecipeRef = useRef<string | null>(null);
  const inspectionVersion = useRef(0);
  const jobSocketsRef = useRef<Record<string, WebSocket>>({});
  const tetherSocketRef = useRef<WebSocket | null>(null);
  const seenTetherCapturesRef = useRef(new Set<string>());
  const persistenceErrorShown = useRef(false);
  const persistenceTrimShown = useRef(false);
  const cullingPersistenceErrorShown = useRef(false);
  const previewSource = previewPath || selectedResult?.source_path || "";
  const fallbackRecipeRef = useRef(initialRecipe);
  const {
    recipe,
    histories,
    historyEntries,
    historyIndex,
    canUndo,
    canRedo,
    commit,
    undo,
    redo,
    jump,
    replaceHistories,
  } = useEditHistory(previewSource, fallbackRecipeRef.current, initialWorkspace?.histories ?? {});
  fallbackRecipeRef.current = recipe;

  const refreshHealth = useCallback(async () => {
    try {
      const report = await fetchHealth();
      setHealth(report);
      setHealthError(null);
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : "Backend unavailable");
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void fetchPresets()
      .then((loaded) => {
        if (loaded.length > 0) {
          setPresets(loaded);
          if (!initialWorkspace && !loaded.some((preset) => preset.name === recipe.preset)) {
            commit(fromPreset(loaded[0]), `Preset: ${loaded[0].display_name}`);
          }
        }
      })
      .catch(() => {
        // retain fallback preset metadata while offline
      });
    void listJobs()
      .then((loadedJobs) => {
        setJobs(loadedJobs);
        if (loadedJobs.length > 0) {
          setActiveJobId(loadedJobs[0].job_id);
          if (loadedJobs[0].results.length > 0) {
            setSelectedResult(loadedJobs[0].results[0]);
          }
        }
      })
      .catch(() => {
        // ignore initial offline state
      });

    return () => {
      Object.values(jobSocketsRef.current).forEach((ws) => ws.close());
    };
  }, [refreshHealth]);

  const upsertJob = useCallback((updated: BatchJobStatus) => {
    setJobs((prev) => {
      const idx = prev.findIndex((j) => j.job_id === updated.job_id);
      if (idx === -1) return [updated, ...prev];
      const next = [...prev];
      next[idx] = updated;
      return next;
    });
    setSelectedResult((current) => {
      if (!current) {
        return updated.results.find((r) => r.status === "succeeded") || updated.results[0] || null;
      }
      const refreshed = updated.results.find((r) => r.source_path === current.source_path);
      return refreshed || current;
    });
  }, []);

  const discardPreview = useCallback(() => {
    previewVersion.current += 1;
    previewRecipeRef.current = null;
    setEditPreview(null);
    setAgentPreview(null);
    setShowClothingMask(false);
  }, []);

  const handleSharedChange = useCallback((path: string) => {
    if (path === previewSource) discardPreview();
  }, [discardPreview, previewSource]);
  const collaboration = useSharedWorkspace({
    imagePaths: inspection?.images.map((image) => image.path) ?? [],
    previewPath: previewSource,
    fallbackRecipe: recipe,
    histories,
    culling,
    replaceHistories,
    onCulling: setCulling,
    onRemoteChange: handleSharedChange,
  });

  const changeRecipe = useCallback((updated: WorkbenchRecipe, label = "Adjustments") => {
    commit(updated, label);
    discardPreview();
  }, [commit, discardPreview]);

  const changeLocalSettings = useCallback((settings: EditSettings, label = "Local adjustment") => {
    commit({ ...recipe, adjustments: settings }, label);
  }, [commit, recipe]);

  const handleLocalStroke = useCallback((layerId: string, stroke: BrushStroke) => {
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        local_adjustments: updateLocalLayer(
          recipe.adjustments.local_adjustments,
          layerId,
          (layer) => ({ ...layer, strokes: [...layer.strokes, stroke].slice(-64) }),
        ),
      },
    }, stroke.mode === "erase" ? "Erase local mask" : "Paint local mask", false);
  }, [commit, recipe]);

  const updateLocalEditorState = useCallback((patch: Partial<LocalEditorState>) => {
    setLocalEditorState((current) => ({ ...current, ...patch }));
  }, []);

  const selectPreset = (name: string) => {
    const selected = presets.find((preset) => preset.name === name);
    if (selected) changeRecipe(fromPreset(selected), `Preset: ${selected.display_name}`);
  };

  const changeInputDir = (value: string) => {
    inspectionVersion.current += 1;
    setInputDir(value);
    setInspection(null);
    setPreviewPath("");
    restoredPreviewPending.current = false;
    discardPreview();
  };

  const handleInspect = useCallback(async () => {
    const requestId = ++inspectionVersion.current;
    try {
      const res = await inspectFolder(inputDir, recursive);
      if (requestId !== inspectionVersion.current) return;
      setInspection(res);
      const preserveRestored = restoredPreviewPending.current;
      restoredPreviewPending.current = false;
      setPreviewPath((current) => selectInspectedPreview(
        current, res.images.map((image) => image.path), preserveRestored,
      ));
      discardPreview();
      setEditorFeedback(null);
    } catch (err) {
      if (requestId === inspectionVersion.current) {
        setEditorFeedback(err instanceof Error ? err.message : "Failed to inspect folder");
      }
    }
  }, [discardPreview, inputDir, recursive]);

  const restoredInputDir = useRef(false);
  const restoredPreviewPending = useRef(Boolean(initialWorkspace?.preview_path));
  useEffect(() => {
    if (restoredInputDir.current || !initialWorkspace?.input_dir) return;
    restoredInputDir.current = true;
    void handleInspect();
  }, [handleInspect, initialWorkspace]);

  useEffect(() => {
    setFaceRegions([]);
    setBodyFaceIndices([]);
    setSelectedFace(null);
  }, [previewSource]);

  const previousPreviewSource = useRef(previewSource);
  useEffect(() => {
    if (previousPreviewSource.current === previewSource) return;
    previousPreviewSource.current = previewSource;
    setLocalEditorState((current) => ({ ...current, layerId: null, toolActive: false }));
    if (!histories[previewSource || "__workspace__"] && recipe.adjustments.local_adjustments.length > 0) {
      commit({
        ...recipe,
        adjustments: { ...recipe.adjustments, local_adjustments: [] },
      }, "Start image without inherited masks");
    }
  }, [commit, histories, previewSource, recipe]);

  const nonLocalRecipeSignature = recipeRenderKey(recipe);
  useEffect(() => {
    if (previewRecipeRef.current === nonLocalRecipeSignature) return;
    discardPreview();
  }, [discardPreview, nonLocalRecipeSignature]);

  const handleCull = useCallback((path: string, patch: CullingPatch) => {
    setCulling((current) => updateCulling(current, path, patch));
  }, []);

  useEffect(() => {
    try {
      storeCulling(culling);
    } catch {
      if (!cullingPersistenceErrorShown.current) {
        cullingPersistenceErrorShown.current = true;
        setEditorFeedback("Culling decisions could not be saved. Keep this window open and free some browser storage.");
      }
    }
  }, [culling]);

  useEffect(() => {
    try {
      const saved = storeWorkspace({
        version: 1,
        input_dir: inputDir,
        output_dir: outputDir,
        compute_mode: computeMode,
        preview_path: previewSource,
        active_recipe: recipe,
        histories,
      });
      if (saved.trimmed && !persistenceTrimShown.current) {
        persistenceTrimShown.current = true;
        setEditorFeedback("Browser storage is nearly full. Older undo steps were trimmed; the current edits were saved.");
      }
    } catch {
      if (!persistenceErrorShown.current) {
        persistenceErrorShown.current = true;
        setEditorFeedback("Workspace could not be saved. Export your custom presets before closing.");
      }
    }
  }, [computeMode, histories, inputDir, outputDir, previewSource, recipe]);

  useEffect(() => {
    const handleHistoryShortcut = (event: KeyboardEvent) => {
      if ((!event.ctrlKey && !event.metaKey) || event.altKey) return;
      const target = event.target;
      if (target instanceof HTMLElement && (target.isContentEditable ||
        ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))) return;
      const key = event.key.toLowerCase();
      if (key === "z" && !event.shiftKey && canUndo) {
        event.preventDefault();
        undo();
      } else if ((key === "y" || (key === "z" && event.shiftKey)) && canRedo) {
        event.preventDefault();
        redo();
      }
    };
    window.addEventListener("keydown", handleHistoryShortcut);
    return () => window.removeEventListener("keydown", handleHistoryShortcut);
  }, [canRedo, canUndo, redo, undo]);

  const handlePreview = async () => {
    if (!previewSource) return;
    const requestId = ++previewVersion.current;
    setPreviewBusy(true);
    setAgentPreview(null);
    setShowClothingMask(false);
    setEditorFeedback(null);
    try {
      const preview = await previewEdits(previewSource, recipe);
      if (requestId === previewVersion.current) {
        previewRecipeRef.current = recipeRenderKey(recipe);
        setEditPreview(preview);
        setFaceRegions(preview.face_regions);
        setBodyFaceIndices(preview.body_face_indices ?? []);
        setSelectedFace((current) => current !== null &&
          preview.face_regions.some((region) => region.face_index === current) ? current : null);
      }
    } catch (err) {
      if (requestId === previewVersion.current) {
        setEditorFeedback(err instanceof Error ? err.message : "Preview render failed");
      }
    } finally {
      if (requestId === previewVersion.current) setPreviewBusy(false);
    }
  };

  const prepareAgentEdit = useCallback(async (proposal: AgentEditProposal) => {
    if (proposal.sourcePath !== previewSource) {
      throw new Error("The selected photo changed before the AI preview started. Request the edit again.");
    }
    const requestId = ++previewVersion.current;
    setPreviewBusy(true);
    setAgentPreview(null);
    setShowClothingMask(false);
    setEditorFeedback(null);
    try {
      const preview = await previewEdits(proposal.sourcePath, proposal.recipe);
      if (requestId !== previewVersion.current) {
        throw new Error("This AI preview was superseded by a newer workspace change.");
      }
      previewRecipeRef.current = recipeRenderKey(proposal.recipe);
      setEditPreview(preview);
      setAgentPreview({ id: proposal.id, recipe: proposal.recipe, preview });
      setFaceRegions(preview.face_regions);
      setBodyFaceIndices(preview.body_face_indices ?? []);
      setSelectedFace(null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "AI preview render failed";
      if (requestId === previewVersion.current) setEditorFeedback(message);
      throw err;
    } finally {
      if (requestId === previewVersion.current) setPreviewBusy(false);
    }
  }, [previewSource]);

  const applyAgentEdit = useCallback((proposal: AgentEditProposal) => {
    if (proposal.sourcePath !== previewSource || agentPreview?.id !== proposal.id) {
      setEditorFeedback("The AI preview is stale. Select its source photo and request the edit again.");
      return false;
    }
    commit(proposal.recipe, `AI: ${proposal.changes.join("; ").slice(0, 100)}`);
    setEditPreview(agentPreview.preview);
    setAgentPreview(null);
    setEditorFeedback("AI proposal added to undo history. Camera originals were not changed.");
    return true;
  }, [agentPreview, commit, previewSource]);

  const handleTetherCapture = useCallback(async (capture: TetherCapture, directory: string) => {
    const requestId = ++inspectionVersion.current;
    try {
      const result = await inspectFolder(directory);
      if (requestId !== inspectionVersion.current) return;
      setInspection(result);
      setPreviewPath(capture.imported_path);
      discardPreview();
      setEditorFeedback(`Captured and verified: ${capture.filename}. Camera files were not changed.`);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Unable to load the imported capture");
    }
  }, [discardPreview]);

  const attachTether = useCallback((session: TetherSession) => {
    setTetherSession(session);
    tetherSocketRef.current?.close();
    if (session.captured_count > 0) {
      const requestId = ++inspectionVersion.current;
      void inspectFolder(session.session_dir).then((result) => {
        if (requestId === inspectionVersion.current) setInspection(result);
      }).catch(() => {
        // A capture directory may have been moved; the session state remains visible.
      });
    }
    tetherSocketRef.current = connectTetherWebSocket(session.session_id, (update) => {
      setTetherSession(update.session);
      if (update.capture && !seenTetherCapturesRef.current.has(update.capture.capture_id)) {
        seenTetherCapturesRef.current.add(update.capture.capture_id);
        void handleTetherCapture(update.capture, update.session.session_dir);
      } else if (update.event_type === "error") {
        setEditorFeedback(update.message);
      }
    }, () => {
      setTetherSession((current) => current?.status === "watching" ? {
        ...current,
        status: "error",
        last_error: "Connection closed. Reconnect to confirm the capture session state.",
      } : current);
    });
  }, [handleTetherCapture]);

  useEffect(() => {
    void listTetherSessions().then((sessions) => {
      const watching = sessions.find((session) => session.status === "watching");
      if (watching) attachTether(watching);
    }).catch(() => {
      // The ordinary offline backend state is already shown in the agent drawer.
    });
  }, [attachTether]);

  useEffect(() => () => tetherSocketRef.current?.close(), []);

  const handleStartTether = async (watchDir: string, sessionDir: string, recursiveWatch: boolean) => {
    setTetherStarting(true);
    setEditorFeedback(null);
    try {
      if (tetherSession?.status === "error") {
        const sessions = await listTetherSessions();
        const existing = sessions.find((session) => session.session_id === tetherSession.session_id);
        if (existing) {
          attachTether(existing);
          return;
        }
      }
      const session = await startTetherSession(watchDir, sessionDir, recursiveWatch);
      attachTether(session);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Unable to start tethered capture");
    } finally {
      setTetherStarting(false);
    }
  };

  const handleStopTether = async () => {
    if (!tetherSession) return;
    setTetherStarting(true);
    try {
      setTetherSession(await stopTetherSession(tetherSession.session_id));
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Unable to stop tethered capture");
    } finally {
      setTetherStarting(false);
    }
  };

  const handleRunBatch = async () => {
    setIsSubmitting(true);
    setEditorFeedback(null);
    discardPreview();
    try {
      const job = await submitBatchJob({
        input_dir: inputDir,
        output_dir: outputDir,
        ...recipe,
        compute_mode: computeMode,
        recursive,
      });
      upsertJob(job);
      setActiveJobId(job.job_id);
      setSelectedResult(job.results[0] || null);
      setPreviewPath(job.results[0]?.source_path || "");

      const ws = connectJobWebSocket(
        job.job_id,
        (snapshot) => upsertJob(snapshot),
        () => {
          delete jobSocketsRef.current[job.job_id];
        }
      );
      jobSocketsRef.current[job.job_id] = ws;
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Batch submission failed");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDelivery = async (items: DeliveryItem[]) => {
    setIsSubmitting(true);
    setEditorFeedback(null);
    setDeliveryVerification(null);
    discardPreview();
    try {
      const job = await submitDeliveryJob({
        output_dir: outputDir,
        items,
        compute_mode: computeMode,
      });
      upsertJob(job);
      setActiveJobId(job.job_id);
      // Do not change the photo currently being edited when a delivery starts.
      setSelectedResult(null);
      const ws = connectJobWebSocket(job.job_id, upsertJob, () => {
        delete jobSocketsRef.current[job.job_id];
      });
      jobSocketsRef.current[job.job_id]?.close();
      jobSocketsRef.current[job.job_id] = ws;
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Selection delivery submission failed");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleVerifyDelivery = async () => {
    const job = jobs.find((candidate) => candidate.job_id === activeJobId);
    if (!job?.delivery_manifest_path) return;
    try {
      const report = await verifyDelivery(job.job_id);
      setDeliveryVerification(report);
      setEditorFeedback(report.valid
        ? `Delivery verified: ${report.checked_files} files match their SHA-256 checksums.`
        : "Delivery verification failed. Review the reported files before handing them off.");
    } catch (err) {
      setDeliveryVerification(null);
      setEditorFeedback(err instanceof Error ? err.message : "Delivery verification failed");
    }
  };

  const handleOpenInPhotoCraft = async (targetPath: string) => {
    try {
      const res = await openInPhotoCraft(targetPath);
      setEditorFeedback(res.message);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Failed to launch PhotoCraft");
    }
  };

  const handleRestoreProject = useCallback(async (result: ProjectRestoreResult) => {
    if (!result.can_restore) throw new Error("项目依赖检查未通过，当前工作台没有被替换。");
    const { snapshot } = result;
    const requestId = ++inspectionVersion.current;
    restoredPreviewPending.current = true;
    setInputDir(snapshot.input_dir);
    setOutputDir(snapshot.output_dir);
    setComputeMode(snapshot.compute_mode);
    setPreviewPath(snapshot.selected_path || snapshot.images[0].source_path);
    setSelectedResult(null);
    setDeliveryVerification(null);
    setCullFilter("all");
    replaceHistories((current) => mergeProjectHistories(current, snapshot));
    setCulling((current) => mergeProjectCulling(current, snapshot));
    setInspection(inspectionFromSnapshot(snapshot));
    setFaceRegions([]);
    setBodyFaceIndices([]);
    setSelectedFace(null);
    setLocalEditorState((current) => ({ ...current, layerId: null, toolActive: false }));
    discardPreview();
    setEditorFeedback(`已恢复第 ${snapshot.version} 版，正在刷新图库…`);
    try {
      const inspected = await inspectFolder(snapshot.input_dir, recursive);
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
  }, [discardPreview, recursive, replaceHistories]);

  const activeJob = jobs.find((j) => j.job_id === activeJobId) || null;

  return (
    <div className="studio-shell">
      <LeftControlPanel
        inputDir={inputDir}
        outputDir={outputDir}
        recursive={recursive}
        selectedPreset={recipe.preset}
        computeMode={computeMode}
        presets={presets}
        inspection={inspection}
        culling={culling}
        histories={histories}
        collaboration={collaboration}
        onRestoreProject={handleRestoreProject}
        onNotice={setEditorFeedback}
        jobs={jobs}
        activeJobId={activeJobId}
        isSubmitting={isSubmitting}
        recipe={recipe}
        previewImage={editPreview?.after}
        localEditorState={localEditorState}
        onLocalEditorState={updateLocalEditorState}
        onLocalSettings={changeLocalSettings}
        previewReady={!!editPreview}
        clothingCoverage={editPreview?.clothing_coverage ?? null}
        clothingMaskAvailable={!!editPreview?.clothing_mask}
        showClothingMask={showClothingMask}
        onShowClothingMask={setShowClothingMask}
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={undo}
        onRedo={redo}
        historyEntries={historyEntries}
        historyIndex={historyIndex}
        onHistorySelect={jump}
        previewPath={previewSource}
        previewBusy={previewBusy}
        faceRegions={faceRegions}
        bodyFaceIndices={bodyFaceIndices}
        selectedFace={selectedFace}
        onSelectFace={setSelectedFace}
        onChangeInputDir={changeInputDir}
        onChangeOutputDir={setOutputDir}
        onChangeRecursive={(value) => { setRecursive(value); setInspection(null); discardPreview(); }}
        onChangePreset={selectPreset}
        onChangeComputeMode={setComputeMode}
        onInspect={() => void handleInspect()}
        onRunBatch={() => void handleRunBatch()}
        onRecipe={changeRecipe}
        onResetRecipe={() => selectPreset(recipe.preset)}
        onPreview={() => void handlePreview()}
        onPreviewPath={(path) => { setPreviewPath(path); discardPreview(); }}
        onSelectJob={(jobId) => {
          setActiveJobId(jobId);
          const found = jobs.find((j) => j.job_id === jobId);
          setSelectedResult(found?.results[0] || null);
          setPreviewPath(found?.results[0]?.source_path || "");
          discardPreview();
        }}
      />

      <CenterViewport
        activeJob={activeJob}
        selectedResult={selectedResult}
        editorFeedback={editorFeedback}
        editPreview={editPreview}
        recipe={recipe}
        localEditorState={localEditorState}
        showClothingMask={showClothingMask}
        onLocalStroke={handleLocalStroke}
        selectedFace={selectedFace}
        sourcePath={previewSource}
        inspection={inspection}
        culling={culling}
        cullFilter={cullFilter}
        onCullFilter={setCullFilter}
        onCull={handleCull}
        onPreviewPath={(path) => { setPreviewPath(path); discardPreview(); }}
        onSelectFace={setSelectedFace}
        onClosePreview={discardPreview}
        onSelectResult={(result) => {
          setSelectedResult(result);
          setPreviewPath(result.source_path);
          discardPreview();
        }}
        onOpenInPhotoCraft={(path) => void handleOpenInPhotoCraft(path)}
        delivery={{
          histories,
          fallbackRecipe: recipe,
          isSubmitting,
          job: activeJob,
          verification: deliveryVerification,
          onExport: (items) => void handleDelivery(items),
          onVerify: () => void handleVerifyDelivery(),
          onApplyReview: (items) => {
            setCulling((current) => items.reduce((updated, item) => updateCulling(
              updated, item.source_path,
              { rating: item.rating, flag: item.flag, comment: item.comment },
            ), current));
          },
          onNotice: setEditorFeedback,
        }}
        tether={{
          inputDir,
          outputDir,
          session: tetherSession,
          isStarting: tetherStarting,
          onStart: (watchDir, sessionDir, recursiveWatch) => void handleStartTether(watchDir, sessionDir, recursiveWatch),
          onStop: () => void handleStopTether(),
        }}
      />

      <RightAgentDrawer
        health={health}
        healthError={healthError}
        onRefreshHealth={() => void refreshHealth()}
        inputPath={previewSource}
        recipe={recipe}
        onPrepareEdit={prepareAgentEdit}
        onApplyEdit={applyAgentEdit}
      />
    </div>
  );
}

export default App;

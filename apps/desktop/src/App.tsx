import { useCallback, useEffect, useRef, useState } from "react";
import { CenterViewport } from "./components/CenterViewport";
import { LeftControlPanel } from "./components/LeftControlPanel";
import { RightAgentDrawer } from "./components/RightAgentDrawer";
import type { LocalEditorState } from "./components/LocalBrushControls";
import {
  connectJobWebSocket,
  fetchHealth,
  fetchPresets,
  inspectFolder,
  listJobs,
  openInPhotoCraft,
  previewEdits,
  submitBatchJob,
} from "./services/client";
import type { AgentEditProposal } from "./services/agentEdits";
import { fromPreset } from "./services/recipes";
import { updateLocalLayer } from "./services/local";
import { useEditHistory } from "./services/useEditHistory";
import { loadWorkspace, selectInspectedPreview, storeWorkspace } from "./services/workspace";
import type {
  BatchJobStatus,
  BrushStroke,
  ComputeMode,
  EditPreview,
  EditSettings,
  FaceRegion,
  FolderInspection,
  HealthReport,
  ImageTaskResult,
  PresetConfig,
  RetouchStrengths,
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
  const [jobs, setJobs] = useState<BatchJobStatus[]>([]);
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
  const persistenceErrorShown = useRef(false);
  const persistenceTrimShown = useRef(false);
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

  const handleOpenInPhotoCraft = async (targetPath: string) => {
    try {
      const res = await openInPhotoCraft(targetPath);
      setEditorFeedback(res.message);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Failed to launch PhotoCraft");
    }
  };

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
        onSelectFace={setSelectedFace}
        onClosePreview={discardPreview}
        onSelectResult={(result) => {
          setSelectedResult(result);
          setPreviewPath(result.source_path);
          discardPreview();
        }}
        onOpenInPhotoCraft={(path) => void handleOpenInPhotoCraft(path)}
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

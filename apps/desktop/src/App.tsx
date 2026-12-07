import { useCallback, useEffect, useRef, useState } from "react";
import { CenterViewport } from "./components/CenterViewport";
import { LeftControlPanel } from "./components/LeftControlPanel";
import { RightAgentDrawer } from "./components/RightAgentDrawer";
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
import { fromPreset } from "./services/recipes";
import type {
  BatchJobStatus,
  ComputeMode,
  EditPreview,
  FaceRegion,
  FolderInspection,
  HealthReport,
  ImageTaskResult,
  PresetConfig,
  RetouchStrengths,
  WorkbenchRecipe,
} from "./types/api";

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
  const [inputDir, setInputDir] = useState("D:\\Photos\\SampleShoot");
  const [outputDir, setOutputDir] = useState("D:\\Exports\\SampleShoot_Retouched");
  const [recursive, setRecursive] = useState(false);
  const [recipe, setRecipe] = useState(() => fromPreset(
    FALLBACK_PRESETS.find((preset) => preset.name === "natural_family") ?? FALLBACK_PRESETS[0],
  ));
  const [computeMode, setComputeMode] = useState<ComputeMode>("local");
  const [presets, setPresets] = useState<PresetConfig[]>(FALLBACK_PRESETS);
  const [inspection, setInspection] = useState<FolderInspection | null>(null);
  const [jobs, setJobs] = useState<BatchJobStatus[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [selectedResult, setSelectedResult] = useState<ImageTaskResult | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [health, setHealth] = useState<HealthReport | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [editorFeedback, setEditorFeedback] = useState<string | null>(null);
  const [previewPath, setPreviewPath] = useState("");
  const [editPreview, setEditPreview] = useState<EditPreview | null>(null);
  const [showClothingMask, setShowClothingMask] = useState(false);
  const [faceRegions, setFaceRegions] = useState<FaceRegion[]>([]);
  const [bodyFaceIndices, setBodyFaceIndices] = useState<Array<number | null>>([]);
  const [selectedFace, setSelectedFace] = useState<number | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const previewVersion = useRef(0);
  const inspectionVersion = useRef(0);
  const jobSocketsRef = useRef<Record<string, WebSocket>>({});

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
          setRecipe((current) =>
            loaded.some((preset) => preset.name === current.preset) ? current : fromPreset(loaded[0]),
          );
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

  const discardPreview = () => {
    previewVersion.current += 1;
    setEditPreview(null);
    setShowClothingMask(false);
  };

  const changeRecipe = (updated: WorkbenchRecipe) => {
    setRecipe(updated);
    discardPreview();
  };

  const selectPreset = (name: string) => {
    const selected = presets.find((preset) => preset.name === name);
    if (selected) changeRecipe(fromPreset(selected));
  };

  const changeInputDir = (value: string) => {
    inspectionVersion.current += 1;
    setInputDir(value);
    setInspection(null);
    setPreviewPath("");
    discardPreview();
  };

  const handleInspect = async () => {
    const requestId = ++inspectionVersion.current;
    try {
      const res = await inspectFolder(inputDir, recursive);
      if (requestId !== inspectionVersion.current) return;
      setInspection(res);
      setPreviewPath(res.images[0]?.path || "");
      discardPreview();
      setEditorFeedback(null);
    } catch (err) {
      if (requestId === inspectionVersion.current) {
        setEditorFeedback(err instanceof Error ? err.message : "Failed to inspect folder");
      }
    }
  };

  const previewSource = previewPath || selectedResult?.source_path || "";
  useEffect(() => {
    setFaceRegions([]);
    setBodyFaceIndices([]);
    setSelectedFace(null);
  }, [previewSource]);

  const handlePreview = async () => {
    if (!previewSource) return;
    const requestId = ++previewVersion.current;
    setPreviewBusy(true);
    setShowClothingMask(false);
    setEditorFeedback(null);
    try {
      const preview = await previewEdits(previewSource, recipe);
      if (requestId === previewVersion.current) {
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
        previewPath={previewSource}
        previewBusy={previewBusy}
        faceRegions={faceRegions}
        bodyFaceIndices={bodyFaceIndices}
        selectedFace={selectedFace}
        clothingCoverage={editPreview?.clothing_coverage ?? null}
        clothingMaskAvailable={!!editPreview?.clothing_mask}
        showClothingMask={showClothingMask}
        onShowClothingMask={setShowClothingMask}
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
          discardPreview();
        }}
      />

      <CenterViewport
        activeJob={activeJob}
        selectedResult={selectedResult}
        editorFeedback={editorFeedback}
        editPreview={editPreview}
        showClothingMask={showClothingMask}
        selectedFace={selectedFace}
        onSelectFace={setSelectedFace}
        onClosePreview={discardPreview}
        onSelectResult={(result) => { setSelectedResult(result); discardPreview(); }}
        onOpenInPhotoCraft={(path) => void handleOpenInPhotoCraft(path)}
      />

      <RightAgentDrawer
        health={health}
        healthError={healthError}
        onRefreshHealth={() => void refreshHealth()}
      />
    </div>
  );
}

export default App;

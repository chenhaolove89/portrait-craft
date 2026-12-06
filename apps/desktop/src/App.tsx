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
  submitBatchJob,
} from "./services/client";
import type {
  BatchJobStatus,
  ComputeMode,
  FolderInspection,
  HealthReport,
  ImageTaskResult,
  PresetConfig,
} from "./types/api";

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
      allow_liquify: false,
      allow_face_reshape: false,
    },
    look: "vivid",
    child_safe: true,
    export_format: "jpg",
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
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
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
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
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
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
];

export function App() {
  const [inputDir, setInputDir] = useState("D:\\Photos\\SampleShoot");
  const [outputDir, setOutputDir] = useState("D:\\Exports\\SampleShoot_Retouched");
  const [selectedPreset, setSelectedPreset] = useState("natural_family");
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
          setSelectedPreset((current) =>
            loaded.some((preset) => preset.name === current) ? current : loaded[0].name,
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

  const handleInspect = async () => {
    try {
      const res = await inspectFolder(inputDir);
      setInspection(res);
      setEditorFeedback(null);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Failed to inspect folder");
    }
  };

  const handleRunBatch = async () => {
    setIsSubmitting(true);
    setEditorFeedback(null);
    try {
      const job = await submitBatchJob({
        input_dir: inputDir,
        output_dir: outputDir,
        preset: selectedPreset,
        compute_mode: computeMode,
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
        selectedPreset={selectedPreset}
        computeMode={computeMode}
        presets={presets}
        inspection={inspection}
        jobs={jobs}
        activeJobId={activeJobId}
        isSubmitting={isSubmitting}
        onChangeInputDir={setInputDir}
        onChangeOutputDir={setOutputDir}
        onChangePreset={setSelectedPreset}
        onChangeComputeMode={setComputeMode}
        onInspect={() => void handleInspect()}
        onRunBatch={() => void handleRunBatch()}
        onSelectJob={(jobId) => {
          setActiveJobId(jobId);
          const found = jobs.find((j) => j.job_id === jobId);
          setSelectedResult(found?.results[0] || null);
        }}
      />

      <CenterViewport
        activeJob={activeJob}
        selectedResult={selectedResult}
        editorFeedback={editorFeedback}
        onSelectResult={setSelectedResult}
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

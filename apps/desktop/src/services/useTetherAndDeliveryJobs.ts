import { useCallback, useEffect, useRef, useState } from "react";
import type { MutableRefObject } from "react";
import {
  cancelJob,
  connectJobWebSocket,
  connectTetherWebSocket,
  inspectFolder,
  listTetherSessions,
  openInPhotoCraft,
  retryJob,
  startTetherSession,
  stopTetherSession,
  submitBatchJob,
  submitDeliveryJob,
  verifyDelivery,
} from "./client";
import type { JobSocketHandle } from "./client";
import {
  buildBatchPayload,
  chunkDeliveryItems,
  findDuplicateOutputStem,
  resolveChunkedDeliverySessionContext,
} from "./delivery";
import type { ImportScope } from "./delivery";
import { hasManualEdits } from "./manualRepair";
import type {
  BatchJobStatus,
  ComputeMode,
  DeliveryItem,
  DeliveryVerification,
  FolderInspection,
  PresetConfig,
  TetherCapture,
  TetherSession,
  WorkbenchRecipe,
} from "../types/api";

function cleanFolderPath(path: string): string {
  return path.trim().replace(/^"(.*)"$/, "$1");
}

export interface UseTetherAndDeliveryJobsParams {
  inputDir: string;
  outputDir: string;
  importScope: ImportScope;
  recursive: boolean;
  images: FolderInspection["images"] | undefined;
  recipe: WorkbenchRecipe;
  presets: PresetConfig[];
  computeMode: ComputeMode;
  sessionToneConsistency: boolean;
  sessionExposureWbSync: boolean;
  inspectionVersionRef: MutableRefObject<number>;
  activeInspectionFolderRef: MutableRefObject<string>;
  restoredSnapshotScopeRef: MutableRefObject<boolean>;
  cullAbortRef: MutableRefObject<AbortController | null>;
  onResetAiCullForSwitch: () => void;
  setImportScope: (scope: ImportScope) => void;
  setImportedPaths: (paths: string[]) => void;
  setInputDir: (dir: string) => void;
  setRecursive: (rec: boolean) => void;
  setInspection: (inspection: FolderInspection) => void;
  setPreviewPath: (path: string) => void;
  discardPreview: () => void;
  setEditorFeedback: (message: string | null) => void;
}

export function useTetherAndDeliveryJobs({
  inputDir,
  outputDir,
  importScope,
  recursive,
  images,
  recipe,
  presets,
  computeMode,
  sessionToneConsistency,
  sessionExposureWbSync,
  inspectionVersionRef,
  activeInspectionFolderRef,
  restoredSnapshotScopeRef,
  cullAbortRef,
  onResetAiCullForSwitch,
  setImportScope,
  setImportedPaths,
  setInputDir,
  setRecursive,
  setInspection,
  setPreviewPath,
  discardPreview,
  setEditorFeedback,
}: UseTetherAndDeliveryJobsParams) {
  const [jobs, setJobs] = useState<BatchJobStatus[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [deliveryVerification, setDeliveryVerification] = useState<DeliveryVerification | null>(null);
  const [tetherSession, setTetherSession] = useState<TetherSession | null>(null);
  const [tetherStarting, setTetherStarting] = useState(false);
  const jobSocketsRef = useRef<Record<string, JobSocketHandle>>({});
  const tetherSocketRef = useRef<WebSocket | null>(null);
  const seenTetherCapturesRef = useRef(new Set<string>());

  useEffect(() => () => {
    Object.values(jobSocketsRef.current).forEach((ws) => ws.close());
  }, []);

  useEffect(() => () => tetherSocketRef.current?.close(), []);

  const hydrateLoadedJobs = useCallback((loadedJobs: BatchJobStatus[]) => {
    setJobs(loadedJobs);
    if (loadedJobs.length > 0) setActiveJobId((current) => current ?? loadedJobs[0].job_id);
  }, []);

  const upsertJob = useCallback((updated: BatchJobStatus) => {
    setJobs((prev) => {
      const idx = prev.findIndex((j) => j.job_id === updated.job_id);
      if (idx === -1) return [updated, ...prev];
      const next = [...prev];
      next[idx] = updated;
      return next;
    });
  }, []);

  const handleTetherCapture = useCallback(async (capture: TetherCapture, directory: string) => {
    const requestId = ++inspectionVersionRef.current;
    cullAbortRef.current?.abort();
    try {
      const result = await inspectFolder(directory);
      if (requestId !== inspectionVersionRef.current) return;
      const switchedFolder = activeInspectionFolderRef.current !== result.folder;
      setImportScope("folder");
      setImportedPaths([]);
      restoredSnapshotScopeRef.current = false;
      setInputDir(result.folder);
      setRecursive(false);
      if (switchedFolder) {
        onResetAiCullForSwitch();
      }
      setInspection(result);
      setPreviewPath(capture.imported_path);
      discardPreview();
      setEditorFeedback(`Captured and verified: ${capture.filename}. Camera files were not changed.`);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Unable to load the imported capture");
    }
  }, [
    activeInspectionFolderRef,
    cullAbortRef,
    discardPreview,
    inspectionVersionRef,
    onResetAiCullForSwitch,
    restoredSnapshotScopeRef,
    setEditorFeedback,
    setImportScope,
    setImportedPaths,
    setInputDir,
    setInspection,
    setPreviewPath,
    setRecursive,
  ]);

  const attachTether = useCallback((session: TetherSession) => {
    setTetherSession(session);
    tetherSocketRef.current?.close();
    if (session.captured_count > 0) {
      const requestId = ++inspectionVersionRef.current;
      cullAbortRef.current?.abort();
      void inspectFolder(session.session_dir).then((result) => {
        if (requestId === inspectionVersionRef.current) {
          const switchedFolder = activeInspectionFolderRef.current !== result.folder;
          setImportScope("folder");
          setImportedPaths([]);
          restoredSnapshotScopeRef.current = false;
          setInputDir(result.folder);
          setRecursive(false);
          if (switchedFolder) {
            onResetAiCullForSwitch();
          }
          setInspection(result);
        }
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
  }, [
    activeInspectionFolderRef,
    cullAbortRef,
    handleTetherCapture,
    inspectionVersionRef,
    onResetAiCullForSwitch,
    restoredSnapshotScopeRef,
    setEditorFeedback,
    setImportScope,
    setImportedPaths,
    setInputDir,
    setInspection,
    setRecursive,
  ]);

  useEffect(() => {
    void listTetherSessions().then((sessions) => {
      const watching = sessions.find((session) => session.status === "watching");
      if (watching) attachTether(watching);
    }).catch(() => {
      // The ordinary offline backend state is already shown in the agent drawer.
    });
  }, [attachTether]);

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

  const trackSubmittedJob = (job: BatchJobStatus, setActive = true) => {
    upsertJob(job);
    if (setActive) setActiveJobId(job.job_id);
    const ws = connectJobWebSocket(
      job.job_id,
      (snapshot) => upsertJob(snapshot),
      () => {
        delete jobSocketsRef.current[job.job_id];
      },
    );
    jobSocketsRef.current[job.job_id]?.close();
    jobSocketsRef.current[job.job_id] = ws;
  };

  const handleRunBatch = async () => {
    const outDir = cleanFolderPath(outputDir);
    if (!outDir) return;
    setIsSubmitting(true);
    setEditorFeedback(null);
    try {
      const scopedImages = images ?? [];
      if (importScope === "paths" && !scopedImages.length) {
        setEditorFeedback("当前没有可导出的已导入照片。");
        return;
      }
      const job = await submitBatchJob(buildBatchPayload({
        importScope,
        inputDir,
        images: scopedImages,
        outputDir: outDir,
        recipe,
        computeMode,
        recursive,
        sessionToneConsistency,
        sessionExposureWbSync,
      }));
      trackSubmittedJob(job, true);
      if (hasManualEdits(recipe.adjustments)) {
        setEditorFeedback("如需带上单张照片的修复笔刷，请使用「导出当前」或「按选片导出」。");
      }
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Batch submission failed");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDelivery = async (items: DeliveryItem[], sessionToneOverride?: boolean) => {
    const directory = cleanFolderPath(outputDir);
    if (!directory || isSubmitting || !items.length) return;
    setIsSubmitting(true);
    setEditorFeedback(null);
    setDeliveryVerification(null);
    const {
      export_format, export_bit_depth, export_color_space, preserve_exif, tiff_compression,
      export_quality, export_max_edge, create_psd, create_proof, watermark, filename_template,
    } = recipe;
    try {
      const preparedItems = items.map((item) => ({
        ...item,
        recipe: {
          ...item.recipe, export_format, export_bit_depth, export_color_space, preserve_exif,
          tiff_compression, export_quality, export_max_edge, create_psd, create_proof, watermark,
          filename_template,
        },
      }));
      const duplicateStem = filename_template?.enabled ? null : findDuplicateOutputStem(preparedItems);
      if (duplicateStem) {
        setEditorFeedback(
          `检测到重复的输出文件名 "${duplicateStem}"（不同目录或格式重名会导致导出互相覆盖），请移除重名项后再导出。`,
        );
        return;
      }
      const batches = chunkDeliveryItems(preparedItems);
      const consistencyEnabled = sessionToneOverride ?? sessionToneConsistency;
      const { sessionSourcePaths, sessionWhiteningStrength } = resolveChunkedDeliverySessionContext({
        items: preparedItems,
        batchCount: batches.length,
        sessionToneConsistency: consistencyEnabled,
        sessionExposureWbSync,
        presets,
      });
      for (let i = 0; i < batches.length; i += 1) {
        const job = await submitDeliveryJob({
          output_dir: directory,
          items: batches[i],
          compute_mode: computeMode,
          session_tone_consistency: consistencyEnabled,
          session_exposure_wb_sync: sessionExposureWbSync,
          session_source_paths: sessionSourcePaths,
          session_whitening_strength: sessionWhiteningStrength,
        });
        trackSubmittedJob(job, i === 0);
      }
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
    } catch (err) {
      setDeliveryVerification(null);
      setEditorFeedback(err instanceof Error ? err.message : "Delivery verification failed");
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      const updated = await cancelJob(jobId);
      upsertJob(updated);
      setEditorFeedback("已发送任务取消请求。");
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "取消导出任务失败");
    }
  };

  const handleRetryJob = async (jobId: string) => {
    try {
      const retried = await retryJob(jobId);
      trackSubmittedJob(retried, true);
      setEditorFeedback(`已将失败/未完成的 ${retried.total_images} 张照片重新加入导出队列。`);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "重试失败项请求失败");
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

  const activeJob = jobs.find((job) => job.job_id === activeJobId) ?? null;
  const pendingJobs = jobs.filter((job) => job.status === "queued" || job.status === "running").length;

  return {
    jobs,
    activeJobId,
    setActiveJobId,
    activeJob,
    pendingJobs,
    isSubmitting,
    deliveryVerification,
    setDeliveryVerification,
    tetherSession,
    tetherStarting,
    hydrateLoadedJobs,
    handleStartTether,
    handleStopTether,
    handleRunBatch,
    handleDelivery,
    handleVerifyDelivery,
    handleCancelJob,
    handleRetryJob,
    handleOpenInPhotoCraft,
  };
}

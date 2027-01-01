import { tr } from "../i18n";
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
  updateTetherSessionSettings,
  verifyDelivery,
} from "./client";
import type { JobSocketHandle, TetherStartOptions } from "./client";
import {
  buildBatchPayload,
  chunkDeliveryItems,
  findDuplicateOutputStem,
  resolveChunkedDeliverySessionContext,
  sanitizeFilenameTemplate,
  sanitizeWatermark,
} from "./delivery";
import type { ImportScope } from "./delivery";
import { hasManualEdits } from "./manualRepair";
import { recipeForNewPhoto } from "./workflowPipeline";
import { fromPreset, localizePresetName } from "./recipes";
import { projectPathKey } from "./projectSnapshots";
import type { ImageEditHistory } from "./workspace";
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

function isTetherSessionOwnedByProject(
  session: TetherSession,
  projectDirs: readonly string[] | null | undefined,
  localIds: ReadonlySet<string>,
): boolean {
  if (!projectDirs) return true;
  if (localIds.has(session.session_id)) return true;
  const sessionKey = projectPathKey(session.session_dir);
  if (!sessionKey) return false;
  return projectDirs.some((dir) => {
    const dirKey = projectPathKey(dir);
    return Boolean(dirKey && (sessionKey === dirKey || sessionKey.startsWith(`${dirKey}/`)));
  });
}

export interface UseTetherAndDeliveryJobsParams {
  inputDir: string;
  outputDir: string;
  activeProjectDirs?: readonly string[] | null;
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
  replaceHistories?: (updater: (current: Record<string, ImageEditHistory>) => Record<string, ImageEditHistory>) => void;
  onAutoAdvanceCapture?: (path: string) => void;
  onCapturePrefetchWarmed?: (path: string) => void;
  setEditorFeedback: (message: string | null) => void;
}

export interface TetherLiveConfig {
  autoGrade: boolean;
  autoAdvance: boolean;
  gradeSource: "current_recipe" | string;
}

export function useTetherAndDeliveryJobs({
  inputDir,
  outputDir,
  activeProjectDirs = null,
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
  replaceHistories,
  onAutoAdvanceCapture,
  onCapturePrefetchWarmed,
  setEditorFeedback,
}: UseTetherAndDeliveryJobsParams) {
  const [jobs, setJobs] = useState<BatchJobStatus[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [deliveryVerification, setDeliveryVerification] = useState<DeliveryVerification | null>(null);
  const [tetherSession, setTetherSession] = useState<TetherSession | null>(null);
  const [tetherStarting, setTetherStarting] = useState(false);
  const [tetherLiveConfig, setTetherLiveConfig] = useState<TetherLiveConfig>({
    autoGrade: true,
    autoAdvance: true,
    gradeSource: "current_recipe",
  });
  const [lastTetherCapture, setLastTetherCapture] = useState<TetherCapture | null>(null);
  const jobSocketsRef = useRef<Record<string, JobSocketHandle>>({});
  const tetherSocketRef = useRef<WebSocket | null>(null);
  const seenTetherCapturesRef = useRef(new Set<string>());
  const tetherLiveConfigRef = useRef(tetherLiveConfig);
  tetherLiveConfigRef.current = tetherLiveConfig;
  const lockedTetherRecipeRef = useRef<WorkbenchRecipe | null>(null);
  const recipeRef = useRef(recipe);
  recipeRef.current = recipe;
  const presetsRef = useRef(presets);
  presetsRef.current = presets;
  const callbacksRef = useRef({
    onResetAiCullForSwitch,
    setImportScope,
    setImportedPaths,
    setInputDir,
    setRecursive,
    setInspection,
    setPreviewPath,
    discardPreview,
    replaceHistories,
    onAutoAdvanceCapture,
    onCapturePrefetchWarmed,
    setEditorFeedback,
  });
  callbacksRef.current = {
    onResetAiCullForSwitch,
    setImportScope,
    setImportedPaths,
    setInputDir,
    setRecursive,
    setInspection,
    setPreviewPath,
    discardPreview,
    replaceHistories,
    onAutoAdvanceCapture,
    onCapturePrefetchWarmed,
    setEditorFeedback,
  };

  const sanitizeLiveRecipe = useCallback((source: WorkbenchRecipe): WorkbenchRecipe => {
    return structuredClone(recipeForNewPhoto(source));
  }, []);

  const resolveLiveGradeRecipe = useCallback((config: TetherLiveConfig): WorkbenchRecipe => {
    if (config.gradeSource === "current_recipe") {
      return sanitizeLiveRecipe(lockedTetherRecipeRef.current ?? recipeRef.current);
    }
    const found = presetsRef.current.find((preset) => preset.name === config.gradeSource);
    if (found) {
      return sanitizeLiveRecipe(fromPreset(found));
    }
    return sanitizeLiveRecipe(recipeRef.current);
  }, [sanitizeLiveRecipe]);

  const toTetherStartOptions = useCallback((config: TetherLiveConfig): TetherStartOptions => {
    if (!config.autoGrade) {
      return {
        autoGrade: false,
        autoAdvance: config.autoAdvance,
        livePreset: null,
        liveRecipe: null,
      };
    }
    if (config.gradeSource === "current_recipe") {
      const targetRecipe = resolveLiveGradeRecipe(config);
      return {
        autoGrade: true,
        autoAdvance: config.autoAdvance,
        livePreset: targetRecipe.preset,
        liveRecipe: {
          preset: targetRecipe.preset,
          strength_overrides: targetRecipe.strength_overrides,
          adjustments: targetRecipe.adjustments,
          face_edits: [],
        },
      };
    }
    return {
      autoGrade: true,
      autoAdvance: config.autoAdvance,
      livePreset: config.gradeSource,
      liveRecipe: null,
    };
  }, [resolveLiveGradeRecipe]);

  const unmountedRef = useRef(false);
  const verifySeqRef = useRef(0);
  const activeJobIdRef = useRef(activeJobId);
  activeJobIdRef.current = activeJobId;

  useEffect(() => {
    verifySeqRef.current += 1;
  }, [activeJobId]);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      verifySeqRef.current += 1;
      Object.values(jobSocketsRef.current).forEach((ws) => ws.close());
      jobSocketsRef.current = {};
    };
  }, []);

  useEffect(() => () => {
    const ws = tetherSocketRef.current;
    tetherSocketRef.current = null;
    if (ws) {
      ws.onclose = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.close();
    }
  }, []);

  const upsertJob = useCallback((updated: BatchJobStatus) => {
    if (unmountedRef.current) return;
    setJobs((prev) => {
      const idx = prev.findIndex((j) => j.job_id === updated.job_id);
      if (idx === -1) return [updated, ...prev];
      const next = [...prev];
      next[idx] = updated;
      return next;
    });
  }, []);

  const trackSubmittedJob = useCallback((job: BatchJobStatus, setActive = true) => {
    if (unmountedRef.current) return;
    upsertJob(job);
    if (setActive) setActiveJobId(job.job_id);
    const prev = jobSocketsRef.current[job.job_id];
    const ws = connectJobWebSocket(
      job.job_id,
      (snapshot) => upsertJob(snapshot),
      () => {
        if (jobSocketsRef.current[job.job_id] === ws) {
          delete jobSocketsRef.current[job.job_id];
        }
      },
    );
    jobSocketsRef.current[job.job_id] = ws;
    prev?.close();
  }, [upsertJob]);

  const hydrateLoadedJobs = useCallback((loadedJobs: BatchJobStatus[]) => {
    if (unmountedRef.current) return;
    setJobs(loadedJobs);
    if (loadedJobs.length > 0) setActiveJobId((current) => current ?? loadedJobs[0].job_id);
    for (const job of loadedJobs) {
      if ((job.status === "queued" || job.status === "running") && !jobSocketsRef.current[job.job_id]) {
        trackSubmittedJob(job, false);
      }
    }
  }, [trackSubmittedJob]);

  const handleTetherCapture = useCallback(async (capture: TetherCapture, sessionSnapshot: TetherSession) => {
    if (unmountedRef.current) return;
    const directory = sessionSnapshot.session_dir;
    const requestId = ++inspectionVersionRef.current;
    cullAbortRef.current?.abort();
    setLastTetherCapture(capture);

    const initialCb = callbacksRef.current;
    const liveConfig = tetherLiveConfigRef.current;
    const autoGradeEnabled = liveConfig.autoGrade || Boolean(capture.auto_graded);
    const autoAdvanceEnabled = liveConfig.autoAdvance;

    // Persist per-capture recipe and prefetch warm state immediately so burst frames are never lost
    // if a subsequent capture supersedes the folder inspection request.
    if (autoGradeEnabled && initialCb.replaceHistories) {
      const seeded = resolveLiveGradeRecipe(liveConfig);
      const presetLabel = localizePresetName(
        capture.grade_preset ?? seeded.preset,
        capture.grade_preset ?? seeded.preset,
      );
      const now = new Date().toISOString();
      initialCb.replaceHistories((current) => ({
        ...current,
        [capture.imported_path]: {
          entries: [{
            id: `tether-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            label: tr("useTetherAndDeliveryJobs.tetheredRetouch", { presetLabel }),
            created_at: now,
            recipe: structuredClone(seeded),
            virtual_copy_id: "master",
          }],
          index: 0,
          initial_edited: true,
          updated_at: now,
        },
      }));
    }
    if (capture.preview_warmed) {
      initialCb.onCapturePrefetchWarmed?.(capture.imported_path);
    }

    try {
      const result = await inspectFolder(directory);
      if (unmountedRef.current || requestId !== inspectionVersionRef.current) return;
      const cb = callbacksRef.current;
      const switchedFolder = activeInspectionFolderRef.current !== result.folder;
      cb.setImportScope("folder");
      cb.setImportedPaths([]);
      restoredSnapshotScopeRef.current = false;
      cb.setInputDir(result.folder);
      cb.setRecursive(false);
      if (switchedFolder) {
        cb.onResetAiCullForSwitch();
      }
      cb.setInspection(result);

      if (autoAdvanceEnabled) {
        if (cb.onAutoAdvanceCapture) {
          cb.onAutoAdvanceCapture(capture.imported_path);
        } else {
          cb.setPreviewPath(capture.imported_path);
          cb.discardPreview();
        }
        cb.setEditorFeedback(
          autoGradeEnabled
            ? tr("useTetherAndDeliveryJobs.importedRetouchedAndDisplayedCameraOriginal", { filename: capture.filename })
            : tr("useTetherAndDeliveryJobs.verifiedImportedAndDisplayedCameraOriginal", { filename: capture.filename }),
        );
      } else {
        cb.setEditorFeedback(
          autoGradeEnabled
            ? tr("useTetherAndDeliveryJobs.importedInTheBackgroundAndApplied", { filename: capture.filename })
            : tr("useTetherAndDeliveryJobs.importedInTheBackgroundAutoDisplay", { filename: capture.filename }),
        );
      }
    } catch (err) {
      if (unmountedRef.current) return;
      callbacksRef.current.setEditorFeedback(
        err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.unableToLoadTheImportedCapture"),
      );
    }
  }, [
    activeInspectionFolderRef,
    cullAbortRef,
    inspectionVersionRef,
    resolveLiveGradeRecipe,
    restoredSnapshotScopeRef,
  ]);

  const attachTether = useCallback((session: TetherSession) => {
    if (unmountedRef.current) return;
    setTetherSession(session);
    const hydratedConfig: TetherLiveConfig = {
      autoGrade: session.auto_grade ?? tetherLiveConfigRef.current.autoGrade,
      autoAdvance: session.auto_advance ?? tetherLiveConfigRef.current.autoAdvance,
      gradeSource:
        !lockedTetherRecipeRef.current && session.live_preset
          ? session.live_preset
          : tetherLiveConfigRef.current.gradeSource,
    };
    setTetherLiveConfig(hydratedConfig);
    tetherLiveConfigRef.current = hydratedConfig;
    const prevWs = tetherSocketRef.current;
    tetherSocketRef.current = null;
    if (prevWs) {
      prevWs.onclose = null;
      prevWs.onmessage = null;
      prevWs.onerror = null;
      prevWs.close();
    }
    if (session.captured_count > 0) {
      const requestId = ++inspectionVersionRef.current;
      cullAbortRef.current?.abort();
      void inspectFolder(session.session_dir).then((result) => {
        if (!unmountedRef.current && requestId === inspectionVersionRef.current) {
          const cb = callbacksRef.current;
          const switchedFolder = activeInspectionFolderRef.current !== result.folder;
          cb.setImportScope("folder");
          cb.setImportedPaths([]);
          restoredSnapshotScopeRef.current = false;
          cb.setInputDir(result.folder);
          cb.setRecursive(false);
          if (switchedFolder) {
            cb.onResetAiCullForSwitch();
          }
          cb.setInspection(result);
        }
      }).catch(() => {
        // A capture directory may have been moved; the session state remains visible.
      });
    }
    const ws = connectTetherWebSocket(session.session_id, (update) => {
      if (unmountedRef.current || tetherSocketRef.current !== ws) return;
      setTetherSession(update.session);
      if (update.capture && !seenTetherCapturesRef.current.has(update.capture.capture_id)) {
        seenTetherCapturesRef.current.add(update.capture.capture_id);
        void handleTetherCapture(update.capture, update.session);
      } else if (update.event_type === "error") {
        callbacksRef.current.setEditorFeedback(update.message);
      }
    }, () => {
      if (unmountedRef.current || tetherSocketRef.current !== ws) return;
      tetherSocketRef.current = null;
      setTetherSession((current) => current?.status === "watching" ? {
        ...current,
        status: "error",
        last_error: tr("useTetherAndDeliveryJobs.connectionClosedReconnectToConfirmThe"),
      } : current);
    });
    tetherSocketRef.current = ws;
  }, [
    activeInspectionFolderRef,
    cullAbortRef,
    handleTetherCapture,
    inspectionVersionRef,
    restoredSnapshotScopeRef,
  ]);

  const activeProjectDirsRef = useRef(activeProjectDirs);
  activeProjectDirsRef.current = activeProjectDirs;
  const localSessionIdsRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    let cancelled = false;
    void listTetherSessions().then((sessions) => {
      if (cancelled) return;
      const watching = sessions.find((session) => session.status === "watching");
      if (!watching) return;
      if (isTetherSessionOwnedByProject(watching, activeProjectDirsRef.current, localSessionIdsRef.current)) {
        attachTether(watching);
      } else {
        setTetherSession(watching);
        callbacksRef.current.setEditorFeedback(
          tr("useTetherAndDeliveryJobs.anotherProjectIsCapturingInThe"),
        );
      }
    }).catch(() => {
      // The ordinary offline backend state is already shown in the agent drawer.
    });
    return () => {
      cancelled = true;
    };
  }, [attachTether]);

  const handleStartTether = async (
    watchDir: string,
    sessionDir: string,
    recursiveWatch: boolean,
    liveOverride?: Partial<TetherLiveConfig>,
  ) => {
    setTetherStarting(true);
    setEditorFeedback(null);
    const nextConfig: TetherLiveConfig = { ...tetherLiveConfigRef.current, ...liveOverride };
    setTetherLiveConfig(nextConfig);
    tetherLiveConfigRef.current = nextConfig;
    lockedTetherRecipeRef.current = sanitizeLiveRecipe(recipeRef.current);
    try {
      if (tetherSession?.status === "error") {
        const sessions = await listTetherSessions();
        const existing = sessions.find(
          (session) => session.session_id === tetherSession.session_id && session.status === "watching",
        );
        if (existing) {
          localSessionIdsRef.current.add(existing.session_id);
          attachTether(existing);
          return;
        }
      }
      const cleanWatchDir = cleanFolderPath(watchDir);
      const cleanSessionDir = cleanFolderPath(sessionDir);
      if (!cleanWatchDir || !cleanSessionDir) {
        setEditorFeedback(tr("useTetherAndDeliveryJobs.chooseValidCameraWatchAndCapture"));
        return;
      }
      const session = await startTetherSession(
        cleanWatchDir,
        cleanSessionDir,
        recursiveWatch,
        toTetherStartOptions(nextConfig),
      );
      localSessionIdsRef.current.add(session.session_id);
      attachTether(session);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.unableToStartTetheredCapture"));
    } finally {
      setTetherStarting(false);
    }
  };

  const handleUpdateTetherLiveConfig = async (
    patch: Partial<TetherLiveConfig>,
    options?: { relockCurrentRecipe?: boolean },
  ) => {
    const nextConfig: TetherLiveConfig = { ...tetherLiveConfigRef.current, ...patch };
    setTetherLiveConfig(nextConfig);
    tetherLiveConfigRef.current = nextConfig;
    if (options?.relockCurrentRecipe || patch.gradeSource === "current_recipe") {
      lockedTetherRecipeRef.current = sanitizeLiveRecipe(recipeRef.current);
    }
    if (tetherSession?.status === "watching") {
      if (!isTetherSessionOwnedByProject(tetherSession, activeProjectDirsRef.current, localSessionIdsRef.current)) {
        setEditorFeedback(tr("useTetherAndDeliveryJobs.anotherProjectOwnsThisCaptureSession"));
        return;
      }
      try {
        const updated = await updateTetherSessionSettings(
          tetherSession.session_id,
          toTetherStartOptions(nextConfig),
        );
        setTetherSession(updated);
        if (options?.relockCurrentRecipe) {
          setEditorFeedback(tr("useTetherAndDeliveryJobs.lockedTheCurrentRecipeForAutomatic"));
        }
      } catch (err) {
        setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.couldNotUpdateTetheredRetouchSettings"));
      }
    }
  };

  const handleStopTether = async () => {
    if (!tetherSession) return;
    setTetherStarting(true);
    try {
      setTetherSession(await stopTetherSession(tetherSession.session_id));
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.unableToStopTetheredCapture"));
    } finally {
      setTetherStarting(false);
    }
  };

  const handleRunBatch = async () => {
    const outDir = cleanFolderPath(outputDir);
    if (!outDir) return;
    setIsSubmitting(true);
    setEditorFeedback(null);
    try {
      const scopedImages = images ?? [];
      if (importScope === "paths" && !scopedImages.length) {
        setEditorFeedback(tr("useTetherAndDeliveryJobs.noImportedPhotosAvailableForExport"));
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
        setEditorFeedback(tr("useTetherAndDeliveryJobs.useExportCurrentOrExportPicks"));
      }
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.batchSubmissionFailed"));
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
      export_quality, webp_lossless, export_max_edge, create_psd, create_proof, watermark,
      filename_template, art_frame, export_before_after, before_after_layout,
    } = recipe;
    const safeWatermark = watermark ? sanitizeWatermark(watermark) : watermark;
    const safeFilenameTemplate = filename_template
      ? sanitizeFilenameTemplate(filename_template)
      : filename_template;
    let submitted = 0;
    try {
      const preparedItems = items.map((item, index) => ({
        ...item,
        seq_offset: item.seq_offset ?? index,
        recipe: {
          ...item.recipe, export_format, export_bit_depth, export_color_space, preserve_exif,
          tiff_compression, export_quality, webp_lossless, export_max_edge, create_psd,
          create_proof, watermark: safeWatermark, filename_template: safeFilenameTemplate, art_frame,
          export_before_after, before_after_layout,
        },
      }));
      const duplicateStem = safeFilenameTemplate?.enabled ? null : findDuplicateOutputStem(preparedItems);
      if (duplicateStem) {
        setEditorFeedback(
          tr("useTetherAndDeliveryJobs.duplicateOutputNameFilesFromDifferent", { duplicateStem }),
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
        submitted += batches[i].length;
        trackSubmittedJob(job, i === 0);
      }
    } catch (err) {
      const reason = err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.deliverySubmissionFailed");
      setEditorFeedback(submitted ? tr("useTetherAndDeliveryJobs.submittedPhotosALaterBatchFailed", { submitted, count: items.length, reason }) : reason);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleVerifyDelivery = async () => {
    const job = jobs.find((candidate) => candidate.job_id === activeJobId);
    if (!job?.delivery_manifest_path) return;
    const jobId = job.job_id;
    const seq = ++verifySeqRef.current;
    try {
      const report = await verifyDelivery(jobId);
      if (unmountedRef.current || seq !== verifySeqRef.current || activeJobIdRef.current !== jobId) return;
      setDeliveryVerification(report);
    } catch (err) {
      if (unmountedRef.current || seq !== verifySeqRef.current || activeJobIdRef.current !== jobId) return;
      setDeliveryVerification(null);
      setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.deliveryVerificationFailed"));
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      const updated = await cancelJob(jobId);
      upsertJob(updated);
      setEditorFeedback(tr("useTetherAndDeliveryJobs.cancellationRequested"));
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.couldNotCancelExport"));
    }
  };

  const handleRetryJob = async (jobId: string) => {
    try {
      const retried = await retryJob(jobId);
      if (retried.job_id === jobId && retried.status === "completed") {
        upsertJob(retried);
        setEditorFeedback(tr("useTetherAndDeliveryJobs.verifiedDeliveryFilesAndRestoredThe"));
        return;
      }
      trackSubmittedJob(retried, true);
      setEditorFeedback(tr("useTetherAndDeliveryJobs.requeuedFailedOrIncompleteExports", { total_images: retried.total_images }));
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.couldNotRetryFailedItems"));
    }
  };

  const handleOpenInPhotoCraft = async (targetPath: string) => {
    try {
      const res = await openInPhotoCraft(targetPath);
      setEditorFeedback(res.message);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : tr("useTetherAndDeliveryJobs.failedToLaunchPhotocraft"));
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
  };
}

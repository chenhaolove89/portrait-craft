import { tr } from "../i18n";
import { finishLanguageMigration } from "../i18n";
import { lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { confirm } from "@tauri-apps/plugin-dialog";
import {
  ApiHttpError,
  cancelAIModelDownloads,
  fetchAIModels,
  fetchEditionInfo,
  fetchHealth,
  fetchPresetsV2,
  getApiBaseUrl,
  getBackendConnectionProfile,
  getNativeBackendStatus,
  inspectPaths,
  installRecommendedPack,
  restartNativeBackend,
  updateAccelerationConfig,
  waitForNativeBackendReady,
  type NativeBackendStatus,
} from "../services/client";
import { resolveRecommendedPackStats } from "../services/aiModelStatus";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import {
  fetchMobileP2pStatus,
  fetchMobileTsnetStatus,
  isDesktopP2pSupported,
} from "../services/mobileP2pHost";
import {
  createProject,
  deleteProject,
  fetchProjectWorkspace,
  formatDefaultProjectName,
  importProjectSources,
  listProjects,
  loadProjectHubPreferences,
  relinkProjectDirectory,
  saveProjectHubPreferences,
  saveProjectWorkspace,
  updateProject,
} from "../services/projects";
import { projectPathKey } from "../services/projectSnapshots";
import {
  buildProjectWorkspaceUpdatePayload,
  projectWorkspaceToAppInitialState,
  syncProjectMetadataFromSavedWorkspace,
} from "../services/projectWorkspaceAdapter";
import { persistWorkspace, type WorkspaceCheckpoint } from "../services/projectWorkspaceSync";
import { draftWriter, openWorkbench } from "../services/desktopWorkspace";
import { useDeepLinkInstall } from "../services/useDeepLinkInstall";
import { recipeForNewPhoto } from "../services/workflowPipeline";
import { WorkspaceWriter } from "../services/workspaceWriter";
import type { CullingState } from "../services/culling";
import type { PersistedWorkspace } from "../services/workspace";
import type {
  AccelerationStatus,
  AIModelSpec,
  DownloadMirrorMode,
  PresetV2,
} from "../types/api";
import type {
  ProjectCreateRequest,
  ProjectRelinkRequest,
  ProjectStatus,
  ProjectSummary,
  ProjectUpdateRequest,
  ProjectWorkspaceUpdateRequest,
} from "../types/project";
import { AIModelCenterDialog } from "./AIModelCenterDialog";
import { AppSettingsDialog } from "./AppSettingsDialog";
import { CreateProjectDialog, type CreateProjectSeed } from "./CreateProjectDialog";
import { DeepLinkInstallDialog } from "./DeepLinkInstallDialog";
import { EngineStartupSplash, type EngineStartupStage } from "./EngineStartupSplash";
import { FirstRunModelSetupDialog } from "./FirstRunModelSetupDialog";
import { MobileP2pDialog } from "./MobileP2pDialog";
import { ProjectHubView } from "./ProjectHubView";
import { ProjectSettingsDialog } from "./ProjectSettingsDialog";

// Keep the editor off the project hub's startup path. Fetch it alongside the
// workspace so opening a project does not add a second network round trip.
const loadEditor = () => import("../App");
const App = lazy(loadEditor);

export interface DesktopProjectShellProps {
  legacyWorkspace: PersistedWorkspace | null;
  legacyWorkspaceError: string | null;
}

interface ActiveSession {
  sessionId: number;
  project: ProjectSummary;
  checkpoint: WorkspaceCheckpoint;
  initialAppWorkspace: PersistedWorkspace;
  initialCulling: CullingState;
  offlinePaths: string[];
  initialAssistantOpen?: boolean;
}

interface StartupFlowState {
  stage: EngineStartupStage;
  failedAtStep: 0 | 1 | 2 | 3;
  isRemote: boolean;
  endpoint: string | null;
  engineVersion: string | null;
  error: string | null;
  diagnosticDetail: string | null;
  logPath: string | null;
  retrying: boolean;
}

function formatNativeExitReason(status: NativeBackendStatus | null): string {
  if (status?.sidecar_found === false && status.launch_mode === "none") {
    return tr("desktopProjectShell.portraitCraftBackendExeIsMissing");
  }
  const code = status?.last_exit_code;
  if (code === -1073741515 || code === 3221225781) {
    return tr("desktopProjectShell.missingRuntime0xc0000135InstallMicrosoftVisual");
  }
  if (code === -1073741819 || code === 3221225477) {
    return tr("desktopProjectShell.accelerationFailedAtStartup0xc0000005Update");
  }
  if (typeof code === "number") {
    return tr("desktopProjectShell.engineExitedWithCodeCheckThe", { code });
  }
  return tr("desktopProjectShell.engineStoppedCheckSecuritySoftwareOr");
}

function formatStartupError(err: unknown, isRemote: boolean): string {
  if (err instanceof ApiHttpError) {
    if (err.status === 401 || err.status === 403) {
      return isRemote
        ? tr("desktopProjectShell.remoteAccessDeniedHttp403Open")
        : tr("desktopProjectShell.sessionRejectedHttp403RestartAnd");
    }
    if (err.status === 402) {
      return err.message || tr("desktopProjectShell.commercialLicenseInactiveOrExpiredCheck");
    }
    return err.message || tr("desktopProjectShell.serviceErrorHttp", { status: err.status });
  }
  if (err instanceof Error && err.message) {
    if (/failed to fetch|networkerror|load failed|err_connection|econnrefused/i.test(err.message)) {
      return isRemote
        ? tr("desktopProjectShell.remoteConnectionFailedCheckNetworkAddress")
        : tr("desktopProjectShell.localEngineUnavailableItMayBe");
    }
    return err.message;
  }
  return isRemote
    ? tr("desktopProjectShell.serverTimedOutRetryOrCheck")
    : tr("desktopProjectShell.localEngineTimedOutRetryOr");
}

export function DesktopProjectShell({
  legacyWorkspace,
  legacyWorkspaceError,
}: DesktopProjectShellProps) {
  const [prefs, setPrefs] = useState(() => loadProjectHubPreferences());
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [engineStarting, setEngineStarting] = useState(false);
  const [startupFlow, setStartupFlow] = useState<StartupFlowState>(() => {
    const profile = getBackendConnectionProfile();
    const isRemote = profile.mode !== "local_sidecar";
    return {
      stage: !isRemote && isTauri() ? "booting" : "connecting",
      failedAtStep: 1,
      isRemote,
      endpoint: profile.baseUrl || getApiBaseUrl(),
      engineVersion: null,
      error: null,
      diagnosticDetail: null,
      logPath: null,
      retrying: false,
    };
  });
  const [startupDismissed, setStartupDismissed] = useState(false);
  const [startupElapsedSec, setStartupElapsedSec] = useState(0);
  const startupSeqRef = useRef(0);
  const startupStartedAtRef = useRef<number>(Date.now());
  const mountedRef = useRef(true);
  const [hubError, setHubError] = useState<string | null>(null);
  const [openingProjectId, setOpeningProjectId] = useState<string | null>(null);
  const [importingDrop, setImportingDrop] = useState(false);
  const [activeSession, setActiveSession] = useState<ActiveSession | null>(null);
  const [quickDraftMode, setQuickDraftMode] = useState<{
    open: boolean;
    assistant?: boolean;
    sessionId?: number;
    workspace?: PersistedWorkspace | null;
    error?: string | null;
  }>({
    open: false,
  });

  const [presetsV2, setPresetsV2] = useState<PresetV2[]>(FALLBACK_PRESETS_V2);
  const [createOpen, setCreateOpen] = useState(false);
  const [createSeed, setCreateSeed] = useState<CreateProjectSeed | null>(null);
  const [settingsProject, setSettingsProject] = useState<ProjectSummary | null>(null);
  const [mobileP2pOpen, setMobileP2pOpen] = useState(false);
  const [mobileP2pActive, setMobileP2pActive] = useState(false);
  const [aiToolboxOpen, setAiToolboxOpen] = useState(false);
  const [hubSettingsOpen, setHubSettingsOpen] = useState(false);
  const [aiModels, setAiModels] = useState<AIModelSpec[]>([]);
  const [aiAcceleration, setAiAcceleration] = useState<AccelerationStatus | null>(null);
  const [modelSetupOpen, setModelSetupOpen] = useState(false);
  const [modelSetupBusy, setModelSetupBusy] = useState(false);
  const [modelSetupError, setModelSetupError] = useState<string | null>(null);
  const [selectedMirror, setSelectedMirror] = useState<DownloadMirrorMode>("auto");
  const modelInitCheckedRef = useRef(false);
  const dropInProgress = useRef(false);

  const saveTimerRef = useRef<number | null>(null);
  const saveSeqRef = useRef(0);
  const activeSessionRef = useRef(activeSession);
  activeSessionRef.current = activeSession;
  const [hubNotice, setHubNotice] = useState<string | null>(null);
  const hubNoticeTimerRef = useRef<number | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [writer] = useState(() => new WorkspaceWriter<{
    projectId: string; payload: ProjectWorkspaceUpdateRequest; seq: number;
  }>(async ({ projectId, payload, seq }) => {
    const current = activeSessionRef.current;
    if (current?.project.project_id !== projectId) throw new Error(tr("desktopProjectShell.projectChanged"));
    const checkpoint = await persistWorkspace(current.checkpoint, payload);
    const saved = checkpoint.server;
    const curRef = activeSessionRef.current;
    if (curRef?.project.project_id === projectId) {
      activeSessionRef.current = {
        ...curRef,
        project:
          saveSeqRef.current === seq
            ? syncProjectMetadataFromSavedWorkspace(curRef.project, saved)
            : curRef.project,
        checkpoint,
        offlinePaths: saved.offline_paths,
      };
    }
    setActiveSession((cur) =>
      cur?.project.project_id === projectId
        ? {
            ...cur,
            project:
              saveSeqRef.current === seq
                ? syncProjectMetadataFromSavedWorkspace(cur.project, saved)
                : cur.project,
            checkpoint,
            offlinePaths: saved.offline_paths,
          }
        : cur,
    );
  }));
  const showHubNotice = useCallback((message: string) => {
    setHubNotice(message);
    if (hubNoticeTimerRef.current !== null) {
      window.clearTimeout(hubNoticeTimerRef.current);
    }
    hubNoticeTimerRef.current = window.setTimeout(() => {
      hubNoticeTimerRef.current = null;
      setHubNotice(null);
    }, 4500);
  }, []);
  useEffect(() => {
    return () => {
      if (hubNoticeTimerRef.current !== null) {
        window.clearTimeout(hubNoticeTimerRef.current);
      }
    };
  }, []);
  const [nativeBackendSettled, setNativeBackendSettled] = useState(() => !isTauri());
  const hubDeepLink = useDeepLinkInstall({
    enabled:
      nativeBackendSettled &&
      startupFlow.stage === "ready" &&
      !activeSession &&
      !quickDraftMode.open,
    onInstalled: (preset) => {
      setPresetsV2((prev) => [preset, ...prev.filter((item) => item.id !== preset.id)]);
      showHubNotice(tr("desktopProjectShell.installedFindItUnderStylePresets", { name: preset.name }));
    },
    onNotice: showHubNotice,
  });
  const initializedRef = useRef(false);
  const sessionCounter = useRef(0);
  const openProjectSeqRef = useRef(0);
  const projectsSeqRef = useRef(0);
  const projectsPollInFlightRef = useRef(false);
  const presetsLoadedRef = useRef(false);

  const loadPresetsV2 = useCallback(() => {
    void fetchPresetsV2()
      .then((res) => {
        if (Array.isArray(res.presets) && res.presets.length > 0) {
          presetsLoadedRef.current = true;
          setPresetsV2(res.presets);
        }
      })
      .catch(() => {});
  }, []);

  const loadMobileP2pStatus = useCallback(() => {
    if (!isDesktopP2pSupported()) return;
    void Promise.allSettled([fetchMobileTsnetStatus(), fetchMobileP2pStatus()])
      .then(([tsRes, irohRes]) => {
        const tsOn =
          tsRes.status === "fulfilled" &&
          tsRes.value.running &&
          tsRes.value.backendState === "Running";
        const irohOn = irohRes.status === "fulfilled" && irohRes.value.running;
        setMobileP2pActive(tsOn || irohOn);
      })
      .catch(() => {});
  }, []);

  const refreshAiModelsState = useCallback(async (isInitialCheck = false) => {
    try {
      const res = await fetchAIModels();
      setAiModels(res.models);
      setAiAcceleration(res.acceleration);
      const effectiveTier = res.acceleration.hardware.effective_tier;
      const pack = resolveRecommendedPackStats(res.models, effectiveTier);
      if (isInitialCheck && !modelInitCheckedRef.current) {
        modelInitCheckedRef.current = true;
        const currentPrefs = loadProjectHubPreferences();
        const configuredMirror: DownloadMirrorMode =
          res.acceleration.runtime_config.download_mirror ?? "auto";
        const isZhLocale =
          typeof navigator !== "undefined" &&
          typeof navigator.language === "string" &&
          navigator.language.toLowerCase().startsWith("zh");
        setSelectedMirror(
          configuredMirror === "auto" && isZhLocale && !currentPrefs.modelSetupPromptHandled
            ? "hf_mirror"
            : configuredMirror,
        );
        if (pack.allInstalled) {
          if (!currentPrefs.modelSetupPromptHandled) {
            setPrefs(saveProjectHubPreferences({ modelSetupPromptHandled: true }));
          }
        } else if (
          !currentPrefs.modelSetupPromptHandled &&
          pack.pendingModels.length > 0 &&
          pack.activeCount === 0
        ) {
          setModelSetupOpen(true);
        }
      }
      return res;
    } catch {
      return null;
    }
  }, []);

  useEffect(() => {
    loadMobileP2pStatus();
  }, [loadMobileP2pStatus]);

  const refreshProjects = useCallback(
    async (silent = false) => {
      if (silent && projectsPollInFlightRef.current) {
        return null;
      }
      const seq = ++projectsSeqRef.current;
      if (silent) {
        projectsPollInFlightRef.current = true;
      } else {
        setLoading(true);
        setHubError(null);
      }
      try {
        const list = await listProjects({ includeArchived: true });
        if (projectsSeqRef.current === seq) {
          finishLanguageMigration(list.length > 0);
          setProjects(list);
          setHubError(null);
          setStartupFlow((prev) =>
            prev.stage === "failed" ? { ...prev, stage: "ready", error: null } : prev,
          );
        }
        if (!presetsLoadedRef.current) {
          loadPresetsV2();
        }
        return list;
      } catch (err) {
        if (!silent && projectsSeqRef.current === seq) {
          setHubError(err instanceof Error ? err.message : String(err));
        }
        return null;
      } finally {
        if (silent) {
          projectsPollInFlightRef.current = false;
        } else {
          setLoading(false);
        }
      }
    },
    [loadPresetsV2],
  );

  const flushPendingWorkspaceSave = useCallback(async () => {
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    try {
      await Promise.all([writer.flush(), draftWriter.flush()]);
      setSaveError(null);
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : String(error));
      throw error;
    }
  }, [writer]);

  useEffect(() => {
    const hasChanges = () => writer.dirty || draftWriter.dirty;
    if (!isTauri()) {
      const warnOnExit = (event: BeforeUnloadEvent) => {
        if (!hasChanges()) return;
        event.preventDefault();
        event.returnValue = true;
      };
      window.addEventListener("beforeunload", warnOnExit);
      return () => window.removeEventListener("beforeunload", warnOnExit);
    }
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void import("@tauri-apps/api/window").then(async ({ getCurrentWindow }) => {
      if (disposed) return;
      const stop = await getCurrentWindow().onCloseRequested(async (event) => {
        if (!hasChanges()) return;
        try {
          await flushPendingWorkspaceSave();
        } catch {
          const discard = await confirm(tr("desktopProjectShell.discardUnsavedChangesAndQuit"), {
            kind: "warning", okLabel: tr("desktopProjectShell.discardAndQuit"), cancelLabel: tr("desktopProjectShell.returnToEditing"),
          }).catch(() => false);
          if (!discard) event.preventDefault();
        }
      });
      if (disposed) stop();
      else unlisten = stop;
    }).catch((error) => setHubError(String(error)));
    return () => { disposed = true; unlisten?.(); };
  }, [flushPendingWorkspaceSave, writer]);

  const openProjectByRecord = useCallback(
    async (
      project: ProjectSummary,
      options?: { initialAssistantOpen?: boolean },
    ) => {
      const seq = ++openProjectSeqRef.current;
      setOpeningProjectId(project.project_id);
      setHubError(null);
      try {
        await flushPendingWorkspaceSave();
        const [ws, updatedProj] = await Promise.all([
          fetchProjectWorkspace(project.project_id),
          updateProject(project.project_id, { mark_opened: true }).catch(() => project),
          loadEditor(),
        ]);
        if (openProjectSeqRef.current !== seq) return;
        const hydrated = projectWorkspaceToAppInitialState(updatedProj, ws);
        const initial = hydrated.workspace;
        const editor = buildProjectWorkspaceUpdatePayload({
          inputDir: initial.input_dir, outputDir: initial.output_dir, sourceDirs: updatedProj.source_dirs,
          computeMode: initial.compute_mode, previewPath: initial.preview_path,
          importScope: initial.import_scope ?? "folder", importedPaths: initial.imported_paths ?? [],
          histories: initial.histories, images: [], activeRecipe: initial.active_recipe,
          culling: hydrated.culling, lastSync: initial.last_sync, existingPhotos: ws.photos,
        });
        const nextPrefs = saveProjectHubPreferences({ lastProjectId: updatedProj.project_id });
        setPrefs(nextPrefs);
        projectsSeqRef.current += 1;
        setProjects((prev) => [
          updatedProj,
          ...prev.filter((item) => item.project_id !== updatedProj.project_id),
        ]);
        setQuickDraftMode({ open: false });
        setActiveSession({
          sessionId: ++sessionCounter.current,
          project: updatedProj,
          checkpoint: { server: ws, editor, merged: false },
          initialAppWorkspace: hydrated.workspace,
          initialCulling: hydrated.culling,
          offlinePaths: hydrated.offlinePaths,
          initialAssistantOpen: options?.initialAssistantOpen,
        });
      } catch (err) {
        if (openProjectSeqRef.current === seq) {
          setHubError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (openProjectSeqRef.current === seq) {
          setOpeningProjectId(null);
        }
      }
    },
    [flushPendingWorkspaceSave],
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const isStartupSplashCounting =
    startupFlow.stage !== "ready" && startupFlow.stage !== "failed" && !startupDismissed;

  useEffect(() => {
    if (!isStartupSplashCounting) return;
    const tick = () => {
      setStartupElapsedSec(
        Math.max(0, Math.floor((Date.now() - startupStartedAtRef.current) / 1000)),
      );
    };
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [isStartupSplashCounting]);

  // Initial startup load + retryable engine health gate + one-time non-destructive legacy migration
  const runEngineStartup = useCallback(
    async (options?: { allowRestart?: boolean }) => {
      const seq = ++startupSeqRef.current;
      const isStale = () => !mountedRef.current || startupSeqRef.current !== seq;
      const profile = getBackendConnectionProfile();
      const isRemote = profile.mode !== "local_sidecar";
      const initialEndpoint = profile.baseUrl || getApiBaseUrl();

      startupStartedAtRef.current = Date.now();
      setStartupElapsedSec(0);
      setStartupDismissed(false);
      setHubError(null);
      setLoading(true);
      setStartupFlow({
        stage: !isRemote && isTauri() ? "booting" : "connecting",
        failedAtStep: 0,
        isRemote,
        endpoint: initialEndpoint,
        engineVersion: null,
        error: null,
        diagnosticDetail: null,
        logPath: null,
        retrying: Boolean(options?.allowRestart),
      });

      let engineVersion: string | null = null;
      let activeEndpoint = initialEndpoint;

      if (!isRemote && isTauri()) {
        let status: NativeBackendStatus | null = null;
        try {
          status = await getNativeBackendStatus();
          if (isStale()) return;

          if (options?.allowRestart && (!status || (!status.starting && !status.reachable))) {
            const restarted = await restartNativeBackend();
            if (isStale()) return;
            if (restarted) status = restarted;
          }

          activeEndpoint = status?.url || getApiBaseUrl();
          const needsWait = Boolean(
            status &&
              (status.starting || (status.managed_running && !status.reachable)),
          );

          if (needsWait) {
            setEngineStarting(true);
            let lastStatus: NativeBackendStatus | null = status;
            setStartupFlow((prev) => ({
              ...prev,
              stage: status?.starting ? "booting" : "connecting",
              endpoint: activeEndpoint,
              logPath: status?.log_path ?? prev.logPath,
              retrying: false,
            }));

            const ready = await waitForNativeBackendReady({
              timeoutMs: 90000,
              onStatus: (next) => {
                lastStatus = next;
                if (isStale()) return;
                if (next.url) activeEndpoint = next.url;
                setStartupFlow((prev) => ({
                  ...prev,
                  stage: next.starting
                    ? "booting"
                    : next.reachable
                      ? "verifying"
                      : "connecting",
                  endpoint: activeEndpoint,
                  logPath: next.log_path ?? prev.logPath,
                  retrying: false,
                }));
              },
            });
            if (isStale()) return;
            setEngineStarting(false);

            if (!ready) {
              const latest = (await getNativeBackendStatus()) ?? lastStatus;
              if (isStale()) return;
              setNativeBackendSettled(true);
              setLoading(false);
              const exitedEarly = Boolean(
                latest &&
                  !latest.starting &&
                  !latest.managed_running &&
                  !latest.reachable,
              );
              setStartupFlow((prev) => ({
                ...prev,
                stage: "failed",
                failedAtStep: exitedEarly ? 0 : 1,
                endpoint: latest?.url || activeEndpoint,
                diagnosticDetail: latest?.last_error ?? null,
                logPath: latest?.log_path ?? prev.logPath,
                retrying: false,
                error: exitedEarly
                  ? formatNativeExitReason(latest)
                  : tr("desktopProjectShell.engineTimedOutAfter90Seconds"),
              }));
              return;
            }
          }

          setStartupFlow((prev) => ({
            ...prev,
            stage: "verifying",
            endpoint: activeEndpoint,
            logPath: status?.log_path ?? prev.logPath,
            retrying: false,
          }));
          const healthReport = await fetchHealth({ fast: true });
          if (isStale()) return;
          engineVersion = healthReport.version ?? null;
          activeEndpoint = getApiBaseUrl();
          void fetchEditionInfo();
          loadPresetsV2();
          loadMobileP2pStatus();
        } catch (err) {
          if (isStale()) return;
          setEngineStarting(false);
          setLoading(false);
          const latest = (await getNativeBackendStatus().catch(() => null)) ?? status;
          if (isStale()) return;
          const processMissing = Boolean(
            latest && !latest.starting && !latest.managed_running && !latest.reachable,
          );
          setStartupFlow((prev) => ({
            ...prev,
            stage: "failed",
            failedAtStep: processMissing ? 0 : 2,
            endpoint: latest?.url || activeEndpoint,
            diagnosticDetail: latest?.last_error ?? null,
            logPath: latest?.log_path ?? prev.logPath,
            retrying: false,
            error: processMissing
              ? formatNativeExitReason(latest)
              : formatStartupError(err, false),
          }));
          return;
        } finally {
          if (!isStale()) {
            setNativeBackendSettled(true);
          }
        }
      } else {
        activeEndpoint = getApiBaseUrl();
        setStartupFlow((prev) => ({
          ...prev,
          stage: "connecting",
          endpoint: activeEndpoint,
          retrying: false,
        }));

        let healthReport = null;
        let lastErr: unknown = null;
        const retryDelaysMs = [0, 700, 1200];
        for (let attempt = 0; attempt < retryDelaysMs.length; attempt += 1) {
          if (retryDelaysMs[attempt] > 0) {
            await new Promise((resolve) => window.setTimeout(resolve, retryDelaysMs[attempt]));
          }
          if (isStale()) return;
          try {
            healthReport = await fetchHealth({ fast: true });
            break;
          } catch (err) {
            lastErr = err;
            if (
              err instanceof ApiHttpError &&
              (err.status === 401 || err.status === 402 || err.status === 403)
            ) {
              break;
            }
          }
        }
        if (isStale()) return;
        if (!healthReport) {
          setLoading(false);
          setStartupFlow((prev) => ({
            ...prev,
            stage: "failed",
            failedAtStep: 1,
            endpoint: activeEndpoint,
            diagnosticDetail: null,
            retrying: false,
            error: formatStartupError(lastErr, isRemote),
          }));
          return;
        }
        engineVersion = healthReport.version ?? null;
        void fetchEditionInfo();
        loadPresetsV2();
        loadMobileP2pStatus();
      }

      if (isStale()) return;
      setStartupFlow((prev) => ({
        ...prev,
        stage: "loading_workspace",
        endpoint: activeEndpoint,
        engineVersion,
        retrying: false,
      }));

      const loaded = await refreshProjects(false);
      if (isStale()) return;
      if (!loaded) {
        setStartupFlow((prev) => ({
          ...prev,
          stage: "failed",
          failedAtStep: 3,
          endpoint: activeEndpoint,
          engineVersion,
          retrying: false,
          error: tr("desktopProjectShell.engineReadyButProjectsCouldNot"),
        }));
        return;
      }

      let effectiveList = loaded;
      const currentPrefs = loadProjectHubPreferences();

      // Migrate legacy global editor-workspace.json once if it contains real folder/edits.
      const hasLegacyData = Boolean(
        legacyWorkspace &&
          (legacyWorkspace.input_dir.trim() ||
            Object.keys(legacyWorkspace.histories ?? {}).some((k) => k !== "__workspace__")),
      );
      if (!currentPrefs.legacyWorkspaceMigrated && hasLegacyData && legacyWorkspace) {
        try {
          const folderTail = legacyWorkspace.input_dir.trim().split(/[/\\]/).filter(Boolean).pop();
          const migrated = await createProject({
            project_name: folderTail ? tr("desktopProjectShell.legacyWorkspace", { folderTail }) : tr("desktopProjectShell.unarchivedWorkspace"),
            notes: tr("desktopProjectShell.desktopWorkspaceRetainedDuringTheProject"),
            origin: "migrated_legacy",
            output_dir: legacyWorkspace.output_dir || "",
          });
          const photos: ProjectWorkspaceUpdateRequest["photos"] = {};
          const paths = new Set<string>(legacyWorkspace.imported_paths ?? []);
          for (const k of Object.keys(legacyWorkspace.histories ?? {})) {
            if (k && k !== "__workspace__") paths.add(k);
          }
          if (legacyWorkspace.preview_path) paths.add(legacyWorkspace.preview_path);
          for (const p of paths) {
            const hist = legacyWorkspace.histories?.[p];
            const active = hist?.entries?.[hist.index];
            photos[p] = {
              source_path: p,
              filename: p.split(/[/\\]/).pop() || "photo",
              origin: "local_folder",
              recipe: (active?.recipe ?? (p === legacyWorkspace.preview_path
                ? legacyWorkspace.active_recipe : recipeForNewPhoto(legacyWorkspace.active_recipe))) as unknown as Record<string, unknown>,
              preset_stack: active?.preset_stack ?? null,
              culling: {},
              history: (hist as unknown as Record<string, unknown>) ?? null,
            };
          }
          await saveProjectWorkspace(migrated.project_id, {
            input_dir: legacyWorkspace.input_dir || "",
            source_dirs: legacyWorkspace.input_dir ? [legacyWorkspace.input_dir] : [],
            output_dir: legacyWorkspace.output_dir || "",
            compute_mode: legacyWorkspace.compute_mode || "local",
            selected_path: legacyWorkspace.preview_path || "",
            import_scope: legacyWorkspace.import_scope === "paths" ? "files" : "folder",
            imported_paths: legacyWorkspace.imported_paths,
            active_recipe: legacyWorkspace.active_recipe as unknown as Record<string, unknown>,
            photos,
            last_sync: legacyWorkspace.last_sync
              ? (legacyWorkspace.last_sync as unknown as Record<string, unknown>)
              : null,
          });
          saveProjectHubPreferences({ legacyWorkspaceMigrated: true });
          const refreshed = await refreshProjects(true);
          if (refreshed) effectiveList = refreshed;
        } catch (error) {
          if (!isStale()) {
            setHubError(tr("desktopProjectShell.migrationIncompleteOriginalWorkspacePreserved", { value: error instanceof Error ? error.message : String(error) }));
            setStartupFlow((prev) => ({
              ...prev,
              stage: "ready",
              endpoint: activeEndpoint,
              engineVersion,
              error: null,
              retrying: false,
            }));
          }
          return;
        }
      } else if (!currentPrefs.legacyWorkspaceMigrated && !legacyWorkspaceError) {
        saveProjectHubPreferences({ legacyWorkspaceMigrated: true });
      }

      if (isStale()) return;

      // Respect user preference if they explicitly opted into auto-opening the last project.
      if (currentPrefs.autoOpenLastProject && currentPrefs.lastProjectId) {
        const match = effectiveList.find((p) => p.project_id === currentPrefs.lastProjectId);
        if (match) {
          await openProjectByRecord(match);
          if (!isStale()) {
            setStartupFlow((prev) => ({
              ...prev,
              stage: "ready",
              endpoint: activeEndpoint,
              engineVersion,
              error: null,
              retrying: false,
            }));
          }
          return;
        }
      }

      setStartupFlow((prev) => ({
        ...prev,
        stage: "ready",
        endpoint: activeEndpoint,
        engineVersion,
        error: null,
        retrying: false,
      }));
      void refreshAiModelsState(true);
    },
    [
      legacyWorkspace,
      legacyWorkspaceError,
      loadMobileP2pStatus,
      loadPresetsV2,
      openProjectByRecord,
      refreshAiModelsState,
      refreshProjects,
    ],
  );

  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;
    void runEngineStartup({ allowRestart: false });
  }, [runEngineStartup]);

  const modelPackStats = useMemo(
    () =>
      resolveRecommendedPackStats(
        aiModels,
        aiAcceleration?.hardware.effective_tier,
      ),
    [aiModels, aiAcceleration?.hardware.effective_tier],
  );

  // Poll model download progress while setup dialog is open or downloads run in background on Hub.
  useEffect(() => {
    if (activeSession || quickDraftMode.open || engineStarting || startupFlow.stage !== "ready") return;
    if (!modelSetupOpen && modelPackStats.activeCount === 0) return;
    const timer = window.setInterval(() => {
      void refreshAiModelsState(false);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [
    activeSession,
    engineStarting,
    modelPackStats.activeCount,
    modelSetupOpen,
    quickDraftMode.open,
    refreshAiModelsState,
    startupFlow.stage,
  ]);

  const handleChangeSetupMirror = useCallback(
    async (mirror: DownloadMirrorMode) => {
      setSelectedMirror(mirror);
      setModelSetupError(null);
      if (modelPackStats.activeCount > 0) {
        try {
          const nextAcc = await updateAccelerationConfig({ download_mirror: mirror });
          setAiAcceleration(nextAcc);
        } catch (err) {
          setModelSetupError(err instanceof Error ? err.message : tr("desktopProjectShell.couldNotSwitchDownloadSource"));
        }
      }
    },
    [modelPackStats.activeCount],
  );

  const handleStartRecommendedDownload = useCallback(
    async (overrideMirror?: DownloadMirrorMode) => {
      setModelSetupBusy(true);
      setModelSetupError(null);
      try {
        const targetMirror = overrideMirror ?? selectedMirror;
        if (overrideMirror) {
          setSelectedMirror(overrideMirror);
        }
        if (
          aiAcceleration &&
          targetMirror !== aiAcceleration.runtime_config.download_mirror
        ) {
          const nextAcc = await updateAccelerationConfig({
            download_mirror: targetMirror,
          });
          setAiAcceleration(nextAcc);
        }
        await installRecommendedPack(
          aiAcceleration?.hardware.effective_tier,
          undefined,
          { includeHeavyGenerative: false },
        );
        setPrefs(saveProjectHubPreferences({ modelSetupPromptHandled: true }));
        await refreshAiModelsState(false);
      } catch (err) {
        setModelSetupError(
          err instanceof Error ? err.message : tr("desktopProjectShell.downloadCouldNotStartRetryLater"),
        );
      } finally {
        setModelSetupBusy(false);
      }
    },
    [aiAcceleration, refreshAiModelsState, selectedMirror],
  );

  const handlePauseRecommendedDownload = useCallback(async () => {
    setModelSetupBusy(true);
    setModelSetupError(null);
    try {
      await cancelAIModelDownloads();
      await refreshAiModelsState(false);
    } catch (err) {
      setModelSetupError(err instanceof Error ? err.message : tr("desktopProjectShell.pauseFailed"));
    } finally {
      setModelSetupBusy(false);
    }
  }, [refreshAiModelsState]);

  const handleSkipModelSetup = useCallback(() => {
    setPrefs(saveProjectHubPreferences({ modelSetupPromptHandled: true }));
    setModelSetupError(null);
    setModelSetupOpen(false);
  }, []);

  const handleContinueModelSetupInBackground = useCallback(() => {
    setPrefs(saveProjectHubPreferences({ modelSetupPromptHandled: true }));
    setModelSetupError(null);
    setModelSetupOpen(false);
  }, []);

  const handleCompleteModelSetup = useCallback(() => {
    setPrefs(saveProjectHubPreferences({ modelSetupPromptHandled: true }));
    setModelSetupError(null);
    setModelSetupOpen(false);
  }, []);

  const handleOpenModelSetup = useCallback(() => {
    setModelSetupError(null);
    void refreshAiModelsState(false);
    setModelSetupOpen(true);
  }, [refreshAiModelsState]);

  // Periodically refresh hub every 6s while visible so newly created mobile projects appear live.
  useEffect(() => {
    if (activeSession || quickDraftMode.open || engineStarting || startupFlow.stage !== "ready") return;
    let cancelled = false;
    let timer: number | null = null;
    const schedule = () => {
      timer = window.setTimeout(() => {
        void refreshProjects(true).finally(() => {
          if (!cancelled) schedule();
        });
      }, 6000);
    };
    schedule();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [activeSession, engineStarting, quickDraftMode.open, refreshProjects, startupFlow.stage]);

  const existingNames = useMemo(() => projects.map((p) => p.project_name), [projects]);

  const handleQuickDropImport = useCallback(
    async (droppedPaths: string[]) => {
      const cleaned = droppedPaths.map((p) => p.trim()).filter(Boolean);
      if (cleaned.length === 0 || dropInProgress.current) return;
      dropInProgress.current = true;
      setImportingDrop(true);
      setHubError(null);
      try {
        const inspection = await inspectPaths(cleaned);
        const paths = inspection.images.map((image) => image.path);
        if (paths.length === 0) throw new Error(tr("desktopProjectShell.noSupportedOriginalsFound"));
        const folder =
          cleaned.length === 1 &&
          Boolean(inspection.folder) &&
          projectPathKey(cleaned[0]) === projectPathKey(inspection.folder)
            ? inspection.folder
            : "";
        const defaultName = formatDefaultProjectName(new Date(), existingNames);
        const folderName = inspection.folder.split(/[/\\]/).filter(Boolean).pop();
        const projectName = folderName
          ? (folder ? folderName : `${defaultName.slice(0, 10)} ${folderName}`)
          : defaultName;
        const project = await createProject({ project_name: projectName, input_dir: folder });
        setProjects((prev) => [project, ...prev]);
        let opened = project;
        if (!folder) {
          for (let offset = 0; offset < paths.length; offset += 2000) {
            const imported = await importProjectSources(project.project_id, { paths: paths.slice(offset, offset + 2000) });
            opened = imported.project;
          }
        }
        await openProjectByRecord(opened);
      } catch (err) {
        setHubError(err instanceof Error ? err.message : String(err));
      } finally {
        dropInProgress.current = false;
        setImportingDrop(false);
      }
    },
    [existingNames, openProjectByRecord],
  );

  // Native Tauri window drag-drop while on the Project Hub screen
  useEffect(() => {
    if (
      !isTauri() ||
      activeSession ||
      quickDraftMode.open ||
      createOpen ||
      Boolean(settingsProject) ||
      mobileP2pOpen ||
      aiToolboxOpen ||
      hubSettingsOpen
    ) {
      return;
    }
    let active = true;
    let unlisten: (() => void) | undefined;
    void import("@tauri-apps/api/webview")
      .then(async ({ getCurrentWebview }) => {
        if (!active) return;
        const stop = await getCurrentWebview().onDragDropEvent((event) => {
          if (!active) return;
          if (event.payload.type === "drop" && event.payload.paths.length > 0) {
            void handleQuickDropImport(event.payload.paths);
          }
        });
        if (active) unlisten = stop;
        else stop();
      })
      .catch(() => {});
    return () => {
      active = false;
      unlisten?.();
    };
  }, [
    activeSession,
    quickDraftMode.open,
    createOpen,
    settingsProject,
    mobileP2pOpen,
    aiToolboxOpen,
    hubSettingsOpen,
    handleQuickDropImport,
  ]);

  const projectId = activeSession?.project.project_id;
  const handleScheduleWorkspaceSave = useCallback(
    (payload: ProjectWorkspaceUpdateRequest) => {
      if (!projectId) return;
      const seq = ++saveSeqRef.current;
      writer.stage({ projectId, payload, seq });
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
      }
      saveTimerRef.current = window.setTimeout(() => {
        saveTimerRef.current = null;
        void flushPendingWorkspaceSave().catch(() => {});
      }, 650);
    },
    [flushPendingWorkspaceSave, projectId, writer],
  );

  const handleBackToHub = useCallback(async () => {
    try {
      await flushPendingWorkspaceSave();
    } catch {
      return;
    }
    setActiveSession(null);
    setQuickDraftMode({ open: false });
    setPrefs(loadProjectHubPreferences());
    void refreshProjects(true);
    void refreshAiModelsState(false);
  }, [flushPendingWorkspaceSave, refreshAiModelsState, refreshProjects]);

  const handleOpenCreate = useCallback((seed?: CreateProjectSeed | null) => {
    setCreateSeed(seed ?? null);
    setCreateOpen(true);
  }, []);

  const handleOpenQuickDraft = useCallback(
    async (options?: { assistant?: boolean }) => {
      const seq = ++openProjectSeqRef.current;
      setHubError(null);
      try {
        await flushPendingWorkspaceSave();
        const [loaded] = await Promise.all([openWorkbench(), loadEditor()]);
        if (openProjectSeqRef.current !== seq) return;
        setActiveSession(null);
        setQuickDraftMode({
          open: true,
          assistant: options?.assistant,
          sessionId: ++sessionCounter.current,
          workspace: loaded.workspace,
          error: loaded.error,
        });
      } catch (err) {
        if (openProjectSeqRef.current === seq) {
          setHubError(err instanceof Error ? err.message : String(err));
        }
      }
    },
    [flushPendingWorkspaceSave],
  );

  const handleOpenAiAssistant = useCallback(() => {
    const target =
      (prefs.lastProjectId ? projects.find((p) => p.project_id === prefs.lastProjectId) : null) ??
      projects.find((p) => p.status !== "archived") ??
      null;
    if (target) {
      void openProjectByRecord(target, { initialAssistantOpen: true });
    } else {
      void handleOpenQuickDraft({ assistant: true });
    }
  }, [prefs.lastProjectId, projects, openProjectByRecord, handleOpenQuickDraft]);

  const handleCreateProject = useCallback(
    async (payload: ProjectCreateRequest) => {
      projectsSeqRef.current += 1;
      const created = await createProject(payload);
      projectsSeqRef.current += 1;
      setProjects((prev) => [created, ...prev]);
      await openProjectByRecord(created);
    },
    [openProjectByRecord],
  );

  const handleSaveSettings = useCallback(
    async (projectId: string, payload: ProjectUpdateRequest) => {
      if (activeSession?.project.project_id === projectId) {
        await flushPendingWorkspaceSave();
        saveSeqRef.current += 1;
      }
      projectsSeqRef.current += 1;
      const updated = await updateProject(projectId, payload);
      projectsSeqRef.current += 1;
      setProjects((prev) => prev.map((p) => (p.project_id === projectId ? updated : p)));
      setActiveSession((cur) =>
        cur && cur.project.project_id === projectId ? { ...cur, project: updated } : cur,
      );
      setSettingsProject((cur) => (cur?.project_id === projectId ? updated : cur));
    },
    [activeSession?.project.project_id, flushPendingWorkspaceSave],
  );

  const handleRelink = useCallback(
    async (projectId: string, payload: ProjectRelinkRequest) => {
      await flushPendingWorkspaceSave();
      saveSeqRef.current += 1;
      projectsSeqRef.current += 1;
      const res = await relinkProjectDirectory(projectId, payload);
      projectsSeqRef.current += 1;
      setProjects((prev) => prev.map((p) => (p.project_id === projectId ? res.project : p)));
      setSettingsProject((cur) => (cur?.project_id === projectId ? res.project : cur));
      if (activeSession?.project.project_id === projectId) {
        await openProjectByRecord(res.project);
      }
      return res;
    },
    [activeSession, flushPendingWorkspaceSave, openProjectByRecord],
  );

  const handleProjectUpdated = useCallback((updated: ProjectSummary) => {
    projectsSeqRef.current += 1;
    setProjects((prev) => {
      const exists = prev.some((p) => p.project_id === updated.project_id);
      return exists
        ? prev.map((p) => (p.project_id === updated.project_id ? updated : p))
        : [updated, ...prev];
    });
    setActiveSession((cur) =>
      cur && cur.project.project_id === updated.project_id ? { ...cur, project: updated } : cur,
    );
    setSettingsProject((cur) => (cur?.project_id === updated.project_id ? updated : cur));
  }, []);

  const handleChangeStatus = useCallback(async (projectId: string, status: ProjectStatus) => {
    try {
      projectsSeqRef.current += 1;
      const updated = await updateProject(projectId, { status });
      projectsSeqRef.current += 1;
      setProjects((prev) => prev.map((p) => (p.project_id === projectId ? updated : p)));
      setActiveSession((cur) =>
        cur && cur.project.project_id === projectId ? { ...cur, project: updated } : cur,
      );
      setSettingsProject((cur) => (cur?.project_id === projectId ? updated : cur));
      setHubError(null);
    } catch (err) {
      setHubError(err instanceof Error ? err.message : String(err));
      throw err;
    }
  }, []);

  const handleDeleteProject = useCallback(
    async (project: ProjectSummary) => {
      try {
        projectsSeqRef.current += 1;
        await deleteProject(project.project_id);
        projectsSeqRef.current += 1;
        setProjects((prev) => prev.filter((p) => p.project_id !== project.project_id));
        if (prefs.lastProjectId === project.project_id) {
          setPrefs(saveProjectHubPreferences({ lastProjectId: null }));
        }
        setHubError(null);
      } catch (err) {
        setHubError(err instanceof Error ? err.message : String(err));
        throw err;
      }
    },
    [prefs.lastProjectId],
  );

  const handleOpenActiveProjectSettings = useCallback(() => {
    const projectIdToOpen = activeSessionRef.current?.project.project_id;
    if (!projectIdToOpen) return;
    void flushPendingWorkspaceSave()
      .catch(() => {})
      .finally(() => {
        const latest = activeSessionRef.current;
        if (latest && latest.project.project_id === projectIdToOpen) {
          setSettingsProject(latest.project);
        }
      });
  }, [flushPendingWorkspaceSave]);

  const saveAlert = saveError && (
    <div className="hub-save-alert" role="alert">
      <span>{tr("desktopProjectShell.changesNotSaved")} {saveError}</span>
      <button type="button" className="btn btn-glass btn-xs"
        onClick={() => void flushPendingWorkspaceSave().catch(() => {})}>{tr("aiModelCenterDialog.retry")}</button>
    </div>
  );

  if (quickDraftMode.open) {
    return (
      <>
        <App
          key={quickDraftMode.sessionId ?? "quick-draft"}
          initialWorkspace={quickDraftMode.workspace !== undefined ? quickDraftMode.workspace : legacyWorkspace}
          workspaceError={quickDraftMode.error !== undefined ? quickDraftMode.error : legacyWorkspaceError}
          initialAssistantOpen={quickDraftMode.assistant}
          onBackToProjectHub={() => void handleBackToHub()}
        />
        {saveAlert}
      </>
    );
  }

  if (activeSession) {
    return (
      <>
        <App
          key={activeSession.sessionId}
          initialWorkspace={activeSession.initialAppWorkspace}
          workspaceError={null}
          activeProject={activeSession.project}
          initialProjectCulling={activeSession.initialCulling}
          projectOfflinePaths={activeSession.offlinePaths}
          existingProjectPhotos={activeSession.checkpoint.merged
            ? activeSession.checkpoint.editor.photos : activeSession.checkpoint.server.photos}
          initialAssistantOpen={activeSession.initialAssistantOpen}
          onPersistProjectWorkspace={handleScheduleWorkspaceSave}
          onBackToProjectHub={() => void handleBackToHub()}
          onOpenProjectSettings={handleOpenActiveProjectSettings}
          onChangeProjectStatus={(st) =>
            void handleChangeStatus(activeSession.project.project_id, st).catch(() => {})
          }
          onProjectUpdated={handleProjectUpdated}
        />
        {saveAlert || (activeSession.checkpoint.merged && (
          <div className="hub-save-alert" role="status">
            <span>{tr("desktopProjectShell.mergedChangesFromOtherDevices")}</span>
            <button type="button" className="btn btn-glass btn-xs"
              onClick={() => void openProjectByRecord(activeSession.project)}>{tr("desktopProjectShell.refreshLibrary")}</button>
          </div>
        ))}
        <ProjectSettingsDialog
          open={Boolean(settingsProject)}
          project={settingsProject}
          offlinePaths={activeSession.offlinePaths}
          presetsV2={presetsV2}
          onClose={() => setSettingsProject(null)}
          onSave={handleSaveSettings}
          onRelink={handleRelink}
        />
      </>
    );
  }

  if (
    startupFlow.stage !== "ready" &&
    !startupDismissed &&
    !activeSession &&
    !quickDraftMode.open
  ) {
    return (
      <EngineStartupSplash
        stage={startupFlow.stage}
        failedAtStep={startupFlow.failedAtStep}
        isRemote={startupFlow.isRemote}
        endpoint={startupFlow.endpoint}
        engineVersion={startupFlow.engineVersion}
        elapsedSec={startupElapsedSec}
        error={startupFlow.error}
        diagnosticDetail={startupFlow.diagnosticDetail}
        logPath={startupFlow.logPath}
        canRestartNative={isTauri() && !startupFlow.isRemote}
        retrying={startupFlow.retrying}
        onRetry={() => void runEngineStartup({ allowRestart: true })}
        onContinueOffline={() => {
          setStartupDismissed(true);
          setLoading(false);
          if (startupFlow.error) {
            setHubError(startupFlow.error);
          }
        }}
      />
    );
  }

  const hubEngineStatus = {
    state:
      startupFlow.stage === "ready"
        ? ("ready" as const)
        : startupFlow.stage === "failed"
          ? ("offline" as const)
          : ("starting" as const),
    version: startupFlow.engineVersion,
    accelerator:
      aiAcceleration?.hardware.gpu?.name ||
      aiAcceleration?.hardware.selected_provider ||
      null,
    endpoint: startupFlow.endpoint,
    isRemote: startupFlow.isRemote,
  };

  return (
    <>
      <ProjectHubView
        projects={projects}
        loading={loading}
        engineStarting={engineStarting}
        openingProjectId={openingProjectId}
        importingDrop={importingDrop}
        error={hubError}
        lastProjectId={prefs.lastProjectId}
        autoOpenLastProject={prefs.autoOpenLastProject}
        mobileP2pActive={mobileP2pActive}
        engineStatus={hubEngineStatus}
        onRetryEngineStartup={() => void runEngineStartup({ allowRestart: true })}
        onToggleAutoOpenLast={(enabled) =>
          setPrefs(saveProjectHubPreferences({ autoOpenLastProject: enabled }))
        }
        onRefresh={() => void refreshProjects(false)}
        onOpenCreate={handleOpenCreate}
        onOpenProject={(p) => void openProjectByRecord(p)}
        onOpenSettings={(p) => setSettingsProject(p)}
        onChangeStatus={handleChangeStatus}
        onDeleteProject={handleDeleteProject}
        onOpenMobileP2p={() => setMobileP2pOpen(true)}
        onOpenAiToolbox={() => setAiToolboxOpen(true)}
        onOpenModelSetup={handleOpenModelSetup}
        onOpenAppSettings={() => setHubSettingsOpen(true)}
        onOpenAiAssistant={handleOpenAiAssistant}
        onQuickDropImport={handleQuickDropImport}
        onOpenQuickDraft={() => void handleOpenQuickDraft()}
        modelPackProgress={
          aiModels.length > 0
            ? {
                activeCount: modelPackStats.activeCount,
                failedCount: modelPackStats.failedModels.length,
                overallProgress: modelPackStats.overallProgress,
                installedCount: modelPackStats.installedModels.length,
                totalCount: modelPackStats.models.length,
                speedBytesPerSec: modelPackStats.totalSpeedBytesPerSec,
              }
            : null
        }
      />

      <CreateProjectDialog
        open={createOpen}
        existingNames={existingNames}
        presetsV2={presetsV2}
        seed={createSeed}
        onClose={() => {
          setCreateOpen(false);
          setCreateSeed(null);
        }}
        onCreate={handleCreateProject}
      />

      <ProjectSettingsDialog
        open={Boolean(settingsProject)}
        project={settingsProject}
        presetsV2={presetsV2}
        onClose={() => setSettingsProject(null)}
        onSave={handleSaveSettings}
        onRelink={handleRelink}
      />

      <MobileP2pDialog
        open={mobileP2pOpen}
        onClose={() => setMobileP2pOpen(false)}
        onAnyOnlineChange={setMobileP2pActive}
      />

      <AIModelCenterDialog
        open={aiToolboxOpen}
        engineStarting={engineStarting}
        acceleration={aiAcceleration}
        onAccelerationChange={setAiAcceleration}
        onModelsSync={setAiModels}
        onClose={() => setAiToolboxOpen(false)}
      />

      <FirstRunModelSetupDialog
        open={modelSetupOpen}
        models={aiModels}
        acceleration={aiAcceleration}
        selectedMirror={selectedMirror}
        busy={modelSetupBusy}
        error={modelSetupError}
        onChangeMirror={(mirror) => void handleChangeSetupMirror(mirror)}
        onStartDownload={() => void handleStartRecommendedDownload()}
        onPauseDownload={() => void handlePauseRecommendedDownload()}
        onRetryFailed={(switchToMirror) =>
          void handleStartRecommendedDownload(switchToMirror ? "hf_mirror" : undefined)
        }
        onContinueInBackground={handleContinueModelSetupInBackground}
        onSkip={handleSkipModelSetup}
        onCompleteClose={handleCompleteModelSetup}
        onOpenModelCenter={() => {
          setModelSetupOpen(false);
          setAiToolboxOpen(true);
        }}
      />

      <AppSettingsDialog
        open={hubSettingsOpen}
        onClose={() => {
          setHubSettingsOpen(false);
          setPrefs(loadProjectHubPreferences());
        }}
        onOpenModelCenter={() => setAiToolboxOpen(true)}
        mobileP2pActive={mobileP2pActive}
        onOpenMobileP2p={() => setMobileP2pOpen(true)}
      />

      <DeepLinkInstallDialog
        preview={hubDeepLink.preview}
        installing={hubDeepLink.installing}
        error={hubDeepLink.error}
        onConfirm={() => void hubDeepLink.confirmInstall()}
        onCancel={hubDeepLink.dismiss}
      />

      {hubNotice && (
        <div className="workbench-toast" role="status" aria-live="polite">
          {hubNotice}
        </div>
      )}
    </>
  );
}

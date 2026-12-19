import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import App from "../App";
import {
  cancelAIModelDownloads,
  fetchAIModels,
  fetchPresetsV2,
  getNativeBackendStatus,
  inspectPaths,
  installRecommendedPack,
  updateAccelerationConfig,
  waitForNativeBackendReady,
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
import { projectWorkspaceToAppInitialState } from "../services/projectWorkspaceAdapter";
import { draftWriter } from "../services/desktopWorkspace";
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
  ProjectWorkspaceState,
  ProjectWorkspaceUpdateRequest,
} from "../types/project";
import { AIModelCenterDialog } from "./AIModelCenterDialog";
import { AppSettingsDialog } from "./AppSettingsDialog";
import { CreateProjectDialog, type CreateProjectSeed } from "./CreateProjectDialog";
import { FirstRunModelSetupDialog } from "./FirstRunModelSetupDialog";
import { MobileP2pDialog } from "./MobileP2pDialog";
import { ProjectHubView } from "./ProjectHubView";
import { ProjectSettingsDialog } from "./ProjectSettingsDialog";

export interface DesktopProjectShellProps {
  legacyWorkspace: PersistedWorkspace | null;
  legacyWorkspaceError: string | null;
}

interface ActiveSession {
  sessionId: number;
  project: ProjectSummary;
  workspaceState: ProjectWorkspaceState;
  initialAppWorkspace: PersistedWorkspace;
  initialCulling: CullingState;
  offlinePaths: string[];
  initialAssistantOpen?: boolean;
}

export function DesktopProjectShell({
  legacyWorkspace,
  legacyWorkspaceError,
}: DesktopProjectShellProps) {
  const [prefs, setPrefs] = useState(() => loadProjectHubPreferences());
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [engineStarting, setEngineStarting] = useState(false);
  const [hubError, setHubError] = useState<string | null>(null);
  const [openingProjectId, setOpeningProjectId] = useState<string | null>(null);
  const [importingDrop, setImportingDrop] = useState(false);
  const [activeSession, setActiveSession] = useState<ActiveSession | null>(null);
  const [quickDraftMode, setQuickDraftMode] = useState<{ open: boolean; assistant?: boolean }>({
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
  const [saveError, setSaveError] = useState<string | null>(null);
  const [writer] = useState(() => new WorkspaceWriter<{
    projectId: string; payload: ProjectWorkspaceUpdateRequest;
  }>(async ({ projectId, payload }) => {
    const saved = await saveProjectWorkspace(projectId, payload);
    setActiveSession((cur) =>
      cur?.project.project_id === projectId
        ? { ...cur, workspaceState: saved, offlinePaths: saved.offline_paths }
        : cur,
    );
  }));
  const initializedRef = useRef(false);
  const sessionCounter = useRef(0);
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
          ((tsRes.value.running && tsRes.value.backendState === "Running") ||
            tsRes.value.systemTailscale.running);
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
    if (!isTauri()) {
      loadPresetsV2();
    }
  }, [loadPresetsV2]);

  useEffect(() => {
    loadMobileP2pStatus();
  }, [loadMobileP2pStatus]);

  const refreshProjects = useCallback(
    async (silent = false) => {
      if (!silent) {
        setLoading(true);
        setHubError(null);
      }
      try {
        const list = await listProjects({ includeArchived: true });
        setProjects(list);
        setHubError(null);
        if (!presetsLoadedRef.current) {
          loadPresetsV2();
        }
        return list;
      } catch (err) {
        if (!silent) {
          setHubError(err instanceof Error ? err.message : String(err));
        }
        return null;
      } finally {
        if (!silent) setLoading(false);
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
          const discard = await import("@tauri-apps/plugin-dialog")
            .then(({ confirm }) => confirm("最新修改尚未保存，仍要退出并放弃这些修改吗？", {
              kind: "warning", okLabel: "放弃修改并退出", cancelLabel: "返回编辑",
            }))
            .catch(() => false);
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
      setOpeningProjectId(project.project_id);
      setHubError(null);
      try {
        await flushPendingWorkspaceSave();
        const [ws, updatedProj] = await Promise.all([
          fetchProjectWorkspace(project.project_id),
          updateProject(project.project_id, { mark_opened: true }).catch(() => project),
        ]);
        const hydrated = projectWorkspaceToAppInitialState(updatedProj, ws);
        const nextPrefs = saveProjectHubPreferences({ lastProjectId: updatedProj.project_id });
        setPrefs(nextPrefs);
        setProjects((prev) => [
          updatedProj,
          ...prev.filter((item) => item.project_id !== updatedProj.project_id),
        ]);
        setQuickDraftMode({ open: false });
        setActiveSession({
          sessionId: ++sessionCounter.current,
          project: updatedProj,
          workspaceState: ws,
          initialAppWorkspace: hydrated.workspace,
          initialCulling: hydrated.culling,
          offlinePaths: hydrated.offlinePaths,
          initialAssistantOpen: options?.initialAssistantOpen,
        });
      } catch (err) {
        setHubError(err instanceof Error ? err.message : String(err));
      } finally {
        setOpeningProjectId(null);
      }
    },
    [flushPendingWorkspaceSave],
  );

  // Initial startup load + one-time non-destructive migration of legacy editor-workspace.json
  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;
    void (async () => {
      if (isTauri()) {
        const status = await getNativeBackendStatus();
        const needsWait = Boolean(
          status &&
            (status.starting ||
              ((status.auto_started || status.managed_running) && !status.reachable)),
        );
        if (needsWait) {
          setEngineStarting(true);
          setLoading(true);
          setHubError(null);
          await waitForNativeBackendReady({ timeoutMs: 90000 });
          setEngineStarting(false);
        }
        loadPresetsV2();
        loadMobileP2pStatus();
      }

      const loaded = await refreshProjects(false);
      if (!loaded) return;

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
            project_name: folderTail ? `历史工作区 · ${folderTail}` : "历史未归档工作区",
            notes: "升级至项目制工作流时自动保留的原桌面工作区记录",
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
          });
          saveProjectHubPreferences({ legacyWorkspaceMigrated: true });
          const refreshed = await refreshProjects(true);
          if (refreshed) effectiveList = refreshed;
        } catch (error) {
          setHubError(`历史工作区未完成迁移，原存档已保留。${error instanceof Error ? error.message : String(error)}`);
          return;
        }
      } else if (!currentPrefs.legacyWorkspaceMigrated && !legacyWorkspaceError) {
        saveProjectHubPreferences({ legacyWorkspaceMigrated: true });
      }

      // Respect user preference if they explicitly opted into auto-opening the last project.
      if (currentPrefs.autoOpenLastProject && currentPrefs.lastProjectId) {
        const match = effectiveList.find((p) => p.project_id === currentPrefs.lastProjectId);
        if (match) {
          await openProjectByRecord(match);
          return;
        }
      }
      void refreshAiModelsState(true);
    })();
  }, [
    legacyWorkspace,
    legacyWorkspaceError,
    loadMobileP2pStatus,
    loadPresetsV2,
    openProjectByRecord,
    refreshAiModelsState,
    refreshProjects,
  ]);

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
    if (activeSession || quickDraftMode.open || engineStarting) return;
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
          setModelSetupError(err instanceof Error ? err.message : "切换下载线路失败");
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
          err instanceof Error ? err.message : "启动模型下载失败，请稍后重试",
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
      setModelSetupError(err instanceof Error ? err.message : "暂停下载失败");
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
    if (activeSession || quickDraftMode.open || engineStarting) return;
    const timer = window.setInterval(() => {
      void refreshProjects(true);
    }, 6000);
    return () => window.clearInterval(timer);
  }, [activeSession, engineStarting, quickDraftMode.open, refreshProjects]);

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
        if (paths.length === 0) throw new Error("未找到支持的原片。");
        const normalizeFolder = (path: string) => path.replace(/\\/g, "/").replace(/\/+$/, "");
        const folder = cleaned.length === 1 && normalizeFolder(cleaned[0]) === normalizeFolder(inspection.folder)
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
    if (!isTauri() || activeSession || quickDraftMode.open || createOpen || Boolean(settingsProject)) {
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
  }, [activeSession, quickDraftMode.open, createOpen, settingsProject, handleQuickDropImport]);

  const projectId = activeSession?.project.project_id;
  const handleScheduleWorkspaceSave = useCallback(
    (payload: ProjectWorkspaceUpdateRequest) => {
      if (!projectId) return;
      writer.stage({ projectId, payload });
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
      }
      saveTimerRef.current = window.setTimeout(() => {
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
    void refreshProjects(true);
    void refreshAiModelsState(false);
  }, [flushPendingWorkspaceSave, refreshAiModelsState, refreshProjects]);

  const handleOpenCreate = useCallback((seed?: CreateProjectSeed | null) => {
    setCreateSeed(seed ?? null);
    setCreateOpen(true);
  }, []);

  const handleOpenAiAssistant = useCallback(() => {
    const target =
      (prefs.lastProjectId ? projects.find((p) => p.project_id === prefs.lastProjectId) : null) ??
      projects.find((p) => p.status !== "archived") ??
      null;
    if (target) {
      void openProjectByRecord(target, { initialAssistantOpen: true });
    } else {
      setQuickDraftMode({ open: true, assistant: true });
    }
  }, [prefs.lastProjectId, projects, openProjectByRecord]);

  const handleCreateProject = useCallback(
    async (payload: ProjectCreateRequest) => {
      const created = await createProject(payload);
      setProjects((prev) => [created, ...prev]);
      await openProjectByRecord(created);
    },
    [openProjectByRecord],
  );

  const handleSaveSettings = useCallback(
    async (projectId: string, payload: ProjectUpdateRequest) => {
      const updated = await updateProject(projectId, payload);
      setProjects((prev) => prev.map((p) => (p.project_id === projectId ? updated : p)));
      setActiveSession((cur) =>
        cur && cur.project.project_id === projectId ? { ...cur, project: updated } : cur,
      );
    },
    [],
  );

  const handleRelink = useCallback(
    async (projectId: string, payload: ProjectRelinkRequest) => {
      await flushPendingWorkspaceSave();
      const res = await relinkProjectDirectory(projectId, payload);
      setProjects((prev) => prev.map((p) => (p.project_id === projectId ? res.project : p)));
      if (activeSession?.project.project_id === projectId) {
        await openProjectByRecord(res.project);
      }
    },
    [activeSession, flushPendingWorkspaceSave, openProjectByRecord],
  );

  const handleChangeStatus = useCallback(async (projectId: string, status: ProjectStatus) => {
    const updated = await updateProject(projectId, { status });
    setProjects((prev) => prev.map((p) => (p.project_id === projectId ? updated : p)));
    setActiveSession((cur) =>
      cur && cur.project.project_id === projectId ? { ...cur, project: updated } : cur,
    );
  }, []);

  const handleDeleteProject = useCallback(
    async (project: ProjectSummary) => {
      await deleteProject(project.project_id);
      setProjects((prev) => prev.filter((p) => p.project_id !== project.project_id));
      if (prefs.lastProjectId === project.project_id) {
        setPrefs(saveProjectHubPreferences({ lastProjectId: null }));
      }
    },
    [prefs.lastProjectId],
  );

  const saveAlert = saveError && (
    <div className="workbench-notice" role="alert">
      <span>最新修改未保存。{saveError}</span>
      <button type="button" className="btn btn-glass btn-xs"
        onClick={() => void flushPendingWorkspaceSave().catch(() => {})}>重试</button>
    </div>
  );

  if (quickDraftMode.open) {
    return (
      <>
        <App
          initialWorkspace={legacyWorkspace}
          workspaceError={legacyWorkspaceError}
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
          existingProjectPhotos={activeSession.workspaceState.photos}
          initialAssistantOpen={activeSession.initialAssistantOpen}
          onPersistProjectWorkspace={handleScheduleWorkspaceSave}
          onBackToProjectHub={() => void handleBackToHub()}
          onOpenProjectSettings={() => setSettingsProject(activeSession.project)}
          onChangeProjectStatus={(st) =>
            void handleChangeStatus(activeSession.project.project_id, st)
          }
        />
        {saveAlert}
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
        onOpenQuickDraft={() => setQuickDraftMode({ open: true })}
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
        onClose={() => setHubSettingsOpen(false)}
        onOpenModelCenter={() => setAiToolboxOpen(true)}
        mobileP2pActive={mobileP2pActive}
        onOpenMobileP2p={() => setMobileP2pOpen(true)}
      />
    </>
  );
}

import { initializeLanguage, t, useLocale } from "./i18n";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ImagePlus,
  Loader2,
  MoreHorizontal,
  Plus,
} from "lucide-react";
import { HomeRigConnectSheet } from "./components/HomeRigConnectSheet";
import {
  MobileBottomControls,
  type ControlTab,
  type ImportFormatMode,
  type NextPhotoEffectMode,
} from "./components/MobileBottomControls";
import { MobileCanvasStage } from "./components/MobileCanvasStage";
import { MobileLiveMonitorStage } from "./components/MobileLiveMonitorStage";
import { MobileProjectsHome } from "./components/MobileProjectsHome";
import { MobileUpdateModal } from "./components/MobileUpdateModal";
import {
  checkMobileAppUpdate,
  dismissMobileUpdateVersion,
  getCurrentMobileVersion,
  loadMobileUpdatePreferences,
  markMobileStartupUpdateChecked,
  shouldRunMobileStartupUpdateCheck,
  type MobileUpdateCheckResult,
} from "./services/mobileUpdater";
import {
  connectSonyUsbCamera,
  DEFAULT_SONY_USB_STATUS,
  DEFAULT_WIRELESS_FTP_STATUS,
  drainPendingSonyCapturesInOrder,
  getAndroidBridgeInfo,
  getCameraDiagnosticsJson,
  getSonyUsbStatus,
  getWirelessFtpStatus,
  isSonyAndroidUsbSupported,
  isWirelessFtpSupported,
  setAndroidKeepScreenOn,
  setSonyCaptureFormatFilter,
  setSonyLiveViewEnabled,
  startWirelessFtpReceiver,
  stopWirelessFtpReceiver,
  triggerSonyRemoteShutter,
  type SonyUsbStatus,
  type WirelessFtpStatus,
} from "./services/sonyUsbCamera";
import {
  buildHomeTetherWsUrl,
  clearSavedHomeRigConfig,
  connectWithManualP2p,
  connectWithPairingCode,
  connectWithUnifiedTicket,
  downloadHomeRigFullExport,
  fetchHomeRigPresetsV2,
  ingestPhotoToHomeProject,
  inspectHomeFolder,
  loadSavedHomeRigConfig,
  probeHomeRig,
  reconnectSavedHomeRig,
  refreshHomeRigP2pStatus,
  requestHomeRigWebpPreview,
  saveHomeRigConfig,
  startHomeTetherSession,
  stopHomeTetherSession,
  syncMobileProjectToHomeRig,
  uploadMobilePhotoToHomeRig,
  type MobileUploadProgress,
  type PreferredTransportChannel,
} from "./services/homeRigClient";
import { closeP2pTunnel } from "./services/p2pTunnelClient";
import {
  formatHomeRigRouteBadge,
  notifyEmbeddedTsnetNetworkChange,
  stopEmbeddedTsnetClient,
} from "./services/tsnetTunnelClient";
import { mobileProjectStore, type PhotoUpload } from "./services/mobileProjectStore";
import { hasPhotoEdits, PhotoWriteQueue } from "./services/photoWriteQueue";
import { exportOfflineCanvasBlob } from "./services/mobileWebgl";
import {
  isRawFilename,
  loadLocalRawPreviewUrl,
  MOBILE_FILE_ACCEPT,
} from "./services/rawLocalDecoder";
import {
  buildSmartPreviewUploadFile,
  computeAdaptivePreviewMaxEdge,
  computeNormalizedRoiCropRect,
  ROI_ZOOM_THRESHOLD,
} from "./services/viewportAdaptive";
import { MOBILE_BUILTIN_PRESETS, parseLightroomXmp } from "./services/xmpMobile";
import {
  createDefaultColorRecipe,
  createDefaultMonitorAssist,
  createDefaultPortraitStrengths,
  createDefaultReshapeStrengths,
  createDefaultSceneAiSettings,
  createEmptyHsl,
  type HomeRigConnection,
  type MobileColorRecipe,
  type MobileComputeSource,
  type MobilePhotoSource,
  type MobilePortraitStrengths,
  type MobilePreset,
  type MobileProject,
  type MobileProjectPhotoRecord,
  type MobileReshapeStrengths,
  type MobileSceneAiSettings,
  type MobileV2PresetSelection,
  type MonitorAssistSettings,
  type PerFaceOverrideMap,
  type RemoteFolderImage,
  type RemoteTetherSession,
  type RemoteWorkstationPresetV2,
  type UploadBandwidthMode,
} from "./types/mobile";

const SAMPLE_PORTRAIT_URL = "/assets/sample-portrait.jpg";

function triggerBrowserDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

async function buildCompactThumbDataUrl(srcUrl: string, maxEdge = 480): Promise<string | null> {
  if (typeof document === "undefined") return null;
  if (srcUrl.startsWith("data:image/") && srcUrl.length < 180_000) {
    return srcUrl;
  }
  try {
    return await new Promise<string | null>((resolve) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        const w = img.naturalWidth || img.width || 1;
        const h = img.naturalHeight || img.height || 1;
        const scale = Math.min(1, maxEdge / Math.max(w, h));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(w * scale));
        canvas.height = Math.max(1, Math.round(h * scale));
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve(null);
          return;
        }
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/jpeg", 0.78));
      };
      img.onerror = () => resolve(null);
      img.src = srcUrl;
    });
  } catch {
    return null;
  }
}

const INITIAL_CONNECTION: HomeRigConnection = {
  baseUrl: "",
  token: "",
  connected: false,
  latencyMs: null,
  nodeInfo: null,
  lastError: null,
};

function recordToPhotoSource(rec: MobileProjectPhotoRecord): MobilePhotoSource {
  return {
    id: rec.id,
    projectId: rec.projectId,
    name: rec.name,
    origin: rec.origin,
    localPreviewUrl: rec.persistedPreviewDataUrl ?? null,
    localFile: null,
    hasPersistedOriginal: Boolean(rec.hasPersistedOriginal),
    remotePath: rec.remotePath ?? null,
    remoteSha256: rec.remoteSha256 ?? null,
    uploadedFullRaw: rec.uploadedFullRaw,
    editedAt: rec.editedAt ?? rec.addedAt,
    remoteAfterUrl: null,
    remoteBeforeUrl: null,
    sizeBytes: rec.sizeBytes,
    isRaw: rec.isRaw,
    rawExif: rec.rawExif ?? null,
    recipe: rec.recipe,
    strengths: rec.strengths,
    reshape: rec.reshape ?? createDefaultReshapeStrengths(),
    sceneAi: rec.sceneAi ?? createDefaultSceneAiSettings(),
    perFaceOverrides: rec.perFaceOverrides ?? {},
    presetId: rec.presetId,
    backendPreset: rec.backendPreset,
    v2Selection: rec.v2Selection ?? null,
  };
}

export const App: React.FC = () => {
  const locale = useLocale();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const xmpInputRef = useRef<HTMLInputElement | null>(null);
  const remoteDebounceRef = useRef<number | null>(null);
  const roiDebounceRef = useRef<number | null>(null);
  const remotePreviewSeqRef = useRef<number>(0);
  const roiPreviewSeqRef = useRef<number>(0);
  const remoteAbortRef = useRef<AbortController | null>(null);
  const roiAbortRef = useRef<AbortController | null>(null);
  const desktopProjectSyncInFlightRef = useRef<Map<string, Promise<string | null>>>(new Map());
  const autoUploadQueueRef = useRef<Promise<void>>(Promise.resolve());
  const tetherWsRef = useRef<WebSocket | null>(null);

  const [activeView, setActiveView] = useState<"projects" | "workspace">("projects");
  const [projects, setProjects] = useState<MobileProject[]>([]);
  const [activeProject, setActiveProject] = useState<MobileProject | null>(null);

  const [photos, setPhotos] = useState<MobilePhotoSource[]>([]);
  const [activePhotoId, setActivePhotoId] = useState<string | null>(null);
  const activePhotoIdRef = useRef(activePhotoId);
  activePhotoIdRef.current = activePhotoId;
  const [liveMonitorOpen, setLiveMonitorOpen] = useState(false);
  const [drawerCollapsed, setDrawerCollapsed] = useState(false);
  const [monitorAssist, setMonitorAssist] = useState<MonitorAssistSettings>(() =>
    createDefaultMonitorAssist(),
  );
  const [captureSignal, setCaptureSignal] = useState(0);
  const [activeTether, setActiveTether] = useState<RemoteTetherSession | null>(null);

  // Reference Image 1 Tether Settings (⑦ ⑧ ⑨)
  const [nextPhotoEffect, setNextPhotoEffect] = useState<NextPhotoEffectMode>("sync_previous");
  const [followLatestPhoto, setFollowLatestPhoto] = useState<boolean>(true);
  const [importFormat, setImportFormat] = useState<ImportFormatMode>("raw_and_jpeg");

  const [recipe, setRecipe] = useState<MobileColorRecipe>(() => createDefaultColorRecipe());
  const [strengths, setStrengths] = useState<MobilePortraitStrengths>(() =>
    createDefaultPortraitStrengths(),
  );
  const [reshape, setReshape] = useState<MobileReshapeStrengths>(() =>
    createDefaultReshapeStrengths(),
  );
  const [sceneAi, setSceneAi] = useState<MobileSceneAiSettings>(() =>
    createDefaultSceneAiSettings(),
  );
  const [perFaceOverrides, setPerFaceOverrides] = useState<PerFaceOverrideMap>({});

  const [presets, setPresets] = useState<MobilePreset[]>(() => [...MOBILE_BUILTIN_PRESETS]);
  const [remotePresetsV2, setRemotePresetsV2] = useState<RemoteWorkstationPresetV2[]>([]);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [activeV2Selection, setActiveV2Selection] = useState<MobileV2PresetSelection | null>(null);
  const [backendPreset, setBackendPreset] = useState<string>("natural_family");
  const [activeTab, setActiveTab] = useState<ControlTab>("tether");
  const [computeSource, setComputeSource] = useState<MobileComputeSource>("offline_local");
  const [uploadMode, setUploadMode] = useState<UploadBandwidthMode>("smart_preview");
  const [homeRig, setHomeRig] = useState<HomeRigConnection>(INITIAL_CONNECTION);
  const [connectSheetOpen, setConnectSheetOpen] = useState(false);
  const [isSendingToHost, setIsSendingToHost] = useState(false);

  const [adaptiveMaxEdge, setAdaptiveMaxEdge] = useState<number>(() =>
    computeAdaptivePreviewMaxEdge(),
  );
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [stageMetrics, setStageMetrics] = useState<{
    stageW: number;
    stageH: number;
    mediaW: number;
    mediaH: number;
  }>({ stageW: 360, stageH: 480, mediaW: 1280, mediaH: 960 });

  const [isRenderingRemote, setIsRenderingRemote] = useState(false);
  const [isRenderingRoi, setIsRenderingRoi] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [sonyUsbStatus, setSonyUsbStatus] = useState<SonyUsbStatus>(DEFAULT_SONY_USB_STATUS);
  const [wirelessFtpStatus, setWirelessFtpStatus] = useState<WirelessFtpStatus>(
    DEFAULT_WIRELESS_FTP_STATUS,
  );
  const [sonyLocalHttpPort, setSonyLocalHttpPort] = useState<number>(
    () => getAndroidBridgeInfo()?.localHttpPort ?? 0,
  );
  const [sonyImportedCount, setSonyImportedCount] = useState<number>(0);
  const sonyDrainInFlightRef = useRef<boolean>(false);
  const sonyRetryCountsRef = useRef<Map<string, number>>(new Map());
  const photosRef = useRef<MobilePhotoSource[]>(photos);
  photosRef.current = photos;

  const [appVersion] = useState<string>(() => getCurrentMobileVersion());
  const [updateResult, setUpdateResult] = useState<MobileUpdateCheckResult | null>(null);
  const [checkingUpdate, setCheckingUpdate] = useState<boolean>(false);
  const [updateModalOpen, setUpdateModalOpen] = useState<boolean>(false);
  const [dismissedUpdateVer, setDismissedUpdateVer] = useState<string | null>(
    () => loadMobileUpdatePreferences().dismissedVersion,
  );

  const activeProjectRef = useRef<MobileProject | null>(activeProject);
  const [localWrites] = useState(() => new PhotoWriteQueue(420, (projectId) => {
    if (activeProjectRef.current?.id === projectId) setStatusMessage(t("sync.saveFailed"));
  }));
  const [desktopWrites] = useState(() => new PhotoWriteQueue(1200, (projectId) => {
    if (activeProjectRef.current?.id === projectId) setStatusMessage(t("sync.desktopFailed"));
  }));
  const recipeRef = useRef<MobileColorRecipe>(recipe);
  const strengthsRef = useRef<MobilePortraitStrengths>(strengths);
  const reshapeRef = useRef<MobileReshapeStrengths>(reshape);
  const sceneAiRef = useRef<MobileSceneAiSettings>(sceneAi);
  const perFaceRef = useRef<PerFaceOverrideMap>(perFaceOverrides);
  const activePresetIdRef = useRef<string | null>(activePresetId);
  const activeV2SelectionRef = useRef<MobileV2PresetSelection | null>(activeV2Selection);
  const backendPresetRef = useRef<string>(backendPreset);
  const presetsRef = useRef<MobilePreset[]>(presets);
  const remotePresetsV2Ref = useRef<RemoteWorkstationPresetV2[]>(remotePresetsV2);
  const nextPhotoEffectRef = useRef<NextPhotoEffectMode>(nextPhotoEffect);
  const followLatestRef = useRef<boolean>(followLatestPhoto);
  const importFormatRef = useRef<ImportFormatMode>(importFormat);
  const homeRigRef = useRef<HomeRigConnection>(homeRig);
  const uploadModeRef = useRef<UploadBandwidthMode>(uploadMode);

  activeProjectRef.current = activeProject;
  recipeRef.current = recipe;
  strengthsRef.current = strengths;
  reshapeRef.current = reshape;
  sceneAiRef.current = sceneAi;
  perFaceRef.current = perFaceOverrides;
  activePresetIdRef.current = activePresetId;
  activeV2SelectionRef.current = activeV2Selection;
  backendPresetRef.current = backendPreset;
  presetsRef.current = presets;
  remotePresetsV2Ref.current = remotePresetsV2;
  nextPhotoEffectRef.current = nextPhotoEffect;
  followLatestRef.current = followLatestPhoto;
  importFormatRef.current = importFormat;
  homeRigRef.current = homeRig;
  uploadModeRef.current = uploadMode;

  const photo = useMemo(
    () => photos.find((item) => item.id === activePhotoId) ?? photos[0] ?? null,
    [photos, activePhotoId],
  );

  const activePresetLabel = useMemo(
    () => presets.find((p) => p.id === activePresetId)?.name ?? null,
    [presets, activePresetId, locale],
  );

  useEffect(() => {
    if (!statusMessage || typeof window === "undefined") return;
    const timer = window.setTimeout(() => {
      setStatusMessage(null);
    }, 2400);
    return () => window.clearTimeout(timer);
  }, [statusMessage]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onResize = () => setAdaptiveMaxEdge(computeAdaptivePreviewMaxEdge());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const resolveIncomingPhotoGrading = useCallback((proj: MobileProject | null) => {
    const mode = nextPhotoEffectRef.current;
    if (mode === "original") {
      return {
        recipe: createDefaultColorRecipe(),
        strengths: createDefaultPortraitStrengths(),
        reshape: createDefaultReshapeStrengths(),
        sceneAi: createDefaultSceneAiSettings(),
        presetId: null,
        backendPreset: "natural_family",
      };
    }
    if (mode === "project_preset" && proj?.autoPresetId) {
      const matched = presetsRef.current.find((p) => p.id === proj.autoPresetId);
      if (matched) {
        return {
          recipe: {
            ...createDefaultColorRecipe(),
            ...matched.color,
            hsl: { ...createEmptyHsl(), ...(matched.color.hsl ?? {}) },
          },
          strengths: {
            ...createDefaultPortraitStrengths(),
            ...(matched.portrait ?? {}),
          },
          reshape: createDefaultReshapeStrengths(),
          sceneAi: createDefaultSceneAiSettings(),
          presetId: matched.id,
          backendPreset: matched.backendPreset,
        };
      }
    }
    return {
      recipe: recipeRef.current,
      strengths: strengthsRef.current,
      reshape: reshapeRef.current,
      sceneAi: { ...sceneAiRef.current, repairs: [] },
      presetId: activePresetIdRef.current,
      backendPreset: backendPresetRef.current,
    };
  }, []);

  const persistPhotoRecord = useCallback(
    async (item: MobilePhotoSource, targetProjectId: string): Promise<boolean> => {
      let hasPersistedOriginal = Boolean(item.hasPersistedOriginal);
      if (item.localFile) {
        await mobileProjectStore.savePhotoOriginalBlob(
          item.id,
          targetProjectId,
          item.localFile,
          item.name,
        );
        hasPersistedOriginal = true;
      }
      const thumb = item.localPreviewUrl
        ? await buildCompactThumbDataUrl(item.localPreviewUrl)
        : null;
      const rec: MobileProjectPhotoRecord = {
        id: item.id,
        projectId: targetProjectId,
        name: item.name,
        origin: item.origin,
        isRaw: Boolean(item.isRaw),
        sizeBytes: item.sizeBytes,
        rawExif: item.rawExif ?? null,
        remotePath: item.remotePath ?? null,
        remoteSha256: item.remoteSha256 ?? null,
        uploadedFullRaw: item.uploadedFullRaw,
        editedAt: item.editedAt,
        persistedPreviewDataUrl: thumb,
        hasPersistedOriginal,
        recipe: item.recipe ?? recipeRef.current,
        strengths: item.strengths ?? strengthsRef.current,
        reshape: item.reshape ?? reshapeRef.current,
        sceneAi: item.sceneAi ?? sceneAiRef.current,
        perFaceOverrides: item.perFaceOverrides ?? perFaceRef.current,
        presetId: item.presetId !== undefined ? item.presetId : activePresetIdRef.current,
        backendPreset: item.backendPreset ?? backendPresetRef.current,
        v2Selection: item.v2Selection !== undefined ? item.v2Selection : activeV2SelectionRef.current,
        addedAt: new Date().toISOString(),
      };
      await mobileProjectStore.upsertProjectPhoto(rec);
      const refreshed = await mobileProjectStore.listProjects();
      setProjects(refreshed);
      const curr = refreshed.find((p) => p.id === targetProjectId) ?? null;
      if (curr) setActiveProject((current) => current?.id === curr.id ? curr : current);
      return hasPersistedOriginal;
    },
    [],
  );

  const ensureLocalOriginalFile = useCallback(
    async (target: MobilePhotoSource): Promise<File | null> => {
      if (target.localFile) return target.localFile;
      if (!target.hasPersistedOriginal) return null;
      const restored = await mobileProjectStore.loadPhotoOriginalFile(target.id);
      if (!restored) return null;
      let restoredPreviewUrl: string | null = null;
      try {
        if (target.isRaw) {
          const decoded = await loadLocalRawPreviewUrl(restored, restored.name);
          restoredPreviewUrl = decoded.previewUrl;
        } else {
          restoredPreviewUrl = URL.createObjectURL(restored);
        }
      } catch {
        restoredPreviewUrl = null;
      }
      setPhotos((prev) =>
        prev.map((entry) =>
          entry.id === target.id
            ? {
                ...entry,
                localFile: restored,
                hasPersistedOriginal: true,
                localPreviewUrl: restoredPreviewUrl ?? entry.localPreviewUrl,
              }
            : entry,
        ),
      );
      return restored;
    },
    [],
  );

  const ensureDesktopProjectSynced = useCallback(
    async (
      proj: MobileProject | null,
      connOverride?: HomeRigConnection,
    ): Promise<string | null> => {
      const conn = connOverride ?? homeRigRef.current;
      if (!conn.connected || !proj) return null;

      const inFlight = desktopProjectSyncInFlightRef.current.get(proj.id);
      if (inFlight) return inFlight;

      const task = (async (): Promise<string | null> => {
        try {
          const matchedPreset = proj.autoPresetId
            ? presetsRef.current.find((p) => p.id === proj.autoPresetId)
            : null;
          const res = await syncMobileProjectToHomeRig(conn, {
            mobileProjectId: proj.id,
            projectName: proj.name,
            autoPresetId: proj.autoPresetId,
            backendPreset: matchedPreset?.backendPreset ?? null,
          });
          const desktopId = res.project.project_id;
          if (desktopId && proj.desktopProjectId !== desktopId) {
            const updated = await mobileProjectStore.setProjectDesktopId(proj.id, desktopId);
            const all = await mobileProjectStore.listProjects();
            setProjects(all);
            if (updated && activeProjectRef.current?.id === proj.id) {
              setActiveProject(updated);
            }
          }
          return desktopId || proj.desktopProjectId || null;
        } catch {
          return proj.desktopProjectId ?? null;
        } finally {
          desktopProjectSyncInFlightRef.current.delete(proj.id);
        }
      })();

      desktopProjectSyncInFlightRef.current.set(proj.id, task);
      return task;
    },
    [],
  );

  const syncPhotoEditsToDesktopProject = useCallback(
    async (
      target: MobilePhotoSource,
      desktopProjectId: string,
      conn: HomeRigConnection,
    ): Promise<boolean> => {
      if (!conn.connected || !target.remotePath || target.origin === "home_folder") {
        return false;
      }
      const presetId = target.presetId ?? null;
      const matchedPreset = presetId
        ? presetsRef.current.find((p) => p.id === presetId) ?? null
        : null;
      try {
        const result = await ingestPhotoToHomeProject(conn, desktopProjectId, {
          stagedPath: target.remotePath,
          mobilePhotoId: target.id,
          filename: target.name,
          sourceSha256: target.remoteSha256 ?? null,
          updatedAt: target.editedAt,
          recipe: target.recipe ?? recipeRef.current,
          strengths: target.strengths ?? strengthsRef.current,
          reshape: target.reshape ?? reshapeRef.current,
          sceneAi: target.sceneAi ?? sceneAiRef.current,
          perFaceOverrides: target.perFaceOverrides ?? perFaceRef.current,
          presetId,
          presetName: matchedPreset?.name ?? null,
          v2Selection: target.v2Selection !== undefined ? target.v2Selection : activeV2SelectionRef.current,
          backendPreset: target.backendPreset ?? backendPresetRef.current,
        });
        if (result.preserved_desktop_edits && activeProjectRef.current?.id === target.projectId) {
          setStatusMessage(t("sync.keepNewer"));
        }
        return true;
      } catch {
        return false;
      }
    },
    [],
  );

  const archiveUpload = useCallback(async (
    target: MobilePhotoSource, projectId: string, upload: PhotoUpload,
    desktopProjectId: string | null, conn: HomeRigConnection,
  ) => {
    if (!await mobileProjectStore.savePhotoUpload(projectId, target.id, upload)) return false;
    // A background transfer may finish after the photographer switched projects.
    let current = photosRef.current.find((p) => p.id === target.id && p.projectId === projectId);
    if (!current) {
      await localWrites.flush(projectId);
      const stored = (await mobileProjectStore.loadProjectPhotos(projectId)).find((p) => p.id === target.id);
      if (!stored) return false;
      current = recordToPhotoSource(stored);
    }
    const snapshot = { ...current, ...upload };
    setPhotos((prev) => prev.map((item) =>
      item.id === target.id && item.projectId === projectId ? { ...item, ...upload } : item,
    ));
    let synced = false;
    await desktopWrites.writeNow(projectId, target.id, async () => {
      if (desktopProjectId) {
        synced = await syncPhotoEditsToDesktopProject(snapshot, desktopProjectId, conn);
      }
    });
    return synced;
  }, [desktopWrites, localWrites, syncPhotoEditsToDesktopProject]);

  const enqueueAutoSyncCapturedPhoto = useCallback(
    (capturedItem: MobilePhotoSource, targetProject: MobileProject) => {
      if (!homeRigRef.current.connected) return;
      autoUploadQueueRef.current = autoUploadQueueRef.current
        .then(async () => {
          const conn = homeRigRef.current;
          if (!conn.connected) return;
          const desktopProjectId = await ensureDesktopProjectSynced(targetProject, conn);
          if (!desktopProjectId) return;

          const latestItem =
            photosRef.current.find((entry) => entry.id === capturedItem.id) ?? capturedItem;
          const localFile = await ensureLocalOriginalFile(latestItem);
          if (!localFile) return;

          const useFullRaw = uploadModeRef.current === "original_raw" || !latestItem.isRaw;
          const uploadFile = useFullRaw
            ? localFile
            : (await buildSmartPreviewUploadFile({ ...latestItem, localFile })) ?? localFile;

          const uploaded = await uploadMobilePhotoToHomeRig(conn, uploadFile, fetch, {
            projectId: desktopProjectId,
          });

          await archiveUpload(latestItem, targetProject.id, {
            remotePath: uploaded.staged_path,
            remoteSha256: uploaded.sha256,
            uploadedFullRaw: useFullRaw,
          }, desktopProjectId, conn);
        })
        .catch(() => {
          // Keep local persisted capture untouched when background upload fails.
        });
    },
    [
      ensureDesktopProjectSynced,
      ensureLocalOriginalFile,
      archiveUpload,
    ],
  );

  const selectPhotoForEditing = useCallback(
    (item: MobilePhotoSource) => {
      setActivePhotoId(item.id);
      setLiveMonitorOpen(false);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      if (item.recipe) setRecipe(item.recipe);
      if (item.strengths) setStrengths(item.strengths);
      setReshape(item.reshape ?? createDefaultReshapeStrengths());
      setSceneAi(item.sceneAi ?? createDefaultSceneAiSettings());
      setPerFaceOverrides(item.perFaceOverrides ?? {});
      if (item.presetId !== undefined) setActivePresetId(item.presetId);
      if (item.backendPreset) setBackendPreset(item.backendPreset);
      setActiveV2Selection(item.v2Selection ?? null);
      if (item.remotePath && homeRig.connected) {
        setComputeSource("home_rig");
      } else {
        setComputeSource("offline_local");
      }
      if (!item.localFile && item.hasPersistedOriginal) {
        void ensureLocalOriginalFile(item).catch(() => {});
      }
    },
    [ensureLocalOriginalFile, homeRig.connected],
  );

  const appendAndSelectPhoto = useCallback(
    async (
      item: MobilePhotoSource,
      options?: { forceSelect?: boolean },
    ): Promise<boolean> => {
      const proj = activeProjectRef.current;
      if (!proj) return false;
      const grading = resolveIncomingPhotoGrading(proj);
      const enriched: MobilePhotoSource = {
        ...item,
        projectId: proj.id,
        editedAt: item.editedAt ?? new Date().toISOString(),
        recipe: item.recipe ?? grading.recipe,
        strengths: item.strengths ?? grading.strengths,
        reshape: item.reshape ?? grading.reshape,
        sceneAi: item.sceneAi ?? grading.sceneAi,
        perFaceOverrides: item.perFaceOverrides ?? {},
        presetId: item.presetId !== undefined ? item.presetId : grading.presetId,
        backendPreset: item.backendPreset ?? grading.backendPreset,
        v2Selection:
          item.v2Selection !== undefined
            ? item.v2Selection
            : nextPhotoEffectRef.current === "sync_previous"
              ? activeV2SelectionRef.current
              : null,
      };
      const persistedOriginal = await persistPhotoRecord(enriched, proj.id);
      if (activeProjectRef.current?.id !== proj.id) return true;
      const durableItem: MobilePhotoSource = {
        ...enriched,
        hasPersistedOriginal: persistedOriginal,
      };
      const shouldFocus = Boolean(
        options?.forceSelect || followLatestRef.current || photosRef.current.length === 0,
      );

      setPhotos((prev) => {
        const dropped = prev.length >= 60 ? prev.slice(0, prev.length - 59) : [];
        for (const old of dropped) {
          if (old.localPreviewUrl?.startsWith("blob:")) {
            try {
              URL.revokeObjectURL(old.localPreviewUrl);
            } catch {
              // Ignore revoke errors.
            }
          }
        }
        const combined = [...prev.slice(-59), durableItem];
        // Keep full multi-megabyte RAW File objects in RAM only for the latest 6 captures to avoid
        // Android WebView OOM; older items remain safely persisted in IndexedDB photo_blobs and
        // reload on demand via ensureLocalOriginalFile().
        const keepHeavyFrom = Math.max(0, combined.length - 6);
        return combined.map((entry, idx) =>
          idx < keepHeavyFrom &&
          entry.hasPersistedOriginal &&
          entry.localFile &&
          entry.localFile.size > 8 * 1024 * 1024
            ? { ...entry, localFile: null }
            : entry,
        );
      });

      if (shouldFocus) {
        setActivePhotoId(durableItem.id);
        setZoom(1);
        setPan({ x: 0, y: 0 });
        setRecipe(durableItem.recipe!);
        setStrengths(durableItem.strengths!);
        setReshape(durableItem.reshape!);
        setSceneAi(durableItem.sceneAi!);
        setPerFaceOverrides(durableItem.perFaceOverrides!);
        setActivePresetId(durableItem.presetId ?? null);
        setActiveV2Selection(durableItem.v2Selection ?? null);
        setBackendPreset(durableItem.backendPreset ?? "natural_family");
      }
      if (durableItem.origin === "camera_watch" && homeRigRef.current.connected) {
        enqueueAutoSyncCapturedPhoto(durableItem, proj);
      }
      return true;
    },
    [enqueueAutoSyncCapturedPhoto, persistPhotoRecord, resolveIncomingPhotoGrading],
  );

  useEffect(() => {
    let cancelled = false;
    mobileProjectStore
      .listProjects()
      .then((all) => {
        if (cancelled) return;
        initializeLanguage(all.length > 0);
        setProjects(all);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const flush = () => { void localWrites.flush(); };
    const onVisibility = () => { if (document.hidden) flush(); };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pagehide", flush);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pagehide", flush);
      flush();
    };
  }, [localWrites]);

  // Selection hydrates these controls too. Only a real edit owns a pending write.
  useEffect(() => {
    if (!photo || photo.id !== activePhotoId || !activeProject || photo.projectId !== activeProject.id) return;
    const edits = {
      recipe,
      strengths,
      reshape,
      sceneAi,
      perFaceOverrides,
      presetId: activePresetId,
      backendPreset,
      v2Selection: activeV2Selection,
    };
    if (!hasPhotoEdits(photo, edits)) return;
    const editedAt = new Date().toISOString();
    const projectId = activeProject.id;
    const photoId = photo.id;
    setPhotos((prev) => prev.map((item) =>
      item.projectId === projectId && item.id === photoId ? { ...item, ...edits, editedAt } : item,
    ));

    localWrites.schedule(projectId, photoId, async () => {
      const updated = await mobileProjectStore.savePhotoEdits(projectId, photoId, edits, editedAt);
      if (!updated) return;
      setProjects((current) => current
        .map((item) => item.id === projectId && item.updatedAt <= updated.updatedAt ? updated : item)
        .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)));
      setActiveProject((current) =>
        current?.id === projectId && current.updatedAt <= updated.updatedAt ? updated : current,
      );
    });
    if (homeRig.connected && photo.remotePath && photo.origin !== "home_folder") {
      const snapshot = { ...photo, ...edits, editedAt };
      desktopWrites.schedule(projectId, photoId, async () => {
        const conn = homeRigRef.current;
        if (!conn.connected || conn.baseUrl !== homeRig.baseUrl || conn.token !== homeRig.token) return;
        const id = await ensureDesktopProjectSynced(activeProject, conn);
        if (!id || !await syncPhotoEditsToDesktopProject(snapshot, id, conn)) throw new Error(t("sync.failed"));
      });
    } else {
      desktopWrites.cancel(projectId, photoId);
    }
  }, [
    activePhotoId,
    activeProject?.id,
    recipe,
    strengths,
    reshape,
    sceneAi,
    perFaceOverrides,
    activePresetId,
    activeV2Selection,
    backendPreset,
  ]);

  // Automatically create/link the paired desktop project whenever connected with an active project.
  useEffect(() => {
    if (!homeRig.connected || !activeProject) return;
    void ensureDesktopProjectSynced(activeProject, homeRig);
  }, [homeRig.connected, homeRig.baseUrl, activeProject?.id, ensureDesktopProjectSynced]);

  // Automatically fetch the workstation's full Preset v2 library (74+ built-ins + user imports).
  useEffect(() => {
    if (!homeRig.connected) {
      setRemotePresetsV2([]);
      return;
    }
    let cancelled = false;
    void fetchHomeRigPresetsV2(homeRig)
      .then((list) => {
        if (!cancelled) setRemotePresetsV2(list);
      })
      .catch(() => {
        // Older workstation lacking /api/remote/presets/v2 gracefully falls back to 20 offline presets.
      });
    return () => {
      cancelled = true;
    };
  }, [homeRig.connected, homeRig.baseUrl, homeRig.token]);

  // Silent reconnect to paired computer
  useEffect(() => {
    const saved = loadSavedHomeRigConfig();
    if (!saved) return;
    let cancelled = false;
    let routeUpgradeTimer: number | null = null;
    reconnectSavedHomeRig()
      .then((conn) => {
        if (cancelled || !conn) return;
        setHomeRig(conn);
        if (conn.transportMode === "p2p_hole_punch") {
          routeUpgradeTimer = window.setTimeout(() => {
            refreshHomeRigP2pStatus(conn)
              .then((updated) => {
                if (!cancelled) setHomeRig(updated);
              })
              .catch(() => {});
          }, 2500);
        }
      })
      .catch(() => {
        if (cancelled) return;
        setHomeRig({
          ...INITIAL_CONNECTION,
          baseUrl: saved.baseUrl,
          token: saved.token,
          transportMode: saved.transportMode,
          p2pEndpointId: saved.p2p?.endpointId ?? null,
          lastError: null,
        });
      });
    return () => {
      cancelled = true;
      if (routeUpgradeTimer !== null) {
        window.clearTimeout(routeUpgradeTimer);
      }
    };
  }, []);

  // Subscribe to home-rig tether WebSocket
  useEffect(() => {
    if (!activeTether || !homeRig.connected || typeof WebSocket === "undefined") {
      return;
    }
    const wsUrl = buildHomeTetherWsUrl(homeRig, activeTether.session_id);
    const ws = new WebSocket(wsUrl);
    tetherWsRef.current = ws;

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(String(event.data)) as {
          event_type?: string;
          session?: RemoteTetherSession;
          capture?: {
            capture_id: string;
            filename: string;
            imported_path: string;
            size_bytes: number;
            is_raw: boolean;
          };
        };
        if (msg.session) setActiveTether(msg.session);
        if (msg.event_type === "capture" && msg.capture && activeProjectRef.current) {
          const cap = msg.capture;
          const fmt = importFormatRef.current;
          if ((fmt === "jpeg_only" && cap.is_raw) || (fmt === "raw_only" && !cap.is_raw)) {
            return;
          }
          void appendAndSelectPhoto({
            id: `tether_${cap.capture_id}`,
            name: cap.filename,
            origin: "home_folder",
            localPreviewUrl: null,
            localFile: null,
            remotePath: cap.imported_path,
            remoteAfterUrl: null,
            remoteBeforeUrl: null,
            uploadedFullRaw: true,
            sizeBytes: cap.size_bytes,
            isRaw: cap.is_raw,
          }).catch(() => {});
          setLiveMonitorOpen(false);
          setComputeSource("home_rig");
          setStatusMessage(t("photo.imported", { name: cap.filename }));
        }
      } catch {
        // Ignore malformed payloads.
      }
    };

    return () => {
      ws.close();
      if (tetherWsRef.current === ws) tetherWsRef.current = null;
    };
  }, [activeTether?.session_id, homeRig.baseUrl, homeRig.token, homeRig.connected, appendAndSelectPhoto]);

  // Remote WebP preview sync (monotonic sequence + AbortController prevents stale response overwrites)
  useEffect(() => {
    if (
      activeView !== "workspace" ||
      liveMonitorOpen ||
      computeSource !== "home_rig" ||
      !homeRig.connected ||
      !photo?.remotePath
    ) {
      remotePreviewSeqRef.current += 1;
      remoteAbortRef.current?.abort();
      remoteAbortRef.current = null;
      setIsRenderingRemote(false);
      return;
    }
    if (remoteDebounceRef.current !== null) {
      window.clearTimeout(remoteDebounceRef.current);
    }
    const reqSeq = ++remotePreviewSeqRef.current;
    remoteAbortRef.current?.abort();
    const controller = new AbortController();
    remoteAbortRef.current = controller;
    let effectCancelled = false;
    const targetPhotoId = photo.id;
    const targetPath = photo.remotePath;

    remoteDebounceRef.current = window.setTimeout(() => {
      if (effectCancelled || remotePreviewSeqRef.current !== reqSeq) return;
      setIsRenderingRemote(true);
      requestHomeRigWebpPreview(homeRig, targetPath, recipe, strengths, {
        backendPreset,
        v2Selection: activeV2Selection,
        reshape,
        sceneAi,
        perFaceOverrides,
        maxEdge: adaptiveMaxEdge,
        webpQuality: 82,
        signal: controller.signal,
      })
        .then((res) => {
          if (effectCancelled || remotePreviewSeqRef.current !== reqSeq) return;
          setPhotos((prev) =>
            prev.map((item) =>
              item.id === targetPhotoId && item.remotePath === targetPath
                ? {
                    ...item,
                    remoteAfterUrl: res.after,
                    remoteBeforeUrl: res.before,
                    remoteFramedSize: res.framed_size,
                    faceRegions: res.face_regions ?? [],
                    remoteRoiUrl: null,
                    remoteRoiBox: null,
                  }
                : item,
            ),
          );
        })
        .catch((err) => {
          if (
            effectCancelled ||
            remotePreviewSeqRef.current !== reqSeq ||
            controller.signal.aborted ||
            (err instanceof Error && err.name === "AbortError")
          ) {
            return;
          }
          setStatusMessage(err instanceof Error ? err.message : t("sync.previewFailed"));
        })
        .finally(() => {
          if (!effectCancelled && remotePreviewSeqRef.current === reqSeq) {
            setIsRenderingRemote(false);
          }
        });
    }, 260);

    return () => {
      effectCancelled = true;
      remotePreviewSeqRef.current += 1;
      controller.abort();
      if (remoteAbortRef.current === controller) {
        remoteAbortRef.current = null;
      }
      if (remoteDebounceRef.current !== null) {
        window.clearTimeout(remoteDebounceRef.current);
        remoteDebounceRef.current = null;
      }
    };
  }, [
    activeView,
    liveMonitorOpen,
    computeSource,
    homeRig,
    photo?.id,
    photo?.remotePath,
    recipe,
    strengths,
    reshape,
    sceneAi,
    perFaceOverrides,
    backendPreset,
    activeV2Selection,
    adaptiveMaxEdge,
  ]);

  // Zoomed-in ROI patch fetch (monotonic sequence + AbortController prevents stale viewport overwrites)
  useEffect(() => {
    if (
      activeView !== "workspace" ||
      liveMonitorOpen ||
      computeSource !== "home_rig" ||
      !homeRig.connected ||
      !photo?.remotePath ||
      zoom < ROI_ZOOM_THRESHOLD
    ) {
      roiPreviewSeqRef.current += 1;
      roiAbortRef.current?.abort();
      roiAbortRef.current = null;
      setIsRenderingRoi(false);
      if (photo?.remoteRoiUrl) {
        setPhotos((prev) =>
          prev.map((item) =>
            item.id === photo.id ? { ...item, remoteRoiUrl: null, remoteRoiBox: null } : item,
          ),
        );
      }
      return;
    }

    const cropRect = computeNormalizedRoiCropRect({
      zoom,
      panX: pan.x,
      panY: pan.y,
      stageWidth: stageMetrics.stageW,
      stageHeight: stageMetrics.stageH,
      mediaWidth: stageMetrics.mediaW,
      mediaHeight: stageMetrics.mediaH,
    });
    if (!cropRect) return;

    if (roiDebounceRef.current !== null) {
      window.clearTimeout(roiDebounceRef.current);
    }
    const reqSeq = ++roiPreviewSeqRef.current;
    roiAbortRef.current?.abort();
    const controller = new AbortController();
    roiAbortRef.current = controller;
    let effectCancelled = false;
    const targetPhotoId = photo.id;
    const targetPath = photo.remotePath;

    roiDebounceRef.current = window.setTimeout(() => {
      if (effectCancelled || roiPreviewSeqRef.current !== reqSeq) return;
      setIsRenderingRoi(true);
      requestHomeRigWebpPreview(homeRig, targetPath, recipe, strengths, {
        backendPreset,
        v2Selection: activeV2Selection,
        reshape,
        sceneAi,
        perFaceOverrides,
        maxEdge: Math.min(1600, adaptiveMaxEdge),
        webpQuality: 88,
        cropRect,
        fullResolutionRoi: true,
        signal: controller.signal,
      })
        .then((res) => {
          if (effectCancelled || roiPreviewSeqRef.current !== reqSeq) return;
          if (res.full_resolution_roi && res.roi_box) {
            setPhotos((prev) =>
              prev.map((item) =>
                item.id === targetPhotoId && item.remotePath === targetPath
                  ? {
                      ...item,
                      remoteRoiUrl: res.after,
                      remoteRoiBox: res.roi_box ?? null,
                      remoteFramedSize: res.framed_size,
                    }
                  : item,
              ),
            );
          }
        })
        .catch(() => {})
        .finally(() => {
          if (!effectCancelled && roiPreviewSeqRef.current === reqSeq) {
            setIsRenderingRoi(false);
          }
        });
    }, 320);

    return () => {
      effectCancelled = true;
      roiPreviewSeqRef.current += 1;
      controller.abort();
      if (roiAbortRef.current === controller) {
        roiAbortRef.current = null;
      }
      if (roiDebounceRef.current !== null) {
        window.clearTimeout(roiDebounceRef.current);
        roiDebounceRef.current = null;
      }
    };
  }, [
    activeView,
    liveMonitorOpen,
    computeSource,
    homeRig,
    photo?.id,
    photo?.remotePath,
    zoom,
    pan.x,
    pan.y,
    stageMetrics,
    recipe,
    strengths,
    reshape,
    sceneAi,
    perFaceOverrides,
    backendPreset,
    activeV2Selection,
    adaptiveMaxEdge,
  ]);

  const ingestLocalFile = useCallback(
    async (
      file: File,
      origin: "phone_local" | "camera_watch",
      options?: { keepLiveMonitor?: boolean },
    ): Promise<boolean> => {
      if (!activeProjectRef.current) return false;
      const keepMonitor = Boolean(options?.keepLiveMonitor);
      const raw = isRawFilename(file.name);

      if (origin === "camera_watch") {
        const fmt = importFormatRef.current;
        if ((fmt === "jpeg_only" && raw) || (fmt === "raw_only" && !raw)) {
          return false;
        }
      }

      if (raw) {
        setStatusMessage(t("photo.reading", { name: file.name }));
        const decoded = await loadLocalRawPreviewUrl(file, file.name);
        const persisted = await appendAndSelectPhoto(
          {
            id: `${origin}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            name: file.name,
            origin,
            localPreviewUrl: decoded.previewUrl,
            localFile: file,
            remotePath: null,
            remoteAfterUrl: null,
            remoteBeforeUrl: null,
            uploadedFullRaw: false,
            sizeBytes: file.size,
            isRaw: true,
            rawExif: decoded.exif,
          },
          { forceSelect: origin === "phone_local" },
        );
        if (!persisted) return false;
        if (!keepMonitor) setLiveMonitorOpen(false);
        setComputeSource("offline_local");
        setStatusMessage(t("photo.imported", { name: file.name }));
        return true;
      }

      const objectUrl = URL.createObjectURL(file);
      const persisted = await appendAndSelectPhoto(
        {
          id: `${origin}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          name: file.name,
          origin,
          localPreviewUrl: objectUrl,
          localFile: file,
          remotePath: null,
          remoteAfterUrl: null,
          remoteBeforeUrl: null,
          uploadedFullRaw: true,
          sizeBytes: file.size,
          isRaw: false,
        },
        { forceSelect: origin === "phone_local" },
      );
      if (!persisted) return false;
      if (!keepMonitor) setLiveMonitorOpen(false);
      setComputeSource("offline_local");
      setStatusMessage(t("photo.imported", { name: file.name }));
      return true;
    },
    [appendAndSelectPhoto],
  );

  // Sync on-demand Live View streaming to native driver: pause 0xFFFFC002 when monitor is closed
  // so 100% USB bandwidth serves instant shoot-and-transfer and phone/camera stay cool.
  useEffect(() => {
    if (!isSonyAndroidUsbSupported()) return;
    const enableLive = activeView === "workspace" && liveMonitorOpen;
    setSonyLiveViewEnabled(enableLive);
    return () => {
      if (enableLive) setSonyLiveViewEnabled(false);
    };
  }, [activeView, liveMonitorOpen]);

  // Sync RAW/JPEG format filter down to native driver so skipped formats drain straight to /dev/null.
  useEffect(() => {
    if (!isSonyAndroidUsbSupported()) return;
    setSonyCaptureFormatFilter(importFormat);
  }, [importFormat]);

  // Keep screen awake during active OTG tethering, wireless FTP, or live monitor in workspace.
  useEffect(() => {
    if (!isSonyAndroidUsbSupported()) return;
    const keepOn =
      activeView === "workspace" &&
      (liveMonitorOpen || sonyUsbStatus.pcRemoteActive || wirelessFtpStatus.running);
    setAndroidKeepScreenOn(keepOn);
    return () => {
      if (keepOn) setAndroidKeepScreenOn(false);
    };
  }, [activeView, liveMonitorOpen, sonyUsbStatus.pcRemoteActive, wirelessFtpStatus.running]);

  // USB OTG camera connect & automatic capture ingestion (strictly scoped to activeProject)
  const handleConnectSonyUsb = useCallback(
    (options?: { forceReconnect?: boolean; openMonitor?: boolean }) => {
      const info = getAndroidBridgeInfo();
      if (info?.localHttpPort) setSonyLocalHttpPort(info.localHttpPort);
      const current = getSonyUsbStatus();
      const shouldForce =
        options?.forceReconnect ??
        (current.state === "error" ||
          current.state === "need_pc_remote_menu" ||
          current.state === "permission_denied");
      const next = connectSonyUsbCamera(shouldForce);
      setSonyUsbStatus(next);
      if (next.pcRemoteActive) {
        if (options?.openMonitor && next.supportsLiveView) {
          setLiveMonitorOpen(true);
        }
        setStatusMessage(t("camera.connected"));
      } else if (next.lastError) {
        setStatusMessage(next.lastError);
      } else if (next.hintMessage) {
        setStatusMessage(next.hintMessage);
      } else if (options?.openMonitor) {
        setLiveMonitorOpen(true);
      }
    },
    [],
  );

  const handleTriggerShutter = useCallback(() => {
    if (sonyUsbStatus.pcRemoteActive) {
      const res = triggerSonyRemoteShutter();
      if (res.ok) {
        setStatusMessage(t("camera.capturing"));
      } else if (res.error) {
        setStatusMessage(res.error);
      }
      return;
    }
    if (liveMonitorOpen) {
      setCaptureSignal((v) => v + 1);
    }
  }, [sonyUsbStatus.pcRemoteActive, liveMonitorOpen]);

  const handleToggleWirelessFtp = useCallback(() => {
    if (!isWirelessFtpSupported()) {
      setStatusMessage(t("ftp.useAndroid"));
      return;
    }
    if (wirelessFtpStatus.running) {
      const stopped = stopWirelessFtpReceiver();
      setWirelessFtpStatus(stopped);
      setStatusMessage(t("ftp.off"));
      return;
    }
    const started = startWirelessFtpReceiver();
    setWirelessFtpStatus(started);
    if (started.running) {
      const ip = started.hostIps[0];
      setStatusMessage(
        ip
          ? t("ftp.started", { ip, port: started.port })
          : t("ftp.waitNetwork", { port: started.port }),
      );
    } else if (started.lastError) {
      setStatusMessage(started.lastError);
    }
  }, [wirelessFtpStatus.running]);

  const handleCopyWirelessFtpConfig = useCallback(async () => {
    const ip = wirelessFtpStatus.hostIps[0] || t("ftp.ipHint");
    const summary = t("ftp.settings", { host: ip, port: wirelessFtpStatus.port, user: wirelessFtpStatus.username, password: wirelessFtpStatus.password });
    try {
      await navigator.clipboard?.writeText(summary);
      setStatusMessage(t("ftp.copied"));
    } catch {
      setStatusMessage(`FTP ${ip}:${wirelessFtpStatus.port} (${wirelessFtpStatus.username}/${wirelessFtpStatus.password})`);
    }
  }, [wirelessFtpStatus]);

  const handleCopyCameraDiagnostics = useCallback(async () => {
    const raw = getCameraDiagnosticsJson();
    if (!raw) {
      setStatusMessage(t("camera.noDiagnostics"));
      return;
    }
    try {
      await navigator.clipboard?.writeText(raw);
      setStatusMessage(t("camera.copied"));
    } catch {
      setStatusMessage(t("camera.clipboardDenied"));
    }
  }, []);

  useEffect(() => {
    if (!isSonyAndroidUsbSupported()) return;
    let cancelled = false;

    try {
      const initialSt = getSonyUsbStatus();
      if (initialSt.state === "idle" || initialSt.state === "no_device") {
        connectSonyUsbCamera(false);
      }
    } catch {
      // Ignore transient probe error.
    }

    const refreshBridgeAndPoll = async () => {
      if (cancelled) return;
      const info = getAndroidBridgeInfo();
      const port = info?.localHttpPort ?? 0;
      if (port > 0) setSonyLocalHttpPort(port);

      const st = getSonyUsbStatus();
      if (cancelled) return;
      setSonyUsbStatus(st);
      if (isWirelessFtpSupported()) {
        setWirelessFtpStatus(getWirelessFtpStatus());
      }

      if (
        port > 0 &&
        st.pendingCaptures.length > 0 &&
        activeProjectRef.current &&
        !sonyDrainInFlightRef.current
      ) {
        sonyDrainInFlightRef.current = true;
        try {
          const drained = await drainPendingSonyCapturesInOrder({
            port,
            pendingCaptures: st.pendingCaptures,
            importFormat: importFormatRef.current,
            retryCounts: sonyRetryCountsRef.current,
            isCancelled: () => cancelled || !activeProjectRef.current,
            onIngestFile: (file) =>
              ingestLocalFile(file, "camera_watch", { keepLiveMonitor: true }),
            onError: (msg) => {
              if (!cancelled) setStatusMessage(msg);
            },
          });
          if (!cancelled && drained.importedCount > 0) {
            setSonyImportedCount((c) => c + drained.importedCount);
          }
        } finally {
          sonyDrainInFlightRef.current = false;
        }
      }
    };

    void refreshBridgeAndPoll();
    const timer = window.setInterval(() => {
      void refreshBridgeAndPoll();
    }, 450);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [ingestLocalFile]);

  const runUpdateCheck = useCallback(
    async (interactive: boolean) => {
      if (checkingUpdate) return;
      setCheckingUpdate(true);
      try {
        const res = await checkMobileAppUpdate(appVersion);
        setUpdateResult(res);
        markMobileStartupUpdateChecked();
        if (res.updateAvailable && res.latestVersion) {
          if (interactive || res.latestVersion !== dismissedUpdateVer) {
            setUpdateModalOpen(true);
          }
        } else if (interactive) {
          setStatusMessage(res.error ? res.error : t("update.latest"));
        }
      } finally {
        setCheckingUpdate(false);
      }
    },
    [appVersion, checkingUpdate, dismissedUpdateVer],
  );

  useEffect(() => {
    if (!shouldRunMobileStartupUpdateCheck()) return;
    const timer = window.setTimeout(() => {
      void runUpdateCheck(false);
    }, 2500);
    return () => window.clearTimeout(timer);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const handleDismissUpdateVersion = (ver: string) => {
    dismissMobileUpdateVersion(ver);
    setDismissedUpdateVer(ver);
  };

  const handleLocalFilePicked = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(e.target.files ?? []);
    e.target.value = "";
    if (picked.length === 0) return;
    for (const file of picked) {
      try {
        await ingestLocalFile(file, "phone_local");
      } catch (err) {
        setStatusMessage(err instanceof Error ? err.message : t("photo.readFailed"));
      }
    }
  };

  const applyPreset = useCallback((preset: MobilePreset) => {
    setActivePresetId(preset.id);
    setActiveV2Selection(null);
    setBackendPreset(preset.backendPreset);
    setRecipe({
      ...createDefaultColorRecipe(),
      ...preset.color,
      hsl: {
        ...createEmptyHsl(),
        ...(preset.color.hsl ?? {}),
      },
    });
    if (preset.portrait) {
      setStrengths({
        ...createDefaultPortraitStrengths(),
        ...preset.portrait,
      });
    }
    const proj = activeProjectRef.current;
    if (proj) {
      mobileProjectStore
        .updateProjectMeta(proj.id, { autoPresetId: preset.id })
        .then((updated) => {
          setActiveProject(updated);
          return mobileProjectStore.listProjects();
        })
        .then(setProjects)
        .catch(() => {});
    }
    setStatusMessage(t("preset.active", { name: preset.name }));
  }, []);

  const handleClearPreset = useCallback(() => {
    setActivePresetId(null);
    setActiveV2Selection(null);
    setBackendPreset("natural_family");
    setRecipe(createDefaultColorRecipe());
    setStrengths(createDefaultPortraitStrengths());
    const proj = activeProjectRef.current;
    if (proj) {
      mobileProjectStore
        .updateProjectMeta(proj.id, { autoPresetId: null })
        .then((updated) => {
          setActiveProject(updated);
          return mobileProjectStore.listProjects();
        })
        .then(setProjects)
        .catch(() => {});
    }
    setStatusMessage(t("photo.original"));
  }, []);

  const handleCreateProject = async (
    name: string,
    autoPresetId: string | null,
    initialTab: ControlTab = "tether",
  ) => {
    const created = await mobileProjectStore.createProject(name, autoPresetId);
    const all = await mobileProjectStore.listProjects();
    setProjects(all);
    setActiveProject(created);
    setPhotos([]);
    setActivePhotoId(null);
    setLiveMonitorOpen(false);
    setDrawerCollapsed(false);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setActiveTab(initialTab);
    if (autoPresetId) {
      const preset = presets.find((p) => p.id === autoPresetId);
      if (preset) {
        setActivePresetId(preset.id);
        setBackendPreset(preset.backendPreset);
        setRecipe({
          ...createDefaultColorRecipe(),
          ...preset.color,
          hsl: { ...createEmptyHsl(), ...(preset.color.hsl ?? {}) },
        });
        setStrengths({
          ...createDefaultPortraitStrengths(),
          ...(preset.portrait ?? {}),
        });
      }
    } else {
      setRecipe(createDefaultColorRecipe());
      setStrengths(createDefaultPortraitStrengths());
      setReshape(createDefaultReshapeStrengths());
      setSceneAi(createDefaultSceneAiSettings());
      setPerFaceOverrides({});
      setActivePresetId(null);
      setBackendPreset("natural_family");
    }
    setActiveView("workspace");
    if (homeRigRef.current.connected) {
      void ensureDesktopProjectSynced(created).then((desktopId) => {
        if (desktopId) {
          setStatusMessage(t("sync.projectCreated", { name: created.name }));
        }
      });
    }
  };

  const handleSelectProject = async (
    projectId: string,
    initialTab: ControlTab = "tether",
  ) => {
    await localWrites.flush(projectId);
    const all = await mobileProjectStore.listProjects();
    const target = all.find((p) => p.id === projectId);
    if (!target) return;
    mobileProjectStore.saveActiveProjectId(target.id);
    setProjects(all);
    setActiveProject(target);
    setLiveMonitorOpen(false);
    setDrawerCollapsed(false);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    const loaded = (await mobileProjectStore.loadProjectPhotos(target.id)).map(recordToPhotoSource);
    setPhotos(loaded);
    if (loaded.length > 0) {
      selectPhotoForEditing(loaded[loaded.length - 1]);
    } else {
      setActivePhotoId(null);
      if (target.autoPresetId) {
        const matched = presets.find((p) => p.id === target.autoPresetId);
        if (matched) {
          setActivePresetId(matched.id);
          setBackendPreset(matched.backendPreset);
          setRecipe({
            ...createDefaultColorRecipe(),
            ...matched.color,
            hsl: { ...createEmptyHsl(), ...(matched.color.hsl ?? {}) },
          });
        }
      } else {
        setActivePresetId(null);
        setRecipe(createDefaultColorRecipe());
      }
    }
    setActiveTab(initialTab);
    setActiveView("workspace");
    if (homeRigRef.current.connected) {
      void ensureDesktopProjectSynced(target);
    }
  };

  const handleDeleteProject = async (projectId: string) => {
    localWrites.cancel(projectId);
    desktopWrites.cancel(projectId);
    await mobileProjectStore.deleteProject(projectId);
    const all = await mobileProjectStore.listProjects();
    setProjects(all);
    if (activeProject?.id === projectId) {
      setActiveProject(null);
      setPhotos([]);
      setActivePhotoId(null);
      setActiveView("projects");
    }
  };

  const handleSyncRecipeToAll = async () => {
    if (!activeProject || photos.length === 0) return;
    await localWrites.flush(activeProject.id);
    const editedAt = new Date().toISOString();
    await mobileProjectStore.syncRecipeToAllProjectPhotos(
      activeProject.id,
      recipe,
      strengths,
      activePresetId,
      backendPreset,
      { reshape, sceneAi, editedAt },
    );
    setPhotos((prev) =>
      prev.map((item) => item.projectId !== activeProject.id ? item : ({
        ...item,
        editedAt,
        recipe,
        strengths,
        reshape,
        sceneAi: { ...sceneAi, repairs: item.sceneAi?.repairs ?? [] },
        presetId: activePresetId,
        backendPreset,
      })),
    );
    if (homeRig.connected) {
      const desktopProjectId = await ensureDesktopProjectSynced(activeProject, homeRig);
      if (desktopProjectId) {
        const uploadedTargets = photos.filter(
          (item) => item.remotePath && item.origin !== "home_folder",
        );
        for (const item of uploadedTargets) {
          void desktopWrites.writeNow(activeProject.id, item.id, async () => {
            const synced = await syncPhotoEditsToDesktopProject({
              ...item,
              editedAt,
              recipe,
              strengths,
              reshape,
              sceneAi: { ...sceneAi, repairs: item.sceneAi?.repairs ?? [] },
              presetId: activePresetId,
              backendPreset,
            }, desktopProjectId, homeRig);
            if (!synced) throw new Error(t("sync.failed"));
          });
        }
      }
    }
    setStatusMessage(t("sync.allDone"));
  };

  const handleXmpPicked = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parseLightroomXmp(text, file.name);
      const customPreset: MobilePreset = {
        id: `xmp_${Date.now()}`,
        name: parsed.name,
        badge: "XMP",
        description: parsed.mappedFields.join(" / "),
        accent: "#8ab89e",
        backendPreset: "natural_family",
        color: parsed.color,
      };
      setPresets((prev) => [customPreset, ...prev]);
      applyPreset(customPreset);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : t("photo.importFailed"));
    } finally {
      e.target.value = "";
    }
  };

  const handleMonitorCapture = (dataUrl: string, name: string) => {
    void appendAndSelectPhoto(
      {
        id: `live_${Date.now()}`,
        name,
        origin: "live_capture",
        localPreviewUrl: dataUrl,
        localFile: null,
        remotePath: null,
        remoteAfterUrl: null,
        remoteBeforeUrl: null,
      },
      { forceSelect: followLatestRef.current },
    ).catch(() => {});
    setComputeSource("offline_local");
    setStatusMessage(t("photo.saved", { name }));
  };

  // Poll embedded Tailscale / P2P route telemetry every 3s while active or awaiting login,
  // and listen for Android Wi-Fi <-> 5G network transitions for seamless self-healing.
  useEffect(() => {
    if (typeof window === "undefined") return;
    let cancelled = false;
    let handoffTimer: number | null = null;

    const onNetworkChanged = () => {
      void notifyEmbeddedTsnetNetworkChange().catch(() => {});
      if (handoffTimer !== null) window.clearTimeout(handoffTimer);
      handoffTimer = window.setTimeout(() => {
        const saved = loadSavedHomeRigConfig();
        if (!saved || cancelled) return;
        void reconnectSavedHomeRig()
          .then((conn) => {
            if (!cancelled && conn) {
              setHomeRig(conn);
              if (conn.connected) {
                setStatusMessage(t("rig.recovered", { route: formatHomeRigRouteBadge(conn) }));
              }
            }
          })
          .catch(() => {});
      }, 900);
    };

    window.addEventListener("portraitcraft:network-changed", onNetworkChanged);
    window.addEventListener("online", onNetworkChanged);
    return () => {
      cancelled = true;
      if (handoffTimer !== null) window.clearTimeout(handoffTimer);
      window.removeEventListener("portraitcraft:network-changed", onNetworkChanged);
      window.removeEventListener("online", onNetworkChanged);
    };
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const shouldPoll =
      (homeRig.transportMode === "embedded_tsnet" && (homeRig.connected || homeRig.tsnetNeedsLogin)) ||
      (homeRig.transportMode === "p2p_hole_punch" && homeRig.connected);
    if (!shouldPoll) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void refreshHomeRigP2pStatus(homeRig)
        .then((updated) => {
          if (!cancelled) setHomeRig(updated);
        })
        .catch(() => {});
    }, 3000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [homeRig]);

  const scheduleP2pRouteUpgradeCheck = (conn: HomeRigConnection) => {
    if (
      (conn.transportMode !== "p2p_hole_punch" && conn.transportMode !== "embedded_tsnet") ||
      typeof window === "undefined"
    ) {
      return;
    }
    window.setTimeout(() => {
      refreshHomeRigP2pStatus(conn)
        .then((updated) => {
          setHomeRig((prev) =>
            prev.transportMode === updated.transportMode ? updated : prev,
          );
        })
        .catch(() => {});
    }, 2500);
  };

  const handleConnectPairingCode = async (
    code: string,
    customRelayUrl?: string,
    extra?: { customControlUrl?: string; tsnetAuthKey?: string },
  ) => {
    const conn = await connectWithPairingCode(code, fetch, {
      customRelayUrl,
      customControlUrl: extra?.customControlUrl,
      tsnetAuthKey: extra?.tsnetAuthKey,
    });
    if (conn.transportMode === "direct_http") {
      saveHomeRigConfig(conn.baseUrl, conn.token);
    }
    setHomeRig(conn);
    scheduleP2pRouteUpgradeCheck(conn);
    setStatusMessage(
      conn.tsnetNeedsLogin
        ? t("rig.firstLogin")
        : t("rig.connectedVia", { route: formatHomeRigRouteBadge(conn) }),
    );
  };

  const handleSwitchTransportChannel = async (channel: PreferredTransportChannel) => {
    const ticket = homeRig.unifiedTicket ?? loadSavedHomeRigConfig()?.unifiedTicket;
    if (!ticket) {
      throw new Error(t("rig.rescan"));
    }
    const conn = await connectWithUnifiedTicket(ticket, fetch, {
      preferredChannel: channel,
      customControlUrl: homeRig.tsnetControlUrl ?? undefined,
    });
    setHomeRig(conn);
    scheduleP2pRouteUpgradeCheck(conn);
    setStatusMessage(
      conn.tsnetNeedsLogin
        ? t("rig.login")
        : t("rig.switched", { route: formatHomeRigRouteBadge(conn) }),
    );
  };

  const handleConnectManualP2p = async (params: {
    endpointId: string;
    token: string;
    customRelayUrl?: string;
  }) => {
    const conn = await connectWithManualP2p(params);
    setHomeRig(conn);
    scheduleP2pRouteUpgradeCheck(conn);
    setStatusMessage(t("rig.connected"));
  };

  const handleConnectManual = async (url: string, token: string) => {
    const probed = await probeHomeRig(url, token);
    saveHomeRigConfig(probed.baseUrl, token.trim());
    setHomeRig({
      baseUrl: probed.baseUrl,
      token: token.trim(),
      connected: true,
      latencyMs: probed.latencyMs,
      nodeInfo: probed.nodeInfo,
      lastError: null,
      transportMode: "direct_http",
    });
    setStatusMessage(t("rig.connected"));
  };

  const handleRefreshP2pStatus = async () => {
    const updated = await refreshHomeRigP2pStatus(
      homeRig,
      undefined,
      undefined,
      undefined,
      { verifyReachability: true },
    );
    setHomeRig(updated);
    if (!updated.connected) {
      if (updated.tsnetNeedsLogin) {
        const msg = t("rig.loginPending");
        setStatusMessage(msg);
        throw new Error(msg);
      }
      setComputeSource("offline_local");
      const reason = updated.lastError || t("rig.checkOnline");
      setStatusMessage(t("rig.connectionError", { reason }));
      throw new Error(reason);
    }
    setStatusMessage(t("rig.refreshed", { route: formatHomeRigRouteBadge(updated) }));
  };

  const handleDisconnect = () => {
    clearSavedHomeRigConfig();
    tetherWsRef.current?.close();
    void closeP2pTunnel().catch(() => {});
    void stopEmbeddedTsnetClient().catch(() => {});
    setActiveTether(null);
    setHomeRig(INITIAL_CONNECTION);
    setComputeSource("offline_local");
    setStatusMessage(t("rig.disconnected"));
  };

  const handleUploadCurrentPhoto = async (
    forceOriginalRaw = false,
    onProgress?: (progress: MobileUploadProgress) => void,
  ) => {
    if (!homeRig.connected || !photo) {
      throw new Error(t("rig.selectLocal"));
    }
    const localFile = await ensureLocalOriginalFile(photo);
    if (!localFile) {
      throw new Error(t("rig.thumbnailOnly"));
    }
    const hydratedPhoto: MobilePhotoSource = { ...photo, localFile };
    // Always respect user's manual upload mode (never silently downgrade on DERP/5G).
    const useFullRaw = forceOriginalRaw || uploadMode === "original_raw" || !photo.isRaw;
    const uploadFile = useFullRaw
      ? localFile
      : (await buildSmartPreviewUploadFile(hydratedPhoto)) ?? localFile;

    if (!activeProject || photo.projectId !== activeProject.id) throw new Error(t("project.changed"));
    const desktopProjectId = await ensureDesktopProjectSynced(activeProject, homeRig);

    const uploaded = await uploadMobilePhotoToHomeRig(homeRig, uploadFile, fetch, {
      projectId: desktopProjectId,
      onProgress: (p) => {
        onProgress?.(p);
        setStatusMessage(t("upload.progress", { percent: p.percent, chunk: p.chunkIndex, total: p.totalChunks }));
      },
    });
    const syncedToDesktopProject = await archiveUpload(hydratedPhoto, activeProject.id, {
      remotePath: uploaded.staged_path,
      remoteSha256: uploaded.sha256,
      uploadedFullRaw: useFullRaw,
    }, desktopProjectId, homeRig);
    if (activeProjectRef.current?.id !== activeProject.id || activePhotoIdRef.current !== photo.id) return;
    setLiveMonitorOpen(false);
    setComputeSource("home_rig");
    setStatusMessage(syncedToDesktopProject ? t("rig.sentArchived") : t("rig.sent"));
  };

  const handleSendCurrentPhotoToHost = useCallback(async () => {
    if (isSendingToHost || !homeRigRef.current.connected || !photo) return;
    setIsSendingToHost(true);
    try {
      await handleUploadCurrentPhoto(false);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : t("rig.sendFailed"));
    } finally {
      setIsSendingToHost(false);
    }
  }, [isSendingToHost, photo, activeProject, homeRig, uploadMode]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleApplyRemoteV2Preset = useCallback(
    (item: RemoteWorkstationPresetV2) => {
      const prev = activeV2SelectionRef.current ?? {};
      let nextSelection: MobileV2PresetSelection;
      if (item.kind === "combo") {
        nextSelection = {
          comboId: item.id,
          portraitId: item.combo_refs?.portrait_id ?? null,
          sceneId: item.combo_refs?.scene_id ?? null,
        };
      } else if (item.kind === "portrait") {
        nextSelection = {
          comboId: null,
          portraitId: item.id,
          sceneId: prev.sceneId ?? null,
        };
      } else {
        nextSelection = {
          comboId: null,
          portraitId: prev.portraitId ?? null,
          sceneId: item.id,
        };
      }
      activeV2SelectionRef.current = nextSelection;
      setActiveV2Selection(nextSelection);
      setActivePresetId(null);
      if (item.preview_color && Object.keys(item.preview_color).length > 0) {
        setRecipe({
          ...createDefaultColorRecipe(),
          ...item.preview_color,
        });
      }

      if (photo?.remotePath && homeRigRef.current.connected) {
        setComputeSource("home_rig");
        setStatusMessage(t("rig.retouch", { name: item.name }));
      } else if (photo && homeRigRef.current.connected && !isSendingToHost) {
        setStatusMessage(t("rig.applying", { name: item.name }));
        void handleSendCurrentPhotoToHost();
      } else {
        setStatusMessage(t("rig.preset", { name: item.name }));
      }
    },
    [handleSendCurrentPhotoToHost, isSendingToHost, photo],
  );

  const handleBrowseHomeFolder = async (folder: string): Promise<RemoteFolderImage[]> => {
    const res = await inspectHomeFolder(homeRig, folder, false);
    return res.images;
  };

  const handleSelectRemoteImage = async (img: RemoteFolderImage) => {
    await appendAndSelectPhoto(
      {
        id: `remote_${Date.now()}`,
        name: img.filename,
        origin: "home_folder",
        localPreviewUrl: null,
        localFile: null,
        remotePath: img.path,
        remoteAfterUrl: null,
        remoteBeforeUrl: null,
        uploadedFullRaw: true,
        sizeBytes: img.size_bytes,
        isRaw: img.is_raw,
      },
      { forceSelect: true },
    );
    setLiveMonitorOpen(false);
    setComputeSource("home_rig");
    setStatusMessage(t("photo.loaded", { name: img.filename }));
  };

  const handleStartRemoteTether = async (watchDir: string) => {
    const session = await startHomeTetherSession(homeRig, watchDir, false);
    setActiveTether(session);
    setComputeSource("home_rig");
  };

  const handleStopRemoteTether = async () => {
    if (!activeTether) return;
    await stopHomeTetherSession(homeRig, activeTether.session_id);
    tetherWsRef.current?.close();
    setActiveTether(null);
  };

  const exportOnePhoto = async (target: MobilePhotoSource) => {
    const r = target.recipe ?? recipe;
    const s = target.strengths ?? strengths;
    const rs = target.reshape ?? reshape;
    const ai = target.sceneAi ?? sceneAi;
    const pf = target.perFaceOverrides ?? perFaceOverrides;
    const bp = target.backendPreset ?? backendPreset;

    const restoredLocalFile = await ensureLocalOriginalFile(target);

    if (homeRig.connected && (target.remotePath || restoredLocalFile)) {
      let exportInputPath = target.remotePath;
      if (restoredLocalFile && (!exportInputPath || (target.isRaw && !target.uploadedFullRaw))) {
        if (!activeProject || activeProject.id !== target.projectId) throw new Error(t("project.changed"));
        const desktopProjectId = await ensureDesktopProjectSynced(activeProject, homeRig);
        const up = await uploadMobilePhotoToHomeRig(homeRig, restoredLocalFile, fetch, {
          projectId: desktopProjectId,
        });
        exportInputPath = up.staged_path;
        await archiveUpload(target, activeProject.id, {
          remotePath: up.staged_path, remoteSha256: up.sha256, uploadedFullRaw: true,
        }, desktopProjectId, homeRig);
      }
      if (exportInputPath) {
        const exported = await downloadHomeRigFullExport(homeRig, exportInputPath, r, s, {
          backendPreset: bp,
          v2Selection: target.v2Selection !== undefined ? target.v2Selection : activeV2SelectionRef.current,
          reshape: rs,
          sceneAi: ai,
          perFaceOverrides: pf,
          exportFormat: "jpg",
          exportQuality: 95,
        });
        triggerBrowserDownload(exported.blob, exported.filename);
        return exported.filename;
      }
    }

    let exportImageUrl: string | null = null;
    let revokeExportUrl = false;
    if (restoredLocalFile) {
      if (target.isRaw) {
        const decoded = await loadLocalRawPreviewUrl(restoredLocalFile, restoredLocalFile.name);
        exportImageUrl = decoded.previewUrl;
        revokeExportUrl = decoded.previewUrl.startsWith("blob:");
      } else {
        exportImageUrl = URL.createObjectURL(restoredLocalFile);
        revokeExportUrl = true;
      }
    } else if (target.origin === "live_capture" && target.localPreviewUrl) {
      exportImageUrl = target.localPreviewUrl;
    } else {
      throw new Error(
        t("photo.preventLowRes"),
      );
    }

    if (exportImageUrl) {
      try {
        const img = new Image();
        img.crossOrigin = "anonymous";
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error(t("photo.decodeFailed")));
          img.src = exportImageUrl!;
        });
        const blob = await exportOfflineCanvasBlob(img, r, {
          maxEdge: 2400,
          mimeType: "image/jpeg",
          quality: 0.93,
        });
        const stem = target.name.replace(/\.[^.]+$/, "") || "photo";
        const outName = `${stem}.jpg`;
        triggerBrowserDownload(blob, outName);
        return outName;
      } finally {
        if (revokeExportUrl && exportImageUrl.startsWith("blob:")) {
          URL.revokeObjectURL(exportImageUrl);
        }
      }
    }
    return null;
  };

  const handleExport = async () => {
    if (!photo || isExporting) return;
    setIsExporting(true);
    try {
      const name = await exportOnePhoto(photo);
      if (name) setStatusMessage(t("photo.exported"));
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : t("photo.exportFailed"));
    } finally {
      setIsExporting(false);
    }
  };

  const handleToggleAssist = (key: keyof MonitorAssistSettings) => {
    setMonitorAssist((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleTabChange = (nextTab: ControlTab) => {
    setActiveTab(nextTab);
  };

  const handleCycleNextPhotoEffect = () => {
    setNextPhotoEffect((prev) =>
      prev === "sync_previous"
        ? "project_preset"
        : prev === "project_preset"
          ? "original"
          : "sync_previous",
    );
  };

  const handleCycleImportFormat = () => {
    setImportFormat((prev) =>
      prev === "raw_and_jpeg" ? "jpeg_only" : prev === "jpeg_only" ? "raw_only" : "raw_and_jpeg",
    );
  };

  const handleBackFromWorkspaceBar = () => {
    if (!drawerCollapsed) {
      setDrawerCollapsed(true);
    } else {
      setLiveMonitorOpen(false);
      setActiveView("projects");
    }
  };

  return (
    <div className="pc-mobile-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept={MOBILE_FILE_ACCEPT}
        multiple
        className="pc-hidden-input"
        onChange={handleLocalFilePicked}
      />
      <input
        ref={xmpInputRef}
        type="file"
        accept=".xmp,application/xml,text/xml"
        className="pc-hidden-input"
        onChange={handleXmpPicked}
      />

      {activeView === "projects" || !activeProject ? (
        <MobileProjectsHome
          projects={projects}
          presets={presets}
          homeRigConnected={homeRig.connected}
          onOpenHomeRigSheet={() => setConnectSheetOpen(true)}
          onCreateProject={handleCreateProject}
          onSelectProject={handleSelectProject}
          onDeleteProject={handleDeleteProject}
          appVersion={appVersion}
          updateResult={updateResult}
          checkingUpdate={checkingUpdate}
          onCheckUpdateNow={() => void runUpdateCheck(true)}
          onOpenUpdateModal={() => setUpdateModalOpen(true)}
        />
      ) : (
        <div className="pc-workspace-shell">
          {/* Reference Image 1 Pure-Black Minimal Top Row: ① < | ② + | ③ ⋯ | ④ Yellow Export */}
          <header className="pc-ws-toprow">
            <button
              type="button"
              className="pc-ws-back"
              onClick={() => {
                setLiveMonitorOpen(false);
                setActiveView("projects");
              }}
              aria-label={t("project.back")}
            >
              <ChevronLeft size={21} />
              <span className="pc-ws-proj-name">{activeProject.name}</span>
            </button>

            <div className="pc-ws-top-right">
              <button
                type="button"
                className="pc-ws-icon-btn"
                onClick={() => fileInputRef.current?.click()}
                aria-label={t("photo.import")}
                title={t("photo.import")}
              >
                <ImagePlus size={18} />
              </button>
              {homeRig.connected && (
                <button
                  type="button"
                  className="pc-ws-route-pill"
                  onClick={() => setConnectSheetOpen(true)}
                  title={t("rig.routes")}
                >
                  {formatHomeRigRouteBadge(homeRig)}
                </button>
              )}
              <button
                type="button"
                className={`pc-ws-icon-btn ${homeRig.connected ? "is-online" : ""}`}
                onClick={() => setConnectSheetOpen(true)}
                aria-label={t("rig.more")}
                title={t("rig.connect")}
              >
                <MoreHorizontal size={18} />
              </button>
              <button
                type="button"
                className="pc-ws-export-btn"
                disabled={!photo || isExporting}
                onClick={() => void handleExport()}
              >
                {isExporting ? <Loader2 size={13} className="pc-spin" /> : <span>{t("photo.export")}</span>}
              </button>
            </div>
          </header>

          <main className="pc-main">
            {liveMonitorOpen ? (
              <MobileLiveMonitorStage
                recipe={recipe}
                activePresetLabel={activePresetLabel}
                assist={monitorAssist}
                sonyUsbStatus={sonyUsbStatus}
                sonyLocalHttpPort={sonyLocalHttpPort}
                sonyImportedCount={sonyImportedCount}
                statusMessage={statusMessage}
                captureSignal={captureSignal}
                onConnectSonyUsb={(opts) =>
                  handleConnectSonyUsb({ forceReconnect: opts?.forceReconnect, openMonitor: true })
                }
                onExitMonitor={() => setLiveMonitorOpen(false)}
                onCaptureFrame={handleMonitorCapture}
              />
            ) : (
              <MobileCanvasStage
                activeTab={activeTab}
                photo={photo}
                photoCount={photos.length}
                recipe={recipe}
                computeSource={computeSource}
                isRenderingRemote={isRenderingRemote}
                isRenderingRoi={isRenderingRoi}
                statusMessage={statusMessage}
                zoom={zoom}
                pan={pan}
                onViewportChange={(nextZoom, nextPan) => {
                  setZoom(nextZoom);
                  setPan(nextPan);
                }}
                onStageMeasure={setStageMetrics}
                onSyncToOthers={() => void handleSyncRecipeToAll()}
                onConnectCamera={() => handleConnectSonyUsb({ openMonitor: true })}
                onPickLocalPhoto={() => fileInputRef.current?.click()}
              />
            )}

            {/* Compact Photo Filmstrip when Project Has Multiple Photos */}
            {photos.length > 0 && (
              <div className="pc-filmstrip-wrap">
                <div className="pc-filmstrip" aria-label={t("project.photos")}>
                  <button
                    type="button"
                    className="pc-film-add"
                    onClick={() => fileInputRef.current?.click()}
                    aria-label={t("photo.import")}
                  >
                    <Plus size={14} />
                  </button>
                  {photos.map((item) => {
                    const thumb = item.remoteAfterUrl || item.localPreviewUrl;
                    const isSelected = !liveMonitorOpen && item.id === photo?.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        className={`pc-film-thumb ${isSelected ? "is-active" : ""}`}
                        onClick={() => selectPhotoForEditing(item)}
                        title={item.name}
                      >
                        {thumb ? (
                          <img src={thumb} alt={item.name} />
                        ) : (
                          <span className="pc-film-placeholder">{item.name.slice(0, 5)}</span>
                        )}
                        {item.isRaw && <span className="pc-thumb-raw">RAW</span>}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </main>

          <MobileBottomControls
            activeTab={activeTab}
            onTabChange={handleTabChange}
            drawerCollapsed={drawerCollapsed}
            onToggleDrawerCollapsed={() => setDrawerCollapsed((v) => !v)}
            onBackFromBar={handleBackFromWorkspaceBar}
            presets={presets}
            activePresetId={activePresetId}
            remotePresetsV2={remotePresetsV2}
            activeV2Selection={activeV2Selection}
            onApplyRemoteV2Preset={handleApplyRemoteV2Preset}
            homeRigConnected={homeRig.connected}
            homeRigLabel={homeRig.nodeInfo?.gpu_name || homeRig.nodeInfo?.hostname || null}
            hasActivePhoto={Boolean(photo)}
            hasRemotePhoto={Boolean(photo?.remotePath)}
            computeSource={computeSource}
            isRenderingRemote={isRenderingRemote}
            isSendingToHost={isSendingToHost}
            onSendCurrentPhotoToHost={() => void handleSendCurrentPhotoToHost()}
            onToggleComputeSource={() =>
              setComputeSource((prev) => (prev === "home_rig" ? "offline_local" : "home_rig"))
            }
            onOpenHomeRigSheet={() => setConnectSheetOpen(true)}
            previewThumbUrl={photo?.localPreviewUrl || photo?.remoteBeforeUrl || SAMPLE_PORTRAIT_URL}
            onApplyPreset={applyPreset}
            onClearPreset={handleClearPreset}
            onImportXmpClick={() => xmpInputRef.current?.click()}
            sonyUsbStatus={sonyUsbStatus}
            wirelessFtpStatus={wirelessFtpStatus}
            wirelessFtpSupported={isWirelessFtpSupported()}
            onToggleWirelessFtp={handleToggleWirelessFtp}
            onCopyWirelessFtpConfig={() => void handleCopyWirelessFtpConfig()}
            onCopyCameraDiagnostics={() => void handleCopyCameraDiagnostics()}
            liveMonitorOpen={liveMonitorOpen}
            assist={monitorAssist}
            onToggleAssist={handleToggleAssist}
            onToggleLiveMonitor={() => setLiveMonitorOpen((v) => !v)}
            onConnectSonyUsb={() => handleConnectSonyUsb({ openMonitor: false })}
            onTriggerShutter={handleTriggerShutter}
            nextPhotoEffect={nextPhotoEffect}
            onCycleNextPhotoEffect={handleCycleNextPhotoEffect}
            followLatestPhoto={followLatestPhoto}
            onToggleFollowLatestPhoto={() => setFollowLatestPhoto((v) => !v)}
            importFormat={importFormat}
            onCycleImportFormat={handleCycleImportFormat}
          />
        </div>
      )}

      <MobileUpdateModal
        open={updateModalOpen}
        onClose={() => setUpdateModalOpen(false)}
        updateResult={updateResult}
        checking={checkingUpdate}
        onCheckNow={() => void runUpdateCheck(true)}
        onDismissVersion={handleDismissUpdateVersion}
      />

      <HomeRigConnectSheet
        open={connectSheetOpen}
        onClose={() => setConnectSheetOpen(false)}
        connection={homeRig}
        computeSource={computeSource}
        currentPhoto={photo}
        uploadMode={uploadMode}
        onChangeUploadMode={setUploadMode}
        onConnectPairingCode={handleConnectPairingCode}
        onConnectManualP2p={handleConnectManualP2p}
        onConnectManual={handleConnectManual}
        onSwitchTransportChannel={handleSwitchTransportChannel}
        onRefreshP2pStatus={handleRefreshP2pStatus}
        onDisconnect={handleDisconnect}
        onSwitchComputeSource={(src) => setComputeSource(src)}
        onUploadCurrentPhoto={handleUploadCurrentPhoto}
        onBrowseHomeFolder={handleBrowseHomeFolder}
        onSelectRemoteImage={handleSelectRemoteImage}
        activeTether={activeTether}
        onStartRemoteTether={handleStartRemoteTether}
        onStopRemoteTether={handleStopRemoteTether}
      />
    </div>
  );
};

export default App;

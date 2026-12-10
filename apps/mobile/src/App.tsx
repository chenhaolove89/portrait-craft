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
  drainPendingSonyCapturesInOrder,
  getAndroidBridgeInfo,
  getSonyUsbStatus,
  isSonyAndroidUsbSupported,
  setAndroidKeepScreenOn,
  setSonyCaptureFormatFilter,
  setSonyLiveViewEnabled,
  triggerSonyRemoteShutter,
  type SonyUsbStatus,
} from "./services/sonyUsbCamera";
import {
  buildHomeTetherWsUrl,
  clearSavedHomeRigConfig,
  connectWithManualP2p,
  connectWithPairingCode,
  downloadHomeRigFullExport,
  inspectHomeFolder,
  loadSavedHomeRigConfig,
  probeHomeRig,
  reconnectSavedHomeRig,
  refreshHomeRigP2pStatus,
  requestHomeRigWebpPreview,
  saveHomeRigConfig,
  startHomeTetherSession,
  stopHomeTetherSession,
  uploadMobilePhotoToHomeRig,
} from "./services/homeRigClient";
import { closeP2pTunnel } from "./services/p2pTunnelClient";
import { mobileProjectStore } from "./services/mobileProjectStore";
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
  type MonitorAssistSettings,
  type PerFaceOverrideMap,
  type RemoteFolderImage,
  type RemoteTetherSession,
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
    remotePath: rec.remotePath ?? null,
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
  };
}

export const App: React.FC = () => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const xmpInputRef = useRef<HTMLInputElement | null>(null);
  const remoteDebounceRef = useRef<number | null>(null);
  const roiDebounceRef = useRef<number | null>(null);
  const saveDebounceRef = useRef<number | null>(null);
  const pendingPhotoImports = useRef(new Map<string, Promise<void>>());
  const tetherWsRef = useRef<WebSocket | null>(null);

  const [activeView, setActiveView] = useState<"projects" | "workspace">("projects");
  const [projects, setProjects] = useState<MobileProject[]>([]);
  const [activeProject, setActiveProject] = useState<MobileProject | null>(null);

  const [photos, setPhotos] = useState<MobilePhotoSource[]>([]);
  const [activePhotoId, setActivePhotoId] = useState<string | null>(null);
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
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [backendPreset, setBackendPreset] = useState<string>("natural_family");
  const [activeTab, setActiveTab] = useState<ControlTab>("tether");
  const [computeSource, setComputeSource] = useState<MobileComputeSource>("offline_local");
  const [uploadMode, setUploadMode] = useState<UploadBandwidthMode>("smart_preview");
  const [homeRig, setHomeRig] = useState<HomeRigConnection>(INITIAL_CONNECTION);
  const [connectSheetOpen, setConnectSheetOpen] = useState(false);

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
  const recipeRef = useRef<MobileColorRecipe>(recipe);
  const strengthsRef = useRef<MobilePortraitStrengths>(strengths);
  const reshapeRef = useRef<MobileReshapeStrengths>(reshape);
  const sceneAiRef = useRef<MobileSceneAiSettings>(sceneAi);
  const perFaceRef = useRef<PerFaceOverrideMap>(perFaceOverrides);
  const activePresetIdRef = useRef<string | null>(activePresetId);
  const backendPresetRef = useRef<string>(backendPreset);
  const presetsRef = useRef<MobilePreset[]>(presets);
  const nextPhotoEffectRef = useRef<NextPhotoEffectMode>(nextPhotoEffect);
  const followLatestRef = useRef<boolean>(followLatestPhoto);
  const importFormatRef = useRef<ImportFormatMode>(importFormat);

  activeProjectRef.current = activeProject;
  recipeRef.current = recipe;
  strengthsRef.current = strengths;
  reshapeRef.current = reshape;
  sceneAiRef.current = sceneAi;
  perFaceRef.current = perFaceOverrides;
  activePresetIdRef.current = activePresetId;
  backendPresetRef.current = backendPreset;
  presetsRef.current = presets;
  nextPhotoEffectRef.current = nextPhotoEffect;
  followLatestRef.current = followLatestPhoto;
  importFormatRef.current = importFormat;

  const photo = useMemo(
    () => photos.find((item) => item.id === activePhotoId) ?? photos[0] ?? null,
    [photos, activePhotoId],
  );

  const activePresetLabel = useMemo(
    () => presets.find((p) => p.id === activePresetId)?.name ?? null,
    [presets, activePresetId],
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
    async (item: MobilePhotoSource, targetProjectId: string) => {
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
        persistedPreviewDataUrl: thumb,
        recipe: item.recipe ?? recipeRef.current,
        strengths: item.strengths ?? strengthsRef.current,
        reshape: item.reshape ?? reshapeRef.current,
        sceneAi: item.sceneAi ?? sceneAiRef.current,
        perFaceOverrides: item.perFaceOverrides ?? perFaceRef.current,
        presetId: item.presetId ?? activePresetIdRef.current,
        backendPreset: item.backendPreset ?? backendPresetRef.current,
        addedAt: new Date().toISOString(),
      };
      await mobileProjectStore.upsertProjectPhoto(rec);
      const refreshed = await mobileProjectStore.listProjects();
      setProjects(refreshed);
      const curr = refreshed.find((p) => p.id === targetProjectId) ?? null;
      if (curr) setActiveProject((current) => current?.id === curr.id ? curr : current);
    },
    [],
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
      if (item.remotePath && homeRig.connected) {
        setComputeSource("home_rig");
      } else {
        setComputeSource("offline_local");
      }
    },
    [homeRig.connected],
  );

  const appendAndSelectPhoto = useCallback(
    (item: MobilePhotoSource, options?: { forceSelect?: boolean }) => {
      const proj = activeProjectRef.current;
      if (!proj) return;
      const grading = resolveIncomingPhotoGrading(proj);
      const enriched: MobilePhotoSource = {
        ...item,
        projectId: proj.id,
        recipe: item.recipe ?? grading.recipe,
        strengths: item.strengths ?? grading.strengths,
        reshape: item.reshape ?? grading.reshape,
        sceneAi: item.sceneAi ?? grading.sceneAi,
        perFaceOverrides: item.perFaceOverrides ?? {},
        presetId: item.presetId !== undefined ? item.presetId : grading.presetId,
        backendPreset: item.backendPreset ?? grading.backendPreset,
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
        const combined = [...prev.slice(-59), enriched];
        // Keep full multi-megabyte RAW File blobs only for the latest 6 captures to prevent Android WebView OOM
        // during long tethered bursts (decoded localPreviewUrl + IndexedDB thumbnails stay intact for all 60 photos).
        const keepHeavyFrom = Math.max(0, combined.length - 6);
        return combined.map((entry, idx) =>
          idx < keepHeavyFrom && entry.localFile && entry.localFile.size > 8 * 1024 * 1024
            ? { ...entry, localFile: null }
            : entry,
        );
      });

      if (shouldFocus) {
        setActivePhotoId(enriched.id);
        setZoom(1);
        setPan({ x: 0, y: 0 });
        setRecipe(enriched.recipe!);
        setStrengths(enriched.strengths!);
        setReshape(enriched.reshape!);
        setSceneAi(enriched.sceneAi!);
        setPerFaceOverrides(enriched.perFaceOverrides!);
        setActivePresetId(enriched.presetId ?? null);
        setBackendPreset(enriched.backendPreset ?? "natural_family");
      }
      const pending = persistPhotoRecord(enriched, proj.id);
      pendingPhotoImports.current.set(enriched.id, pending);
      void pending.catch(() => {}).finally(() => {
        if (pendingPhotoImports.current.get(enriched.id) === pending) {
          pendingPhotoImports.current.delete(enriched.id);
        }
      });
    },
    [persistPhotoRecord, resolveIncomingPhotoGrading],
  );

  useEffect(() => {
    let cancelled = false;
    mobileProjectStore
      .listProjects()
      .then((all) => {
        if (cancelled) return;
        setProjects(all);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  // Persist per-photo edits into active project (debounced)
  useEffect(() => {
    if (!photo || !activeProject || photo.projectId !== activeProject.id) return;
    const edits = {
      recipe,
      strengths,
      reshape,
      sceneAi,
      perFaceOverrides,
      presetId: activePresetId,
      backendPreset,
    };
    const projectId = activeProject.id;
    const photoId = photo.id;
    setPhotos((prev) => prev.map((item) => item.id === photoId ? { ...item, ...edits } : item));

    const save = async () => {
      await pendingPhotoImports.current.get(photoId);
      const updated = await mobileProjectStore.savePhotoEdits(projectId, photoId, edits);
      if (!updated) return;
      setProjects((current) => current
        .map((item) => item.id === projectId && item.updatedAt <= updated.updatedAt ? updated : item)
        .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)));
      setActiveProject((current) =>
        current?.id === projectId && current.updatedAt <= updated.updatedAt ? updated : current,
      );
    };
    if (saveDebounceRef.current !== null) window.clearTimeout(saveDebounceRef.current);
    const timer = window.setTimeout(() => {
      saveDebounceRef.current = null;
      void save().catch(() => {
        if (activeProjectRef.current?.id === projectId) setStatusMessage("编辑自动保存失败");
      });
    }, 420);
    saveDebounceRef.current = timer;
    return () => {
      window.clearTimeout(timer);
      if (saveDebounceRef.current === timer) saveDebounceRef.current = null;
    };
  }, [recipe, strengths, reshape, sceneAi, perFaceOverrides, activePresetId, backendPreset]);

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
          appendAndSelectPhoto({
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
          });
          setLiveMonitorOpen(false);
          setComputeSource("home_rig");
          setStatusMessage(`已导入 ${cap.filename}`);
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

  // Remote WebP preview sync
  useEffect(() => {
    if (
      activeView !== "workspace" ||
      liveMonitorOpen ||
      computeSource !== "home_rig" ||
      !homeRig.connected ||
      !photo?.remotePath
    ) {
      return;
    }
    if (remoteDebounceRef.current !== null) {
      window.clearTimeout(remoteDebounceRef.current);
    }
    const targetPath = photo.remotePath;
    remoteDebounceRef.current = window.setTimeout(() => {
      setIsRenderingRemote(true);
      requestHomeRigWebpPreview(homeRig, targetPath, recipe, strengths, {
        backendPreset,
        reshape,
        sceneAi,
        perFaceOverrides,
        maxEdge: adaptiveMaxEdge,
        webpQuality: 82,
      })
        .then((res) => {
          setPhotos((prev) =>
            prev.map((item) =>
              item.remotePath === targetPath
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
          setStatusMessage(err instanceof Error ? err.message : "预览同步失败");
        })
        .finally(() => {
          setIsRenderingRemote(false);
        });
    }, 260);

    return () => {
      if (remoteDebounceRef.current !== null) {
        window.clearTimeout(remoteDebounceRef.current);
      }
    };
  }, [
    activeView,
    liveMonitorOpen,
    computeSource,
    homeRig,
    photo?.remotePath,
    recipe,
    strengths,
    reshape,
    sceneAi,
    perFaceOverrides,
    backendPreset,
    adaptiveMaxEdge,
  ]);

  // Zoomed-in ROI patch fetch
  useEffect(() => {
    if (
      activeView !== "workspace" ||
      liveMonitorOpen ||
      computeSource !== "home_rig" ||
      !homeRig.connected ||
      !photo?.remotePath ||
      zoom < ROI_ZOOM_THRESHOLD
    ) {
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
    const targetPath = photo.remotePath;
    roiDebounceRef.current = window.setTimeout(() => {
      setIsRenderingRoi(true);
      requestHomeRigWebpPreview(homeRig, targetPath, recipe, strengths, {
        backendPreset,
        reshape,
        sceneAi,
        perFaceOverrides,
        maxEdge: Math.min(1600, adaptiveMaxEdge),
        webpQuality: 88,
        cropRect,
        fullResolutionRoi: true,
      })
        .then((res) => {
          if (res.full_resolution_roi && res.roi_box) {
            setPhotos((prev) =>
              prev.map((item) =>
                item.remotePath === targetPath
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
          setIsRenderingRoi(false);
        });
    }, 320);

    return () => {
      if (roiDebounceRef.current !== null) {
        window.clearTimeout(roiDebounceRef.current);
      }
    };
  }, [
    activeView,
    liveMonitorOpen,
    computeSource,
    homeRig,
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
        setStatusMessage(`读取 ${file.name}…`);
        const decoded = await loadLocalRawPreviewUrl(file, file.name);
        appendAndSelectPhoto(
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
        if (!keepMonitor) setLiveMonitorOpen(false);
        setComputeSource("offline_local");
        setStatusMessage(`已导入 ${file.name}`);
        return true;
      }

      const objectUrl = URL.createObjectURL(file);
      appendAndSelectPhoto(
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
      if (!keepMonitor) setLiveMonitorOpen(false);
      setComputeSource("offline_local");
      setStatusMessage(`已导入 ${file.name}`);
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

  // Keep screen awake during active OTG tethering or live monitor in workspace.
  useEffect(() => {
    if (!isSonyAndroidUsbSupported()) return;
    const keepOn = activeView === "workspace" && (liveMonitorOpen || sonyUsbStatus.pcRemoteActive);
    setAndroidKeepScreenOn(keepOn);
    return () => {
      if (keepOn) setAndroidKeepScreenOn(false);
    };
  }, [activeView, liveMonitorOpen, sonyUsbStatus.pcRemoteActive]);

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
        setStatusMessage("相机已连接");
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
        setStatusMessage("拍摄中…");
      } else if (res.error) {
        setStatusMessage(res.error);
      }
      return;
    }
    if (liveMonitorOpen) {
      setCaptureSignal((v) => v + 1);
    }
  }, [sonyUsbStatus.pcRemoteActive, liveMonitorOpen]);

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
          setStatusMessage(res.error ? res.error : "已是最新版本");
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
        setStatusMessage(err instanceof Error ? err.message : "读取失败");
      }
    }
  };

  const applyPreset = useCallback((preset: MobilePreset) => {
    setActivePresetId(preset.id);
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
    setStatusMessage(`预设 · ${preset.name}`);
  }, []);

  const handleClearPreset = useCallback(() => {
    setActivePresetId(null);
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
    setStatusMessage("原图");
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
  };

  const handleSelectProject = async (
    projectId: string,
    initialTab: ControlTab = "tether",
  ) => {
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
  };

  const handleDeleteProject = async (projectId: string) => {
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
    await mobileProjectStore.syncRecipeToAllProjectPhotos(
      activeProject.id,
      recipe,
      strengths,
      activePresetId,
      backendPreset,
      { reshape, sceneAi },
    );
    setPhotos((prev) =>
      prev.map((item) => ({
        ...item,
        recipe,
        strengths,
        reshape,
        sceneAi: { ...sceneAi, repairs: item.sceneAi?.repairs ?? [] },
        presetId: activePresetId,
        backendPreset,
      })),
    );
    setStatusMessage("已同步到项目内全部照片");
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
      setStatusMessage(err instanceof Error ? err.message : "导入失败");
    } finally {
      e.target.value = "";
    }
  };

  const handleMonitorCapture = (dataUrl: string, name: string) => {
    appendAndSelectPhoto(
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
    );
    setComputeSource("offline_local");
    setStatusMessage(`已保存 ${name}`);
  };

  const scheduleP2pRouteUpgradeCheck = (conn: HomeRigConnection) => {
    if (conn.transportMode !== "p2p_hole_punch" || typeof window === "undefined") return;
    window.setTimeout(() => {
      refreshHomeRigP2pStatus(conn)
        .then((updated) => {
          setHomeRig((prev) =>
            prev.connected && prev.p2pEndpointId === updated.p2pEndpointId ? updated : prev,
          );
        })
        .catch(() => {});
    }, 2500);
  };

  const handleConnectPairingCode = async (code: string, customRelayUrl?: string) => {
    const conn = await connectWithPairingCode(code, fetch, { customRelayUrl });
    if (conn.transportMode !== "p2p_hole_punch") {
      saveHomeRigConfig(conn.baseUrl, conn.token);
    }
    setHomeRig(conn);
    scheduleP2pRouteUpgradeCheck(conn);
    setStatusMessage("电脑已连接");
  };

  const handleConnectManualP2p = async (params: {
    endpointId: string;
    token: string;
    customRelayUrl?: string;
  }) => {
    const conn = await connectWithManualP2p(params);
    setHomeRig(conn);
    scheduleP2pRouteUpgradeCheck(conn);
    setStatusMessage("电脑已连接");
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
    setStatusMessage("电脑已连接");
  };

  const handleRefreshP2pStatus = async () => {
    const updated = await refreshHomeRigP2pStatus(homeRig);
    setHomeRig(updated);
    setStatusMessage("已刷新连接");
  };

  const handleDisconnect = () => {
    clearSavedHomeRigConfig();
    tetherWsRef.current?.close();
    void closeP2pTunnel().catch(() => {});
    setActiveTether(null);
    setHomeRig(INITIAL_CONNECTION);
    setComputeSource("offline_local");
    setStatusMessage("已断开电脑");
  };

  const handleUploadCurrentPhoto = async (forceOriginalRaw = false) => {
    if (!homeRig.connected || !photo?.localFile) {
      throw new Error("请先连接电脑并选择本地照片");
    }
    const useFullRaw = forceOriginalRaw || uploadMode === "original_raw" || !photo.isRaw;
    const uploadFile = useFullRaw
      ? photo.localFile
      : (await buildSmartPreviewUploadFile(photo)) ?? photo.localFile;

    const uploaded = await uploadMobilePhotoToHomeRig(homeRig, uploadFile);
    setPhotos((prev) =>
      prev.map((item) =>
        item.id === photo.id
          ? {
              ...item,
              remotePath: uploaded.staged_path,
              uploadedFullRaw: useFullRaw,
            }
          : item,
      ),
    );
    setLiveMonitorOpen(false);
    setComputeSource("home_rig");
    setStatusMessage("已发送至电脑");
  };

  const handleBrowseHomeFolder = async (folder: string): Promise<RemoteFolderImage[]> => {
    const res = await inspectHomeFolder(homeRig, folder, false);
    return res.images;
  };

  const handleSelectRemoteImage = async (img: RemoteFolderImage) => {
    appendAndSelectPhoto(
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
    setStatusMessage(`已加载 ${img.filename}`);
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

    if (homeRig.connected && (target.remotePath || target.localFile)) {
      let exportInputPath = target.remotePath;
      if (target.localFile && (!exportInputPath || (target.isRaw && !target.uploadedFullRaw))) {
        const up = await uploadMobilePhotoToHomeRig(homeRig, target.localFile);
        exportInputPath = up.staged_path;
      }
      if (exportInputPath) {
        const exported = await downloadHomeRigFullExport(homeRig, exportInputPath, r, s, {
          backendPreset: bp,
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

    if (target.localPreviewUrl) {
      const img = new Image();
      img.crossOrigin = "anonymous";
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error("读取图片失败"));
        img.src = target.localPreviewUrl!;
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
    }
    return null;
  };

  const handleExport = async () => {
    if (!photo || isExporting) return;
    setIsExporting(true);
    try {
      const name = await exportOnePhoto(photo);
      if (name) setStatusMessage("已导出");
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "导出失败");
    } finally {
      setIsExporting(false);
    }
  };

  const handleToggleAssist = (key: keyof MonitorAssistSettings) => {
    setMonitorAssist((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleTabChange = (nextTab: ControlTab) => {
    setActiveTab(nextTab);
    // Keep Live Monitor active when switching to "presets" so photographers can live-grade
    // the camera feed in real time (matching PixCake monitor workflow).
    if (nextTab === "retouch" && liveMonitorOpen) {
      setLiveMonitorOpen(false);
    }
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
              aria-label="返回项目列表"
            >
              <ChevronLeft size={21} />
              <span className="pc-ws-proj-name">{activeProject.name}</span>
            </button>

            <div className="pc-ws-top-right">
              <button
                type="button"
                className="pc-ws-icon-btn"
                onClick={() => fileInputRef.current?.click()}
                aria-label="导入照片"
                title="导入照片"
              >
                <ImagePlus size={18} />
              </button>
              <button
                type="button"
                className={`pc-ws-icon-btn ${homeRig.connected ? "is-online" : ""}`}
                onClick={() => setConnectSheetOpen(true)}
                aria-label="更多与连接电脑"
                title="连接电脑"
              >
                <MoreHorizontal size={18} />
              </button>
              <button
                type="button"
                className="pc-ws-export-btn"
                disabled={!photo || isExporting}
                onClick={() => void handleExport()}
              >
                {isExporting ? <Loader2 size={13} className="pc-spin" /> : <span>导出</span>}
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
                <div className="pc-filmstrip" aria-label="项目照片">
                  <button
                    type="button"
                    className="pc-film-add"
                    onClick={() => fileInputRef.current?.click()}
                    aria-label="导入照片"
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
            previewThumbUrl={photo?.localPreviewUrl || photo?.remoteBeforeUrl || SAMPLE_PORTRAIT_URL}
            onApplyPreset={applyPreset}
            onClearPreset={handleClearPreset}
            onImportXmpClick={() => xmpInputRef.current?.click()}
            sonyUsbStatus={sonyUsbStatus}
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

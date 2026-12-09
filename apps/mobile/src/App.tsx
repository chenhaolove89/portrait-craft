import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  ChevronDown,
  ChevronUp,
  Download,
  FolderOpen,
  ImagePlus,
  Loader2,
  Plus,
  Radio,
  RotateCcw,
  Server,
  Sparkles,
} from "lucide-react";
import { HomeRigConnectSheet } from "./components/HomeRigConnectSheet";
import {
  MobileBottomControls,
  type ControlTab,
} from "./components/MobileBottomControls";
import { MobileCanvasStage } from "./components/MobileCanvasStage";
import { MobileLiveMonitorStage } from "./components/MobileLiveMonitorStage";
import { MobileProjectSheet } from "./components/MobileProjectSheet";
import { MobileUpdateModal } from "./components/MobileUpdateModal";
import {
  LocalCameraAutoImporter,
  pickCameraDirectoryHandle,
} from "./services/cameraAutoImport";
import {
  checkMobileAppUpdate,
  dismissMobileUpdateVersion,
  getCurrentMobileVersion,
  loadMobileUpdatePreferences,
  markMobileStartupUpdateChecked,
  setMobileAutoUpdateEnabled,
  shouldRunMobileStartupUpdateCheck,
  type MobileUpdateCheckResult,
} from "./services/mobileUpdater";
import {
  connectSonyUsbCamera,
  consumePendingSonyCapture,
  DEFAULT_SONY_USB_STATUS,
  getAndroidBridgeInfo,
  getSonyUsbStatus,
  isSonyAndroidUsbSupported,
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
  createDefaultPortraitStrengths,
  createDefaultReshapeStrengths,
  createDefaultSceneAiSettings,
  createEmptyHsl,
  type CameraWatchStatus,
  type HomeRigConnection,
  type MobileColorRecipe,
  type MobileComputeSource,
  type MobileHistogramRgb,
  type MobilePhotoSource,
  type MobilePortraitStrengths,
  type MobilePreset,
  type MobileProject,
  type MobileProjectPhotoRecord,
  type MobileRepairStroke,
  type MobileReshapeStrengths,
  type MobileSceneAiSettings,
  type PerFaceOverrideMap,
  type RemoteFolderImage,
  type RemoteTetherSession,
  type UploadBandwidthMode,
} from "./types/mobile";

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

function createSamplePortraitDataUrl(): string {
  const canvas = document.createElement("canvas");
  canvas.width = 900;
  canvas.height = 1200;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  const bg = ctx.createLinearGradient(0, 0, 900, 1200);
  bg.addColorStop(0, "#243547");
  bg.addColorStop(0.55, "#1d2733");
  bg.addColorStop(1, "#12161d");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 900, 1200);

  const halo = ctx.createRadialGradient(450, 420, 60, 450, 460, 440);
  halo.addColorStop(0, "rgba(255, 224, 185, 0.32)");
  halo.addColorStop(0.6, "rgba(96, 165, 250, 0.14)");
  halo.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = halo;
  ctx.fillRect(0, 0, 900, 1200);

  const skin = ctx.createRadialGradient(430, 420, 35, 450, 470, 220);
  skin.addColorStop(0, "#f5d4be");
  skin.addColorStop(0.6, "#dca486");
  skin.addColorStop(1, "#9f6c54");
  ctx.fillStyle = skin;
  ctx.beginPath();
  ctx.ellipse(450, 460, 155, 195, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#c99276";
  ctx.fillRect(398, 635, 104, 110);
  ctx.fillStyle = "#334155";
  ctx.beginPath();
  ctx.ellipse(450, 930, 290, 220, 0, Math.PI, Math.PI * 2);
  ctx.lineTo(740, 1200);
  ctx.lineTo(160, 1200);
  ctx.closePath();
  ctx.fill();

  const swatches = ["#dc2626", "#ea580c", "#eab308", "#16a34a", "#0891b2", "#2563eb", "#7c3aed", "#db2777"];
  swatches.forEach((hex, idx) => {
    ctx.fillStyle = hex;
    ctx.fillRect(130 + idx * 80, 1080, 62, 42);
  });

  return canvas.toDataURL("image/jpeg", 0.92);
}

const INITIAL_CONNECTION: HomeRigConnection = {
  baseUrl: "",
  token: "",
  connected: false,
  latencyMs: null,
  nodeInfo: null,
  lastError: null,
};

const INITIAL_WATCH_STATUS: CameraWatchStatus = {
  active: false,
  mode: "none",
  label: "",
  importedCount: 0,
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
  const colorRefInputRef = useRef<HTMLInputElement | null>(null);
  const remoteDebounceRef = useRef<number | null>(null);
  const roiDebounceRef = useRef<number | null>(null);
  const saveDebounceRef = useRef<number | null>(null);
  const tetherWsRef = useRef<WebSocket | null>(null);
  const localImporterRef = useRef<LocalCameraAutoImporter | null>(null);

  const [projects, setProjects] = useState<MobileProject[]>([]);
  const [activeProject, setActiveProject] = useState<MobileProject | null>(null);
  const [projectSheetOpen, setProjectSheetOpen] = useState(false);
  const [watchStatus, setWatchStatus] = useState<CameraWatchStatus>(INITIAL_WATCH_STATUS);

  const [photos, setPhotos] = useState<MobilePhotoSource[]>([]);
  const [activePhotoId, setActivePhotoId] = useState<string | null>(null);
  const [liveMonitorOpen, setLiveMonitorOpen] = useState(false);
  const [activeTether, setActiveTether] = useState<RemoteTetherSession | null>(null);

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
  const [selectedFaceIndex, setSelectedFaceIndex] = useState<number | null>(null);

  const [presets, setPresets] = useState<MobilePreset[]>(() => [...MOBILE_BUILTIN_PRESETS]);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [backendPreset, setBackendPreset] = useState<string>("natural_family");
  const [activeTab, setActiveTab] = useState<ControlTab>("presets");
  const [computeSource, setComputeSource] = useState<MobileComputeSource>("offline_local");
  const [uploadMode, setUploadMode] = useState<UploadBandwidthMode>("smart_preview");
  const [homeRig, setHomeRig] = useState<HomeRigConnection>(INITIAL_CONNECTION);
  const [connectSheetOpen, setConnectSheetOpen] = useState(false);
  const [filmstripExpanded, setFilmstripExpanded] = useState(true);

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
  }>({ stageW: 390, stageH: 520, mediaW: 1280, mediaH: 960 });

  const [spotHealActive, setSpotHealActive] = useState(false);
  const [spotBrushSize, setSpotBrushSize] = useState(0.032);
  const [remoteHistogram, setRemoteHistogram] = useState<MobileHistogramRgb | null>(null);
  const [isRenderingRemote, setIsRenderingRemote] = useState(false);
  const [isRenderingRoi, setIsRenderingRoi] = useState(false);
  const [isUploadingRef, setIsUploadingRef] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [batchExportProgress, setBatchExportProgress] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Sony Native Android USB ("PC Remote") state & automatic RAW/JPG capture counter
  const [sonyUsbStatus, setSonyUsbStatus] = useState<SonyUsbStatus>(DEFAULT_SONY_USB_STATUS);
  const [sonyLocalHttpPort, setSonyLocalHttpPort] = useState<number>(
    () => getAndroidBridgeInfo()?.localHttpPort ?? 0,
  );
  const [sonyImportedCount, setSonyImportedCount] = useState<number>(0);
  const sonyConsumingIdsRef = useRef<Set<string>>(new Set());

  // Automatic GitHub Releases update state
  const [appVersion] = useState<string>(() => getCurrentMobileVersion());
  const [updateResult, setUpdateResult] = useState<MobileUpdateCheckResult | null>(null);
  const [checkingUpdate, setCheckingUpdate] = useState<boolean>(false);
  const [updateModalOpen, setUpdateModalOpen] = useState<boolean>(false);
  const [autoUpdateEnabled, setAutoUpdateEnabled] = useState<boolean>(
    () => loadMobileUpdatePreferences().autoCheckEnabled,
  );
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

  activeProjectRef.current = activeProject;
  recipeRef.current = recipe;
  strengthsRef.current = strengths;
  reshapeRef.current = reshape;
  sceneAiRef.current = sceneAi;
  perFaceRef.current = perFaceOverrides;
  activePresetIdRef.current = activePresetId;
  backendPresetRef.current = backendPreset;
  presetsRef.current = presets;

  const photo = useMemo(
    () => photos.find((item) => item.id === activePhotoId) ?? photos[0] ?? null,
    [photos, activePhotoId],
  );

  const activePresetLabel = useMemo(
    () => presets.find((p) => p.id === activePresetId)?.name ?? null,
    [presets, activePresetId],
  );

  // Merge active per-face overrides over global sliders when editing a specific person.
  const displayedStrengths = useMemo<MobilePortraitStrengths>(() => {
    if (selectedFaceIndex === null) return strengths;
    const ov = perFaceOverrides[selectedFaceIndex];
    if (!ov) return strengths;
    return { ...strengths, ...ov };
  }, [strengths, perFaceOverrides, selectedFaceIndex]);

  const displayedReshape = useMemo<MobileReshapeStrengths>(() => {
    if (selectedFaceIndex === null) return reshape;
    const ov = perFaceOverrides[selectedFaceIndex];
    if (!ov) return reshape;
    return { ...reshape, ...ov };
  }, [reshape, perFaceOverrides, selectedFaceIndex]);

  // Keep preview resolution synchronized with the phone's screen size & orientation.
  useEffect(() => {
    if (typeof window === "undefined") return;
    const onResize = () => setAdaptiveMaxEdge(computeAdaptivePreviewMaxEdge());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const resolveProjectDefaultGrading = useCallback((proj: MobileProject | null) => {
    if (proj?.autoPresetId) {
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
      if (curr) setActiveProject(curr);
    },
    [],
  );

  const selectPhotoForEditing = useCallback(
    (item: MobilePhotoSource) => {
      setActivePhotoId(item.id);
      setLiveMonitorOpen(false);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      setSelectedFaceIndex(null);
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
    (item: MobilePhotoSource) => {
      const proj = activeProjectRef.current;
      const grading = resolveProjectDefaultGrading(proj);
      const enriched: MobilePhotoSource = {
        ...item,
        projectId: proj?.id,
        recipe: item.recipe ?? grading.recipe,
        strengths: item.strengths ?? grading.strengths,
        reshape: item.reshape ?? grading.reshape,
        sceneAi: item.sceneAi ?? grading.sceneAi,
        perFaceOverrides: item.perFaceOverrides ?? {},
        presetId: item.presetId !== undefined ? item.presetId : grading.presetId,
        backendPreset: item.backendPreset ?? grading.backendPreset,
      };
      setPhotos((prev) => [...prev.slice(-59), enriched]);
      setActivePhotoId(enriched.id);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      setSelectedFaceIndex(null);
      setRecipe(enriched.recipe!);
      setStrengths(enriched.strengths!);
      setReshape(enriched.reshape!);
      setSceneAi(enriched.sceneAi!);
      setPerFaceOverrides(enriched.perFaceOverrides!);
      setActivePresetId(enriched.presetId ?? null);
      setBackendPreset(enriched.backendPreset ?? "natural_family");
      if (proj) {
        persistPhotoRecord(enriched, proj.id).catch(() => {});
      }
    },
    [persistPhotoRecord, resolveProjectDefaultGrading],
  );

  // Load saved shoot project & photos on startup.
  useEffect(() => {
    let cancelled = false;
    mobileProjectStore
      .ensureActiveProject()
      .then(async ({ active, all }) => {
        if (cancelled) return;
        setProjects(all);
        setActiveProject(active);
        const savedPhotos = await mobileProjectStore.loadProjectPhotos(active.id);
        if (cancelled) return;
        const mapped = savedPhotos.map(recordToPhotoSource);
        setPhotos(mapped);
        if (mapped.length > 0) {
          const latest = mapped[mapped.length - 1];
          setActivePhotoId(latest.id);
          if (latest.recipe) setRecipe(latest.recipe);
          if (latest.strengths) setStrengths(latest.strengths);
          setReshape(latest.reshape ?? createDefaultReshapeStrengths());
          setSceneAi(latest.sceneAi ?? createDefaultSceneAiSettings());
          setPerFaceOverrides(latest.perFaceOverrides ?? {});
          setActivePresetId(latest.presetId ?? null);
          setBackendPreset(latest.backendPreset ?? "natural_family");
        }
      })
      .catch(() => {});

    return () => {
      cancelled = true;
      localImporterRef.current?.stop();
    };
  }, []);

  // Persist per-photo edits into active project (debounced).
  useEffect(() => {
    if (!photo || !activeProject) return;
    setPhotos((prev) =>
      prev.map((item) =>
        item.id === photo.id
          ? {
              ...item,
              recipe,
              strengths,
              reshape,
              sceneAi,
              perFaceOverrides,
              presetId: activePresetId,
              backendPreset,
            }
          : item,
      ),
    );
    if (saveDebounceRef.current !== null) {
      window.clearTimeout(saveDebounceRef.current);
    }
    const snapPhoto: MobilePhotoSource = {
      ...photo,
      recipe,
      strengths,
      reshape,
      sceneAi,
      perFaceOverrides,
      presetId: activePresetId,
      backendPreset,
    };
    const projId = activeProject.id;
    saveDebounceRef.current = window.setTimeout(() => {
      persistPhotoRecord(snapPhoto, projId).catch(() => {});
    }, 420);
    return () => {
      if (saveDebounceRef.current !== null) {
        window.clearTimeout(saveDebounceRef.current);
      }
    };
  }, [recipe, strengths, reshape, sceneAi, perFaceOverrides, activePresetId, backendPreset]);

  // Silent reconnect to paired home workstation on launch (re-punches P2P tunnel if saved).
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
          lastError: "家庭电脑当前离线，已自动保持端侧离线模式",
        });
      });
    return () => {
      cancelled = true;
      if (routeUpgradeTimer !== null) {
        window.clearTimeout(routeUpgradeTimer);
      }
    };
  }, []);

  // Subscribe to home-rig tether WebSocket.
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
        if (msg.event_type === "capture" && msg.capture) {
          const cap = msg.capture;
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
          setStatusMessage(`联机新拍：${cap.filename}`);
        }
      } catch {
        // Ignore malformed websocket payloads.
      }
    };

    return () => {
      ws.close();
      if (tetherWsRef.current === ws) tetherWsRef.current = null;
    };
  }, [activeTether?.session_id, homeRig.baseUrl, homeRig.token, homeRig.connected, appendAndSelectPhoto]);

  // Adaptive full-frame WebP preview sync with home workstation.
  useEffect(() => {
    if (liveMonitorOpen || computeSource !== "home_rig" || !homeRig.connected || !photo?.remotePath) {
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
          if (res.histogram_rgb) setRemoteHistogram(res.histogram_rgb);
          setStatusMessage(`家庭显卡已同步 (${adaptiveMaxEdge}px) · ${res.faces} 张人脸`);
        })
        .catch((err) => {
          setStatusMessage(
            `家庭预览失败：${err instanceof Error ? err.message : String(err)}`,
          );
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

  // Zoomed-in 1:1 full-resolution ROI patch fetch (fetches only the visible zoomed crop).
  useEffect(() => {
    if (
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
        .catch(() => {
          // Keep full-frame scaled preview if ROI fetch fails.
        })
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
    ) => {
      const keepMonitor = Boolean(options?.keepLiveMonitor);
      const raw = isRawFilename(file.name);
      if (raw) {
        setStatusMessage(`正在离线解析 RAW 原片：${file.name}…`);
        const decoded = await loadLocalRawPreviewUrl(file, file.name);
        const photoId = `${origin}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
        appendAndSelectPhoto({
          id: photoId,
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
        });
        if (!keepMonitor) {
          setLiveMonitorOpen(false);
        }
        setComputeSource("offline_local");
        setStatusMessage(
          origin === "camera_watch"
            ? `相机自动导入 RAW：${file.name}`
            : `已离线直开 RAW 原片：${file.name}`,
        );
        return;
      }

      const objectUrl = URL.createObjectURL(file);
      appendAndSelectPhoto({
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
      });
      if (!keepMonitor) {
        setLiveMonitorOpen(false);
      }
      setComputeSource("offline_local");
      setStatusMessage(
        origin === "camera_watch"
          ? `相机自动导入：${file.name}`
          : "端侧 WebGL2 离线暗房已就绪",
      );
    },
    [appendAndSelectPhoto],
  );

  // Global Sony USB ("PC Remote") status polling & automatic RAW/JPG capture ingestion
  const handleConnectSonyUsb = useCallback(() => {
    const info = getAndroidBridgeInfo();
    if (info?.localHttpPort) setSonyLocalHttpPort(info.localHttpPort);
    const next = connectSonyUsbCamera();
    setSonyUsbStatus(next);
    if (next.hintMessage) {
      setStatusMessage(next.hintMessage);
    } else if (next.lastError) {
      setStatusMessage(next.lastError);
    }
  }, []);

  const handleTriggerSonyShutter = useCallback(() => {
    const res = triggerSonyRemoteShutter();
    if (res.ok) {
      setStatusMessage("已触发索尼相机快门，正在回传原片…");
    } else if (res.error) {
      setStatusMessage(res.error);
    }
  }, []);

  useEffect(() => {
    if (!isSonyAndroidUsbSupported()) return;
    let cancelled = false;

    const refreshBridgeAndPoll = async () => {
      if (cancelled) return;
      const info = getAndroidBridgeInfo();
      const port = info?.localHttpPort ?? 0;
      if (port > 0) setSonyLocalHttpPort(port);

      const st = getSonyUsbStatus();
      if (cancelled) return;
      setSonyUsbStatus(st);

      if (port > 0 && st.pendingCaptures.length > 0) {
        for (const cap of st.pendingCaptures) {
          if (cancelled) break;
          if (sonyConsumingIdsRef.current.has(cap.captureId)) continue;
          sonyConsumingIdsRef.current.add(cap.captureId);
          try {
            const file = await consumePendingSonyCapture(port, cap);
            if (!cancelled) {
              await ingestLocalFile(file, "camera_watch", { keepLiveMonitor: true });
              setSonyImportedCount((c) => c + 1);
            }
          } catch (err) {
            if (!cancelled) {
              setStatusMessage(
                `USB 原片导入失败：${err instanceof Error ? err.message : String(err)}`,
              );
            }
          } finally {
            sonyConsumingIdsRef.current.delete(cap.captureId);
          }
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

  // Automatic & manual GitHub Releases update check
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
          setStatusMessage(res.error ? res.error : `当前已是最新版本（v${appVersion}）`);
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

  const handleToggleAutoUpdate = (enabled: boolean) => {
    setAutoUpdateEnabled(enabled);
    setMobileAutoUpdateEnabled(enabled);
  };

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
        setStatusMessage(err instanceof Error ? err.message : `读取 ${file.name} 失败`);
      }
    }
  };

  const handleColorMatchRefPicked = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || !homeRig.connected) return;
    setIsUploadingRef(true);
    try {
      const uploaded = await uploadMobilePhotoToHomeRig(homeRig, file);
      setSceneAi((prev) => ({
        ...prev,
        colorMatchRefPath: uploaded.staged_path,
        colorMatchRefName: file.name,
        colorMatchStrength: prev.colorMatchStrength > 0 ? prev.colorMatchStrength : 0.72,
      }));
      setStatusMessage(`已加载仿色样片：${file.name}`);
    } catch (err) {
      setStatusMessage(`样片上传失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsUploadingRef(false);
    }
  };

  const handleChangeStrength = (key: keyof MobilePortraitStrengths, val: number) => {
    if (selectedFaceIndex !== null && key !== "backdrop_edge_extend") {
      setPerFaceOverrides((prev) => ({
        ...prev,
        [selectedFaceIndex]: {
          ...(prev[selectedFaceIndex] ?? {}),
          [key]: val,
        },
      }));
      return;
    }
    setStrengths((prev) => ({ ...prev, [key]: val }));
  };

  const handleChangeReshape = (key: keyof MobileReshapeStrengths, val: number) => {
    if (selectedFaceIndex !== null) {
      setPerFaceOverrides((prev) => ({
        ...prev,
        [selectedFaceIndex]: {
          ...(prev[selectedFaceIndex] ?? {}),
          [key]: val,
        },
      }));
      return;
    }
    setReshape((prev) => ({ ...prev, [key]: val }));
  };

  const handleClearSelectedFaceOverrides = () => {
    if (selectedFaceIndex === null) return;
    setPerFaceOverrides((prev) => {
      const next = { ...prev };
      delete next[selectedFaceIndex];
      return next;
    });
    setStatusMessage(`已清空脸 #${selectedFaceIndex + 1} 的独立微调`);
  };

  const handleAddRepairStroke = (stroke: MobileRepairStroke) => {
    setSceneAi((prev) => ({
      ...prev,
      repairs: [...prev.repairs.slice(-63), stroke],
    }));
    setStatusMessage(
      computeSource === "home_rig"
        ? "点涂笔触已送达家里电脑无损修复"
        : "已记录点涂笔触（连上家里电脑后自动无损修复）",
    );
  };

  const handleUndoRepairStroke = () => {
    setSceneAi((prev) => ({ ...prev, repairs: prev.repairs.slice(0, -1) }));
  };

  const handleLoadSamplePortrait = () => {
    const dataUrl = createSamplePortraitDataUrl();
    if (!dataUrl) return;
    appendAndSelectPhoto({
      id: `sample_${Date.now()}`,
      name: "Sample_Studio_Portrait.jpg",
      origin: "phone_local",
      localPreviewUrl: dataUrl,
      localFile: null,
      remotePath: null,
      remoteAfterUrl: null,
      remoteBeforeUrl: null,
    });
    setLiveMonitorOpen(false);
    setComputeSource("offline_local");
    setStatusMessage("已载入内置暗房样张（离线 WebGL2 实时渲染）");
  };

  const handleMonitorCapture = (dataUrl: string, name: string) => {
    appendAndSelectPhoto({
      id: `live_${Date.now()}`,
      name,
      origin: "live_capture",
      localPreviewUrl: dataUrl,
      localFile: null,
      remotePath: null,
      remoteAfterUrl: null,
      remoteBeforeUrl: null,
    });
    setComputeSource("offline_local");
    setStatusMessage(`已定格抓拍 ${name} 至当前项目`);
  };

  const handleCreateProject = async (name: string, autoPresetId: string | null) => {
    const created = await mobileProjectStore.createProject(name, autoPresetId);
    const all = await mobileProjectStore.listProjects();
    setProjects(all);
    setActiveProject(created);
    setPhotos([]);
    setActivePhotoId(null);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setSelectedFaceIndex(null);
    if (autoPresetId) {
      const preset = presets.find((p) => p.id === autoPresetId);
      if (preset) applyPreset(preset);
    } else {
      setRecipe(createDefaultColorRecipe());
      setStrengths(createDefaultPortraitStrengths());
      setReshape(createDefaultReshapeStrengths());
      setSceneAi(createDefaultSceneAiSettings());
      setPerFaceOverrides({});
      setActivePresetId(null);
    }
    setStatusMessage(`已新建并切换项目「${created.name}」`);
  };

  const handleSwitchProject = async (projectId: string) => {
    const all = await mobileProjectStore.listProjects();
    const target = all.find((p) => p.id === projectId);
    if (!target) return;
    mobileProjectStore.saveActiveProjectId(target.id);
    setActiveProject(target);
    const loaded = (await mobileProjectStore.loadProjectPhotos(target.id)).map(recordToPhotoSource);
    setPhotos(loaded);
    if (loaded.length > 0) {
      selectPhotoForEditing(loaded[loaded.length - 1]);
    } else {
      setActivePhotoId(null);
    }
    setStatusMessage(`已切换至项目「${target.name}」`);
  };

  const handleDeleteProject = async (projectId: string) => {
    await mobileProjectStore.deleteProject(projectId);
    const { active, all } = await mobileProjectStore.ensureActiveProject();
    setProjects(all);
    setActiveProject(active);
    const loaded = (await mobileProjectStore.loadProjectPhotos(active.id)).map(recordToPhotoSource);
    setPhotos(loaded);
    setActivePhotoId(loaded[loaded.length - 1]?.id ?? null);
    setStatusMessage(`已删除旧项目，当前为「${active.name}」`);
  };

  const handleUpdateAutoPreset = async (presetId: string | null) => {
    if (!activeProject) return;
    const updated = await mobileProjectStore.updateProjectMeta(activeProject.id, {
      autoPresetId: presetId,
    });
    setActiveProject(updated);
    setProjects(await mobileProjectStore.listProjects());
  };

  const handleSyncRecipeToAll = async () => {
    if (!activeProject) return;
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
    setStatusMessage(`已将当前调色同步至「${activeProject.name}」全部照片`);
  };

  const handleStopLocalWatch = useCallback(() => {
    localImporterRef.current?.stop();
    setWatchStatus(INITIAL_WATCH_STATUS);
    setStatusMessage("已停止本地相机自动导图");
  }, []);

  const handleStartPickerWatch = async (importLatest3: boolean) => {
    const dirHandle = await pickCameraDirectoryHandle();
    localImporterRef.current?.stop();
    const importer = new LocalCameraAutoImporter();
    localImporterRef.current = importer;

    setWatchStatus({
      active: true,
      mode: "directory_picker",
      label: dirHandle.name,
      importedCount: 0,
      lastError: null,
    });

    await importer.startDirectoryHandleWatch(
      dirHandle,
      {
        onNewFile: async (file) => {
          await ingestLocalFile(file, "camera_watch");
          setWatchStatus((prev) => ({
            ...prev,
            importedCount: prev.importedCount + 1,
            lastError: null,
          }));
        },
        onError: (msg) => {
          setWatchStatus((prev) => ({ ...prev, lastError: msg }));
        },
      },
      { importLatestCount: importLatest3 ? 3 : 0, pollMs: 1200 },
    );
    setStatusMessage(`自动导图已开启：正在监听「${dirHandle.name}」`);
  };

  const handleStartNativePathWatch = async (folderPath: string, importLatest3: boolean) => {
    localImporterRef.current?.stop();
    const importer = new LocalCameraAutoImporter();
    localImporterRef.current = importer;

    if (activeProject) {
      await mobileProjectStore.updateProjectMeta(activeProject.id, {
        watchFolderHint: folderPath,
      });
    }

    setWatchStatus({
      active: true,
      mode: "tauri_native",
      label: folderPath,
      importedCount: 0,
      lastError: null,
    });

    await importer.startNativePathWatch(
      folderPath,
      {
        onNewFile: async (file) => {
          await ingestLocalFile(file, "camera_watch");
          setWatchStatus((prev) => ({
            ...prev,
            importedCount: prev.importedCount + 1,
            lastError: null,
          }));
        },
        onError: (msg) => {
          setWatchStatus((prev) => ({ ...prev, lastError: msg }));
        },
      },
      { importLatestCount: importLatest3 ? 3 : 0, pollMs: 1200 },
    );
    setStatusMessage(`原生自动导图已开启：${folderPath}`);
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
        description: `导入参数：${parsed.mappedFields.join(" / ")}`,
        accent: "#10b981",
        backendPreset: "natural_family",
        color: parsed.color,
      };
      setPresets((prev) => [customPreset, ...prev]);
      applyPreset(customPreset);
      setStatusMessage(`已导入 XMP「${parsed.name}」（${parsed.mappedFields.length} 项）`);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : String(err));
    } finally {
      e.target.value = "";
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
    setStatusMessage(`已应用预设「${preset.name}」`);
  }, []);

  const handleClearPreset = useCallback(() => {
    setActivePresetId(null);
    setBackendPreset("natural_family");
    setRecipe(createDefaultColorRecipe());
    setStatusMessage("已切回原图调色基底");
  }, []);

  const handleResetSection = useCallback(
    (section: "light" | "color" | "portrait" | "reshape" | "scene_ai") => {
      if (section === "light") {
        setRecipe((prev) => ({
          ...prev,
          exposure: 0,
          contrast: 0,
          highlights: 0,
          shadows: 0,
          whites: 0,
          blacks: 0,
          vignette: 0,
        }));
        setStatusMessage("已重置光影参数");
      } else if (section === "color") {
        setRecipe((prev) => ({
          ...prev,
          temperature: 0,
          tint: 0,
          vibrance: 0,
          saturation: 0,
          hsl: createEmptyHsl(),
        }));
        setStatusMessage("已重置色彩与 HSL 参数");
      } else if (section === "portrait") {
        if (selectedFaceIndex !== null) {
          setPerFaceOverrides((prev) => {
            const next = { ...prev };
            delete next[selectedFaceIndex];
            return next;
          });
          setStatusMessage(`已重置脸 #${selectedFaceIndex + 1} 独立精修`);
        } else {
          setStrengths(createDefaultPortraitStrengths());
          setStatusMessage("已重置人像美颜参数");
        }
      } else if (section === "reshape") {
        setReshape(createDefaultReshapeStrengths());
        setStatusMessage("已重置五官与身材美型");
      } else if (section === "scene_ai") {
        setSceneAi(createDefaultSceneAiSettings());
        setStatusMessage("已重置 3D 补光与 AI 仿色");
      }
    },
    [selectedFaceIndex],
  );

  const handleResetAll = () => {
    setActivePresetId(null);
    setRecipe(createDefaultColorRecipe());
    setStrengths(createDefaultPortraitStrengths());
    setReshape(createDefaultReshapeStrengths());
    setSceneAi(createDefaultSceneAiSettings());
    setPerFaceOverrides({});
    setSelectedFaceIndex(null);
    setStatusMessage("已重置全部调色与 AI 参数");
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
    setStatusMessage(
      conn.transportMode === "p2p_hole_punch"
        ? `已通过 P2P 打洞连接 ${conn.nodeInfo?.hostname ?? "家庭电脑"}`
        : `已绑定家庭工作站 ${conn.nodeInfo?.hostname ?? ""}`,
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
    setStatusMessage(`已通过 P2P 打洞连接 ${conn.nodeInfo?.hostname ?? "家庭电脑"}`);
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
    setStatusMessage(`已绑定家庭工作站 ${probed.nodeInfo.hostname}`);
  };

  const handleRefreshP2pStatus = async () => {
    const updated = await refreshHomeRigP2pStatus(homeRig);
    setHomeRig(updated);
    setStatusMessage(
      updated.p2pRouteMode === "p2p_direct"
        ? `当前已升级为 UDP P2P 直连 (${updated.latencyMs ?? "-"}ms)`
        : `当前链路：${updated.p2pRouteMode ?? "negotiating"}`,
    );
  };

  const handleDisconnect = () => {
    clearSavedHomeRigConfig();
    tetherWsRef.current?.close();
    void closeP2pTunnel().catch(() => {});
    setActiveTether(null);
    setHomeRig(INITIAL_CONNECTION);
    setComputeSource("offline_local");
    setStatusMessage("已断开家庭电脑并关闭 P2P 隧道，切换回手机端侧离线模式");
  };

  const handleUploadCurrentPhoto = async (forceOriginalRaw = false) => {
    if (!homeRig.connected || !photo?.localFile) {
      throw new Error("请先连接家庭电脑并在相册选择本地照片（含 .ARW 原片）。");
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
    setStatusMessage(
      useFullRaw
        ? `原片已送达家里电脑：${uploaded.filename}`
        : `省流预览已送达家里电脑 (${Math.round(uploadFile.size / 1024)}KB)`,
    );
  };

  const handleBrowseHomeFolder = async (folder: string): Promise<RemoteFolderImage[]> => {
    const res = await inspectHomeFolder(homeRig, folder, false);
    return res.images;
  };

  const handleSelectRemoteImage = async (img: RemoteFolderImage) => {
    appendAndSelectPhoto({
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
    });
    setLiveMonitorOpen(false);
    setComputeSource("home_rig");
    setStatusMessage(`正在从家里电脑加载 ${img.filename}…`);
  };

  const handleStartRemoteTether = async (watchDir: string) => {
    const session = await startHomeTetherSession(homeRig, watchDir, false);
    setActiveTether(session);
    setComputeSource("home_rig");
    setStatusMessage(`电脑热目录跟拍已开启：${session.watch_dir}`);
  };

  const handleStopRemoteTether = async () => {
    if (!activeTether) return;
    await stopHomeTetherSession(homeRig, activeTether.session_id);
    tetherWsRef.current?.close();
    setActiveTether(null);
    setStatusMessage("已停止电脑热目录跟拍");
  };

  const handleRequestHomeRigMode = () => {
    if (!homeRig.connected) {
      setConnectSheetOpen(true);
      return;
    }
    if (photo?.remotePath) {
      setLiveMonitorOpen(false);
      setComputeSource("home_rig");
    } else {
      setConnectSheetOpen(true);
    }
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
      // If user uploaded only a lightweight RAW preview earlier, auto-upgrade to full original RAW for export.
      if (target.localFile && (!exportInputPath || (target.isRaw && !target.uploadedFullRaw))) {
        setStatusMessage(`正在补传原片 ${target.name} 到家里电脑出满血成片…`);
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
        img.onerror = () => reject(new Error(`无法读取 ${target.name}`));
        img.src = target.localPreviewUrl!;
      });
      const blob = await exportOfflineCanvasBlob(img, r, {
        maxEdge: 2400,
        mimeType: "image/jpeg",
        quality: 0.93,
      });
      const stem = target.name.replace(/\.[^.]+$/, "") || "portrait_craft";
      const outName = `${stem}_mobile.jpg`;
      triggerBrowserDownload(blob, outName);
      return outName;
    }
    return null;
  };

  const handleExport = async () => {
    if (!photo || isExporting) return;
    setIsExporting(true);
    try {
      setStatusMessage(
        computeSource === "home_rig" ? "家庭工作站正在渲染全尺寸原图…" : "正在离线导出高清 JPG…",
      );
      const name = await exportOnePhoto(photo);
      if (name) {
        setStatusMessage(`已导出成片：${name}`);
      }
    } catch (err) {
      setStatusMessage(`导出失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsExporting(false);
    }
  };

  const handleBatchExportProject = async () => {
    if (photos.length === 0 || batchExportProgress) return;
    let done = 0;
    try {
      for (let i = 0; i < photos.length; i++) {
        setBatchExportProgress(`${i + 1}/${photos.length}`);
        await exportOnePhoto(photos[i]);
        done += 1;
      }
      setStatusMessage(`批量导出完成：共 ${done} 张成片`);
    } catch (err) {
      setStatusMessage(
        `批量导出在第 ${done + 1} 张中断：${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setBatchExportProgress(null);
    }
  };

  const isAnyWatchActive =
    watchStatus.active || Boolean(activeTether) || sonyUsbStatus.pcRemoteActive;
  const hasFilmstripBar = photos.length > 0 || isAnyWatchActive;
  const showTopUpdateBadge = Boolean(
    updateResult?.updateAvailable &&
      updateResult.latestVersion &&
      updateResult.latestVersion !== dismissedUpdateVer,
  );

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
      <input
        ref={colorRefInputRef}
        type="file"
        accept="image/*"
        className="pc-hidden-input"
        onChange={handleColorMatchRefPicked}
      />

      {/* Safe-area Top Bar */}
      <header className="pc-topbar">
        <button
          type="button"
          className="pc-project-pill"
          onClick={() => setProjectSheetOpen(true)}
          title="切换/新建拍摄项目或开启相机自动导图"
        >
          <FolderOpen size={15} />
          <div className="pc-project-pill-text">
            <strong>{activeProject?.name ?? "默认拍摄项目"}</strong>
            <span>
              {photos.length} 张
              {sonyUsbStatus.pcRemoteActive
                ? " · USB联机中"
                : watchStatus.active
                  ? " · 自动导图中"
                  : ""}
            </span>
          </div>
          {isAnyWatchActive && <span className="pc-watch-dot" />}
          <ChevronDown size={14} />
        </button>

        <div className="pc-top-actions">
          {showTopUpdateBadge && updateResult?.latestVersion && (
            <button
              type="button"
              className="pc-update-pill-btn"
              onClick={() => setUpdateModalOpen(true)}
              title={`发现新版本 v${updateResult.latestVersion}，点击一键更新`}
            >
              <Sparkles size={13} />
              <span>v{updateResult.latestVersion}</span>
            </button>
          )}
          <button
            type="button"
            className={`pc-cam-btn ${liveMonitorOpen || sonyUsbStatus.pcRemoteActive ? "is-live" : ""}`}
            onClick={() => setLiveMonitorOpen((v) => !v)}
            title="索尼 ZV-E10 拍照档 PC 遥控实时取景与自动进片"
          >
            <Camera size={15} />
            <span>相机取景</span>
          </button>
          <button
            type="button"
            className="pc-icon-btn"
            onClick={() => fileInputRef.current?.click()}
            title="打开照片或相机 RAW 原片 (.ARW/.CR3/.NEF/.DNG)"
            aria-label="打开照片或 RAW 原片"
          >
            <ImagePlus size={18} />
          </button>
          <button
            type="button"
            className={`pc-icon-btn ${homeRig.connected ? "is-connected" : ""}`}
            onClick={() => setConnectSheetOpen(true)}
            title="家庭电脑算力与联机设置"
            aria-label="家庭电脑算力设置"
          >
            <Server size={18} />
          </button>
          <button
            type="button"
            className="pc-icon-btn"
            onClick={handleResetAll}
            disabled={!photo && !liveMonitorOpen}
            title="重置全部参数"
            aria-label="重置全部参数"
          >
            <RotateCcw size={17} />
          </button>
          <button
            type="button"
            className="pc-export-btn"
            disabled={!photo || isExporting}
            onClick={handleExport}
          >
            {isExporting ? <Loader2 size={14} className="pc-spin" /> : <Download size={14} />}
            <span>{computeSource === "home_rig" ? "满血导出" : "导出"}</span>
          </button>
        </div>
      </header>

      {/* Main Preview or Live Camera Monitor Stage */}
      <main className="pc-main">
        {liveMonitorOpen ? (
          <MobileLiveMonitorStage
            recipe={recipe}
            activePresetLabel={activePresetLabel}
            sonyUsbStatus={sonyUsbStatus}
            sonyLocalHttpPort={sonyLocalHttpPort}
            sonyImportedCount={sonyImportedCount}
            onConnectSonyUsb={handleConnectSonyUsb}
            onTriggerSonyShutter={handleTriggerSonyShutter}
            onCaptureFrame={handleMonitorCapture}
            onExitMonitor={() => setLiveMonitorOpen(false)}
          />
        ) : (
          <MobileCanvasStage
            photo={photo}
            recipe={recipe}
            computeSource={computeSource}
            homeRig={homeRig}
            remoteHistogram={remoteHistogram}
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
            faceRegions={photo?.faceRegions ?? []}
            selectedFaceIndex={selectedFaceIndex}
            onSelectFace={setSelectedFaceIndex}
            spotHealActive={spotHealActive}
            spotBrushSize={spotBrushSize}
            repairs={sceneAi.repairs}
            onToggleSpotHeal={() => setSpotHealActive((v) => !v)}
            onChangeSpotBrushSize={setSpotBrushSize}
            onAddRepairStroke={handleAddRepairStroke}
            onUndoRepairStroke={handleUndoRepairStroke}
            onPickLocalPhoto={() => fileInputRef.current?.click()}
            onOpenHomeRigSheet={() => setConnectSheetOpen(true)}
            onLoadSamplePortrait={handleLoadSamplePortrait}
          />
        )}

        {/* Compact Collapsible PixCake Filmstrip */}
        {hasFilmstripBar && (
          <div className={`pc-filmstrip-wrap ${filmstripExpanded ? "" : "is-collapsed"}`}>
            {filmstripExpanded ? (
              <div className="pc-filmstrip" aria-label="项目跟拍胶片条">
                <button
                  type="button"
                  className="pc-film-add"
                  onClick={() => fileInputRef.current?.click()}
                  title="导入更多照片或相机 RAW"
                  aria-label="导入更多照片或 RAW"
                >
                  <Plus size={16} />
                </button>
                {isAnyWatchActive && (
                  <button
                    type="button"
                    className="pc-filmstrip-tether"
                    onClick={() => setProjectSheetOpen(true)}
                    title="点击查看自动导图监听状态"
                  >
                    <Radio size={12} />
                    <span>{watchStatus.active ? "进图中" : "跟拍"}</span>
                  </button>
                )}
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
                        <span className="pc-film-placeholder">{item.name.slice(0, 6)}</span>
                      )}
                      {item.isRaw && <span className="pc-thumb-raw">RAW</span>}
                    </button>
                  );
                })}
                <button
                  type="button"
                  className="pc-film-toggle"
                  onClick={() => setFilmstripExpanded(false)}
                  title="收起胶片条"
                  aria-label="收起胶片条"
                >
                  <ChevronDown size={14} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="pc-film-expand-bar"
                onClick={() => setFilmstripExpanded(true)}
              >
                <ChevronUp size={13} />
                <span>展开胶片选片条 ({photos.length} 张)</span>
              </button>
            )}
          </div>
        )}
      </main>

      {/* Bottom Thumb-Friendly PixCake 5-Tab Control Drawer */}
      <MobileBottomControls
        activeTab={activeTab}
        onTabChange={setActiveTab}
        presets={presets}
        activePresetId={activePresetId}
        onApplyPreset={applyPreset}
        onClearPreset={handleClearPreset}
        onImportXmpClick={() => xmpInputRef.current?.click()}
        recipe={recipe}
        onChangeRecipe={setRecipe}
        strengths={displayedStrengths}
        onChangeStrength={handleChangeStrength}
        reshape={displayedReshape}
        onChangeReshape={handleChangeReshape}
        sceneAi={sceneAi}
        onChangeSceneAi={setSceneAi}
        onResetSection={handleResetSection}
        faceRegions={photo?.faceRegions ?? []}
        selectedFaceIndex={selectedFaceIndex}
        onSelectFace={setSelectedFaceIndex}
        onClearSelectedFaceOverrides={handleClearSelectedFaceOverrides}
        onPickColorMatchRef={() => colorRefInputRef.current?.click()}
        isUploadingRef={isUploadingRef}
        computeSource={computeSource}
        homeRigConnected={homeRig.connected}
        onRequestHomeRigMode={handleRequestHomeRigMode}
      />

      {/* Shoot Projects, Local Camera Auto-Import, App Update & Batch Export Sheet */}
      <MobileProjectSheet
        open={projectSheetOpen}
        onClose={() => setProjectSheetOpen(false)}
        projects={projects}
        activeProject={activeProject}
        presets={presets}
        watchStatus={watchStatus}
        sonyUsbStatus={sonyUsbStatus}
        sonyImportedCount={sonyImportedCount}
        onConnectSonyUsb={handleConnectSonyUsb}
        onOpenLiveMonitor={() => setLiveMonitorOpen(true)}
        onCreateProject={handleCreateProject}
        onSwitchProject={handleSwitchProject}
        onDeleteProject={handleDeleteProject}
        onUpdateAutoPreset={handleUpdateAutoPreset}
        onSyncRecipeToAll={handleSyncRecipeToAll}
        onBatchExportProject={handleBatchExportProject}
        batchExportProgress={batchExportProgress}
        onStartPickerWatch={handleStartPickerWatch}
        onStartNativePathWatch={handleStartNativePathWatch}
        onStopLocalWatch={handleStopLocalWatch}
        appVersion={appVersion}
        updateResult={updateResult}
        checkingUpdate={checkingUpdate}
        autoUpdateEnabled={autoUpdateEnabled}
        onToggleAutoUpdate={handleToggleAutoUpdate}
        onCheckUpdateNow={() => void runUpdateCheck(true)}
        onOpenUpdateModal={() => setUpdateModalOpen(true)}
      />

      {/* Automatic App Update & In-App APK Installer Modal */}
      <MobileUpdateModal
        open={updateModalOpen}
        onClose={() => setUpdateModalOpen(false)}
        updateResult={updateResult}
        checking={checkingUpdate}
        onCheckNow={() => void runUpdateCheck(true)}
        onDismissVersion={handleDismissUpdateVersion}
      />

      {/* Home Rig Pairing, Bandwidth Policy, Remote Library & Tether Sheet */}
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
        onSwitchComputeSource={(src) => {
          setComputeSource(src);
          setStatusMessage(
            src === "home_rig" ? "已切换至家庭电脑满血算力" : "已切换回手机端侧 WebGL2 离线",
          );
        }}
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

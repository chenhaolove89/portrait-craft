import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  ChevronDown,
  Download,
  FolderOpen,
  ImagePlus,
  Loader2,
  Radio,
  RotateCcw,
  Server,
} from "lucide-react";
import { HomeRigConnectSheet } from "./components/HomeRigConnectSheet";
import {
  MobileBottomControls,
  type ControlTab,
} from "./components/MobileBottomControls";
import { MobileCanvasStage } from "./components/MobileCanvasStage";
import { MobileLiveMonitorStage } from "./components/MobileLiveMonitorStage";
import { MobileProjectSheet } from "./components/MobileProjectSheet";
import {
  LocalCameraAutoImporter,
  pickCameraDirectoryHandle,
} from "./services/cameraAutoImport";
import {
  buildHomeTetherWsUrl,
  clearSavedHomeRigConfig,
  connectWithPairingCode,
  downloadHomeRigFullExport,
  inspectHomeFolder,
  loadSavedHomeRigConfig,
  probeHomeRig,
  requestHomeRigWebpPreview,
  saveHomeRigConfig,
  startHomeTetherSession,
  stopHomeTetherSession,
  uploadMobilePhotoToHomeRig,
} from "./services/homeRigClient";
import { mobileProjectStore } from "./services/mobileProjectStore";
import { exportOfflineCanvasBlob } from "./services/mobileWebgl";
import {
  isRawFilename,
  loadLocalRawPreviewUrl,
  MOBILE_FILE_ACCEPT,
} from "./services/rawLocalDecoder";
import { MOBILE_BUILTIN_PRESETS, parseLightroomXmp } from "./services/xmpMobile";
import {
  createDefaultColorRecipe,
  createDefaultPortraitStrengths,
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
  type RemoteFolderImage,
  type RemoteTetherSession,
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

/** Generate a lightweight JPEG thumbnail Data URL so IndexedDB project persistence stays fast. */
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
    presetId: rec.presetId,
    backendPreset: rec.backendPreset,
  };
}

export const App: React.FC = () => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const xmpInputRef = useRef<HTMLInputElement | null>(null);
  const remoteDebounceRef = useRef<number | null>(null);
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
  const [presets, setPresets] = useState<MobilePreset[]>(() => [...MOBILE_BUILTIN_PRESETS]);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [backendPreset, setBackendPreset] = useState<string>("natural_family");
  const [activeTab, setActiveTab] = useState<ControlTab>("presets");
  const [computeSource, setComputeSource] = useState<MobileComputeSource>("offline_local");
  const [homeRig, setHomeRig] = useState<HomeRigConnection>(INITIAL_CONNECTION);
  const [connectSheetOpen, setConnectSheetOpen] = useState(false);
  const [remoteHistogram, setRemoteHistogram] = useState<MobileHistogramRgb | null>(null);
  const [isRenderingRemote, setIsRenderingRemote] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Refs for fresh state inside asynchronous camera watch callbacks.
  const activeProjectRef = useRef<MobileProject | null>(activeProject);
  const recipeRef = useRef<MobileColorRecipe>(recipe);
  const strengthsRef = useRef<MobilePortraitStrengths>(strengths);
  const activePresetIdRef = useRef<string | null>(activePresetId);
  const backendPresetRef = useRef<string>(backendPreset);
  const presetsRef = useRef<MobilePreset[]>(presets);

  activeProjectRef.current = activeProject;
  recipeRef.current = recipe;
  strengthsRef.current = strengths;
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

  const resolveProjectDefaultGrading = useCallback(
    (proj: MobileProject | null) => {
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
            presetId: matched.id,
            backendPreset: matched.backendPreset,
          };
        }
      }
      return {
        recipe: recipeRef.current,
        strengths: strengthsRef.current,
        presetId: activePresetIdRef.current,
        backendPreset: backendPresetRef.current,
      };
    },
    [],
  );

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
      if (item.recipe) setRecipe(item.recipe);
      if (item.strengths) setStrengths(item.strengths);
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
        presetId: item.presetId !== undefined ? item.presetId : grading.presetId,
        backendPreset: item.backendPreset ?? grading.backendPreset,
      };
      setPhotos((prev) => [...prev.slice(-59), enriched]);
      setActivePhotoId(enriched.id);
      setRecipe(enriched.recipe!);
      setStrengths(enriched.strengths!);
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

  // Persist per-photo recipe edits into active project (debounced).
  useEffect(() => {
    if (!photo || !activeProject) return;
    setPhotos((prev) =>
      prev.map((item) =>
        item.id === photo.id
          ? { ...item, recipe, strengths, presetId: activePresetId, backendPreset }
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
      presetId: activePresetId,
      backendPreset,
    };
    const projId = activeProject.id;
    saveDebounceRef.current = window.setTimeout(() => {
      persistPhotoRecord(snapPhoto, projId).catch(() => {});
    }, 400);
    return () => {
      if (saveDebounceRef.current !== null) {
        window.clearTimeout(saveDebounceRef.current);
      }
    };
  }, [recipe, strengths, activePresetId, backendPreset]);

  // Try silent reconnect to previously paired home workstation on launch.
  useEffect(() => {
    const saved = loadSavedHomeRigConfig();
    if (!saved) return;
    let cancelled = false;
    probeHomeRig(saved.baseUrl, saved.token)
      .then((res) => {
        if (cancelled) return;
        setHomeRig({
          baseUrl: res.baseUrl,
          token: saved.token,
          connected: true,
          latencyMs: res.latencyMs,
          nodeInfo: res.nodeInfo,
          lastError: null,
        });
      })
      .catch(() => {
        if (cancelled) return;
        setHomeRig({
          ...INITIAL_CONNECTION,
          baseUrl: saved.baseUrl,
          token: saved.token,
          lastError: "家庭电脑当前离线，已自动保持端侧离线模式",
        });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Subscribe to home-rig tether WebSocket for instant camera capture arrival.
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
        if (msg.session) {
          setActiveTether(msg.session);
        }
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
      if (tetherWsRef.current === ws) {
        tetherWsRef.current = null;
      }
    };
  }, [activeTether?.session_id, homeRig.baseUrl, homeRig.token, homeRig.connected, appendAndSelectPhoto]);

  // Debounced home-rig WebP preview sync whenever in home_rig mode with a remotePath.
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
        maxEdge: 1280,
        webpQuality: 82,
      })
        .then((res) => {
          setPhotos((prev) =>
            prev.map((item) =>
              item.remotePath === targetPath
                ? { ...item, remoteAfterUrl: res.after, remoteBeforeUrl: res.before }
                : item,
            ),
          );
          if (res.histogram_rgb) {
            setRemoteHistogram(res.histogram_rgb);
          }
          setStatusMessage(`家庭显卡已同步 · 检测到 ${res.faces} 张人脸`);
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
  }, [liveMonitorOpen, computeSource, homeRig, photo?.remotePath, recipe, strengths, backendPreset]);

  /** Unified local file importer handling both standard JPEG/PNG and offline camera RAW (.ARW/.CR3/.NEF/.DNG). */
  const ingestLocalFile = useCallback(
    async (file: File, origin: "phone_local" | "camera_watch") => {
      const raw = isRawFilename(file.name);
      if (raw) {
        setStatusMessage(`正在离线解析 RAW 原片：${file.name}…`);
        const decoded = await loadLocalRawPreviewUrl(file, file.name);
        appendAndSelectPhoto({
          id: `${origin}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          name: file.name,
          origin,
          localPreviewUrl: decoded.previewUrl,
          localFile: file,
          remotePath: null,
          remoteAfterUrl: null,
          remoteBeforeUrl: null,
          sizeBytes: file.size,
          isRaw: true,
          rawExif: decoded.exif,
        });
        setLiveMonitorOpen(false);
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
        sizeBytes: file.size,
        isRaw: false,
      });
      setLiveMonitorOpen(false);
      setComputeSource("offline_local");
      setStatusMessage(
        origin === "camera_watch"
          ? `相机自动导入：${file.name}`
          : "端侧 WebGL2 离线暗房已就绪",
      );
    },
    [appendAndSelectPhoto],
  );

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
    if (autoPresetId) {
      const preset = presets.find((p) => p.id === autoPresetId);
      if (preset) applyPreset(preset);
    } else {
      setRecipe(createDefaultColorRecipe());
      setStrengths(createDefaultPortraitStrengths());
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
    );
    setPhotos((prev) =>
      prev.map((item) => ({
        ...item,
        recipe,
        strengths,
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

  const handleResetAll = () => {
    setActivePresetId(null);
    setRecipe(createDefaultColorRecipe());
    setStrengths(createDefaultPortraitStrengths());
    setStatusMessage("已重置全部调色与 AI 参数");
  };

  const handleConnectPairingCode = async (code: string) => {
    const conn = await connectWithPairingCode(code);
    saveHomeRigConfig(conn.baseUrl, conn.token);
    setHomeRig(conn);
    setStatusMessage(`已绑定家庭工作站 ${conn.nodeInfo?.hostname ?? ""}`);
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
    });
    setStatusMessage(`已绑定家庭工作站 ${probed.nodeInfo.hostname}`);
  };

  const handleDisconnect = () => {
    clearSavedHomeRigConfig();
    tetherWsRef.current?.close();
    setActiveTether(null);
    setHomeRig(INITIAL_CONNECTION);
    setComputeSource("offline_local");
    setStatusMessage("已断开家庭电脑，切换回手机端侧离线模式");
  };

  const handleUploadCurrentPhoto = async () => {
    if (!homeRig.connected || !photo?.localFile) {
      throw new Error("请先连接家庭电脑并在相册选择本地照片（含 .ARW 原片）。");
    }
    const uploaded = await uploadMobilePhotoToHomeRig(homeRig, photo.localFile);
    setPhotos((prev) =>
      prev.map((item) =>
        item.id === photo.id ? { ...item, remotePath: uploaded.staged_path } : item,
      ),
    );
    setLiveMonitorOpen(false);
    setComputeSource("home_rig");
    setStatusMessage(`原片已送达家里电脑：${uploaded.filename}`);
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

  const handleExport = async () => {
    if (!photo || isExporting) return;
    setIsExporting(true);
    try {
      if (computeSource === "home_rig" && homeRig.connected && photo.remotePath) {
        setStatusMessage("家庭工作站正在渲染全尺寸原图…");
        const exported = await downloadHomeRigFullExport(
          homeRig,
          photo.remotePath,
          recipe,
          strengths,
          { backendPreset, exportFormat: "jpg", exportQuality: 95 },
        );
        triggerBrowserDownload(exported.blob, exported.filename);
        setStatusMessage(`已从家庭工作站下载成片：${exported.filename}`);
      } else if (photo.localPreviewUrl) {
        setStatusMessage("正在手机端侧离线导出高清 JPG…");
        const img = new Image();
        img.crossOrigin = "anonymous";
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error("无法读取当前照片进行离线导出。"));
          img.src = photo.localPreviewUrl!;
        });
        const blob = await exportOfflineCanvasBlob(img, recipe, {
          maxEdge: 2400,
          mimeType: "image/jpeg",
          quality: 0.93,
        });
        const stem = photo.name.replace(/\.[^.]+$/, "") || "portrait_craft";
        triggerBrowserDownload(blob, `${stem}_mobile.jpg`);
        setStatusMessage("离线高清 JPG 已保存到本地下载");
      }
    } catch (err) {
      setStatusMessage(`导出失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsExporting(false);
    }
  };

  const isAnyWatchActive = watchStatus.active || Boolean(activeTether);
  const showFilmstrip = photos.length > 1 || isAnyWatchActive;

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
              {photos.length} 张{watchStatus.active ? " · 自动导图中" : ""}
            </span>
          </div>
          {isAnyWatchActive && <span className="pc-watch-dot" />}
          <ChevronDown size={14} />
        </button>

        <div className="pc-top-actions">
          <button
            type="button"
            className={`pc-cam-btn ${liveMonitorOpen ? "is-live" : ""}`}
            onClick={() => setLiveMonitorOpen((v) => !v)}
            title="索尼 ZV-E10 / UVC 实时取景监视器"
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
            {isExporting ? <Loader2 size={15} className="pc-spin" /> : <Download size={15} />}
            <span>{computeSource === "home_rig" ? "满血导出" : "离线导出"}</span>
          </button>
        </div>
      </header>

      {/* Main Preview or Live Camera Monitor Stage */}
      <main className="pc-main">
        {liveMonitorOpen ? (
          <MobileLiveMonitorStage
            recipe={recipe}
            activePresetLabel={activePresetLabel}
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
            statusMessage={statusMessage}
            onPickLocalPhoto={() => fileInputRef.current?.click()}
            onOpenHomeRigSheet={() => setConnectSheetOpen(true)}
            onLoadSamplePortrait={handleLoadSamplePortrait}
          />
        )}

        {/* Horizontal Filmstrip when multiple shots or auto-import active */}
        {showFilmstrip && (
          <div className="pc-filmstrip" aria-label="项目跟拍胶片条">
            {isAnyWatchActive && (
              <button
                type="button"
                className="pc-filmstrip-tether"
                onClick={() => setProjectSheetOpen(true)}
                title="点击查看自动导图监听状态"
              >
                <Radio size={12} />
                <span>{watchStatus.active ? "自动进图" : "电脑跟拍"}</span>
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
          </div>
        )}
      </main>

      {/* Bottom Thumb-Friendly Control Drawer (also grades Live Monitor at 60fps) */}
      <MobileBottomControls
        activeTab={activeTab}
        onTabChange={setActiveTab}
        presets={presets}
        activePresetId={activePresetId}
        onApplyPreset={applyPreset}
        onImportXmpClick={() => xmpInputRef.current?.click()}
        recipe={recipe}
        onChangeRecipe={setRecipe}
        strengths={strengths}
        onChangeStrength={(key, val) =>
          setStrengths((prev) => ({ ...prev, [key]: val }))
        }
        computeSource={computeSource}
        homeRigConnected={homeRig.connected}
        onRequestHomeRigMode={handleRequestHomeRigMode}
      />

      {/* Shoot Projects & On-Device Camera Auto-Import Sheet */}
      <MobileProjectSheet
        open={projectSheetOpen}
        onClose={() => setProjectSheetOpen(false)}
        projects={projects}
        activeProject={activeProject}
        presets={presets}
        watchStatus={watchStatus}
        onCreateProject={handleCreateProject}
        onSwitchProject={handleSwitchProject}
        onDeleteProject={handleDeleteProject}
        onUpdateAutoPreset={handleUpdateAutoPreset}
        onSyncRecipeToAll={handleSyncRecipeToAll}
        onStartPickerWatch={handleStartPickerWatch}
        onStartNativePathWatch={handleStartNativePathWatch}
        onStopLocalWatch={handleStopLocalWatch}
      />

      {/* Home Rig Pairing, Remote Library & Tether Sheet */}
      <HomeRigConnectSheet
        open={connectSheetOpen}
        onClose={() => setConnectSheetOpen(false)}
        connection={homeRig}
        computeSource={computeSource}
        currentPhoto={photo}
        onConnectPairingCode={handleConnectPairingCode}
        onConnectManual={handleConnectManual}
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

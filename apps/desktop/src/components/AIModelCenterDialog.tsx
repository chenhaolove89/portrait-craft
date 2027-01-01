import { locale, tr } from "../i18n";
import { appleTierNames, modelName, modelText } from "../services/modelText";
import { isTauri } from "@tauri-apps/api/core";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cloud,
  Cpu,
  Download,
  HardDrive,
  Layers,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  EDITOR_CAPABILITY_SLOTS,
  getDownloadableRecommendedModels,
  isModelAvailableInEditor,
  isModelDownloadActive,
  isModelDownloadableForTier,
  modelTotalBytes,
  summarizeModelDownloads,
  summarizeSlotReadiness,
} from "../services/aiModelStatus";
import {
  deleteAIModel,
  downloadAIModel,
  fetchAIModels,
  getNativeBackendStatus,
  installRecommendedPack,
  unloadVramModels,
  updateAccelerationConfig,
  verifyAIModel,
  waitForNativeBackendReady,
} from "../services/client";
import type {
  AccelerationStatus,
  AIModelSpec,
  CapabilitySlot,
  DownloadMirrorMode,
  ExecutionMode,
  HardwareTier,
  ModelPreference,
  PersonalBeautyGRPOStatus,
  TierMode,
  WorkbenchRecipe,
} from "../types/api";
import { CloudGpuCard } from "./CloudGpuCard";
import { PersonalMaxQualityPanel } from "./PersonalMaxQualityPanel";
import { allowPersonalUiFeatures, isCommercialEditionActive } from "../services/edition";

export interface AIModelCenterLoaders {
  fetchModels?: typeof fetchAIModels;
  updateConfig?: typeof updateAccelerationConfig;
  unloadVram?: typeof unloadVramModels;
  downloadModel?: typeof downloadAIModel;
  installRecommended?: typeof installRecommendedPack;
  verifyModel?: typeof verifyAIModel;
  deleteModel?: typeof deleteAIModel;
}

export interface AIModelCenterDialogProps {
  open: boolean;
  onClose: () => void;
  engineStarting?: boolean;
  acceleration?: AccelerationStatus | null;
  onAccelerationChange?: (next: AccelerationStatus) => void;
  onModelsSync?: (models: AIModelSpec[]) => void;
  onNotice?: (message: string) => void;
  photoPath?: string;
  recipe?: WorkbenchRecipe;
  onPersonalEngineChanged?: () => void;
  initialModels?: AIModelSpec[];
  loaders?: AIModelCenterLoaders;
}

type CenterTab = "capabilities" | "settings" | "generative";
type CapabilityFilter = "all" | "applied" | "downloading" | "missing";

interface InlineNotice {
  tone: "info" | "success" | "warn";
  text: string;
}

interface CompletedItem {
  id: string;
  name: string;
  slotTitle: string;
}

const TIER_OPTIONS: ReadonlyArray<{
  value: TierMode;
  code: string;
  label: string;
  hint: string;
}> = [
  { value: "auto", code: "AUTO", get label() { return tr("aiModelCenterDialog.auto"); }, get hint() { return tr("aiModelCenterDialog.matchHardware"); } },
  { value: "lite", code: "T0", get label() { return tr("aiModelCenterDialog.light"); }, get hint() { return tr("aiModelCenterDialog.4GbIntegratedGpuCpu"); } },
  { value: "standard", code: "T1", get label() { return tr("aiModelCenterDialog.standard"); }, get hint() { return tr("aiModelCenterDialog.46GbVram"); } },
  { value: "pro", code: "T2", get label() { return tr("aiModelCenterDialog.pro8Gb"); }, get hint() { return tr("aiModelCenterDialog.8GbGpuRtx20804060"); } },
  { value: "pro_max", code: "T3", get label() { return tr("aiModelCenterDialog.proPlus12Gb"); }, get hint() { return tr("aiModelCenterDialog.12GbGpuRtx30604070"); } },
  { value: "ultra", code: "T4", get label() { return tr("aiModelCenterDialog.ultra1624Gb"); }, get hint() { return tr("aiModelCenterDialog.1624GbLocalOrCloud"); } },
  { value: "cloud_studio", code: "T5", get label() { return tr("aiModelCenterDialog.cloudStudio"); }, get hint() { return tr("aiModelCenterDialog.4048GbGpuA10040g"); } },
  { value: "cloud_flagship", code: "T6", get label() { return tr("aiModelCenterDialog.cloudUltra"); }, get hint() { return tr("aiModelCenterDialog.8096GbGpuColabG4"); } },
];

const EXECUTION_MODE_OPTIONS: ReadonlyArray<{
  value: ExecutionMode;
  code: string;
  label: string;
  hint: string;
}> = [
  { value: "serial", code: "SERIAL", get label() { return tr("aiModelCenterDialog.sequential"); }, get hint() { return tr("aiModelCenterDialog.defaultOneHeavyModelAtA"); } },
  { value: "auto", code: "AUTO", get label() { return tr("aiModelCenterDialog.adaptive"); }, get hint() { return tr("aiModelCenterDialog.unloadToStayWithinTierLimits"); } },
  { value: "resident", code: "RESIDENT", get label() { return tr("aiModelCenterDialog.keepLoaded"); }, get hint() { return tr("aiModelCenterDialog.reduceRepeatedLoading"); } },
];

const MODEL_PREFERENCES: ReadonlyArray<{ value: ModelPreference; label: string }> = [
  { value: "quality", get label() { return tr("aiModelCenterDialog.qualityFirst"); } },
  { value: "efficiency", get label() { return tr("aiModelCenterDialog.speedFirst"); } },
];

const MIRROR_OPTIONS: ReadonlyArray<{
  value: DownloadMirrorMode;
  code: string;
  label: string;
  hint: string;
}> = [
  { value: "auto", code: "AUTO", get label() { return tr("aiModelCenterDialog.autoFallback"); }, get hint() { return tr("aiModelCenterDialog.useParallelChunksAndSwitchTo"); } },
  { value: "hf_mirror", code: "CN", get label() { return tr("aiModelCenterDialog.chinaMirrorFirst"); }, get hint() { return tr("aiModelCenterDialog.parallelDownloadsViaHfMirrorCom"); } },
  { value: "official", code: "HF", get label() { return tr("aiModelCenterDialog.huggingFace"); }, get hint() { return tr("aiModelCenterDialog.officialSourceOnly"); } },
];

const SLOT_ORDER = EDITOR_CAPABILITY_SLOTS;
const availableInEditor = isModelAvailableInEditor;

const SLOT_META: Record<CapabilitySlot, { title: string; subtitle: string; fallback: string }> = {
  matte: {
    get title() { return tr("aiModelCenterDialog.birefnetHairMatting"); },
    get subtitle() { return tr("aiModelCenterDialog.detailedAlphaMattesAndHairSeparation"); },
    fallback: "MediaPipe v3",
  },
  face_parsing: {
    get title() { return tr("aiModelCenterDialog.faceAndHairlineParsing"); },
    get subtitle() { return tr("aiModelCenterDialog.19RegionsIncludingSkinHairlineGlasses"); },
    fallback: "SCHP ATR-18 / FaceMesh",
  },
  human_parsing: {
    get title() { return tr("aiModelCenterDialog.schpAtr18BodyParsing"); },
    get subtitle() { return tr("aiModelCenterDialog.separateClothesShoesLimbsAndHair"); },
    get fallback() { return tr("aiModelCenterDialog.mediapipe6ClassSegmentation"); },
  },
  face_detector: {
    get title() { return tr("aiModelCenterDialog.yunetMultiScaleDetection"); },
    get subtitle() { return tr("aiModelCenterDialog.findSmallAndMissedFacesIn"); },
    get fallback() { return tr("aiModelCenterDialog.fullImageFacemesh"); },
  },
  demographics: {
    get title() { return tr("aiModelCenterDialog.fairfaceVitAgeAndGenderSafeguards"); },
    get subtitle() { return tr("aiModelCenterDialog.adaptEditsForChildrenSeniorsAnd"); },
    get fallback() { return tr("aiModelCenterDialog.anatomicalEstimation"); },
  },
  scene_parsing: {
    get title() { return tr("aiModelCenterDialog.upernetConvnextAde20kSegmentation"); },
    get subtitle() { return tr("aiModelCenterDialog.150ClassesSeparateSkyFromSigns"); },
    get fallback() { return tr("aiModelCenterDialog.skyByDepthAndColor"); },
  },
  depth: {
    get title() { return tr("aiModelCenterDialog.depthAnything3V2DepthOf"); },
    get subtitle() { return tr("aiModelCenterDialog.opticalBokehWithContinuousDepthAnd"); },
    get fallback() { return tr("aiModelCenterDialog.2dBlurWithForegroundProtection"); },
  },
  inpaint: {
    get title() { return tr("aiModelCenterDialog.lamaMiGanInpainting"); },
    get subtitle() { return tr("aiModelCenterDialog.removePeopleAndDistractionsLocally"); },
    get fallback() { return tr("aiModelCenterDialog.installARemovalModel"); },
  },
  relight: {
    get title() { return tr("aiModelCenterDialog.metric3dV2NormalBasedRelighting"); },
    get subtitle() { return tr("aiModelCenterDialog.reconstructFaceAndBodyNormalsWhile"); },
    get fallback() { return tr("aiModelCenterDialog.depthBasedRelighting"); },
  },
  restore: {
    get title() { return tr("aiModelCenterDialog.scunetNafnetDenoiseAndDeblur"); },
    get subtitle() { return tr("aiModelCenterDialog.tiledProcessingPreservesTexture"); },
    get fallback() { return tr("aiModelCenterDialog.guidedDetailPreservingDenoise"); },
  },
  face_restore: {
    get title() { return tr("aiModelCenterDialog.codeformerFaceRestoration"); },
    get subtitle() { return tr("aiModelCenterDialog.recoverBlurryFacesExtendedUsesCodeformer"); },
    get fallback() { return tr("aiModelCenterDialog.gentleEdgeRecovery"); },
  },
  face_embed: {
    get title() { return tr("aiModelCenterDialog.identityCheck"); },
    get subtitle() { return tr("aiModelCenterDialog.keepFacialFeaturesConsistent"); },
    get fallback() { return tr("aiModelCenterDialog.facialGeometryCheck"); },
  },
  body_pose: {
    get title() { return tr("aiModelCenterDialog.bodyPose"); },
    get subtitle() { return tr("aiModelCenterDialog.shapeWith33MediapipePoseLandmarks"); },
    fallback: "MediaPipe Pose Full",
  },
  interactive_seg: {
    get title() { return tr("aiModelCenterDialog.sam21InteractiveSelection"); },
    get subtitle() { return tr("aiModelCenterDialog.segmentWithAClickOrBox"); },
    get fallback() { return tr("aiModelCenterDialog.edgeAwareBrushSelection"); },
  },
  generative_retouch: {
    get title() { return tr("aiModelCenterDialog.generativeRetouch"); },
    get subtitle() { return tr("aiModelCenterDialog.defaultsToNondestructiveThreeBandSkin"); },
    get fallback() { return tr("aiModelCenterDialog.threeBandRetouchEngine"); },
  },
  generative_edit: {
    get title() { return tr("aiModelCenterDialog.qwenImageEdit2511PromptEditing"); },
    get subtitle() { return tr("aiModelCenterDialog.20bMultiImageIdentityPreservation16"); },
    get fallback() { return tr("aiModelCenterDialog.nondestructiveLocalEdits"); },
  },
  generative_relight: {
    get title() { return tr("aiModelCenterDialog.generativeStudioRelighting"); },
    get subtitle() { return tr("aiModelCenterDialog.defaultsToPhysicalLightingWithMetric3d"); },
    get fallback() { return tr("aiModelCenterDialog.metric3dV2PhysicalLighting"); },
  },
  neural_color_match: {
    get title() { return tr("aiModelCenterDialog.neural3dLutToneTransfer"); },
    get subtitle() { return tr("aiModelCenterDialog.matchTonesWithHistogramsAnd3d"); },
    get fallback() { return tr("aiModelCenterDialog.builtIn3dLutMatching"); },
  },
  culling_iq: {
    get title() { return tr("aiModelCenterDialog.siglip2CullingAndClustering"); },
    get subtitle() { return tr("aiModelCenterDialog.detectDuplicatesGroupScenesAndSearch"); },
    get fallback() { return tr("aiModelCenterDialog.sharpnessAndBlinkChecks"); },
  },
  vlm_agent: {
    get title() { return tr("aiModelCenterDialog.gemma4Qwen3VlEditingAssistant"); },
    get subtitle() { return tr("aiModelCenterDialog.analyzeImagesAndPlanAdjustmentsFrom"); },
    get fallback() { return tr("aiModelCenterDialog.builtInDiagnosticRules"); },
  },
};

const TIER_BADGE_LABELS: Record<HardwareTier, string> = {
  get lite() { return tr("aiModelCenterDialog.t0Light"); },
  get standard() { return tr("aiModelCenterDialog.t1Standard"); },
  get pro() { return tr("aiModelCenterDialog.t2Pro8g"); },
  get pro_max() { return tr("aiModelCenterDialog.t3Plus12g"); },
  get ultra() { return tr("aiModelCenterDialog.t4Ultra1624g"); },
  get cloud_studio() { return tr("aiModelCenterDialog.t5Cloud4048g"); },
  get cloud_flagship() { return tr("aiModelCenterDialog.t6Cloud8096g"); },
};

const APPLE_SESSION_LABELS: Record<string, string> = {
  MLXExecutionProvider: "MLX · Metal",
  CoreMLExecutionProvider: "Core ML",
  CPUExecutionProvider: "CPU",
};

const BACKEND_LABELS: Record<string, string> = {
  cuda: "NVIDIA CUDA",
  directml: "DirectML GPU",
  coreml: "Apple Silicon",
  get cpu() { return tr("aiModelCenterDialog.cpuInference"); },
};

const MIRROR_SHORT_LABELS: Record<DownloadMirrorMode, string> = {
  get auto() { return tr("aiModelCenterDialog.autoSource"); },
  get hf_mirror() { return tr("aiModelCenterDialog.chinaMirror"); },
  get official() { return tr("aiModelCenterDialog.official"); },
};

function formatMb(mb: number): string {
  if (mb > 0 && mb < 1) {
    return `${Math.round(mb * 1024)} KB`;
  }
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(1)} GB`;
  }
  return `${Math.round(mb)} MB`;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  return formatMb(bytes / (1024 * 1024));
}

function formatSpeed(bytesPerSec?: number | null): string | null {
  if (!bytesPerSec || bytesPerSec <= 0) return null;
  if (bytesPerSec >= 1024 * 1024) {
    return `${(bytesPerSec / (1024 * 1024)).toFixed(1)} MB/s`;
  }
  return `${Math.max(1, Math.round(bytesPerSec / 1024))} KB/s`;
}

function formatEta(seconds?: number | null): string | null {
  if (!seconds || seconds <= 0 || !Number.isFinite(seconds)) return null;
  const rounded = Math.max(1, Math.round(seconds));
  if (rounded < 60) return tr("aiModelCenterDialog.sLeft", { rounded });
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins < 60) {
    return secs > 0 ? tr("aiModelCenterDialog.minSLeft", { mins, secs }) : tr("aiModelCenterDialog.minLeft", { mins });
  }
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? tr("aiModelCenterDialog.hMinLeft", { hrs, remMins }) : tr("aiModelCenterDialog.hLeft", { hrs });
}

const appleMemory: Partial<Record<HardwareTier, number>> = {
  lite: 8, standard: 12, pro: 16, pro_max: 24, ultra: 32,
};

function tierName(tier: HardwareTier, apple: boolean) {
  const choice = TIER_OPTIONS.find(item => item.value === tier);
  if (!choice || !apple || !appleMemory[tier]) return TIER_BADGE_LABELS[tier];
  return tr("aiModelCenterDialog.localTier", { code: choice.code, title: appleTierNames[tier] });
}

function summarizeDownloadError(raw: string | null | undefined): string {
  if (!raw) return tr("aiModelCenterDialog.networkError");
  const lower = raw.toLowerCase();
  if (lower.includes("timeout") || lower.includes("timed out")) {
    return tr("aiModelCenterDialog.timedOutTryHfMirrorCom");
  }
  if (lower.includes("connect") || lower.includes("dns") || lower.includes("reset") || lower.includes("eof")) {
    return tr("aiModelCenterDialog.downloadInterruptedRetryOrSwitchMirrors");
  }
  if (lower.includes("sha-256")) {
    return tr("aiModelCenterDialog.integrityCheckFailedDownloadAgain");
  }
  if (raw.length > 90) {
    return `${raw.slice(0, 88)}…`;
  }
  return raw;
}

function formatEngineConnectionError(err: unknown): string {
  const raw = err instanceof Error ? err.message : "";
  const lower = raw.toLowerCase();
  if (
    !raw ||
    lower.includes("failed to fetch") ||
    lower.includes("networkerror") ||
    lower.includes("load failed") ||
    lower.includes("fetch failed")
  ) {
    return tr("aiModelCenterDialog.aiEngineStartingRetryingAutomaticallyYou");
  }
  return raw;
}

export function AIModelCenterDialog({
  open,
  onClose,
  engineStarting = false,
  acceleration: externalAcceleration = null,
  onAccelerationChange,
  onModelsSync,
  onNotice,
  photoPath = "",
  onPersonalEngineChanged,
  initialModels = [],
  loaders,
}: AIModelCenterDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [models, setModels] = useState<AIModelSpec[]>(() => initialModels.filter(availableInEditor));
  const [personalBeautyGRPO, setPersonalBeautyGRPO] = useState<PersonalBeautyGRPOStatus>();
  const [acceleration, setAcceleration] = useState<AccelerationStatus | null>(externalAcceleration);
  const [loading, setLoading] = useState(false);
  const [waitingForEngine, setWaitingForEngine] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [inlineNotice, setInlineNotice] = useState<InlineNotice | null>(null);
  const [activeTab, setActiveTab] = useState<CenterTab>("capabilities");
  const [capFilter, setCapFilter] = useState<CapabilityFilter>("all");
  const [slotFilter, setSlotFilter] = useState<"all" | CapabilitySlot>("all");
  const [expandedSlot, setExpandedSlot] = useState<CapabilitySlot | null>(null);
  const [verifiedMap, setVerifiedMap] = useState<Record<string, boolean>>({});
  const [personalCloudSyncVersion, setPersonalCloudSyncVersion] = useState(0);
  const [cloudCardSyncVersion, setCloudCardSyncVersion] = useState(0);
  const [recentlyCompleted, setRecentlyCompleted] = useState<CompletedItem[]>([]);
  const [downloadDetailsOpen, setDownloadDetailsOpen] = useState<boolean | null>(null);
  const [pendingDeleteKey, setPendingDeleteKey] = useState<string | null>(null);

  const prevActiveIdsRef = useRef<Set<string>>(new Set());
  const prevFailedIdsRef = useRef<Set<string>>(new Set());
  const refreshSeqRef = useRef(0);
  const manualRefreshSeqRef = useRef(0);
  const actionSeqRef = useRef(0);
  const pressedOutsideRef = useRef(false);
  const openRef = useRef(open);
  openRef.current = open;
  const lastAppliedExternalAccelRef = useRef<AccelerationStatus | null>(externalAcceleration);
  const callbacksRef = useRef({
    onModelsSync,
    onAccelerationChange,
    onNotice,
  });
  callbacksRef.current = {
    onModelsSync,
    onAccelerationChange,
    onNotice,
  };

  const api = useMemo(
    () => ({
      fetchModels: loaders?.fetchModels ?? fetchAIModels,
      updateConfig: loaders?.updateConfig ?? updateAccelerationConfig,
      unloadVram: loaders?.unloadVram ?? unloadVramModels,
      downloadModel: loaders?.downloadModel ?? downloadAIModel,
      installRecommended: loaders?.installRecommended ?? installRecommendedPack,
      verifyModel: loaders?.verifyModel ?? verifyAIModel,
      deleteModel: loaders?.deleteModel ?? deleteAIModel,
    }),
    [loaders],
  );

  const emitNotice = useCallback((tone: InlineNotice["tone"], text: string) => {
    setInlineNotice({ tone, text });
    callbacksRef.current.onNotice?.(text);
  }, []);

  useEffect(() => {
    if (!externalAcceleration) return;
    if (externalAcceleration === lastAppliedExternalAccelRef.current) return;
    if (busyAction !== null || loading || waitingForEngine) return;
    lastAppliedExternalAccelRef.current = externalAcceleration;
    setAcceleration(externalAcceleration);
  }, [externalAcceleration, busyAction, loading, waitingForEngine]);

  const applyModelsUpdate = useCallback(
    (allModels: AIModelSpec[]) => {
      const nextModels = allModels.filter(availableInEditor);
      const prevActive = prevActiveIdsRef.current;
      const prevFailed = prevFailedIdsRef.current;
      const nextActive = new Set<string>();
      const nextFailed = new Set<string>();
      const newlyCompleted: CompletedItem[] = [];
      const newlyFailed: AIModelSpec[] = [];

      for (const m of nextModels) {
        if (isModelDownloadActive(m)) {
          nextActive.add(m.id);
        } else if (prevActive.has(m.id) && m.installed) {
          newlyCompleted.push({
            id: m.id,
            name: modelName(m),
            slotTitle: SLOT_META[m.slot]?.title ?? m.slot,
          });
        }
        if (m.download?.status === "failed" && !m.installed) {
          nextFailed.add(m.id);
          if (!prevFailed.has(m.id) && prevActive.has(m.id)) {
            newlyFailed.push(m);
          }
        }
      }

      prevActiveIdsRef.current = nextActive;
      prevFailedIdsRef.current = nextFailed;

      setModels(nextModels);
      callbacksRef.current.onModelsSync?.(nextModels);

      if (newlyCompleted.length > 0) {
        setRecentlyCompleted((prev) => {
          const existing = new Set(prev.map((item) => item.id));
          return [...prev, ...newlyCompleted.filter((item) => !existing.has(item.id))];
        });
        const label =
          newlyCompleted.length === 1
            ? tr("aiModelCenterDialog.installedAndActive", { slotTitle: newlyCompleted[0].slotTitle })
            : tr("aiModelCenterDialog.andOthersInstalledActive", { slotTitle: newlyCompleted[0].slotTitle, count: newlyCompleted.length });
        emitNotice("success", label);
      } else if (newlyFailed.length > 0) {
        emitNotice(
          "warn",
          tr("aiModelCenterDialog.failedSwitchMirrorsAboveAndRetry", { modelName: modelName(newlyFailed[0]) }),
        );
      }
    },
    [emitNotice],
  );

  const refresh = useCallback(
    async (silent = false) => {
      const seq = ++refreshSeqRef.current;
      const manualSeq = silent ? manualRefreshSeqRef.current : ++manualRefreshSeqRef.current;
      if (!silent) setLoading(true);
      try {
        if (!silent && !loaders?.fetchModels && isTauri()) {
          const nativeStatus = await getNativeBackendStatus();
          if (!openRef.current || refreshSeqRef.current !== seq) return;
          const booting = Boolean(
            nativeStatus &&
              (nativeStatus.starting ||
                ((nativeStatus.auto_started || nativeStatus.managed_running) &&
                  !nativeStatus.reachable)),
          );
          if (booting) {
            setError(null);
            setWaitingForEngine(true);
            const ready = await waitForNativeBackendReady({ timeoutMs: 90000 });
            if (!openRef.current || refreshSeqRef.current !== seq) return;
            setWaitingForEngine(false);
            if (!ready) {
              setError(tr("aiModelCenterDialog.engineStartupTimedOutRefreshAt"));
              return;
            }
          }
        }

        const data = await api.fetchModels();
        if (!openRef.current || refreshSeqRef.current !== seq) return;
        applyModelsUpdate(data.models);
        setPersonalBeautyGRPO(data.personal_beautygrpo);
        setAcceleration(data.acceleration);
        callbacksRef.current.onAccelerationChange?.(data.acceleration);
        setWaitingForEngine(false);
        setError(null);
      } catch (err) {
        if (!openRef.current || refreshSeqRef.current !== seq) return;
        if (!silent && !loaders?.fetchModels && isTauri()) {
          const nativeStatus = await getNativeBackendStatus();
          if (!openRef.current || refreshSeqRef.current !== seq) return;
          const stillBooting = Boolean(
            nativeStatus &&
              (nativeStatus.starting ||
                ((nativeStatus.auto_started || nativeStatus.managed_running) &&
                  !nativeStatus.reachable)),
          );
          if (stillBooting) {
            setError(null);
            setWaitingForEngine(true);
            const ready = await waitForNativeBackendReady({ timeoutMs: 90000 });
            if (!openRef.current || refreshSeqRef.current !== seq) return;
            setWaitingForEngine(false);
            if (ready) {
              try {
                const retryData = await api.fetchModels();
                if (!openRef.current || refreshSeqRef.current !== seq) return;
                applyModelsUpdate(retryData.models);
                setPersonalBeautyGRPO(retryData.personal_beautygrpo);
                setAcceleration(retryData.acceleration);
                callbacksRef.current.onAccelerationChange?.(retryData.acceleration);
                setError(null);
                return;
              } catch (retryErr) {
                if (!openRef.current || refreshSeqRef.current !== seq) return;
                setError(formatEngineConnectionError(retryErr));
                return;
              }
            }
          }
        }
        setWaitingForEngine(false);
        setError(formatEngineConnectionError(err));
      } finally {
        if (!silent && manualRefreshSeqRef.current === manualSeq) {
          setLoading(false);
        }
      }
    },
    [api, applyModelsUpdate, loaders?.fetchModels],
  );

  useEffect(() => {
    if (!open) {
      refreshSeqRef.current += 1;
      manualRefreshSeqRef.current += 1;
      actionSeqRef.current += 1;
      setLoading(false);
      setWaitingForEngine(false);
      setBusyAction(null);
      setPendingDeleteKey(null);
      const node = dialogRef.current;
      if (node?.open) node.close();
      return;
    }
    const node = dialogRef.current;
    if (!node) return;
    if (!node.open) {
      try {
        node.showModal();
      } catch {
        node.setAttribute("open", "true");
      }
      void refresh();
    }
  }, [open, refresh]);

  // If the shell finishes starting the engine while the dialog is open, auto-refresh immediately.
  const prevEngineStartingRef = useRef(engineStarting);
  useEffect(() => {
    const wasStarting = prevEngineStartingRef.current;
    prevEngineStartingRef.current = engineStarting;
    if (open && wasStarting && !engineStarting && models.length === 0) {
      void refresh();
    }
  }, [engineStarting, models.length, open, refresh]);

  // Gentle background auto-retry if the dialog opened before the backend finished binding port 8765.
  useEffect(() => {
    if (!open || !error || waitingForEngine || models.length > 0) return undefined;
    let cancelled = false;
    let attempts = 0;
    let timer: number | null = null;
    const schedule = () => {
      if (cancelled || attempts >= 15) return;
      timer = window.setTimeout(async () => {
        if (cancelled) return;
        attempts += 1;
        await refresh(true);
        schedule();
      }, 1500);
    };
    schedule();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [open, error, waitingForEngine, models.length, refresh]);

  const downloadSummary = useMemo(() => summarizeModelDownloads(models), [models]);
  const hasActiveDownloads = downloadSummary.activeCount > 0;

  useEffect(() => {
    if (!open || !hasActiveDownloads) return undefined;
    let cancelled = false;
    let timer: number | null = null;
    const schedule = () => {
      if (cancelled) return;
      timer = window.setTimeout(async () => {
        if (cancelled) return;
        await refresh(true);
        schedule();
      }, 700);
    };
    schedule();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [open, hasActiveDownloads, refresh]);

  const activeAccel = acceleration ?? externalAcceleration;
  const hw = activeAccel?.hardware;
  const apple = hw?.gpu.vendor === "apple";
  const appleSerial = apple && hw.ram_total_mb < 24576;
  const tierBadge = (tier: HardwareTier) =>
    tierName(tier, apple);
  const pool = activeAccel?.pool;
  const slots = activeAccel?.slots;
  const effectiveTier = hw?.effective_tier;

  const downloadableRecommended = useMemo(
    () => getDownloadableRecommendedModels(models, effectiveTier),
    [models, effectiveTier],
  );

  const missingRecommendedModels = useMemo(
    () => downloadableRecommended.filter((m) => !m.installed),
    [downloadableRecommended],
  );

  const missingNotDownloadingModels = useMemo(
    () => missingRecommendedModels.filter((m) => !isModelDownloadActive(m)),
    [missingRecommendedModels],
  );

  const missingTotalBytes = useMemo(
    () => missingNotDownloadingModels.reduce((sum, m) => sum + modelTotalBytes(m), 0),
    [missingNotDownloadingModels],
  );

  const readiness = useMemo(
    () => summarizeSlotReadiness(SLOT_ORDER, slots, models, effectiveTier),
    [slots, models, effectiveTier],
  );

  useEffect(() => {
    if (capFilter === "downloading" && readiness.downloadingCoreCount === 0) {
      setCapFilter("all");
    }
  }, [capFilter, readiness.downloadingCoreCount]);

  const modelsById = useMemo(() => {
    const map = new Map<string, AIModelSpec>();
    for (const m of models) map.set(m.id, m);
    return map;
  }, [models]);

  const filteredModels = useMemo(
    () => (slotFilter === "all" ? models : models.filter((m) => m.slot === slotFilter)),
    [models, slotFilter],
  );

  const visibleCoreSlots = useMemo(() => {
    if (!slots) return [];
    return readiness.coreSlots.filter((slot) => {
      const state = slots[slot];
      if (!state) return false;
      const slotModels = models.filter((m) => m.slot === slot);
      const isDownloading = slotModels.some(isModelDownloadActive);
      if (capFilter === "applied") return state.installed;
      if (capFilter === "downloading") return isDownloading;
      if (capFilter === "missing") return !state.installed && !isDownloading;
      return true;
    });
  }, [readiness.coreSlots, slots, models, capFilter]);

  const modelPreference = activeAccel?.runtime_config.model_preference ?? "quality";
  const executionMode = appleSerial ? "serial" : activeAccel?.runtime_config.execution_mode ?? "serial";
  const commercialOnlyLocked =
    isCommercialEditionActive() || Boolean(activeAccel?.compliance?.commercial_only_locked);
  const commercialOnly = commercialOnlyLocked || (activeAccel?.runtime_config.commercial_only ?? false);
  const showPersonalTracks = allowPersonalUiFeatures() && !commercialOnlyLocked;
  const downloadMirror = activeAccel?.runtime_config.download_mirror ?? "auto";

  const runBusyAction = async (
    actionKey: string,
    task: (isCurrent: () => boolean) => Promise<void>,
    fallbackError: string,
  ) => {
    const seq = ++actionSeqRef.current;
    const isCurrent = () => openRef.current && actionSeqRef.current === seq;
    setBusyAction(actionKey);
    setError(null);
    try {
      await task(isCurrent);
    } catch (err) {
      if (isCurrent()) {
        setError(err instanceof Error ? err.message : fallbackError);
      }
    } finally {
      if (actionSeqRef.current === seq) {
        setBusyAction(null);
      }
    }
  };

  const handleTierChange = async (tierOverride: TierMode) => {
    await runBusyAction(
      `tier:${tierOverride}`,
      async (isCurrent) => {
        const next = await api.updateConfig({ tier_override: tierOverride });
        if (!isCurrent()) return;
        refreshSeqRef.current += 1;
        setAcceleration(next);
        onAccelerationChange?.(next);
        await refresh(true);
        if (!isCurrent()) return;
        emitNotice(
          "success",
          tierOverride === "auto"
            ? tr("aiModelCenterDialog.autoTier", { tierBadge: tierBadge(next.hardware.effective_tier) })
            : tr("aiModelCenterDialog.switchedToTier", { tierBadge: tierBadge(next.hardware.effective_tier) }),
        );
      },
      tr("aiModelCenterDialog.couldNotChangeTier"),
    );
  };

  const handleModelPreferenceChange = async (preference: ModelPreference) => {
    if (modelPreference === preference) return;
    await runBusyAction(
      `preference:${preference}`,
      async (isCurrent) => {
        const next = await api.updateConfig({ model_preference: preference });
        if (!isCurrent()) return;
        refreshSeqRef.current += 1;
        setAcceleration(next);
        onAccelerationChange?.(next);
        await refresh(true);
        if (!isCurrent()) return;
        emitNotice("success", tr("aiModelCenterDialog.switchedTo", { value: preference === "quality" ? tr("aiModelCenterDialog.qualityFirst") : tr("aiModelCenterDialog.speedFirst") }));
      },
      tr("aiModelCenterDialog.couldNotChangeModelPreference"),
    );
  };

  const handleExecutionModeChange = async (mode: ExecutionMode) => {
    if (executionMode === mode) return;
    await runBusyAction(
      `exec:${mode}`,
      async (isCurrent) => {
        const next = await api.updateConfig({ execution_mode: mode });
        if (!isCurrent()) return;
        refreshSeqRef.current += 1;
        setAcceleration(next);
        onAccelerationChange?.(next);
        await refresh(true);
        if (!isCurrent()) return;
        const picked = EXECUTION_MODE_OPTIONS.find((item) => item.value === mode);
        emitNotice("success", tr("aiModelCenterDialog.nowUsing", { mode: picked?.label ?? mode }));
      },
      apple ? tr("aiModelCenterDialog.couldNotChangeMemoryPolicy") : tr("aiModelCenterDialog.couldNotChangeVramPolicy"),
    );
  };

  const handleLicensePolicyChange = async (nextCommercialOnly: boolean) => {
    await runBusyAction(
      `license:${nextCommercialOnly ? "commercial" : "all"}`,
      async (isCurrent) => {
        const next = await api.updateConfig({ commercial_only: nextCommercialOnly });
        if (!isCurrent()) return;
        refreshSeqRef.current += 1;
        setAcceleration(next);
        onAccelerationChange?.(next);
        await refresh(true);
        if (!isCurrent()) return;
        emitNotice(
          "info",
          nextCommercialOnly
            ? tr("aiModelCenterDialog.commercialSafeWeightsOnlyMitApache")
            : tr("aiModelCenterDialog.extendedWeightsEnabledForPersonalNoncommercial"),
        );
      },
      tr("aiModelCenterDialog.couldNotChangeLicensePolicy"),
    );
  };

  const handleMirrorChange = async (mirrorMode: DownloadMirrorMode) => {
    await runBusyAction(
      `mirror:${mirrorMode}`,
      async (isCurrent) => {
        const next = await api.updateConfig({ download_mirror: mirrorMode });
        if (!isCurrent()) return;
        refreshSeqRef.current += 1;
        setAcceleration(next);
        onAccelerationChange?.(next);
        const picked = MIRROR_OPTIONS.find((item) => item.value === mirrorMode);
        emitNotice(
          "success",
          hasActiveDownloads
            ? tr("aiModelCenterDialog.sourceChangedToActiveDownloadsWill", { mirrorMode: picked?.label ?? mirrorMode })
            : tr("aiModelCenterDialog.downloadSource", { mirrorMode: picked?.label ?? mirrorMode }),
        );
      },
      tr("aiModelCenterDialog.couldNotChangeDownloadSource"),
    );
  };

  const handleSlotOverride = async (slot: CapabilitySlot, modelId: string | null) => {
    await runBusyAction(
      `slot:${slot}`,
      async (isCurrent) => {
        const next = await api.updateConfig({
          slot_overrides: { [slot]: modelId },
        });
        if (!isCurrent()) return;
        refreshSeqRef.current += 1;
        setAcceleration(next);
        onAccelerationChange?.(next);
        await refresh(true);
        if (!isCurrent()) return;
        const slotName = SLOT_META[slot]?.title ?? slot;
        const pickedModel = modelId ? modelText(modelId)?.name ?? modelsById.get(modelId)?.name ?? modelId : tr("aiModelCenterDialog.autoByTier");
        emitNotice("success", tr("aiModelCenterDialog.nowUses", { slotName, pickedModel }));
      },
      tr("aiModelCenterDialog.couldNotSwitchSlotModel"),
    );
  };

  const handleUnloadAll = async () => {
    await runBusyAction(
      "unload",
      async (isCurrent) => {
        const res = await api.unloadVram();
        if (!isCurrent()) return;
        await refresh(true);
        if (!isCurrent()) return;
        emitNotice(
          "info",
          res.unloaded > 0 ? tr("aiModelCenterDialog.unloadedModels", { unloaded: res.unloaded }) : tr("aiModelCenterDialog.noModelsLoaded"),
        );
      },
      apple ? tr("aiModelCenterDialog.couldNotFreeMemory") : tr("aiModelCenterDialog.couldNotFreeVram"),
    );
  };

  const handleInstallRecommended = async () => {
    await runBusyAction(
      "pack",
      async (isCurrent) => {
        const res = await api.installRecommended(hw?.effective_tier);
        if (!isCurrent()) return;
        const startedCount = res.tasks.filter((t) => t.status !== "completed").length;
        await refresh(true);
        if (!isCurrent()) return;
        if (startedCount > 0) {
          emitNotice(
            "info",
            tr("aiModelCenterDialog.queuedParallelDownloadsModelsActivateAutomatically", { startedCount }),
          );
        } else {
          emitNotice("success", tr("aiModelCenterDialog.allRecommendedModelsActive"));
        }
      },
      tr("aiModelCenterDialog.recommendedPackDownloadFailed"),
    );
  };

  const handleDownloadModel = async (model: AIModelSpec) => {
    await runBusyAction(
      `dl:${model.id}`,
      async (isCurrent) => {
        await api.downloadModel(model.id);
        if (!isCurrent()) return;
        await refresh(true);
        if (!isCurrent()) return;
        emitNotice("info", tr("aiModelCenterDialog.downloadingInTheBackgroundItWill", { modelName: modelName(model) }));
      },
      tr("aiModelCenterDialog.couldNotDownload", { modelName: modelName(model) }),
    );
  };

  const handleRetryFailed = async (switchToCnMirror: boolean) => {
    const targets = downloadSummary.failedModels;
    if (targets.length === 0) return;
    await runBusyAction(
      switchToCnMirror ? "retry_mirror" : "retry_failed",
      async (isCurrent) => {
        if (switchToCnMirror && downloadMirror !== "hf_mirror") {
          const next = await api.updateConfig({ download_mirror: "hf_mirror" });
          if (!isCurrent()) return;
          refreshSeqRef.current += 1;
          setAcceleration(next);
          onAccelerationChange?.(next);
        }
        const settled = await Promise.allSettled(targets.map((m) => api.downloadModel(m.id)));
        if (!isCurrent()) return;
        await refresh(true);
        if (!isCurrent()) return;
        const rejected = settled.filter(
          (item): item is PromiseRejectedResult => item.status === "rejected",
        );
        const startedCount = targets.length - rejected.length;
        const firstReason =
          rejected[0]?.reason instanceof Error
            ? rejected[0].reason.message
            : rejected[0]
              ? String(rejected[0].reason)
              : null;
        if (startedCount === 0) {
          throw new Error(firstReason || tr("aiModelCenterDialog.retryFailed"));
        }
        if (rejected.length > 0) {
          setError(
            firstReason
              ? tr("aiModelCenterDialog.someRetriesFailed", { firstReason })
              : tr("aiModelCenterDialog.retriesFailed", { count: rejected.length }),
          );
          emitNotice(
            "warn",
            switchToCnMirror
              ? tr("aiModelCenterDialog.mirrorHfMirrorComRestartedFailed", { startedCount, count: targets.length, count3: rejected.length })
              : tr("aiModelCenterDialog.restartedFailedToStart", { startedCount, count: targets.length, count3: rejected.length }),
          );
          return;
        }
        emitNotice(
          "info",
          switchToCnMirror
            ? tr("aiModelCenterDialog.restartedDownloadsViaHfMirrorCom", { startedCount })
            : tr("aiModelCenterDialog.restartedDownloads", { startedCount }),
        );
      },
      tr("aiModelCenterDialog.retryFailed"),
    );
  };

  const handleVerifyModel = async (model: AIModelSpec) => {
    await runBusyAction(
      `verify:${model.id}`,
      async (isCurrent) => {
        const res = await api.verifyModel(model.id);
        if (!isCurrent()) return;
        setVerifiedMap((prev) => ({ ...prev, [model.id]: res.verified }));
        emitNotice(
          res.verified ? "success" : "warn",
          res.verified ? tr("aiModelCenterDialog.passedSha256Verification", { modelName: modelName(model) }) : tr("aiModelCenterDialog.sha256MismatchDeleteAndDownload", { modelName: modelName(model) }),
        );
      },
      tr("aiModelCenterDialog.modelVerificationFailed"),
    );
  };

  const handleDeleteModel = async (model: AIModelSpec) => {
    setPendingDeleteKey(null);
    await runBusyAction(
      `del:${model.id}`,
      async (isCurrent) => {
        await api.deleteModel(model.id);
        if (!isCurrent()) return;
        setVerifiedMap((prev) => {
          const next = { ...prev };
          delete next[model.id];
          return next;
        });
        await refresh(true);
        if (!isCurrent()) return;
        emitNotice("info", tr("aiModelCenterDialog.removedLocalModel", { modelName: modelName(model) }));
      },
      tr("aiModelCenterDialog.couldNotDeleteModel"),
    );
  };

  const vramRatio =
    pool && pool.vram_budget_mb > 0
      ? Math.min(1, pool.used_vram_mb / pool.vram_budget_mb)
      : 0;
  const overallDownloadPct = Math.round(downloadSummary.overallProgress * 100);
  const overallSpeedLabel = formatSpeed(downloadSummary.totalSpeedBytesPerSec);
  const overallEtaLabel = formatEta(downloadSummary.etaSeconds);
  const showDownloadTray =
    downloadSummary.activeCount > 0 ||
    downloadSummary.failedCount > 0 ||
    recentlyCompleted.length > 0;
  const isDownloadQueueExpanded =
    downloadDetailsOpen !== null ? downloadDetailsOpen : downloadSummary.activeCount <= 2;
  const activeTierLabel = hw
    ? tierBadge(hw.effective_tier)
    : "";

  if (!open) return null;

  const isPointerOutside = (e: React.PointerEvent<HTMLDialogElement>) => {
    const node = dialogRef.current;
    if (!node) return false;
    const rect = node.getBoundingClientRect();
    return (
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom
    );
  };

  return (
    <dialog
      ref={dialogRef}
      className="pc-glass-dialog ai-model-center-dialog"
      aria-labelledby="ai-center-title"
      onKeyDown={(e) => e.stopPropagation()}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClose={() => {
        if (open) onClose();
      }}
      onPointerDown={(e) => {
        pressedOutsideRef.current = isPointerOutside(e);
      }}
      onPointerUp={(e) => {
        if (pressedOutsideRef.current && isPointerOutside(e)) {
          onClose();
        }
        pressedOutsideRef.current = false;
      }}
    >
      <div className="ai-center-shell">
        <header className="ai-center-header">
          <div className="ai-center-title-wrap">
            <Cpu size={17} aria-hidden="true" />
            <div>
              <h2 id="ai-center-title">{tr("aiModelCenterDialog.modelManager")}</h2>
              <p className="ai-center-subtitle">
                {hw
                  ? tr("aiModelCenterDialog.appliesAfterDownloadWithoutRestarting", { name: hw.gpu.name, tier_code: hw.active_profile.tier_code })
                  : tr("aiModelCenterDialog.offlineInferenceOnDemandLoadingIntegrity")}
              </p>
            </div>
          </div>
          <div className="ai-center-header-actions">
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => void refresh()}
              disabled={loading}
              title={tr("aiModelCenterDialog.rescanHardwareAndLocalModels")}
            >
              <RefreshCw size={13} className={loading ? "ai-spin" : undefined} aria-hidden="true" /> {tr("aiModelCenterDialog.refresh")}
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onClose}
              aria-label={tr("aiModelCenterDialog.closeModelCenter")}
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
        </header>

        {(waitingForEngine || (engineStarting && models.length === 0 && !error)) && (
          <div className="ai-center-notice tone-info" role="status">
            <Loader2 size={14} className="ai-spin" aria-hidden="true" />
            <span>{tr("aiModelCenterDialog.aiEngineStartingThisMayTake")}</span>
          </div>
        )}

        {error && !waitingForEngine && (
          <div className="ai-center-error" role="alert">
            <AlertCircle size={14} aria-hidden="true" />
            <span>{error}</span>
            <button
              type="button"
              className="ai-banner-dismiss"
              onClick={() => setError(null)}
              aria-label={tr("aiModelCenterDialog.dismissError")}
            >
              <X size={13} aria-hidden="true" />
            </button>
          </div>
        )}

        {inlineNotice && (
          <div className={`ai-center-notice tone-${inlineNotice.tone}`} role="status">
            {inlineNotice.tone === "success" ? (
              <CheckCircle2 size={14} aria-hidden="true" />
            ) : inlineNotice.tone === "warn" ? (
              <AlertCircle size={14} aria-hidden="true" />
            ) : (
              <Sparkles size={14} aria-hidden="true" />
            )}
            <span>{inlineNotice.text}</span>
            <button
              type="button"
              className="ai-banner-dismiss"
              onClick={() => setInlineNotice(null)}
              aria-label={tr("aiModelCenterDialog.dismissNotification")}
            >
              <X size={13} aria-hidden="true" />
            </button>
          </div>
        )}

        {hw && pool && (
          <section className="ai-hardware-card" aria-label={apple ? tr("aiModelCenterDialog.accelerationAndUnifiedMemory") : tr("aiModelCenterDialog.accelerationAndVram")}>
            <div className="ai-hardware-top">
              <div className="ai-gpu-name-row">
                <span className="ai-readiness-headline">
                  {apple && missingRecommendedModels.length > 0 ? (
                    <strong>
                      {tr("aiModelCenterDialog.recommendedModelsInstalled")} {downloadableRecommended.length - missingRecommendedModels.length} / {downloadableRecommended.length}
                    </strong>
                  ) : readiness.totalCoreCount > 0 ? (
                    readiness.appliedCount >= readiness.totalCoreCount ? (
                      <>
                        <CheckCircle2 size={15} className="ai-ok-icon" aria-hidden="true" />
                        <strong>
                          {tr("aiModelCenterDialog.all")} {readiness.appliedCount} {tr("aiModelCenterDialog.coreAiFeaturesActive")}
                        </strong>
                      </>
                    ) : (
                      <strong>
                        {tr("aiModelCenterDialog.active")} {readiness.appliedCount} / {readiness.totalCoreCount} {tr("aiModelCenterDialog.coreAiFeatures")}
                      </strong>
                    )
                  ) : (
                    <strong>{hw.gpu.name}</strong>
                  )}
                </span>
                <span className="ai-tier-badge active">{activeTierLabel}</span>
              </div>

              <div className="ai-hardware-cta">
                {downloadSummary.activeCount > 0 && missingNotDownloadingModels.length === 0 ? (
                  <button
                    type="button"
                    className="btn btn-accent btn-xs"
                    disabled
                  >
                    <Loader2 size={13} className="ai-spin" aria-hidden="true" />
                    {tr("aiModelCenterDialog.downloading")}{downloadSummary.activeCount} {tr("aiModelCenterDialog.items")} {overallDownloadPct}%)
                  </button>
                ) : missingNotDownloadingModels.length > 0 ? (
                  <button
                    type="button"
                    className="btn btn-accent btn-xs"
                    disabled={busyAction !== null}
                    onClick={() => void handleInstallRecommended()}
                  >
                    <Download size={13} aria-hidden="true" />
                    {busyAction === "pack"
                      ? tr("aiModelCenterDialog.queuing")
                      : tr("aiModelCenterDialog.downloadPack", { tier_code: hw.active_profile.tier_code, count: missingNotDownloadingModels.length, value: missingTotalBytes > 0 ? ` · ${formatBytes(missingTotalBytes)}` : "" })}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-glass btn-xs ai-ready-btn"
                    disabled
                  >
                    <CheckCircle2 size={13} aria-hidden="true" />
                    {hw.active_profile.tier_code} {tr("aiModelCenterDialog.packReady")}
                  </button>
                )}

                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={busyAction !== null || pool.loaded_count === 0}
                  onClick={() => void handleUnloadAll()}
                  title={tr("aiModelCenterDialog.unloadModels")}
                >
                  {apple ? tr("aiModelCenterDialog.freeMemory") : tr("aiModelCenterDialog.freeVram")} ({pool.loaded_count})
                </button>
              </div>
            </div>

            <div className="ai-gpu-meta tnum">
              <span>{hw.gpu.name}</span>
              <span>{BACKEND_LABELS[hw.gpu.backend] ?? hw.selected_provider}</span>
              <span>
                {apple
                  ? tr("aiModelCenterDialog.unifiedMemory", { formatMb: formatMb(hw.ram_total_mb) })
                  : tr("aiModelCenterDialog.vram", { value: hw.gpu.vram_total_mb > 0 ? formatMb(hw.gpu.vram_total_mb) : tr("aiModelCenterDialog.sharedMemory") })}
              </span>
              <span>
                {apple ? tr("aiModelCenterDialog.estimatedUsage") : tr("aiModelCenterDialog.used")} {pool.used_vram_mb} MB /{" "}
                {pool.vram_budget_mb > 0 ? tr("aiModelCenterDialog.mbBudget", { vram_budget_mb: pool.vram_budget_mb }) : tr("aiModelCenterDialog.cpuMode")}
              </span>
            </div>

            <div className="ai-progress-track" aria-hidden="true">
              <div
                className="ai-progress-fill"
                style={{ width: `${Math.round(vramRatio * 100)}%` }}
              />
            </div>
            {pool.last_fallback_reason && (
              <p className="ai-fallback-note">
                {apple ? tr("aiModelCenterDialog.lastFallback") : tr("aiModelCenterDialog.outOfMemoryRecoveries", { oom_events: pool.oom_events })}：{pool.last_fallback_reason}
              </p>
            )}
          </section>
        )}

        {showDownloadTray && (
          <section className="ai-download-tray" aria-label={tr("aiModelCenterDialog.modelDownloads")}>
            {downloadSummary.activeCount > 0 && (
              <div className="ai-download-tray-block">
                <div className="ai-download-tray-head">
                  <div className="ai-download-tray-title">
                    <Loader2 size={14} className="ai-spin" aria-hidden="true" />
                    <strong>
                      {tr("aiModelCenterDialog.downloading2")} {downloadSummary.activeCount} {tr("aiModelCenterDialog.modelsOverall")} {overallDownloadPct}%
                    </strong>
                    <span className="tnum ai-download-tray-bytes">
                      {formatBytes(downloadSummary.downloadedBytes)} / {formatBytes(downloadSummary.totalBytes)}
                      {overallSpeedLabel ? ` · ${overallSpeedLabel}` : ""}
                      {overallEtaLabel ? ` · ${overallEtaLabel}` : ""}
                    </span>
                  </div>
                  <div className="ai-download-tray-right">
                    {downloadMirror !== "hf_mirror" && (
                      <button
                        type="button"
                        className="btn btn-glass btn-xs ai-tray-toggle-btn"
                        disabled={busyAction !== null}
                        onClick={() => void handleMirrorChange("hf_mirror")}
                        title={tr("aiModelCenterDialog.switchToHfMirrorComAnd")}
                      >
                        {tr("aiModelCenterDialog.useChinaMirror")}
                      </button>
                    )}
                    <span className="ai-section-caption">
                      {tr("aiModelCenterDialog.downloadsContinueWhenThisDialogCloses")}
                    </span>
                    <button
                      type="button"
                      className="btn btn-glass btn-xs ai-tray-toggle-btn"
                      aria-expanded={isDownloadQueueExpanded}
                      onClick={() => setDownloadDetailsOpen(!isDownloadQueueExpanded)}
                    >
                      {isDownloadQueueExpanded ? (
                        <>
                          <ChevronDown size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.hideDetails")}
                        </>
                      ) : (
                        <>
                          <ChevronRight size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.details")}{downloadSummary.activeCount})
                        </>
                      )}
                    </button>
                  </div>
                </div>
                <div className="ai-progress-track ai-progress-track-lg">
                  <div
                    className="ai-progress-fill"
                    style={{ width: `${Math.max(2, overallDownloadPct)}%` }}
                  />
                </div>
                {isDownloadQueueExpanded && (
                  <div className="ai-download-queue-list">
                    {downloadSummary.activeModels.map((model) => {
                      const dl = model.download;
                      const pct = dl ? Math.round(dl.progress * 100) : 0;
                      const slotTitle = SLOT_META[model.slot]?.title ?? model.slot;
                      const itemSpeed = formatSpeed(dl?.speed_bytes_per_sec);
                      const itemEta = formatEta(dl?.eta_seconds);
                      const itemHost = dl?.active_source ? ` · ${dl.active_source}` : "";
                      const statusLabel =
                        dl?.status === "verifying"
                          ? tr("aiModelCenterDialog.verifyingSha256")
                          : dl?.status === "queued"
                            ? tr("aiModelCenterDialog.queued")
                            : `${pct}% · ${formatBytes(dl?.downloaded_bytes ?? 0)} / ${formatBytes(dl?.total_bytes || modelTotalBytes(model))}${itemSpeed ? ` · ${itemSpeed}` : ""}${itemEta ? ` · ${itemEta}` : ""}${itemHost}`;
                      return (
                        <div key={model.id} className="ai-download-queue-item">
                          <div className="ai-download-queue-row">
                            <span className="ai-download-queue-name">
                              <strong>{slotTitle}</strong>
                              <small>{modelName(model)}</small>
                            </span>
                            <span className="ai-download-queue-stat tnum">{statusLabel}</span>
                          </div>
                          <div className="ai-progress-track">
                            <div
                              className={`ai-progress-fill ${dl?.status === "queued" ? "is-queued" : ""}`}
                              style={{
                                width:
                                  dl?.status === "verifying"
                                    ? "99%"
                                    : dl?.status === "queued"
                                      ? "8%"
                                      : `${Math.max(2, pct)}%`,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {downloadSummary.failedCount > 0 && (
              <div className="ai-download-tray-block is-failed">
                <div className="ai-download-tray-head">
                  <div className="ai-download-tray-title">
                    <AlertCircle size={14} aria-hidden="true" />
                    <strong>{tr("aiModelCenterDialog.failed")} {downloadSummary.failedCount} {tr("aiModelCenterDialog.modelDownloadsFailed")}</strong>
                  </div>
                  <div className="ai-model-actions">
                    {downloadMirror !== "hf_mirror" && (
                      <button
                        type="button"
                        className="btn btn-accent btn-xs"
                        disabled={busyAction !== null}
                        onClick={() => void handleRetryFailed(true)}
                      >
                        <RotateCcw size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.retryViaChinaMirror")}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={busyAction !== null}
                      onClick={() => void handleRetryFailed(false)}
                    >
                      <RotateCcw size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.retryFailed2")}
                    </button>
                  </div>
                </div>
                <div className="ai-download-failed-list">
                  {downloadSummary.failedModels.map((model) => (
                    <div key={model.id} className="ai-download-failed-row">
                      <span>
                        <strong>{SLOT_META[model.slot]?.title ?? modelName(model)}</strong>：
                        {summarizeDownloadError(model.download?.error)}
                      </span>
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={busyAction !== null}
                        onClick={() => void handleDownloadModel(model)}
                      >
                        {tr("aiModelCenterDialog.retry")}
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {recentlyCompleted.length > 0 && (
              <div className="ai-download-tray-block is-completed">
                <div className="ai-download-tray-head">
                  <div className="ai-download-tray-title">
                    <CheckCircle2 size={14} aria-hidden="true" />
                    <span>
                      {tr("aiModelCenterDialog.downloadedAndActive")}
                      <strong>{recentlyCompleted.map((item) => item.slotTitle).join("、")}</strong>
                    </span>
                  </div>
                  <button
                    type="button"
                    className="ai-banner-dismiss"
                    onClick={() => setRecentlyCompleted([])}
                    aria-label={tr("aiModelCenterDialog.dismissCompletion")}
                  >
                    <X size={13} aria-hidden="true" />
                  </button>
                </div>
              </div>
            )}
          </section>
        )}

        <nav className="ai-center-tabs" role="tablist" aria-label={tr("aiModelCenterDialog.modelSections")}>
          <button
            type="button"
            role="tab"
            id="ai-tab-capabilities"
            aria-selected={activeTab === "capabilities"}
            aria-controls="ai-panel-capabilities"
            className={`ai-center-tab ${activeTab === "capabilities" ? "is-active" : ""}`}
            onClick={() => setActiveTab("capabilities")}
          >
            <Layers size={13} aria-hidden="true" />
            <span>{tr("aiModelCenterDialog.aiModels")}</span>
            {readiness.totalCoreCount > 0 && (
              <span className="ai-tab-pill tnum">
                {readiness.appliedCount}/{readiness.totalCoreCount}
              </span>
            )}
          </button>
          <button
            type="button"
            role="tab"
            id="ai-tab-settings"
            aria-selected={activeTab === "settings"}
            aria-controls="ai-panel-settings"
            className={`ai-center-tab ${activeTab === "settings" ? "is-active" : ""}`}
            onClick={() => setActiveTab("settings")}
          >
            <SlidersHorizontal size={13} aria-hidden="true" />
            <span>{tr("aiModelCenterDialog.performance")}</span>
            <span className="ai-tab-pill">
              {hw?.active_profile.tier_code ?? "AUTO"} · {MIRROR_SHORT_LABELS[downloadMirror]}
            </span>
          </button>
          <button
            type="button"
            role="tab"
            id="ai-tab-generative"
            aria-selected={activeTab === "generative"}
            aria-controls="ai-panel-generative"
            className={`ai-center-tab ${activeTab === "generative" ? "is-active" : ""}`}
            onClick={() => setActiveTab("generative")}
          >
            <Cloud size={13} aria-hidden="true" />
            <span>{tr("aiModelCenterDialog.cloudGpu")}</span>
          </button>
        </nav>

        <div className="ai-center-body">
          {/* TAB 1: Core Capabilities & Applied Models */}
          <div
            id="ai-panel-capabilities"
            role="tabpanel"
            aria-labelledby="ai-tab-capabilities"
            className="ai-tab-panel"
            hidden={activeTab !== "capabilities"}
          >
            {slots && (
              <section className="ai-slots-section" aria-label={tr("aiModelCenterDialog.modelRoutingByFeature")}>
                <div className="ai-section-head">
                  <span className="ai-section-title">
                    <Layers size={13} aria-hidden="true" /> {tr("aiModelCenterDialog.coreAiModels")}
                  </span>
                  <div className="ai-filter-tabs" role="group" aria-label={tr("aiModelCenterDialog.filterByStatus")}>
                    <button
                      type="button"
                      className={`ai-filter-tab ${capFilter === "all" ? "active" : ""}`}
                      aria-pressed={capFilter === "all"}
                      onClick={() => setCapFilter("all")}
                    >
                      {tr("aiModelCenterDialog.all2")}{readiness.totalCoreCount})
                    </button>
                    <button
                      type="button"
                      className={`ai-filter-tab ${capFilter === "applied" ? "active" : ""}`}
                      aria-pressed={capFilter === "applied"}
                      onClick={() => setCapFilter("applied")}
                    >
                      {tr("aiModelCenterDialog.active2")}{readiness.appliedCount})
                    </button>
                    {readiness.downloadingCoreCount > 0 && (
                      <button
                        type="button"
                        className={`ai-filter-tab ${capFilter === "downloading" ? "active" : ""}`}
                        aria-pressed={capFilter === "downloading"}
                        onClick={() => setCapFilter("downloading")}
                      >
                        {tr("aiModelCenterDialog.downloading3")}{readiness.downloadingCoreCount})
                      </button>
                    )}
                    <button
                      type="button"
                      className={`ai-filter-tab ${capFilter === "missing" ? "active" : ""}`}
                      aria-pressed={capFilter === "missing"}
                      onClick={() => setCapFilter("missing")}
                    >
                      {tr("aiModelCenterDialog.missing")}{readiness.missingCoreCount})
                    </button>
                  </div>
                </div>

                <p className="ai-section-caption">
                  {tr("aiModelCenterDialog.installedModelsLoadOnDemandBuilt")}
                </p>

                <div className="ai-capability-list">
                  {visibleCoreSlots.map((slot) => {
                    const meta = SLOT_META[slot];
                    const state = slots[slot];
                    if (!state) return null;
                    const slotModels = models.filter((m) => m.slot === slot);
                    const downloadableSlotModels = slotModels.filter((m) =>
                      isModelDownloadableForTier(m, effectiveTier),
                    );
                    const activeDlModel = slotModels.find(isModelDownloadActive);
                    const failedDlModel = slotModels.find(
                      (m) => m.download?.status === "failed" && !m.installed,
                    );
                    const targetSpec = state.target_model_id
                      ? modelsById.get(state.target_model_id)
                      : undefined;
                    const suggestedDownload =
                      (targetSpec &&
                      !targetSpec.installed &&
                      isModelDownloadableForTier(targetSpec, effectiveTier)
                        ? targetSpec
                        : downloadableSlotModels.find((m) => m.recommended_for_current_tier && !m.installed) ??
                          downloadableSlotModels.find((m) => !m.installed)) ?? null;
                    const provider = apple
                      ? pool?.loaded_models.find((item) => item.model_id === state.active_model_id)?.provider
                      : undefined;
                    const activeModelSpec = state.active_model_id
                      ? modelsById.get(state.active_model_id)
                      : undefined;
                    const selectedOverride = activeAccel?.runtime_config.slot_overrides[slot] ?? "";
                    const isExpanded = expandedSlot === slot;
                    const dlPct = activeDlModel?.download
                      ? Math.round(activeDlModel.download.progress * 100)
                      : 0;
                    const activeDlSpeed = formatSpeed(activeDlModel?.download?.speed_bytes_per_sec);
                    const activeDlEta = formatEta(activeDlModel?.download?.eta_seconds);
                    const activeDlMeta = [
                      `${dlPct}%`,
                      activeDlSpeed,
                      activeDlEta,
                    ]
                      .filter(Boolean)
                      .join(" · ");
                    const isUpgradingSlot = Boolean(
                      state.installed &&
                        activeDlModel &&
                        activeDlModel.id !== state.active_model_id,
                    );

                    return (
                      <article
                        key={slot}
                        className={`ai-capability-row ${state.installed ? "is-applied" : ""} ${activeDlModel ? "is-downloading" : ""}`}
                      >
                        <div className="ai-capability-main">
                          <div className="ai-capability-info">
                            <div className="ai-capability-title-row">
                              <strong>{meta.title}</strong>
                              {state.loaded_in_vram ? (
                                <span className="ai-slot-dot ready">
                                  {apple ? (APPLE_SESSION_LABELS[provider ?? ""] ?? tr("aiModelCenterDialog.loaded")) : tr("aiModelCenterDialog.residentActive")}
                                </span>
                              ) : state.installed ? (
                                <span className="ai-slot-dot ready">{tr("aiModelCenterDialog.active")}</span>
                              ) : activeDlModel ? (
                                <span className="ai-slot-dot downloading tnum">
                                  {activeDlModel.download?.status === "queued"
                                    ? tr("aiModelCenterDialog.queued2")
                                    : activeDlModel.download?.status === "verifying"
                                      ? tr("aiModelCenterDialog.verifying")
                                      : tr("aiModelCenterDialog.downloading4", { dlPct })}
                                </span>
                              ) : failedDlModel ? (
                                <span className="ai-slot-dot failed">{tr("aiModelCenterDialog.downloadFailed")}</span>
                              ) : (
                                <span className="ai-slot-dot fallback">{tr("aiModelCenterDialog.fallbackV3")}</span>
                              )}
                              {isUpgradingSlot && activeDlModel && (
                                <span className="ai-slot-dot downloading tnum">
                                  {activeDlModel.download?.status === "queued"
                                    ? tr("aiModelCenterDialog.upgradeQueued")
                                    : activeDlModel.download?.status === "verifying"
                                      ? tr("aiModelCenterDialog.verifyingUpgrade")
                                      : tr("aiModelCenterDialog.upgrading", { dlPct })}
                                </span>
                              )}
                            </div>

                            <div className="ai-capability-status-line">
                              {state.installed ? (
                                <>
                                  <span className="ai-applied-detail">
                                    <CheckCircle2 size={12} aria-hidden="true" />
                                    {tr("aiModelCenterDialog.activeName", { name: locale() !== "zh-CN" && activeModelSpec ? modelName(activeModelSpec) : state.active_model_name })}
                                  </span>
                                  {isUpgradingSlot && activeDlModel && (
                                    <span className="ai-downloading-detail ai-upgrade-detail tnum">
                                      {activeDlModel.download?.status === "queued"
                                        ? tr("aiModelCenterDialog.upgradeQueuedSwitchesAutomatically", { modelName: modelName(activeDlModel) })
                                        : activeDlModel.download?.status === "verifying"
                                          ? tr("aiModelCenterDialog.verifyingUpgradeBeforeSwitching", { modelName: modelName(activeDlModel) })
                                          : tr("aiModelCenterDialog.downloadingUpgradeSwitchesAutomatically", { modelName: modelName(activeDlModel), activeDlMeta })}
                                    </span>
                                  )}
                                </>
                              ) : activeDlModel ? (
                                <span className="ai-downloading-detail tnum">
                                  {activeDlModel.download?.status === "queued"
                                    ? tr("aiModelCenterDialog.queuedSwitchesAutomatically", { modelName: modelName(activeDlModel) })
                                    : activeDlModel.download?.status === "verifying"
                                      ? tr("aiModelCenterDialog.verifyingBeforeSwitching", { modelName: modelName(activeDlModel) })
                                      : tr("aiModelCenterDialog.downloadingSwitchesAutomatically", { modelName: modelName(activeDlModel), activeDlMeta })}
                                </span>
                              ) : failedDlModel ? (
                                <span className="ai-dl-error">
                                  {summarizeDownloadError(failedDlModel.download?.error)}
                                </span>
                              ) : (
                                <span className="ai-fallback-detail">
                                  {tr("aiModelCenterDialog.builtInFeature", { feature: meta.fallback })}
                                  {suggestedDownload
                                    ? " " + tr("aiModelCenterDialog.download", { modelName: modelName(suggestedDownload), formatBytes: formatBytes(modelTotalBytes(suggestedDownload)) })
                                    : ""}
                                </span>
                              )}
                            </div>

                            {activeDlModel && activeDlModel.download && (
                              <div className="ai-dl-progress">
                                <div className="ai-progress-track">
                                  <div
                                    className={`ai-progress-fill ${activeDlModel.download.status === "queued" ? "is-queued" : ""}`}
                                    style={{
                                      width:
                                        activeDlModel.download.status === "verifying"
                                          ? "99%"
                                          : activeDlModel.download.status === "queued"
                                            ? "8%"
                                            : `${Math.max(2, dlPct)}%`,
                                    }}
                                  />
                                </div>
                              </div>
                            )}
                          </div>

                          <div className="ai-capability-actions">
                            {!state.installed && !activeDlModel && failedDlModel ? (
                              <button
                                type="button"
                                className="btn btn-accent btn-xs"
                                disabled={busyAction !== null}
                                onClick={() => void handleDownloadModel(failedDlModel)}
                              >
                                <RotateCcw size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.retry")}
                              </button>
                            ) : !state.installed && !activeDlModel && suggestedDownload ? (
                              <button
                                type="button"
                                className="btn btn-accent btn-xs"
                                disabled={busyAction !== null}
                                onClick={() => void handleDownloadModel(suggestedDownload)}
                              >
                                <Download size={12} aria-hidden="true" />
                                {busyAction === `dl:${suggestedDownload.id}` ? tr("aiModelCenterDialog.starting") : tr("aiModelCenterDialog.download2")}
                              </button>
                            ) : null}

                            {slotModels.length > 0 && (
                              <button
                                type="button"
                                className="btn btn-glass btn-xs"
                                aria-expanded={isExpanded}
                                onClick={() => setExpandedSlot(isExpanded ? null : slot)}
                              >
                                {isExpanded ? (
                                  <ChevronDown size={12} aria-hidden="true" />
                                ) : (
                                  <ChevronRight size={12} aria-hidden="true" />
                                )}
                                <span>{tr("aiModelCenterDialog.manage")}</span>
                              </button>
                            )}
                          </div>
                        </div>

                        {isExpanded && (
                          <div className="ai-capability-drawer">
                            <p className="ai-slot-sub">{meta.subtitle}</p>
                            <div className="ai-capability-drawer-controls">
                              <select
                                aria-label={tr("aiModelCenterDialog.model", { title: meta.title })}
                                className="ai-slot-select"
                                value={selectedOverride}
                                disabled={busyAction !== null}
                                onChange={(e) =>
                                  void handleSlotOverride(slot, e.target.value ? e.target.value : null)
                                }
                              >
                                <option value="">{tr("aiModelCenterDialog.autoByTier2")}</option>
                                {slotModels.map((m) => {
                                  const blockedByPolicy = commercialOnly && !m.commercial_ok;
                                  return (
                                    <option key={m.id} value={m.id} disabled={blockedByPolicy}>
                                      {modelName(m)} ({m.installed ? tr("aiModelCenterDialog.installed") : tr("aiModelCenterDialog.toDownload", { formatBytes: formatBytes(modelTotalBytes(m)) })}
                                      {!m.commercial_ok ? " " + tr("aiModelCenterDialog.noncommercial") : ""})
                                    </option>
                                  );
                                })}
                              </select>
                              {activeModelSpec && (
                                <div className="ai-model-actions">
                                  <button
                                    type="button"
                                    className="btn btn-glass btn-xs"
                                    disabled={busyAction !== null}
                                    onClick={() => void handleVerifyModel(activeModelSpec)}
                                  >
                                    <ShieldCheck size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.verify")}
                                  </button>
                                  {pendingDeleteKey === `slot:${slot}:${activeModelSpec.id}` ? (
                                    <>
                                      <button
                                        type="button"
                                        className="btn btn-danger-soft btn-xs"
                                        disabled={busyAction !== null}
                                        aria-label={tr("aiModelCenterDialog.confirmDeletionOf", { modelName: modelName(activeModelSpec) })}
                                        onClick={() => void handleDeleteModel(activeModelSpec)}
                                      >
                                        <Trash2 size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.confirmDeletion")}
                                      </button>
                                      <button
                                        type="button"
                                        className="btn btn-glass btn-xs"
                                        disabled={busyAction !== null}
                                        onClick={() => setPendingDeleteKey(null)}
                                      >
                                        {tr("aiModelCenterDialog.cancel")}
                                      </button>
                                    </>
                                  ) : (
                                    <button
                                      type="button"
                                      className="btn btn-glass btn-xs"
                                      disabled={busyAction !== null}
                                      aria-label={tr("aiModelCenterDialog.delete", { modelName: modelName(activeModelSpec) })}
                                      onClick={() => setPendingDeleteKey(`slot:${slot}:${activeModelSpec.id}`)}
                                    >
                                      <Trash2 size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.delete2")}
                                    </button>
                                  )}
                                </div>
                              )}
                            </div>
                          </div>
                        )}
                      </article>
                    );
                  })}

                  {visibleCoreSlots.length === 0 && (
                    <p className="ai-empty-note">{tr("aiModelCenterDialog.noMatchingAiFeatures")}</p>
                  )}
                </div>

                {readiness.builtinSlots.length > 0 && (
                  <details className="ai-disclosure">
                    <summary className="ai-disclosure-summary">
                      <span>{tr("aiModelCenterDialog.builtInFeaturesNoDownload")} {readiness.builtinSlots.length} {tr("aiModelCenterDialog.items2")}</span>
                    </summary>
                    <div className="ai-builtin-grid">
                      {readiness.builtinSlots.map((slot) => {
                        const meta = SLOT_META[slot];
                        return (
                          <div key={slot} className="ai-builtin-item">
                            <strong>{meta.title}</strong>
                            <span>{meta.fallback}</span>
                          </div>
                        );
                      })}
                    </div>
                  </details>
                )}
              </section>
            )}

            <details className="ai-disclosure">
              <summary className="ai-disclosure-summary">
                <span>
                  <HardDrive size={13} aria-hidden="true" /> {tr("aiModelCenterDialog.modelFiles")}{models.length} {tr("aiModelCenterDialog.itemsVersionsSha256Delete")}
                </span>
              </summary>
              <section className="ai-catalog-section" aria-label={tr("aiModelCenterDialog.openOnnxModels")}>
                <div className="ai-catalog-header">
                  {activeAccel?.models_dir && (
                    <p className="ai-models-path" title={activeAccel.models_dir}>
                      {tr("aiModelCenterDialog.storage")} {activeAccel.models_dir}
                    </p>
                  )}
                  <div className="ai-filter-tabs" role="group" aria-label={tr("aiModelCenterDialog.filterBySlot")}>
                    {(
                      [
                        ["all", tr("aiModelCenterDialog.allModels")],
                        ["matte", tr("aiModelCenterDialog.hairMatting")],
                        ["face_parsing", tr("aiModelCenterDialog.faceAndHairline")],
                        ["human_parsing", tr("aiModelCenterDialog.bodyParsing")],
                        ["face_detector", tr("aiModelCenterDialog.faceDetection")],
                        ["demographics", tr("aiModelCenterDialog.ageAndGender")],
                        ["scene_parsing", tr("aiModelCenterDialog.sceneParsing")],
                        ["depth", tr("aiModelCenterDialog.3dDepth")],
                        ["inpaint", tr("aiModelCenterDialog.inpainting")],
                        ["relight", tr("aiModelCenterDialog.3dRelighting")],
                        ["restore", tr("aiModelCenterDialog.denoiseAndDeblur")],
                        ["interactive_seg", tr("aiModelCenterDialog.interactiveSelection")],
                        ["culling_iq", tr("aiModelCenterDialog.aiCulling")],
                        ["vlm_agent", tr("aiModelCenterDialog.editAssistant")],
                      ] as const
                    ).map(([key, label]) => (
                      <button
                        key={key}
                        type="button"
                        className={`ai-filter-tab ${slotFilter === key ? "active" : ""}`}
                        aria-pressed={slotFilter === key}
                        onClick={() => setSlotFilter(key)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="ai-catalog-list">
                  {filteredModels.map((model) => {
                    const dl = model.download;
                    const isDownloading = isModelDownloadActive(model);
                    const pct = dl ? Math.round(dl.progress * 100) : 0;
                    const verifiedFlag = verifiedMap[model.id];
                    const licenseTier =
                      model.license_tier ??
                      (model.commercial_ok ? "commercial_safe" : "personal_non_commercial");
                    const isCloudOnly = !isModelDownloadableForTier(model, effectiveTier);
                    return (
                      <article key={model.id} className="ai-model-row">
                        <div className="ai-model-info">
                          <div className="ai-model-title-row">
                            <strong>{modelName(model)}</strong>
                            <span className="ai-model-tag">{tierBadge(model.tier)}</span>
                            <span className="ai-model-tag">{model.precision.toUpperCase()}</span>
                            <span className="ai-model-tag">{formatBytes(modelTotalBytes(model))}</span>
                            {model.active_for_slot && (
                              <span className="ai-model-tag resident">{tr("aiModelCenterDialog.inUse")}</span>
                            )}
                            {model.recommended_for_current_tier && !isCloudOnly && (
                              <span className="ai-model-tag recommended">
                                <Sparkles size={10} aria-hidden="true" /> {tr("aiModelCenterDialog.recommended")}
                              </span>
                            )}
                            {isCloudOnly && (
                              <span className="ai-model-tag">{tr("aiModelCenterDialog.cloudTiersOnly")}</span>
                            )}
                            {licenseTier === "commercial_safe" ? (
                              <span
                                className="ai-model-tag commercial-safe"
                                title={tr("aiModelCenterDialog.permissiveCommercialLicense", { license: model.license })}
                              >
                                {tr("aiModelCenterDialog.commercialUse")}
                              </span>
                            ) : licenseTier === "conditional_community" ? (
                              <span
                                className="ai-model-tag conditional-community"
                                title={tr("aiModelCenterDialog.conditionalCommunityTermsReviewEachLicense")}
                              >
                                {tr("aiModelCenterDialog.conditional")}
                              </span>
                            ) : (
                              <span
                                className="ai-model-tag noncommercial"
                                title={tr("aiModelCenterDialog.upstreamLicensePermitsPersonalStudyAnd")}
                              >
                                {tr("aiModelCenterDialog.noncommercial2")}
                              </span>
                            )}
                          </div>
                          <p className="ai-model-desc" title={modelText(model.id)?.licenseNotice}>{modelText(model.id)?.description ?? model.description}</p>
                          <div className="ai-model-foot">
                            <span>{tr("aiModelCenterDialog.license")} {model.license}</span>
                            <span>
                              SHA-256：{model.sha256.slice(0, 12)}…{model.sha256.slice(-6)}
                            </span>
                            {verifiedFlag === true && (
                              <span className="ai-verified-ok">
                                <CheckCircle2 size={11} aria-hidden="true" /> {tr("aiModelCenterDialog.integrityVerified")}
                              </span>
                            )}
                            {dl?.status === "failed" && dl.error && (
                              <span className="ai-dl-error">
                                {tr("aiModelCenterDialog.downloadFailed2")} {summarizeDownloadError(dl.error)}
                              </span>
                            )}
                          </div>
                          {isDownloading && dl && (
                            <div className="ai-dl-progress">
                              <div className="ai-progress-track">
                                <div
                                  className={`ai-progress-fill ${dl.status === "queued" ? "is-queued" : ""}`}
                                  style={{
                                    width:
                                      dl.status === "verifying"
                                        ? "99%"
                                        : dl.status === "queued"
                                          ? "8%"
                                          : `${Math.max(2, pct)}%`,
                                  }}
                                />
                              </div>
                              <span className="tnum">
                                {dl.status === "verifying"
                                  ? tr("aiModelCenterDialog.verifyingSha256")
                                  : dl.status === "queued"
                                    ? tr("aiModelCenterDialog.queued")
                                    : [
                                        `${pct}% (${formatBytes(dl.downloaded_bytes)} / ${formatBytes(dl.total_bytes || modelTotalBytes(model))})`,
                                        formatSpeed(dl.speed_bytes_per_sec),
                                        formatEta(dl.eta_seconds),
                                        dl.active_source,
                                      ]
                                        .filter(Boolean)
                                        .join(" · ")}
                              </span>
                            </div>
                          )}
                        </div>
                        <div className="ai-model-actions">
                          {model.installed ? (
                            <>
                              <button
                                type="button"
                                className="btn btn-glass btn-xs"
                                disabled={busyAction !== null}
                                onClick={() => void handleVerifyModel(model)}
                              >
                                <ShieldCheck size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.verify")}
                              </button>
                              {pendingDeleteKey === `catalog:${model.id}` ? (
                                <>
                                  <button
                                    type="button"
                                    className="btn btn-danger-soft btn-xs"
                                    disabled={busyAction !== null}
                                    aria-label={tr("aiModelCenterDialog.confirmDeletionOf", { modelName: modelName(model) })}
                                    onClick={() => void handleDeleteModel(model)}
                                  >
                                    <Trash2 size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.confirmDeletion")}
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-glass btn-xs"
                                    disabled={busyAction !== null}
                                    onClick={() => setPendingDeleteKey(null)}
                                  >
                                    {tr("aiModelCenterDialog.cancel")}
                                  </button>
                                </>
                              ) : (
                                <button
                                  type="button"
                                  className="btn btn-glass btn-xs"
                                  disabled={busyAction !== null}
                                  aria-label={tr("aiModelCenterDialog.delete", { modelName: modelName(model) })}
                                  onClick={() => setPendingDeleteKey(`catalog:${model.id}`)}
                                >
                                  <Trash2 size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.delete2")}
                                </button>
                              )}
                            </>
                          ) : (
                            <button
                              type="button"
                              className={`btn btn-xs ${
                                model.recommended_for_current_tier && !isCloudOnly
                                  ? "btn-accent"
                                  : "btn-glass"
                              }`}
                              disabled={busyAction !== null || isDownloading || isCloudOnly}
                              title={isCloudOnly ? tr("aiModelCenterDialog.runsOnlyOnCloudTiersT5") : undefined}
                              onClick={() => void handleDownloadModel(model)}
                            >
                              <Download size={12} aria-hidden="true" />
                              {isDownloading ? `${pct}%` : isCloudOnly ? tr("aiModelCenterDialog.cloudOnly") : tr("aiModelCenterDialog.download2")}
                            </button>
                          )}
                        </div>
                      </article>
                    );
                  })}
                </div>
              </section>
            </details>
          </div>

          {/* TAB 2: Performance & Advanced Settings */}
          <div
            id="ai-panel-settings"
            role="tabpanel"
            aria-labelledby="ai-tab-settings"
            className="ai-tab-panel"
            hidden={activeTab !== "settings"}
          >
            <section className="ai-tier-section" aria-label={tr("aiModelCenterDialog.modelPreference")}>
              <div className="ai-section-head">
                <span className="ai-section-title">{tr("aiModelCenterDialog.modelPreference")}</span>
                <div className="ai-filter-tabs" role="group" aria-label={tr("aiModelCenterDialog.qualityAndSpeed")}>
                  {MODEL_PREFERENCES.map(({ value, label }) => (
                    <button
                      key={value}
                      type="button"
                      className={`ai-filter-tab ${modelPreference === value ? "active" : ""}`}
                      aria-pressed={modelPreference === value}
                      disabled={busyAction !== null || !activeAccel}
                      onClick={() => void handleModelPreferenceChange(value)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <p className="ai-section-caption">
                {tr("aiModelCenterDialog.qualityFavorsPrecisionSpeedFavorsLighter")}
              </p>
            </section>

            <section className="ai-tier-section ai-mirror-section" aria-label={tr("aiModelCenterDialog.downloadPolicy")}>
              <div className="ai-section-head">
                <span className="ai-section-title">{tr("aiModelCenterDialog.downloadPolicy")}</span>
                <span className="ai-section-caption">
                  {tr("aiModelCenterDialog.forSlowOrFailedDownloadsTry")}
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-3" role="group" aria-label={tr("aiModelCenterDialog.changeDownloadSource")}>
                {MIRROR_OPTIONS.map((opt) => {
                  const selected = downloadMirror === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      className={`ai-tier-pill ${selected ? "selected" : ""}`}
                      aria-pressed={selected}
                      disabled={busyAction !== null}
                      onClick={() => void handleMirrorChange(opt.value)}
                    >
                      <span className="ai-tier-pill-code">{opt.code}</span>
                      <span className="ai-tier-pill-name">{opt.label}</span>
                      <span className="ai-tier-pill-hint">{opt.hint}</span>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="ai-tier-section" aria-label={tr("aiModelCenterDialog.changeHardwareTier")}>
              <div className="ai-section-head">
                <span className="ai-section-title">{tr("aiModelCenterDialog.hardwareTier")}</span>
                <span className="ai-section-caption">
                  {tr("aiModelCenterDialog.memoryFallback", { memory: apple ? tr("aiModelCenterDialog.unifiedMemory2") : tr("aiModelCenterDialog.vram2") })}
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-4" role="group" aria-label={tr("aiModelCenterDialog.aiPerformanceTier")}>
                {TIER_OPTIONS.map((opt) => {
                  const selected = (activeAccel?.runtime_config.tier_override ?? "auto") === opt.value;
                  const ramGB = apple && opt.value !== "auto" ? appleMemory[opt.value] : undefined;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      className={`ai-tier-pill ${selected ? "selected" : ""}`}
                      aria-pressed={selected}
                      disabled={busyAction !== null}
                      onClick={() => void handleTierChange(opt.value)}
                    >
                      <span className="ai-tier-pill-code">{opt.code}</span>
                      <span className="ai-tier-pill-name">{ramGB ? appleTierNames[opt.value] : opt.label}</span>
                      <span className="ai-tier-pill-hint">{ramGB ? tr("aiModelCenterDialog.appleMemory", { gb: ramGB }) : opt.hint}</span>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="ai-tier-section ai-exec-section" aria-label={apple ? tr("aiModelCenterDialog.memoryPolicy") : tr("aiModelCenterDialog.vramPolicy")}>
              <div className="ai-section-head">
                <span className="ai-section-title">{apple ? tr("aiModelCenterDialog.memoryPolicy") : tr("aiModelCenterDialog.vramPolicy")}</span>
                <span className="ai-section-caption">
                  {appleSerial ? tr("aiModelCenterDialog.unifiedMemoryCurrentlySupportsSequentialMode") : tr("aiModelCenterDialog.sequentialModeLoadsOneHeavyModel")}
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-3" role="group" aria-label={tr("aiModelCenterDialog.sequentialOrResident")}>
                {EXECUTION_MODE_OPTIONS.map((opt) => {
                  const selected = executionMode === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      className={`ai-tier-pill ${selected ? "selected" : ""}`}
                      aria-pressed={selected}
                      disabled={busyAction !== null || (appleSerial && opt.value !== "serial")}
                      onClick={() => void handleExecutionModeChange(opt.value)}
                    >
                      <span className="ai-tier-pill-code">{opt.code}</span>
                      <span className="ai-tier-pill-name">{opt.label}</span>
                      <span className="ai-tier-pill-hint">{opt.hint}</span>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="ai-tier-section ai-license-section" aria-label={tr("aiModelCenterDialog.licensesAndQuality")}>
              <div className="ai-section-head">
                <span className="ai-section-title">{tr("aiModelCenterDialog.licensePolicy")}</span>
                <span className="ai-section-caption">
                  {tr("aiModelCenterDialog.appliesImmediatelyAndDetectsInstalledWeights")}
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-2" role="group" aria-label={tr("aiModelCenterDialog.filterCommercialLicenses")}>
                <button
                  type="button"
                  className={`ai-tier-pill ${commercialOnly ? "selected" : ""}`}
                  aria-pressed={commercialOnly}
                  disabled={busyAction !== null || commercialOnlyLocked}
                  onClick={() => void handleLicensePolicyChange(true)}
                >
                  <span className="ai-tier-pill-code">
                    {commercialOnlyLocked ? tr("aiModelCenterDialog.commercialLocked") : tr("aiModelCenterDialog.commercial")}
                  </span>
                  <span className="ai-tier-pill-name">{tr("aiModelCenterDialog.commercialSafeWeightsOnly")}</span>
                  <span className="ai-tier-pill-hint">{tr("aiModelCenterDialog.mitApache20Bsd2")}</span>
                </button>
                {showPersonalTracks && (
                  <button
                    type="button"
                    className={`ai-tier-pill ${!commercialOnly ? "selected" : ""}`}
                    aria-pressed={!commercialOnly}
                    disabled={busyAction !== null}
                    onClick={() => void handleLicensePolicyChange(false)}
                  >
                    <span className="ai-tier-pill-code">{tr("aiModelCenterDialog.allExtended")}</span>
                    <span className="ai-tier-pill-name">{tr("aiModelCenterDialog.extendedAndPersonalWeights")}</span>
                    <span className="ai-tier-pill-hint">{tr("aiModelCenterDialog.addsSegformerB5For19Face")}</span>
                  </button>
                )}
              </div>
            </section>

            {hw && pool && (
              <section className="ai-tier-section" aria-label={tr("aiModelCenterDialog.localHardware")}>
                <div className="ai-section-head">
                  <span className="ai-section-title">{tr("aiModelCenterDialog.localHardware")}</span>
                </div>
                <div className="ai-settings-meta-box tnum">
                  <span>
                    {tr("aiModelCenterDialog.ramAvailable")} {formatMb(hw.ram_available_mb)} {tr("aiModelCenterDialog.total")} {formatMb(hw.ram_total_mb)}
                  </span>
                  <span>{tr("aiModelCenterDialog.precision")} {hw.gpu.fp16_supported ? tr("aiModelCenterDialog.fp16Acceleration") : "FP32 / INT8"}</span>
                  <span>
                    {tr("aiModelCenterDialog.scheduling")}
                    {pool.serial_mode
                      ? tr("aiModelCenterDialog.sequentialOneHeavyModel")
                      : pool.keep_resident
                        ? tr("aiModelCenterDialog.ultraResident")
                        : tr("aiModelCenterDialog.unloadAfterSIdle", { value: Math.round(pool.idle_unload_seconds) })}
                  </span>
                  {activeAccel?.models_dir && (
                    <span className="ai-models-path" title={activeAccel.models_dir}>
                      {tr("aiModelCenterDialog.localModels")} {activeAccel.models_dir}
                    </span>
                  )}
                </div>
              </section>
            )}
          </div>

          {/* TAB 3: Personal Generative & Cloud GPU */}
          <div
            id="ai-panel-generative"
            role="tabpanel"
            aria-labelledby="ai-tab-generative"
            className="ai-tab-panel"
            hidden={activeTab !== "generative"}
          >
            <p className="ai-section-caption">
              {tr("aiModelCenterDialog.localRemovalUsesLamaOrMi")}
            </p>

            {showPersonalTracks && personalBeautyGRPO && (
              <>
                <PersonalMaxQualityPanel
                  photoPath={photoPath}
                  commercialOnly={commercialOnly}
                  onNotice={(msg) => emitNotice("info", msg)}
                  syncVersion={personalCloudSyncVersion}
                  onCloudChanged={() => {
                    setCloudCardSyncVersion((v) => v + 1);
                    onPersonalEngineChanged?.();
                    void refresh(true);
                  }}
                  onCloudProbed={() => {
                    onPersonalEngineChanged?.();
                    void refresh(true);
                  }}
                />
              </>
            )}

            <CloudGpuCard
              onNotice={(msg) => emitNotice("info", msg)}
              syncVersion={cloudCardSyncVersion}
              onCloudChanged={() => {
                setPersonalCloudSyncVersion((v) => v + 1);
                onPersonalEngineChanged?.();
                void refresh(true);
              }}
              defaultCollapsed={Boolean(personalBeautyGRPO)}
              sharedWithPersonal={Boolean(personalBeautyGRPO)}
            />
          </div>
        </div>
      </div>
    </dialog>
  );
}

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
  { value: "auto", code: "AUTO", label: "自动推荐", hint: "按硬件自动匹配" },
  { value: "lite", code: "T0", label: "轻量兼容", hint: "<4GB 核显/CPU" },
  { value: "standard", code: "T1", label: "均衡标准", hint: "4~6GB 显存" },
  { value: "pro", code: "T2", label: "专业 8GB", hint: "8GB 独显 (RTX 2080/4060)" },
  { value: "pro_max", code: "T3", label: "专业进阶 12GB", hint: "12GB 独显 (RTX 3060/4070)" },
  { value: "ultra", code: "T4", label: "旗舰 16-24GB", hint: "16~24GB 本地或云端 L4" },
  { value: "cloud_studio", code: "T5", label: "云端工作室", hint: "40~48GB 云卡 (A100 40G/L40S)" },
  { value: "cloud_flagship", code: "T6", label: "云端旗舰", hint: "80~96GB+ 云卡 (Colab G4/A100/H100)" },
];

const EXECUTION_MODE_OPTIONS: ReadonlyArray<{
  value: ExecutionMode;
  code: string;
  label: string;
  hint: string;
}> = [
  { value: "serial", code: "SERIAL", label: "严格串行", hint: "默认 · 每次仅运行一个重模型" },
  { value: "auto", code: "AUTO", label: "智能均衡", hint: "按档位预算自动释放模型" },
  { value: "resident", code: "RESIDENT", label: "多模型常驻", hint: "保留模型以减少重复加载" },
];

const MODEL_PREFERENCES: ReadonlyArray<{ value: ModelPreference; label: string }> = [
  { value: "quality", label: "质量优先" },
  { value: "efficiency", label: "效率优先" },
];

const MIRROR_OPTIONS: ReadonlyArray<{
  value: DownloadMirrorMode;
  code: string;
  label: string;
  hint: string;
}> = [
  { value: "auto", code: "AUTO", label: "智能回退", hint: "直连异常或过慢自动切 hf-mirror.com，多线程分片加速" },
  { value: "hf_mirror", code: "CN", label: "国内镜像优先", hint: "hf-mirror.com 多线程分片高速直连" },
  { value: "official", code: "HF", label: "HuggingFace 官方", hint: "仅官方源直连" },
];

const SLOT_ORDER = EDITOR_CAPABILITY_SLOTS;
const availableInEditor = isModelAvailableInEditor;

const SLOT_META: Record<CapabilitySlot, { title: string; subtitle: string; fallback: string }> = {
  matte: {
    title: "BiRefNet 发丝抠图",
    subtitle: "高精度前景 Alpha Matte 与发丝分离",
    fallback: "MediaPipe v3",
  },
  face_parsing: {
    title: "精密五官与发际线解析",
    subtitle: "皮肤/发际线/眼镜框/唇妆/耳饰/颈部 19 类分离（商用模式走 SCHP ATR-18 + FaceMesh，扩展模式解锁 SegFormer-B5）",
    fallback: "SCHP ATR-18 / FaceMesh",
  },
  human_parsing: {
    title: "SCHP ATR-18 全身人体解析",
    subtitle: "18 类衣服/裙裤/鞋靴/四肢裸露皮肤与头发分离",
    fallback: "MediaPipe 6 类分割",
  },
  face_detector: {
    title: "YuNet 多尺度人脸补检",
    subtitle: "补检远景小脸与多人合照人脸",
    fallback: "FaceMesh 全图检测",
  },
  demographics: {
    title: "FairFace ViT 年龄与性别保护",
    subtitle: "儿童、长辈与男女分龄精修保护",
    fallback: "解剖比例属性估计",
  },
  scene_parsing: {
    title: "UperNet-ConvNeXt ADE20K 场景分割",
    subtitle: "150 类精准识别真实天空并隔离招牌与建筑",
    fallback: "景深色彩天空估计",
  },
  depth: {
    title: "Depth Anything 3 / V2 3D 景深",
    subtitle: "近实远虚连续弥散圆光学散景与天空抑制",
    fallback: "2D 前景保护虚化",
  },
  inpaint: {
    title: "LaMa / MI-GAN 结构消除",
    subtitle: "局部消除路人和杂物",
    fallback: "需安装消除模型",
  },
  relight: {
    title: "Metric3D v2 3D 表面法线重打光",
    subtitle: "3D 面部与人体法线重建，保留真实毛孔质感",
    fallback: "Depth 物理法线重打光",
  },
  restore: {
    title: "SCUNet / NAFNet 降噪去模糊",
    subtitle: "分块处理，保留原片纹理",
    fallback: "高频保真引导降噪",
  },
  face_restore: {
    title: "CodeFormer 糊片人脸重建",
    subtitle: "跑焦/模糊人脸高保真挽救（扩展模式解锁 CodeFormer，商用模式走安全高频清晰化）",
    fallback: "温和轮廓清晰度恢复",
  },
  face_embed: {
    title: "人脸身份一致性门禁",
    subtitle: "保护五官身份不漂移",
    fallback: "几何五官一致性校验",
  },
  body_pose: {
    title: "全身骨骼姿态",
    subtitle: "内置 MediaPipe Pose 33 点全身骨骼美型",
    fallback: "MediaPipe Pose Full",
  },
  interactive_seg: {
    title: "SAM 2.1 交互式选区抠图",
    subtitle: "点选/框选即时精准分割局部区域",
    fallback: "边缘引导笔刷选区",
  },
  generative_retouch: {
    title: "生成式人像精修",
    subtitle: "默认使用三频带非破坏性皮肤微结构精修引擎",
    fallback: "三频带物理精修引擎",
  },
  generative_edit: {
    title: "Qwen-Image-Edit-2511 指令修图",
    subtitle: "20B 多图身份一致编辑（本地 16G+ / 云端全 BF16）",
    fallback: "局部非破坏编辑",
  },
  generative_relight: {
    title: "生成式影棚光场重打光",
    subtitle: "默认使用 Metric3D v2 3D 表面法线物理布光",
    fallback: "Metric3D v2 3D 物理布光",
  },
  neural_color_match: {
    title: "神经 3D-LUT 影调迁移",
    subtitle: "纯数学色彩直方图与 3D-LUT 影调匹配",
    fallback: "内置 3D-LUT 影调匹配",
  },
  culling_iq: {
    title: "SigLIP 2 智能选片与语义聚类",
    subtitle: "连拍去重、同场景聚类与构图语义检索",
    fallback: "清晰度/闭眼启发式选片",
  },
  vlm_agent: {
    title: "Gemma 4 / Qwen3-VL 多模态修图大脑",
    subtitle: "看图诊片、自然语言指令规划修图参数",
    fallback: "内置规则诊断引擎",
  },
};

const TIER_BADGE_LABELS: Record<HardwareTier, string> = {
  lite: "T0 轻量",
  standard: "T1 标准",
  pro: "T2 专业 8G",
  pro_max: "T3 进阶 12G",
  ultra: "T4 旗舰 16-24G",
  cloud_studio: "T5 云端 40-48G",
  cloud_flagship: "T6 云端 80-96G+",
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
  cpu: "CPU 推理",
};

const MIRROR_SHORT_LABELS: Record<DownloadMirrorMode, string> = {
  auto: "智能源",
  hf_mirror: "国内镜像",
  official: "官方源",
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
  if (rounded < 60) return `剩余 ${rounded} 秒`;
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins < 60) {
    return secs > 0 ? `剩余 ${mins} 分 ${secs} 秒` : `剩余 ${mins} 分钟`;
  }
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? `剩余 ${hrs} 小时 ${remMins} 分` : `剩余 ${hrs} 小时`;
}

function formatTierProfileLabel(tierCode: string, label: string): string {
  const trimmed = label.trim();
  if (!trimmed) return tierCode;
  if (trimmed.toUpperCase().startsWith(tierCode.toUpperCase())) {
    return trimmed;
  }
  return `${tierCode} · ${trimmed}`;
}

function summarizeDownloadError(raw: string | null | undefined): string {
  if (!raw) return "网络连接异常";
  const lower = raw.toLowerCase();
  if (lower.includes("timeout") || lower.includes("timed out")) {
    return "连接超时（建议切换国内镜像 hf-mirror.com 重试）";
  }
  if (lower.includes("connect") || lower.includes("dns") || lower.includes("reset") || lower.includes("eof")) {
    return "下载连接中断（支持断点续传，可点击重试或切国内镜像）";
  }
  if (lower.includes("sha-256")) {
    return "文件完整性校验未通过，请重试下载";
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
    return "本地 AI 引擎尚未就绪，正在自动重试或可稍后点击右上角「刷新」";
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
            name: m.name,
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
            ? `「${newlyCompleted[0].slotTitle}」下载完成并已自动应用到修图引擎`
            : `「${newlyCompleted[0].slotTitle}」等 ${newlyCompleted.length} 个模型已下载并自动生效`;
        emitNotice("success", label);
      } else if (newlyFailed.length > 0) {
        emitNotice(
          "warn",
          `「${newlyFailed[0].name}」下载失败，可点击上方「切换国内镜像并重试」`,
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
              setError("本地 AI 引擎启动超时，请稍候点击右上角「刷新」重试");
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
    (apple && hw.profiles[tier]?.label) || TIER_BADGE_LABELS[tier];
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
            ? `已切换为自动档位（${tierBadge(next.hardware.effective_tier)}）`
            : `已切换为 ${tierBadge(next.hardware.effective_tier)} 运行档位`,
        );
      },
      "切换硬件档位失败",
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
        emitNotice("success", `已切换为「${preference === "quality" ? "质量优先" : "效率优先"}」`);
      },
      "切换模型偏好失败",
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
        emitNotice("success", `已切换为${picked?.label ?? mode}`);
      },
      apple ? "切换内存调度模式失败" : "切换显存调度模式失败",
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
            ? "已开启仅商用安全权重模式（MIT / Apache-2.0 / BSD-2-Clause）"
            : "已开放扩展协议权重（个人/非商测试用，已标注协议等级）",
        );
      },
      "切换模型授权策略失败",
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
            ? `模型下载源已切换为：${picked?.label ?? mirrorMode}（进行中的任务会自动切源续传）`
            : `模型下载源已切换为：${picked?.label ?? mirrorMode}`,
        );
      },
      "切换模型下载源失败",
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
        const pickedModel = modelId ? modelsById.get(modelId)?.name ?? modelId : "随档位自动推荐";
        emitNotice("success", `「${slotName}」已切换为：${pickedModel}`);
      },
      "切换槽位模型失败",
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
          res.unloaded > 0 ? `已卸载 ${res.unloaded} 个模型` : "当前没有已加载的模型",
        );
      },
      apple ? "释放内存失败" : "释放显存失败",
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
            `已加入后台下载队列（共 ${startedCount} 项，多线程分片加速完成，完成后自动应用）`,
          );
        } else {
          emitNotice("success", "当前档位推荐模型均已安装并生效");
        }
      },
      "一键下载推荐包失败",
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
        emitNotice("info", `已开始后台下载「${model.name}」，完成后将自动生效`);
      },
      `下载 ${model.name} 失败`,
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
          throw new Error(firstReason || "重试下载失败");
        }
        if (rejected.length > 0) {
          setError(
            firstReason
              ? `部分模型重试失败：${firstReason}`
              : `${rejected.length} 个模型重试失败`,
          );
          emitNotice(
            "warn",
            switchToCnMirror
              ? `已切换国内镜像 (hf-mirror.com) 并重新下载 ${startedCount}/${targets.length} 个失败模型（${rejected.length} 个启动失败）`
              : `已重新开始下载 ${startedCount}/${targets.length} 个失败模型（${rejected.length} 个启动失败）`,
          );
          return;
        }
        emitNotice(
          "info",
          switchToCnMirror
            ? `已切换国内镜像 (hf-mirror.com) 并重新下载 ${startedCount} 个失败模型`
            : `已重新开始下载 ${startedCount} 个失败模型`,
        );
      },
      "重试下载失败",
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
          res.verified ? `${model.name} SHA-256 完整性校验通过` : `${model.name} SHA-256 校验不匹配，建议删除后重下`,
        );
      },
      "校验模型失败",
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
        emitNotice("info", `已移除本地模型「${model.name}」`);
      },
      "删除模型失败",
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
    ? formatTierProfileLabel(hw.active_profile.tier_code, hw.active_profile.label)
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
              <h2 id="ai-center-title">模型管理</h2>
              <p className="ai-center-subtitle">
                {hw
                  ? `${hw.gpu.name} · ${hw.active_profile.label} · 下载完成后自动生效，无需重启`
                  : "纯本地离线推理 · 按需自动加载 · 模型完整性校验"}
              </p>
            </div>
          </div>
          <div className="ai-center-header-actions">
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => void refresh()}
              disabled={loading}
              title="重新探测硬件与本地模型目录"
            >
              <RefreshCw size={13} className={loading ? "ai-spin" : undefined} aria-hidden="true" /> 刷新
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={onClose}
              aria-label="关闭模型中心"
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
        </header>

        {(waitingForEngine || (engineStarting && models.length === 0 && !error)) && (
          <div className="ai-center-notice tone-info" role="status">
            <Loader2 size={14} className="ai-spin" aria-hidden="true" />
            <span>本地 AI 引擎正在启动中，首次加载约需数秒，就绪后将自动刷新…</span>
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
              aria-label="关闭错误提示"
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
              aria-label="关闭通知"
            >
              <X size={13} aria-hidden="true" />
            </button>
          </div>
        )}

        {hw && pool && (
          <section className="ai-hardware-card" aria-label={apple ? "硬件加速与统一内存状态" : "硬件加速与显存池状态"}>
            <div className="ai-hardware-top">
              <div className="ai-gpu-name-row">
                <span className="ai-readiness-headline">
                  {apple && missingRecommendedModels.length > 0 ? (
                    <strong>
                      推荐模型已安装 {downloadableRecommended.length - missingRecommendedModels.length} / {downloadableRecommended.length}
                    </strong>
                  ) : readiness.totalCoreCount > 0 ? (
                    readiness.appliedCount >= readiness.totalCoreCount ? (
                      <>
                        <CheckCircle2 size={15} className="ai-ok-icon" aria-hidden="true" />
                        <strong>
                          全部 {readiness.appliedCount} 项核心 AI 能力已生效
                        </strong>
                      </>
                    ) : (
                      <strong>
                        已生效 {readiness.appliedCount} / {readiness.totalCoreCount} 项核心 AI 能力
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
                    正在下载 ({downloadSummary.activeCount} 项 · {overallDownloadPct}%)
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
                      ? "正在加入下载队列…"
                      : `一键下载 ${hw.active_profile.tier_code} 推荐包 (${missingNotDownloadingModels.length}${missingTotalBytes > 0 ? ` · ${formatBytes(missingTotalBytes)}` : ""})`}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-glass btn-xs ai-ready-btn"
                    disabled
                  >
                    <CheckCircle2 size={13} aria-hidden="true" />
                    {hw.active_profile.tier_code} 推荐包已就绪
                  </button>
                )}

                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={busyAction !== null || pool.loaded_count === 0}
                  onClick={() => void handleUnloadAll()}
                  title="卸载已加载的模型"
                >
                  {apple ? "释放内存" : "释放显存"} ({pool.loaded_count})
                </button>
              </div>
            </div>

            <div className="ai-gpu-meta tnum">
              <span>{hw.gpu.name}</span>
              <span>{BACKEND_LABELS[hw.gpu.backend] ?? hw.selected_provider}</span>
              <span>
                {apple
                  ? `统一内存 ${formatMb(hw.ram_total_mb)}`
                  : `显存：${hw.gpu.vram_total_mb > 0 ? formatMb(hw.gpu.vram_total_mb) : "共享内存"}`}
              </span>
              <span>
                {apple ? "模型预估" : "已占"} {pool.used_vram_mb} MB /{" "}
                {pool.vram_budget_mb > 0 ? `${pool.vram_budget_mb} MB 预算上限` : "CPU 模式"}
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
                {apple ? "上次回退" : `OOM 自愈熔断记录 (${pool.oom_events} 次)`}：{pool.last_fallback_reason}
              </p>
            )}
          </section>
        )}

        {showDownloadTray && (
          <section className="ai-download-tray" aria-label="模型下载进度与状态">
            {downloadSummary.activeCount > 0 && (
              <div className="ai-download-tray-block">
                <div className="ai-download-tray-head">
                  <div className="ai-download-tray-title">
                    <Loader2 size={14} className="ai-spin" aria-hidden="true" />
                    <strong>
                      正在后台下载 {downloadSummary.activeCount} 个模型 · 总进度 {overallDownloadPct}%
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
                        title="立即切换到国内镜像 hf-mirror.com 并无缝续传当前任务"
                      >
                        切国内镜像加速
                      </button>
                    )}
                    <span className="ai-section-caption">
                      关闭窗口也会继续下载，完成后自动生效
                    </span>
                    <button
                      type="button"
                      className="btn btn-glass btn-xs ai-tray-toggle-btn"
                      aria-expanded={isDownloadQueueExpanded}
                      onClick={() => setDownloadDetailsOpen(!isDownloadQueueExpanded)}
                    >
                      {isDownloadQueueExpanded ? (
                        <>
                          <ChevronDown size={12} aria-hidden="true" /> 收起明细
                        </>
                      ) : (
                        <>
                          <ChevronRight size={12} aria-hidden="true" /> 展开明细 ({downloadSummary.activeCount})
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
                          ? "正在校验 SHA-256…"
                          : dl?.status === "queued"
                            ? "排队等待中…"
                            : `${pct}% · ${formatBytes(dl?.downloaded_bytes ?? 0)} / ${formatBytes(dl?.total_bytes || modelTotalBytes(model))}${itemSpeed ? ` · ${itemSpeed}` : ""}${itemEta ? ` · ${itemEta}` : ""}${itemHost}`;
                      return (
                        <div key={model.id} className="ai-download-queue-item">
                          <div className="ai-download-queue-row">
                            <span className="ai-download-queue-name">
                              <strong>{slotTitle}</strong>
                              <small>{model.name}</small>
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
                    <strong>有 {downloadSummary.failedCount} 个模型下载失败</strong>
                  </div>
                  <div className="ai-model-actions">
                    {downloadMirror !== "hf_mirror" && (
                      <button
                        type="button"
                        className="btn btn-accent btn-xs"
                        disabled={busyAction !== null}
                        onClick={() => void handleRetryFailed(true)}
                      >
                        <RotateCcw size={12} aria-hidden="true" /> 切国内镜像并重试
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={busyAction !== null}
                      onClick={() => void handleRetryFailed(false)}
                    >
                      <RotateCcw size={12} aria-hidden="true" /> 重试失败项
                    </button>
                  </div>
                </div>
                <div className="ai-download-failed-list">
                  {downloadSummary.failedModels.map((model) => (
                    <div key={model.id} className="ai-download-failed-row">
                      <span>
                        <strong>{SLOT_META[model.slot]?.title ?? model.name}</strong>：
                        {summarizeDownloadError(model.download?.error)}
                      </span>
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={busyAction !== null}
                        onClick={() => void handleDownloadModel(model)}
                      >
                        重试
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
                      刚刚下载完成并自动生效：
                      <strong>{recentlyCompleted.map((item) => item.slotTitle).join("、")}</strong>
                    </span>
                  </div>
                  <button
                    type="button"
                    className="ai-banner-dismiss"
                    onClick={() => setRecentlyCompleted([])}
                    aria-label="关闭已完成提示"
                  >
                    <X size={13} aria-hidden="true" />
                  </button>
                </div>
              </div>
            )}
          </section>
        )}

        <nav className="ai-center-tabs" role="tablist" aria-label="模型管理分区">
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
            <span>能力模型</span>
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
            <span>性能设置</span>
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
            <span>云端算力</span>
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
              <section className="ai-slots-section" aria-label="能力槽位路由矩阵">
                <div className="ai-section-head">
                  <span className="ai-section-title">
                    <Layers size={13} aria-hidden="true" /> AI 核心能力模型
                  </span>
                  <div className="ai-filter-tabs" role="group" aria-label="能力状态筛选">
                    <button
                      type="button"
                      className={`ai-filter-tab ${capFilter === "all" ? "active" : ""}`}
                      aria-pressed={capFilter === "all"}
                      onClick={() => setCapFilter("all")}
                    >
                      全部 ({readiness.totalCoreCount})
                    </button>
                    <button
                      type="button"
                      className={`ai-filter-tab ${capFilter === "applied" ? "active" : ""}`}
                      aria-pressed={capFilter === "applied"}
                      onClick={() => setCapFilter("applied")}
                    >
                      已生效 ({readiness.appliedCount})
                    </button>
                    {readiness.downloadingCoreCount > 0 && (
                      <button
                        type="button"
                        className={`ai-filter-tab ${capFilter === "downloading" ? "active" : ""}`}
                        aria-pressed={capFilter === "downloading"}
                        onClick={() => setCapFilter("downloading")}
                      >
                        下载中 ({readiness.downloadingCoreCount})
                      </button>
                    )}
                    <button
                      type="button"
                      className={`ai-filter-tab ${capFilter === "missing" ? "active" : ""}`}
                      aria-pressed={capFilter === "missing"}
                      onClick={() => setCapFilter("missing")}
                    >
                      待下载 ({readiness.missingCoreCount})
                    </button>
                  </div>
                </div>

                <p className="ai-section-caption">
                  已安装的模型按需加载，缺少模型时使用内置算法。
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
                                  {apple ? (APPLE_SESSION_LABELS[provider ?? ""] ?? "已加载") : "显存驻留 · 已生效"}
                                </span>
                              ) : state.installed ? (
                                <span className="ai-slot-dot ready">已生效</span>
                              ) : activeDlModel ? (
                                <span className="ai-slot-dot downloading tnum">
                                  {activeDlModel.download?.status === "queued"
                                    ? "排队等待"
                                    : activeDlModel.download?.status === "verifying"
                                      ? "校验中"
                                      : `下载中 ${dlPct}%`}
                                </span>
                              ) : failedDlModel ? (
                                <span className="ai-slot-dot failed">下载失败</span>
                              ) : (
                                <span className="ai-slot-dot fallback">回退 v3</span>
                              )}
                              {isUpgradingSlot && activeDlModel && (
                                <span className="ai-slot-dot downloading tnum">
                                  {activeDlModel.download?.status === "queued"
                                    ? "升级排队中"
                                    : activeDlModel.download?.status === "verifying"
                                      ? "升级校验中"
                                      : `升级下载 ${dlPct}%`}
                                </span>
                              )}
                            </div>

                            <div className="ai-capability-status-line">
                              {state.installed ? (
                                <>
                                  <span className="ai-applied-detail">
                                    <CheckCircle2 size={12} aria-hidden="true" />
                                    当前生效：{state.active_model_name}（修图时自动调用）
                                  </span>
                                  {isUpgradingSlot && activeDlModel && (
                                    <span className="ai-downloading-detail ai-upgrade-detail tnum">
                                      {activeDlModel.download?.status === "queued"
                                        ? `正在排队下载升级版：${activeDlModel.name}，完成后自动切换`
                                        : activeDlModel.download?.status === "verifying"
                                          ? `正在校验升级版：${activeDlModel.name}，即将自动切换`
                                          : `正在下载升级版：${activeDlModel.name}（${activeDlMeta}），完成后自动切换`}
                                    </span>
                                  )}
                                </>
                              ) : activeDlModel ? (
                                <span className="ai-downloading-detail tnum">
                                  {activeDlModel.download?.status === "queued"
                                    ? `正在排队下载 ${activeDlModel.name}，完成后将自动切换生效`
                                    : activeDlModel.download?.status === "verifying"
                                      ? `正在校验 ${activeDlModel.name}，即将自动切换生效`
                                      : `正在下载 ${activeDlModel.name}（${activeDlMeta}），完成后将自动切换生效`}
                                </span>
                              ) : failedDlModel ? (
                                <span className="ai-dl-error">
                                  {summarizeDownloadError(failedDlModel.download?.error)}
                                </span>
                              ) : (
                                <span className="ai-fallback-detail">
                                  当前使用内置算法（{meta.fallback}）
                                  {suggestedDownload
                                    ? ` · 可下载 ${suggestedDownload.name} (${formatBytes(modelTotalBytes(suggestedDownload))})`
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
                                <RotateCcw size={12} aria-hidden="true" /> 重试
                              </button>
                            ) : !state.installed && !activeDlModel && suggestedDownload ? (
                              <button
                                type="button"
                                className="btn btn-accent btn-xs"
                                disabled={busyAction !== null}
                                onClick={() => void handleDownloadModel(suggestedDownload)}
                              >
                                <Download size={12} aria-hidden="true" />
                                {busyAction === `dl:${suggestedDownload.id}` ? "启动中…" : "下载"}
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
                                <span>管理</span>
                              </button>
                            )}
                          </div>
                        </div>

                        {isExpanded && (
                          <div className="ai-capability-drawer">
                            <p className="ai-slot-sub">{meta.subtitle}</p>
                            <div className="ai-capability-drawer-controls">
                              <select
                                aria-label={`${meta.title}模型选择`}
                                className="ai-slot-select"
                                value={selectedOverride}
                                disabled={busyAction !== null}
                                onChange={(e) =>
                                  void handleSlotOverride(slot, e.target.value ? e.target.value : null)
                                }
                              >
                                <option value="">随当前档位自动推荐</option>
                                {slotModels.map((m) => {
                                  const blockedByPolicy = commercialOnly && !m.commercial_ok;
                                  return (
                                    <option key={m.id} value={m.id} disabled={blockedByPolicy}>
                                      {m.name} ({m.installed ? "已安装" : `${formatBytes(modelTotalBytes(m))} 未下载`}
                                      {!m.commercial_ok ? " · 非商用" : ""})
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
                                    <ShieldCheck size={12} aria-hidden="true" /> 校验
                                  </button>
                                  {pendingDeleteKey === `slot:${slot}:${activeModelSpec.id}` ? (
                                    <>
                                      <button
                                        type="button"
                                        className="btn btn-danger-soft btn-xs"
                                        disabled={busyAction !== null}
                                        aria-label={`确认删除 ${activeModelSpec.name}`}
                                        onClick={() => void handleDeleteModel(activeModelSpec)}
                                      >
                                        <Trash2 size={12} aria-hidden="true" /> 确认删除
                                      </button>
                                      <button
                                        type="button"
                                        className="btn btn-glass btn-xs"
                                        disabled={busyAction !== null}
                                        onClick={() => setPendingDeleteKey(null)}
                                      >
                                        取消
                                      </button>
                                    </>
                                  ) : (
                                    <button
                                      type="button"
                                      className="btn btn-glass btn-xs"
                                      disabled={busyAction !== null}
                                      aria-label={`删除 ${activeModelSpec.name}`}
                                      onClick={() => setPendingDeleteKey(`slot:${slot}:${activeModelSpec.id}`)}
                                    >
                                      <Trash2 size={12} aria-hidden="true" /> 删除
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
                    <p className="ai-empty-note">当前筛选条件下没有对应的 AI 能力项。</p>
                  )}
                </div>

                {readiness.builtinSlots.length > 0 && (
                  <details className="ai-disclosure">
                    <summary className="ai-disclosure-summary">
                      <span>已内置基础能力（无需额外下载，{readiness.builtinSlots.length} 项）</span>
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
                  <HardDrive size={13} aria-hidden="true" /> 模型文件仓库（{models.length} 项 ·
                  选版本 / SHA-256 校验 / 删除）
                </span>
              </summary>
              <section className="ai-catalog-section" aria-label="开源 ONNX 模型清单">
                <div className="ai-catalog-header">
                  {activeAccel?.models_dir && (
                    <p className="ai-models-path" title={activeAccel.models_dir}>
                      本地存储位置：{activeAccel.models_dir}
                    </p>
                  )}
                  <div className="ai-filter-tabs" role="group" aria-label="模型槽位筛选">
                    {(
                      [
                        ["all", "全部模型"],
                        ["matte", "发丝抠图"],
                        ["face_parsing", "五官发际线"],
                        ["human_parsing", "人体解析"],
                        ["face_detector", "多尺度人脸"],
                        ["demographics", "年龄性别"],
                        ["scene_parsing", "全景场景"],
                        ["depth", "3D 景深"],
                        ["inpaint", "结构消除"],
                        ["relight", "3D 法线打光"],
                        ["restore", "降噪去模糊"],
                        ["interactive_seg", "交互选区"],
                        ["culling_iq", "智能选片"],
                        ["vlm_agent", "修图大脑"],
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
                            <strong>{model.name}</strong>
                            <span className="ai-model-tag">{tierBadge(model.tier)}</span>
                            <span className="ai-model-tag">{model.precision.toUpperCase()}</span>
                            <span className="ai-model-tag">{formatBytes(modelTotalBytes(model))}</span>
                            {model.active_for_slot && (
                              <span className="ai-model-tag resident">当前已应用</span>
                            )}
                            {model.recommended_for_current_tier && !isCloudOnly && (
                              <span className="ai-model-tag recommended">
                                <Sparkles size={10} aria-hidden="true" /> 当前推荐
                              </span>
                            )}
                            {isCloudOnly && (
                              <span className="ai-model-tag">仅云端算力档</span>
                            )}
                            {licenseTier === "commercial_safe" ? (
                              <span
                                className="ai-model-tag commercial-safe"
                                title={`宽松商用开源协议：${model.license}`}
                              >
                                商用合规
                              </span>
                            ) : licenseTier === "conditional_community" ? (
                              <span
                                className="ai-model-tag conditional-community"
                                title="条件社区协议，商业使用需逐项法务核验"
                              >
                                条件社区
                              </span>
                            ) : (
                              <span
                                className="ai-model-tag noncommercial"
                                title="上游原始模型为非商用开源协议，仅供个人学习与研究"
                              >
                                非商用协议
                              </span>
                            )}
                          </div>
                          <p className="ai-model-desc">{model.description}</p>
                          <div className="ai-model-foot">
                            <span>协议：{model.license}</span>
                            <span>
                              SHA-256：{model.sha256.slice(0, 12)}…{model.sha256.slice(-6)}
                            </span>
                            {verifiedFlag === true && (
                              <span className="ai-verified-ok">
                                <CheckCircle2 size={11} aria-hidden="true" /> 完整性已校验
                              </span>
                            )}
                            {dl?.status === "failed" && dl.error && (
                              <span className="ai-dl-error">
                                下载失败：{summarizeDownloadError(dl.error)}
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
                                  ? "正在校验 SHA-256…"
                                  : dl.status === "queued"
                                    ? "排队等待中…"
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
                                <ShieldCheck size={12} aria-hidden="true" /> 校验
                              </button>
                              {pendingDeleteKey === `catalog:${model.id}` ? (
                                <>
                                  <button
                                    type="button"
                                    className="btn btn-danger-soft btn-xs"
                                    disabled={busyAction !== null}
                                    aria-label={`确认删除 ${model.name}`}
                                    onClick={() => void handleDeleteModel(model)}
                                  >
                                    <Trash2 size={12} aria-hidden="true" /> 确认删除
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-glass btn-xs"
                                    disabled={busyAction !== null}
                                    onClick={() => setPendingDeleteKey(null)}
                                  >
                                    取消
                                  </button>
                                </>
                              ) : (
                                <button
                                  type="button"
                                  className="btn btn-glass btn-xs"
                                  disabled={busyAction !== null}
                                  aria-label={`删除 ${model.name}`}
                                  onClick={() => setPendingDeleteKey(`catalog:${model.id}`)}
                                >
                                  <Trash2 size={12} aria-hidden="true" /> 删除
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
                              title={isCloudOnly ? "该模型仅在云端算力档 (T5/T6) 运行，无需下载到本机" : undefined}
                              onClick={() => void handleDownloadModel(model)}
                            >
                              <Download size={12} aria-hidden="true" />
                              {isDownloading ? `${pct}%` : isCloudOnly ? "仅云端" : "下载"}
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
            <section className="ai-tier-section" aria-label="模型偏好">
              <div className="ai-section-head">
                <span className="ai-section-title">模型偏好</span>
                <div className="ai-filter-tabs" role="group" aria-label="质量与效率">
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
                质量优先使用当前档位的高精度模型，效率优先使用轻量模型。
              </p>
            </section>

            <section className="ai-tier-section ai-mirror-section" aria-label="模型下载源策略">
              <div className="ai-section-head">
                <span className="ai-section-title">模型下载源策略</span>
                <span className="ai-section-caption">
                  如果下载缓慢或失败，可切换国内镜像 (hf-mirror.com)，下载后均强制执行 SHA-256 校验
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-3" role="group" aria-label="模型下载源切换">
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

            <section className="ai-tier-section" aria-label="硬件运行档位切换">
              <div className="ai-section-head">
                <span className="ai-section-title">硬件档位</span>
                <span className="ai-section-caption">
                  缺少权重或{apple ? "统一内存" : "显存"}不足时自动回退
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-4" role="group" aria-label="AI 引擎性能档位">
                {TIER_OPTIONS.map((opt) => {
                  const selected = (activeAccel?.runtime_config.tier_override ?? "auto") === opt.value;
                  const profile = apple && opt.value !== "auto" && !opt.value.startsWith("cloud_")
                    ? hw.profiles[opt.value] : undefined;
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
                      <span className="ai-tier-pill-name">{profile?.label.replace(/^T\d+ · /, "") ?? opt.label}</span>
                      <span className="ai-tier-pill-hint">{profile?.summary ?? opt.hint}</span>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="ai-tier-section ai-exec-section" aria-label={apple ? "内存调度模式" : "显存调度模式"}>
              <div className="ai-section-head">
                <span className="ai-section-title">{apple ? "内存调度模式" : "显存调度模式"}</span>
                <span className="ai-section-caption">
                  {appleSerial ? "当前统一内存仅启用严格串行" : "严格串行按阶段逐个加载并卸载重模型"}
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-3" role="group" aria-label="串行或常驻调度切换">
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

            <section className="ai-tier-section ai-license-section" aria-label="模型协议与画质策略">
              <div className="ai-section-head">
                <span className="ai-section-title">模型协议选择</span>
                <span className="ai-section-caption">
                  按使用场景自由切换，立即生效并自动识别本机已下载权重
                </span>
              </div>
              <div className="ai-tier-pills ai-pills-2" role="group" aria-label="模型商业授权筛选">
                <button
                  type="button"
                  className={`ai-tier-pill ${commercialOnly ? "selected" : ""}`}
                  aria-pressed={commercialOnly}
                  disabled={busyAction !== null || commercialOnlyLocked}
                  onClick={() => void handleLicensePolicyChange(true)}
                >
                  <span className="ai-tier-pill-code">
                    {commercialOnlyLocked ? "COMMERCIAL · LOCKED" : "COMMERCIAL"}
                  </span>
                  <span className="ai-tier-pill-name">仅商用合规权重</span>
                  <span className="ai-tier-pill-hint">严格仅用 MIT / Apache-2.0 / BSD-2-Clause 权重（发际线由 SCHP ATR-18 驱动）</span>
                </button>
                {showPersonalTracks && (
                  <button
                    type="button"
                    className={`ai-tier-pill ${!commercialOnly ? "selected" : ""}`}
                    aria-pressed={!commercialOnly}
                    disabled={busyAction !== null}
                    onClick={() => void handleLicensePolicyChange(false)}
                  >
                    <span className="ai-tier-pill-code">ALL · 扩展模式</span>
                    <span className="ai-tier-pill-name">完整扩展 / 个人叠加权重</span>
                    <span className="ai-tier-pill-hint">额外解锁 SegFormer-B5 19 类五官发际线、Sapiens 等扩展模型</span>
                  </button>
                )}
              </div>
            </section>

            {hw && pool && (
              <section className="ai-tier-section" aria-label="本机硬件信息">
                <div className="ai-section-head">
                  <span className="ai-section-title">本机硬件信息</span>
                </div>
                <div className="ai-settings-meta-box tnum">
                  <span>
                    系统内存：可用 {formatMb(hw.ram_available_mb)} / 总计 {formatMb(hw.ram_total_mb)}
                  </span>
                  <span>计算精度：{hw.gpu.fp16_supported ? "FP16 加速" : "FP32 / INT8"}</span>
                  <span>
                    调度策略：
                    {pool.serial_mode
                      ? "严格串行（单次最多 1 个重模型）"
                      : pool.keep_resident
                        ? "旗舰常驻"
                        : `空闲 ${Math.round(pool.idle_unload_seconds)}s 自动卸载`}
                  </span>
                  {activeAccel?.models_dir && (
                    <span className="ai-models-path" title={activeAccel.models_dir}>
                      本地模型目录：{activeAccel.models_dir}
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
              局部消除使用本机 LaMa 或 MI-GAN。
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

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  Layers,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  deleteAIModel,
  downloadAIModel,
  fetchAIModels,
  installRecommendedPack,
  unloadVramModels,
  updateAccelerationConfig,
  verifyAIModel,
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
import { PersonalBeautyGRPOCard } from "./PersonalBeautyGRPOCard";
import { PersonalMaxQualityPanel } from "./PersonalMaxQualityPanel";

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
  acceleration?: AccelerationStatus | null;
  onAccelerationChange?: (next: AccelerationStatus) => void;
  onNotice?: (message: string) => void;
  photoPath?: string;
  recipe?: WorkbenchRecipe;
  onPersonalEngineChanged?: () => void;
  loaders?: AIModelCenterLoaders;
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
  { value: "serial", code: "SERIAL", label: "严格串行", hint: "默认 · 每次仅 1 个重模型，8GB 显卡零 OOM" },
  { value: "auto", code: "AUTO", label: "智能均衡", hint: "按档位显存预算 LRU 缓存多个模型" },
  { value: "resident", code: "RESIDENT", label: "多模型常驻", hint: "16GB+ 大显存 / 云端大卡零切换开销" },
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
  { value: "auto", code: "AUTO", label: "智能回退", hint: "直连异常自动切 hf-mirror.com" },
  { value: "hf_mirror", code: "CN", label: "国内镜像优先", hint: "hf-mirror.com 高速直连" },
  { value: "official", code: "HF", label: "HuggingFace 官方", hint: "仅官方源直连" },
];

const SLOT_ORDER: readonly CapabilitySlot[] = [
  "matte",
  "human_parsing",
  "face_detector",
  "demographics",
  "scene_parsing",
  "depth",
  "inpaint",
  "relight",
  "restore",
  "interactive_seg",
  "culling_iq",
  "generative_edit",
  "vlm_agent",
  "face_parsing",
  "face_restore",
  "face_embed",
  "body_pose",
  "generative_retouch",
  "generative_relight",
  "neural_color_match",
];

const SLOT_META: Record<CapabilitySlot, { title: string; subtitle: string; fallback: string }> = {
  matte: {
    title: "BiRefNet 发丝抠图",
    subtitle: "MIT 商用安全 · 高精度前景 Alpha Matte 与发丝分离",
    fallback: "MediaPipe v3",
  },
  face_parsing: {
    title: "精密五官解析",
    subtitle: "皮肤/眼镜框/唇妆/耳饰/颈部分离保护（默认走内置商用 FaceMesh）",
    fallback: "FaceMesh v3",
  },
  human_parsing: {
    title: "SCHP ATR-18 全身人体解析",
    subtitle: "MIT 商用安全 · 18 类衣服/裙裤/鞋靴/四肢裸露皮肤与头发分离",
    fallback: "MediaPipe 6 类分割",
  },
  face_detector: {
    title: "YuNet 多尺度人脸补检",
    subtitle: "MIT 商用安全 · 补检远景小脸与多人合照人脸",
    fallback: "FaceMesh 全图检测",
  },
  demographics: {
    title: "FairFace ViT 年龄与性别保护",
    subtitle: "Apache-2.0 商用安全 · 儿童、长辈与男女分龄精修保护",
    fallback: "解剖比例属性估计",
  },
  scene_parsing: {
    title: "UperNet-ConvNeXt ADE20K 场景分割",
    subtitle: "MIT 商用安全 · 150 类精准识别真实天空并隔离招牌与建筑",
    fallback: "景深色彩天空估计",
  },
  depth: {
    title: "Depth Anything 3 / V2 3D 景深",
    subtitle: "Apache-2.0 商用安全 · 近实远虚连续弥散圆光学散景与天空抑制",
    fallback: "2D 前景保护虚化",
  },
  inpaint: {
    title: "LaMa / MI-GAN 结构消除",
    subtitle: "Apache-2.0 / MIT 商用安全 · 大尺度上下文补全与杂物消除",
    fallback: "OpenCV 纹理补全",
  },
  relight: {
    title: "Metric3D v2 3D 表面法线重打光",
    subtitle: "BSD-2-Clause 商用安全 · 3D 面部与人体法线重建，100% 保留毛孔质感",
    fallback: "Depth 物理法线重打光",
  },
  restore: {
    title: "SCUNet / NAFNet / SeedVR2 降噪超分",
    subtitle: "Apache-2.0 / MIT 商用安全 · 分块无损降噪去模糊与云端一步扩散重生",
    fallback: "高频保真引导降噪",
  },
  face_restore: {
    title: "糊片人脸重建",
    subtitle: "商业版默认采用安全高频轮廓清晰化（无非商权重）",
    fallback: "温和轮廓清晰度恢复",
  },
  face_embed: {
    title: "人脸身份一致性门禁",
    subtitle: "保护五官身份不漂移（商用默认几何特征校验）",
    fallback: "几何五官一致性校验",
  },
  body_pose: {
    title: "全身骨骼姿态",
    subtitle: "Apache-2.0 内置 MediaPipe Pose 33 点全身骨骼美型",
    fallback: "MediaPipe Pose Full",
  },
  interactive_seg: {
    title: "SAM 2.1 交互式选区抠图",
    subtitle: "Apache-2.0 商用安全 · 点选/框选即时精准分割局部区域",
    fallback: "边缘引导笔刷选区",
  },
  generative_retouch: {
    title: "生成式人像精修",
    subtitle: "商用默认使用三频带非破坏性皮肤微结构精修引擎",
    fallback: "三频带物理精修引擎",
  },
  generative_edit: {
    title: "Qwen-Image-Edit-2511 指令修图",
    subtitle: "Apache-2.0 商用安全 · 20B 多图身份一致编辑（本地 16G+ / 云端全 BF16）",
    fallback: "局部非破坏编辑",
  },
  generative_relight: {
    title: "生成式影棚光场重打光",
    subtitle: "商用默认使用 Metric3D v2 3D 表面法线物理布光",
    fallback: "Metric3D v2 3D 物理布光",
  },
  neural_color_match: {
    title: "神经 3D-LUT 影调迁移",
    subtitle: "纯数学色彩直方图与 3D-LUT 影调匹配",
    fallback: "内置 3D-LUT 影调匹配",
  },
  culling_iq: {
    title: "SigLIP 2 智能选片与语义聚类",
    subtitle: "Apache-2.0 商用安全 · 连拍去重、同场景聚类与构图语义检索",
    fallback: "清晰度/闭眼启发式选片",
  },
  vlm_agent: {
    title: "Gemma 4 / Qwen3-VL 多模态修图大脑",
    subtitle: "Apache-2.0 商用安全 · 看图诊片、自然语言指令规划修图参数",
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

const BACKEND_LABELS: Record<string, string> = {
  cuda: "NVIDIA CUDA",
  directml: "DirectML GPU",
  coreml: "Apple CoreML",
  cpu: "CPU 推理",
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

export function AIModelCenterDialog({
  open,
  onClose,
  acceleration: externalAcceleration = null,
  onAccelerationChange,
  onNotice,
  photoPath = "",
  recipe,
  onPersonalEngineChanged,
  loaders,
}: AIModelCenterDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [models, setModels] = useState<AIModelSpec[]>([]);
  const [personalBeautyGRPO, setPersonalBeautyGRPO] = useState<PersonalBeautyGRPOStatus>();
  const [acceleration, setAcceleration] = useState<AccelerationStatus | null>(externalAcceleration);
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [slotFilter, setSlotFilter] = useState<"all" | CapabilitySlot>("all");
  const [verifiedMap, setVerifiedMap] = useState<Record<string, boolean>>({});
  const [cloudSyncVersion, setCloudSyncVersion] = useState(0);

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

  useEffect(() => {
    if (externalAcceleration && !acceleration) {
      setAcceleration(externalAcceleration);
    }
  }, [externalAcceleration, acceleration]);

  const refresh = useCallback(
    async (silent = false) => {
      if (!silent) setLoading(true);
      try {
        const data = await api.fetchModels();
        setModels(data.models);
        setPersonalBeautyGRPO(data.personal_beautygrpo);
        setAcceleration(data.acceleration);
        onAccelerationChange?.(data.acceleration);
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : "无法读取本地 AI 引擎状态");
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [api, onAccelerationChange],
  );

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (open && !node.open) {
      node.showModal();
      void refresh();
    } else if (!open && node.open) {
      node.close();
    }
  }, [open, refresh]);

  const hasActiveDownloads = useMemo(
    () =>
      models.some((m) =>
        m.download && ["queued", "downloading", "verifying"].includes(m.download.status),
      ),
    [models],
  );

  useEffect(() => {
    if (!open || !hasActiveDownloads) return undefined;
    const timer = window.setInterval(() => {
      void refresh(true);
    }, 700);
    return () => window.clearInterval(timer);
  }, [open, hasActiveDownloads, refresh]);

  const activeAccel = acceleration ?? externalAcceleration;
  const hw = activeAccel?.hardware;
  const pool = activeAccel?.pool;
  const slots = activeAccel?.slots;

  const filteredModels = useMemo(
    () => (slotFilter === "all" ? models : models.filter((m) => m.slot === slotFilter)),
    [models, slotFilter],
  );

  const recommendedModels = useMemo(
    () => models.filter((m) => m.recommended_for_current_tier),
    [models],
  );

  const missingRecommendedCount = useMemo(
    () => recommendedModels.filter((m) => !m.installed).length,
    [recommendedModels],
  );

  const handleTierChange = async (tierOverride: TierMode) => {
    setBusyAction(`tier:${tierOverride}`);
    try {
      const next = await api.updateConfig({ tier_override: tierOverride });
      setAcceleration(next);
      onAccelerationChange?.(next);
      await refresh(true);
      onNotice?.(
        tierOverride === "auto"
          ? `已切换为自动档位 (${TIER_BADGE_LABELS[next.hardware.effective_tier]})`
          : `已切换为 ${TIER_BADGE_LABELS[next.hardware.effective_tier]} 运行档位`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "切换硬件档位失败");
    } finally {
      setBusyAction(null);
    }
  };

  const modelPreference = activeAccel?.runtime_config.model_preference ?? "quality";
  const executionMode = activeAccel?.runtime_config.execution_mode ?? "serial";
  const commercialOnly = activeAccel?.runtime_config.commercial_only ?? true;

  const handleModelPreferenceChange = async (preference: ModelPreference) => {
    if (modelPreference === preference) return;
    setBusyAction(`preference:${preference}`);
    setError(null);
    try {
      const next = await api.updateConfig({ model_preference: preference });
      setAcceleration(next);
      onAccelerationChange?.(next);
      await refresh(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "切换模型偏好失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleExecutionModeChange = async (mode: ExecutionMode) => {
    if (executionMode === mode) return;
    setBusyAction(`exec:${mode}`);
    setError(null);
    try {
      const next = await api.updateConfig({ execution_mode: mode });
      setAcceleration(next);
      onAccelerationChange?.(next);
      await refresh(true);
      const picked = EXECUTION_MODE_OPTIONS.find((item) => item.value === mode);
      onNotice?.(`显存调度已切换为：${picked?.label ?? mode}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "切换显存调度模式失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleLicensePolicyChange = async (nextCommercialOnly: boolean) => {
    setBusyAction(`license:${nextCommercialOnly ? "commercial" : "all"}`);
    try {
      const next = await api.updateConfig({ commercial_only: nextCommercialOnly });
      setAcceleration(next);
      onAccelerationChange?.(next);
      await refresh(true);
      onNotice?.(
        nextCommercialOnly
          ? "已开启严格商用合规模式（仅允许 MIT / Apache-2.0 / BSD-2-Clause 绿灯权重）"
          : "已开放扩展协议权重（请遵循各模型协议条款，商业交付建议保持商用合规开启）",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "切换模型授权策略失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleMirrorChange = async (mirrorMode: DownloadMirrorMode) => {
    setBusyAction(`mirror:${mirrorMode}`);
    try {
      const next = await api.updateConfig({ download_mirror: mirrorMode });
      setAcceleration(next);
      onAccelerationChange?.(next);
      const picked = MIRROR_OPTIONS.find((item) => item.value === mirrorMode);
      onNotice?.(`模型下载源已切换为：${picked?.label ?? mirrorMode}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "切换模型下载源失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleSlotOverride = async (slot: CapabilitySlot, modelId: string | null) => {
    setBusyAction(`slot:${slot}`);
    try {
      const next = await api.updateConfig({
        slot_overrides: { [slot]: modelId },
      });
      setAcceleration(next);
      onAccelerationChange?.(next);
      await refresh(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "切换槽位模型失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleUnloadAll = async () => {
    setBusyAction("unload");
    try {
      const res = await api.unloadVram();
      await refresh(true);
      onNotice?.(res.unloaded > 0 ? `已释放 ${res.unloaded} 个驻留显存会话` : "当前无驻留显存会话");
    } catch (err) {
      setError(err instanceof Error ? err.message : "释放显存失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleInstallRecommended = async () => {
    setBusyAction("pack");
    try {
      const res = await api.installRecommended(hw?.effective_tier);
      await refresh(true);
      onNotice?.(`已开始安装当前档位推荐模型包 (${res.tasks.length} 项)`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "一键下载推荐包失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleDownloadModel = async (model: AIModelSpec) => {
    setBusyAction(`dl:${model.id}`);
    try {
      await api.downloadModel(model.id);
      await refresh(true);
      onNotice?.(`已开始下载 ${model.name}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : `下载 ${model.name} 失败`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleVerifyModel = async (model: AIModelSpec) => {
    setBusyAction(`verify:${model.id}`);
    try {
      const res = await api.verifyModel(model.id);
      setVerifiedMap((prev) => ({ ...prev, [model.id]: res.verified }));
      onNotice?.(res.verified ? `${model.name} SHA-256 校验通过` : `${model.name} SHA-256 校验不匹配`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "校验模型失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleDeleteModel = async (model: AIModelSpec) => {
    setBusyAction(`del:${model.id}`);
    try {
      await api.deleteModel(model.id);
      setVerifiedMap((prev) => {
        const next = { ...prev };
        delete next[model.id];
        return next;
      });
      await refresh(true);
      onNotice?.(`已移除本地模型 ${model.name}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "删除模型失败");
    } finally {
      setBusyAction(null);
    }
  };

  const vramRatio =
    pool && pool.vram_budget_mb > 0
      ? Math.min(1, pool.used_vram_mb / pool.vram_budget_mb)
      : 0;

  return (
    <dialog
      ref={dialogRef}
      className="pc-glass-dialog ai-model-center-dialog"
      aria-labelledby="ai-center-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
    >
      <div className="ai-center-shell">
        <header className="ai-center-header">
          <div className="ai-center-title-wrap">
            <Cpu size={17} aria-hidden="true" />
            <div>
              <h2 id="ai-center-title">AI 模型与硬件加速中心</h2>
              <p className="ai-center-subtitle">
                T0~T3 硬件显存自适应调度 · 纯本地离线推理 · 模型完整性校验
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
              <RefreshCw size={13} aria-hidden="true" /> 刷新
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

        {error && (
          <div className="ai-center-error" role="alert">
            <span>{error}</span>
          </div>
        )}

        {hw && pool && (
          <section className="ai-hardware-card" aria-label="硬件加速与显存池状态">
            <div className="ai-hardware-top">
              <div className="ai-gpu-identity">
                <div className="ai-gpu-name-row">
                  <strong>{hw.gpu.name}</strong>
                  <span className="ai-tier-badge recommended">
                    推荐 {TIER_BADGE_LABELS[hw.recommended_tier]}
                  </span>
                  <span className="ai-tier-badge active">
                    当前 {hw.active_profile.label}
                  </span>
                </div>
                <div className="ai-gpu-meta">
                  <span>后端：{BACKEND_LABELS[hw.gpu.backend] ?? hw.selected_provider}</span>
                  <span>
                    物理显存：
                    {hw.gpu.vram_total_mb > 0 ? formatMb(hw.gpu.vram_total_mb) : "共享内存"}
                  </span>
                  <span>
                    系统内存：{formatMb(hw.ram_available_mb)} / {formatMb(hw.ram_total_mb)}
                  </span>
                  <span>精度：{hw.gpu.fp16_supported ? "FP16 加速" : "FP32 / INT8"}</span>
                </div>
              </div>
              <div className="ai-hardware-cta">
                <button
                  type="button"
                  className="btn btn-accent btn-xs"
                  disabled={busyAction !== null || missingRecommendedCount === 0}
                  onClick={() => void handleInstallRecommended()}
                >
                  <Download size={13} aria-hidden="true" />
                  {missingRecommendedCount > 0
                    ? `一键下载 ${hw.active_profile.tier_code} 推荐包 (${missingRecommendedCount})`
                    : `${hw.active_profile.tier_code} 推荐包已就绪`}
                </button>
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={busyAction !== null || pool.loaded_count === 0}
                  onClick={() => void handleUnloadAll()}
                >
                  释放显存 ({pool.loaded_count})
                </button>
              </div>
            </div>

            <div className="ai-vram-meter">
              <div className="ai-vram-meter-row">
                <span>
                  ONNX LRU 显存池：{pool.used_vram_mb} MB /{" "}
                  {pool.vram_budget_mb > 0 ? `${pool.vram_budget_mb} MB 预算上限` : "CPU 兼容模式"}
                </span>
                <span>
                  {pool.serial_mode
                    ? "严格串行调度 · 单次最多 1 个重模型（8GB 独显可稳跑 T3 旗舰）"
                    : pool.keep_resident
                      ? "旗舰常驻模式 · 零切换开销"
                      : `空闲 ${Math.round(pool.idle_unload_seconds)}s 自动卸载 · 最大 ${pool.max_loaded_models} 会话`}
                </span>
              </div>
              <div className="ai-progress-track">
                <div
                  className="ai-progress-fill"
                  style={{ width: `${Math.round(vramRatio * 100)}%` }}
                />
              </div>
              {pool.last_fallback_reason && (
                <p className="ai-fallback-note">
                  OOM 自愈熔断记录 ({pool.oom_events} 次)：{pool.last_fallback_reason}
                </p>
              )}
            </div>
          </section>
        )}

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
        </section>

        <section className="ai-tier-section" aria-label="硬件运行档位切换">
          <div className="ai-section-head">
            <span className="ai-section-title">硬件档位</span>
            <span className="ai-section-caption">
              权重未安装或显存不足时自动回退；严格串行模式下 8GB 显卡亦可手动选 T3 旗舰权重
            </span>
          </div>
          <div className="ai-tier-pills" role="group" aria-label="AI 引擎性能档位">
            {TIER_OPTIONS.map((opt) => {
              const selected = (activeAccel?.runtime_config.tier_override ?? "auto") === opt.value;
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
                  <span className="ai-tier-pill-name">{opt.label}</span>
                  <span className="ai-tier-pill-hint">{opt.hint}</span>
                </button>
              );
            })}
          </div>
        </section>

        <section className="ai-tier-section ai-exec-section" aria-label="显存调度模式">
          <div className="ai-section-head">
            <span className="ai-section-title">显存调度模式</span>
            <span className="ai-section-caption">
              严格串行按阶段逐个加载并卸载重模型，批处理自动「按模型分批预热」，8GB 显卡不爆显存
            </span>
          </div>
          <div className="ai-tier-pills" role="group" aria-label="显存串行或常驻调度切换">
            {EXECUTION_MODE_OPTIONS.map((opt) => {
              const selected = executionMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  className={`ai-tier-pill ${selected ? "selected" : ""}`}
                  aria-pressed={selected}
                  disabled={busyAction !== null}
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
            <span className="ai-section-title">模型协议与画质策略</span>
            <span className="ai-section-caption">
              默认仅启用 🟢 商用安全权重（MIT / Apache-2.0 / BSD-2-Clause，零非商/限制协议风险）
            </span>
          </div>
          <div className="ai-tier-pills" role="group" aria-label="模型商业授权筛选">
            <button
              type="button"
              className={`ai-tier-pill ${commercialOnly ? "selected" : ""}`}
              aria-pressed={commercialOnly}
              disabled={busyAction !== null}
              onClick={() => void handleLicensePolicyChange(true)}
            >
              <span className="ai-tier-pill-code">🟢 COMMERCIAL</span>
              <span className="ai-tier-pill-name">仅商用安全权重（默认）</span>
              <span className="ai-tier-pill-hint">仅推荐、下载与调度 MIT / Apache-2.0 / BSD-2-Clause 绿灯权重</span>
            </button>
            <button
              type="button"
              className={`ai-tier-pill ${!commercialOnly ? "selected" : ""}`}
              aria-pressed={!commercialOnly}
              disabled={busyAction !== null}
              onClick={() => void handleLicensePolicyChange(false)}
            >
              <span className="ai-tier-pill-code">ALL · 扩展协议</span>
              <span className="ai-tier-pill-name">允许扩展/个人叠加权重</span>
              <span className="ai-tier-pill-hint">个人/非商测试用 · 允许加载社区或个人叠加清单并标注协议色标</span>
            </button>
          </div>
        </section>

        {personalBeautyGRPO && (
          <>
            <PersonalBeautyGRPOCard
              status={personalBeautyGRPO}
              photoPath={photoPath}
              recipe={recipe}
              onConfigured={setPersonalBeautyGRPO}
            />
            <PersonalMaxQualityPanel
              photoPath={photoPath}
              commercialOnly={commercialOnly}
              onNotice={onNotice}
              syncVersion={cloudSyncVersion}
              onCloudChanged={() => {
                setCloudSyncVersion((v) => v + 1);
                onPersonalEngineChanged?.();
              }}
            />
          </>
        )}

        <CloudGpuCard
          onNotice={onNotice}
          syncVersion={cloudSyncVersion}
          onCloudChanged={() => {
            setCloudSyncVersion((v) => v + 1);
            onPersonalEngineChanged?.();
          }}
          defaultCollapsed={Boolean(personalBeautyGRPO)}
          sharedWithPersonal={Boolean(personalBeautyGRPO)}
        />

        <section className="ai-tier-section ai-mirror-section" aria-label="模型下载源策略">
          <div className="ai-section-head">
            <span className="ai-section-title">模型下载源策略</span>
            <span className="ai-section-caption">
              支持自动故障回退与国内 hf-mirror.com 镜像加速，下载后均强制执行 SHA-256 校验
            </span>
          </div>
          <div className="ai-tier-pills" role="group" aria-label="模型下载源切换">
            {MIRROR_OPTIONS.map((opt) => {
              const selected = (activeAccel?.runtime_config.download_mirror ?? "auto") === opt.value;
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

        {slots && (
          <section className="ai-slots-section" aria-label="能力槽位路由矩阵">
            <div className="ai-section-head">
              <span className="ai-section-title">
                <Layers size={13} aria-hidden="true" /> AI 核心能力模型（支持按需组合）
              </span>
            </div>
            <div className="ai-slots-grid">
              {SLOT_ORDER.map((slot) => {
                const meta = SLOT_META[slot];
                const state = slots[slot];
                if (!state) return null;
                const slotModels = models.filter((m) => m.slot === slot);
                const selectedOverride = activeAccel?.runtime_config.slot_overrides[slot] ?? "";
                return (
                  <div key={slot} className="ai-slot-card">
                    <div className="ai-slot-head">
                      <strong>{meta.title}</strong>
                      <span className={`ai-slot-dot ${state.installed ? "ready" : "fallback"}`}>
                        {state.loaded_in_vram
                          ? "显存驻留"
                          : state.installed
                            ? "本地就绪"
                            : "回退 v3"}
                      </span>
                    </div>
                    <p className="ai-slot-sub">{meta.subtitle}</p>
                    <div className="ai-slot-active">
                      当前生效：
                      <span>
                        {state.active_model_name ?? `${meta.fallback}（未安装对应 ONNX）`}
                      </span>
                    </div>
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
                            {m.name} ({m.installed ? "已安装" : `${formatMb(m.size_bytes / 1048576)} 未下载`}
                            {!m.commercial_ok ? " · 非商用" : ""})
                          </option>
                        );
                      })}
                    </select>
                  </div>
                );
              })}
            </div>
          </section>
        )}

        <section className="ai-catalog-section" aria-label="开源 ONNX 模型清单">
          <div className="ai-catalog-header">
            <span className="ai-section-title">
              <HardDrive size={13} aria-hidden="true" /> 模型仓库（本地受控目录）
            </span>
            <div className="ai-filter-tabs" role="group" aria-label="模型槽位筛选">
              {(
                [
                  ["all", "全部模型"],
                  ["matte", "发丝抠图"],
                  ["human_parsing", "人体解析"],
                  ["face_detector", "多尺度人脸"],
                  ["demographics", "年龄性别"],
                  ["scene_parsing", "全景场景"],
                  ["depth", "3D 景深"],
                  ["inpaint", "结构消除"],
                  ["relight", "3D 法线打光"],
                  ["restore", "降噪超分"],
                  ["interactive_seg", "交互选区"],
                  ["culling_iq", "智能选片"],
                  ["generative_edit", "指令编辑"],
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

          {activeAccel?.models_dir && (
            <p className="ai-models-path" title={activeAccel.models_dir}>
              本地存储位置：{activeAccel.models_dir}
            </p>
          )}

          <div className="ai-catalog-list">
            {filteredModels.map((model) => {
              const dl = model.download;
              const isDownloading =
                dl !== null && ["queued", "downloading", "verifying"].includes(dl.status);
              const pct = dl ? Math.round(dl.progress * 100) : 0;
              const verifiedFlag = verifiedMap[model.id];
              const licenseTier = model.license_tier ?? (model.commercial_ok ? "commercial_safe" : "personal_non_commercial");
              return (
                <article key={model.id} className="ai-model-row">
                  <div className="ai-model-info">
                    <div className="ai-model-title-row">
                      <strong>{model.name}</strong>
                      <span className="ai-model-tag">{TIER_BADGE_LABELS[model.tier]}</span>
                      <span className="ai-model-tag">{model.precision.toUpperCase()}</span>
                      <span className="ai-model-tag">{formatMb(model.size_bytes / 1048576)}</span>
                      {model.est_vram_mb > 0 && (
                        <span className="ai-model-tag">~{model.est_vram_mb} MB VRAM</span>
                      )}
                      {model.recommended_for_current_tier && (
                        <span className="ai-model-tag recommended">
                          <Sparkles size={10} aria-hidden="true" /> 当前推荐
                        </span>
                      )}
                      {model.loaded_in_vram && (
                        <span className="ai-model-tag resident">VRAM 驻留</span>
                      )}
                      {licenseTier === "commercial_safe" ? (
                        <span className="ai-model-tag recommended" title={`宽松商用开源协议：${model.license}`}>
                          🟢 商用合规
                        </span>
                      ) : licenseTier === "conditional_community" ? (
                        <span className="ai-model-tag noncommercial" title="条件社区协议，商业使用需逐项法务核验">
                          🟡 条件社区
                        </span>
                      ) : (
                        <span className="ai-model-tag noncommercial" title="上游原始模型为非商用开源协议，仅供个人学习与研究">
                          🔴 非商用协议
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
                        <span className="ai-dl-error">下载失败：{dl.error}</span>
                      )}
                    </div>
                    {isDownloading && dl && (
                      <div className="ai-dl-progress">
                        <div className="ai-progress-track">
                          <div className="ai-progress-fill" style={{ width: `${pct}%` }} />
                        </div>
                        <span>
                          {dl.status === "verifying"
                            ? "正在校验 SHA-256…"
                            : `${pct}% (${(dl.downloaded_bytes / (1024 * 1024)).toFixed(1)} / ${(dl.total_bytes / (1024 * 1024)).toFixed(1)} MB)`}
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
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={busyAction !== null}
                          onClick={() => void handleDeleteModel(model)}
                        >
                          <Trash2 size={12} aria-hidden="true" /> 删除
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className={`btn btn-xs ${
                          model.recommended_for_current_tier ? "btn-accent" : "btn-glass"
                        }`}
                        disabled={busyAction !== null || isDownloading}
                        onClick={() => void handleDownloadModel(model)}
                      >
                        <Download size={12} aria-hidden="true" />
                        {isDownloading ? `${pct}%` : "下载"}
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      </div>
    </dialog>
  );
}

import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Cloud,
  Cpu,
  Download,
  FileStack,
  ImagePlus,
  Layers,
  Maximize2,
  RefreshCw,
  Save,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelPersonalGenerativeEdit,
  downloadPersonalGenerativePng,
  exportPersonalGenerativePsd,
  fetchPersonalCloudStatus,
  fetchPersonalSdCppStatus,
  runPersonalGenerativeEdit,
  savePersonalGenerativeLayer,
} from "../../services/client";
import type {
  IdentityGatePayload,
  PersonalCloudStatus,
  PersonalExportPsdResult,
  PersonalGenerativeFusionMode,
  PersonalGenerativeRunResult,
  PersonalGenerativeSlot,
  SdCppEngineStatus,
} from "../../types/api";

export interface GenerativeStudioLoaders {
  fetchCloud?: typeof fetchPersonalCloudStatus;
  fetchSdCpp?: typeof fetchPersonalSdCppStatus;
  runGenerative?: typeof runPersonalGenerativeEdit;
  cancelGenerative?: typeof cancelPersonalGenerativeEdit;
  saveLayer?: typeof savePersonalGenerativeLayer;
  exportPsd?: typeof exportPersonalGenerativePsd;
}

export interface GenerativeStudioPanelProps {
  inputPath?: string;
  outputDir?: string;
  externalMaskDataUrl?: string | null;
  isActive?: boolean;
  syncVersion?: number;
  onOpenModelCenter?: () => void;
  onNotice?: (message: string) => void;
  initialCloud?: PersonalCloudStatus | null;
  initialSdCpp?: SdCppEngineStatus | null;
  initialResult?: PersonalGenerativeRunResult | null;
  initialRefPaths?: string[];
  loaders?: GenerativeStudioLoaders;
}

const SLOT_OPTIONS: ReadonlyArray<{
  value: PersonalGenerativeSlot;
  label: string;
  hint: string;
}> = [
  { value: "generative_edit", label: "指令精修/换装", hint: "MiniMax H3 / Qwen-2.1 / Qwen-2511" },
  { value: "generative_relight", label: "生成式重打光", hint: "LBM Relighting + 光照比值场锁毛孔" },
  { value: "generative_retouch", label: "生成式美颜", hint: "FLUX.2 / FLUX.3 Klein / Krea 2 + 3-Band 锁毛孔" },
  { value: "restore", label: "无损超分修复", hint: "SeedVR2 7B/3B 一步修复" },
  { value: "face_restore", label: "人脸挽救", hint: "OSDFace + ArcFace 身份门控" },
];

const QUICK_PROMPTS: ReadonlyArray<{ label: string; slot: PersonalGenerativeSlot; prompt: string }> = [
  {
    label: "伦勃朗影棚光",
    slot: "generative_relight",
    prompt: "Warm Rembrandt studio key light from 45-degree upper left, soft rim light, preserve original skin pores.",
  },
  {
    label: "原生 RGBA 透明主体",
    slot: "generative_edit",
    prompt: "Extract the portrait subject cleanly with transparent RGBA alpha background preserving fine hair strands.",
  },
  {
    label: "多参考一致换装",
    slot: "generative_edit",
    prompt: "Transfer the garment and studio styling from reference image #1 while keeping exact facial identity and natural skin texture.",
  },
  {
    label: "质感祛油光精修",
    slot: "generative_retouch",
    prompt: "Subtle editorial beauty retouch removing harsh forehead shine while locking every natural skin pore and eyelash.",
  },
];

function renderIdentityGateBadge(gate: IdentityGatePayload) {
  const simText = gate.similarity !== null ? `余弦相似度 ${gate.similarity.toFixed(3)}` : "";
  if (gate.status === "pass") {
    return (
      <div className="ai-gen-gate is-pass" role="status">
        <ShieldCheck size={14} aria-hidden="true" />
        <span>
          <strong>ArcFace 身份门控通过</strong> · {simText}（100% 锁定本人五官）
        </span>
      </div>
    );
  }
  if (gate.status === "attenuated") {
    return (
      <div className="ai-gen-gate is-warn" role="status">
        <ShieldAlert size={14} aria-hidden="true" />
        <span>
          <strong>ArcFace 警戒衰减</strong> · {simText}（已自动衰减至 {Math.round(gate.blend_weight * 100)}%）
        </span>
      </div>
    );
  }
  if (gate.status === "blocked") {
    return (
      <div className="ai-gen-gate is-blocked" role="alert">
        <ShieldAlert size={14} aria-hidden="true" />
        <span>
          <strong>已拦截换脸漂移</strong> · {simText}（低于阈值 {gate.reject_threshold.toFixed(2)}，已退回原图五官）
        </span>
      </div>
    );
  }
  return (
    <div className="ai-gen-gate is-skipped" role="status">
      <ShieldCheck size={14} aria-hidden="true" />
      <span>{gate.message || "未启用 ArcFace 身份门控"}</span>
    </div>
  );
}

export function GenerativeStudioPanel({
  inputPath = "",
  outputDir = "",
  externalMaskDataUrl = null,
  isActive = true,
  syncVersion = 0,
  onOpenModelCenter,
  onNotice,
  initialCloud = null,
  initialSdCpp = null,
  initialResult = null,
  initialRefPaths = [],
  loaders,
}: GenerativeStudioPanelProps) {
  const loadCloud = loaders?.fetchCloud ?? fetchPersonalCloudStatus;
  const loadSdCpp = loaders?.fetchSdCpp ?? fetchPersonalSdCppStatus;
  const execGenerative = loaders?.runGenerative ?? runPersonalGenerativeEdit;
  const cancelGenerative = loaders?.cancelGenerative ?? cancelPersonalGenerativeEdit;
  const persistLayer = loaders?.saveLayer ?? savePersonalGenerativeLayer;
  const runExportPsd = loaders?.exportPsd ?? exportPersonalGenerativePsd;

  const [cloud, setCloud] = useState<PersonalCloudStatus | null>(initialCloud);
  const [sdcpp, setSdCpp] = useState<SdCppEngineStatus | null>(initialSdCpp);

  const [backend, setBackend] = useState<"auto" | "cloud" | "sdcpp">("auto");
  const [slot, setSlot] = useState<PersonalGenerativeSlot>("generative_edit");
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [prompt, setPrompt] = useState<string>("");
  const [fusionMode, setFusionMode] = useState<PersonalGenerativeFusionMode>("auto");
  const [strength, setStrength] = useState<number>(0.85);
  const [seed, setSeed] = useState<number>(42);
  const [enforceIdentityGate, setEnforceIdentityGate] = useState<boolean>(true);
  const [autoSaveRgba, setAutoSaveRgba] = useState<boolean>(false);

  const [uploadedMaskUrl, setUploadedMaskUrl] = useState<string | null>(null);
  const [uploadedMaskName, setUploadedMaskName] = useState<string>("");
  const [useLocalMask, setUseLocalMask] = useState<boolean>(false);

  const [refPaths, setRefPaths] = useState<string[]>(initialRefPaths);
  const [refDraft, setRefDraft] = useState<string>("");
  const [busy, setBusy] = useState<"run" | "save" | "psd" | "download" | null>(null);
  const [resultSeed, setResultSeed] = useState(seed);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [elapsedSec, setElapsedSec] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PersonalGenerativeRunResult | null>(initialResult);
  const [savedPath, setSavedPath] = useState<string | null>(initialResult?.saved_layer_path ?? null);
  const [psdResult, setPsdResult] = useState<PersonalExportPsdResult | null>(null);

  const [compareMode, setCompareMode] = useState<"curtain" | "side">("curtain");
  const [splitPct, setSplitPct] = useState<number>(50);
  const [lightboxOpen, setLightboxOpen] = useState<boolean>(false);
  const [lightboxZoom, setLightboxZoom] = useState<1 | 1.5 | 2>(1);

  const abortRef = useRef<AbortController | null>(null);
  const lightboxRef = useRef<HTMLDialogElement | null>(null);
  const prevInputPathRef = useRef<string>(inputPath);

  const activeMaskDataUrl = uploadedMaskUrl ?? externalMaskDataUrl ?? null;

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (prevInputPathRef.current !== inputPath) {
      prevInputPathRef.current = inputPath;
      abortRef.current?.abort();
      setResult(null);
      setSavedPath(null);
      setPsdResult(null);
      setError(null);
      setLightboxOpen(false);
      setUploadedMaskUrl(null);
      setUploadedMaskName("");
      setUseLocalMask(false);
    }
  }, [inputPath]);

  const refreshEngines = useCallback(
    async (probeCloud = false) => {
      setRefreshing(true);
      try {
        const [cloudRes, sdRes] = await Promise.allSettled([loadCloud(probeCloud), loadSdCpp()]);
        if (cloudRes.status === "fulfilled") setCloud(cloudRes.value);
        if (sdRes.status === "fulfilled") setSdCpp(sdRes.value);
      } finally {
        setRefreshing(false);
      }
    },
    [loadCloud, loadSdCpp],
  );

  useEffect(() => {
    if (isActive) {
      void refreshEngines(false);
    }
  }, [isActive, refreshEngines, syncVersion]);

  useEffect(() => {
    if (busy !== "run") {
      setElapsedSec(0);
      return;
    }
    const startedAt = Date.now();
    const timer = setInterval(() => {
      setElapsedSec((Date.now() - startedAt) / 1000);
    }, 250);
    return () => clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    const dlg = lightboxRef.current;
    if (!dlg) return;
    if (lightboxOpen) {
      if (!dlg.open && typeof dlg.showModal === "function") {
        dlg.showModal();
      }
    } else if (dlg.open && typeof dlg.close === "function") {
      dlg.close();
    }
  }, [lightboxOpen]);

  const modelChoices = useMemo(() => {
    const items: Array<{
      id: string;
      label: string;
      target: "cloud" | "sdcpp";
      supportsRgba: boolean;
      maxRefs: number;
    }> = [];

    if (backend !== "sdcpp" && cloud?.status === "ready" && cloud.capabilities) {
      for (const s of cloud.capabilities.slots) {
        if (s.slot !== slot) continue;
        items.push({
          id: s.model_id,
          label: `[云端 ${cloud.capabilities.tier_code}] ${s.name}`,
          target: "cloud",
          supportsRgba: s.model_id.includes("qwen-image-2.1"),
          maxRefs: s.model_id.includes("minimax-h3") ? 16 : 4,
        });
      }
    }
    if (backend !== "cloud" && sdcpp) {
      for (const r of sdcpp.recipes) {
        if (r.slot !== slot) continue;
        items.push({
          id: r.recipe_id,
          label: `[本机 GGUF${r.ready ? "" : " · 缺权重"}] ${r.name}${r.supports_rgba_output ? " · RGBA" : ""}`,
          target: "sdcpp",
          supportsRgba: r.supports_rgba_output,
          maxRefs: r.supports_ref_images,
        });
      }
    }
    return items;
  }, [backend, cloud, sdcpp, slot]);

  const selectedChoice = useMemo(
    () => modelChoices.find((m) => m.id === selectedModelId) ?? modelChoices[0] ?? null,
    [modelChoices, selectedModelId],
  );

  const cloudReady = cloud?.status === "ready" && Boolean(cloud.capabilities);
  const sdcppReadyCount = sdcpp?.recipes.filter((r) => r.ready).length ?? 0;
  const hasAnyEngine = cloudReady || sdcppReadyCount > 0;
  const photoName = inputPath ? inputPath.split(/[\\/]/).pop() || inputPath : "";

  const handleAddRefs = async () => {
    if (refPaths.length >= 16) return;
    if (isTauri()) {
      const picked = await open({
        title: "选择参考图片（最多 16 张）",
        multiple: true,
        filters: [
          {
            name: "Images",
            extensions: ["png", "jpg", "jpeg", "webp", "tif", "tiff", "heic", "dng", "cr3", "nef", "arw"],
          },
        ],
      });
      if (!picked) return;
      const list = Array.isArray(picked) ? picked : [picked];
      setRefPaths((prev) => [...prev, ...list.filter((p) => !prev.includes(p))].slice(0, 16));
      return;
    }
    if (refDraft.trim()) {
      const nextPath = refDraft.trim();
      setRefPaths((prev) => (prev.includes(nextPath) ? prev : [...prev, nextPath].slice(0, 16)));
      setRefDraft("");
    }
  };

  const handleMaskFileChange = (file: File | null) => {
    if (!file) return;
    if (file.size > 16 * 1024 * 1024) {
      setError("掩码文件超过 16 MB 限制，请使用压缩后的灰度 PNG 掩码。");
      return;
    }
    setError(null);
    const reader = new FileReader();
    reader.onload = () => {
      if (prevInputPathRef.current !== inputPath) return;
      if (typeof reader.result === "string") {
        setUploadedMaskUrl(reader.result);
        setUploadedMaskName(file.name);
        setUseLocalMask(true);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleCancel = async () => {
    if (busy !== "run") return;
    abortRef.current?.abort();
    try {
      const res = await cancelGenerative();
      onNotice?.(res.message);
    } catch {
      onNotice?.("已请求中止当前生成式推理。");
    }
  };

  const handleRun = async () => {
    if (!inputPath || busy !== null) return;
    const runInputPath = inputPath;
    setError(null);
    setPsdResult(null);
    setBusy("run");
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const next = await execGenerative(
        {
          input_path: runInputPath,
          backend,
          slot,
          model_id: selectedModelId || undefined,
          prompt: prompt.trim(),
          ref_paths: refPaths,
          mask_data_url: useLocalMask && activeMaskDataUrl ? activeMaskDataUrl : undefined,
          fusion_mode: fusionMode,
          strength,
          seed: Math.min(2_147_483_647, Math.max(0, Math.floor(seed))),
          enforce_identity_gate: enforceIdentityGate,
          save_rgba_layer: autoSaveRgba,
          output_dir: outputDir || undefined,
        },
        { signal: controller.signal },
      );
      if (prevInputPathRef.current !== runInputPath) {
        return;
      }
      if (next.cancelled) {
        onNotice?.(next.message ?? "已中止当前生成式推理。");
        return;
      }
      setResult(next);
      setResultSeed(Math.min(2_147_483_647, Math.max(0, Math.floor(seed))));
      setSavedPath(next.saved_layer_path);
      if (!next.applied && next.message && next.identity_gate?.status !== "blocked") {
        setError(next.message);
      } else if (next.saved_layer_path) {
        onNotice?.(`已自动写入图层文件：${next.saved_layer_path}`);
      } else if (next.message) {
        onNotice?.(next.message);
      }
    } catch (err) {
      if (prevInputPathRef.current !== runInputPath) {
        return;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        onNotice?.("已中止当前生成式推理。");
      } else {
        setError(err instanceof Error ? err.message : "生成式推理执行失败");
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setBusy(null);
    }
  };

  const resultTag = result ? `${result.model_id || result.slot}-s${resultSeed}` : "";
  const handleDownload = async () => {
    if (!inputPath || !result?.result_id || busy !== null) return;
    setError(null);
    setBusy("download");
    try {
      const png = await downloadPersonalGenerativePng(inputPath, result.result_id);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(png);
      link.download = `${(photoName || "portrait").replace(/\.[^.]+$/, "")}-${resultTag}.png`;
      try {
        link.click();
      } finally {
        window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      }
    } catch (err) {
      if (prevInputPathRef.current === inputPath) setError(err instanceof Error ? err.message : "下载原尺寸 PNG 失败");
    } finally {
      setBusy(null);
    }
  };

  const handleSaveLayer = async () => {
    if (!inputPath || !result?.result_id || busy !== null) return;
    setError(null);
    setBusy("save");
    try {
      const suffix = `${resultTag}${result.has_alpha ? "-rgba" : "-ai"}`;
      const saved = await persistLayer({
        source_path: inputPath,
        result_id: result.result_id,
        output_dir: outputDir || undefined,
        suffix,
      });
      if (prevInputPathRef.current !== inputPath) return;
      setSavedPath(saved.path);
      onNotice?.(
        `已写入${saved.has_alpha ? "透明 RGBA" : ""} PNG 图层：${saved.path}（${saved.width}×${saved.height}）`,
      );
    } catch (err) {
      if (prevInputPathRef.current === inputPath) setError(err instanceof Error ? err.message : "保存图层到磁盘失败");
    } finally {
      setBusy(null);
    }
  };

  const handleExportPsd = async () => {
    if (!inputPath || !result?.result_id || busy !== null) return;
    setError(null);
    setBusy("psd");
    try {
      const res = await runExportPsd({
        source_path: inputPath,
        result_id: result.result_id,
        output_dir: outputDir || undefined,
        layer_name: `AI ${result.model_id || result.slot} (seed ${resultSeed})`,
        suffix: resultTag,
      });
      if (prevInputPathRef.current !== inputPath) return;
      setPsdResult(res);
      onNotice?.(res.message ?? `已导出：${res.path}`);
    } catch (err) {
      if (prevInputPathRef.current === inputPath) setError(err instanceof Error ? err.message : "导出多层 PSD 失败");
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="slider-stack ai-gen-studio" data-testid="generative-studio-panel">
      {/* Engine Status Banner */}
      <div className="ai-v42-box">
        <div className="ai-v42-head">
          <span>
            <Sparkles size={13} aria-hidden="true" /> 个人极致生成式引擎
          </span>
          <div className="ai-model-actions">
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={busy !== null || refreshing}
              onClick={() => void refreshEngines(true)}
            >
              <RefreshCw size={11} aria-hidden="true" /> {refreshing ? "刷新中…" : "刷新状态"}
            </button>
            {onOpenModelCenter && (
              <button type="button" className="btn btn-glass btn-xs" onClick={onOpenModelCenter}>
                配置云端 / 权重
              </button>
            )}
          </div>
        </div>
        <div className="ai-model-title-row">
          {cloudReady && cloud?.capabilities ? (
            <span className="ai-model-tag commercial-safe">
              <Cloud size={11} aria-hidden="true" /> 云端 {cloud.capabilities.tier_code} ·{" "}
              {Math.round(cloud.capabilities.vram_total_mb / 1024)}GB 就绪
            </span>
          ) : (
            <span className="ai-model-tag">云端未连接</span>
          )}
          {sdcppReadyCount > 0 ? (
            <span className="ai-model-tag resident">
              <Cpu size={11} aria-hidden="true" /> 本机 sd-cli ({sdcppReadyCount} 配方就绪)
            </span>
          ) : (
            <span className="ai-model-tag">本机 sd-cli 未就绪</span>
          )}
        </div>
        {!hasAnyEngine && (
          <p className="ai-model-desc">
            尚未检测到已连接的 Google AI Ultra 云端 Worker 或本机 GGUF 权重。点击右上角「配置云端 / 权重」即可秒级接入。
          </p>
        )}
      </div>

      {/* Backend & Task Slot */}
      <div className="ai-v42-box">
        <div className="ai-v42-head">
          <span>执行算力与任务槽位</span>
          <select
            aria-label="生成式执行后端"
            className="ai-slot-select"
            value={backend}
            disabled={busy !== null}
            onChange={(e) => {
              setBackend(e.currentTarget.value as "auto" | "cloud" | "sdcpp");
              setSelectedModelId("");
            }}
          >
            <option value="auto">自动优选（云端优先）</option>
            <option value="cloud">强制云端 GPU</option>
            <option value="sdcpp">强制本机 sd-cli (GGUF)</option>
          </select>
        </div>

        <div className="ai-personal-filter-row" role="group" aria-label="生成式任务槽位">
          {SLOT_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              title={opt.hint}
              className={`btn btn-xs ${slot === opt.value ? "btn-accent" : "btn-glass"}`}
              disabled={busy !== null}
              onClick={() => {
                setSlot(opt.value);
                setSelectedModelId("");
              }}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <label className="ai-gen-field">
          <span>目标模型（可选指定）</span>
          <select
            aria-label="生成式目标模型"
            className="ai-slot-select"
            value={selectedModelId}
            disabled={busy !== null}
            onChange={(e) => setSelectedModelId(e.currentTarget.value)}
          >
            <option value="">自动匹配当前槽位最优模型</option>
            {modelChoices.map((choice) => (
              <option key={`${choice.target}-${choice.id}`} value={choice.id}>
                {choice.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Prompt & Quick Portrait Recipes */}
      <div className="ai-v42-box">
        <div className="ai-v42-head">
          <span>修图指令 Prompt</span>
        </div>
        <div className="ai-personal-filter-row" aria-label="常用人像指令快捷填充">
          {QUICK_PROMPTS.map((item) => (
            <button
              key={item.label}
              type="button"
              className="btn btn-glass btn-xs"
              disabled={busy !== null}
              onClick={() => {
                setSlot(item.slot);
                setSelectedModelId("");
                setPrompt(item.prompt);
              }}
            >
              {item.label}
            </button>
          ))}
        </div>
        <textarea
          aria-label="AI 生成式指令提示词"
          className="ai-gen-textarea"
          rows={3}
          placeholder="输入自然语言精修/重打光/换装/RGBA 透明主体指令（留空则使用配方默认高保真提示词）…"
          value={prompt}
          disabled={busy !== null}
          onChange={(e) => setPrompt(e.currentTarget.value)}
        />
      </div>

      {/* Multi-Reference Images (up to 16) */}
      <div className="ai-v42-box" data-testid="generative-multiref-box">
        <div className="ai-v42-head">
          <span>
            <ImagePlus size={13} aria-hidden="true" /> 多图参考（{refPaths.length} /{" "}
            {selectedChoice?.maxRefs ?? 16}）
          </span>
          {refPaths.length > 0 && (
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={busy !== null}
              onClick={() => setRefPaths([])}
            >
              清空
            </button>
          )}
        </div>

        <div className="ai-personal-form-row">
          {!isTauri() && (
            <input
              type="text"
              aria-label="添加参考图路径"
              placeholder="输入参考图本地路径（支持 MiniMax H3 16 图 / Qwen-2.1 4 图）"
              value={refDraft}
              disabled={busy !== null || refPaths.length >= 16}
              onChange={(e) => setRefDraft(e.currentTarget.value)}
            />
          )}
          <button
            type="button"
            className="btn btn-glass btn-xs"
            disabled={busy !== null || refPaths.length >= 16 || (!isTauri() && !refDraft.trim())}
            onClick={() => void handleAddRefs()}
          >
            <ImagePlus size={12} aria-hidden="true" /> 添加参考图
          </button>
        </div>

        {refPaths.length > 0 && (
          <ul className="ai-gen-ref-list" aria-label="已挂载参考图列表">
            {refPaths.map((rp, idx) => {
              const name = rp.split(/[\\/]/).pop() || rp;
              return (
                <li key={rp} className="ai-gen-ref-item">
                  <span title={rp}>
                    <strong>#{idx + 1}</strong> {name}
                  </span>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    aria-label={`移除参考图 ${idx + 1}`}
                    disabled={busy !== null}
                    onClick={() => setRefPaths((prev) => prev.filter((item) => item !== rp))}
                  >
                    <Trash2 size={11} aria-hidden="true" />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {/* Fusion Mode, Local Mask, ArcFace Identity Gate & RGBA Writeback Controls */}
      <div className="ai-v42-box">
        <div className="ai-v42-head">
          <span>无损融合护栏 &amp; 局部掩码设置</span>
        </div>

        <div className="ai-gen-controls-grid">
          <label className="ai-gen-field">
            <span>融合模式</span>
            <select
              aria-label="生成式融合模式"
              className="ai-slot-select"
              value={fusionMode}
              disabled={busy !== null}
              onChange={(e) => setFusionMode(e.currentTarget.value as PersonalGenerativeFusionMode)}
            >
              <option value="auto">自动匹配（推荐）</option>
              <option value="multiband_skin">3-Band CIE-LAB 锁毛孔皮肤融合</option>
              <option value="illumination_ratio">光照比值场（零重绘毛孔）</option>
              <option value="identity_gated_restore">ArcFace 门控修复</option>
              <option value="rgba_layer">原生 RGBA 透明图层</option>
              <option value="none">原生直出</option>
            </select>
          </label>

          <label className="ai-gen-field">
            <span>随机种子 Seed</span>
            <input
              type="number"
              aria-label="随机种子"
              min={0}
              max={2147483647}
              step={1}
              value={seed}
              disabled={busy !== null}
              onChange={(e) =>
                setSeed(Math.min(2_147_483_647, Math.max(0, Math.floor(Number(e.currentTarget.value) || 0))))
              }
            />
          </label>
        </div>

        <label className="ai-gen-field">
          <span>融合强度：{Math.round(strength * 100)}%</span>
          <input
            type="range"
            aria-label="生成式融合强度"
            min={0}
            max={1}
            step={0.05}
            value={strength}
            disabled={busy !== null}
            onChange={(e) => setStrength(Number(e.currentTarget.value))}
          />
        </label>

        {/* Localized mask upload / toggle */}
        <div className="ai-gen-mask-row" data-testid="generative-mask-controls">
          <label className="ai-gen-check">
            <input
              type="checkbox"
              checked={useLocalMask && Boolean(activeMaskDataUrl)}
              disabled={busy !== null || !activeMaskDataUrl}
              onChange={(e) => setUseLocalMask(e.currentTarget.checked)}
            />
            <span>
              仅限局部掩码区重绘（黑区 100% 锁定原图）
              {uploadedMaskName ? ` · ${uploadedMaskName}` : externalMaskDataUrl ? " · 已同步画笔掩码" : ""}
            </span>
          </label>
          <div className="ai-personal-form-row">
            <label className="btn btn-glass btn-xs ai-gen-file-btn">
              上传灰度掩码 PNG
              <input
                type="file"
                aria-label="上传局部重绘灰度掩码"
                accept="image/png,image/jpeg,image/webp"
                disabled={busy !== null}
                onChange={(e) => {
                  const file = e.currentTarget.files?.[0] ?? null;
                  handleMaskFileChange(file);
                  e.currentTarget.value = "";
                }}
              />
            </label>
            {uploadedMaskUrl && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                disabled={busy !== null}
                onClick={() => {
                  setUploadedMaskUrl(null);
                  setUploadedMaskName("");
                  if (!externalMaskDataUrl) setUseLocalMask(false);
                }}
              >
                清除掩码
              </button>
            )}
          </div>
        </div>

        <label className="ai-gen-check">
          <input
            type="checkbox"
            checked={enforceIdentityGate}
            disabled={busy !== null}
            onChange={(e) => setEnforceIdentityGate(e.currentTarget.checked)}
          />
          <span>开启 ArcFace 防换脸身份门控（余弦相似度 &lt; 0.72 自动拦截五官漂移）</span>
        </label>

        <label className="ai-gen-check">
          <input
            type="checkbox"
            checked={autoSaveRgba}
            disabled={busy !== null}
            onChange={(e) => setAutoSaveRgba(e.currentTarget.checked)}
          />
          <span>生成后自动将透明 RGBA / PNG 图层落盘到输出目录</span>
        </label>

        <div className="ai-gen-run-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={!inputPath || busy !== null}
            onClick={() => void handleRun()}
          >
            <Sparkles size={14} aria-hidden="true" />
            {busy === "run"
              ? `正在推理与融合（已耗时 ${elapsedSec.toFixed(1)}s）…`
              : "执行 AI 生成式精修"}
          </button>
          {busy === "run" && (
            <button
              type="button"
              className="btn btn-glass btn-xs ai-gen-cancel-btn"
              onClick={() => void handleCancel()}
            >
              <Square size={12} aria-hidden="true" /> 中止推理
            </button>
          )}
        </div>
      </div>

      {error && (
        <p className="ai-personal-message ai-dl-error" role="alert">
          {error}
        </p>
      )}

      {/* Result Preview, Curtain Comparison, Lightbox, ArcFace Telemetry, RGBA & PSD Export */}
      {result?.identity_gate?.status === "blocked" && renderIdentityGateBadge(result.identity_gate)}
      {result?.applied && result.identity_gate?.status !== "blocked" && result.baseline && result.evaluated && (
        <div className="ai-v42-box" data-testid="generative-result-card">
          <div className="ai-v42-head">
            <span>
              <Layers size={13} aria-hidden="true" /> 生成结果 · {result.model_id}
            </span>
            <span className="ai-model-tag resident">
              {result.backend_used === "cloud" ? "云端 GPU" : "本机 sd-cli"} ·{" "}
              {Math.round(result.elapsed_ms)} ms
            </span>
          </div>

          <div className="ai-model-title-row">
            {result.has_alpha && (
              <span className="ai-model-tag recommended">原生 RGBA 透明通道</span>
            )}
            {result.ref_count > 0 && (
              <span className="ai-model-tag">已融合 {result.ref_count} 张参考图</span>
            )}
            <span className="ai-model-tag">融合：{result.fusion_mode}</span>
          </div>

          {result.identity_gate && renderIdentityGateBadge(result.identity_gate)}

          <div className="ai-gen-compare-toolbar">
            <div className="ai-personal-filter-row" role="group" aria-label="生成结果对比视图切换">
              <button
                type="button"
                className={`btn btn-xs ${compareMode === "curtain" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setCompareMode("curtain")}
              >
                卷帘对比
              </button>
              <button
                type="button"
                className={`btn btn-xs ${compareMode === "side" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setCompareMode("side")}
              >
                双图并排
              </button>
            </div>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => {
                setLightboxZoom(1);
                setLightboxOpen(true);
              }}
            >
              <Maximize2 size={12} aria-hidden="true" /> 100% / 200% 审片灯箱
            </button>
          </div>

          {compareMode === "curtain" ? (
            <div className="ai-gen-curtain-wrap" data-testid="generative-split-curtain">
              <div
                className={`ai-gen-curtain-stage ${result.has_alpha ? "ai-rgba-checkerboard" : ""}`}
              >
                <img
                  className="ai-gen-curtain-base"
                  src={result.baseline}
                  alt="生成前原图"
                  style={result.has_alpha ? { clipPath: `inset(0 0 0 ${splitPct}%)` } : undefined}
                />
                <img
                  className="ai-gen-curtain-after"
                  src={result.evaluated}
                  alt="AI 生成式精修结果"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                />
                <div
                  className="ai-gen-curtain-divider"
                  style={{ left: `${splitPct}%` }}
                  aria-hidden="true"
                />
                <span className="ai-gen-curtain-tag is-left">
                  {result.has_alpha ? "RGBA 透明图层" : "生成结果"}
                </span>
                <span className="ai-gen-curtain-tag is-right">原图</span>
              </div>
              <input
                type="range"
                className="ai-gen-curtain-slider"
                aria-label="原图与生成结果对比卷帘"
                min={0}
                max={100}
                value={splitPct}
                onChange={(e) => setSplitPct(Number(e.currentTarget.value))}
              />
            </div>
          ) : (
            <div className="ai-personal-comparison">
              <figure>
                <img src={result.baseline} alt="生成前原图" />
                <figcaption>原图</figcaption>
              </figure>
              <figure className={result.has_alpha ? "ai-rgba-checkerboard" : undefined}>
                <img src={result.evaluated} alt="AI 生成式精修结果" />
                <figcaption>{result.has_alpha ? "RGBA 透明图层" : "生成结果"}</figcaption>
              </figure>
            </div>
          )}

          <div className="ai-personal-form-row">
            <button
              type="button"
              className="btn btn-accent btn-xs"
              disabled={busy !== null || !result.result_id}
              onClick={() => void handleSaveLayer()}
            >
              <Save size={12} aria-hidden="true" />
              {busy === "save"
                ? "写入中…"
                : result.has_alpha
                  ? "写入透明 RGBA 图层文件"
                  : "写入 PNG 图层到磁盘"}
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={busy !== null || !result.result_id}
              onClick={() => void handleExportPsd()}
            >
              <FileStack size={12} aria-hidden="true" />
              {busy === "psd" ? "导出 PSD 中…" : "导出多层 PSD"}
            </button>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              disabled={busy !== null || !result.result_id}
              onClick={() => void handleDownload()}
            >
              <Download size={12} aria-hidden="true" /> {busy === "download" ? "下载中…" : "下载原尺寸 PNG"}
            </button>
          </div>
          {!result.result_id && <p role="alert">原尺寸结果不可用，请重新生成。</p>}

          {savedPath && (
            <p className="ai-verified-ok" role="status">
              已落盘图层：{savedPath}
            </p>
          )}
          {psdResult && (
            <p className="ai-verified-ok" role="status">
              {psdResult.format === "psd" ? "已导出多层 PSD：" : "已保存回退图层："}
              {psdResult.path}
              {psdResult.message ? `（${psdResult.message}）` : ""}
            </p>
          )}

          <dialog
            ref={lightboxRef}
            className="pc-glass-dialog ai-gen-lightbox"
            aria-label="生成结果高清审片灯箱"
            onClose={() => setLightboxOpen(false)}
          >
            <div className="ai-gen-lightbox-head">
              <strong>高清审片灯箱 · {result.model_id}</strong>
              <div className="ai-personal-filter-row">
                {([1, 1.5, 2] as const).map((z) => (
                  <button
                    key={z}
                    type="button"
                    className={`btn btn-xs ${lightboxZoom === z ? "btn-accent" : "btn-glass"}`}
                    onClick={() => setLightboxZoom(z)}
                  >
                    {z === 1 ? "适应 (100%)" : `${Math.round(z * 100)}%`}
                  </button>
                ))}
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  aria-label="关闭审片灯箱"
                  onClick={() => setLightboxOpen(false)}
                >
                  <X size={13} aria-hidden="true" /> 关闭
                </button>
              </div>
            </div>
            <div className="ai-gen-lightbox-body">
              <div
                className={`ai-gen-curtain-stage ${result.has_alpha ? "ai-rgba-checkerboard" : ""}`}
                style={{ width: `${lightboxZoom * 100}%` }}
              >
                <img
                  className="ai-gen-curtain-base"
                  src={result.baseline}
                  alt="灯箱原图"
                  style={result.has_alpha ? { clipPath: `inset(0 0 0 ${splitPct}%)` } : undefined}
                />
                <img
                  className="ai-gen-curtain-after"
                  src={result.evaluated}
                  alt="灯箱生成结果"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                />
                <div
                  className="ai-gen-curtain-divider"
                  style={{ left: `${splitPct}%` }}
                  aria-hidden="true"
                />
              </div>
            </div>
            <input
              type="range"
              className="ai-gen-curtain-slider"
              aria-label="灯箱原图与生成结果对比卷帘"
              min={0}
              max={100}
              value={splitPct}
              onChange={(e) => setSplitPct(Number(e.currentTarget.value))}
            />
          </dialog>
        </div>
      )}
    </div>
  );
}

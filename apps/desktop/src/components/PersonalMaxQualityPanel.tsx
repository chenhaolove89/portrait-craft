import {
  Cloud,
  Cpu,
  Download,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  configurePersonalCloud,
  configurePersonalSdCpp,
  fetchPersonalCatalog,
  fetchPersonalCloudStatus,
  fetchPersonalDoctor,
  fetchPersonalSdCppStatus,
  previewPersonalCloudSlot,
  unloadPersonalCloudModels,
} from "../services/client";
import type {
  LicenseTier,
  PersonalCatalogResponse,
  PersonalCloudPreviewResult,
  PersonalCloudStatus,
  PersonalDoctorReport,
  SdCppEngineStatus,
} from "../types/api";

export interface PersonalMaxQualityLoaders {
  fetchCatalog?: typeof fetchPersonalCatalog;
  fetchSdCpp?: typeof fetchPersonalSdCppStatus;
  configureSdCpp?: typeof configurePersonalSdCpp;
  fetchCloud?: typeof fetchPersonalCloudStatus;
  configureCloud?: typeof configurePersonalCloud;
  unloadCloud?: typeof unloadPersonalCloudModels;
  previewCloudSlot?: typeof previewPersonalCloudSlot;
  fetchDoctor?: typeof fetchPersonalDoctor;
}

export interface PersonalMaxQualityPanelProps {
  photoPath?: string;
  commercialOnly?: boolean;
  onNotice?: (message: string) => void;
  syncVersion?: number;
  onCloudChanged?: () => void;
  initialCatalog?: PersonalCatalogResponse | null;
  initialSdCpp?: SdCppEngineStatus | null;
  initialCloud?: PersonalCloudStatus | null;
  loaders?: PersonalMaxQualityLoaders;
}

const LICENSE_BADGE_META: Record<LicenseTier, { className: string; prefix: string }> = {
  commercial_safe: { className: "commercial-safe", prefix: "纯商用" },
  conditional_community: { className: "conditional-community", prefix: "条件社区" },
  personal_non_commercial: { className: "noncommercial", prefix: "个人非商" },
};

const FUSION_MODE_LABELS: Record<string, string> = {
  multiband_skin: "多频段皮肤融合（锁毛孔/五官）",
  illumination_ratio: "光照比值场融合（零重绘毛孔）",
  identity_gated_restore: "ArcFace ID 门控修复",
  alpha_matte: "16-bit 抠图 Alpha",
  depth_map: "高精度深度图",
  normal_map: "3D 法线场",
  semantic_mask: "语义分割遮罩",
  inpaint_feather: "羽化消除修复",
  none: "原生输出",
};

const SLOT_LABELS: Record<string, string> = {
  matte: "发丝抠图",
  face_parsing: "面部 19 类解析",
  human_parsing: "人体 28 类解析",
  face_detector: "人脸检测",
  demographics: "年龄与属性",
  scene_parsing: "场景分割",
  depth: "单目深度",
  inpaint: "智能消除",
  relight: "3D 法线重打光",
  restore: "画质超分/去噪",
  face_restore: "人脸挽救",
  face_embed: "身份向量锁",
  body_pose: "人体姿态",
  interactive_seg: "交互式分割",
  generative_retouch: "生成式精修",
  generative_edit: "指令精修/换装",
  generative_relight: "生成式重打光",
  neural_color_match: "神经追色",
  culling_iq: "美学选片",
  vlm_agent: "多模态视觉修图师",
};

function renderLicenseBadge(tier: LicenseTier, license: string) {
  const meta = LICENSE_BADGE_META[tier];
  return (
    <span className={`ai-model-tag ${meta.className}`} title={`${meta.prefix} · ${license}`}>
      {meta.prefix} · {license}
    </span>
  );
}

export function PersonalMaxQualityPanel({
  photoPath = "",
  commercialOnly = false,
  onNotice,
  syncVersion = 0,
  onCloudChanged,
  initialCatalog = null,
  initialSdCpp = null,
  initialCloud = null,
  loaders,
}: PersonalMaxQualityPanelProps) {
  const loadCatalog = loaders?.fetchCatalog ?? fetchPersonalCatalog;
  const loadSdCpp = loaders?.fetchSdCpp ?? fetchPersonalSdCppStatus;
  const saveSdCpp = loaders?.configureSdCpp ?? configurePersonalSdCpp;
  const loadCloud = loaders?.fetchCloud ?? fetchPersonalCloudStatus;
  const saveCloud = loaders?.configureCloud ?? configurePersonalCloud;
  const unloadCloud = loaders?.unloadCloud ?? unloadPersonalCloudModels;
  const runCloudPreview = loaders?.previewCloudSlot ?? previewPersonalCloudSlot;
  const loadDoctor = loaders?.fetchDoctor ?? fetchPersonalDoctor;

  const [catalog, setCatalog] = useState<PersonalCatalogResponse | null>(initialCatalog);
  const [sdcpp, setSdCpp] = useState<SdCppEngineStatus | null>(initialSdCpp);
  const [cloud, setCloud] = useState<PersonalCloudStatus | null>(initialCloud);

  const [cloudUrlDraft, setCloudUrlDraft] = useState<string>(initialCloud?.base_url ?? "");
  const [cloudTokenDraft, setCloudTokenDraft] = useState<string>("");
  const [runtimeDirDraft, setRuntimeDirDraft] = useState<string>(initialSdCpp?.runtime_dir ?? "");
  const [weightsDirDraft, setWeightsDirDraft] = useState<string>(initialSdCpp?.weights_dir ?? "");
  const [licenseFilter, setLicenseFilter] = useState<"all" | LicenseTier>("all");

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cloudPreview, setCloudPreview] = useState<PersonalCloudPreviewResult | null>(null);
  const [doctorReport, setDoctorReport] = useState<PersonalDoctorReport | null>(null);
  const [doctorVerifySha, setDoctorVerifySha] = useState<boolean>(false);

  const refreshAll = useCallback(
    async (probeCloud = false) => {
      const [catRes, sdRes, cloudRes] = await Promise.allSettled([
        loadCatalog({ commercialOnly }),
        loadSdCpp(),
        loadCloud(probeCloud),
      ]);
      if (catRes.status === "fulfilled") {
        setCatalog(catRes.value);
      }
      if (sdRes.status === "fulfilled") {
        setSdCpp(sdRes.value);
        setRuntimeDirDraft((prev) => prev || sdRes.value.runtime_dir || "");
        setWeightsDirDraft((prev) => prev || sdRes.value.weights_dir || "");
      }
      if (cloudRes.status === "fulfilled") {
        setCloud(cloudRes.value);
        setCloudUrlDraft(cloudRes.value.base_url || "");
      }
    },
    [commercialOnly, loadCatalog, loadCloud, loadSdCpp],
  );

  const prevPhotoPathRef = useRef<string>(photoPath);
  useEffect(() => {
    if (prevPhotoPathRef.current !== photoPath) {
      prevPhotoPathRef.current = photoPath;
      setCloudPreview(null);
    }
  }, [photoPath]);

  useEffect(() => {
    void refreshAll(false);
  }, [refreshAll, syncVersion]);

  const handleSaveCloud = async (disconnect = false) => {
    setError(null);
    setBusyAction(disconnect ? "cloud_disconnect" : "cloud_connect");
    try {
      const next = disconnect
        ? await saveCloud("", "")
        : await saveCloud(cloudUrlDraft.trim(), cloudTokenDraft.trim() || undefined);
      setCloud(next);
      onCloudChanged?.();
      if (disconnect) {
        setCloudUrlDraft("");
        setCloudTokenDraft("");
        setCloudPreview(null);
        onNotice?.("已断开云端 GPU 算力，所有重型槽位回落本机显卡。");
      } else if (next.status === "ready" && next.capabilities) {
        onNotice?.(
          `已连接云端 ${next.capabilities.tier_code} · ${next.capabilities.gpu_name}（${Math.round(next.capabilities.vram_total_mb / 1024)} GB）`,
        );
      } else if (next.error) {
        setError(`云端地址已保存，但探测失败：${next.error}`);
      }
      const nextCat = await loadCatalog({ commercialOnly });
      setCatalog(nextCat);
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存云端算力配置失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleProbeCloud = async () => {
    setError(null);
    setBusyAction("cloud_probe");
    try {
      const next = await loadCloud(true);
      setCloud(next);
      onCloudChanged?.();
      if (next.status === "unreachable" && next.error) {
        setError(`云端探测失败：${next.error}`);
      } else if (next.status === "ready") {
        const nextCat = await loadCatalog({ commercialOnly });
        setCatalog(nextCat);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "云端探测失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleUnloadCloud = async () => {
    setError(null);
    setBusyAction("cloud_unload");
    try {
      const res = await unloadCloud();
      onNotice?.(res.message ?? `已卸载 ${res.unloaded.length} 个云端模型。`);
      const next = await loadCloud(true);
      setCloud(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "释放云端显存失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunDoctor = async () => {
    setError(null);
    setBusyAction("doctor");
    try {
      const report = await loadDoctor({
        verifySha256: doctorVerifySha,
        probeCloud: Boolean(cloud?.configured),
      });
      setDoctorReport(report);
      onNotice?.(
        `体检完成：${report.gpu_name}（${report.local_tier_code}）· ${report.recipes.filter((r) => r.ready).length}/${report.recipes.length} 配方就绪`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "执行环境体检失败");
    } finally {
      setBusyAction(null);
    }
  };

  const handlePreviewCloudSlot = async (slot: string, modelId?: string) => {
    if (!photoPath) return;
    const targetPhoto = photoPath;
    setError(null);
    setBusyAction(`cloud_preview:${slot}`);
    setCloudPreview(null);
    try {
      const res = await runCloudPreview(slot, targetPhoto, { modelId });
      if (prevPhotoPathRef.current !== targetPhoto) return;
      setCloudPreview(res);
      if (!res.applied && res.message) {
        setError(res.message);
      }
    } catch (err) {
      if (prevPhotoPathRef.current !== targetPhoto) return;
      setError(err instanceof Error ? err.message : `云端槽位 ${slot} 预览失败`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleSaveSdCpp = async () => {
    if (!runtimeDirDraft.trim()) return;
    setError(null);
    setBusyAction("sdcpp_save");
    try {
      const next = await saveSdCpp(runtimeDirDraft.trim(), weightsDirDraft.trim() || undefined);
      setSdCpp(next);
      onCloudChanged?.();
      onNotice?.(
        next.state === "ready"
          ? "已接入统一 sd-cli (GGUF) 个人生成式运行库。"
          : "目录已保存，但尚未检测到 sd-cli 可执行文件。",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "校验 sd-cli 目录失败");
    } finally {
      setBusyAction(null);
    }
  };

  const matrixEntries = useMemo(() => {
    if (!catalog) return [];
    const entries = Object.entries(catalog.recommended_matrix);
    if (licenseFilter === "all") return entries;
    return entries.filter(([, entry]) => entry.license_tier === licenseFilter);
  }, [catalog, licenseFilter]);

  const photoName = photoPath ? photoPath.split(/[\\/]/).pop() || photoPath : "";
  const caps = cloud?.capabilities ?? null;
  const plan = sdcpp?.hardware_plan ?? null;
  const hasFilteredPersonalCloudSlots = Boolean(
    commercialOnly && cloud?.status === "ready" && caps?.slots.some((s) => !s.commercial_ok),
  );

  return (
    <section
      className="ai-tier-section ai-personal-max-quality"
      aria-labelledby="ai-personal-max-quality-title"
    >
      <div className="ai-section-head">
        <h3 id="ai-personal-max-quality-title" className="ai-section-title">
          <Sparkles size={13} aria-hidden="true" /> 个人极致画质引擎 · 云端算力直连 &amp; GGUF 配方
        </h3>
        <span className="ai-section-caption">
          本机 RTX 2080 8GB 安全串行 + Google AI Ultra 云端 GPU 槽位直连（含 3 级开源协议标注）
        </span>
      </div>

      {error && (
        <p className="ai-personal-message ai-dl-error" role="alert">
          {error}
        </p>
      )}

      <div className="ai-personal-grid">
        {/* 1. Google AI Ultra / Cloud GPU Slot Offload */}
        <div className="ai-model-row ai-personal-model" data-testid="personal-cloud-card">
          <div className="ai-personal-model-line">
            <div className="ai-model-title-row">
              <Cloud size={14} aria-hidden="true" />
              <strong>Google AI Ultra / 云端 GPU 直连</strong>
              {cloud?.status === "ready" && caps ? (
                <>
                  <span className="ai-verified-ok">
                    {caps.tier_code} · {caps.gpu_name} · {Math.round(caps.vram_total_mb / 1024)}GB
                    {caps.resident_mode ? " · 热驻留" : ""}
                  </span>
                  {caps.vram_free_mb > 0 && (
                    <span className="ai-model-tag resident">
                      剩余显存 {(caps.vram_free_mb / 1024).toFixed(1)} GB
                    </span>
                  )}
                </>
              ) : cloud?.status === "unreachable" ? (
                <span className="ai-dl-error">云端连接不可达</span>
              ) : (
                <span className="ai-model-tag">未连接 · 仅使用本机显卡</span>
              )}
            </div>
            {cloud?.configured && (
              <div className="ai-model-actions">
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={busyAction !== null}
                  onClick={() => void handleProbeCloud()}
                >
                  <RefreshCw size={12} aria-hidden="true" /> 重新探测
                </button>
                {cloud.status === "ready" && (
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={busyAction !== null}
                    onClick={() => void handleUnloadCloud()}
                  >
                    <Trash2 size={12} aria-hidden="true" />{" "}
                    {busyAction === "cloud_unload" ? "释放中…" : "释放云端显存"}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={busyAction !== null}
                  onClick={() => void handleSaveCloud(true)}
                >
                  断开云端
                </button>
              </div>
            )}
          </div>

          <p className="ai-model-desc">
            在 Google Colab（L4 24G / A100 40G / G4 RTX PRO 6000 96G / H100 80G）运行
            <code>cloud_worker/colab_launcher.ipynb</code>，粘贴隧道地址即可自动升级重型槽位。
          </p>

          {hasFilteredPersonalCloudSlots && (
            <p className="ai-personal-message" role="note">
              当前处于「仅商用安全权重」模式：常规修图自动卸载仅调用云端 MIT / Apache-2.0
              槽位；如需在常规修图中同时启用云端 BiRefNet-V2 4K / Sapiens2-5B / Depth Pro 2 /
              ObjectClear / OSDFace，请将上方「模型商业授权筛选」切换为「ALL · 扩展协议」。
            </p>
          )}

          <form
            className="ai-personal-form-row"
            onSubmit={(event) => {
              event.preventDefault();
              if (cloudUrlDraft.trim() && busyAction === null) void handleSaveCloud(false);
            }}
          >
            <input
              type="text"
              aria-label="云端 Worker 地址"
              placeholder="https://xxxx.trycloudflare.com"
              value={cloudUrlDraft}
              disabled={busyAction !== null}
              onChange={(e) => setCloudUrlDraft(e.currentTarget.value)}
            />
            <input
              type="password"
              aria-label="云端访问令牌"
              placeholder={cloud?.has_token ? "已保存令牌（留空保持不变）" : "Bearer Token（可选）"}
              value={cloudTokenDraft}
              disabled={busyAction !== null}
              onChange={(e) => setCloudTokenDraft(e.currentTarget.value)}
            />
            <button
              type="submit"
              className="btn btn-accent btn-xs"
              disabled={!cloudUrlDraft.trim() || busyAction !== null}
            >
              {busyAction === "cloud_connect" ? "连接探测中…" : "连接并检测算力"}
            </button>
          </form>

          {cloud?.status === "ready" && caps && caps.slots.length > 0 && (
            <div className="ai-personal-chips" aria-label="云端就绪重型槽位">
              {caps.slots.map((slotInfo) => (
                <div key={`${slotInfo.slot}-${slotInfo.model_id}`} className="ai-personal-chip">
                  <div className="ai-personal-chip-head">
                    <strong>{SLOT_LABELS[slotInfo.slot] ?? slotInfo.slot}</strong>
                    {photoPath && slotInfo.slot !== "inpaint" ? (
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={busyAction !== null}
                        onClick={() => void handlePreviewCloudSlot(slotInfo.slot, slotInfo.model_id)}
                      >
                        {busyAction === `cloud_preview:${slotInfo.slot}` ? "推理中…" : "云端预览"}
                      </button>
                    ) : slotInfo.slot === "inpaint" ? (
                      <span className="ai-model-tag">需涂抹掩码 · 消除笔刷自动调用</span>
                    ) : null}
                  </div>
                  <div className="ai-model-title-row">
                    <span>{slotInfo.name}</span>
                    <span className="ai-model-tag">{slotInfo.precision.toUpperCase()}</span>
                    {slotInfo.loaded_in_vram && (
                      <span className="ai-model-tag resident">显存常驻</span>
                    )}
                    {commercialOnly && !slotInfo.commercial_ok && (
                      <span className="ai-model-tag conditional-community">常规管线受商用策略过滤</span>
                    )}
                  </div>
                  <div className="ai-model-title-row">
                    {renderLicenseBadge(slotInfo.license_tier, slotInfo.license)}
                  </div>
                </div>
              ))}
            </div>
          )}

          {cloudPreview?.applied && cloudPreview.baseline && cloudPreview.evaluated && (
            <>
              <div className="ai-model-title-row">
                <span className="ai-verified-ok">
                  云端预览完成 · {cloudPreview.model_id} · {Math.round(cloudPreview.elapsed_ms)} ms
                </span>
                <span className="ai-model-tag recommended">
                  {FUSION_MODE_LABELS[cloudPreview.fusion_mode] ?? cloudPreview.fusion_mode}
                </span>
              </div>
              <div className="ai-personal-comparison">
                <figure>
                  <img src={cloudPreview.baseline} alt="原图" />
                  <figcaption>原图</figcaption>
                </figure>
                <figure>
                  <img src={cloudPreview.evaluated} alt="云端 GPU 融合预览效果" />
                  <figcaption>云端 {cloudPreview.model_id}</figcaption>
                </figure>
              </div>
              <a
                className="btn btn-glass btn-xs ai-personal-download"
                href={cloudPreview.evaluated}
                download={`${(photoName || "preview").replace(/\.[^.]+$/, "")}-${cloudPreview.slot}.png`}
              >
                <Download size={13} aria-hidden="true" /> 保存云端预览 PNG
              </a>
            </>
          )}
        </div>

        {/* 2. Unified sd-cli (GGUF) Local Generative Runner */}
        <div className="ai-model-row ai-personal-model" data-testid="personal-sdcpp-card">
          <div className="ai-personal-model-line">
            <div className="ai-model-title-row">
              <Cpu size={14} aria-hidden="true" />
              <strong>统一 sd-cli (GGUF) 生成式配方引擎</strong>
              {sdcpp?.state === "ready" ? (
                <span className="ai-verified-ok">运行库就绪</span>
              ) : (
                <span className="ai-model-tag">待配置 sd-cli 目录</span>
              )}
              {plan && (
                <span
                  className={`ai-model-tag ${plan.turing_guard_active ? "conditional-community" : "resident"}`}
                >
                  {plan.turing_guard_active
                    ? `Turing 安全护栏 · ${plan.attention_arg} · ${plan.params_backend} offload`
                    : `${plan.backend} · ${plan.attention_arg} · ${plan.params_backend}`}
                </span>
              )}
            </div>
          </div>

          <form
            className="ai-personal-form-row"
            onSubmit={(event) => {
              event.preventDefault();
              if (runtimeDirDraft.trim() && busyAction === null) void handleSaveSdCpp();
            }}
          >
            <input
              type="text"
              aria-label="sd-cli 运行库目录"
              placeholder="sd-cli 运行库目录（包含 sd-cli / sd-cli.exe）"
              value={runtimeDirDraft}
              disabled={busyAction !== null}
              onChange={(e) => setRuntimeDirDraft(e.currentTarget.value)}
            />
            <input
              type="text"
              aria-label="GGUF 权重根目录"
              placeholder="GGUF 权重根目录（留空则与运行库目录相同）"
              value={weightsDirDraft}
              disabled={busyAction !== null}
              onChange={(e) => setWeightsDirDraft(e.currentTarget.value)}
            />
            <button
              type="submit"
              className="btn btn-glass btn-xs"
              disabled={!runtimeDirDraft.trim() || busyAction !== null}
            >
              {busyAction === "sdcpp_save" ? "校验中…" : "校验并接入"}
            </button>
          </form>

          {sdcpp && sdcpp.recipes.length > 0 && (
            <div className="ai-personal-chips" aria-label="本地 sd-cli GGUF 配方清单">
              {sdcpp.recipes.map((recipe) => (
                <div key={recipe.recipe_id} className="ai-personal-chip">
                  <div className="ai-personal-chip-head">
                    <strong>{recipe.name}</strong>
                    <span className={recipe.ready ? "ai-verified-ok" : "ai-model-tag"}>
                      {recipe.ready
                        ? "已就绪"
                        : recipe.missing_weights.length > 0
                          ? `缺 ${recipe.missing_weights.length} 个权重`
                          : "缺运行库"}
                    </span>
                  </div>
                  <div className="ai-model-title-row">
                    {renderLicenseBadge(recipe.license_tier, recipe.license)}
                    {recipe.supports_rgba_output && (
                      <span className="ai-model-tag recommended">原生 RGBA</span>
                    )}
                  </div>
                  <span className="ai-model-desc">
                    {FUSION_MODE_LABELS[recipe.fusion_mode] ?? recipe.fusion_mode}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* 2.5 One-Click Personal RTX 2080 / Environment Doctor */}
        <div className="ai-model-row ai-personal-model" data-testid="personal-doctor-card">
          <div className="ai-personal-model-line">
            <div className="ai-model-title-row">
              <Stethoscope size={14} aria-hidden="true" />
              <strong>一键本机 RTX 2080 / 个人画质环境体检</strong>
              {doctorReport && (
                <span className="ai-verified-ok">
                  {doctorReport.gpu_name} · {doctorReport.local_tier_code}
                  {doctorReport.compute_capability ? ` (${doctorReport.compute_capability})` : ""}
                </span>
              )}
            </div>
            <div className="ai-model-actions">
              <label className="ai-doctor-sha-toggle">
                <input
                  type="checkbox"
                  checked={doctorVerifySha}
                  disabled={busyAction !== null}
                  onChange={(e) => setDoctorVerifySha(e.currentTarget.checked)}
                />
                <span>深度校验 SHA-256</span>
              </label>
              <button
                type="button"
                className="btn btn-glass btn-xs"
                disabled={busyAction !== null}
                onClick={() => void handleRunDoctor()}
              >
                <Stethoscope size={12} aria-hidden="true" />{" "}
                {busyAction === "doctor" ? "体检扫描中…" : "一键本机 RTX 2080 体检"}
              </button>
            </div>
          </div>

          {doctorReport && (
            <div className="ai-doctor-report" role="region" aria-label="本机体检诊断报告">
              <div className="ai-model-title-row">
                <span
                  className={`ai-model-tag ${doctorReport.turing_guard_active ? "conditional-community" : "resident"}`}
                >
                  {doctorReport.turing_guard_active
                    ? "Turing sm_75 安全护栏已启用"
                    : "标准 CUDA / GPU 路径"}
                </span>
                <span className={doctorReport.sdcpp_runtime_ready ? "ai-verified-ok" : "ai-model-tag"}>
                  {doctorReport.sdcpp_runtime_ready ? "sd-cli 就绪" : "未配置 sd-cli"}
                </span>
                <span className={doctorReport.arcface.ready ? "ai-verified-ok" : "ai-model-tag"}>
                  {doctorReport.arcface.ready
                    ? "ArcFace 身份门禁已就绪"
                    : "未检测到 ArcFace (glintr100.onnx)"}
                </span>
                {doctorReport.runtime_manifest_present && (
                  <span
                    className={
                      doctorReport.runtime_manifest_ok === false ? "ai-dl-error" : "ai-verified-ok"
                    }
                  >
                    {doctorReport.runtime_manifest_ok === false
                      ? "运行库哈希校验异常"
                      : "运行库哈希校验通过"}
                  </span>
                )}
              </div>

              {doctorReport.runtime_error && (
                <p className="ai-personal-message ai-dl-error">{doctorReport.runtime_error}</p>
              )}

              {doctorReport.recipes.length > 0 && (
                <div className="ai-personal-chips" aria-label="体检配方权重清单">
                  {doctorReport.recipes.map((rc) => {
                    const missingWeights = rc.weights.filter((w) => !w.optional && !w.exists);
                    return (
                      <div key={rc.recipe_id} className="ai-personal-chip">
                        <div className="ai-personal-chip-head">
                          <strong>{rc.name}</strong>
                          <span className={rc.ready ? "ai-verified-ok" : "ai-model-tag"}>
                            {rc.ready ? "完整就绪" : `缺 ${rc.missing_count} 个必填权重`}
                          </span>
                        </div>
                        {missingWeights.length > 0 && (
                          <span className="ai-model-desc">
                            缺失：{missingWeights.map((w) => w.relative_path).join("、")}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {doctorReport.recommendations.length > 0 && (
                <ul className="ai-doctor-recs" aria-label="优化建议">
                  {doctorReport.recommendations.map((rec, idx) => (
                    <li key={idx}>{rec}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {/* 3. Personal Max-Quality 3-Tier License Matrix Overview */}
        {catalog && (
          <div className="ai-model-row ai-personal-model" data-testid="personal-catalog-card">
            <div className="ai-personal-model-line">
              <div className="ai-model-title-row">
                <ShieldCheck size={14} aria-hidden="true" />
                <strong>当前最优槽位推荐矩阵</strong>
                <span className="ai-model-tag">
                  本机 {catalog.local_tier_code}
                  {catalog.cloud_tier ? ` + 云端 ${catalog.cloud_tier}` : ""}
                </span>
                {catalog.turing_guard_active && (
                  <span className="ai-model-tag conditional-community">
                    已启用 RTX 2080 / Turing 兼容过滤
                  </span>
                )}
              </div>
            </div>

            <div className="ai-personal-filter-row" role="group" aria-label="个人模型协议分级筛选">
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "all" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("all")}
              >
                全部 ({catalog.models.length})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "commercial_safe" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("commercial_safe")}
              >
                纯商用 ({catalog.license_summary.commercial_safe ?? 0})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "conditional_community" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("conditional_community")}
              >
                条件社区 ({catalog.license_summary.conditional_community ?? 0})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "personal_non_commercial" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("personal_non_commercial")}
              >
                个人非商 ({catalog.license_summary.personal_non_commercial ?? 0})
              </button>
            </div>

            <div className="ai-personal-chips" aria-label="槽位最优模型推荐">
              {matrixEntries.map(([slot, entry]) => (
                <div key={slot} className="ai-personal-chip">
                  <div className="ai-personal-chip-head">
                    <strong>{SLOT_LABELS[slot] ?? slot}</strong>
                    <span
                      className={`ai-model-tag ${entry.execution_target === "cloud" ? "recommended" : "resident"}`}
                    >
                      {entry.execution_target === "cloud" ? "云端直连" : "本机运行"}
                    </span>
                  </div>
                  <div className="ai-model-title-row">
                    <span>{entry.name}</span>
                    <span className="ai-model-tag">{entry.precision.toUpperCase()}</span>
                  </div>
                  <div className="ai-model-title-row">
                    {renderLicenseBadge(entry.license_tier, entry.license)}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

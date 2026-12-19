import {
  Cloud,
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
  fetchPersonalCatalog,
  fetchPersonalCloudStatus,
  fetchPersonalDoctor,
  previewPersonalCloudSlot,
  unloadPersonalCloudModels,
} from "../services/client";
import type {
  LicenseTier,
  PersonalCatalogResponse,
  PersonalCloudPreviewResult,
  PersonalCloudStatus,
  PersonalDoctorReport,
} from "../types/api";

export interface PersonalMaxQualityLoaders {
  fetchCatalog?: typeof fetchPersonalCatalog;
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
  onCloudProbed?: () => void;
  initialCatalog?: PersonalCatalogResponse | null;
  initialCloud?: PersonalCloudStatus | null;
  loaders?: PersonalMaxQualityLoaders;
}

const LICENSE_BADGE_META: Record<LicenseTier, { className: string; prefix: string }> = {
  commercial_safe: { className: "commercial-safe", prefix: "纯商用" },
  conditional_community: { className: "conditional-community", prefix: "条件社区" },
  personal_non_commercial: { className: "noncommercial", prefix: "个人非商" },
};

const FUSION_MODE_LABELS: Record<string, string> = {
  illumination_ratio: "光照比值场融合（零重绘毛孔）",
  alpha_matte: "16-bit 抠图 Alpha",
  depth_map: "高精度深度图",
  normal_map: "3D 法线场",
  semantic_mask: "语义分割遮罩",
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
  face_embed: "身份向量锁",
  body_pose: "人体姿态",
  interactive_seg: "交互式分割",
  neural_color_match: "神经追色",
  culling_iq: "美学选片",
  vlm_agent: "多模态视觉修图师",
};

function isAnalysisSlot(slot: string) {
  return Object.hasOwn(SLOT_LABELS, slot) && slot !== "inpaint" && slot !== "restore";
}

function renderLicenseBadge(tier: LicenseTier | string, license: string) {
  const meta =
    LICENSE_BADGE_META[tier as LicenseTier] ?? LICENSE_BADGE_META.personal_non_commercial;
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
  onCloudProbed,
  initialCatalog = null,
  initialCloud = null,
  loaders,
}: PersonalMaxQualityPanelProps) {
  const loadCatalog = loaders?.fetchCatalog ?? fetchPersonalCatalog;
  const loadCloud = loaders?.fetchCloud ?? fetchPersonalCloudStatus;
  const saveCloud = loaders?.configureCloud ?? configurePersonalCloud;
  const unloadCloud = loaders?.unloadCloud ?? unloadPersonalCloudModels;
  const runCloudPreview = loaders?.previewCloudSlot ?? previewPersonalCloudSlot;
  const loadDoctor = loaders?.fetchDoctor ?? fetchPersonalDoctor;

  const [catalog, setCatalog] = useState<PersonalCatalogResponse | null>(initialCatalog);
  const [cloud, setCloud] = useState<PersonalCloudStatus | null>(initialCloud);

  const [cloudUrlDraft, setCloudUrlDraft] = useState<string>(initialCloud?.base_url ?? "");
  const [cloudTokenDraft, setCloudTokenDraft] = useState<string>("");
  const [licenseFilter, setLicenseFilter] = useState<"all" | LicenseTier>("all");

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cloudPreview, setCloudPreview] = useState<PersonalCloudPreviewResult | null>(null);
  const [doctorReport, setDoctorReport] = useState<PersonalDoctorReport | null>(null);
  const [doctorVerifySha, setDoctorVerifySha] = useState<boolean>(false);
  const cloudUrlDirtyRef = useRef(false);
  const mountedRef = useRef(true);
  const dataSeqRef = useRef(0);
  const actionSeqRef = useRef(0);
  const onCloudProbedRef = useRef(onCloudProbed);
  onCloudProbedRef.current = onCloudProbed;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const refreshAll = useCallback(
    async (probeCloud = false) => {
      const dataSeq = ++dataSeqRef.current;
      if (probeCloud) {
        const [cloudRes] = await Promise.allSettled([loadCloud(true)]);
        if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
        if (cloudRes.status === "fulfilled") {
          setCloud(cloudRes.value);
          if (!cloudUrlDirtyRef.current) {
            setCloudUrlDraft(cloudRes.value.base_url || "");
          }
        }
        onCloudProbedRef.current?.();
        const [catRes] = await Promise.allSettled([loadCatalog({ commercialOnly })]);
        if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
        if (catRes.status === "fulfilled") {
          setCatalog(catRes.value);
        }
        return;
      }
      const [catRes, cloudRes] = await Promise.allSettled([
        loadCatalog({ commercialOnly }),
        loadCloud(false),
      ]);
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      if (catRes.status === "fulfilled") {
        setCatalog(catRes.value);
      }
      if (cloudRes.status === "fulfilled") {
        setCloud(cloudRes.value);
        if (!cloudUrlDirtyRef.current) {
          setCloudUrlDraft(cloudRes.value.base_url || "");
        }
      }
    },
    [commercialOnly, loadCatalog, loadCloud],
  );

  const prevPhotoPathRef = useRef<string>(photoPath);
  useEffect(() => {
    if (prevPhotoPathRef.current !== photoPath) {
      prevPhotoPathRef.current = photoPath;
      setCloudPreview(null);
    }
  }, [photoPath]);

  const prevSyncVersionRef = useRef<number>(syncVersion);
  useEffect(() => {
    const syncBumped = prevSyncVersionRef.current !== syncVersion;
    prevSyncVersionRef.current = syncVersion;
    void refreshAll(syncBumped);
  }, [refreshAll, syncVersion]);

  const handleSaveCloud = async (disconnect = false) => {
    const dataSeq = ++dataSeqRef.current;
    const actionSeq = ++actionSeqRef.current;
    setError(null);
    setBusyAction(disconnect ? "cloud_disconnect" : "cloud_connect");
    try {
      const next = disconnect
        ? await saveCloud("", "")
        : await saveCloud(cloudUrlDraft.trim(), cloudTokenDraft.trim() || undefined);
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      cloudUrlDirtyRef.current = false;
      setCloud(next);
      setCloudTokenDraft("");
      onCloudChanged?.();
      if (disconnect) {
        setCloudUrlDraft("");
        setCloudPreview(null);
        onNotice?.("已断开云端 GPU 算力，所有重型槽位回落本机显卡。");
      } else if (next.status === "ready" && next.capabilities) {
        setCloudUrlDraft(next.base_url || cloudUrlDraft.trim());
        onNotice?.(
          `已连接云端 ${next.capabilities.tier_code} · ${next.capabilities.gpu_name}（${Math.round(next.capabilities.vram_total_mb / 1024)} GB）`,
        );
      } else if (next.error) {
        setError(`云端地址已保存，但探测失败：${next.error}`);
      }
      const nextCat = await loadCatalog({ commercialOnly });
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCatalog(nextCat);
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : "保存云端算力配置失败");
    } finally {
      if (mountedRef.current && actionSeqRef.current === actionSeq) setBusyAction(null);
    }
  };

  const handleProbeCloud = async () => {
    const dataSeq = ++dataSeqRef.current;
    const actionSeq = ++actionSeqRef.current;
    setError(null);
    setBusyAction("cloud_probe");
    try {
      const next = await loadCloud(true);
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCloud(next);
      onCloudChanged?.();
      if (next.status === "unreachable" && next.error) {
        setError(`云端探测失败：${next.error}`);
      }
      const nextCat = await loadCatalog({ commercialOnly });
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCatalog(nextCat);
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : "云端探测失败");
    } finally {
      if (mountedRef.current && actionSeqRef.current === actionSeq) setBusyAction(null);
    }
  };

  const handleUnloadCloud = async () => {
    const dataSeq = ++dataSeqRef.current;
    const actionSeq = ++actionSeqRef.current;
    setError(null);
    setBusyAction("cloud_unload");
    try {
      const res = await unloadCloud();
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      onNotice?.(res.message ?? `已卸载 ${res.unloaded.length} 个云端模型。`);
      const next = await loadCloud(true);
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCloud(next);
      if (!cloudUrlDirtyRef.current && next.base_url) {
        setCloudUrlDraft(next.base_url);
      }
      (onCloudChanged ?? onCloudProbedRef.current)?.();
      if (next.status === "unreachable" && next.error) {
        setError(`云端探测失败：${next.error}`);
      }
      const nextCat = await loadCatalog({ commercialOnly });
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCatalog(nextCat);
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : "释放云端显存失败");
    } finally {
      if (mountedRef.current && actionSeqRef.current === actionSeq) setBusyAction(null);
    }
  };

  const handleRunDoctor = async () => {
    const probedCloud = Boolean(cloud?.configured);
    const dataSeq = probedCloud ? ++dataSeqRef.current : dataSeqRef.current;
    const actionSeq = ++actionSeqRef.current;
    setError(null);
    setBusyAction("doctor");
    try {
      const report = await loadDoctor({
        verifySha256: doctorVerifySha,
        probeCloud: probedCloud,
      });
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setDoctorReport(report);
      onNotice?.(
        `体检完成：${report.gpu_name}（${report.local_tier_code}）· ${report.recipes.filter((r) => r.ready).length}/${report.recipes.length} 配方就绪`,
      );
      if (probedCloud || report.cloud_configured) {
        const syncSeq = probedCloud ? dataSeq : ++dataSeqRef.current;
        if (probedCloud && dataSeqRef.current !== syncSeq) return;
        if (report.cloud_status === "unreachable") {
          const nextBaseUrl = report.cloud_base_url || cloud?.base_url || "";
          setCloud((prev) => ({
            configured: true,
            base_url: report.cloud_base_url || prev?.base_url || "",
            has_token: prev?.has_token ?? false,
            status: "unreachable",
            capabilities: null,
            error: report.cloud_error ?? prev?.error ?? null,
          }));
          if (!cloudUrlDirtyRef.current && nextBaseUrl) {
            setCloudUrlDraft(nextBaseUrl);
          }
          if (report.cloud_error) {
            setError(`云端探测失败：${report.cloud_error}`);
          }
        } else {
          const [cloudRes] = await Promise.allSettled([loadCloud(false)]);
          if (!mountedRef.current || dataSeqRef.current !== syncSeq) return;
          if (cloudRes.status === "fulfilled") {
            setCloud(cloudRes.value);
            if (!cloudUrlDirtyRef.current && cloudRes.value.base_url) {
              setCloudUrlDraft(cloudRes.value.base_url);
            }
            if (cloudRes.value.status === "unreachable" && cloudRes.value.error) {
              setError(`云端探测失败：${cloudRes.value.error}`);
            }
          }
        }
        (onCloudChanged ?? onCloudProbedRef.current)?.();
        const [catRes] = await Promise.allSettled([loadCatalog({ commercialOnly })]);
        if (!mountedRef.current || dataSeqRef.current !== syncSeq) return;
        if (catRes.status === "fulfilled") {
          setCatalog(catRes.value);
        }
      }
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : "执行环境体检失败");
    } finally {
      if (mountedRef.current && actionSeqRef.current === actionSeq) setBusyAction(null);
    }
  };

  const handlePreviewCloudSlot = async (slot: string, modelId?: string) => {
    if (!photoPath) return;
    const actionSeq = ++actionSeqRef.current;
    const targetPhoto = photoPath;
    setError(null);
    setBusyAction(`cloud_preview:${slot}`);
    setCloudPreview(null);
    try {
      const res = await runCloudPreview(slot, targetPhoto, { modelId });
      if (!mountedRef.current || actionSeqRef.current !== actionSeq || prevPhotoPathRef.current !== targetPhoto) return;
      setCloudPreview(res);
      if (!res.applied && res.message) {
        setError(res.message);
      }
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq || prevPhotoPathRef.current !== targetPhoto) return;
      setError(err instanceof Error ? err.message : `云端槽位 ${slot} 预览失败`);
    } finally {
      if (mountedRef.current && actionSeqRef.current === actionSeq) setBusyAction(null);
    }
  };

  const entries = useMemo(() => Object.entries(catalog?.recommended_matrix ?? {}).filter(
    ([slot, model]) => isAnalysisSlot(slot) || (["inpaint", "restore"].includes(slot) && model.runtime === "onnx"),
  ), [catalog]);
  const matrixEntries = useMemo(() => {
    if (licenseFilter === "all") return entries;
    return entries.filter(([, entry]) => entry.license_tier === licenseFilter);
  }, [entries, licenseFilter]);

  const photoName = photoPath ? photoPath.split(/[\\/]/).pop() || photoPath : "";
  const caps = cloud?.capabilities ?? null;
  const cloudSlots = caps?.slots.filter((s) => isAnalysisSlot(s.slot)) ?? [];
  const hasFilteredPersonalCloudSlots = Boolean(
    commercialOnly && cloud?.status === "ready" && cloudSlots.some((s) => !s.commercial_ok),
  );

  return (
    <section
      className="ai-tier-section ai-personal-max-quality"
      aria-labelledby="ai-personal-max-quality-title"
    >
      <div className="ai-section-head">
        <h3 id="ai-personal-max-quality-title" className="ai-section-title">
          <Sparkles size={13} aria-hidden="true" /> 云端直连
        </h3>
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
              ) : cloud?.configured ? (
                <span className="ai-model-tag">已配置 · 待探测算力</span>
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
              当前处于「仅商用安全权重」模式。可在「模型商业授权筛选」切换为「ALL · 扩展协议」。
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
              onChange={(e) => {
                cloudUrlDirtyRef.current = true;
                setCloudUrlDraft(e.currentTarget.value);
              }}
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

          {cloud?.status === "ready" && cloudSlots.length > 0 && (
            <div className="ai-personal-chips" aria-label="云端就绪重型槽位">
              {cloudSlots.map((slotInfo) => (
                <div key={`${slotInfo.slot}-${slotInfo.model_id}`} className="ai-personal-chip">
                  <div className="ai-personal-chip-head">
                    <strong>{SLOT_LABELS[slotInfo.slot] ?? slotInfo.slot}</strong>
                    {photoPath && ["human_parsing", "matte", "depth", "relight"].includes(slotInfo.slot) ? (
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={busyAction !== null}
                        onClick={() => void handlePreviewCloudSlot(slotInfo.slot, slotInfo.model_id)}
                      >
                        {busyAction === `cloud_preview:${slotInfo.slot}` ? "推理中…" : "云端预览"}
                      </button>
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

        {/* 2.5 One-Click Personal RTX 2080 / Environment Doctor */}
        <div className="ai-model-row ai-personal-model" data-testid="personal-doctor-card">
          <div className="ai-personal-model-line">
            <div className="ai-model-title-row">
              <Stethoscope size={14} aria-hidden="true" />
              <strong>本机环境体检</strong>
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
                {busyAction === "doctor" ? "扫描中…" : "开始环境体检"}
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
                全部 ({entries.length})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "commercial_safe" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("commercial_safe")}
              >
                纯商用 ({entries.filter(([, m]) => m.license_tier === "commercial_safe").length})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "conditional_community" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("conditional_community")}
              >
                条件社区 ({entries.filter(([, m]) => m.license_tier === "conditional_community").length})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "personal_non_commercial" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("personal_non_commercial")}
              >
                个人非商 ({entries.filter(([, m]) => m.license_tier === "personal_non_commercial").length})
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

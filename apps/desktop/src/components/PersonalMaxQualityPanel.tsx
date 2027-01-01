import { tr } from "../i18n";
import { modelText } from "../services/modelText";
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
  commercial_safe: { className: "commercial-safe", get prefix() { return tr("personalMaxQualityPanel.commercial"); } },
  conditional_community: { className: "conditional-community", get prefix() { return tr("aiModelCenterDialog.conditional"); } },
  personal_non_commercial: { className: "noncommercial", get prefix() { return tr("personalMaxQualityPanel.personalOnly"); } },
};

const FUSION_MODE_LABELS: Record<string, string> = {
  get illumination_ratio() { return tr("personalMaxQualityPanel.lightingRatioBlendPreservesPores"); },
  get alpha_matte() { return tr("personalMaxQualityPanel.16BitAlphaMatte"); },
  get depth_map() { return tr("personalMaxQualityPanel.precisionDepthMap"); },
  get normal_map() { return tr("personalMaxQualityPanel.3dNormals"); },
  get semantic_mask() { return tr("personalMaxQualityPanel.semanticMask"); },
  get none() { return tr("personalMaxQualityPanel.nativeOutput"); },
};

const SLOT_LABELS: Record<string, string> = {
  get matte() { return tr("aiModelCenterDialog.hairMatting"); },
  get face_parsing() { return tr("personalMaxQualityPanel.19FacialRegions"); },
  get human_parsing() { return tr("personalMaxQualityPanel.28BodyRegions"); },
  get face_detector() { return tr("personalMaxQualityPanel.faceDetection"); },
  get demographics() { return tr("personalMaxQualityPanel.ageAndAttributes"); },
  get scene_parsing() { return tr("personalMaxQualityPanel.sceneSegmentation"); },
  get depth() { return tr("personalMaxQualityPanel.monocularDepth"); },
  get inpaint() { return tr("personalMaxQualityPanel.smartRemoval"); },
  get relight() { return tr("firstRunModelSetupDialog.3dNormalLighting"); },
  get restore() { return tr("personalMaxQualityPanel.upscaleDenoise"); },
  get face_embed() { return tr("personalMaxQualityPanel.identityLock"); },
  get body_pose() { return tr("personalMaxQualityPanel.bodyPose"); },
  get interactive_seg() { return tr("personalMaxQualityPanel.interactiveSegmentation"); },
  get neural_color_match() { return tr("personalMaxQualityPanel.neuralColorMatch"); },
  get culling_iq() { return tr("personalMaxQualityPanel.aestheticCulling"); },
  get vlm_agent() { return tr("personalMaxQualityPanel.multimodalAssistant"); },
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
        onNotice?.(tr("personalMaxQualityPanel.cloudGpuDisconnectedHeavyModelsNow"));
      } else if (next.status === "ready" && next.capabilities) {
        setCloudUrlDraft(next.base_url || cloudUrlDraft.trim());
        onNotice?.(
          tr("personalMaxQualityPanel.cloudGbConnected", { tier_code: next.capabilities.tier_code, gpu_name: next.capabilities.gpu_name, value: Math.round(next.capabilities.vram_total_mb / 1024) }),
        );
      } else if (next.error) {
        setError(tr("personalMaxQualityPanel.addressSavedProbeFailed", { error: next.error }));
      }
      const nextCat = await loadCatalog({ commercialOnly });
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCatalog(nextCat);
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : tr("personalMaxQualityPanel.cloudSettingsSaveFailed"));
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
        setError(tr("personalMaxQualityPanel.cloudProbeFailed", { error: next.error }));
      }
      const nextCat = await loadCatalog({ commercialOnly });
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCatalog(nextCat);
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : tr("personalMaxQualityPanel.cloudProbeFailed2"));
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
      onNotice?.(res.message ?? tr("personalMaxQualityPanel.unloadedCloudModels", { count: res.unloaded.length }));
      const next = await loadCloud(true);
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCloud(next);
      if (!cloudUrlDirtyRef.current && next.base_url) {
        setCloudUrlDraft(next.base_url);
      }
      (onCloudChanged ?? onCloudProbedRef.current)?.();
      if (next.status === "unreachable" && next.error) {
        setError(tr("personalMaxQualityPanel.cloudProbeFailed", { error: next.error }));
      }
      const nextCat = await loadCatalog({ commercialOnly });
      if (!mountedRef.current || dataSeqRef.current !== dataSeq) return;
      setCatalog(nextCat);
    } catch (err) {
      if (!mountedRef.current || actionSeqRef.current !== actionSeq) return;
      setError(err instanceof Error ? err.message : tr("personalMaxQualityPanel.couldNotFreeCloudVram"));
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
        tr("personalMaxQualityPanel.checkedRecipesReady", { gpu_name: report.gpu_name, local_tier_code: report.local_tier_code, count: report.recipes.filter((r) => r.ready).length, count4: report.recipes.length }),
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
            setError(tr("personalMaxQualityPanel.cloudProbeFailed", { error: report.cloud_error }));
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
              setError(tr("personalMaxQualityPanel.cloudProbeFailed", { error: cloudRes.value.error }));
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
      setError(err instanceof Error ? err.message : tr("personalMaxQualityPanel.environmentCheckFailed"));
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
      setError(err instanceof Error ? err.message : tr("personalMaxQualityPanel.cloudSlotPreviewFailed", { slot }));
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
          <Sparkles size={13} aria-hidden="true" /> {tr("personalMaxQualityPanel.directCloud")}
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
              <strong>{tr("personalMaxQualityPanel.googleAiUltraDirectGpu")}</strong>
              {cloud?.status === "ready" && caps ? (
                <>
                  <span className="ai-verified-ok">
                    {caps.tier_code} · {caps.gpu_name} · {Math.round(caps.vram_total_mb / 1024)}GB
                    {caps.resident_mode ? " " + tr("personalMaxQualityPanel.warm") : ""}
                  </span>
                  {caps.vram_free_mb > 0 && (
                    <span className="ai-model-tag resident">
                      {tr("personalMaxQualityPanel.freeVram")} {(caps.vram_free_mb / 1024).toFixed(1)} GB
                    </span>
                  )}
                </>
              ) : cloud?.status === "unreachable" ? (
                <span className="ai-dl-error">{tr("personalMaxQualityPanel.cloudUnreachable")}</span>
              ) : cloud?.configured ? (
                <span className="ai-model-tag">{tr("personalMaxQualityPanel.configuredProbePending")}</span>
              ) : (
                <span className="ai-model-tag">{tr("personalMaxQualityPanel.disconnectedLocalGpuOnly")}</span>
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
                  <RefreshCw size={12} aria-hidden="true" /> {tr("personalMaxQualityPanel.probeAgain")}
                </button>
                {cloud.status === "ready" && (
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={busyAction !== null}
                    onClick={() => void handleUnloadCloud()}
                  >
                    <Trash2 size={12} aria-hidden="true" />{" "}
                    {busyAction === "cloud_unload" ? tr("personalMaxQualityPanel.unloading") : tr("personalMaxQualityPanel.freeCloudVram")}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={busyAction !== null}
                  onClick={() => void handleSaveCloud(true)}
                >
                  {tr("personalMaxQualityPanel.disconnectCloud")}
                </button>
              </div>
            )}
          </div>

          <p className="ai-model-desc">
            {tr("personalMaxQualityPanel.onGoogleColabL424gA100")}
            <code>cloud_worker/colab_launcher.ipynb</code>{tr("personalMaxQualityPanel.thenPasteTheTunnelUrlTo")}
          </p>

          {hasFilteredPersonalCloudSlots && (
            <p className="ai-personal-message" role="note">
              {tr("personalMaxQualityPanel.commercialOnlyModeIsActiveChoose")}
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
              aria-label={tr("personalMaxQualityPanel.cloudWorkerUrl")}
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
              aria-label={tr("personalMaxQualityPanel.cloudToken")}
              placeholder={cloud?.has_token ? tr("personalMaxQualityPanel.tokenSavedBlankToKeep") : tr("personalMaxQualityPanel.bearerTokenOptional")}
              value={cloudTokenDraft}
              disabled={busyAction !== null}
              onChange={(e) => setCloudTokenDraft(e.currentTarget.value)}
            />
            <button
              type="submit"
              className="btn btn-accent btn-xs"
              disabled={!cloudUrlDraft.trim() || busyAction !== null}
            >
              {busyAction === "cloud_connect" ? tr("personalMaxQualityPanel.testingConnection") : tr("personalMaxQualityPanel.connectAndDetectGpu")}
            </button>
          </form>

          {cloud?.status === "ready" && cloudSlots.length > 0 && (
            <div className="ai-personal-chips" aria-label={tr("personalMaxQualityPanel.cloudSlotsReady")}>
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
                        {busyAction === `cloud_preview:${slotInfo.slot}` ? tr("personalMaxQualityPanel.runningInference") : tr("personalMaxQualityPanel.cloudPreview")}
                      </button>
                    ) : null}
                  </div>
                  <div className="ai-model-title-row">
                    <span title={modelText(slotInfo.model_id, "personal_models")?.licenseNotice}>{modelText(slotInfo.model_id, "personal_models")?.name ?? slotInfo.name}</span>
                    <span className="ai-model-tag">{slotInfo.precision.toUpperCase()}</span>
                    {slotInfo.loaded_in_vram && (
                      <span className="ai-model-tag resident">{tr("personalMaxQualityPanel.gpuResident")}</span>
                    )}
                    {commercialOnly && !slotInfo.commercial_ok && (
                      <span className="ai-model-tag conditional-community">{tr("personalMaxQualityPanel.standardProcessingRestrictedByCommercialPolicy")}</span>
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
                  {tr("personalMaxQualityPanel.cloudPreviewReady")} {cloudPreview.model_id} · {Math.round(cloudPreview.elapsed_ms)} ms
                </span>
                <span className="ai-model-tag recommended">
                  {FUSION_MODE_LABELS[cloudPreview.fusion_mode] ?? cloudPreview.fusion_mode}
                </span>
              </div>
              <div className="ai-personal-comparison">
                <figure>
                  <img src={cloudPreview.baseline} alt={tr("centerViewport.original2")} />
                  <figcaption>{tr("centerViewport.original2")}</figcaption>
                </figure>
                <figure>
                  <img src={cloudPreview.evaluated} alt={tr("personalMaxQualityPanel.cloudGpuBlendPreview")} />
                  <figcaption>{tr("personalMaxQualityPanel.cloud")} {cloudPreview.model_id}</figcaption>
                </figure>
              </div>
              <a
                className="btn btn-glass btn-xs ai-personal-download"
                href={cloudPreview.evaluated}
                download={`${(photoName || "preview").replace(/\.[^.]+$/, "")}-${cloudPreview.slot}.png`}
              >
                <Download size={13} aria-hidden="true" /> {tr("personalMaxQualityPanel.saveCloudPngPreview")}
              </a>
            </>
          )}
        </div>

        {/* 2.5 One-Click Personal RTX 2080 / Environment Doctor */}
        <div className="ai-model-row ai-personal-model" data-testid="personal-doctor-card">
          <div className="ai-personal-model-line">
            <div className="ai-model-title-row">
              <Stethoscope size={14} aria-hidden="true" />
              <strong>{tr("personalMaxQualityPanel.localDiagnostics")}</strong>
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
                <span>{tr("personalMaxQualityPanel.fullSha256Check")}</span>
              </label>
              <button
                type="button"
                className="btn btn-glass btn-xs"
                disabled={busyAction !== null}
                onClick={() => void handleRunDoctor()}
              >
                <Stethoscope size={12} aria-hidden="true" />{" "}
                {busyAction === "doctor" ? tr("personalMaxQualityPanel.scanning") : tr("personalMaxQualityPanel.runDiagnostics")}
              </button>
            </div>
          </div>

          {doctorReport && (
            <div className="ai-doctor-report" role="region" aria-label={tr("personalMaxQualityPanel.localReport")}>
              <div className="ai-model-title-row">
                <span
                  className={`ai-model-tag ${doctorReport.turing_guard_active ? "conditional-community" : "resident"}`}
                >
                  {doctorReport.turing_guard_active
                    ? tr("personalMaxQualityPanel.turingSm75SafeguardsActive")
                    : tr("personalMaxQualityPanel.standardCudaGpu")}
                </span>
                <span className={doctorReport.sdcpp_runtime_ready ? "ai-verified-ok" : "ai-model-tag"}>
                  {doctorReport.sdcpp_runtime_ready ? tr("personalMaxQualityPanel.sdCliReady") : tr("personalMaxQualityPanel.sdCliNotConfigured")}
                </span>
                <span className={doctorReport.arcface.ready ? "ai-verified-ok" : "ai-model-tag"}>
                  {doctorReport.arcface.ready
                    ? tr("personalMaxQualityPanel.arcfaceIdentityCheckReady")
                    : tr("personalMaxQualityPanel.arcfaceMissingGlintr100Onnx")}
                </span>
                {doctorReport.runtime_manifest_present && (
                  <span
                    className={
                      doctorReport.runtime_manifest_ok === false ? "ai-dl-error" : "ai-verified-ok"
                    }
                  >
                    {doctorReport.runtime_manifest_ok === false
                      ? tr("personalMaxQualityPanel.runtimeHashMismatch")
                      : tr("personalMaxQualityPanel.runtimeHashesVerified")}
                  </span>
                )}
              </div>

              {doctorReport.runtime_error && (
                <p className="ai-personal-message ai-dl-error">{doctorReport.runtime_error}</p>
              )}

              {doctorReport.recipes.length > 0 && (
                <div className="ai-personal-chips" aria-label={tr("personalMaxQualityPanel.recipeWeights")}>
                  {doctorReport.recipes.map((rc) => {
                    const missingWeights = rc.weights.filter((w) => !w.optional && !w.exists);
                    return (
                      <div key={rc.recipe_id} className="ai-personal-chip">
                        <div className="ai-personal-chip-head">
                          <strong title={modelText(rc.model_id, "personal_models")?.licenseNotice}>{modelText(rc.model_id, "personal_models")?.name ?? rc.name}</strong>
                          <span className={rc.ready ? "ai-verified-ok" : "ai-model-tag"}>
                            {rc.ready ? tr("personalMaxQualityPanel.ready") : tr("personalMaxQualityPanel.requiredWeightsMissing", { missing_count: rc.missing_count })}
                          </span>
                        </div>
                        {missingWeights.length > 0 && (
                          <span className="ai-model-desc">
                            {tr("personalMaxQualityPanel.missing")} {missingWeights.map((w) => w.relative_path).join("、")}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {doctorReport.recommendations.length > 0 && (
                <ul className="ai-doctor-recs" aria-label={tr("personalMaxQualityPanel.recommendations")}>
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
                <strong>{tr("personalMaxQualityPanel.recommendedModelsBySlot")}</strong>
                <span className="ai-model-tag">
                  {tr("personalMaxQualityPanel.local")} {catalog.local_tier_code}
                  {catalog.cloud_tier ? " " + tr("personalMaxQualityPanel.cloud2", { cloud_tier: catalog.cloud_tier }) : ""}
                </span>
                {catalog.turing_guard_active && (
                  <span className="ai-model-tag conditional-community">
                    {tr("personalMaxQualityPanel.rtx2080TuringCompatibilityFilterOn")}
                  </span>
                )}
              </div>
            </div>

            <div className="ai-personal-filter-row" role="group" aria-label={tr("personalMaxQualityPanel.personalModelLicenses")}>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "all" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("all")}
              >
                {tr("aiModelCenterDialog.all2")}{entries.length})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "commercial_safe" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("commercial_safe")}
              >
                {tr("personalMaxQualityPanel.commercial2")}{entries.filter(([, m]) => m.license_tier === "commercial_safe").length})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "conditional_community" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("conditional_community")}
              >
                {tr("personalMaxQualityPanel.conditional")}{entries.filter(([, m]) => m.license_tier === "conditional_community").length})
              </button>
              <button
                type="button"
                className={`btn btn-xs ${licenseFilter === "personal_non_commercial" ? "btn-accent" : "btn-glass"}`}
                onClick={() => setLicenseFilter("personal_non_commercial")}
              >
                {tr("personalMaxQualityPanel.personal")}{entries.filter(([, m]) => m.license_tier === "personal_non_commercial").length})
              </button>
            </div>

            <div className="ai-personal-chips" aria-label={tr("personalMaxQualityPanel.bestModelsBySlot")}>
              {matrixEntries.map(([slot, entry]) => (
                <div key={slot} className="ai-personal-chip">
                  <div className="ai-personal-chip-head">
                    <strong>{SLOT_LABELS[slot] ?? slot}</strong>
                    <span
                      className={`ai-model-tag ${entry.execution_target === "cloud" ? "recommended" : "resident"}`}
                    >
                      {entry.execution_target === "cloud" ? tr("personalMaxQualityPanel.directCloud") : tr("personalMaxQualityPanel.runLocally")}
                    </span>
                  </div>
                  <div className="ai-model-title-row">
                    <span title={modelText(entry.model_id, "personal_models")?.licenseNotice}>{modelText(entry.model_id, "personal_models")?.name ?? entry.name}</span>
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

import { PIXCAKE_PORTRAIT_TEMPLATE, PIXCAKE_SCENE_TEMPLATE } from "../i18n/protocol";
import { tr, locale } from "../i18n";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  AlertTriangle,
  ArrowRightLeft,
  Check,
  Download,
  Eye,
  FileSliders,
  ImagePlus,
  Palette,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import {
  createPresetV2,
  decomposeLutAsset,
  downloadHaldClutBlob,
  extractHaldClutPreset,
  fetchCommercialParamMap,
  inferPresetsFromImagePair,
  listLutAssets,
  parseCommercialPanel,
} from "../services/client";
import { PRESET_SCOPE_META } from "../services/presetStack";
import type {
  CommercialParamMap,
  CommercialSoftwareProfile,
  HaldExtractResponse,
  LutAsset,
  LutDecomposeResponse,
  PairInferMode,
  PairInferResponse,
  PanelParseResponse,
  PresetV2,
  PresetV2CreatePayload,
} from "../types/api";

type MigrationTab = "hald" | "pair" | "panel";

const scopeById = new Map(PRESET_SCOPE_META.map((item) => [item.scope, item]));



function notifyLutLibraryChanged(): void {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new Event("portrait-craft:luts-changed"));
  }
}

function buildPreviewPresetFromDraft(draft: PresetV2CreatePayload, idPrefix: string): PresetV2 {
  const now = new Date().toISOString();
  return {
    schema: "portrait-craft.preset",
    version: 2,
    id: `${idPrefix}_${Date.now()}`,
    kind: draft.kind,
    name: draft.name,
    category: draft.category || tr("presetMigrationDialog.migrationPreview"),
    tags: draft.tags || [],
    description: draft.description || "",
    builtin: false,
    favorite: false,
    swatch: draft.swatch ?? null,
    author: draft.author || { name: "Local Migration", license: "CC0-1.0" },
    origin: draft.origin || { source: "image_pair_infer" },
    scopes: draft.scopes,
    default_strength: draft.default_strength ?? 1.0,
    child_safe: Boolean(draft.child_safe),
    look: draft.look ?? null,
    role_profiles: draft.role_profiles ?? null,
    payload: draft.payload,
    combo_refs: draft.combo_refs ?? null,
    thumbnail: draft.thumbnail ?? null,
    created_at: now,
    updated_at: now,
  };
}

function readNumericMetric(
  source: Record<string, unknown> | null | undefined,
  ...keys: string[]
): number | undefined {
  if (!source) return undefined;
  for (const key of keys) {
    const val = source[key];
    if (typeof val === "number" && Number.isFinite(val)) {
      return val;
    }
  }
  return undefined;
}

export function extractPairMetricItems(
  metrics: PairInferResponse["metrics"] | null | undefined,
): Array<{ label: string; value: string }> {
  if (!metrics || typeof metrics !== "object") return [];
  const portrait =
    metrics.portrait && typeof metrics.portrait === "object"
      ? (metrics.portrait as Record<string, unknown>)
      : null;
  const scene =
    metrics.scene && typeof metrics.scene === "object"
      ? (metrics.scene as Record<string, unknown>)
      : null;
  const flat = metrics as Record<string, unknown>;
  const rows: Array<{ label: string; value: string }> = [];

  const fineRatio = readNumericMetric(portrait, "fine_texture_ratio") ?? readNumericMetric(flat, "fine_texture_ratio");
  const hfAttenuation =
    fineRatio !== undefined
      ? Math.max(0, 1 - fineRatio)
      : readNumericMetric(portrait, "skin_hf_attenuation") ?? readNumericMetric(flat, "skin_hf_attenuation");
  if (hfAttenuation !== undefined) {
    rows.push({ label: tr("presetMigrationDialog.skinSmoothingRatio"), value: `${Math.round(hfAttenuation * 100)}%` });
  }

  const skinDeltaL =
    readNumericMetric(portrait, "skin_delta_l_rel", "skin_delta_l") ??
    readNumericMetric(flat, "skin_delta_l_rel", "skin_delta_l");
  if (skinDeltaL !== undefined) {
    rows.push({ label: tr("presetMigrationDialog.skinLightnessL"), value: `${skinDeltaL >= 0 ? "+" : ""}${skinDeltaL}` });
  }

  const skinDeltaIta =
    readNumericMetric(portrait, "delta_ita_deg", "skin_delta_ita_deg") ??
    readNumericMetric(flat, "delta_ita_deg", "skin_delta_ita_deg");
  if (skinDeltaIta !== undefined) {
    rows.push({ label: tr("presetMigrationDialog.skinToneIta"), value: `${skinDeltaIta >= 0 ? "+" : ""}${skinDeltaIta}°` });
  }

  const jawShrink =
    readNumericMetric(portrait, "jaw_shrink_ratio") ?? readNumericMetric(flat, "jaw_shrink_ratio");
  if (jawShrink !== undefined) {
    rows.push({ label: tr("presetMigrationDialog.jawWidthChange"), value: `${(jawShrink * 100).toFixed(1)}%` });
  }

  const eyeDelta =
    readNumericMetric(portrait, "eye_open_delta", "eye_height_gain") ??
    readNumericMetric(flat, "eye_open_delta", "eye_height_gain");
  if (eyeDelta !== undefined) {
    rows.push({ label: tr("presetMigrationDialog.eyeOpeningChange"), value: `${(eyeDelta * 100).toFixed(1)}%` });
  }

  const sceneDeltaL =
    readNumericMetric(scene, "global_delta_l", "scene_delta_l") ??
    readNumericMetric(flat, "global_delta_l", "scene_delta_l");
  if (sceneDeltaL !== undefined) {
    rows.push({ label: tr("presetMigrationDialog.imageLightnessL"), value: `${sceneDeltaL >= 0 ? "+" : ""}${sceneDeltaL}` });
  }

  const sceneDeltaB =
    readNumericMetric(scene, "global_delta_b", "scene_delta_b") ??
    readNumericMetric(flat, "global_delta_b", "scene_delta_b");
  if (sceneDeltaB !== undefined) {
    rows.push({ label: tr("presetMigrationDialog.temperatureShiftB"), value: `${sceneDeltaB >= 0 ? "+" : ""}${sceneDeltaB}` });
  }

  return rows;
}

export function formatPanelUnmatchedItems(
  items: PanelParseResponse["unmatched_items"] | null | undefined,
): string {
  if (!items?.length) return "";
  return items
    .map((u) => {
      const label = u.source_label ?? u.label ?? tr("presetMigrationDialog.unknownSetting");
      const val = u.source_value ?? u.value;
      return val !== undefined ? `${label}=${val}` : label;
    })
    .join("、");
}

interface PresetMigrationDialogProps {
  open: boolean;
  onClose: () => void;
  onPresetsImported: (created: PresetV2[], applyImmediately: boolean) => void;
  onTrialPreset?: (trialId: string, preset: PresetV2) => void;
  onCancelTrial?: () => void;
}

export function PresetMigrationDialog({
  open,
  onClose,
  onPresetsImported,
  onTrialPreset,
  onCancelTrial,
}: PresetMigrationDialogProps) {
  const titleId = useId();
  const [activeTab, setActiveTab] = useState<MigrationTab>("hald");

  // --- Tab 1: Hald CLUT & Existing LUT White-box Decompose ---
  const [haldLevel, setHaldLevel] = useState<6 | 8>(6);
  const [haldDownloading, setHaldDownloading] = useState(false);
  const [haldFile, setHaldFile] = useState<File | null>(null);
  const [haldName, setHaldName] = useState(tr("presetMigrationDialog.pixcakeChartMatch"));
  const [decomposeWhitebox, setDecomposeWhitebox] = useState(true);
  const [keepResidualLut, setKeepResidualLut] = useState(true);
  const [haldBusy, setHaldBusy] = useState(false);
  const [haldResult, setHaldResult] = useState<HaldExtractResponse | null>(null);
  const [haldError, setHaldError] = useState("");
  const haldInputRef = useRef<HTMLInputElement>(null);

  const [lutAssets, setLutAssets] = useState<LutAsset[]>([]);
  const [selectedLutId, setSelectedLutId] = useState("");
  const [lutDecomposeName, setLutDecomposeName] = useState("");
  const [lutDecomposeBusy, setLutDecomposeBusy] = useState(false);
  const [lutDecomposeResult, setLutDecomposeResult] = useState<LutDecomposeResponse | null>(null);

  // --- Tab 2: Before/After Pair Inference ---
  const [beforeFile, setBeforeFile] = useState<File | null>(null);
  const [afterFile, setAfterFile] = useState<File | null>(null);
  const [pairMode, setPairMode] = useState<PairInferMode>("both");
  const [pairChildSafe, setPairChildSafe] = useState(false);
  const [pairNamePrefix, setPairNamePrefix] = useState(tr("presetMigrationDialog.pixcakeMatching"));
  const [pairBusy, setPairBusy] = useState(false);
  const [pairSaving, setPairSaving] = useState(false);
  const [pairResult, setPairResult] = useState<PairInferResponse | null>(null);
  const [pairError, setPairError] = useState("");
  const beforeInputRef = useRef<HTMLInputElement>(null);
  const afterInputRef = useRef<HTMLInputElement>(null);

  // --- Tab 3: Commercial Panel Screenshot / Recipe Text Mapping ---
  const [panelSoftware, setPanelSoftware] = useState<CommercialSoftwareProfile>("pixcake");
  const [panelPresetName, setPanelPresetName] = useState(tr("presetMigrationDialog.pixcakeMigration"));
  const [panelChildSafe, setPanelChildSafe] = useState(false);
  const [panelScreenshot, setPanelScreenshot] = useState<File | null>(null);
  const [panelRecipeText, setPanelRecipeText] = useState("");
  const [panelBusy, setPanelBusy] = useState(false);
  const [panelSaving, setPanelSaving] = useState(false);
  const [panelResult, setPanelResult] = useState<PanelParseResponse | null>(null);
  const [panelError, setPanelError] = useState("");
  const [paramMap, setParamMap] = useState<CommercialParamMap | null>(null);
  const panelInputRef = useRef<HTMLInputElement>(null);

  const [toast, setToast] = useState("");
  const [peekingTrial, setPeekingTrial] = useState<{ name: string } | null>(null);
  const [beforePreviewUrl, setBeforePreviewUrl] = useState("");
  const [afterPreviewUrl, setAfterPreviewUrl] = useState("");
  const backdropPointerDownRef = useRef(false);
  const openRef = useRef(open);
  openRef.current = open;
  const peekingTrialRef = useRef(peekingTrial);
  peekingTrialRef.current = peekingTrial;
  const pairSeqRef = useRef(0);
  const panelSeqRef = useRef(0);
  const isSaving = haldBusy || lutDecomposeBusy || pairSaving || panelSaving;
  const isSavingRef = useRef(isSaving);
  isSavingRef.current = isSaving;
  const callbacksRef = useRef({ onClose, onCancelTrial });
  callbacksRef.current = { onClose, onCancelTrial };

  const handleClose = () => {
    if (isSavingRef.current) return;
    setPeekingTrial(null);
    callbacksRef.current.onCancelTrial?.();
    callbacksRef.current.onClose();
  };

  useEffect(() => {
    if (!open) {
      pairSeqRef.current += 1;
      panelSeqRef.current += 1;
      setPairBusy(false);
      setPanelBusy(false);
      setPeekingTrial(null);
      return;
    }
    let alive = true;
    listLutAssets()
      .then((assets) => {
        if (!alive) return;
        setLutAssets(assets);
        setSelectedLutId((prev) =>
          prev && assets.some((a) => a.id === prev) ? prev : assets[0]?.id || "",
        );
      })
      .catch(() => {});
    fetchCommercialParamMap()
      .then((map) => {
        if (alive) setParamMap(map);
      })
      .catch(() => {});
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        if (peekingTrialRef.current) {
          setPeekingTrial(null);
          return;
        }
        if (isSavingRef.current) return;
        callbacksRef.current.onCancelTrial?.();
        callbacksRef.current.onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      alive = false;
      pairSeqRef.current += 1;
      panelSeqRef.current += 1;
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open]);

  useEffect(() => {
    if (!beforeFile) {
      setBeforePreviewUrl("");
      return;
    }
    const url = URL.createObjectURL(beforeFile);
    setBeforePreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [beforeFile]);

  useEffect(() => {
    if (!afterFile) {
      setAfterPreviewUrl("");
      return;
    }
    const url = URL.createObjectURL(afterFile);
    setAfterPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [afterFile]);

  const pairMetricItems = useMemo(
    () => extractPairMetricItems(pairResult?.metrics),
    [pairResult],
  );

  const { resolvedPortraitDraft, resolvedSceneDraft } = useMemo(() => {
    if (!pairResult) {
      return { resolvedPortraitDraft: null, resolvedSceneDraft: null };
    }
    const cleaned = pairNamePrefix.trim() || tr("presetMigrationDialog.pixcakeMatching");
    const bothPresent = Boolean(pairResult.portrait_draft && pairResult.scene_draft);
    const applyName = (
      draft: PresetV2CreatePayload | null,
      role: "portrait" | "scene",
    ): PresetV2CreatePayload | null => {
      if (!draft) return null;
      const nextName = bothPresent
        ? `${cleaned.slice(0, 48)} · ${role === "portrait" ? tr("communityPlazaView.portrait") : tr("presetMigrationDialog.color")}`
        : cleaned.slice(0, 60);
      return draft.name === nextName ? draft : { ...draft, name: nextName };
    };
    return {
      resolvedPortraitDraft: applyName(pairResult.portrait_draft, "portrait"),
      resolvedSceneDraft: applyName(pairResult.scene_draft, "scene"),
    };
  }, [locale(), pairResult, pairNamePrefix]);

  if (!open) return null;

  async function handleDownloadHaldCard() {
    setHaldDownloading(true);
    setHaldError("");
    setToast("");
    try {
      const blob = await downloadHaldClutBlob(haldLevel, true);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `portrait-craft-hald-clut-L${haldLevel}.png`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setToast(
        tr("presetMigrationDialog.downloadedHaldClutLPngApply", { haldLevel }),
      );
    } catch (problem) {
      setHaldError(problem instanceof Error ? problem.message : tr("presetMigrationDialog.chartDownloadFailed"));
    } finally {
      setHaldDownloading(false);
    }
  }

  async function handleExtractHald() {
    if (!haldFile || isSavingRef.current) return;
    isSavingRef.current = true;
    setHaldBusy(true);
    setHaldError("");
    setToast("");
    try {
      const res = await extractHaldClutPreset({
        file: haldFile,
        name: haldName.trim() || tr("presetMigrationDialog.chartMatch"),
        targetSize: 33,
        decomposeWhitebox,
        keepResidualLut,
        save: true,
      });
      setHaldResult(res);
      if (res.lut_asset_id) {
        notifyLutLibraryChanged();
        listLutAssets()
          .then((assets) => {
            if (!openRef.current) return;
            setLutAssets(assets);
            setSelectedLutId((prev) =>
              prev && assets.some((a) => a.id === prev)
                ? prev
                : res.lut_asset_id || assets[0]?.id || "",
            );
          })
          .catch(() => {});
      }
      if (res.preset) {
        onPresetsImported([res.preset], openRef.current);
        setToast(tr("presetMigrationDialog.savedAndAppliedSceneAdjustThe", { name: res.preset.name }));
      }
    } catch (problem) {
      setHaldError(problem instanceof Error ? problem.message : tr("presetMigrationDialog.chartExtractionFailedCheckForCropping"));
    } finally {
      isSavingRef.current = false;
      setHaldBusy(false);
    }
  }

  async function handleDecomposeExistingLut() {
    if (!selectedLutId || isSavingRef.current) return;
    isSavingRef.current = true;
    setLutDecomposeBusy(true);
    setHaldError("");
    setToast("");
    try {
      const res = await decomposeLutAsset({
        assetId: selectedLutId,
        name: lutDecomposeName.trim() || undefined,
        keepResidualLut,
        save: true,
      });
      setLutDecomposeResult(res);
      if (res.residual_lut_asset_id) {
        notifyLutLibraryChanged();
        listLutAssets()
          .then((assets) => {
            if (!openRef.current) return;
            setLutAssets(assets);
            setSelectedLutId((prev) =>
              prev && assets.some((a) => a.id === prev) ? prev : assets[0]?.id || "",
            );
          })
          .catch(() => {});
      }
      if (res.preset) {
        onPresetsImported([res.preset], openRef.current);
        setToast(tr("presetMigrationDialog.convertedLutToEditableSceneAdjust", { name: res.preset.name }));
      }
    } catch (problem) {
      setHaldError(problem instanceof Error ? problem.message : tr("presetMigrationDialog.lutConversionFailed"));
    } finally {
      isSavingRef.current = false;
      setLutDecomposeBusy(false);
    }
  }

  async function handleRunPairInfer() {
    if (!beforeFile || !afterFile || pairBusy || isSavingRef.current) return;
    const seq = ++pairSeqRef.current;
    setPairBusy(true);
    setPairError("");
    setToast("");
    try {
      const res = await inferPresetsFromImagePair({
        before: beforeFile,
        after: afterFile,
        mode: pairMode,
        childSafe: pairChildSafe,
        namePrefix: pairNamePrefix.trim() || tr("presetMigrationDialog.pixcakeMatching"),
        save: false,
      });
      if (pairSeqRef.current !== seq || !openRef.current) return;
      setPairResult(res);
      setToast(tr("presetMigrationDialog.pairAnalyzedCheckTheMeasurementsBefore"));
    } catch (problem) {
      if (pairSeqRef.current !== seq || !openRef.current) return;
      setPairError(problem instanceof Error ? problem.message : tr("presetMigrationDialog.analysisFailedProvideTwoValidImages"));
    } finally {
      if (pairSeqRef.current === seq) setPairBusy(false);
    }
  }

  function handleTrialPairDraft(draft: PresetV2CreatePayload, key: string) {
    if (!onTrialPreset || isSavingRef.current || pairBusy || panelBusy) return;
    const previewPreset = buildPreviewPresetFromDraft(draft, `migration_${key}`);
    onTrialPreset(previewPreset.id, previewPreset);
    setPeekingTrial({ name: draft.name });
    setToast(tr("presetMigrationDialog.tryingOnCanvasExitToRestore", { name: draft.name }));
  }

  async function handleSavePairDrafts(applyImmediately: boolean) {
    if (!pairResult || pairBusy || isSavingRef.current) return;
    const drafts = [resolvedPortraitDraft, resolvedSceneDraft].filter(
      (item): item is PresetV2CreatePayload => Boolean(item),
    );
    if (!drafts.length) return;
    isSavingRef.current = true;
    setPairSaving(true);
    setPairError("");
    const created: PresetV2[] = [];
    try {
      for (const draft of drafts) {
        const saved = await createPresetV2(draft);
        created.push(saved);
      }
      setPeekingTrial(null);
      onCancelTrial?.();
      onPresetsImported(created, applyImmediately && openRef.current);
      setToast(
        tr("presetMigrationDialog.savedEditablePresets", { count: created.length, value: created.map((p) => p.name).join(" + "), value3: applyImmediately ? tr("presetMigrationDialog.andApplied") : "" }),
      );
    } catch (problem) {
      if (created.length > 0) {
        onPresetsImported(created, false);
      }
      setPairError(
        problem instanceof Error
          ? (created.length > 0
              ? tr("presetMigrationDialog.savedButTheNextPresetFailed", { value: created.map((p) => p.name).join("、"), message: problem.message })
              : problem.message)
          : tr("presetMigrationDialog.couldNotSaveInferredPreset"),
      );
    } finally {
      isSavingRef.current = false;
      setPairSaving(false);
    }
  }

  async function handleParsePanel() {
    if ((!panelScreenshot && !panelRecipeText.trim()) || panelBusy || isSavingRef.current) return;
    const seq = ++panelSeqRef.current;
    setPanelBusy(true);
    setPanelError("");
    setToast("");
    try {
      const res = await parseCommercialPanel({
        screenshot: panelScreenshot,
        recipeText: panelRecipeText,
        software: panelSoftware,
        childSafe: panelChildSafe,
        presetName: panelPresetName.trim() || tr("presetMigrationDialog.migrateEditorSettings"),
        save: false,
      });
      if (panelSeqRef.current !== seq || !openRef.current) return;
      setPanelResult(res);
      if (res.mapped_rows.length) {
        setToast(tr("presetMigrationDialog.matchedSliderSettingsReviewTheTable", { count: res.mapped_rows.length }));
      }
    } catch (problem) {
      if (panelSeqRef.current !== seq || !openRef.current) return;
      setPanelError(problem instanceof Error ? problem.message : tr("presetMigrationDialog.couldNotParseSettings"));
    } finally {
      if (panelSeqRef.current === seq) setPanelBusy(false);
    }
  }

  async function handleSavePanelDraft(applyImmediately: boolean) {
    if (!panelResult?.draft_preset || panelBusy || isSavingRef.current) return;
    isSavingRef.current = true;
    setPanelSaving(true);
    setPanelError("");
    try {
      const created = await createPresetV2(panelResult.draft_preset);
      setPeekingTrial(null);
      onCancelTrial?.();
      onPresetsImported([created], applyImmediately && openRef.current);
      setToast(tr("presetMigrationDialog.savedAllSlidersRemainEditable", { name: created.name, value: applyImmediately ? tr("presetMigrationDialog.andApplied2") : "" }));
    } catch (problem) {
      setPanelError(problem instanceof Error ? problem.message : tr("presetMigrationDialog.couldNotSaveMappedPreset"));
    } finally {
      isSavingRef.current = false;
      setPanelSaving(false);
    }
  }

  if (peekingTrial) {
    const peekNode = (
      <div className="preset-migration-peek-bar" role="region" aria-label={tr("presetMigrationDialog.trialControls")}>
        <span className="preset-migration-peek-label">
          <Eye size={14} aria-hidden="true" />
          <span>{tr("presetMigrationDialog.trying")} {peekingTrial.name}</span>
        </span>
        <div className="preset-migration-peek-actions">
          <button
            type="button"
            className="btn btn-primary btn-xs"
            onClick={() => setPeekingTrial(null)}
          >
            {tr("presetMigrationDialog.backToMigration")}
          </button>
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={() => {
              callbacksRef.current.onCancelTrial?.();
              setPeekingTrial(null);
            }}
          >
            {tr("communityPlazaView.endTrial")}
          </button>
        </div>
      </div>
    );
    return typeof document !== "undefined" ? createPortal(peekNode, document.body) : peekNode;
  }

  const modalNode = (
    <div
      className="modal-backdrop preset-migration-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onPointerDown={(event) => {
        backdropPointerDownRef.current = event.target === event.currentTarget;
      }}
      onPointerUp={(event) => {
        if (backdropPointerDownRef.current && event.target === event.currentTarget) {
          handleClose();
        }
        backdropPointerDownRef.current = false;
      }}
      onPointerCancel={() => {
        backdropPointerDownRef.current = false;
      }}
    >
      <div className="modal-card preset-migration-dialog">
        <header className="preset-migration-head">
          <div className="preset-migration-title-wrap">
            <Wand2 size={16} aria-hidden="true" />
            <div>
              <h3 id={titleId}>{tr("presetMigrationDialog.migratePixcakeOrOtherEditorPresets")}</h3>
              <p className="preset-migration-sub">
                {tr("presetMigrationDialog.offlineConversionWithoutReverseEngineeringResults")}
              </p>
            </div>
          </div>
          <button
            type="button"
            className="preset-slot-icon-btn"
            aria-label={tr("presetMigrationDialog.closeMigration")}
            disabled={isSaving}
            onClick={handleClose}
          >
            <X size={15} />
          </button>
        </header>

        <div className="preset-migration-tabs" role="tablist" aria-label={tr("presetMigrationDialog.migrationMethod")}>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "hald"}
            className={`preset-migration-tab ${activeTab === "hald" ? "active" : ""}`}
            onClick={() => setActiveTab("hald")}
          >
            <Palette size={13} aria-hidden="true" />
            <span>{tr("presetMigrationDialog.matchChartColors")}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "pair"}
            className={`preset-migration-tab ${activeTab === "pair" ? "active" : ""}`}
            onClick={() => setActiveTab("pair")}
          >
            <ArrowRightLeft size={13} aria-hidden="true" />
            <span>{tr("presetMigrationDialog.matchTwoPhotos")}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "panel"}
            className={`preset-migration-tab ${activeTab === "panel" ? "active" : ""}`}
            onClick={() => setActiveTab("panel")}
          >
            <FileSliders size={13} aria-hidden="true" />
            <span>{tr("presetMigrationDialog.screenshotSettings")}</span>
          </button>
        </div>

        <div className="preset-migration-body">
          {/* ===================== Tab 1: Hald CLUT + LUT Whitebox Decompose ===================== */}
          {activeTab === "hald" && (
            <div className="migration-pane" role="tabpanel" aria-label={tr("presetMigrationDialog.matchChartColors")}>
              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">1</span>
                  <div>
                    <strong>{tr("presetMigrationDialog.downloadHaldClutPng")}</strong>
                    <p>
                      {tr("presetMigrationDialog.applyTheGradeInPixcakeMeitu")}<strong>{tr("presetMigrationDialog.doNotCrop")}</strong>{tr("presetMigrationDialog.exportALosslessPng")}
                    </p>
                  </div>
                </div>
                <div className="migration-inline-controls">
                  <div className="migration-pill-group" role="group" aria-label={tr("presetMigrationDialog.chartResolution")}>
                    <button
                      type="button"
                      className={`preset-kind-pill ${haldLevel === 6 ? "active" : ""}`}
                      aria-pressed={haldLevel === 6}
                      onClick={() => setHaldLevel(6)}
                    >
                      {tr("presetMigrationDialog.level6216216Standard")}
                    </button>
                    <button
                      type="button"
                      className={`preset-kind-pill ${haldLevel === 8 ? "active" : ""}`}
                      aria-pressed={haldLevel === 8}
                      onClick={() => setHaldLevel(8)}
                    >
                      {tr("presetMigrationDialog.level8512512Fine")}
                    </button>
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-xs"
                    disabled={haldDownloading}
                    onClick={() => void handleDownloadHaldCard()}
                  >
                    <Download size={12} aria-hidden="true" />
                    {haldDownloading ? tr("colorMatchPanel.generating") : tr("presetMigrationDialog.downloadLPng", { haldLevel })}
                  </button>
                </div>
              </div>

              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">2</span>
                  <div>
                    <strong>{tr("presetMigrationDialog.uploadGradedChartToExtractSettings")}</strong>
                    <p>
                      {tr("presetMigrationDialog.buildA33LutAndFit")}
                    </p>
                  </div>
                </div>

                <div className="migration-form-grid">
                  <label className="migration-field">
                    <span>{tr("presetMigrationDialog.newPresetName")}</span>
                    <input
                      aria-label={tr("presetMigrationDialog.chartPresetName")}
                      value={haldName}
                      maxLength={60}
                      disabled={isSaving}
                      onChange={(event) => setHaldName(event.target.value)}
                      placeholder={tr("presetMigrationDialog.eGWarmJapanesePortrait")}
                    />
                  </label>

                  <div className="migration-upload-row">
                    <input
                      ref={haldInputRef}
                      type="file"
                      accept="image/png,image/jpeg,image/webp,image/tiff"
                      hidden
                      onChange={(event) => {
                        if (isSavingRef.current) return;
                        const file = event.target.files?.[0] || null;
                        event.currentTarget.value = "";
                        setHaldFile(file);
                        setHaldResult(null);
                        setHaldError("");
                      }}
                    />
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={isSaving}
                      onClick={() => haldInputRef.current?.click()}
                    >
                      <Upload size={12} aria-hidden="true" />
                      {haldFile ? tr("presetMigrationDialog.selected", { name: haldFile.name }) : tr("presetMigrationDialog.chooseGradedPngJpg")}
                    </button>
                  </div>

                  <div className="migration-checks">
                    <label className="migration-checkbox">
                      <input
                        type="checkbox"
                        checked={decomposeWhitebox}
                        disabled={isSaving}
                        onChange={(event) => setDecomposeWhitebox(event.target.checked)}
                      />
                      <span>{tr("presetMigrationDialog.convertToSlidersToneWbCurves")}</span>
                    </label>
                    {decomposeWhitebox && (
                      <label className="migration-checkbox">
                        <input
                          type="checkbox"
                          checked={keepResidualLut}
                          disabled={isSaving}
                          onChange={(event) => setKeepResidualLut(event.target.checked)}
                        />
                        <span>{tr("presetMigrationDialog.keepASmallResidualLutTarget")}</span>
                      </label>
                    )}
                  </div>

                  <div className="migration-action-row">
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      disabled={!haldFile || isSaving}
                      onClick={() => void handleExtractHald()}
                    >
                      <Sparkles size={12} aria-hidden="true" />
                      {haldBusy ? tr("presetMigrationDialog.fittingSliders") : tr("presetMigrationDialog.extractSaveAndApply")}
                    </button>
                  </div>
                </div>

                {haldResult && (
                  <div className="migration-result-box">
                    <div className="migration-result-head">
                      <strong>
                        <Check size={13} aria-hidden="true" /> {tr("presetMigrationDialog.chartExtractedLevel")} {haldResult.detected_level}
                        {haldResult.marker_detected ? " " + tr("presetMigrationDialog.alignment") : ""}）
                      </strong>
                      {haldResult.decomposition && (
                        <span className="migration-metric-pill is-good tnum">
                          {tr("presetMigrationDialog.combinedE2000")} {haldResult.decomposition.combined_delta_e.toFixed(2)} · R² ={" "}
                          {(haldResult.decomposition.combined_r2 * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                    {haldResult.decomposition && (
                      <div className="migration-metrics-strip tnum">
                        <span>{tr("presetMigrationDialog.sliderOnlyE2000")} {haldResult.decomposition.whitebox_delta_e.toFixed(2)}</span>
                        <span>{tr("presetMigrationDialog.fitR")} {(haldResult.decomposition.whitebox_r2 * 100).toFixed(1)}%</span>
                        <span>{tr("presetMigrationDialog.extracted")} {haldResult.decomposition.mapped_summary.join(" / ")}</span>
                      </div>
                    )}
                    {haldResult.warnings.map((w, idx) => (
                      <div key={idx} className="migration-warn-line">
                        <AlertTriangle size={12} aria-hidden="true" /> <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <details className="migration-lut-decompose-drawer">
                <summary>
                  <SlidersHorizontal size={12} aria-hidden="true" /> {tr("presetMigrationDialog.convertA3dLutCubeTo")}
                </summary>
                <div className="migration-lut-decompose-body">
                  {lutAssets.length > 0 ? (
                    <>
                      <div className="migration-inline-controls">
                        <select
                          aria-label={tr("presetMigrationDialog.chooseA3dLut")}
                          value={selectedLutId}
                          disabled={isSaving}
                          onChange={(event) => {
                            setSelectedLutId(event.target.value);
                            setLutDecomposeResult(null);
                            setHaldError("");
                          }}
                        >
                          {lutAssets.map((asset) => (
                            <option key={asset.id} value={asset.id}>
                              {asset.name} ({asset.size}³)
                            </option>
                          ))}
                        </select>
                        <input
                          aria-label={tr("presetMigrationDialog.resultingSceneName")}
                          value={lutDecomposeName}
                          maxLength={60}
                          disabled={isSaving}
                          onChange={(event) => setLutDecomposeName(event.target.value)}
                          placeholder={tr("presetMigrationDialog.presetNameBlankForAuto")}
                        />
                        <button
                          type="button"
                          className="btn btn-secondary btn-xs"
                          disabled={!selectedLutId || isSaving}
                          onClick={() => void handleDecomposeExistingLut()}
                        >
                          {lutDecomposeBusy ? tr("presetMigrationDialog.converting") : tr("presetMigrationDialog.createEditablePreset")}
                        </button>
                      </div>
                      {lutDecomposeResult && (
                        <div className="migration-metrics-strip tnum">
                          <span>{tr("presetMigrationDialog.slidersE2000")} {lutDecomposeResult.decomposition.whitebox_delta_e.toFixed(2)}</span>
                          <span>{tr("presetMigrationDialog.slidersResidualE2000")} {lutDecomposeResult.decomposition.combined_delta_e.toFixed(2)}</span>
                          <span>R²：{(lutDecomposeResult.decomposition.combined_r2 * 100).toFixed(1)}%</span>
                        </div>
                      )}
                    </>
                  ) : (
                    <p className="migration-muted">
                      {tr("presetMigrationDialog.noExternalCubeFilesDropCube")}
                    </p>
                  )}
                </div>
              </details>

              {haldError && (
                <div className="text-warn migration-alert" role="alert">
                  {haldError}
                </div>
              )}
            </div>
          )}

          {/* ===================== Tab 2: Before/After Pair Inference ===================== */}
          {activeTab === "pair" && (
            <div className="migration-pane" role="tabpanel" aria-label={tr("presetMigrationDialog.matchTwoPhotos")}>
              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">1</span>
                  <div>
                    <strong>{tr("presetMigrationDialog.uploadMatchingBeforeAndAfterPhotos")}</strong>
                    <p>
                      {tr("presetMigrationDialog.use478FaceLandmarksAndSkin")}<strong>{tr("deepLinkInstallDialog.portraitPreset")}</strong>{tr("presetMigrationDialog.andTemperatureTone")}<strong>{tr("deepLinkInstallDialog.sceneColor")}</strong>。
                    </p>
                  </div>
                </div>

                <div className="migration-pair-grid">
                  <div className="migration-pair-slot">
                    <input
                      ref={beforeInputRef}
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      hidden
                      onChange={(event) => {
                        if (pairBusy || isSavingRef.current) return;
                        const file = event.target.files?.[0] || null;
                        event.currentTarget.value = "";
                        pairSeqRef.current += 1;
                        setBeforeFile(file);
                        setPairResult(null);
                        setPairError("");
                      }}
                    />
                    <button
                      type="button"
                      className="migration-pair-drop"
                      disabled={pairBusy || isSaving}
                      onClick={() => beforeInputRef.current?.click()}
                    >
                      {beforePreviewUrl ? (
                        <img src={beforePreviewUrl} alt={tr("centerViewport.originalPreview")} className="migration-pair-thumb" />
                      ) : (
                        <ImagePlus size={20} aria-hidden="true" />
                      )}
                      <span>{beforeFile ? tr("presetMigrationDialog.original", { name: beforeFile.name }) : tr("presetMigrationDialog.chooseOriginal")}</span>
                    </button>
                  </div>

                  <div className="migration-pair-slot">
                    <input
                      ref={afterInputRef}
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      hidden
                      onChange={(event) => {
                        if (pairBusy || isSavingRef.current) return;
                        const file = event.target.files?.[0] || null;
                        event.currentTarget.value = "";
                        pairSeqRef.current += 1;
                        setAfterFile(file);
                        setPairResult(null);
                        setPairError("");
                      }}
                    />
                    <button
                      type="button"
                      className="migration-pair-drop"
                      disabled={pairBusy || isSaving}
                      onClick={() => afterInputRef.current?.click()}
                    >
                      {afterPreviewUrl ? (
                        <img src={afterPreviewUrl} alt={tr("presetMigrationDialog.editedPreview")} className="migration-pair-thumb" />
                      ) : (
                        <ImagePlus size={20} aria-hidden="true" />
                      )}
                      <span>{afterFile ? tr("presetMigrationDialog.edited", { name: afterFile.name }) : tr("presetMigrationDialog.chooseEditedPhoto")}</span>
                    </button>
                  </div>
                </div>

                <div className="migration-form-grid">
                  <div className="migration-inline-controls">
                    <label className="migration-field">
                      <span>{tr("presetMigrationDialog.namePrefix")}</span>
                      <input
                        aria-label={tr("presetMigrationDialog.matchedPresetPrefix")}
                        value={pairNamePrefix}
                        maxLength={40}
                        disabled={pairBusy || isSaving}
                        onChange={(event) => setPairNamePrefix(event.target.value)}
                      />
                    </label>
                    <label className="migration-field">
                      <span>{tr("presetMigrationDialog.matchTarget")}</span>
                      <select
                        aria-label={tr("presetMigrationDialog.pairAnalysisMode")}
                        value={pairMode}
                        disabled={pairBusy || isSaving}
                        onChange={(event) => {
                          pairSeqRef.current += 1;
                          setPairMode(event.target.value as PairInferMode);
                          setPairResult(null);
                        }}
                      >
                        <option value="both">{tr("presetMigrationDialog.portraitAndScene")}</option>
                        <option value="portrait">{tr("presetMigrationDialog.portraitOnlySkinAndShape")}</option>
                        <option value="scene">{tr("presetMigrationDialog.sceneOnlyToneAndWb")}</option>
                      </select>
                    </label>
                  </div>

                  <label className="migration-checkbox is-safe-toggle">
                    <input
                      type="checkbox"
                      checked={pairChildSafe}
                      disabled={pairBusy || isSaving}
                      onChange={(event) => {
                        pairSeqRef.current += 1;
                        setPairChildSafe(event.target.checked);
                        setPairResult(null);
                      }}
                    />
                    <ShieldCheck size={13} aria-hidden="true" />
                    <span>{tr("presetMigrationDialog.childProtectionDisablesSlimmingEyeEnlargement")}</span>
                  </label>

                  <div className="migration-action-row">
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      disabled={!beforeFile || !afterFile || pairBusy || isSaving}
                      onClick={() => void handleRunPairInfer()}
                    >
                      <ArrowRightLeft size={12} aria-hidden="true" />
                      {pairBusy ? tr("presetMigrationDialog.measuringFaceAndSkinDifferences") : tr("presetMigrationDialog.analyzeAndInferSettings")}
                    </button>
                  </div>
                </div>
              </div>

              {pairResult && (
                <div className="migration-result-box">
                  <div className="migration-result-head">
                    <strong>{tr("presetMigrationDialog.measurements")}</strong>
                    <span className="migration-metric-pill">
                      {tr("presetMigrationDialog.faceDetectedOriginal")} {pairResult.face_detected_before ? "✓" : tr("presetMigrationDialog.notFound")} {tr("presetMigrationDialog.edited2")}{" "}
                      {pairResult.face_detected_after ? "✓" : tr("presetMigrationDialog.notFound")}
                    </span>
                  </div>

                  {pairMetricItems.length > 0 && (
                    <div className="migration-metrics-grid tnum">
                      {pairMetricItems.map((item) => (
                        <div key={item.label} className="migration-metric-cell">
                          <small>{item.label}</small>
                          <strong>{item.value}</strong>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="migration-draft-cards">
                    {resolvedPortraitDraft && (
                      <div className="migration-draft-card">
                        <div>
                          <strong>{tr("presetMigrationDialog.portrait")} {resolvedPortraitDraft.name}</strong>
                          <div className="deep-link-scopes-chips">
                            {resolvedPortraitDraft.scopes.map((scope) => (
                              <span key={scope} className="deep-link-scope-chip">
                                {scopeById.get(scope)?.label || scope}
                              </span>
                            ))}
                            {resolvedPortraitDraft.child_safe && (
                              <span className="deep-link-scope-chip is-safe">{tr("presetMigrationDialog.childProtection")}</span>
                            )}
                          </div>
                        </div>
                        {onTrialPreset && (
                          <button
                            type="button"
                            className="btn btn-glass btn-xs"
                            disabled={pairBusy || isSaving}
                            onClick={() => handleTrialPairDraft(resolvedPortraitDraft, "portrait")}
                          >
                            <Eye size={11} aria-hidden="true" /> {tr("presetMigrationDialog.tryOnCanvas")}
                          </button>
                        )}
                      </div>
                    )}
                    {resolvedSceneDraft && (
                      <div className="migration-draft-card">
                        <div>
                          <strong>{tr("presetMigrationDialog.scene")} {resolvedSceneDraft.name}</strong>
                          <div className="deep-link-scopes-chips">
                            {resolvedSceneDraft.scopes.map((scope) => (
                              <span key={scope} className="deep-link-scope-chip">
                                {scopeById.get(scope)?.label || scope}
                              </span>
                            ))}
                          </div>
                        </div>
                        {onTrialPreset && (
                          <button
                            type="button"
                            className="btn btn-glass btn-xs"
                            disabled={pairBusy || isSaving}
                            onClick={() => handleTrialPairDraft(resolvedSceneDraft, "scene")}
                          >
                            <Eye size={11} aria-hidden="true" /> {tr("presetMigrationDialog.tryOnCanvas")}
                          </button>
                        )}
                      </div>
                    )}
                  </div>

                  {pairResult.warnings.map((w, idx) => (
                    <div key={idx} className="migration-warn-line">
                      <AlertTriangle size={12} aria-hidden="true" /> <span>{w}</span>
                    </div>
                  ))}

                  <div className="migration-action-row">
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      disabled={pairBusy || isSaving}
                      onClick={() => void handleSavePairDrafts(true)}
                    >
                      <Check size={12} aria-hidden="true" />
                      {pairSaving ? tr("presetLibrary.saving") : tr("presetMigrationDialog.saveAndApply")}
                    </button>
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={pairBusy || isSaving}
                      onClick={() => void handleSavePairDrafts(false)}
                    >
                      {tr("presetMigrationDialog.saveOnly")}
                    </button>
                  </div>
                </div>
              )}

              {pairError && (
                <div className="text-warn migration-alert" role="alert">
                  {pairError}
                </div>
              )}
            </div>
          )}

          {/* ===================== Tab 3: Commercial Panel OCR & Recipe Text Map ===================== */}
          {activeTab === "panel" && (
            <div className="migration-pane" role="tabpanel" aria-label={tr("presetMigrationDialog.screenshotSettings")}>
              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">1</span>
                  <div>
                    <strong>{tr("presetMigrationDialog.pasteSettingsOrAttachAScreenshot")}</strong>
                    <p>
                      {tr("presetMigrationDialog.theOpenJsonMappingConvertsValues")}
                    </p>
                  </div>
                </div>

                <div className="migration-form-grid">
                  <div className="migration-inline-controls">
                    <label className="migration-field">
                      <span>{tr("presetMigrationDialog.sourceEditor")}</span>
                      <select
                        aria-label={tr("presetMigrationDialog.sourceEditor")}
                        value={panelSoftware}
                        disabled={panelBusy || isSaving}
                        onChange={(event) => {
                          panelSeqRef.current += 1;
                          setPanelSoftware(event.target.value as CommercialSoftwareProfile);
                          setPanelResult(null);
                        }}
                      >
                        <option value="pixcake">{tr("presetMigrationDialog.pixcake")}</option>
                        <option value="meitu">{tr("presetMigrationDialog.meituCloud")}</option>
                        <option value="xingtu">{tr("presetMigrationDialog.xingtu")}</option>
                        <option value="generic">{tr("presetMigrationDialog.otherEditor")}</option>
                      </select>
                    </label>
                    <label className="migration-field">
                      <span>{tr("presetMigrationDialog.newPresetName")}</span>
                      <input
                        aria-label={tr("presetMigrationDialog.mappedPresetName")}
                        value={panelPresetName}
                        maxLength={60}
                        disabled={panelBusy || isSaving}
                        onChange={(event) => {
                          panelSeqRef.current += 1;
                          setPanelPresetName(event.target.value);
                          setPanelResult(null);
                        }}
                      />
                    </label>
                  </div>

                  <div className="migration-template-bar">
                    <span className="migration-muted">{tr("presetMigrationDialog.samples")}</span>
                    <button
                      type="button"
                      className="link-btn"
                      disabled={panelBusy || isSaving}
                      onClick={() => {
                        panelSeqRef.current += 1;
                        setPanelRecipeText(PIXCAKE_PORTRAIT_TEMPLATE);
                        setPanelPresetName(tr("presetMigrationDialog.pixcakeStudioSkin"));
                        setPanelResult(null);
                      }}
                    >
                      {tr("presetMigrationDialog.loadSamplePortraitSettings")}
                    </button>
                    <button
                      type="button"
                      className="link-btn"
                      disabled={panelBusy || isSaving}
                      onClick={() => {
                        panelSeqRef.current += 1;
                        setPanelRecipeText(PIXCAKE_SCENE_TEMPLATE);
                        setPanelPresetName(tr("presetMigrationDialog.pixcakeAiryColor"));
                        setPanelResult(null);
                      }}
                    >
                      {tr("presetMigrationDialog.loadSampleColorSettings")}
                    </button>
                  </div>

                  <label className="migration-field">
                    <span>{tr("presetMigrationDialog.oneSourceNameAndValuePer")}</span>
                    <textarea
                      aria-label={tr("presetMigrationDialog.sourceSettingsText")}
                      rows={5}
                      value={panelRecipeText}
                      disabled={panelBusy || isSaving}
                      onChange={(event) => {
                        panelSeqRef.current += 1;
                        setPanelRecipeText(event.target.value);
                        setPanelResult(null);
                      }}
                      placeholder={tr("presetMigrationDialog.pasteSourceParametersAndValues")}
                    />
                  </label>

                  <div className="migration-upload-row">
                    <input
                      ref={panelInputRef}
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      hidden
                      onChange={(event) => {
                        if (panelBusy || isSavingRef.current) return;
                        const file = event.target.files?.[0] || null;
                        event.currentTarget.value = "";
                        panelSeqRef.current += 1;
                        setPanelScreenshot(file);
                        setPanelResult(null);
                        setPanelError("");
                      }}
                    />
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={panelBusy || isSaving}
                      onClick={() => panelInputRef.current?.click()}
                    >
                      <Upload size={12} aria-hidden="true" />
                      {panelScreenshot ? tr("presetMigrationDialog.screenshot", { name: panelScreenshot.name }) : tr("presetMigrationDialog.attachPanelScreenshotOcrOptional")}
                    </button>
                    {panelScreenshot && (
                      <button
                        type="button"
                        className="link-btn"
                        disabled={panelBusy || isSaving}
                        onClick={() => {
                          if (panelInputRef.current) panelInputRef.current.value = "";
                          panelSeqRef.current += 1;
                          setPanelScreenshot(null);
                          setPanelResult(null);
                        }}
                      >
                        {tr("presetMigrationDialog.removeScreenshot")}
                      </button>
                    )}
                  </div>

                  <label className="migration-checkbox is-safe-toggle">
                    <input
                      type="checkbox"
                      checked={panelChildSafe}
                      disabled={panelBusy || isSaving}
                      onChange={(event) => {
                        panelSeqRef.current += 1;
                        setPanelChildSafe(event.target.checked);
                        setPanelResult(null);
                      }}
                    />
                    <ShieldCheck size={13} aria-hidden="true" />
                    <span>{tr("presetMigrationDialog.childProtectionBlocksReshapingAndLimits")}</span>
                  </label>

                  <div className="migration-action-row">
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      disabled={(!panelScreenshot && !panelRecipeText.trim()) || panelBusy || isSaving}
                      onClick={() => void handleParsePanel()}
                    >
                      <FileSliders size={12} aria-hidden="true" />
                      {panelBusy ? tr("presetMigrationDialog.parsingAndMapping") : tr("presetMigrationDialog.buildComparisonTable")}
                    </button>
                  </div>
                </div>
              </div>

              {panelResult && (
                <div className="migration-result-box">
                  <div className="migration-result-head">
                    <strong>
                      {tr("presetMigrationDialog.parameterComparisonMatched")} {panelResult.mapped_rows.length} {tr("appSettingsDialog.items")}
                      {panelResult.unmatched_items.length ? " " + tr("presetMigrationDialog.unmatched", { count: panelResult.unmatched_items.length }) : ""}）
                    </strong>
                    <span className="migration-metric-pill">{tr("presetMigrationDialog.parser")} {panelResult.ocr_engine}</span>
                  </div>

                  {panelResult.mapped_rows.length > 0 && (
                    <div className="migration-table-wrap">
                      <table className="migration-map-table">
                        <thead>
                          <tr>
                            <th>{tr("presetMigrationDialog.sourceSetting")}</th>
                            <th>{tr("presetMigrationDialog.originalValue")}</th>
                            <th>{tr("presetMigrationDialog.portraitCraftSlider")}</th>
                            <th>{tr("presetMigrationDialog.mappedValue")}</th>
                            <th>{tr("presetMigrationDialog.status")}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {panelResult.mapped_rows.map((row, idx) => (
                            <tr key={`${row.target_field}-${idx}`}>
                              <td>{row.source_label}</td>
                              <td className="tnum">{row.source_value}</td>
                              <td>{row.target_label}</td>
                              <td className="tnum">{row.mapped_value}</td>
                              <td>
                                {row.child_safe_clamped ? (
                                  <span className="migration-status-tag is-clamped">
                                    {row.note || tr("presetMigrationDialog.childLimit")}
                                  </span>
                                ) : (
                                  <span className="migration-status-tag is-ok">{tr("presetMigrationDialog.calibrated")}</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {panelResult.unmatched_items.length > 0 && (
                    <div className="migration-muted">
                      {tr("presetMigrationDialog.unmatchedAndSkipped")}
                      {formatPanelUnmatchedItems(panelResult.unmatched_items)}
                    </div>
                  )}

                  {panelResult.warnings.map((w, idx) => (
                    <div key={idx} className="migration-warn-line">
                      <AlertTriangle size={12} aria-hidden="true" /> <span>{w}</span>
                    </div>
                  ))}

                  {panelResult.draft_preset && (
                    <div className="migration-action-row">
                      {onTrialPreset && (
                        <button
                          type="button"
                          className="btn btn-glass btn-xs"
                          disabled={panelBusy || isSaving}
                          onClick={() => handleTrialPairDraft(panelResult.draft_preset!, "panel")}
                        >
                          <Eye size={12} aria-hidden="true" /> {tr("presetMigrationDialog.tryOnCanvas")}
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-primary btn-xs"
                        disabled={panelBusy || isSaving}
                        onClick={() => void handleSavePanelDraft(true)}
                      >
                        <Check size={12} aria-hidden="true" />
                        {panelSaving ? tr("presetLibrary.saving") : tr("presetMigrationDialog.saveAndApply")}
                      </button>
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={panelBusy || isSaving}
                        onClick={() => void handleSavePanelDraft(false)}
                      >
                        {tr("presetMigrationDialog.saveOnly")}
                      </button>
                    </div>
                  )}
                </div>
              )}

              {paramMap && (
                <details className="migration-lut-decompose-drawer">
                  <summary>
                    {tr("presetMigrationDialog.viewCalibrationMap")} {paramMap.rules.length} {tr("presetMigrationDialog.rulesV")}{paramMap.version}）
                  </summary>
                  <div className="migration-param-map-preview">
                    {paramMap.rules.slice(0, 14).map((rule, idx) => (
                      <span key={idx} className="deep-link-scope-chip">
                        {rule.aliases[0]} → {rule.target_label}
                      </span>
                    ))}
                    {paramMap.rules.length > 14 && (
                      <span className="migration-muted">{tr("presetMigrationDialog.total")} {paramMap.rules.length} {tr("presetMigrationDialog.itemsEditableInLocalJson")}</span>
                    )}
                  </div>
                </details>
              )}

              {panelError && (
                <div className="text-warn migration-alert" role="alert">
                  {panelError}
                </div>
              )}
            </div>
          )}

          {toast && (
            <div className="preset-status migration-toast" role="status">
              {toast}
            </div>
          )}
        </div>
      </div>
    </div>
  );

  return typeof document !== "undefined" ? createPortal(modalNode, document.body) : modalNode;
}

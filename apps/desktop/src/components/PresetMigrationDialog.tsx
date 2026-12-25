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

const SCOPE_LABELS = new Map(PRESET_SCOPE_META.map((item) => [item.scope, item.label]));

const PIXCAKE_PORTRAIT_TEMPLATE = [
  "中性灰磨皮 55",
  "磨皮 45",
  "肤色美白 50",
  "祛黑眼圈 45",
  "祛法令纹 35",
  "祛眼袋 40",
  "瘦脸 25",
  "衣服祛褶 45",
].join("\n");

const PIXCAKE_SCENE_TEMPLATE = [
  "曝光 18",
  "对比度 12",
  "高光 -25",
  "阴影 22",
  "色温 15",
  "色调 6",
  "自然饱和度 14",
  "饱和度 -8",
].join("\n");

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
    category: draft.category || "迁移预览",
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
    rows.push({ label: "皮肤高频平滑比", value: `${Math.round(hfAttenuation * 100)}%` });
  }

  const skinDeltaL =
    readNumericMetric(portrait, "skin_delta_l_rel", "skin_delta_l") ??
    readNumericMetric(flat, "skin_delta_l_rel", "skin_delta_l");
  if (skinDeltaL !== undefined) {
    rows.push({ label: "肤色明度 ΔL*", value: `${skinDeltaL >= 0 ? "+" : ""}${skinDeltaL}` });
  }

  const skinDeltaIta =
    readNumericMetric(portrait, "delta_ita_deg", "skin_delta_ita_deg") ??
    readNumericMetric(flat, "delta_ita_deg", "skin_delta_ita_deg");
  if (skinDeltaIta !== undefined) {
    rows.push({ label: "肤色通透 ΔITA°", value: `${skinDeltaIta >= 0 ? "+" : ""}${skinDeltaIta}°` });
  }

  const jawShrink =
    readNumericMetric(portrait, "jaw_shrink_ratio") ?? readNumericMetric(flat, "jaw_shrink_ratio");
  if (jawShrink !== undefined) {
    rows.push({ label: "下颌宽度变化", value: `${(jawShrink * 100).toFixed(1)}%` });
  }

  const eyeDelta =
    readNumericMetric(portrait, "eye_open_delta", "eye_height_gain") ??
    readNumericMetric(flat, "eye_open_delta", "eye_height_gain");
  if (eyeDelta !== undefined) {
    rows.push({ label: "眼裂高度变化", value: `${(eyeDelta * 100).toFixed(1)}%` });
  }

  const sceneDeltaL =
    readNumericMetric(scene, "global_delta_l", "scene_delta_l") ??
    readNumericMetric(flat, "global_delta_l", "scene_delta_l");
  if (sceneDeltaL !== undefined) {
    rows.push({ label: "画面明度 ΔL*", value: `${sceneDeltaL >= 0 ? "+" : ""}${sceneDeltaL}` });
  }

  const sceneDeltaB =
    readNumericMetric(scene, "global_delta_b", "scene_delta_b") ??
    readNumericMetric(flat, "global_delta_b", "scene_delta_b");
  if (sceneDeltaB !== undefined) {
    rows.push({ label: "全局色温倾向 Δb*", value: `${sceneDeltaB >= 0 ? "+" : ""}${sceneDeltaB}` });
  }

  return rows;
}

export function formatPanelUnmatchedItems(
  items: PanelParseResponse["unmatched_items"] | null | undefined,
): string {
  if (!items?.length) return "";
  return items
    .map((u) => {
      const label = u.source_label ?? u.label ?? "未知参数";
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
  const [haldName, setHaldName] = useState("像素蛋糕色卡克隆");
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
  const [pairNamePrefix, setPairNamePrefix] = useState("像素蛋糕反推");
  const [pairBusy, setPairBusy] = useState(false);
  const [pairSaving, setPairSaving] = useState(false);
  const [pairResult, setPairResult] = useState<PairInferResponse | null>(null);
  const [pairError, setPairError] = useState("");
  const beforeInputRef = useRef<HTMLInputElement>(null);
  const afterInputRef = useRef<HTMLInputElement>(null);

  // --- Tab 3: Commercial Panel Screenshot / Recipe Text Mapping ---
  const [panelSoftware, setPanelSoftware] = useState<CommercialSoftwareProfile>("pixcake");
  const [panelPresetName, setPanelPresetName] = useState("像素蛋糕参数迁移");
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
    const cleaned = pairNamePrefix.trim() || "像素蛋糕反推";
    const bothPresent = Boolean(pairResult.portrait_draft && pairResult.scene_draft);
    const applyName = (
      draft: PresetV2CreatePayload | null,
      role: "portrait" | "scene",
    ): PresetV2CreatePayload | null => {
      if (!draft) return null;
      const nextName = bothPresent
        ? `${cleaned.slice(0, 48)} · ${role === "portrait" ? "人物" : "色彩"}`
        : cleaned.slice(0, 60);
      return draft.name === nextName ? draft : { ...draft, name: nextName };
    };
    return {
      resolvedPortraitDraft: applyName(pairResult.portrait_draft, "portrait"),
      resolvedSceneDraft: applyName(pairResult.scene_draft, "scene"),
    };
  }, [pairResult, pairNamePrefix]);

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
        `已下载标准 Hald CLUT L${haldLevel} 色卡 PNG。请拖入像素蛋糕/达芬奇/PS 套用调色后以无损 PNG 导出再传回。`,
      );
    } catch (problem) {
      setHaldError(problem instanceof Error ? problem.message : "下载标准色卡失败。");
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
        name: haldName.trim() || "色卡克隆调色",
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
        setToast(`已克隆并入库场景预设「${res.preset.name}」，已自动叠入场景槽位且滑块均可微调。`);
      }
    } catch (problem) {
      setHaldError(problem instanceof Error ? problem.message : "色卡提取失败，请确认未裁剪且导出为 PNG。");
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
        setToast(`已将 LUT 白盒拆解为可调场景预设「${res.preset.name}」，右侧滑块可直接二次微调。`);
      }
    } catch (problem) {
      setHaldError(problem instanceof Error ? problem.message : "LUT 白盒拆解失败。");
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
        namePrefix: pairNamePrefix.trim() || "像素蛋糕反推",
        save: false,
      });
      if (pairSeqRef.current !== seq || !openRef.current) return;
      setPairResult(res);
      setToast("已完成双图样片反推分析，请核对测量参数后试看或入库。");
    } catch (problem) {
      if (pairSeqRef.current !== seq || !openRef.current) return;
      setPairError(problem instanceof Error ? problem.message : "双图反推失败，请确认上传了两张有效图片。");
    } finally {
      if (pairSeqRef.current === seq) setPairBusy(false);
    }
  }

  function handleTrialPairDraft(draft: PresetV2CreatePayload, key: string) {
    if (!onTrialPreset || isSavingRef.current || pairBusy || panelBusy) return;
    const previewPreset = buildPreviewPresetFromDraft(draft, `migration_${key}`);
    onTrialPreset(previewPreset.id, previewPreset);
    setPeekingTrial({ name: draft.name });
    setToast(`已在当前画布免安装试看「${draft.name}」，退出试看不会污染原有配方。`);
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
        `已入库 ${created.length} 个白盒预设（${created.map((p) => p.name).join(" + ")}）${applyImmediately ? "并立即叠加套用" : ""}。`,
      );
    } catch (problem) {
      if (created.length > 0) {
        onPresetsImported(created, false);
      }
      setPairError(
        problem instanceof Error
          ? (created.length > 0
              ? `已入库「${created.map((p) => p.name).join("、")}」，但后续预设保存失败：${problem.message}`
              : problem.message)
          : "保存反推预设失败。",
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
        presetName: panelPresetName.trim() || "商业软件参数迁移",
        save: false,
      });
      if (panelSeqRef.current !== seq || !openRef.current) return;
      setPanelResult(res);
      if (res.mapped_rows.length) {
        setToast(`已匹配 ${res.mapped_rows.length} 项真实滑块参数，请核对下方对照表后确认入库。`);
      }
    } catch (problem) {
      if (panelSeqRef.current !== seq || !openRef.current) return;
      setPanelError(problem instanceof Error ? problem.message : "参数解析失败。");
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
      setToast(`已将「${created.name}」入库${applyImmediately ? "并叠加套用" : ""}，所有滑块均为真实可微调数值。`);
    } catch (problem) {
      setPanelError(problem instanceof Error ? problem.message : "入库参数映射预设失败。");
    } finally {
      isSavingRef.current = false;
      setPanelSaving(false);
    }
  }

  if (peekingTrial) {
    const peekNode = (
      <div className="preset-migration-peek-bar" role="region" aria-label="画布试看控制条">
        <span className="preset-migration-peek-label">
          <Eye size={14} aria-hidden="true" />
          <span>画布试看中：{peekingTrial.name}</span>
        </span>
        <div className="preset-migration-peek-actions">
          <button
            type="button"
            className="btn btn-primary btn-xs"
            onClick={() => setPeekingTrial(null)}
          >
            返回迁移向导
          </button>
          <button
            type="button"
            className="btn btn-glass btn-xs"
            onClick={() => {
              callbacksRef.current.onCancelTrial?.();
              setPeekingTrial(null);
            }}
          >
            退出试看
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
              <h3 id={titleId}>迁移像素蛋糕 / 封闭商业软件预设</h3>
              <p className="preset-migration-sub">
                完全离线 · 合规零逆向 · 所有迁移结果写入真实白盒滑块，套用后仍可自由微调
              </p>
            </div>
          </div>
          <button
            type="button"
            className="preset-slot-icon-btn"
            aria-label="关闭迁移向导"
            disabled={isSaving}
            onClick={handleClose}
          >
            <X size={15} />
          </button>
        </header>

        <div className="preset-migration-tabs" role="tablist" aria-label="迁移方式">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "hald"}
            className={`preset-migration-tab ${activeTab === "hald" ? "active" : ""}`}
            onClick={() => setActiveTab("hald")}
          >
            <Palette size={13} aria-hidden="true" />
            <span>色卡 1:1 克隆色彩</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "pair"}
            className={`preset-migration-tab ${activeTab === "pair" ? "active" : ""}`}
            onClick={() => setActiveTab("pair")}
          >
            <ArrowRightLeft size={13} aria-hidden="true" />
            <span>双图样片反推人物/色彩</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "panel"}
            className={`preset-migration-tab ${activeTab === "panel" ? "active" : ""}`}
            onClick={() => setActiveTab("panel")}
          >
            <FileSliders size={13} aria-hidden="true" />
            <span>参数截图 / 配方映射</span>
          </button>
        </div>

        <div className="preset-migration-body">
          {/* ===================== Tab 1: Hald CLUT + LUT Whitebox Decompose ===================== */}
          {activeTab === "hald" && (
            <div className="migration-pane" role="tabpanel" aria-label="色卡 1:1 克隆色彩">
              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">1</span>
                  <div>
                    <strong>下载标准 Hald CLUT 色卡 PNG</strong>
                    <p>
                      将色卡导入像素蛋糕 / 美图云修 / 醒图 / 达芬奇，套用目标调色预设后请<strong>不要裁剪</strong>并以无损 PNG 导出。
                    </p>
                  </div>
                </div>
                <div className="migration-inline-controls">
                  <div className="migration-pill-group" role="group" aria-label="色卡精度选择">
                    <button
                      type="button"
                      className={`preset-kind-pill ${haldLevel === 6 ? "active" : ""}`}
                      aria-pressed={haldLevel === 6}
                      onClick={() => setHaldLevel(6)}
                    >
                      Level 6 (216×216 · 通用)
                    </button>
                    <button
                      type="button"
                      className={`preset-kind-pill ${haldLevel === 8 ? "active" : ""}`}
                      aria-pressed={haldLevel === 8}
                      onClick={() => setHaldLevel(8)}
                    >
                      Level 8 (512×512 · 超精)
                    </button>
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-xs"
                    disabled={haldDownloading}
                    onClick={() => void handleDownloadHaldCard()}
                  >
                    <Download size={12} aria-hidden="true" />
                    {haldDownloading ? "生成中…" : `下载 L${haldLevel} 标准色卡 PNG`}
                  </button>
                </div>
              </div>

              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">2</span>
                  <div>
                    <strong>传回套色后的色卡并自动白盒拆解</strong>
                    <p>
                      系统自动反算 33³ 3D LUT 并逆向拟合曝光/对比/白平衡/5点曲线/三向色轮/8色 HSL 真实滑块，确保套用后仍可逐项微调。
                    </p>
                  </div>
                </div>

                <div className="migration-form-grid">
                  <label className="migration-field">
                    <span>生成预设名称</span>
                    <input
                      aria-label="色卡克隆预设名称"
                      value={haldName}
                      maxLength={60}
                      disabled={isSaving}
                      onChange={(event) => setHaldName(event.target.value)}
                      placeholder="例如：像素蛋糕清透日系暖调"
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
                      {haldFile ? `已选：${haldFile.name}` : "选择已套色的色卡 PNG / JPG"}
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
                      <span>白盒拆解为可调滑块（影调 + 白平衡 + 曲线 + 三向色轮 + 8色 HSL）</span>
                    </label>
                    {decomposeWhitebox && (
                      <label className="migration-checkbox">
                        <input
                          type="checkbox"
                          checked={keepResidualLut}
                          disabled={isSaving}
                          onChange={(event) => setKeepResidualLut(event.target.checked)}
                        />
                        <span>保留轻量残差 LUT（锁死 ΔE2000 &lt; 1.0 级电影胶片还原度）</span>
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
                      {haldBusy ? "正在反算与白盒拆解…" : "提取并入库套用"}
                    </button>
                  </div>
                </div>

                {haldResult && (
                  <div className="migration-result-box">
                    <div className="migration-result-head">
                      <strong>
                        <Check size={13} aria-hidden="true" /> 色卡提取完成（Level {haldResult.detected_level}
                        {haldResult.marker_detected ? " · 角标对齐" : ""}）
                      </strong>
                      {haldResult.decomposition && (
                        <span className="migration-metric-pill is-good tnum">
                          组合 ΔE2000 = {haldResult.decomposition.combined_delta_e.toFixed(2)} · R² ={" "}
                          {(haldResult.decomposition.combined_r2 * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                    {haldResult.decomposition && (
                      <div className="migration-metrics-strip tnum">
                        <span>纯白盒滑块 ΔE2000：{haldResult.decomposition.whitebox_delta_e.toFixed(2)}</span>
                        <span>白盒解释度 R²：{(haldResult.decomposition.whitebox_r2 * 100).toFixed(1)}%</span>
                        <span>已拆解：{haldResult.decomposition.mapped_summary.join(" / ")}</span>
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
                  <SlidersHorizontal size={12} aria-hidden="true" /> 已有 3D LUT 一键白盒拆解（把黑盒 .cube 变成可调滑块）
                </summary>
                <div className="migration-lut-decompose-body">
                  {lutAssets.length > 0 ? (
                    <>
                      <div className="migration-inline-controls">
                        <select
                          aria-label="选择要拆解的 3D LUT 资产"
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
                          aria-label="拆解后场景预设名称"
                          value={lutDecomposeName}
                          maxLength={60}
                          disabled={isSaving}
                          onChange={(event) => setLutDecomposeName(event.target.value)}
                          placeholder="预设名称（留空自动命名）"
                        />
                        <button
                          type="button"
                          className="btn btn-secondary btn-xs"
                          disabled={!selectedLutId || isSaving}
                          onClick={() => void handleDecomposeExistingLut()}
                        >
                          {lutDecomposeBusy ? "拆解中…" : "拆解为白盒预设"}
                        </button>
                      </div>
                      {lutDecomposeResult && (
                        <div className="migration-metrics-strip tnum">
                          <span>纯白盒 ΔE2000：{lutDecomposeResult.decomposition.whitebox_delta_e.toFixed(2)}</span>
                          <span>白盒+轻残差 ΔE2000：{lutDecomposeResult.decomposition.combined_delta_e.toFixed(2)}</span>
                          <span>R²：{(lutDecomposeResult.decomposition.combined_r2 * 100).toFixed(1)}%</span>
                        </div>
                      )}
                    </>
                  ) : (
                    <p className="migration-muted">
                      本地 LUT 库暂无外部 `.cube` 文件。拖入 `.cube/.3dl/.look` 到左侧预设面板后即可在此白盒拆解。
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
            <div className="migration-pane" role="tabpanel" aria-label="双图样片反推人物/色彩">
              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">1</span>
                  <div>
                    <strong>上传一对同构图样片（原图 vs 像素蛋糕成片）</strong>
                    <p>
                      系统基于 478 人脸关键点与皮肤频率分析，本地反推磨皮/美白/祛眼袋/美型等<strong>人物预设</strong>与色温/影调<strong>场景色彩</strong>。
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
                        <img src={beforePreviewUrl} alt="原图预览" className="migration-pair-thumb" />
                      ) : (
                        <ImagePlus size={20} aria-hidden="true" />
                      )}
                      <span>{beforeFile ? `原图：${beforeFile.name}` : "选择原图（未修）"}</span>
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
                        <img src={afterPreviewUrl} alt="成片预览" className="migration-pair-thumb" />
                      ) : (
                        <ImagePlus size={20} aria-hidden="true" />
                      )}
                      <span>{afterFile ? `成片：${afterFile.name}` : "选择成片（外部软件修后）"}</span>
                    </button>
                  </div>
                </div>

                <div className="migration-form-grid">
                  <div className="migration-inline-controls">
                    <label className="migration-field">
                      <span>预设名称前缀</span>
                      <input
                        aria-label="双图反推预设名称前缀"
                        value={pairNamePrefix}
                        maxLength={40}
                        disabled={pairBusy || isSaving}
                        onChange={(event) => setPairNamePrefix(event.target.value)}
                      />
                    </label>
                    <label className="migration-field">
                      <span>反推目标</span>
                      <select
                        aria-label="双图反推目标模式"
                        value={pairMode}
                        disabled={pairBusy || isSaving}
                        onChange={(event) => {
                          pairSeqRef.current += 1;
                          setPairMode(event.target.value as PairInferMode);
                          setPairResult(null);
                        }}
                      >
                        <option value="both">人物预设 + 场景色彩（双反推）</option>
                        <option value="portrait">仅反推人物预设（磨皮/美白/美型）</option>
                        <option value="scene">仅反推场景色彩（影调/白平衡）</option>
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
                    <span>启用护童锁（严格禁用瘦脸/大眼/液化，并限制磨皮与美白上限）</span>
                  </label>

                  <div className="migration-action-row">
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      disabled={!beforeFile || !afterFile || pairBusy || isSaving}
                      onClick={() => void handleRunPairInfer()}
                    >
                      <ArrowRightLeft size={12} aria-hidden="true" />
                      {pairBusy ? "正在测量人脸与肤色差异…" : "分析并反推白盒参数"}
                    </button>
                  </div>
                </div>
              </div>

              {pairResult && (
                <div className="migration-result-box">
                  <div className="migration-result-head">
                    <strong>反推测量结果</strong>
                    <span className="migration-metric-pill">
                      人脸检测：原图 {pairResult.face_detected_before ? "✓" : "未检出"} / 成片{" "}
                      {pairResult.face_detected_after ? "✓" : "未检出"}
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
                          <strong>人物预设：{resolvedPortraitDraft.name}</strong>
                          <div className="deep-link-scopes-chips">
                            {resolvedPortraitDraft.scopes.map((scope) => (
                              <span key={scope} className="deep-link-scope-chip">
                                {SCOPE_LABELS.get(scope) || scope}
                              </span>
                            ))}
                            {resolvedPortraitDraft.child_safe && (
                              <span className="deep-link-scope-chip is-safe">护童锁</span>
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
                            <Eye size={11} aria-hidden="true" /> 画布试看
                          </button>
                        )}
                      </div>
                    )}
                    {resolvedSceneDraft && (
                      <div className="migration-draft-card">
                        <div>
                          <strong>场景色彩：{resolvedSceneDraft.name}</strong>
                          <div className="deep-link-scopes-chips">
                            {resolvedSceneDraft.scopes.map((scope) => (
                              <span key={scope} className="deep-link-scope-chip">
                                {SCOPE_LABELS.get(scope) || scope}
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
                            <Eye size={11} aria-hidden="true" /> 画布试看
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
                      {pairSaving ? "保存中…" : "确认入库并叠加应用"}
                    </button>
                    <button
                      type="button"
                      className="btn btn-glass btn-xs"
                      disabled={pairBusy || isSaving}
                      onClick={() => void handleSavePairDrafts(false)}
                    >
                      仅保存到预设库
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
            <div className="migration-pane" role="tabpanel" aria-label="参数截图 / 配方映射">
              <div className="migration-step-card">
                <div className="migration-step-head">
                  <span className="migration-step-num">1</span>
                  <div>
                    <strong>粘贴商业软件修图参数配方，或上传滑块面板截图</strong>
                    <p>
                      按开放 JSON 校准映射表转换为 Portrait Craft 真实白盒滑块数值，生成可逐项核验的对照表。
                    </p>
                  </div>
                </div>

                <div className="migration-form-grid">
                  <div className="migration-inline-controls">
                    <label className="migration-field">
                      <span>源软件参数体系</span>
                      <select
                        aria-label="源软件参数体系"
                        value={panelSoftware}
                        disabled={panelBusy || isSaving}
                        onChange={(event) => {
                          panelSeqRef.current += 1;
                          setPanelSoftware(event.target.value as CommercialSoftwareProfile);
                          setPanelResult(null);
                        }}
                      >
                        <option value="pixcake">像素蛋糕 (PixCake)</option>
                        <option value="meitu">美图云修</option>
                        <option value="xingtu">醒图</option>
                        <option value="generic">通用商业修图面板</option>
                      </select>
                    </label>
                    <label className="migration-field">
                      <span>生成预设名称</span>
                      <input
                        aria-label="参数映射预设名称"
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
                    <span className="migration-muted">快速示例模板：</span>
                    <button
                      type="button"
                      className="link-btn"
                      disabled={panelBusy || isSaving}
                      onClick={() => {
                        panelSeqRef.current += 1;
                        setPanelRecipeText(PIXCAKE_PORTRAIT_TEMPLATE);
                        setPanelPresetName("像素蛋糕商业底妆");
                        setPanelResult(null);
                      }}
                    >
                      填入像素蛋糕人像底妆配方
                    </button>
                    <button
                      type="button"
                      className="link-btn"
                      disabled={panelBusy || isSaving}
                      onClick={() => {
                        panelSeqRef.current += 1;
                        setPanelRecipeText(PIXCAKE_SCENE_TEMPLATE);
                        setPanelPresetName("像素蛋糕日系通透色彩");
                        setPanelResult(null);
                      }}
                    >
                      填入清透日系调色配方
                    </button>
                  </div>

                  <label className="migration-field">
                    <span>参数配方文本（每行「参数名 数值」，例如：中性灰磨皮 55）</span>
                    <textarea
                      aria-label="商业软件参数配方文本"
                      rows={5}
                      value={panelRecipeText}
                      disabled={panelBusy || isSaving}
                      onChange={(event) => {
                        panelSeqRef.current += 1;
                        setPanelRecipeText(event.target.value);
                        setPanelResult(null);
                      }}
                      placeholder={"中性灰磨皮 55\n肤色美白 50\n祛黑眼圈 45\n瘦脸 25"}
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
                      {panelScreenshot ? `已选截图：${panelScreenshot.name}` : "可选：附加参数面板截图 (OCR)"}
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
                        清除截图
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
                    <span>启用护童锁（自动过滤瘦脸/美型并钳制磨皮与美白上限）</span>
                  </label>

                  <div className="migration-action-row">
                    <button
                      type="button"
                      className="btn btn-primary btn-xs"
                      disabled={(!panelScreenshot && !panelRecipeText.trim()) || panelBusy || isSaving}
                      onClick={() => void handleParsePanel()}
                    >
                      <FileSliders size={12} aria-hidden="true" />
                      {panelBusy ? "正在解析与校准映射…" : "解析生成对照核验表"}
                    </button>
                  </div>
                </div>
              </div>

              {panelResult && (
                <div className="migration-result-box">
                  <div className="migration-result-head">
                    <strong>
                      参数对照核验表（已匹配 {panelResult.mapped_rows.length} 项
                      {panelResult.unmatched_items.length ? ` · 未匹配 ${panelResult.unmatched_items.length} 项` : ""}）
                    </strong>
                    <span className="migration-metric-pill">解析引擎：{panelResult.ocr_engine}</span>
                  </div>

                  {panelResult.mapped_rows.length > 0 && (
                    <div className="migration-table-wrap">
                      <table className="migration-map-table">
                        <thead>
                          <tr>
                            <th>原软件项</th>
                            <th>原数值</th>
                            <th>Portrait Craft 滑块</th>
                            <th>转换真值</th>
                            <th>状态</th>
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
                                    {row.note || "护童钳制"}
                                  </span>
                                ) : (
                                  <span className="migration-status-tag is-ok">已校准</span>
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
                      未匹配项（已跳过）：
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
                          <Eye size={12} aria-hidden="true" /> 画布试看
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-primary btn-xs"
                        disabled={panelBusy || isSaving}
                        onClick={() => void handleSavePanelDraft(true)}
                      >
                        <Check size={12} aria-hidden="true" />
                        {panelSaving ? "保存中…" : "确认入库并叠加应用"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-glass btn-xs"
                        disabled={panelBusy || isSaving}
                        onClick={() => void handleSavePanelDraft(false)}
                      >
                        仅保存到预设库
                      </button>
                    </div>
                  )}
                </div>
              )}

              {paramMap && (
                <details className="migration-lut-decompose-drawer">
                  <summary>
                    查看开放校准映射表（共 {paramMap.rules.length} 条明文规则 · v{paramMap.version}）
                  </summary>
                  <div className="migration-param-map-preview">
                    {paramMap.rules.slice(0, 14).map((rule, idx) => (
                      <span key={idx} className="deep-link-scope-chip">
                        {rule.aliases[0]} → {rule.target_label}
                      </span>
                    ))}
                    {paramMap.rules.length > 14 && (
                      <span className="migration-muted">…等共 {paramMap.rules.length} 项（本地开放 JSON 可自由校准）</span>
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

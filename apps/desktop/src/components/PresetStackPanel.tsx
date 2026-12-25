import { invoke, isTauri } from "@tauri-apps/api/core";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Eye,
  EyeOff,
  FolderSync,
  FolderUp,
  Palette,
  Pencil,
  Plus,
  RotateCcw,
  Search,
  Share2,
  Star,
  Trash2,
  Upload,
  User,
  Wand2,
  X,
} from "lucide-react";
import {
  ApiHttpError,
  createPresetV2,
  deletePresetV2,
  encodePresetShareCodeV2,
  exportPresetPackV2,
  importCommercialPresetsV2,
  rescanPresetsV2,
  updatePresetV2,
  validateRecipe,
} from "../services/client";
import {
  extractDroppedFilesWithMeta,
  isIgnoredPresetMetadataFile,
  MAX_DROPPED_PRESET_FILES,
} from "../services/presetDropReader";
import {
  PORTRAIT_SCOPES,
  PRESET_SCOPE_META,
  SCENE_SCOPES,
  detectChangedScopes,
  enforceChildSafeOnRecipe,
  extractPresetPayloadFromRecipe,
  inferPresetKindFromScopes,
  isLikelyPresetV2File,
  isRecipeUnretouched,
  parsePresetV2Json,
} from "../services/presetStack";
import {
  createNeutralRecipe,
  createPresetThumbnail,
  encodePresetShareCode,
  localizePresetName,
  normalizeRecipe,
  parsePresetShareCode,
  parseRecipeBundle,
} from "../services/recipes";
import {
  buildGitHubSubmitUrl,
  decodePc2ShareCodeOffline,
  encodePc2ShareCode,
  isPortraitCraftDeepLink,
} from "../services/shareCodeV2";
import { isLikelyXmpPreset, parseXmpToPresetV2 } from "../services/xmpPresetImporter";
import { CommunityPlazaView } from "./CommunityPlazaView";
import { classifyPresetTier } from "./EditWorkbench";
import { PresetImportDiagnosticsCard } from "./PresetImportDiagnosticsCard";
import { PresetMigrationDialog } from "./PresetMigrationDialog";
import type {
  ActivePresetSlot,
  PresetBatchImportResponse,
  PresetConfig,
  PresetKind,
  PresetScope,
  PresetStackState,
  PresetV2,
  PresetV2CreatePayload,
  WorkbenchRecipe,
} from "../types/api";

type PresetPanelTab = "classic" | PresetKind | "community";

function normalizeOfflineLegacyRecipe(raw: unknown, baseRecipe: WorkbenchRecipe): WorkbenchRecipe {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("无效的旧版配方结构。");
  }
  const neutral = createNeutralRecipe(baseRecipe);
  const obj = raw as Partial<WorkbenchRecipe>;
  const normalized = normalizeRecipe({
    ...neutral,
    ...obj,
    preset: typeof obj.preset === "string" && obj.preset.trim() ? obj.preset : neutral.preset,
    strength_overrides: {
      ...neutral.strength_overrides,
      ...(obj.strength_overrides && typeof obj.strength_overrides === "object"
        ? obj.strength_overrides
        : {}),
    },
    adjustments: {
      ...neutral.adjustments,
      ...(obj.adjustments && typeof obj.adjustments === "object" ? obj.adjustments : {}),
    },
  });
  return enforceChildSafeOnRecipe(normalized, normalized.preset === "child_safe");
}

const CLASSIC_TIER_ORDER = [
  "商业婚纱",
  "影棚韩系",
  "外景清新",
  "胶片氛围",
  "真实自然",
  "护童",
] as const;

const MAX_IMPORT_BYTES = 64_000_000;
const COMMERCIAL_IMPORT_ACCEPT =
  ".pcpreset,.zip,.xmp,.lrtemplate,.dng,.acv,.amp,.cube,.3dl,.look,.costyle,.copreset,.drx,.json,application/json,application/zip,application/rdf+xml,text/xml";

interface CommunityPanelBridge {
  activeTrialId: string | null;
  activeTrialName: string;
  onStartTrial: (entryId: string, preset: PresetV2) => void;
  onCancelTrial: () => void;
  onInstalledPreset: (preset: PresetV2) => void;
  onOpenInstallPreview?: (request: {
    deep_link?: string;
    code?: string;
    url?: string;
    expected_sha256?: string;
  }) => Promise<boolean | void>;
}

interface PresetStackPanelProps {
  recipe: WorkbenchRecipe;
  stack: PresetStackState;
  presetsV2: PresetV2[];
  classicPresets?: PresetConfig[];
  activeClassicPreset?: string;
  onSelectClassicPreset?: (name: string) => void;
  libraryRoot?: string;
  presetThumbnails?: Record<string, string>;
  previewImage?: string;
  onApplyPresetV2: (preset: PresetV2) => void;
  onApplyPresetsV2Batch?: (presets: PresetV2[]) => void;
  onSetSlotStrength: (slotKind: "portrait" | "scene", strength: number) => void;
  onToggleSlotEnabled: (slotKind: "portrait" | "scene", enabled: boolean) => void;
  onResetSlot: (slotKind: "portrait" | "scene") => void;
  onClearSlot: (slotKind: "portrait" | "scene") => void;
  onPresetsChanged: (next: PresetV2[], libraryRoot?: string) => void;
  onApplyLegacyRecipe: (recipe: WorkbenchRecipe, label?: string) => void;
  onActiveTabChange?: (tab: PresetKind) => void;
  community?: CommunityPanelBridge;
}

const ORIGIN_BADGES: Partial<Record<PresetV2["origin"]["source"], string>> = {
  lightroom_xmp: "LR",
  lightroom_lrtemplate: "LR",
  lightroom_dng: "DNG",
  capture_one: "C1",
  photoshop_acv: "PS",
  davinci_lut: "LUT",
  davinci_drx: "DRX",
  hald_clut: "色卡",
  image_pair_infer: "反推",
  screenshot_ocr: "参数映射",
  legacy_v1: "旧版",
  community: "社区",
};

function SlotStatusCard({
  slotKind,
  label,
  slot,
  onSetStrength,
  onToggleEnabled,
  onReset,
  onClear,
}: {
  slotKind: "portrait" | "scene";
  label: string;
  slot: ActivePresetSlot | null;
  onSetStrength: (value: number) => void;
  onToggleEnabled: (enabled: boolean) => void;
  onReset: () => void;
  onClear: () => void;
}) {
  const Icon = slotKind === "portrait" ? User : Palette;
  const pct = slot ? Math.round(slot.strength * 100) : 100;

  return (
    <div
      className={`preset-slot-card ${slot ? "is-filled" : "is-empty"} ${slot && !slot.enabled ? "is-muted" : ""}`}
      data-slot-kind={slotKind}
    >
      <div className="preset-slot-header">
        <span className="preset-slot-title">
          <Icon size={13} aria-hidden="true" />
          <span className="preset-slot-role">{label}</span>
          <strong className="preset-slot-name">
            {slot ? slot.name : "未叠加"}
          </strong>
          {slot?.modified && (
            <span className="preset-slot-badge is-modified" title="真实参数已手工微调，继续调节强度将保留您的手工增量">
              已微调
            </span>
          )}
          {slot?.childSafe && (
            <span className="preset-slot-badge is-child-safe" title="已启用护童锁：禁用美型液化并限制磨皮美白上限">
              护童锁
            </span>
          )}
        </span>
        {slot && (
          <span className="preset-slot-actions">
            <button
              type="button"
              className="preset-slot-icon-btn"
              title={slot.enabled ? "临时关闭该槽位效果" : "重新启用该槽位效果"}
              aria-label={`${slot.enabled ? "关闭" : "启用"}${label}`}
              aria-pressed={slot.enabled}
              onClick={() => onToggleEnabled(!slot.enabled)}
            >
              {slot.enabled ? <Eye size={13} /> : <EyeOff size={13} />}
            </button>
            {slot.modified && (
              <button
                type="button"
                className="preset-slot-icon-btn"
                title="清除手工微调，还原至预设当前强度"
                aria-label={`复位${label}`}
                onClick={onReset}
              >
                <RotateCcw size={13} />
              </button>
            )}
            <button
              type="button"
              className="preset-slot-icon-btn"
              title={`清空${label}（仅还原该域参数，不影响另一槽位）`}
              aria-label={`清空${label}`}
              onClick={onClear}
            >
              <X size={13} />
            </button>
          </span>
        )}
      </div>

      {slot && (
        <div className="preset-slot-strength-row">
          <span className="preset-slot-strength-label">强度</span>
          <input
            type="range"
            className="preset-slot-range"
            aria-label={`${label}强度`}
            min={0}
            max={150}
            step={5}
            value={pct}
            disabled={!slot.enabled}
            onChange={(event) => onSetStrength(Number(event.target.value) / 100)}
          />
          <span className="preset-slot-strength-value tnum">{pct}%</span>
        </div>
      )}
    </div>
  );
}

export function PresetStackPanel({
  recipe,
  stack,
  presetsV2,
  classicPresets,
  activeClassicPreset,
  onSelectClassicPreset,
  libraryRoot,
  previewImage,
  onApplyPresetV2,
  onApplyPresetsV2Batch,
  onSetSlotStrength,
  onToggleSlotEnabled,
  onResetSlot,
  onClearSlot,
  onPresetsChanged,
  onApplyLegacyRecipe,
  onActiveTabChange,
  community,
}: PresetStackPanelProps) {
  const hasClassicPresets = Boolean(classicPresets && classicPresets.length > 0 && onSelectClassicPreset);
  const [activeTab, setActiveTab] = useState<PresetPanelTab>(
    hasClassicPresets ? "classic" : "portrait",
  );
  const [query, setQuery] = useState("");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});

  const [saveOpen, setSaveOpen] = useState(false);
  const [saveKind, setSaveKind] = useState<PresetKind>("portrait");
  const [saveName, setSaveName] = useState("");
  const [saveCategory, setSaveCategory] = useState("自定义");
  const [saveTagsText, setSaveTagsText] = useState("");
  const [saveScopes, setSaveScopes] = useState<PresetScope[]>(["portrait.skin"]);
  const [saving, setSaving] = useState(false);

  const [importing, setImporting] = useState(false);
  const [mutating, setMutating] = useState(false);
  const [draggingOver, setDraggingOver] = useState(false);
  const [rescanning, setRescanning] = useState(false);
  const [shareCodeOpen, setShareCodeOpen] = useState(false);
  const [shareCodeText, setShareCodeText] = useState("");
  const [deleteId, setDeleteId] = useState("");
  const [renameId, setRenameId] = useState("");
  const [renameText, setRenameText] = useState("");
  const [lastImportResult, setLastImportResult] = useState<PresetBatchImportResponse | null>(null);
  const [migrationOpen, setMigrationOpen] = useState(false);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const presetsV2Ref = useRef(presetsV2);
  presetsV2Ref.current = presetsV2;

  const busy = saving || importing || rescanning || mutating;
  const busyRef = useRef(false);
  const acquireBusy = (setter: (value: boolean) => void): boolean => {
    if (busyRef.current) return false;
    busyRef.current = true;
    setter(true);
    return true;
  };
  const releaseBusy = (setter: (value: boolean) => void): void => {
    busyRef.current = false;
    setter(false);
  };

  const countsByKind = useMemo(() => {
    const counts: Record<PresetKind, number> = { portrait: 0, scene: 0, combo: 0, modifier: 0 };
    for (const item of presetsV2) counts[item.kind] += 1;
    return counts;
  }, [presetsV2]);

  const tabItems = useMemo(
    () => (
      activeTab === "classic" || activeTab === "community"
        ? []
        : presetsV2.filter((item) => item.kind === activeTab)
    ),
    [presetsV2, activeTab],
  );

  const visibleItems = useMemo(() => {
    const q = query.trim().toLocaleLowerCase();
    return tabItems.filter((item) => {
      if (favoritesOnly && !item.favorite) return false;
      if (!q) return true;
      const hay = `${item.name} ${item.category} ${item.description} ${item.tags.join(" ")}`.toLocaleLowerCase();
      return hay.includes(q);
    });
  }, [tabItems, favoritesOnly, query]);

  const groupedV2Items = useMemo(() => {
    const map = new Map<string, PresetV2[]>();
    for (const item of visibleItems) {
      const group = item.category?.trim() || "未分组";
      const list = map.get(group);
      if (list) list.push(item);
      else map.set(group, [item]);
    }
    return [...map.entries()];
  }, [visibleItems]);

  const groupedClassicPresets = useMemo(() => {
    if (!classicPresets?.length) return [];
    const q = query.trim().toLocaleLowerCase();
    const map = new Map<string, PresetConfig[]>();
    for (const preset of classicPresets) {
      const title = localizePresetName(preset.name, preset.display_name);
      const tier = classifyPresetTier(preset);
      if (q) {
        const hay = `${title} ${preset.name} ${tier.label} ${preset.description || ""}`.toLocaleLowerCase();
        if (!hay.includes(q)) continue;
      }
      const list = map.get(tier.label);
      if (list) list.push(preset);
      else map.set(tier.label, [preset]);
    }
    const ordered: Array<[string, PresetConfig[]]> = [];
    for (const label of CLASSIC_TIER_ORDER) {
      const list = map.get(label);
      if (list?.length) {
        ordered.push([label, list]);
        map.delete(label);
      }
    }
    for (const entry of map.entries()) {
      ordered.push(entry);
    }
    return ordered;
  }, [classicPresets, query]);

  const userPresets = useMemo(
    () => presetsV2.filter((item) => !item.builtin),
    [presetsV2],
  );

  const presetMap = useMemo(
    () => new Map<string, PresetV2>(presetsV2.map((item) => [item.id, item])),
    [presetsV2],
  );

  function switchTab(next: PresetPanelTab) {
    setActiveTab(next);
    if (next === "portrait" || next === "scene" || next === "combo" || next === "modifier") {
      onActiveTabChange?.(next);
    }
  }

  function toggleGroupCollapsed(groupKey: string) {
    setCollapsedGroups((prev) => ({ ...prev, [groupKey]: !prev[groupKey] }));
  }

  function openSaveDrawer() {
    const detected = detectChangedScopes(recipe);
    const fallbackKind: PresetKind =
      activeTab === "portrait" || activeTab === "scene" || activeTab === "combo" || activeTab === "modifier"
        ? activeTab
        : "combo";
    const preferredKind: PresetKind = activeTab === "modifier"
      ? "modifier"
      : (detected.length ? inferPresetKindFromScopes(detected) : fallbackKind);
    const allowedSet = new Set<PresetScope>(
      preferredKind === "portrait"
        ? PORTRAIT_SCOPES
        : preferredKind === "scene"
          ? SCENE_SCOPES
          : [...PORTRAIT_SCOPES, ...SCENE_SCOPES],
    );
    const filtered = detected.filter((s) => allowedSet.has(s));
    setSaveKind(preferredKind);
    setSaveScopes(
      filtered.length
        ? filtered
        : preferredKind === "scene"
          ? ["scene.tone_color"]
          : ["portrait.skin"],
    );
    setSaveName("");
    setSaveCategory(
      preferredKind === "portrait"
        ? "我的人物预设"
        : preferredKind === "scene"
          ? "我的场景色彩"
          : preferredKind === "combo"
            ? "我的组合预设"
            : "专项微调",
    );
    setSaveTagsText("");
    setSaveOpen(true);
    setError("");
    setStatus("");
  }

  function handleChangeSaveKind(nextKind: PresetKind) {
    setSaveKind(nextKind);
    const detected = detectChangedScopes(recipe);
    if (nextKind === "portrait") {
      const kept = detected.filter((s) => s.startsWith("portrait."));
      setSaveScopes(kept.length ? kept : ["portrait.skin"]);
    } else if (nextKind === "scene") {
      const kept = detected.filter((s) => s.startsWith("scene."));
      setSaveScopes(kept.length ? kept : ["scene.tone_color"]);
    } else if (nextKind === "combo") {
      setSaveScopes(detected.length ? detected : ["portrait.skin", "scene.tone_color"]);
    } else {
      setSaveScopes(detected.length ? [detected[0]] : ["portrait.makeup"]);
    }
  }

  function toggleSaveScope(scope: PresetScope) {
    setSaveScopes((prev) =>
      prev.includes(scope)
        ? prev.filter((item) => item !== scope)
        : [...prev, scope],
    );
  }

  async function saveNewPreset() {
    const title = saveName.trim();
    if (!title || !saveScopes.length || !acquireBusy(setSaving)) return;
    setError("");
    setStatus("");
    try {
      let thumbnail: string | undefined;
      if (previewImage) {
        try {
          thumbnail = await createPresetThumbnail(previewImage);
        } catch {
          thumbnail = undefined;
        }
      }
      const tags = saveTagsText
        .split(/[,，\s]+/)
        .map((t) => t.trim())
        .filter(Boolean)
        .slice(0, 10);
      const payloadData = extractPresetPayloadFromRecipe(recipe, saveScopes);
      const scopesMatchExact = (a: readonly PresetScope[], b: readonly PresetScope[]) =>
        a.length === b.length && a.every((sc) => b.includes(sc));
      const savedPortraitScopes = saveScopes.filter((sc) => sc.startsWith("portrait."));
      const savedSceneScopes = saveScopes.filter((sc) => sc.startsWith("scene."));
      const canRefPortrait = Boolean(
        saveKind === "combo" &&
          stack.portrait &&
          stack.portrait.enabled &&
          !stack.portrait.modified &&
          savedPortraitScopes.length > 0 &&
          scopesMatchExact(savedPortraitScopes, stack.portrait.scopes),
      );
      const canRefScene = Boolean(
        saveKind === "combo" &&
          stack.scene &&
          stack.scene.enabled &&
          !stack.scene.modified &&
          savedSceneScopes.length > 0 &&
          scopesMatchExact(savedSceneScopes, stack.scene.scopes),
      );
      const requestBody: PresetV2CreatePayload = {
        kind: saveKind,
        name: title,
        category: saveCategory.trim() || "自定义",
        tags,
        description: `包含 ${saveScopes.length} 个白盒可微调板块。`,
        origin: {
          source: "native",
          fidelity_note: "100% 白盒参数，支持自由叠加与微调",
        },
        scopes: saveScopes,
        child_safe: saveScopes.some((sc) => sc.startsWith("portrait.")) && recipe.preset === "child_safe",
        payload: payloadData,
        ...(canRefPortrait || canRefScene
          ? {
              combo_refs: {
                portrait_id: canRefPortrait ? stack.portrait!.presetId : null,
                portrait_strength: canRefPortrait ? stack.portrait!.strength : 1.0,
                scene_id: canRefScene ? stack.scene!.presetId : null,
                scene_strength: canRefScene ? stack.scene!.strength : 1.0,
              },
            }
          : {}),
        ...(thumbnail ? { thumbnail } : {}),
      };

      let created: PresetV2;
      try {
        created = await createPresetV2(requestBody);
      } catch (saveErr) {
        // Never swallow explicit backend 4xx/5xx validation or child-safe errors as offline fallback!
        if (saveErr instanceof ApiHttpError) {
          throw saveErr;
        }
        // Only fall back to in-memory preset when the local backend is unreachable (offline mode)
        const now = new Date().toISOString();
        created = {
          schema: "portrait-craft.preset",
          version: 2,
          id: `user:${saveKind}:${Date.now().toString(36)}`,
          kind: saveKind,
          name: title,
          category: requestBody.category || "自定义",
          tags,
          description: requestBody.description || "",
          builtin: false,
          favorite: false,
          author: { name: "Local Studio", license: "CC0-1.0" },
          origin: requestBody.origin || { source: "native" },
          scopes: saveScopes,
          default_strength: 1.0,
          child_safe: requestBody.child_safe ?? false,
          payload: payloadData,
          combo_refs: requestBody.combo_refs ?? null,
          thumbnail: thumbnail ?? null,
          created_at: now,
          updated_at: now,
        };
      }

      onPresetsChanged([...presetsV2Ref.current, created]);
      setSaveOpen(false);
      switchTab(created.kind);
      setStatus(`已保存开放预设「${created.name}」（共 ${created.scopes.length} 个板块），可随时叠加使用。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "保存开放预设失败。");
    } finally {
      releaseBusy(setSaving);
    }
  }

  async function importFiles(files: File[], extraTruncatedCount = 0) {
    if (!acquireBusy(setImporting)) return;
    setError("");
    setStatus("");
    setLastImportResult(null);

    const filteredFiles = files.filter((file) => !isIgnoredPresetMetadataFile(file));
    const localTruncated = Math.max(0, filteredFiles.length - MAX_DROPPED_PRESET_FILES);
    const totalTruncated = localTruncated + Math.max(0, extraTruncatedCount);
    const trimmedFiles = filteredFiles.slice(0, MAX_DROPPED_PRESET_FILES);
    const validFiles: File[] = [];
    const preErrors: Array<{ filename: string; error: string }> = [];

    if (totalTruncated > 0) {
      preErrors.push({
        filename: `超出单次导入上限 (${totalTruncated} 个文件未导入)`,
        error: `单次最多导入 ${MAX_DROPPED_PRESET_FILES} 个文件，已跳过其余 ${totalTruncated} 个文件，请分批导入。`,
      });
    }

    for (const file of trimmedFiles) {
      if (file.size > MAX_IMPORT_BYTES) {
        preErrors.push({ filename: file.name, error: "文件超出 64 MB 体积安全限制。" });
      } else {
        validFiles.push(file);
      }
    }

    try {
      let batchResult: PresetBatchImportResponse | null = null;

      if (validFiles.length > 0) {
        try {
          // Primary path: unified backend commercial preset importer (LR/PS/DaVinci/C1/ZIP/LUT/native)
          batchResult = await importCommercialPresetsV2(validFiles);
        } catch (importErr) {
          // Never swallow explicit backend 4xx/5xx validation/security errors!
          if (importErr instanceof ApiHttpError) {
            throw importErr;
          }
          // Offline fallback: handle `.pcpreset`, `.xmp`, and legacy `.json` locally in browser
          const offlinePresets: PresetV2[] = [];
          const offlineReports: PresetBatchImportResponse["reports"] = [];
          const offlineErrors: PresetBatchImportResponse["errors"] = [];

          for (const file of validFiles) {
            try {
              const lower = file.name.toLocaleLowerCase();
              const isBackendOnly =
                lower.endsWith(".zip") ||
                lower.endsWith(".lrtemplate") ||
                lower.endsWith(".dng") ||
                lower.endsWith(".acv") ||
                lower.endsWith(".amp") ||
                lower.endsWith(".cube") ||
                lower.endsWith(".3dl") ||
                lower.endsWith(".look") ||
                lower.endsWith(".costyle") ||
                lower.endsWith(".copreset") ||
                lower.endsWith(".drx");
              if (isBackendOnly) {
                offlineErrors.push({
                  filename: file.name,
                  error: "本地引擎当前离线，请等待引擎启动后再导入该商业格式预设。",
                });
                continue;
              }
              const rawText = await file.text();
              if (isLikelyPresetV2File(rawText, file.name)) {
                const parsed = parsePresetV2Json(rawText);
                const now = new Date().toISOString();
                const offlineItem: PresetV2 = {
                  ...parsed,
                  id: `user:${parsed.kind}:${Date.now().toString(36)}_${offlinePresets.length}`,
                  builtin: false,
                  created_at: now,
                  updated_at: now,
                };
                offlinePresets.push(offlineItem);
                offlineReports.push({
                  filename: file.name,
                  detected_format: "portrait_craft_v2",
                  preset_id: offlineItem.id,
                  preset_name: offlineItem.name,
                  kind: offlineItem.kind,
                  mapped_count: offlineItem.scopes.length,
                  approximate_count: 0,
                  skipped_count: 0,
                  mapped_fields: [...offlineItem.scopes],
                  approximate_fields: [],
                  skipped_fields: [],
                  warnings: ["当前处于离线模式，预设暂存于内存。"],
                  fidelity_summary: `原生预设离线解析（${offlineItem.scopes.length} 个板块）`,
                  diagnostics: [],
                });
              } else if (isLikelyXmpPreset(rawText, file.name)) {
                const parsedXmp = parseXmpToPresetV2(rawText, file.name);
                const now = new Date().toISOString();
                const offlineItem: PresetV2 = {
                  schema: "portrait-craft.preset",
                  version: 2,
                  id: `user:scene:${Date.now().toString(36)}_${offlinePresets.length}`,
                  kind: "scene",
                  name: parsedXmp.payload.name,
                  category: parsedXmp.payload.category || "Lightroom 导入",
                  tags: parsedXmp.payload.tags || ["Lightroom", "XMP"],
                  description: parsedXmp.payload.description || "",
                  builtin: false,
                  favorite: false,
                  author: { name: "Local Studio", license: "CC0-1.0" },
                  origin: parsedXmp.payload.origin || { source: "lightroom_xmp" },
                  scopes: parsedXmp.payload.scopes,
                  default_strength: 1.0,
                  child_safe: false,
                  payload: parsedXmp.payload.payload,
                  created_at: now,
                  updated_at: now,
                };
                offlinePresets.push(offlineItem);
                offlineReports.push({
                  filename: file.name,
                  detected_format: "lightroom_xmp",
                  preset_id: offlineItem.id,
                  preset_name: offlineItem.name,
                  kind: "scene",
                  mapped_count: parsedXmp.mappedFields.length,
                  approximate_count: 0,
                  skipped_count: 0,
                  mapped_fields: parsedXmp.mappedFields,
                  approximate_fields: [],
                  skipped_fields: [],
                  warnings: ["当前处于离线模式，预设暂存于内存。"],
                  fidelity_summary: `已映射 ${parsedXmp.mappedFields.length} 项真实滑块参数`,
                  diagnostics: [],
                });
              } else {
                const legacyEntries = parseRecipeBundle(rawText);
                for (const entry of legacyEntries) {
                  const validated = normalizeOfflineLegacyRecipe(entry.recipe, recipe);
                  const scopes = detectChangedScopes(validated);
                  const finalScopes = scopes.length ? scopes : (["portrait.skin", "scene.tone_color"] as PresetScope[]);
                  const now = new Date().toISOString();
                  const offlineItem: PresetV2 = {
                    schema: "portrait-craft.preset",
                    version: 2,
                    id: `user:combo:${Date.now().toString(36)}_${offlinePresets.length}`,
                    kind: inferPresetKindFromScopes(finalScopes),
                    name: entry.name,
                    category: entry.category || "旧版导入",
                    tags: ["旧版导入"],
                    description: "离线解析的旧版 v1 配方。",
                    builtin: false,
                    favorite: false,
                    author: { name: "Local Studio", license: "CC0-1.0" },
                    origin: { source: "legacy_v1", imported_at: now, source_filename: file.name.slice(0, 160) },
                    scopes: finalScopes,
                    default_strength: 1.0,
                    child_safe: validated.preset === "child_safe",
                    payload: extractPresetPayloadFromRecipe(validated, finalScopes),
                    thumbnail: entry.thumbnail ?? null,
                    created_at: now,
                    updated_at: now,
                  };
                  offlinePresets.push(offlineItem);
                  offlineReports.push({
                    filename: file.name,
                    detected_format: "portrait_craft_v1",
                    preset_id: offlineItem.id,
                    preset_name: offlineItem.name,
                    kind: offlineItem.kind,
                    mapped_count: finalScopes.length,
                    approximate_count: 0,
                    skipped_count: 0,
                    mapped_fields: finalScopes,
                    approximate_fields: [],
                    skipped_fields: [],
                    warnings: [],
                    fidelity_summary: `旧版 v1 配方离线解析（${finalScopes.length} 个板块）`,
                    diagnostics: [],
                  });
                }
              }
            } catch (localErr) {
              offlineErrors.push({
                filename: file.name,
                error: localErr instanceof Error ? localErr.message : "格式无效",
              });
            }
          }

          batchResult = {
            imported_count: offlinePresets.length,
            imported_luts: 0,
            failed_count: offlineErrors.length,
            presets: offlinePresets,
            reports: offlineReports,
            errors: offlineErrors,
          };
        }
      }

      const finalResult: PresetBatchImportResponse = {
        imported_count: batchResult?.imported_count ?? 0,
        imported_luts: batchResult?.imported_luts ?? 0,
        failed_count: (batchResult?.failed_count ?? 0) + preErrors.length,
        presets: batchResult?.presets ?? [],
        reports: batchResult?.reports ?? [],
        errors: [...preErrors, ...(batchResult?.errors ?? [])],
      };

      setLastImportResult(finalResult);

      if (finalResult.imported_luts > 0 && typeof window !== "undefined") {
        window.dispatchEvent(new Event("portrait-craft:luts-changed"));
      }

      if (finalResult.presets.length > 0) {
        const mergedMap = new Map(presetsV2Ref.current.map((item) => [item.id, item]));
        for (const item of finalResult.presets) mergedMap.set(item.id, item);
        onPresetsChanged([...mergedMap.values()]);
        switchTab(finalResult.presets[0].kind);
        if (finalResult.presets.length === 1) {
          onApplyPresetV2(finalResult.presets[0]);
        }
        const truncationNote =
          totalTruncated > 0
            ? `（单次最多导入 ${MAX_DROPPED_PRESET_FILES} 个文件，已跳过其余 ${totalTruncated} 个，请分批导入）`
            : "";
        setStatus(
          `已导入 ${finalResult.presets.length} 个开放预设${
            finalResult.imported_luts > 0 ? `（含 ${finalResult.imported_luts} 个 3D LUT）` : ""
          }${truncationNote}。` +
            (finalResult.presets.length === 1
              ? `已叠加应用「${finalResult.presets[0].name}」，右侧真实滑块可直接手工微调。`
              : "点击下方诊断报告可查看逐项映射详情或一键套用。"),
        );
      }

      if (finalResult.errors.length > 0 && finalResult.presets.length === 0) {
        setError(`导入未成功（${finalResult.errors.length} 项失败）：${finalResult.errors[0].error}`);
      } else if (finalResult.presets.length === 0 && finalResult.reports.length === 0) {
        setError("未识别到可导入的预设文件。");
      }
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "商业预设导入失败。");
    } finally {
      releaseBusy(setImporting);
      if (fileInputRef.current) fileInputRef.current.value = "";
      if (folderInputRef.current) folderInputRef.current.value = "";
    }
  }

  async function handleRescan() {
    if (!acquireBusy(setRescanning)) return;
    setError("");
    setStatus("");
    try {
      const res = await rescanPresetsV2();
      onPresetsChanged(res.presets, res.library_root);
      setStatus(`已重新扫描本地开放预设目录，共加载 ${res.count} 个预设。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "扫描本地预设目录失败。");
    } finally {
      releaseBusy(setRescanning);
    }
  }

  function downloadSinglePreset(item: PresetV2) {
    const blob = new Blob([JSON.stringify(item, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${item.name.replace(/[<>:"/\\|?*]/g, "_").slice(0, 64)}.pcpreset`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus(`已导出开放预设文件「${item.name}.pcpreset」。`);
  }

  async function downloadPack(ids: string[], packTitle: string) {
    if (!ids.length || !acquireBusy(setMutating)) return;
    setError("");
    try {
      const blob = await exportPresetPackV2(ids, packTitle);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${packTitle.replace(/[<>:"/\\|?*]/g, "_").slice(0, 64)}.pcpack.zip`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setStatus(`已导出便携预设包（共 ${ids.length} 个预设，含伴生 LUT）。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "打包导出失败。");
    } finally {
      releaseBusy(setMutating);
    }
  }

  async function handleToggleFavorite(item: PresetV2) {
    if (item.builtin || !acquireBusy(setMutating)) return;
    try {
      const updated = await updatePresetV2(item.id, { favorite: !item.favorite });
      onPresetsChanged(presetsV2Ref.current.map((entry) => (entry.id === item.id ? updated : entry)));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "更新收藏状态失败。");
    } finally {
      releaseBusy(setMutating);
    }
  }

  async function handleRename(item: PresetV2) {
    const nextName = renameText.trim();
    if (!nextName || item.builtin || !acquireBusy(setMutating)) return;
    setError("");
    try {
      const updated = await updatePresetV2(item.id, { name: nextName });
      onPresetsChanged(presetsV2Ref.current.map((entry) => (entry.id === item.id ? updated : entry)));
      setRenameId("");
      setRenameText("");
      setStatus(`已重命名为「${updated.name}」。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "重命名失败。");
    } finally {
      releaseBusy(setMutating);
    }
  }

  async function handleDuplicate(item: PresetV2) {
    if (!acquireBusy(setMutating)) return;
    setError("");
    setStatus("");
    try {
      const copyName = `${item.name.slice(0, 54)} 副本`;
      const created = await createPresetV2({
        kind: item.kind,
        name: copyName,
        category: item.builtin ? "自定义副本" : item.category,
        tags: item.tags,
        description: item.description,
        origin: {
          source: "native",
          fidelity_note: `复制自「${item.name}」`,
        },
        scopes: item.scopes,
        default_strength: item.default_strength,
        child_safe: item.child_safe,
        role_profiles: item.role_profiles ?? null,
        payload: item.payload,
        combo_refs: item.combo_refs ?? null,
        thumbnail: item.thumbnail ?? null,
      });
      onPresetsChanged([...presetsV2Ref.current, created]);
      setStatus(`已复制预设为可编辑副本「${created.name}」。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "复制预设失败。");
    } finally {
      releaseBusy(setMutating);
    }
  }

  async function handleDelete(item: PresetV2) {
    if (!acquireBusy(setMutating)) return;
    try {
      await deletePresetV2(item.id);
      onPresetsChanged(presetsV2Ref.current.filter((entry) => entry.id !== item.id));
      setDeleteId("");
      setStatus(`已删除本地预设「${item.name}」，原图不受影响。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "删除预设失败。");
    } finally {
      releaseBusy(setMutating);
    }
  }

  async function handleShareToCommunity(item: PresetV2) {
    if (!acquireBusy(setMutating)) return;
    setError("");
    setStatus("");
    try {
      let code = "";
      let submitUrl = "";
      try {
        const bundle = await encodePresetShareCodeV2({ preset_id: item.id });
        code = bundle.share_code;
        submitUrl = bundle.github_submit_url || buildGitHubSubmitUrl(item, code);
      } catch {
        code = await encodePc2ShareCode(item);
        submitUrl = buildGitHubSubmitUrl(item, code);
      }
      let copied = false;
      if (navigator.clipboard?.writeText) {
        copied = await navigator.clipboard.writeText(code).then(() => true).catch(() => false);
      }
      if (isTauri()) {
        await invoke("open_external_url", { url: submitUrl }).catch(() => {
          window.open(submitUrl, "_blank", "noopener,noreferrer");
        });
      } else if (typeof window !== "undefined") {
        window.open(submitUrl, "_blank", "noopener,noreferrer");
      }
      setStatus(
        `已脱敏生成「${item.name}」的 PC2 分享码（${code.length} 字符，已剥离本机路径与画笔），${copied ? "已复制并打开社区投稿页" : "已打开社区投稿页（剪贴板不可用，请从投稿页复制）"}。`,
      );
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "生成社区脱敏分享码失败。");
    } finally {
      releaseBusy(setMutating);
    }
  }

  async function handleImportShareCode() {
    const raw = shareCodeText.trim();
    if (!raw || !acquireBusy(setImporting)) return;
    setError("");
    setStatus("");
    try {
      // Prefer safety confirmation preview dialog for PC2- / portraitcraft:// / PC1- / https:// when available
      const isDeepLink = isPortraitCraftDeepLink(raw);
      const hasShareCode = raw.includes("PC2-") || raw.includes("PC1-");
      const isHttpsUrl = /^https:\/\//i.test(raw);
      if (
        community?.onOpenInstallPreview &&
        (isDeepLink || hasShareCode || isHttpsUrl)
      ) {
        const opened = await community.onOpenInstallPreview(
          isDeepLink ? { deep_link: raw } : hasShareCode ? { code: raw } : { url: raw },
        );
        if (opened === false) {
          setError("无法解析该分享码或安装链接，请核对内容是否完整。");
          return;
        }
        setShareCodeText("");
        setShareCodeOpen(false);
        setStatus("已打开安全安装预览确认框，请核对将改动的板块后确认入库。");
        return;
      }

      if (raw.includes("PC2-")) {
        const offlineReq = await decodePc2ShareCodeOffline(raw);
        const created = await createPresetV2(offlineReq);
        onPresetsChanged([...presetsV2Ref.current, created]);
        onApplyPresetV2(created);
        setShareCodeText("");
        setShareCodeOpen(false);
        setStatus(`已解析 PC2 分享码并叠加应用「${created.name}」。`);
        return;
      }

      const entry = parsePresetShareCode(raw);
      const validated = await validateRecipe(entry.recipe);
      const scopes = detectChangedScopes(validated);
      const finalScopes = scopes.length ? scopes : (["portrait.skin", "scene.tone_color"] as PresetScope[]);
      const created = await createPresetV2({
        kind: inferPresetKindFromScopes(finalScopes),
        name: entry.name,
        category: entry.category || "社区分享",
        tags: ["分享码"],
        origin: { source: "community", imported_at: new Date().toISOString() },
        scopes: finalScopes,
        child_safe: validated.preset === "child_safe",
        payload: extractPresetPayloadFromRecipe(validated, finalScopes),
      });
      onPresetsChanged([...presetsV2Ref.current, created]);
      onApplyPresetV2(created);
      setShareCodeText("");
      setShareCodeOpen(false);
      setStatus(`已解析分享码并叠加应用「${created.name}」。`);
    } catch (problem) {
      // Fallback: apply directly when local backend is offline
      if (problem instanceof ApiHttpError) {
        setError(problem.message);
        return;
      }
      try {
        const entry = parsePresetShareCode(raw);
        const validated = normalizeOfflineLegacyRecipe(entry.recipe, recipe);
        onApplyLegacyRecipe(validated, `分享码：${entry.name}`);
        setShareCodeText("");
        setShareCodeOpen(false);
        setStatus(`当前离线，已直接应用分享码「${entry.name}」。`);
      } catch {
        setError(problem instanceof Error ? problem.message : "分享码无效或校验失败。");
      }
    } finally {
      releaseBusy(setImporting);
    }
  }

  async function handleCopyShareCode() {
    setError("");
    try {
      if (!navigator.clipboard?.writeText) {
        setError("当前环境不支持自动写入剪贴板，请导出 .pcpreset 文件分享。");
        return;
      }
      const activeName = [stack.portrait?.name, stack.scene?.name].filter(Boolean).join(" + ") || recipe.preset;
      const detectedScopes = detectChangedScopes(recipe);
      const finalScopes = detectedScopes.length
        ? detectedScopes
        : (["portrait.skin", "scene.tone_color"] as PresetScope[]);
      const inferredKind = inferPresetKindFromScopes(finalScopes);
      let code: string;
      try {
        code = await encodePc2ShareCode({
          kind: inferredKind,
          name: activeName,
          category: "社区分享",
          description: `包含 ${finalScopes.length} 个白盒板块`,
          tags: ["社区分享"],
          author: { name: "Local Studio", license: "CC0-1.0" },
          scopes: finalScopes,
          default_strength: 1.0,
          child_safe: recipe.preset === "child_safe",
          role_profiles: null,
          combo_refs: null,
          payload: extractPresetPayloadFromRecipe(recipe, finalScopes),
        });
      } catch {
        code = encodePresetShareCode({ name: activeName, category: "商业精修", recipe });
      }
      await navigator.clipboard.writeText(code);
      setStatus(`已复制当前叠层配方「${activeName}」的 ${code.slice(0, 3)} 压缩分享码（${code.length} 字符）。`);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "无法复制分享码。");
    }
  }

  const availableScopesForSave = useMemo(() => {
    if (saveKind === "portrait") return PRESET_SCOPE_META.filter((m) => m.slot === "portrait");
    if (saveKind === "scene") return PRESET_SCOPE_META.filter((m) => m.slot === "scene");
    return PRESET_SCOPE_META;
  }, [saveKind]);

  const navTabs = useMemo<Array<{ key: PresetPanelTab; label: string }>>(() => {
    const list: Array<{ key: PresetPanelTab; label: string }> = [];
    if (hasClassicPresets) {
      list.push({ key: "classic", label: "经典" });
    }
    list.push(
      { key: "portrait", label: "人物" },
      { key: "scene", label: "场景" },
      { key: "combo", label: "组合" },
    );
    if (countsByKind.modifier > 0) {
      list.push({ key: "modifier", label: "微调" });
    }
    if (community) {
      list.push({ key: "community", label: "社区" });
    }
    return list;
  }, [hasClassicPresets, countsByKind.modifier, community]);

  useEffect(() => {
    if (navTabs.length > 0 && !navTabs.some((tab) => tab.key === activeTab)) {
      const fallbackTab = navTabs.find((tab) => tab.key === "portrait")?.key ?? navTabs[0].key;
      switchTab(fallbackTab);
    }
  }, [activeTab, navTabs]);

  const hasAnyActiveSlot = Boolean(stack.portrait || stack.scene);
  const recipeUnretouched = useMemo(() => isRecipeUnretouched(recipe), [recipe]);
  const isSearching = query.trim().length > 0;

  return (
    <div
      className={`preset-stack-panel ${draggingOver ? "is-drop-active" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        setDraggingOver(true);
      }}
      onDragLeave={() => setDraggingOver(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDraggingOver(false);
        if (busyRef.current) return;
        void extractDroppedFilesWithMeta(event.dataTransfer).then(({ files: dropped, truncatedCount }) => {
          if ((dropped.length || truncatedCount > 0) && !busyRef.current) {
            void importFiles(dropped, truncatedCount);
          }
        });
      }}
    >
      {/* 统一精简顶部 Tab 栏（参考像素蛋糕：单行切换，无多层嵌套） */}
      <div className="preset-tabs-bar" role="tablist" aria-label="风格预设分类">
        {navTabs.map((tab) => (
          <button
            key={tab.key}
            type="button"
            role="tab"
            aria-selected={activeTab === tab.key}
            className={`preset-tab-btn ${activeTab === tab.key ? "is-active" : ""}`}
            onClick={() => switchTab(tab.key)}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* 仅在已叠加槽位时展示紧凑强度控制条，未叠加时不占空间 */}
      {hasAnyActiveSlot && (
        <div className="preset-slot-stack" role="region" aria-label="可叠加预设槽位">
          {stack.portrait && (
            <SlotStatusCard
              slotKind="portrait"
              label="人物预设"
              slot={stack.portrait}
              onSetStrength={(val) => onSetSlotStrength("portrait", val)}
              onToggleEnabled={(en) => onToggleSlotEnabled("portrait", en)}
              onReset={() => onResetSlot("portrait")}
              onClear={() => onClearSlot("portrait")}
            />
          )}
          {stack.scene && (
            <SlotStatusCard
              slotKind="scene"
              label="场景色彩"
              slot={stack.scene}
              onSetStrength={(val) => onSetSlotStrength("scene", val)}
              onToggleEnabled={(en) => onToggleSlotEnabled("scene", en)}
              onReset={() => onResetSlot("scene")}
              onClear={() => onClearSlot("scene")}
            />
          )}
        </div>
      )}

      {/* 正在免安装试看社区预设时的防污染提示横幅 */}
      {community?.activeTrialId && (
        <div className="community-trial-banner" role="status">
          <span>
            <Eye size={12} aria-hidden="true" /> 正在试看「{community.activeTrialName}」（未入库）
          </span>
          <button
            type="button"
            className="link-btn"
            onClick={() => community.onCancelTrial()}
          >
            退出试看
          </button>
        </div>
      )}

      {activeTab === "community" && community ? (
        <CommunityPlazaView
          activeTrialId={community.activeTrialId}
          onStartTrial={community.onStartTrial}
          onCancelTrial={community.onCancelTrial}
          onInstalledPreset={(installed) => {
            community.onInstalledPreset(installed);
            switchTab(installed.kind);
          }}
        />
      ) : (
      <>
      {/* 极简搜索行 */}
      <div className="preset-search-row">
        <div className="preset-search-box">
          <Search size={12} className="preset-search-icon" aria-hidden="true" />
          <input
            type="search"
            aria-label="搜索预设"
            placeholder="搜索预设名称…"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        {activeTab !== "classic" && (
          <button
            type="button"
            className={`preset-v2-fav-filter ${favoritesOnly ? "active" : ""}`}
            title="仅显示已收藏"
            aria-label="仅显示已收藏"
            aria-pressed={favoritesOnly}
            onClick={() => setFavoritesOnly((prev) => !prev)}
          >
            <Star size={12} fill={favoritesOnly ? "currentColor" : "none"} />
          </button>
        )}
      </div>

      {/* 单列文字列表（像素蛋糕式分组目录，无图片卡片噪音） */}
      {activeTab === "classic" && hasClassicPresets ? (
        <div className="preset-text-list" role="group" aria-label="经典人像预设列表">
          {groupedClassicPresets.map(([groupName, groupItems]) => {
            const groupKey = `classic:${groupName}`;
            const isCollapsed = !isSearching && Boolean(collapsedGroups[groupKey]);
            return (
              <div key={groupKey} className="preset-group">
                <button
                  type="button"
                  className="preset-group-head"
                  aria-expanded={!isCollapsed}
                  onClick={() => toggleGroupCollapsed(groupKey)}
                >
                  {isCollapsed ? (
                    <ChevronRight size={12} aria-hidden="true" />
                  ) : (
                    <ChevronDown size={12} aria-hidden="true" />
                  )}
                  <span className="preset-group-title">{groupName}</span>
                  <small className="preset-group-count tnum">{groupItems.length}</small>
                </button>
                {!isCollapsed && (
                  <div className="preset-group-rows">
                    {groupItems.map((preset) => {
                      const title = localizePresetName(preset.name, preset.display_name);
                      const isCurrent =
                        !recipeUnretouched &&
                        (activeClassicPreset ?? recipe.preset) === preset.name &&
                        !hasAnyActiveSlot;
                      return (
                        <div key={preset.name} className={`preset-list-row ${isCurrent ? "is-active" : ""}`}>
                          <button
                            type="button"
                            className="preset-list-trigger"
                            aria-pressed={isCurrent}
                            title={`${title} · ${preset.description}`}
                            onClick={() => onSelectClassicPreset?.(preset.name)}
                          >
                            <span className="preset-list-check" aria-hidden="true">
                              {isCurrent ? <Check size={12} /> : null}
                            </span>
                            <span className="preset-list-name">{title}</span>
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
          {!groupedClassicPresets.length && (
            <div className="empty-muted preset-v2-empty">未找到匹配的经典预设。</div>
          )}
        </div>
      ) : (
        <div className="preset-text-list" role="group" aria-label="开放预设列表">
          {groupedV2Items.map(([groupName, groupItems]) => {
            const groupKey = `${activeTab}:${groupName}`;
            const isCollapsed = !isSearching && Boolean(collapsedGroups[groupKey]);
            return (
              <div key={groupKey} className="preset-group">
                <button
                  type="button"
                  className="preset-group-head"
                  aria-expanded={!isCollapsed}
                  onClick={() => toggleGroupCollapsed(groupKey)}
                >
                  {isCollapsed ? (
                    <ChevronRight size={12} aria-hidden="true" />
                  ) : (
                    <ChevronDown size={12} aria-hidden="true" />
                  )}
                  <span className="preset-group-title">{groupName}</span>
                  <small className="preset-group-count tnum">{groupItems.length}</small>
                </button>
                {!isCollapsed && (
                  <div className="preset-group-rows">
                    {groupItems.map((item) => {
                      let isComboCurrent = false;
                      if (item.kind === "combo") {
                        const hasPortraitScope = item.scopes.some((sc) => sc.startsWith("portrait."));
                        const hasSceneScope = item.scopes.some((sc) => sc.startsWith("scene."));
                        const expectedPortraitId =
                          item.combo_refs?.portrait_id ?? (hasPortraitScope ? item.id : null);
                        const expectedSceneId =
                          item.combo_refs?.scene_id ?? (hasSceneScope ? item.id : null);
                        isComboCurrent =
                          (expectedPortraitId !== null || expectedSceneId !== null) &&
                          (expectedPortraitId === null || stack.portrait?.presetId === expectedPortraitId) &&
                          (expectedSceneId === null || stack.scene?.presetId === expectedSceneId);
                      }
                      const isCurrent =
                        (item.kind === "portrait" && stack.portrait?.presetId === item.id) ||
                        (item.kind === "scene" && stack.scene?.presetId === item.id) ||
                        isComboCurrent;
                      const originBadge = ORIGIN_BADGES[item.origin.source];
                      const isInlineEditing = !item.builtin && (deleteId === item.id || renameId === item.id);

                      return (
                        <div key={item.id} className={`preset-list-row ${isCurrent ? "is-active" : ""}`}>
                          {!item.builtin && renameId === item.id ? (
                            <form
                              className="preset-v2-inline-rename"
                              onSubmit={(event) => {
                                event.preventDefault();
                                void handleRename(item);
                              }}
                            >
                              <input
                                aria-label="重命名预设"
                                value={renameText}
                                maxLength={60}
                                disabled={busy}
                                onChange={(event) => setRenameText(event.target.value)}
                              />
                              <button type="submit" className="link-btn" disabled={busy || !renameText.trim()}>存</button>
                              <button type="button" className="link-btn" disabled={busy} onClick={() => setRenameId("")}>×</button>
                            </form>
                          ) : !item.builtin && deleteId === item.id ? (
                            <div className="preset-list-confirm">
                              <span className="preset-list-name">删除「{item.name}」？</span>
                              <button type="button" className="link-btn text-warn" disabled={busy} onClick={() => void handleDelete(item)}>
                                确认删
                              </button>
                              <button type="button" className="link-btn" disabled={busy} onClick={() => setDeleteId("")}>
                                取消
                              </button>
                            </div>
                          ) : (
                            <>
                              <button
                                type="button"
                                className="preset-list-trigger"
                                aria-pressed={isCurrent}
                                title={`${item.name} · ${item.description || item.category}`}
                                onClick={() => onApplyPresetV2(item)}
                              >
                                <span className="preset-list-check" aria-hidden="true">
                                  {isCurrent ? <Check size={12} /> : null}
                                </span>
                                <span className="preset-list-name">{item.name}</span>
                                {(originBadge || !item.builtin) && (
                                  <span className="preset-list-tag">{originBadge || "自定义"}</span>
                                )}
                              </button>
                              {!isInlineEditing && (
                                <div className={`preset-list-actions ${item.favorite ? "has-fav" : ""}`}>
                                  {!item.builtin && (
                                    <button
                                      type="button"
                                      className={`preset-v2-mini-btn ${item.favorite ? "active is-pinned" : ""}`}
                                      title={item.favorite ? "取消收藏" : "收藏"}
                                      disabled={busy}
                                      onClick={() => void handleToggleFavorite(item)}
                                    >
                                      <Star size={11} fill={item.favorite ? "currentColor" : "none"} />
                                    </button>
                                  )}
                                  {!item.builtin && (
                                    <button
                                      type="button"
                                      className="preset-v2-mini-btn"
                                      title="重命名预设"
                                      disabled={busy}
                                      onClick={() => {
                                        setDeleteId("");
                                        setRenameId(item.id);
                                        setRenameText(item.name);
                                      }}
                                    >
                                      <Pencil size={11} />
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    className="preset-v2-mini-btn"
                                    title={item.builtin ? "复制内置预设为可编辑副本" : "复制预设"}
                                    disabled={busy}
                                    onClick={() => void handleDuplicate(item)}
                                  >
                                    <Copy size={11} />
                                  </button>
                                  <button
                                    type="button"
                                    className="preset-v2-mini-btn"
                                    title="导出为 .pcpreset 文件"
                                    onClick={() => downloadSinglePreset(item)}
                                  >
                                    <Download size={11} />
                                  </button>
                                  {!item.builtin && (
                                    <button
                                      type="button"
                                      className="preset-v2-mini-btn"
                                      title="一键脱敏分享到社区广场"
                                      disabled={busy}
                                      onClick={() => void handleShareToCommunity(item)}
                                    >
                                      <Share2 size={11} />
                                    </button>
                                  )}
                                  {!item.builtin && (
                                    <button
                                      type="button"
                                      className="preset-v2-mini-btn"
                                      title="删除本地预设"
                                      disabled={busy}
                                      onClick={() => {
                                        setRenameId("");
                                        setDeleteId(item.id);
                                      }}
                                    >
                                      <Trash2 size={11} />
                                    </button>
                                  )}
                                </div>
                              )}
                            </>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
          {!groupedV2Items.length && (
            <div className="empty-muted preset-v2-empty">
              {activeTab === "modifier"
                ? "暂无专项微调预设，点击下方「保存预设」即可创建。"
                : "暂无匹配预设，可点击下方导入或直接拖入预设文件 / ZIP。"}
            </div>
          )}
        </div>
      )}

      {/* 精简底部操作条（单行 3 键） */}
      <div className="preset-footer-bar">
        <button
          type="button"
          className="preset-footer-btn"
          disabled={busy}
          onClick={openSaveDrawer}
        >
          <Plus size={12} aria-hidden="true" /> 保存预设
        </button>
        <button
          type="button"
          className="preset-footer-btn"
          disabled={busy}
          title="支持 Lightroom、Photoshop、达芬奇、Capture One、.pcpreset 与 .zip 压缩包"
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={12} aria-hidden="true" /> {importing ? "导入中…" : "导入预设 / ZIP"}
        </button>
        <button
          type="button"
          className="preset-footer-btn"
          disabled={busy}
          title="批量导入整个商业预设文件夹（支持直接拖拽到列表）"
          aria-label="导入预设文件夹"
          onClick={() => folderInputRef.current?.click()}
        >
          <FolderUp size={12} aria-hidden="true" /> 文件夹
        </button>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept={COMMERCIAL_IMPORT_ACCEPT}
        multiple
        hidden
        onChange={(event) => {
          if (event.target.files?.length) void importFiles([...event.target.files]);
        }}
      />
      <input
        ref={folderInputRef}
        type="file"
        multiple
        hidden
        {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
        onChange={(event) => {
          if (event.target.files?.length) void importFiles([...event.target.files]);
        }}
      />

      {lastImportResult && (
        <PresetImportDiagnosticsCard
          result={lastImportResult}
          presetMap={presetMap}
          onApplyPreset={onApplyPresetV2}
          onDismiss={() => setLastImportResult(null)}
        />
      )}

      {/* 勾选板块保存抽屉 */}
      {saveOpen && (
        <form
          className="preset-editor preset-v2-save-form"
          onSubmit={(event) => {
            event.preventDefault();
            void saveNewPreset();
          }}
        >
          <div className="preset-v2-save-head">
            <strong>保存预设（勾选要写入的板块）</strong>
            <button type="button" className="link-btn" onClick={() => setSaveOpen(false)}>取消</button>
          </div>
          <div className="preset-v2-save-kind-row" role="group" aria-label="预设保存类型">
            {([
              ["portrait", "人物预设"],
              ["scene", "场景色彩"],
              ["combo", "组合预设"],
              ["modifier", "专项微调"],
            ] as const).map(([kind, label]) => (
              <button
                key={kind}
                type="button"
                className={`preset-kind-pill ${saveKind === kind ? "active" : ""}`}
                aria-pressed={saveKind === kind}
                onClick={() => handleChangeSaveKind(kind)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="input-row">
            <input
              aria-label="新预设名称"
              placeholder="预设名称（如：新娘冷白肌 / 胶片绿调）"
              value={saveName}
              maxLength={60}
              disabled={saving}
              onChange={(event) => setSaveName(event.target.value)}
            />
            <button
              type="submit"
              className="btn btn-secondary"
              disabled={!saveName.trim() || !saveScopes.length || saving}
            >
              {saving ? "保存中…" : "保存"}
            </button>
          </div>
          <div className="preset-v2-save-meta">
            <input
              aria-label="预设分组"
              placeholder="分组名称"
              value={saveCategory}
              maxLength={40}
              disabled={saving}
              onChange={(event) => setSaveCategory(event.target.value)}
            />
            <input
              aria-label="预设标签"
              placeholder="标签（空格或逗号分隔）"
              value={saveTagsText}
              maxLength={80}
              disabled={saving}
              onChange={(event) => setSaveTagsText(event.target.value)}
            />
          </div>
          <div className="preset-scope-checklist" role="group" aria-label="勾选保存的参数板块">
            {availableScopesForSave.map((item) => {
              const checked = saveScopes.includes(item.scope);
              return (
                <label key={item.scope} className={`preset-scope-item ${checked ? "is-checked" : ""}`} title={item.hint}>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleSaveScope(item.scope)}
                  />
                  <span>{item.label}</span>
                </label>
              );
            })}
          </div>
        </form>
      )}

      {/* 收纳次要管理操作：迁移像素蛋糕 / 分享码 / 目录 / 导出 */}
      <details className="preset-transfer-drawer preset-manage-drawer">
        <summary>更多管理 · 迁移像素蛋糕 / 分享码 / 导出</summary>
        <div className="preset-transfer-body">
          <button
            type="button"
            className="btn btn-glass btn-xs preset-migration-entry-btn"
            disabled={busy}
            title="合法零逆向迁移像素蛋糕、美图云修、醒图、达芬奇等封闭预设：色卡 1:1 克隆 + LUT 白盒拆解 + 双图反推 + 参数映射"
            onClick={() => setMigrationOpen(true)}
          >
            <Wand2 size={12} aria-hidden="true" />
            <span>迁移像素蛋糕 / 其他软件预设</span>
          </button>
          {libraryRoot && (
            <div className="preset-root-hint" title={libraryRoot}>
              本地开放库：{libraryRoot}
            </div>
          )}
          <div className="preset-actions">
            <button type="button" className="link-btn" disabled={busy} onClick={() => void handleRescan()}>
              <FolderSync size={11} aria-hidden="true" /> {rescanning ? "扫描中…" : "重新扫描目录"}
            </button>
            <button
              type="button"
              className="link-btn"
              disabled={busy || !userPresets.length}
              onClick={() => void downloadPack(userPresets.map((p) => p.id), "portrait-craft-user-pack")}
            >
              导出全部预设包 (.zip)
            </button>
            <button
              type="button"
              className="link-btn"
              disabled={busy}
              onClick={() => {
                setShareCodeOpen((prev) => !prev);
                setError("");
              }}
            >
              分享码导入
            </button>
            <button type="button" className="link-btn" disabled={busy} onClick={() => void handleCopyShareCode()}>
              复制当前分享码
            </button>
          </div>
          {shareCodeOpen && (
            <form
              className="preset-editor"
              onSubmit={(event) => {
                event.preventDefault();
                void handleImportShareCode();
              }}
            >
              <div className="input-row">
                <input
                  aria-label="预设分享码"
                  placeholder="粘贴 PC2-/PC1- 分享码、官网链接或 portraitcraft:// 深度链接"
                  value={shareCodeText}
                  disabled={importing}
                  onChange={(event) => setShareCodeText(event.target.value)}
                />
                <button type="submit" className="btn btn-secondary" disabled={!shareCodeText.trim() || importing}>
                  解析导入
                </button>
              </div>
            </form>
          )}
        </div>
      </details>

      {status && <div role="status" className="preset-status">{status}</div>}
      {error && <div role="alert" className="text-warn">{error}</div>}
      </>
      )}

      <PresetMigrationDialog
        open={migrationOpen}
        onClose={() => setMigrationOpen(false)}
        onTrialPreset={community?.onStartTrial}
        onCancelTrial={community?.onCancelTrial}
        onPresetsImported={(created, applyImmediately) => {
          if (!created.length) return;
          const byId = new Map(presetsV2Ref.current.map((item) => [item.id, item]));
          for (const item of created) {
            byId.set(item.id, item);
          }
          onPresetsChanged([...byId.values()]);
          const last = created[created.length - 1];
          if (last) {
            switchTab(last.kind);
          }
          if (applyImmediately) {
            if (onApplyPresetsV2Batch) {
              onApplyPresetsV2Batch(created);
            } else {
              for (const preset of created) {
                onApplyPresetV2(preset);
              }
            }
          }
          setStatus(
            `已迁移入库 ${created.length} 个白盒预设（${created.map((p) => p.name).join(" + ")}）${applyImmediately ? "并立即叠加套用" : ""}。`,
          );
        }}
      />
    </div>
  );
}

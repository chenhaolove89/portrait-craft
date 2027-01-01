import { historyMessage, type HistoryLabel } from "../i18n/history";
import { renderHistoryLabel } from "../i18n/history";
import { tr, locale } from "../i18n";
import { classicDescription } from "../services/presetText";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Check, Copy, RotateCcw, Sparkles, Undo2, Upload } from "lucide-react";
import { resolveLocalBrushToolActive } from "../services/local";
import type { LocalBrushSyncState } from "../services/local";
import {
  isRecipeUnretouched,
  isSceneDomainNeutral,
  neutralizeUntouchedPortraitScopes,
  resetScopesToNeutral,
  SCENE_SCOPES,
} from "../services/presetStack";
import { createNeutralRecipe, localizePresetName } from "../services/recipes";
import type { AutoPilotScope } from "../services/useAutoPilot";
import type { VirtualCopy } from "../services/virtualCopies";
import type { EditHistoryEntry } from "../services/workspace";
import type { DodgeBurnEditorState } from "./DodgeBurnCanvas";
import { DEFAULT_FREQ_SEP_STATE } from "./FrequencySeparationCanvas";
import type { FrequencySeparationEditorState } from "./FrequencySeparationCanvas";
import type { LiquifyEditorState } from "./LiquifyCanvas";
import type { LocalEditorState } from "./LocalBrushControls";
import { LutLibrary } from "./LutLibrary";
import type { ManualRepairActions } from "./ManualRepairControls";
import { OpticalSlider } from "./OpticalSlider";
import { BrushFramingPanel } from "./workbench/BrushFramingPanel";
import { DarkroomHistogram } from "./workbench/DarkroomHistogram";
import { DarkroomTonePanel } from "./workbench/DarkroomTonePanel";
import type { DarkroomColorScope } from "./workbench/DarkroomTonePanel";
import { ExportSettings } from "./workbench/ExportSettings";
import { AiAdjustmentPanel } from "./workbench/AiAdjustmentPanel";
import { GenerativeStudioPanel } from "./workbench/GenerativeStudioPanel";
import { allowExperimentalGenerativeUi } from "../services/edition";
import {
  computeCategoryDirtyMap,
  INSPECTOR_CATEGORIES,
  InspectorCategoryRail,
} from "./workbench/InspectorCategoryRail";
import type { InspectorCategoryKey } from "./workbench/InspectorCategoryRail";
import { PortraitRetouchSections } from "./workbench/PortraitRetouchSections";
import { VirtualCopiesStrip } from "./workbench/VirtualCopiesStrip";
import type {
  AccelerationStatus,
  ColorAdjustments,
  EditSettings,
  FaceDiagnostic,
  FaceRegion,
  Framing,
  FrequencySeparationSettings,
  Hue,
  LensProfileMatch,
  PhotoExifSummary,
  PresetConfig,
  RgbHistogram256,
  WorkbenchRecipe,
} from "../types/api";

export { ExportSettings };
export type { InspectorCategoryKey };

type ColorSubTab = "tone" | "regions" | "lutMatch";
type PresetTierFilter = "all" | "flagship" | "studio" | "outdoor" | "film" | "natural" | "child";

function getPresetTitle(preset?: PresetConfig | null, fallbackName?: string): string {
  if (!preset) return localizePresetName(fallbackName, fallbackName);
  return localizePresetName(preset.name, preset.display_name);
}

/** Ensures sibling AI tool panels never share identical React keys across tab/photo switches. */
export function buildGenerativePanelKeys(
  inputPath?: string,
  cleanupId?: string | null,
  virtualCopyId?: string,
): { quick: string; cleanup: string } {
  const scope = JSON.stringify([inputPath ?? null, cleanupId ?? null, virtualCopyId ?? null]);
  return {
    quick: `ai-quick:${scope}`,
    cleanup: `cleanup:${scope}`,
  };
}

const HUES: { key: Hue; label: string; color: string }[] = [
  { key: "red", get label() { return tr("editWorkbench.red"); }, color: "#d66864" },
  { key: "orange", get label() { return tr("editWorkbench.orange"); }, color: "#da9256" },
  { key: "yellow", get label() { return tr("editWorkbench.yellow"); }, color: "#d2ba55" },
  { key: "green", get label() { return tr("editWorkbench.green"); }, color: "#68b574" },
  { key: "aqua", get label() { return tr("editWorkbench.aqua"); }, color: "#52b4b4" },
  { key: "blue", get label() { return tr("editWorkbench.blue"); }, color: "#688fd8" },
  { key: "purple", get label() { return tr("editWorkbench.purple"); }, color: "#9c7bd2" },
  { key: "magenta", get label() { return tr("editWorkbench.magenta"); }, color: "#c974a4" },
];

const DEFAULT_LIQUIFY_STATE: LiquifyEditorState = {
  active: false,
  mode: "push",
  radius: 0.06,
  strength: 0.45,
  showFreezeMask: true,
};
const DEFAULT_DODGE_BURN_STATE: DodgeBurnEditorState = {
  active: false,
  mode: "dodge",
  range: "midtones",
  radius: 0.04,
  feather: 0.65,
  flow: 0.35,
  showOverlay: true,
};

export function classifyPresetTier(preset: PresetConfig): { id: Exclude<PresetTierFilter, "all">; label: string } {
  if (preset.name === "commercial_portrait" || preset.name === "bridal_luminous") {
    return { id: "flagship", label: tr("editWorkbench.bridal") };
  }
  if (preset.name === "child_safe") return { id: "child", label: tr("communityPlazaView.childSafe") };
  if (
    preset.name === "studio_portrait" ||
    preset.name === "korean_studio" ||
    preset.name === "cool_glow_portrait" ||
    preset.name === "vivid_portrait"
  ) {
    return { id: "studio", label: tr("editWorkbench.koreanStudio") };
  }
  if (
    preset.name === "japanese_airy" ||
    preset.name === "forest_fresh" ||
    preset.name === "backlit_warm"
  ) {
    return { id: "outdoor", label: tr("editWorkbench.freshOutdoors") };
  }
  if (
    preset.name === "film_editorial" ||
    preset.name === "vintage_hk" ||
    preset.name === "night_neon_portrait" ||
    preset.name === "monochrome_editorial"
  ) {
    return { id: "film", label: tr("editWorkbench.filmMood") };
  }
  return { id: "natural", label: tr("editWorkbench.natural") };
}

export interface EditWorkbenchProps {
  recipe: WorkbenchRecipe;
  presetDefaults: WorkbenchRecipe;
  presets: PresetConfig[];
  presetThumbnails?: Record<string, string>;
  presetThumbnailsLoading?: boolean;
  onSelectPreset: (name: string) => void;
  onChange: (recipe: WorkbenchRecipe, label?: HistoryLabel) => void;
  onReset: () => void;
  canUndo?: boolean;
  onUndo?: () => void;
  historyEntries: EditHistoryEntry[];
  historyIndex: number;
  onHistorySelect: (index: number) => void;
  presetLibraryControls: ReactNode;
  presetStackControls?: ReactNode;
  activeSlotSummary?: string;
  colorMatchControls: ReactNode;
  histogram?: number[];
  histogramRgb?: RgbHistogram256 | null;
  exif?: PhotoExifSummary | null;
  autoLensProfile?: LensProfileMatch | null;
  previewImage?: string;
  faceRegions: FaceRegion[];
  faceDiagnostics?: FaceDiagnostic[];
  bodyFaceIndices: Array<number | null>;
  bodyToneAvailable: boolean;
  selectedFace: number | null;
  geometryAvailable: boolean;
  onSelectFace: (faceIndex: number | null) => void;
  localEditorState: LocalEditorState;
  onLocalEditorState: (patch: Partial<LocalEditorState>) => void;
  onLocalSettings: (settings: EditSettings, label?: HistoryLabel) => void;
  manualRepair: ManualRepairActions;
  previewReady: boolean;
  clothingCoverage: number | null;
  clothingMaskAvailable: boolean;
  clothingModelAvailable?: boolean;
  onClothingPanelActive?: (active: boolean) => void;
  showClothingMask: boolean;
  onShowClothingMask: (visible: boolean) => void;
  onRequestSemanticMask?: () => void;
  syncAvailableCount: number;
  onOpenSync: () => void;
  onGoDelivery: () => void;
  brushFocusRequest?: number;
  wbEyedropperActive?: boolean;
  onToggleWbEyedropper?: () => void;
  autoPilotBusy?: boolean;
  autoPilotScope?: AutoPilotScope;
  onRunAutoPilot?: () => void;
  cropMode?: boolean;
  draftFraming?: Framing | null;
  onDraftFramingChange?: (framing: Framing) => void;
  onToggleCropMode?: () => void;
  liquifyState?: LiquifyEditorState;
  onLiquifyState?: (patch: Partial<LiquifyEditorState>) => void;
  onUndoLiquify?: () => void;
  onUndoFreeze?: () => void;
  onClearLiquify?: () => void;
  onClearFreeze?: () => void;
  dodgeBurnState?: DodgeBurnEditorState;
  onDodgeBurnState?: (patch: Partial<DodgeBurnEditorState>) => void;
  onUndoDodgeBurn?: () => void;
  onClearDodgeBurn?: () => void;
  freqSepState?: FrequencySeparationEditorState;
  onFreqSepState?: (patch: Partial<FrequencySeparationEditorState>) => void;
  onUpdateFreqSepConfig?: (patch: Partial<Pick<FrequencySeparationSettings, "method" | "split_radius" | "radius_px">>, label: string) => void;
  onUndoFreqSepLow?: () => void;
  onUndoFreqSepHigh?: () => void;
  onClearFreqSep?: () => void;
  acceleration?: AccelerationStatus | null;
  relightGizmoVisible?: boolean;
  onToggleRelightGizmo?: (visible: boolean) => void;
  onOpenModelCenter?: () => void;
  virtualCopies?: VirtualCopy[];
  activeVirtualCopyId?: string;
  onCreateVirtualCopy?: () => void;
  onSelectVirtualCopy?: (copyId: string) => void;
  onRenameVirtualCopy?: (copyId: string, name: string) => void;
  onDeleteVirtualCopy?: (copyId: string) => void;
  inputPath?: string;
  outputDir?: string;
  cleanupDisabled?: boolean;
  onNotice?: (message: string) => void;
}

export function EditWorkbench({
  recipe,
  presetDefaults,
  presets,
  onSelectPreset,
  onChange,
  onReset,
  canUndo,
  onUndo,
  historyEntries,
  historyIndex,
  onHistorySelect,
  presetLibraryControls,
  presetStackControls,
  activeSlotSummary,
  colorMatchControls,
  histogram,
  histogramRgb = null,
  exif = null,
  autoLensProfile = null,
  previewImage,
  faceRegions,
  faceDiagnostics = [],
  bodyFaceIndices,
  bodyToneAvailable,
  selectedFace,
  geometryAvailable,
  onSelectFace,
  localEditorState,
  onLocalEditorState,
  onLocalSettings,
  manualRepair,
  previewReady,
  clothingCoverage,
  clothingMaskAvailable,
  clothingModelAvailable = true,
  onClothingPanelActive,
  showClothingMask,
  onShowClothingMask,
  onRequestSemanticMask,
  syncAvailableCount,
  onOpenSync,
  onGoDelivery,
  brushFocusRequest = 0,
  wbEyedropperActive = false,
  onToggleWbEyedropper,
  autoPilotBusy = false,
  autoPilotScope,
  onRunAutoPilot,
  cropMode = false,
  draftFraming = null,
  onDraftFramingChange,
  onToggleCropMode,
  liquifyState = DEFAULT_LIQUIFY_STATE,
  onLiquifyState,
  onUndoLiquify,
  onUndoFreeze,
  onClearLiquify,
  onClearFreeze,
  dodgeBurnState = DEFAULT_DODGE_BURN_STATE,
  onDodgeBurnState,
  onUndoDodgeBurn,
  onClearDodgeBurn,
  freqSepState = DEFAULT_FREQ_SEP_STATE,
  onFreqSepState,
  onUpdateFreqSepConfig,
  onUndoFreqSepLow,
  onUndoFreqSepHigh,
  onClearFreqSep,
  acceleration = null,
  relightGizmoVisible = false,
  onToggleRelightGizmo,
  onOpenModelCenter,
  virtualCopies,
  activeVirtualCopyId,
  onCreateVirtualCopy,
  onSelectVirtualCopy,
  onRenameVirtualCopy,
  onDeleteVirtualCopy,
  inputPath,
  outputDir,
  cleanupDisabled,
  onNotice,
}: EditWorkbenchProps) {
  const [activeCategory, setActiveCategory] = useState<InspectorCategoryKey>("presets");
  const [tierFilter, setTierFilter] = useState<PresetTierFilter>("all");
  const [colorSubTab, setColorSubTab] = useState<ColorSubTab>("tone");
  const [scope, setScope] = useState<DarkroomColorScope>("color");
  const clothingDisabled = !clothingModelAvailable || (previewReady && clothingCoverage !== null && clothingCoverage < 0.001);
  const clothingPanelActive = activeCategory === "clothing" || (activeCategory === "color" && scope === "clothing");
  useEffect(() => {
    onClothingPanelActive?.(clothingPanelActive);
    return () => onClothingPanelActive?.(false);
  }, [clothingPanelActive, onClothingPanelActive]);
  const [hue, setHue] = useState<Hue>("blue");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (activeCategory === "color" && scope !== "color" && colorSubTab !== "lutMatch") {
      onRequestSemanticMask?.();
    }
  }, [activeCategory, colorSubTab, onRequestSemanticMask, scope]);

  const selectCategory = (next: InspectorCategoryKey) => {
    setActiveCategory(next);
    if (next !== "crop" && cropMode) {
      onToggleCropMode?.();
    }
    if (next !== "color") {
      if (wbEyedropperActive) {
        onToggleWbEyedropper?.();
      }
      if (relightGizmoVisible) {
        onToggleRelightGizmo?.(false);
      }
    }
    if (next !== "local") {
      if (manualRepair.state.tool) {
        manualRepair.onState({ tool: null });
      }
      if (localEditorState.colorRangePicker || localEditorState.brushRefine) {
        onLocalEditorState({ toolActive: false, brushRefine: false, colorRangePicker: false });
      }
      if (liquifyState.active) {
        onLiquifyState?.({ active: false });
      }
      if (dodgeBurnState.active) {
        onDodgeBurnState?.({ active: false });
      }
      if (freqSepState.active || freqSepState.soloView !== "composite") {
        onFreqSepState?.({ active: false, soloView: "composite" });
      }
    }
    if (scrollRef.current) {
      scrollRef.current.scrollTop = 0;
    }
  };

  const relightControlRef = useRef({ relightGizmoVisible, onToggleRelightGizmo });
  relightControlRef.current = { relightGizmoVisible, onToggleRelightGizmo };
  const lastBrushFocusRequestRef = useRef(0);
  const prevCropModeRef = useRef(false);

  useEffect(() => {
    if (brushFocusRequest <= lastBrushFocusRequestRef.current) return;
    lastBrushFocusRequestRef.current = brushFocusRequest;
    setActiveCategory("local");
    if (relightControlRef.current.relightGizmoVisible) {
      relightControlRef.current.onToggleRelightGizmo?.(false);
    }
    if (scrollRef.current) scrollRef.current.scrollTop = 0;
  }, [brushFocusRequest]);

  useEffect(() => {
    const enteringCrop = cropMode && !prevCropModeRef.current;
    prevCropModeRef.current = cropMode;
    if (!enteringCrop) return;
    setActiveCategory("crop");
    if (relightControlRef.current.relightGizmoVisible) {
      relightControlRef.current.onToggleRelightGizmo?.(false);
    }
  }, [cropMode]);

  const prevLocalSyncRef = useRef<LocalBrushSyncState>({
    inBrushTab: activeCategory === "local",
    layerId: localEditorState.layerId,
    repairTool: manualRepair.state.tool,
  });

  useEffect(() => {
    const prev = prevLocalSyncRef.current;
    const next = {
      inBrushTab: activeCategory === "local",
      layerId: localEditorState.layerId,
      repairTool:
        manualRepair.state.tool
        ?? (liquifyState.active ? "liquify" : null)
        ?? (dodgeBurnState.active ? "dodge_burn" : null)
        ?? (freqSepState.active ? "frequency_separation" : null)
        ?? (cropMode ? "crop" : null),
    };
    prevLocalSyncRef.current = next;
    const desired = resolveLocalBrushToolActive(prev, next, localEditorState.toolActive);
    if (desired !== undefined && desired !== localEditorState.toolActive) {
      onLocalEditorState({ toolActive: desired });
    }
  }, [
    activeCategory,
    cropMode,
    dodgeBurnState.active,
    freqSepState.active,
    liquifyState.active,
    localEditorState.layerId,
    localEditorState.toolActive,
    manualRepair.state.tool,
    onLocalEditorState,
  ]);

  const settings = recipe.adjustments;
  const filteredPresets = useMemo(
    () => presets.filter((preset) => tierFilter === "all" || classifyPresetTier(preset).id === tierFilter),
    [locale(), presets, tierFilter],
  );
  const activePresetMeta = presets.find((preset) => preset.name === recipe.preset);
  const unretouched = useMemo(() => isRecipeUnretouched(recipe), [recipe]);
  const effectivePresetDefaults = useMemo(() => {
    if (unretouched) return createNeutralRecipe(recipe);
    if (activeSlotSummary) return presetDefaults;
    let base = neutralizeUntouchedPortraitScopes(presetDefaults, recipe);
    if (isSceneDomainNeutral(recipe)) {
      base = resetScopesToNeutral(base, SCENE_SCOPES);
    }
    return base;
  }, [activeSlotSummary, presetDefaults, recipe, unretouched]);
  const defaultSettings = effectivePresetDefaults.adjustments;
  const color = settings[scope];
  const defaultColor = defaultSettings[scope];
  const band = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...color.hsl[hue] };
  const defaultBand = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...defaultColor.hsl[hue] };

  const isChildSafePreset = recipe.preset === "child_safe";
  const activePresetTitle =
    unretouched && !isChildSafePreset ? tr("centerViewport.original2") : getPresetTitle(activePresetMeta, recipe.preset);
  const canStepBack = canUndo ?? historyIndex > 0;
  const handleStepBack = () => {
    if (onUndo) {
      onUndo();
    } else if (historyIndex > 0) {
      onHistorySelect(historyIndex - 1);
    }
  };
  const activeCategoryMeta = INSPECTOR_CATEGORIES.find((c) => c.key === activeCategory) ?? INSPECTOR_CATEGORIES[0];

  const categoryDirtyMap = useMemo(
    () => computeCategoryDirtyMap(recipe, effectivePresetDefaults, { activeSlotSummary, showClothingMask }),
    [activeSlotSummary, effectivePresetDefaults, recipe, showClothingMask],
  );

  const updateColor = (partial: Partial<ColorAdjustments>, label: HistoryLabel = historyMessage("editWorkbench.color")) =>
    onChange({ ...recipe, adjustments: { ...settings, [scope]: { ...color, ...partial } } }, label);
  const updateFraming = (partial: Partial<Framing>, label: HistoryLabel = historyMessage("editWorkbench.framing")) => {
    if (cropMode && onDraftFramingChange) {
      onDraftFramingChange({ ...(draftFraming ?? settings.framing), ...partial });
      return;
    }
    onChange({ ...recipe, adjustments: { ...settings, framing: { ...settings.framing, ...partial } } }, label);
  };
  const updateBand = (key: keyof typeof band, value: number) =>
    updateColor({ hsl: { ...color.hsl, [hue]: { ...band, [key]: value } } }, `HSL ${hue} ${key}`);

  const sharedBrushFramingProps = {
    recipe,
    presetDefaults: effectivePresetDefaults,
    previewReady,
    faceCount: faceRegions.length,
    localEditorState,
    onLocalEditorState,
    onLocalSettings,
    manualRepair,
    cropMode,
    draftFraming,
    onDraftFramingChange,
    onToggleCropMode,
    liquifyState,
    onLiquifyState,
    onUndoLiquify,
    onUndoFreeze,
    onClearLiquify,
    onClearFreeze,
    dodgeBurnState,
    onDodgeBurnState,
    onUndoDodgeBurn,
    onClearDodgeBurn,
    freqSepState,
    onFreqSepState,
    onUpdateFreqSepConfig,
    onUndoFreqSepLow,
    onUndoFreqSepHigh,
    onClearFreqSep,
    onOpenCleanup: () => selectCategory("generative"),
    onChange,
    updateFraming,
    inputPath,
    activeVirtualCopyId,
    outputDir,
    onNotice,
  };

  const renderPresetList = () => (
    <>
      <div className="preset-tabs-bar" role="tablist" aria-label={tr("editWorkbench.filterPresetGroups")}>
        {([
          ["all", tr("aiModelCenterDialog.all")],
          ["flagship", tr("editWorkbench.bridal2")],
          ["studio", tr("editWorkbench.studio")],
          ["outdoor", tr("editWorkbench.outdoor")],
          ["film", tr("editWorkbench.film")],
          ["natural", tr("editWorkbench.natural2")],
          ["child", tr("communityPlazaView.childSafe")],
        ] as const).map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={tierFilter === key}
            className={`preset-tab-btn ${tierFilter === key ? "is-active" : ""}`}
            onClick={() => setTierFilter(key)}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="preset-text-list" role="group" aria-label={tr("editWorkbench.builtInPortraits")}>
        {filteredPresets.map((preset) => {
          const tier = classifyPresetTier(preset);
          const isCurrent = (!unretouched || isChildSafePreset) && recipe.preset === preset.name;
          const title = getPresetTitle(preset);
          return (
            <div key={preset.name} className={`preset-list-row ${isCurrent ? "is-active" : ""}`}>
              <button
                type="button"
                className="preset-list-trigger"
                aria-pressed={isCurrent}
                title={`${title} · ${classicDescription(preset)}`}
                onClick={() => onSelectPreset(preset.name)}
              >
                <span className="preset-list-check" aria-hidden="true">
                  {isCurrent ? <Check size={12} /> : null}
                </span>
                <span className="preset-list-name">{title}</span>
                {tierFilter === "all" && (
                  <span className="preset-list-sub">{tier.label}</span>
                )}
              </button>
            </div>
          );
        })}
      </div>
    </>
  );

  return (
    <section className="edit-workbench accordion-workbench has-icon-rail" data-preview-on-release aria-label={tr("editWorkbench.portraitControls")}>
      <div className="atelier-main-column">
        <div className="adjustments-head">
          <div className="section-header-row">
            <div className="inspector-heading-group">
              <h2 className="inspector-title">{activeCategoryMeta.title}</h2>
              <button
                type="button"
                className="preset-badge-pill"
                title={tr("editWorkbench.changeStylePreset")}
                onClick={() => selectCategory("presets")}
              >
                {activeSlotSummary || activePresetTitle}
              </button>
            </div>
            <div className="edit-history-actions">
              {onRunAutoPilot && (
                <button
                  type="button"
                  className="btn btn-glass btn-xs atelier-autopilot-btn"
                  disabled={autoPilotBusy}
                  title={tr("editWorkbench.analyzeExposureWhiteBalanceAndLighting")}
                  onClick={onRunAutoPilot}
                >
                  <Sparkles size={13} aria-hidden="true" />
                  {autoPilotBusy ? tr("editWorkbench.analyzing") : tr("editWorkbench.aiAuto")}
                </button>
              )}
              <button
                type="button"
                className="btn btn-glass btn-xs atelier-history-btn"
                disabled={!canStepBack}
                onClick={handleStepBack}
                title={tr("editWorkbench.undoLastEditCtrlZ")}
                aria-label={tr("editWorkbench.undoLastEdit")}
              >
                <Undo2 size={13} aria-hidden="true" />
                <span>{tr("editWorkbench.back")}</span>
              </button>
              <button
                type="button"
                className="btn btn-glass btn-xs atelier-history-btn"
                disabled={unretouched && !activeSlotSummary && !isChildSafePreset}
                onClick={onReset}
                title={tr("editWorkbench.resetEditsToTheOriginal")}
                aria-label={tr("editWorkbench.resetAll")}
              >
                <RotateCcw size={13} aria-hidden="true" />
                <span>{tr("cropStraightenOverlay.reset")}</span>
              </button>
            </div>
          </div>

          {historyEntries.length > 1 && (
            <select
              className="edit-history-select"
              aria-label={tr("editWorkbench.editHistory")}
              value={historyIndex}
              onChange={(event) => onHistorySelect(Number(event.target.value))}
            >
              {historyEntries.map((entry, index) => (
                <option key={entry.id} value={index}>{index + 1}. {renderHistoryLabel(entry)}</option>
              ))}
            </select>
          )}

          {virtualCopies && virtualCopies.length > 0 && onCreateVirtualCopy && onSelectVirtualCopy && (
            <VirtualCopiesStrip
              inputPath={inputPath}
              virtualCopies={virtualCopies}
              activeVirtualCopyId={activeVirtualCopyId}
              onCreateVirtualCopy={onCreateVirtualCopy}
              onSelectVirtualCopy={onSelectVirtualCopy}
              onRenameVirtualCopy={onRenameVirtualCopy}
              onDeleteVirtualCopy={onDeleteVirtualCopy}
            />
          )}
        </div>

        <div className="adjustments-content" ref={scrollRef}>
          {/* 1. 风格预设 */}
          <div className="inspector-category-pane workbench-preset" hidden={activeCategory !== "presets"}>
            {presetStackControls ? (
              presetStackControls
            ) : (
              <>
                {renderPresetList()}
                {presetLibraryControls}
              </>
            )}
          </div>

          {/* 2 / 3 / 5. 人像美化、精致妆容、服饰美化 */}
          <PortraitRetouchSections
            activeCategory={
              activeCategory === "portrait" ||
              activeCategory === "makeup" ||
              activeCategory === "clothing"
                ? activeCategory
                : "none"
            }
            recipe={recipe}
            presetDefaults={effectivePresetDefaults}
            onSelectPreset={onSelectPreset}
            onChange={onChange}
            previewImage={previewImage}
            previewReady={previewReady}
            faceRegions={faceRegions}
            faceDiagnostics={faceDiagnostics}
            bodyFaceIndices={bodyFaceIndices}
            bodyToneAvailable={bodyToneAvailable}
            selectedFace={selectedFace}
            geometryAvailable={geometryAvailable}
            onSelectFace={onSelectFace}
            clothingCoverage={clothingCoverage}
            clothingMaskAvailable={clothingMaskAvailable}
            clothingModelAvailable={clothingModelAvailable}
            showClothingMask={showClothingMask}
            onShowClothingMask={onShowClothingMask}
            onJumpClothingColor={() => {
              setScope("clothing");
              setColorSubTab("tone");
              selectCategory("color");
            }}
          />

          {/* 4. 色彩调色 */}
          <div className="inspector-category-pane" hidden={activeCategory !== "color"}>
            <div className="slider-stack">
              <DarkroomHistogram histogram={histogram} histogramRgb={histogramRgb} exif={exif} />

              <div className="atelier-subtabs" role="tablist" aria-label={tr("editWorkbench.colorCategories")}>
                {([
                  ["tone", tr("editWorkbench.lightAndColor")],
                  ["regions", tr("editWorkbench.hslColor")],
                  ["lutMatch", tr("editWorkbench.lutAndMatching")],
                ] as const).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    aria-selected={colorSubTab === key}
                    className={`atelier-subtab-btn ${colorSubTab === key ? "is-active" : ""}`}
                    onClick={() => setColorSubTab(key)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {(colorSubTab === "tone" || colorSubTab === "regions") && (
                <div className="edit-tabs edit-scopes" role="group" aria-label={tr("editWorkbench.targetRegion")}>
                  {(["color", "subject", "background", "clothing"] as const).map((name) => (
                    <button type="button" key={name} aria-pressed={scope === name} onClick={() => setScope(name)}>
                      {{ color: tr("editWorkbench.global"), subject: tr("editWorkbench.subject"), background: tr("editWorkbench.background"), clothing: tr("editWorkbench.clothing") }[name]}
                    </button>
                  ))}
                </div>
              )}

              {scope === "clothing" && (colorSubTab === "tone" || colorSubTab === "regions") && (
                <div className="semantic-clothing-controls">
                  <div className={`person-hint ${clothingCoverage !== null && clothingCoverage < 0.001 ? "text-warn" : ""}`} role="status">
                    {!clothingModelAvailable ? tr("editWorkbench.clothingModelUnavailable") : clothingCoverage === null
                      ? (previewReady ? tr("editWorkbench.clothingMaskUnavailable") : tr("editWorkbench.detectingClothing"))
                      : clothingCoverage < 0.001
                        ? tr("editWorkbench.noReliableClothingRegionDetected")
                        : tr("editWorkbench.clothingCovers", { value: (clothingCoverage * 100).toFixed(1) })}
                  </div>
                  <label className="geometry-toggle atelier-switch-row">
                    <span>{tr("editWorkbench.overlayClothingMask")}</span>
                    <input
                      type="checkbox"
                      aria-label={tr("editWorkbench.showClothingMask")}
                      disabled={!clothingMaskAvailable || clothingDisabled}
                      checked={showClothingMask}
                      onChange={(event) => onShowClothingMask(event.target.checked)}
                    />
                  </label>
                </div>
              )}

              <div hidden={colorSubTab !== "tone"}>
                <DarkroomTonePanel
                  recipe={recipe}
                  presetDefaults={effectivePresetDefaults}
                  scope={scope}
                  scopeDisabled={scope === "clothing" && clothingDisabled}
                  histogram={histogram}
                  previewReady={previewReady}
                  wbEyedropperActive={wbEyedropperActive}
                  onToggleWbEyedropper={onToggleWbEyedropper}
                  autoPilotBusy={autoPilotBusy}
                  onRunAutoPilot={onRunAutoPilot}
                  autoLensProfile={autoLensProfile}
                  inputPath={inputPath}
                  activeVirtualCopyId={activeVirtualCopyId}
                  cropMode={cropMode}
                  draftFraming={draftFraming}
                  onDraftFramingChange={onDraftFramingChange}
                  onNotice={onNotice}
                  acceleration={acceleration}
                  relightGizmoVisible={relightGizmoVisible}
                  onToggleRelightGizmo={onToggleRelightGizmo}
                  onOpenModelCenter={onOpenModelCenter}
                  onChange={onChange}
                  updateColor={updateColor}
                  updateFraming={updateFraming}
                />
              </div>

              <div hidden={colorSubTab !== "regions"}>
                <div className="slider-stack">
                  <div className="hue-swatches" role="group" aria-label={tr("editWorkbench.hslHueChannel")}>
                    {HUES.map(({ key, label, color: swatch }) => (
                      <button
                        key={key}
                        type="button"
                        aria-label={key}
                        title={label}
                        aria-pressed={key === hue}
                        style={{ backgroundColor: swatch }}
                        onClick={() => setHue(key)}
                      />
                    ))}
                  </div>
                  {(() => {
                    const hslDisabled = scope === "clothing" && clothingDisabled;
                    const hslCap = hslDisabled ? (clothingModelAvailable ? tr("editWorkbench.noClothing") : tr("editWorkbench.clothingModelNeeded")) : undefined;
                    const hslCapTitle = hslDisabled ? (clothingModelAvailable ? tr("editWorkbench.noClothingRegion") : tr("editWorkbench.clothingModelUnavailable")) : undefined;
                    return (
                      <>
                        <OpticalSlider
                          label={tr("colorGradingWheels.hue")}
                          min={-45}
                          max={45}
                          step={1}
                          scale={1}
                          disabled={hslDisabled}
                          capLabel={hslCap}
                          capTitle={hslCapTitle}
                          defaultValue={defaultBand.hue}
                          value={band.hue}
                          onChange={(value) => updateBand("hue", value)}
                        />
                        <OpticalSlider
                          label={tr("colorGradingWheels.saturation")}
                          min={-1}
                          max={1}
                          disabled={hslDisabled}
                          capLabel={hslCap}
                          capTitle={hslCapTitle}
                          defaultValue={defaultBand.saturation}
                          value={band.saturation}
                          onChange={(value) => updateBand("saturation", value)}
                        />
                        <OpticalSlider
                          label={tr("colorGradingWheels.luminance2")}
                          min={-1}
                          max={1}
                          disabled={hslDisabled}
                          capLabel={hslCap}
                          capTitle={hslCapTitle}
                          defaultValue={defaultBand.lightness}
                          value={band.lightness}
                          onChange={(value) => updateBand("lightness", value)}
                        />
                        <OpticalSlider
                          label={tr("editWorkbench.saturationLimit")}
                          min={0}
                          max={1}
                          disabled={hslDisabled}
                          capLabel={hslCap}
                          capTitle={hslCapTitle}
                          defaultValue={defaultBand.saturation_limit}
                          value={band.saturation_limit}
                          onChange={(value) => updateBand("saturation_limit", value)}
                        />
                      </>
                    );
                  })()}
                </div>
              </div>

              <div hidden={colorSubTab !== "lutMatch"}>
                <div className="slider-stack">
                  <LutLibrary
                    settings={settings.lut}
                    defaultSettings={defaultSettings.lut}
                    inputPath={inputPath}
                    activeVirtualCopyId={activeVirtualCopyId}
                    onChange={(lut, label) => onLocalSettings({ ...settings, lut }, label)}
                  />
                  <div className="edit-subdivider">{tr("colorMatchPanel.aiColorMatch")}</div>
                  {colorMatchControls}
                </div>
              </div>
            </div>
          </div>

          {/* 6. 局部精修 */}
          <div className="inspector-category-pane" hidden={activeCategory !== "local"}>
            <BrushFramingPanel section="local" {...sharedBrushFramingProps} />
          </div>

          {/* 7. 构图裁切与专业证件照 */}
          <div className="inspector-category-pane" hidden={activeCategory !== "crop"}>
            <BrushFramingPanel section="crop" {...sharedBrushFramingProps} />
          </div>

          <div className="inspector-category-pane" hidden={activeCategory !== "generative"}>
            {activeCategory === "generative" && (() => {
              const keys = buildGenerativePanelKeys(inputPath, settings.cleanup_id, activeVirtualCopyId);
              return (
                <>
                  <AiAdjustmentPanel
                    key={keys.quick}
                    autoPilotBusy={autoPilotBusy} autoPilotScope={autoPilotScope}
                    inputPath={inputPath} recipe={recipe} disabled={cleanupDisabled} onChange={onChange}
                  />
                  {allowExperimentalGenerativeUi() && (
                    <GenerativeStudioPanel
                      key={keys.cleanup}
                      inputPath={inputPath}
                      cleanupId={settings.cleanup_id}
                      disabled={cleanupDisabled}
                      onOpenModelCenter={onOpenModelCenter}
                      faceEdits={recipe.face_edits}
                      onApply={(id, edits) => {
                        onSelectFace(null);
                        onChange(
                          { ...recipe, face_edits: edits, adjustments: { ...settings, cleanup_id: id ?? undefined } },
                          id ? tr("editWorkbench.aiRemoval") : tr("editWorkbench.removeAiRemovalLayer"),
                        );
                      }}
                    />
                  )}
                </>
              );
            })()}
          </div>
        </div>

        <footer className="workbench-dock-footer">
          <button
            type="button"
            className="btn btn-glass"
            disabled={syncAvailableCount < 1}
            title={syncAvailableCount > 0 ? tr("editWorkbench.syncSettingsToOtherPhotos", { syncAvailableCount }) : tr("editWorkbench.selectMultipleFilmstripPhotosOrImport")}
            onClick={onOpenSync}
          >
            <Copy size={14} aria-hidden="true" /> {tr("app.syncSettings")}{syncAvailableCount > 0 ? ` (${syncAvailableCount})` : ""}
          </button>
          <button type="button" className="btn btn-primary" onClick={onGoDelivery}>
            <Upload size={14} aria-hidden="true" /> {tr("editWorkbench.exportPhotos")}
          </button>
        </footer>
      </div>

      <InspectorCategoryRail
        activeCategory={activeCategory}
        dirtyMap={categoryDirtyMap}
        onSelectCategory={selectCategory}
        onOpenModelCenter={onOpenModelCenter}
      />
    </section>
  );
}

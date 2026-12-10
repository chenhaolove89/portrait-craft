import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Copy,
  RotateCcw,
  Sparkles,
  Upload,
} from "lucide-react";
import { resolveLocalBrushToolActive } from "../services/local";
import type { LocalBrushSyncState } from "../services/local";
import { localizePresetName } from "../services/recipes";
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

type GradeTab = "tone" | "regions" | "lutMatch" | "brushFrame";
type PresetTierFilter = "all" | "flagship" | "studio" | "outdoor" | "film" | "natural" | "child";
type AtelierStageKey = "preset" | "skin" | "detail" | "makeup" | "reshape" | "grade";

const ATELIER_STAGES: ReadonlyArray<{ key: AtelierStageKey; label: string }> = [
  { key: "preset", label: "预设" },
  { key: "skin", label: "肤质" },
  { key: "detail", label: "细节" },
  { key: "makeup", label: "妆容" },
  { key: "reshape", label: "美型" },
  { key: "grade", label: "调色" },
];

function getPresetTitle(preset?: PresetConfig | null, fallbackName?: string): string {
  if (!preset) return localizePresetName(fallbackName, fallbackName);
  return localizePresetName(preset.name, preset.display_name);
}

const HUES: { key: Hue; label: string; color: string }[] = [
  { key: "red", label: "红", color: "#d66864" },
  { key: "orange", label: "橙", color: "#da9256" },
  { key: "yellow", label: "黄", color: "#d2ba55" },
  { key: "green", label: "绿", color: "#68b574" },
  { key: "aqua", label: "青", color: "#52b4b4" },
  { key: "blue", label: "蓝", color: "#688fd8" },
  { key: "purple", label: "紫", color: "#9c7bd2" },
  { key: "magenta", label: "洋红", color: "#c974a4" },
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
    return { id: "flagship", label: "商业婚纱" };
  }
  if (preset.name === "child_safe") return { id: "child", label: "护童" };
  if (
    preset.name === "studio_portrait" ||
    preset.name === "korean_studio" ||
    preset.name === "cool_glow_portrait" ||
    preset.name === "vivid_portrait"
  ) {
    return { id: "studio", label: "影棚韩系" };
  }
  if (
    preset.name === "japanese_airy" ||
    preset.name === "forest_fresh" ||
    preset.name === "backlit_warm"
  ) {
    return { id: "outdoor", label: "外景清新" };
  }
  if (
    preset.name === "film_editorial" ||
    preset.name === "vintage_hk" ||
    preset.name === "night_neon_portrait" ||
    preset.name === "monochrome_editorial"
  ) {
    return { id: "film", label: "胶片氛围" };
  }
  return { id: "natural", label: "真实自然" };
}

export interface EditWorkbenchProps {
  recipe: WorkbenchRecipe;
  presetDefaults: WorkbenchRecipe;
  presets: PresetConfig[];
  presetThumbnails?: Record<string, string>;
  presetThumbnailsLoading?: boolean;
  onSelectPreset: (name: string) => void;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
  onReset: () => void;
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
  onLocalSettings: (settings: EditSettings, label?: string) => void;
  manualRepair: ManualRepairActions;
  previewReady: boolean;
  clothingCoverage: number | null;
  clothingMaskAvailable: boolean;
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
  onRunAutoPilot?: () => void;
  cropMode?: boolean;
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
  onNotice?: (message: string) => void;
}

export function EditWorkbench({
  recipe,
  presetDefaults,
  presets,
  presetThumbnails,
  presetThumbnailsLoading = false,
  onSelectPreset,
  onChange,
  onReset,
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
  onRunAutoPilot,
  cropMode = false,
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
  onNotice,
}: EditWorkbenchProps) {
  const [tierFilter, setTierFilter] = useState<PresetTierFilter>("all");
  const [activeStage, setActiveStage] = useState<AtelierStageKey>("preset");
  const [gradeTab, setGradeTab] = useState<GradeTab>("tone");
  const [scope, setScope] = useState<DarkroomColorScope>("color");
  const [hue, setHue] = useState<Hue>("blue");
  const scrollRef = useRef<HTMLDivElement>(null);
  const gradeDetailsRef = useRef<HTMLDetailsElement>(null);

  useEffect(() => {
    if (scope !== "color" && (gradeTab === "tone" || gradeTab === "regions")) {
      onRequestSemanticMask?.();
    }
  }, [gradeTab, onRequestSemanticMask, scope]);

  const focusStageSection = (stage: AtelierStageKey) => {
    setActiveStage(stage);
    const root = scrollRef.current;
    if (!root) return;
    const target = root.querySelector<HTMLDetailsElement>(`details[data-stage-section="${stage}"]`);
    if (target) {
      target.open = true;
      target.scrollIntoView({ block: "start", behavior: "smooth" });
    }
  };

  useEffect(() => {
    if (brushFocusRequest <= 0) return;
    setGradeTab("brushFrame");
    if (gradeDetailsRef.current) {
      gradeDetailsRef.current.open = true;
      gradeDetailsRef.current.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [brushFocusRequest]);

  const prevLocalSyncRef = useRef<LocalBrushSyncState>({
    inBrushTab: gradeTab === "brushFrame",
    layerId: localEditorState.layerId,
    repairTool: manualRepair.state.tool,
  });

  useEffect(() => {
    const prev = prevLocalSyncRef.current;
    const next = {
      inBrushTab: gradeTab === "brushFrame",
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
  }, [cropMode, dodgeBurnState.active, freqSepState.active, gradeTab, liquifyState.active, localEditorState.layerId, localEditorState.toolActive, manualRepair.state.tool, onLocalEditorState]);

  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;
  const color = settings[scope];
  const defaultColor = defaultSettings[scope];
  const band = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...color.hsl[hue] };
  const defaultBand = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...defaultColor.hsl[hue] };

  const filteredPresets = useMemo(
    () => presets.filter((preset) => tierFilter === "all" || classifyPresetTier(preset).id === tierFilter),
    [presets, tierFilter],
  );
  const activePresetMeta = presets.find((preset) => preset.name === recipe.preset);
  const activePresetTitle = getPresetTitle(activePresetMeta, recipe.preset);

  const updateColor = (partial: Partial<ColorAdjustments>, label = "Color") =>
    onChange({ ...recipe, adjustments: { ...settings, [scope]: { ...color, ...partial } } }, label);
  const updateFraming = (partial: Partial<Framing>, label = "Framing") =>
    onChange({ ...recipe, adjustments: { ...settings, framing: { ...settings.framing, ...partial } } }, label);
  const updateBand = (key: keyof typeof band, value: number) =>
    updateColor({ hsl: { ...color.hsl, [hue]: { ...band, [key]: value } } }, `HSL ${hue} ${key}`);

  return (
    <section className="edit-workbench accordion-workbench" aria-label="人像精修控制台">
      <div className="adjustments-head">
        <div className="section-header-row">
          <div className="inspector-heading-group">
            <h2 className="inspector-title">人像精修台</h2>
            <span className="preset-badge-pill">{activePresetTitle}</span>
          </div>
          <div className="edit-history-actions">
            {onRunAutoPilot && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                disabled={autoPilotBusy}
                title="智能分析曝光、白平衡与场景光比，一键匹配初修参数"
                onClick={onRunAutoPilot}
              >
                <Sparkles size={12} aria-hidden="true" />
                {autoPilotBusy ? "初修分析中…" : "AI 智能初修"}
              </button>
            )}
            <button
              type="button"
              className="icon-tool-btn"
              onClick={onReset}
              title="重置当前预设全部参数"
              aria-label="重置全部参数"
            >
              <RotateCcw size={14} aria-hidden="true" />
            </button>
          </div>
        </div>
        {historyEntries.length > 1 && (
          <select
            className="edit-history-select"
            aria-label="调节历史"
            value={historyIndex}
            onChange={(event) => onHistorySelect(Number(event.target.value))}
          >
            {historyEntries.map((entry, index) => (
              <option key={entry.id} value={index}>{index + 1}. {entry.label}</option>
            ))}
          </select>
        )}
        {virtualCopies && virtualCopies.length > 0 && onCreateVirtualCopy && onSelectVirtualCopy && (
          <VirtualCopiesStrip
            virtualCopies={virtualCopies}
            activeVirtualCopyId={activeVirtualCopyId}
            onCreateVirtualCopy={onCreateVirtualCopy}
            onSelectVirtualCopy={onSelectVirtualCopy}
            onRenameVirtualCopy={onRenameVirtualCopy}
            onDeleteVirtualCopy={onDeleteVirtualCopy}
          />
        )}
        <nav className="atelier-stage-rail" aria-label="精修工序快速定位">
          {ATELIER_STAGES.map((stage) => (
            <button
              key={stage.key}
              type="button"
              className={`atelier-stage-pill ${activeStage === stage.key ? "is-active" : ""}`}
              aria-current={activeStage === stage.key ? "step" : undefined}
              onClick={() => focusStageSection(stage.key)}
            >
              {stage.label}
            </button>
          ))}
        </nav>
      </div>

      <div className="adjustments-content" ref={scrollRef}>
        {/* 风格预设 */}
        <details className="edit-details panel-section workbench-preset" data-stage-section="preset" open>
          <summary>
            <span className="summary-title-text">风格预设</span>
            <small>{activeSlotSummary || activePresetTitle}</small>
          </summary>
          {presetStackControls ? (
            <>
              {presetStackControls}
              <details className="preset-classic-drawer">
                <summary>经典全包预设 ({presets.length})</summary>
                <div className="preset-tier-tabs" role="group" aria-label="预设分档筛选">
                  {([
                    ["all", "全部"],
                    ["flagship", "商业婚纱"],
                    ["studio", "影棚韩系"],
                    ["outdoor", "外景清新"],
                    ["film", "胶片氛围"],
                    ["natural", "真实自然"],
                    ["child", "护童"],
                  ] as const).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      aria-pressed={tierFilter === key}
                      onClick={() => setTierFilter(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="preset-grid" role="group" aria-label="内置人像预设">
                  {filteredPresets.map((preset) => {
                    const tier = classifyPresetTier(preset);
                    const thumbUrl = presetThumbnails?.[preset.name];
                    const isCurrent = recipe.preset === preset.name;
                    const title = getPresetTitle(preset);
                    return (
                      <button
                        type="button"
                        key={preset.name}
                        className={`preset-tile ${thumbUrl ? "has-thumb" : ""} ${isCurrent ? "active" : ""}`}
                        aria-pressed={isCurrent}
                        title={`${title} · ${preset.description}`}
                        onClick={() => onSelectPreset(preset.name)}
                      >
                        <span className={`preset-thumb-frame ${!thumbUrl && presetThumbnailsLoading ? "is-loading" : ""}`}>
                          {thumbUrl ? (
                            <img src={thumbUrl} alt={`${title} 实时预览`} className="preset-thumb-img" />
                          ) : (
                            <span className={`preset-swatch swatch-${preset.name}`} aria-hidden="true" />
                          )}
                          <span className="preset-active-dot" aria-hidden="true" />
                          <span className="preset-caption">
                            <strong className="preset-name">{title}</strong>
                            <span className="preset-tier-sub">{tier.label}</span>
                          </span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </details>
            </>
          ) : (
            <>
              <div className="preset-tier-tabs" role="group" aria-label="预设分档筛选">
                {([
                  ["all", "全部"],
                  ["flagship", "商业婚纱"],
                  ["studio", "影棚韩系"],
                  ["outdoor", "外景清新"],
                  ["film", "胶片氛围"],
                  ["natural", "真实自然"],
                  ["child", "护童"],
                ] as const).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={tierFilter === key}
                    onClick={() => setTierFilter(key)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="preset-grid" role="group" aria-label="内置人像预设">
                {filteredPresets.map((preset) => {
                  const tier = classifyPresetTier(preset);
                  const thumbUrl = presetThumbnails?.[preset.name];
                  const isCurrent = recipe.preset === preset.name;
                  const title = getPresetTitle(preset);
                  return (
                    <button
                      type="button"
                      key={preset.name}
                      className={`preset-tile ${thumbUrl ? "has-thumb" : ""} ${isCurrent ? "active" : ""}`}
                      aria-pressed={isCurrent}
                      title={`${title} · ${preset.description}`}
                      onClick={() => onSelectPreset(preset.name)}
                    >
                      <span className={`preset-thumb-frame ${!thumbUrl && presetThumbnailsLoading ? "is-loading" : ""}`}>
                        {thumbUrl ? (
                          <img src={thumbUrl} alt={`${title} 实时预览`} className="preset-thumb-img" />
                        ) : (
                          <span className={`preset-swatch swatch-${preset.name}`} aria-hidden="true" />
                        )}
                        <span className="preset-active-dot" aria-hidden="true" />
                        <span className="preset-caption">
                          <strong className="preset-name">{title}</strong>
                          <span className="preset-tier-sub">{tier.label}</span>
                        </span>
                      </span>
                    </button>
                  );
                })}
              </div>
              {presetLibraryControls}
            </>
          )}
        </details>

        {/* Stage 1 人像精修、美妆与五官体态塑形面板 */}
        <PortraitRetouchSections
          recipe={recipe}
          presetDefaults={presetDefaults}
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
        />

        {/* 色彩调节与局部精修 */}
        <details ref={gradeDetailsRef} className="edit-details panel-section" data-stage-section="grade">
          <summary>
            <span className="summary-title-text">色彩调节与局部精修</span>
            <small>HSL · AI 追色 · 局部</small>
          </summary>
          <div className="slider-stack">
            <DarkroomHistogram
              histogram={histogram}
              histogramRgb={histogramRgb}
              exif={exif}
            />

            <div className="edit-tabs" role="group" aria-label="调色与工具分组">
              {([
                ["tone", "色彩光影"],
                ["regions", "HSL 调色"],
                ["lutMatch", "LUT 与追色"],
                ["brushFrame", "局部与裁切"],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={gradeTab === key}
                  onClick={() => {
                    setGradeTab(key);
                    if (key !== "brushFrame" && manualRepair.state.tool) {
                      manualRepair.onState({ tool: null });
                    }
                  }}
                >
                  {label}
                </button>
              ))}
            </div>

            {(gradeTab === "tone" || gradeTab === "regions") && (
              <div className="edit-tabs edit-scopes" role="group" aria-label="调节区域">
                {(["color", "subject", "background", "clothing"] as const).map((name) => (
                  <button type="button" key={name} aria-pressed={scope === name} onClick={() => setScope(name)}>
                    {{ color: "全图", subject: "主体", background: "背景", clothing: "衣物" }[name]}
                  </button>
                ))}
              </div>
            )}

            {scope === "clothing" && (gradeTab === "tone" || gradeTab === "regions") && (
              <div className="semantic-clothing-controls">
                <div className={`person-hint ${clothingCoverage !== null && clothingCoverage < 0.001 ? "text-warn" : ""}`} role="status">
                  {clothingCoverage === null
                    ? "刷新预览以检测衣物区域。"
                    : clothingCoverage < 0.001
                      ? "未检测到可靠的衣物区域。"
                      : `衣物覆盖画面的 ${(clothingCoverage * 100).toFixed(1)}%。`}
                </div>
                <label className="geometry-toggle">
                  <input
                    type="checkbox"
                    aria-label="显示衣物蒙版"
                    disabled={!clothingMaskAvailable}
                    checked={showClothingMask}
                    onChange={(event) => onShowClothingMask(event.target.checked)}
                  />
                  显示衣物蒙版叠加
                </label>
              </div>
            )}

            {gradeTab === "tone" && (
              <DarkroomTonePanel
                recipe={recipe}
                presetDefaults={presetDefaults}
                scope={scope}
                histogram={histogram}
                previewReady={previewReady}
                wbEyedropperActive={wbEyedropperActive}
                onToggleWbEyedropper={onToggleWbEyedropper}
                autoPilotBusy={autoPilotBusy}
                onRunAutoPilot={onRunAutoPilot}
                autoLensProfile={autoLensProfile}
                inputPath={inputPath}
                onNotice={onNotice}
                acceleration={acceleration}
                relightGizmoVisible={relightGizmoVisible}
                onToggleRelightGizmo={onToggleRelightGizmo}
                onOpenModelCenter={onOpenModelCenter}
                onChange={onChange}
                updateColor={updateColor}
                updateFraming={updateFraming}
              />
            )}

            {gradeTab === "regions" && (
              <div className="slider-stack">
                <div className="hue-swatches" role="group" aria-label="HSL 色相通道">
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
                <OpticalSlider
                  label="色相 (°)"
                  min={-45}
                  max={45}
                  step={1}
                  scale={1}
                  defaultValue={defaultBand.hue}
                  value={band.hue}
                  onChange={(value) => updateBand("hue", value)}
                />
                <OpticalSlider
                  label="饱和度"
                  min={-1}
                  max={1}
                  defaultValue={defaultBand.saturation}
                  value={band.saturation}
                  onChange={(value) => updateBand("saturation", value)}
                />
                <OpticalSlider
                  label="明度"
                  min={-1}
                  max={1}
                  defaultValue={defaultBand.lightness}
                  value={band.lightness}
                  onChange={(value) => updateBand("lightness", value)}
                />
                <OpticalSlider
                  label="饱和度上限"
                  min={0}
                  max={1}
                  defaultValue={defaultBand.saturation_limit}
                  value={band.saturation_limit}
                  onChange={(value) => updateBand("saturation_limit", value)}
                />
              </div>
            )}

            {gradeTab === "lutMatch" && (
              <div className="slider-stack">
                <LutLibrary
                  settings={settings.lut}
                  onChange={(lut, label) => onLocalSettings({ ...settings, lut }, label)}
                />
                <div className="edit-subdivider">AI 追色</div>
                {colorMatchControls}
              </div>
            )}

            {gradeTab === "brushFrame" && (
              <BrushFramingPanel
                recipe={recipe}
                presetDefaults={presetDefaults}
                previewReady={previewReady}
                faceCount={faceRegions.length}
                localEditorState={localEditorState}
                onLocalEditorState={onLocalEditorState}
                onLocalSettings={onLocalSettings}
                manualRepair={manualRepair}
                cropMode={cropMode}
                onToggleCropMode={onToggleCropMode}
                liquifyState={liquifyState}
                onLiquifyState={onLiquifyState}
                onUndoLiquify={onUndoLiquify}
                onUndoFreeze={onUndoFreeze}
                onClearLiquify={onClearLiquify}
                onClearFreeze={onClearFreeze}
                dodgeBurnState={dodgeBurnState}
                onDodgeBurnState={onDodgeBurnState}
                onUndoDodgeBurn={onUndoDodgeBurn}
                onClearDodgeBurn={onClearDodgeBurn}
                freqSepState={freqSepState}
                onFreqSepState={onFreqSepState}
                onUpdateFreqSepConfig={onUpdateFreqSepConfig}
                onUndoFreqSepLow={onUndoFreqSepLow}
                onUndoFreqSepHigh={onUndoFreqSepHigh}
                onClearFreqSep={onClearFreqSep}
                acceleration={acceleration}
                onOpenModelCenter={onOpenModelCenter}
                onChange={onChange}
                updateFraming={updateFraming}
                inputPath={inputPath}
                outputDir={outputDir}
                onNotice={onNotice}
              />
            )}
          </div>
        </details>
      </div>

      <footer className="workbench-dock-footer">
        <button
          type="button"
          className="btn btn-glass"
          disabled={syncAvailableCount < 1}
          title={syncAvailableCount > 0 ? `同步当前参数到其余 ${syncAvailableCount} 张照片` : "在底部胶片带多选或导入多张照片后可用"}
          onClick={onOpenSync}
        >
          <Copy size={14} aria-hidden="true" /> 同步参数{syncAvailableCount > 0 ? ` (${syncAvailableCount})` : ""}
        </button>
        <button type="button" className="btn btn-primary" onClick={onGoDelivery}>
          <Upload size={14} aria-hidden="true" /> 导出成片
        </button>
      </footer>
    </section>
  );
}

import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import {
  Copy,
  Lock,
  RotateCcw,
  Sparkles,
  Unlock,
  Upload,
} from "lucide-react";
import { resolveLocalBrushToolActive } from "../services/local";
import { clearFaceStrengthField, clearFaceStrengths, setFaceStrength } from "../services/recipes";
import type { EditHistoryEntry } from "../services/workspace";
import { LocalBrushControls } from "./LocalBrushControls";
import type { LocalEditorState } from "./LocalBrushControls";
import { ManualRepairControls } from "./ManualRepairControls";
import type { ManualRepairActions } from "./ManualRepairControls";
import { LutLibrary } from "./LutLibrary";
import type {
  ColorAdjustments,
  DetailAdjustments,
  EditSettings,
  FaceDiagnostic,
  FaceRegion,
  FaceRetouchOverrides,
  FacialDetailModule,
  FacialDetailSettings,
  Framing,
  Hue,
  PresetConfig,
  WorkbenchRecipe,
} from "../types/api";

type ColorScope = "color" | "subject" | "background" | "clothing";
type GradeTab = "tone" | "regions" | "lutMatch" | "brushFrame";
type PresetTierFilter = "all" | "natural" | "studio" | "flagship" | "child";
type NumberField<T> = { [K in keyof T]: T[K] extends number ? K : never }[keyof T];
type RangeSpec<K> = {
  field: K;
  label: string;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  defaultValue?: number;
  badge?: string;
};

type PortraitField = keyof FaceRetouchOverrides | "warmth_shift" | "shadow_lift";

const SKIN_WHITENING_SPECS: RangeSpec<PortraitField>[] = [
  { field: "skin_whitening", label: "自适应美白", min: 0, max: 1, badge: "ITA" },
  { field: "skin_tone_unify", label: "局部肤色统一", min: 0, max: 1, badge: "匀肤" },
  { field: "neutral_gray", label: "中性灰匀肤", min: 0, max: 1, badge: "高质" },
  { field: "body_skin_tone", label: "全身肤色统一", min: 0, max: 1, badge: "联动" },
  { field: "blemish_removal", label: "祛瑕疵", min: 0, max: 1 },
  { field: "skin_smoothing", label: "纹理磨皮", min: 0, max: 1 },
  { field: "preserve_texture", label: "保留皮肤纹理", min: 0.72, max: 1, defaultValue: 0.92 },
  { field: "body_skin_smoothing", label: "身体磨皮", min: 0, max: 1 },
  { field: "body_skin_evenness", label: "身体匀肤", min: 0, max: 1 },
];

const SKIN_GLOBAL_TONE_SPECS: RangeSpec<PortraitField>[] = [
  { field: "warmth_shift", label: "肤色冷暖", min: -1, max: 1 },
  { field: "shadow_lift", label: "肤色暗部提亮", min: 0, max: 1 },
];

const WRINKLE_MAKEUP_SPECS: RangeSpec<PortraitField>[] = [
  { field: "eye_bag_removal", label: "眼袋与黑眼圈", min: 0, max: 1, badge: "专项" },
  { field: "fine_wrinkle_removal", label: "祛细纹与笑纹", min: 0, max: 1, badge: "精修" },
  { field: "nasolabial_fold", label: "淡化法令纹", min: 0, max: 1, badge: "专项" },
  { field: "smile_line_sculpt", label: "括号纹与面中塑形", min: 0, max: 1, badge: "精修" },
  { field: "shine_removal", label: "祛油光", min: 0, max: 1, badge: "专项" },
  { field: "under_eye_cleanup", label: "提亮眼下", min: 0, max: 1 },
  { field: "dodge_burn", label: "面部立体光影", min: 0, max: 1 },
  { field: "eye_white", label: "提亮眼白", min: 0, max: 1 },
  { field: "teeth_whitening", label: "牙齿提亮", min: 0, max: 1 },
  { field: "lip_color", label: "自然润唇", min: 0, max: 1 },
  { field: "eyebrow_detail", label: "眉毛清晰度", min: 0, max: 1 },
  { field: "underarm_cleanup", label: "腋下暗影柔化", min: 0, max: 1, badge: "身体" },
  { field: "clothing_dewrinkle", label: "衣物高频去褶", min: 0, max: 1, badge: "护印" },
];

const FACIAL_DETAILS: { field: keyof FacialDetailSettings; label: string }[] = [
  { field: "flyaway_removal", label: "祛额前碎发" },
  { field: "outer_flyaway_removal", label: "祛外轮廓飞丝" },
  { field: "teeth_whitening", label: "自然牙齿美白" },
  { field: "catchlight", label: "眼神光提亮" },
];

const FACE_RESHAPE_SPECS: RangeSpec<PortraitField>[] = [
  { field: "eye_size", label: "眼睛大小", min: -1, max: 1 },
  { field: "nose_width", label: "鼻翼宽窄", min: -1, max: 1 },
  { field: "mouth_width", label: "嘴部宽窄", min: -1, max: 1 },
  { field: "jaw_slim", label: "下颌收窄", min: 0, max: 1 },
];

const BODY_RESHAPE_SPECS: RangeSpec<PortraitField>[] = [
  { field: "head_scale", label: "头部大小", min: -1, max: 1 },
  { field: "shoulder_width", label: "肩宽", min: -1, max: 1 },
  { field: "waist_slim", label: "收腰", min: 0, max: 1 },
  { field: "arm_slim", label: "瘦手臂", min: 0, max: 1 },
  { field: "hip_width", label: "胯宽", min: -1, max: 1 },
  { field: "leg_slim", label: "瘦腿", min: 0, max: 1 },
  { field: "leg_length", label: "拉长腿部", min: -1, max: 1 },
];

const TONE: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "exposure", label: "曝光 (EV)", min: -4, max: 4, step: 0.05, scale: 1 },
  { field: "contrast", label: "对比度", min: -1, max: 1 },
  { field: "highlights", label: "高光", min: -1, max: 1 },
  { field: "shadows", label: "阴影", min: -1, max: 1 },
  { field: "whites", label: "白色色阶", min: -1, max: 1 },
  { field: "blacks", label: "黑色色阶", min: -1, max: 1 },
];

const LEVELS: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "black_point", label: "黑点", min: 0, max: 0.45 },
  { field: "white_point", label: "白点", min: 0.55, max: 1, defaultValue: 1 },
  { field: "gamma", label: "伽马", min: 0.5, max: 2, scale: 1, defaultValue: 1 },
];

const COLOR: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "temperature", label: "色温", min: -1, max: 1 },
  { field: "tint", label: "色调", min: -1, max: 1 },
  { field: "vibrance", label: "自然饱和度", min: -1, max: 1 },
  { field: "saturation", label: "饱和度", min: -1, max: 1 },
];

const DETAIL: RangeSpec<keyof DetailAdjustments>[] = [
  { field: "clarity", label: "结构清晰度", min: -1, max: 1 },
  { field: "sharpening", label: "质感锐化", min: 0, max: 1 },
  { field: "noise_reduction", label: "明度降噪", min: 0, max: 1 },
  { field: "grain", label: "胶片颗粒", min: 0, max: 1 },
];

const HUES: { key: Hue; label: string; color: string }[] = [
  { key: "red", label: "红", color: "#ea5b56" },
  { key: "orange", label: "橙", color: "#ee964b" },
  { key: "yellow", label: "黄", color: "#e8ca46" },
  { key: "green", label: "绿", color: "#5fbe6d" },
  { key: "aqua", label: "青", color: "#43c1c1" },
  { key: "blue", label: "蓝", color: "#5b89ec" },
  { key: "purple", label: "紫", color: "#9c74e0" },
  { key: "magenta", label: "洋红", color: "#d56ea9" },
];

const CURVE_LABELS = ["黑场", "阴影", "中间调", "高光", "白场"];
const ASPECT_RATIOS: Framing["aspect_ratio"][] = ["original", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "16:9"];

export function classifyPresetTier(preset: PresetConfig): { id: Exclude<PresetTierFilter, "all">; label: string } {
  if (preset.name === "commercial_portrait") return { id: "flagship", label: "商业旗舰" };
  if (preset.name === "child_safe") return { id: "child", label: "护童" };
  if (!preset.child_safe) return { id: "studio", label: "影棚质感" };
  return { id: "natural", label: "真实自然" };
}

function FaceAvatar({
  previewSrc,
  box,
  index,
}: {
  previewSrc?: string;
  box: FaceRegion;
  index: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [drawn, setDrawn] = useState(false);

  useEffect(() => {
    setDrawn(false);
    if (!previewSrc || !canvasRef.current) return;
    let active = true;
    const img = new Image();
    img.onload = () => {
      if (!active || !canvasRef.current) return;
      const ctx = canvasRef.current.getContext("2d");
      if (!ctx) return;
      const iw = img.naturalWidth;
      const ih = img.naturalHeight;
      if (iw <= 0 || ih <= 0) return;
      const cx = (box.x + box.width * 0.5) * iw;
      const cy = (box.y + box.height * 0.48) * ih;
      const side = Math.max(16, Math.max(box.width * iw, box.height * ih) * 1.45);
      const sx = Math.max(0, Math.min(iw - side, cx - side * 0.5));
      const sy = Math.max(0, Math.min(ih - side, cy - side * 0.5));
      const sw = Math.min(iw - sx, side);
      const sh = Math.min(ih - sy, side);
      ctx.clearRect(0, 0, 72, 72);
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, 72, 72);
      setDrawn(true);
    };
    img.src = previewSrc;
    return () => { active = false; };
  }, [box.height, box.width, box.x, box.y, previewSrc]);

  return (
    <span className="face-avatar-box">
      <canvas ref={canvasRef} width={72} height={72} className={drawn ? "is-ready" : ""} aria-hidden="true" />
      {!drawn && <span className="face-avatar-fallback">{index + 1}</span>}
    </span>
  );
}

function Range({
  label,
  value,
  min,
  max,
  step = 0.01,
  scale = 100,
  disabled = false,
  defaultValue = 0,
  badge,
  onChange,
  onResetDefault,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  disabled?: boolean;
  defaultValue?: number;
  badge?: string;
  onChange: (value: number) => void;
  onResetDefault?: () => void;
}) {
  const clampedDefault = Math.max(min, Math.min(max, defaultValue));
  const span = Math.max(1e-6, max - min);
  const pct = Math.max(0, Math.min(100, ((value - min) / span) * 100));
  const bipolar = min < 0 && max > 0;
  const zeroPct = bipolar ? ((0 - min) / span) * 100 : 0;
  const fillStart = bipolar ? Math.min(zeroPct, pct) : 0;
  const fillEnd = bipolar ? Math.max(zeroPct, pct) : pct;
  const modifiedFromDefault = Math.abs(value - clampedDefault) > step * 0.45;
  const active = Math.abs(value - (bipolar ? 0 : clampedDefault)) > step * 0.45 || modifiedFromDefault;
  const formatted = (value * scale).toFixed(scale === 1 && step < 1 ? 2 : 0);
  const defaultFormatted = (clampedDefault * scale).toFixed(scale === 1 && step < 1 ? 2 : 0);

  const handleReset = () => {
    if (disabled) return;
    if (onResetDefault) onResetDefault();
    else if (Math.abs(value - clampedDefault) > 1e-6) onChange(clampedDefault);
  };

  const sliderStyle = {
    "--fill-start": `${fillStart}%`,
    "--fill-end": `${fillEnd}%`,
  } as CSSProperties;

  return (
    <div
      className={`edit-range ${active ? "is-active" : ""} ${modifiedFromDefault ? "is-modified" : ""}`}
      title={`双击名称或点击圆点恢复预设默认值 (${defaultFormatted})`}
    >
      <span className="range-label-wrap" onDoubleClick={handleReset}>
        <span>{label}</span>
        {badge && <em className="range-badge" data-badge={badge}>{badge}</em>}
        {modifiedFromDefault && !disabled && (
          <button
            type="button"
            className="range-reset-dot"
            aria-label={`恢复 ${label} 默认值`}
            title={`恢复默认值 (${defaultFormatted})`}
            onClick={handleReset}
            onDoubleClick={handleReset}
          />
        )}
      </span>
      <output className={modifiedFromDefault ? "active-value" : undefined} onDoubleClick={handleReset}>
        {bipolar && value > 0 ? `+${formatted}` : formatted}
      </output>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        style={sliderStyle}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}

interface EditWorkbenchProps {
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
  colorMatchControls: ReactNode;
  histogram?: number[];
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
  syncAvailableCount: number;
  onOpenSync: () => void;
  onGoDelivery: () => void;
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
  colorMatchControls,
  histogram,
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
  syncAvailableCount,
  onOpenSync,
  onGoDelivery,
}: EditWorkbenchProps) {
  const [tierFilter, setTierFilter] = useState<PresetTierFilter>("all");
  const [gradeTab, setGradeTab] = useState<GradeTab>("tone");
  const [scope, setScope] = useState<ColorScope>("color");
  const [hue, setHue] = useState<Hue>("blue");
  const scrollRef = useRef<HTMLDivElement>(null);

  const prevLocalSyncRef = useRef({
    inBrushTab: gradeTab === "brushFrame",
    layerId: localEditorState.layerId,
    repairTool: manualRepair.state.tool,
  });

  useEffect(() => {
    const prev = prevLocalSyncRef.current;
    const next = {
      inBrushTab: gradeTab === "brushFrame",
      layerId: localEditorState.layerId,
      repairTool: manualRepair.state.tool,
    };
    prevLocalSyncRef.current = next;
    const desired = resolveLocalBrushToolActive(prev, next, localEditorState.toolActive);
    if (desired !== undefined && desired !== localEditorState.toolActive) {
      onLocalEditorState({ toolActive: desired });
    }
  }, [gradeTab, localEditorState.layerId, localEditorState.toolActive, manualRepair.state.tool, onLocalEditorState]);

  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;
  const color = settings[scope];
  const defaultColor = defaultSettings[scope];
  const band = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...color.hsl[hue] };
  const defaultBand = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...defaultColor.hsl[hue] };
  const peak = histogram ? Math.max(...histogram, 1) : 1;

  const filteredPresets = useMemo(
    () => presets.filter((preset) => tierFilter === "all" || classifyPresetTier(preset).id === tierFilter),
    [presets, tierFilter],
  );
  const activePresetMeta = presets.find((preset) => preset.name === recipe.preset);

  const updateColor = (partial: Partial<ColorAdjustments>, label = "Color") =>
    onChange({ ...recipe, adjustments: { ...settings, [scope]: { ...color, ...partial } } }, label);
  const updateFraming = (partial: Partial<Framing>, label = "Framing") =>
    onChange({ ...recipe, adjustments: { ...settings, framing: { ...settings.framing, ...partial } } }, label);
  const updateFacial = (field: keyof FacialDetailSettings, partial: Partial<FacialDetailModule>) =>
    onChange({
      ...recipe,
      adjustments: {
        ...settings,
        facial_details: {
          ...settings.facial_details,
          [field]: { ...settings.facial_details[field], ...partial },
        },
      },
    }, "Portrait details");
  const updateBand = (key: keyof typeof band, value: number) =>
    updateColor({ hsl: { ...color.hsl, [hue]: { ...band, [key]: value } } }, `HSL ${hue} ${key}`);

  const colorSliders = (specs: RangeSpec<NumberField<ColorAdjustments>>[]) =>
    specs.map(({ field, ...range }) => (
      <Range
        key={field}
        {...range}
        defaultValue={defaultColor[field]}
        value={color[field]}
        onChange={(value) => updateColor({ [field]: value }, range.label)}
      />
    ));

  const currentFaceEdit = selectedFace === null
    ? undefined
    : recipe.face_edits.find((edit) => edit.face_index === selectedFace);
  const geometryEnabled = geometryAvailable && recipe.strength_overrides.allow_face_reshape;
  const bodyGeometryEnabled = geometryAvailable && recipe.strength_overrides.allow_body_reshape;
  const bodyUnavailable = selectedFace !== null && bodyFaceIndices.length > 0 && !bodyFaceIndices.includes(selectedFace);
  const hasBodyToneSubject = selectedFace === null
    ? bodyFaceIndices.some((index) => index !== null)
    : bodyFaceIndices.includes(selectedFace);
  const bodyToneDisabled = !bodyToneAvailable || (previewReady && !hasBodyToneSubject);

  const portraitValue = (field: PortraitField) => {
    if (selectedFace !== null && field !== "warmth_shift" && field !== "shadow_lift") {
      return currentFaceEdit?.overrides[field] ?? recipe.strength_overrides[field];
    }
    return recipe.strength_overrides[field];
  };

  const portraitDefault = (field: PortraitField): number => {
    if (selectedFace !== null && field !== "warmth_shift" && field !== "shadow_lift") {
      return recipe.strength_overrides[field];
    }
    return presetDefaults.strength_overrides[field];
  };

  const updatePortrait = (field: PortraitField, value: number, label: string) => {
    if (selectedFace !== null && field !== "warmth_shift" && field !== "shadow_lift") {
      onChange(setFaceStrength(recipe, selectedFace, field, value), `人物 ${selectedFace + 1} ${label}`);
    } else {
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: value } }, label);
    }
  };

  const resetPortraitField = (field: PortraitField, label: string) => {
    if (selectedFace !== null && field !== "warmth_shift" && field !== "shadow_lift") {
      onChange(clearFaceStrengthField(recipe, selectedFace, field), `恢复人物 ${selectedFace + 1} ${label}`);
    } else {
      const def = presetDefaults.strength_overrides[field];
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: def } }, `恢复默认 ${label}`);
    }
  };

  const renderPortraitSpecs = (specs: RangeSpec<PortraitField>[]) =>
    specs.map(({ field, max, ...range }) => {
      const boundedMax =
        !geometryAvailable && field === "skin_smoothing" ? 0.35
          : !geometryAvailable && (field === "fine_wrinkle_removal" || field === "smile_line_sculpt") ? 0.45
            : !geometryAvailable && field === "skin_whitening" ? 0.25
              : max;
      const disabled =
        field === "body_skin_tone" ? bodyToneDisabled
          : (field === "body_skin_smoothing" || field === "body_skin_evenness" || field === "underarm_cleanup" || BODY_RESHAPE_SPECS.some((b) => b.field === field)) ? bodyUnavailable
            : false;
      const defaultVal = Math.min(boundedMax, portraitDefault(field));
      const val = Math.min(boundedMax, portraitValue(field));
      return (
        <Range
          key={field}
          {...range}
          max={boundedMax}
          defaultValue={defaultVal}
          value={val}
          disabled={disabled}
          onChange={(value) => updatePortrait(field, value, range.label)}
          onResetDefault={() => resetPortraitField(field, range.label)}
        />
      );
    });

  const diagMap = useMemo(() => {
    const map = new Map<number, FaceDiagnostic>();
    for (const item of faceDiagnostics) map.set(item.face_index, item);
    return map;
  }, [faceDiagnostics]);

  const activeDiagnostic = selectedFace !== null ? diagMap.get(selectedFace) : faceDiagnostics[0];

  return (
    <section className="edit-workbench accordion-workbench" aria-label="商业精修面板">
      <div className="adjustments-head">
        <div className="section-header-row">
          <div className="inspector-heading-group">
            <h2 className="inspector-title">人像精修台</h2>
            <span className="preset-badge-pill">{activePresetMeta?.display_name ?? recipe.preset}</span>
          </div>
          <div className="edit-history-actions">
            <button type="button" className="icon-tool-btn" onClick={onReset} title="重置当前预设全部参数" aria-label="重置全部参数">
              <RotateCcw size={14} />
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
      </div>

      <div className="adjustments-content" ref={scrollRef}>
        {/* 1. 一键预设与风格 */}
        <details className="edit-details studio-card workbench-preset" open>
          <summary>
            <span className="summary-title-text">1. 一键预设与风格</span>
            <small>{activePresetMeta?.display_name ?? recipe.preset}</small>
          </summary>
          <div className="preset-tier-tabs" role="group" aria-label="预设分档筛选">
            {([
              ["all", "全部"],
              ["natural", "真实自然"],
              ["studio", "影棚质感"],
              ["flagship", "商业旗舰"],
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
              return (
                <button
                  type="button"
                  key={preset.name}
                  className={`preset-tile ${thumbUrl ? "has-thumb" : ""} ${recipe.preset === preset.name ? "active" : ""}`}
                  aria-pressed={recipe.preset === preset.name}
                  title={preset.description}
                  onClick={() => onSelectPreset(preset.name)}
                >
                  <span className={`preset-thumb-frame ${!thumbUrl && presetThumbnailsLoading ? "is-loading" : ""}`}>
                    {thumbUrl ? (
                      <img src={thumbUrl} alt={`${preset.display_name} 实时预览`} className="preset-thumb-img" />
                    ) : (
                      <span className={`preset-swatch swatch-${preset.name}`} aria-hidden="true" />
                    )}
                    <em className="preset-tier-tag">{tier.label}</em>
                  </span>
                  <span className="preset-tile-info">
                    <strong>{preset.display_name}</strong>
                  </span>
                </button>
              );
            })}
          </div>
          {presetLibraryControls}
        </details>

        {/* 2. 人脸快捷切换栏 */}
        <details className="edit-details studio-card face-switcher-card" open>
          <summary>
            <span className="summary-title-text">2. 人脸快捷切换</span>
            <small>{faceRegions.length ? `${faceRegions.length} 张人脸` : "待检测"}</small>
          </summary>

          <div className="face-card-strip" role="group" aria-label="人物精修对象选择">
            <button
              type="button"
              className={`face-card face-card-all ${selectedFace === null ? "active" : ""}`}
              aria-pressed={selectedFace === null}
              onClick={() => onSelectFace(null)}
            >
              <span className="face-avatar-box face-avatar-all"><Sparkles size={16} /></span>
              <span className="face-card-meta">
                <strong>全部人物</strong>
                <small>全局联调</small>
              </span>
            </button>

            {faceRegions.map((region) => {
              const diag = diagMap.get(region.face_index);
              const hasOverride = recipe.face_edits.some((edit) => edit.face_index === region.face_index);
              return (
                <button
                  type="button"
                  key={region.face_index}
                  className={`face-card ${selectedFace === region.face_index ? "active" : ""}`}
                  aria-pressed={selectedFace === region.face_index}
                  onClick={() => onSelectFace(region.face_index)}
                >
                  <FaceAvatar previewSrc={previewImage} box={region} index={region.face_index} />
                  <span className="face-card-meta">
                    <strong>人物 {region.face_index + 1} {hasOverride ? "· 独立" : ""}</strong>
                    <small>{diag ? `ITA ${diag.ita_deg}° · L* ${diag.l_med}` : "肤色采样就绪"}</small>
                  </span>
                </button>
              );
            })}
          </div>

          {activeDiagnostic && (
            <div className="ita-diagnostic-banner" role="status">
              <div className="ita-banner-main">
                <span className={`ita-tier-dot tier-${activeDiagnostic.skin_tone_tier}`} aria-hidden="true" />
                <strong>{activeDiagnostic.whitening_hint}</strong>
              </div>
              <span className="ita-banner-metrics">
                L* {activeDiagnostic.l_med} · ITA {activeDiagnostic.ita_deg}° · 美白系数 {Math.round(activeDiagnostic.effective_whitening_gain * 100)}%
              </span>
            </div>
          )}

          {selectedFace !== null && currentFaceEdit && (
            <div className="face-override-actions">
              <span className="person-hint">当前滑块仅针对人物 {selectedFace + 1} 生效</span>
              <button
                type="button"
                className="link-btn"
                onClick={() => onChange(clearFaceStrengths(recipe, selectedFace), `重置人物 ${selectedFace + 1}`)}
              >
                恢复全局参数
              </button>
            </div>
          )}
        </details>

        {/* 3. 皮肤与自适应美白 */}
        <details className="edit-details studio-card" open>
          <summary>
            <span className="summary-title-text">3. 皮肤与自适应美白</span>
            <small>ITA 智能匀肤</small>
          </summary>
          <div className="slider-stack">
            {renderPortraitSpecs(SKIN_WHITENING_SPECS)}
            {selectedFace === null && renderPortraitSpecs(SKIN_GLOBAL_TONE_SPECS)}
            {!bodyToneAvailable && (
              <div role="status" className="person-hint text-warn">
                全身肤色统一需要姿态模型 (pose_landmarker_full.task) 与分割模型就绪。
              </div>
            )}
          </div>
        </details>

        {/* 4. 祛纹、护妆与细节 */}
        <details className="edit-details studio-card" open>
          <summary>
            <span className="summary-title-text">4. 祛纹、护妆与细节</span>
            <small>护眼/酒窝/护妆</small>
          </summary>
          <div className="slider-stack">
            {renderPortraitSpecs(WRINKLE_MAKEUP_SPECS)}
            <div className="facial-detail-pack">
              {FACIAL_DETAILS.map(({ field, label }) => (
                <div className="facial-detail-control" key={field}>
                  <label className="detail-toggle">
                    <input
                      type="checkbox"
                      checked={settings.facial_details[field].enabled}
                      onChange={(event) => updateFacial(field, { enabled: event.target.checked })}
                    />
                    <span>{label}</span>
                  </label>
                  <Range
                    label={`${label}强度`}
                    min={0}
                    max={1}
                    defaultValue={defaultSettings.facial_details[field].strength}
                    value={settings.facial_details[field].strength}
                    disabled={!settings.facial_details[field].enabled}
                    onChange={(value) => updateFacial(field, { strength: value })}
                  />
                </div>
              ))}
            </div>
          </div>
        </details>

        {/* 5. 五官与脸型美型 */}
        <details className="edit-details studio-card">
          <summary>
            <span className="summary-title-text">5. 五官与脸型美型</span>
            <small className={geometryAvailable ? "tag-unlocked" : "tag-locked"}>
              {geometryAvailable ? <><Unlock size={11} /> 成人已解锁</> : <><Lock size={11} /> 护童保护中</>}
            </small>
          </summary>
          <div className="slider-stack">
            {!geometryAvailable && (
              <div className="child-safe-guard-box">
                <p className="person-hint">当前预设启用了 child_safe 保护锁，严格禁止面部与体型液化。成人照片可切换预设解锁：</p>
                <div className="guard-switch-btns">
                  <button type="button" className="btn btn-secondary btn-xs" onClick={() => onSelectPreset("studio_portrait")}>
                    切换 Studio Portrait
                  </button>
                  <button type="button" className="btn btn-secondary btn-xs" onClick={() => onSelectPreset("commercial_portrait")}>
                    切换 Commercial Glamour
                  </button>
                </div>
              </div>
            )}
            <label className="geometry-toggle" title="成人影棚/商业预设可用，儿童安全预设禁用。">
              <input
                type="checkbox"
                disabled={!geometryAvailable}
                checked={geometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: { ...recipe.strength_overrides, allow_face_reshape: event.target.checked },
                }, "启用脸部塑形")}
              />
              启用成人脸部塑形
            </label>
            {geometryEnabled && (
              <div className="slider-stack">
                {renderPortraitSpecs(FACE_RESHAPE_SPECS)}
              </div>
            )}

            <label className="geometry-toggle" title="成人影棚/商业预设可用，儿童安全预设禁用。">
              <input
                type="checkbox"
                disabled={!geometryAvailable || bodyUnavailable}
                checked={bodyGeometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: { ...recipe.strength_overrides, allow_body_reshape: event.target.checked },
                }, "启用体态塑形")}
              />
              启用成人体态塑形
            </label>
            {bodyGeometryEnabled && (
              <div className="slider-stack">
                {renderPortraitSpecs(BODY_RESHAPE_SPECS)}
              </div>
            )}
          </div>
        </details>

        {/* 6. 调色、局部蒙版与批量导出 */}
        <details className="edit-details studio-card">
          <summary>
            <span className="summary-title-text">6. 调色、局部蒙版与导出</span>
            <small>HSL · 仿色 · 画笔</small>
          </summary>
          <div className="slider-stack">
            {histogram && (
              <div className="exposure-histogram" role="img" aria-label="亮度直方图">
                {histogram.map((value, index) => (
                  <span key={index} style={{ height: `${100 * Math.sqrt(value / peak)}%` }} />
                ))}
              </div>
            )}

            <div className="edit-tabs" role="group" aria-label="调色与工具分组">
              {([
                ["tone", "光影画质"],
                ["regions", "分区 HSL"],
                ["lutMatch", "LUT 仿色"],
                ["brushFrame", "画笔构图"],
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
              <div className="slider-stack">
                {scope === "background" && (
                  <Range
                    label="景深背景虚化"
                    min={0}
                    max={1}
                    defaultValue={defaultSettings.background_blur}
                    value={settings.background_blur}
                    onChange={(value) => onChange({ ...recipe, adjustments: { ...settings, background_blur: value } }, "背景虚化")}
                  />
                )}
                {colorSliders(TONE)}
                {colorSliders(COLOR)}
                <details className="edit-subdetails">
                  <summary>色阶与 5 点影调曲线</summary>
                  <div className="slider-stack">
                    {colorSliders(LEVELS)}
                    {CURVE_LABELS.map((label, index) => (
                      <Range
                        key={label}
                        label={`曲线 · ${label}`}
                        min={0}
                        max={1}
                        defaultValue={defaultColor.curve[index]}
                        value={color.curve[index]}
                        onChange={(value) => {
                          const curve = [...color.curve] as ColorAdjustments["curve"];
                          curve[index] = value;
                          updateColor({ curve }, `影调曲线 ${label}`);
                        }}
                      />
                    ))}
                  </div>
                </details>
                {scope === "color" && (
                  <details className="edit-subdetails">
                    <summary>画质细节（清晰/锐化/降噪/颗粒）</summary>
                    <div className="slider-stack">
                      {DETAIL.map(({ field, ...range }) => (
                        <Range
                          key={field}
                          {...range}
                          defaultValue={defaultSettings.detail[field]}
                          value={settings.detail[field]}
                          onChange={(value) => onChange({
                            ...recipe, adjustments: { ...settings, detail: { ...settings.detail, [field]: value } },
                          }, range.label)}
                        />
                      ))}
                    </div>
                  </details>
                )}
              </div>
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
                <Range
                  label="色相 (°)"
                  min={-45}
                  max={45}
                  step={1}
                  scale={1}
                  defaultValue={defaultBand.hue}
                  value={band.hue}
                  onChange={(value) => updateBand("hue", value)}
                />
                <Range
                  label="饱和度"
                  min={-1}
                  max={1}
                  defaultValue={defaultBand.saturation}
                  value={band.saturation}
                  onChange={(value) => updateBand("saturation", value)}
                />
                <Range
                  label="明度"
                  min={-1}
                  max={1}
                  defaultValue={defaultBand.lightness}
                  value={band.lightness}
                  onChange={(value) => updateBand("lightness", value)}
                />
                <Range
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
                <div className="edit-subdivider">AI 参考图仿色</div>
                {colorMatchControls}
              </div>
            )}

            {gradeTab === "brushFrame" && (
              <div className="slider-stack">
                <LocalBrushControls
                  settings={settings}
                  state={localEditorState}
                  onState={onLocalEditorState}
                  onChange={onLocalSettings}
                  previewReady={previewReady}
                />
                <div className="edit-subdivider">手动修复 / 克隆 / 蒙版修正</div>
                <ManualRepairControls
                  {...manualRepair}
                  settings={settings}
                  previewReady={previewReady}
                  faceCount={faceRegions.length}
                />
                <div className="edit-subdivider">构图裁切与旋转</div>
                <div className="edit-fields">
                  <label className="field">
                    <span>裁剪比例</span>
                    <select
                      aria-label="裁剪比例"
                      value={settings.framing.aspect_ratio}
                      onChange={(event) => updateFraming({ aspect_ratio: event.target.value as Framing["aspect_ratio"] })}
                    >
                      {ASPECT_RATIOS.map((ratio) => (
                        <option key={ratio} value={ratio}>{ratio === "original" ? "原始比例" : ratio}</option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    <span>旋转</span>
                    <select
                      aria-label="旋转"
                      value={settings.framing.rotation}
                      onChange={(event) => updateFraming({ rotation: Number(event.target.value) as Framing["rotation"] })}
                    >
                      {[0, 90, 180, 270].map((angle) => <option key={angle} value={angle}>{angle}°</option>)}
                    </select>
                  </label>
                </div>
                <div className="edit-checks">
                  <label>
                    <input
                      type="checkbox"
                      checked={settings.framing.flip_horizontal}
                      onChange={(event) => updateFraming({ flip_horizontal: event.target.checked })}
                    />
                    水平镜像翻转
                  </label>
                </div>
              </div>
            )}
          </div>
        </details>
      </div>

      <footer className="workbench-dock-footer">
        <button
          type="button"
          className="btn btn-secondary"
          disabled={syncAvailableCount < 1}
          title={syncAvailableCount > 0 ? `同步当前参数到其余 ${syncAvailableCount} 张照片` : "在底部胶片带多选或导入多张照片后可用"}
          onClick={onOpenSync}
        >
          <Copy size={14} /> 同步参数{syncAvailableCount > 0 ? ` (${syncAvailableCount})` : ""}
        </button>
        <button type="button" className="btn btn-primary" onClick={onGoDelivery}>
          <Upload size={14} /> 批量导出成片
        </button>
      </footer>
    </section>
  );
}

export function ExportSettings({
  recipe, onChange,
}: Pick<EditWorkbenchProps, "recipe" | "onChange">) {
  return (
    <div className="export-settings">
      <div className="edit-fields">
        <label className="field">
          <span>文件格式</span>
          <select
            value={recipe.export_format}
            onChange={(event) => onChange({
              ...recipe,
              export_format: event.target.value as WorkbenchRecipe["export_format"],
              export_bit_depth: event.target.value === "jpg" ? 8 : recipe.export_bit_depth,
            }, "文件格式")}
          >
            <option value="jpg">JPEG 8-bit</option>
            <option value="png">PNG</option>
            <option value="tiff">TIFF</option>
          </select>
        </label>
        <label className="field">
          <span>限制最长边</span>
          <select
            value={recipe.export_max_edge ?? ""}
            onChange={(event) => onChange(
              { ...recipe, export_max_edge: Number(event.target.value) || null },
              "最长边",
            )}
          >
            <option value="">原图尺寸</option>
            {[1080, 1920, 2560, 3840, 6000].map((size) => <option key={size} value={size}>{size} px</option>)}
          </select>
        </label>
        {recipe.export_format !== "jpg" && (
          <label className="field">
            <span>位深</span>
            <select
              value={recipe.export_bit_depth}
              onChange={(event) => onChange(
                { ...recipe, export_bit_depth: Number(event.target.value) as 8 | 16 },
                "导出位深",
              )}
            >
              <option value={8}>8 位 / 通道</option>
              <option value={16}>16 位 / 通道</option>
            </select>
          </label>
        )}
        {recipe.export_format === "tiff" && (
          <label className="field">
            <span>TIFF 压缩</span>
            <select
              value={recipe.tiff_compression}
              onChange={(event) => onChange(
                { ...recipe, tiff_compression: event.target.value as WorkbenchRecipe["tiff_compression"] },
                "TIFF 压缩",
              )}
            >
              <option value="none">无</option>
              <option value="lzw">LZW</option>
              <option value="deflate">Deflate</option>
            </select>
          </label>
        )}
      </div>
      {recipe.export_format === "jpg" && (
        <Range
          label="JPEG 质量"
          value={recipe.export_quality}
          min={1}
          max={100}
          step={1}
          scale={1}
          defaultValue={95}
          onChange={(value) => onChange({ ...recipe, export_quality: value }, "JPEG 质量")}
        />
      )}
      <div className="edit-checks">
        <label>
          <input
            type="checkbox"
            checked={recipe.create_proof}
            onChange={(event) => onChange({ ...recipe, create_proof: event.target.checked }, "生成对照图")}
          />
          生成 100% 对照图
        </label>
        <label>
          <input
            type="checkbox"
            checked={recipe.create_psd}
            onChange={(event) => onChange({ ...recipe, create_psd: event.target.checked }, "生成 PSD")}
          />
          生成分层 PSD
        </label>
      </div>
    </div>
  );
}

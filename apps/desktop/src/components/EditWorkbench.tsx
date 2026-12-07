import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Accessibility, Brush, Crop, Palette, Redo2, ScanFace, Sparkles, Sun, Undo2, WandSparkles } from "lucide-react";
import { clearFaceStrengths, setFaceStrength } from "../services/recipes";
import type { EditHistoryEntry } from "../services/workspace";
import { LocalBrushControls } from "./LocalBrushControls";
import type { LocalEditorState } from "./LocalBrushControls";
import { ManualRepairControls } from "./ManualRepairControls";
import type { ManualRepairActions } from "./ManualRepairControls";
import { LutLibrary } from "./LutLibrary";
import type {
  ColorAdjustments,
  DetailAdjustments,
  FaceRegion,
  FaceRetouchOverrides,
  EditSettings,
  FacialDetailModule,
  FacialDetailSettings,
  Framing,
  Hue,
  WorkbenchRecipe,
} from "../types/api";

type ColorScope = "color" | "subject" | "background" | "clothing";
type Panel = "Portrait" | "Body" | "Light" | "Color" | "Detail" | "Local" | "Repair" | "Frame";
type NumberField<T> = { [K in keyof T]: T[K] extends number ? K : never }[keyof T];
type RangeSpec<K> = { field: K; label: string; min: number; max: number; step?: number; scale?: number };

const PANELS = [
  ["Portrait", "人像", ScanFace], ["Body", "身体", Accessibility],
  ["Light", "光线", Sun], ["Color", "色彩", Palette],
  ["Detail", "细节", Sparkles], ["Local", "局部", Brush],
  ["Repair", "修复", WandSparkles], ["Frame", "构图", Crop],
] as const;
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
  { field: "white_point", label: "白点", min: 0.55, max: 1 },
  { field: "gamma", label: "伽马", min: 0.5, max: 2, scale: 1 },
];
const COLOR: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "temperature", label: "色温", min: -1, max: 1 },
  { field: "tint", label: "色调", min: -1, max: 1 },
  { field: "vibrance", label: "自然饱和度", min: -1, max: 1 },
  { field: "saturation", label: "饱和度", min: -1, max: 1 },
];
type PortraitField = keyof FaceRetouchOverrides | "warmth_shift" | "shadow_lift";
const NEUTRAL_GRAY: RangeSpec<PortraitField> = { field: "neutral_gray", label: "中性灰匀肤", min: 0, max: 1 };
const PORTRAIT: RangeSpec<PortraitField>[] = [
  { field: "blemish_removal", label: "祛瑕疵", min: 0, max: 1 },
  NEUTRAL_GRAY,
  { field: "skin_smoothing", label: "纹理磨皮", min: 0, max: 0.35 },
  { field: "preserve_texture", label: "保留皮肤纹理", min: 0.85, max: 1 },
  { field: "under_eye_cleanup", label: "提亮眼下", min: 0, max: 1 },
  { field: "dodge_burn", label: "面部光影", min: 0, max: 1 },
  { field: "eye_white", label: "提亮眼白", min: 0, max: 1 },
  { field: "teeth_whitening", label: "牙齿提亮", min: 0, max: 1 },
  { field: "lip_color", label: "唇色", min: 0, max: 1 },
  { field: "eyebrow_detail", label: "眉毛清晰度", min: 0, max: 1 },
  { field: "warmth_shift", label: "肤色冷暖", min: -1, max: 1 },
  { field: "shadow_lift", label: "肤色暗部", min: 0, max: 1 },
];
const PERSON: RangeSpec<PortraitField>[] = [
  { field: "blemish_removal", label: "祛瑕疵", min: 0, max: 1 },
  NEUTRAL_GRAY,
  { field: "skin_smoothing", label: "纹理磨皮", min: 0, max: 0.35 },
  { field: "preserve_texture", label: "保留皮肤纹理", min: 0.85, max: 1 },
  { field: "under_eye_cleanup", label: "提亮眼下", min: 0, max: 1 },
  { field: "dodge_burn", label: "面部光影", min: 0, max: 1 },
  { field: "eye_white", label: "提亮眼白", min: 0, max: 1 },
  { field: "teeth_whitening", label: "牙齿提亮", min: 0, max: 1 },
  { field: "lip_color", label: "唇色", min: 0, max: 1 },
  { field: "eyebrow_detail", label: "眉毛清晰度", min: 0, max: 1 },
];
const RESHAPE: RangeSpec<PortraitField>[] = [
  { field: "eye_size", label: "眼睛大小", min: -1, max: 1 },
  { field: "nose_width", label: "鼻宽", min: -1, max: 1 },
  { field: "mouth_width", label: "嘴宽", min: -1, max: 1 },
  { field: "jaw_slim", label: "下颌收窄", min: 0, max: 1 },
];
const BODY_SKIN: RangeSpec<PortraitField>[] = [
  { field: "body_skin_tone", label: "全身肤色统一", min: 0, max: 1 },
  { field: "body_skin_smoothing", label: "身体磨皮", min: 0, max: 1 },
  { field: "body_skin_evenness", label: "身体匀肤", min: 0, max: 1 },
];
const BODY_RESHAPE: RangeSpec<PortraitField>[] = [
  { field: "head_scale", label: "头部大小", min: -1, max: 1 },
  { field: "shoulder_width", label: "肩宽", min: -1, max: 1 },
  { field: "waist_slim", label: "收腰", min: 0, max: 1 },
  { field: "arm_slim", label: "瘦手臂", min: 0, max: 1 },
  { field: "hip_width", label: "胯宽", min: -1, max: 1 },
  { field: "leg_slim", label: "瘦腿", min: 0, max: 1 },
  { field: "leg_length", label: "腿长", min: -1, max: 1 },
];
const FACIAL_DETAILS: { field: keyof FacialDetailSettings; label: string }[] = [
  { field: "flyaway_removal", label: "祛碎发" },
  { field: "teeth_whitening", label: "自然牙齿美白" },
  { field: "catchlight", label: "提亮眼神光" },
];
const DETAIL: RangeSpec<keyof DetailAdjustments>[] = [
  { field: "clarity", label: "清晰度", min: -1, max: 1 },
  { field: "sharpening", label: "锐化", min: 0, max: 1 },
  { field: "noise_reduction", label: "降噪", min: 0, max: 1 },
  { field: "grain", label: "颗粒", min: 0, max: 1 },
];
const HUES: { key: Hue; color: string }[] = [
  { key: "red", color: "#e96b64" }, { key: "orange", color: "#ec9a52" },
  { key: "yellow", color: "#e7c84e" }, { key: "green", color: "#71bd73" },
  { key: "aqua", color: "#4ec1c0" }, { key: "blue", color: "#688cea" },
  { key: "purple", color: "#9b77d9" }, { key: "magenta", color: "#cf79a9" },
];
const CURVE_LABELS = ["黑场", "阴影", "中间调", "高光", "白场"];
const ASPECT_RATIOS: Framing["aspect_ratio"][] = ["original", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "16:9"];

function Range({
  label, value, min, max, step = 0.01, scale = 100, disabled = false, onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}) {
  return (
    <label className="edit-range">
      <span>{label}</span>
      <output>{(value * scale).toFixed(scale === 1 && step < 1 ? 2 : 0)}</output>
      <input type="range" aria-label={label} min={min} max={max} step={step} value={value} disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}

interface EditWorkbenchProps {
  recipe: WorkbenchRecipe;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
  onReset: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  historyEntries: EditHistoryEntry[];
  historyIndex: number;
  onHistorySelect: (index: number) => void;
  presetControls: ReactNode;
  colorMatchControls: ReactNode;
  histogram?: number[];
  faceRegions: FaceRegion[];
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
}

export function EditWorkbench({
  recipe, onChange, onReset, canUndo, canRedo, onUndo, onRedo,
  historyEntries, historyIndex, onHistorySelect,
  presetControls, colorMatchControls, histogram, faceRegions, bodyFaceIndices, bodyToneAvailable,
  selectedFace, geometryAvailable, onSelectFace,
  localEditorState, onLocalEditorState, onLocalSettings, manualRepair, previewReady,
  clothingCoverage, clothingMaskAvailable, showClothingMask, onShowClothingMask,
}: EditWorkbenchProps) {
  const [panel, setPanel] = useState<Panel>("Portrait");
  const controls = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (controls.current) controls.current.scrollTop = 0;
  }, [panel]);
  useEffect(() => {
    if (panel === "Local" && localEditorState.layerId) {
      onLocalEditorState({ toolActive: true });
    } else {
      onLocalEditorState({ toolActive: false });
    }
  }, [panel, localEditorState.layerId, onLocalEditorState]);
  const [scope, setScope] = useState<ColorScope>("color");
  const [hue, setHue] = useState<Hue>("blue");
  const settings = recipe.adjustments;
  const color = settings[scope];
  const band = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...color.hsl[hue] };
  const peak = histogram ? Math.max(...histogram, 1) : 1;
  const updateColor = (partial: Partial<ColorAdjustments>, label = "Color") =>
    onChange({ ...recipe, adjustments: { ...settings, [scope]: { ...color, ...partial } } }, label);
  const updateFraming = (partial: Partial<Framing>, label = "Framing") =>
    onChange(
      { ...recipe, adjustments: { ...settings, framing: { ...settings.framing, ...partial } } },
      label,
    );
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
  const colorSliders = (specs: typeof TONE) => specs.map(({ field, ...range }) => (
    <Range key={field} {...range} value={color[field]}
      onChange={(value) => updateColor({ [field]: value }, range.label)} />
  ));
  const currentFaceEdit = selectedFace === null ? undefined
    : recipe.face_edits.find((edit) => edit.face_index === selectedFace);
  const geometryEnabled = geometryAvailable && recipe.strength_overrides.allow_face_reshape;
  const bodyGeometryEnabled = geometryAvailable && recipe.strength_overrides.allow_body_reshape;
  const bodyUnavailable = selectedFace !== null && bodyFaceIndices.length > 0 &&
    !bodyFaceIndices.includes(selectedFace);
  const hasBodyToneSubject = selectedFace === null
    ? bodyFaceIndices.some((index) => index !== null)
    : bodyFaceIndices.includes(selectedFace);
  const bodyToneDisabled = !bodyToneAvailable || (previewReady && !hasBodyToneSubject);
  const portraitSpecs = [
    ...(selectedFace === null ? PORTRAIT : PERSON),
    ...(geometryEnabled ? RESHAPE : []),
  ];
  const portraitValue = (field: PortraitField) => {
    if (selectedFace !== null && field !== "warmth_shift" && field !== "shadow_lift") {
      return currentFaceEdit?.overrides[field] ?? recipe.strength_overrides[field];
    }
    return recipe.strength_overrides[field];
  };
  const updatePortrait = (field: PortraitField, value: number, label: string) => {
    if (selectedFace !== null && field !== "warmth_shift" && field !== "shadow_lift") {
      onChange(
        setFaceStrength(recipe, selectedFace, field, value),
        `Person ${selectedFace + 1} ${label}`,
      );
    } else {
      onChange({
        ...recipe,
        strength_overrides: { ...recipe.strength_overrides, [field]: value },
      }, label);
    }
  };

  const personControls = (
    <div className="person-retouch-head">
      <label className="field person-select"><span>修饰对象</span>
        <select aria-label="修饰对象" value={selectedFace ?? "all"}
          disabled={faceRegions.length === 0}
          onChange={(event) => onSelectFace(event.target.value === "all" ? null : Number(event.target.value))}>
          <option value="all">所有人物</option>
          {faceRegions.map((region) => (
            <option key={region.face_index} value={region.face_index}>
              人物 {region.face_index + 1}
            </option>
          ))}
        </select>
      </label>
      {selectedFace !== null && currentFaceEdit && (
        <button type="button" className="link-btn"
          onClick={() => onChange(
            clearFaceStrengths(recipe, selectedFace),
            `Reset person ${selectedFace + 1}`,
          )}>使用全局参数</button>
      )}
    </div>
  );

  return (
    <section className="edit-workbench" aria-label="调节工具">
      <div className="adjustments-head">
        <div className="section-header-row">
          <h2 className="inspector-title">调节</h2>
          <div className="edit-history-actions">
            <button type="button" className="link-btn icon-link" disabled={!canUndo} onClick={onUndo} title="撤销 (Ctrl+Z)" aria-label="撤销">
              <Undo2 size={16} />
            </button>
            <button type="button" className="link-btn icon-link" disabled={!canRedo} onClick={onRedo} title="重做 (Ctrl+Shift+Z)" aria-label="重做">
              <Redo2 size={16} />
            </button>
            <button type="button" className="link-btn" onClick={onReset}>重置</button>
          </div>
        </div>
        {historyEntries.length > 1 && (
          <select className="edit-history-select" aria-label="调节历史" value={historyIndex}
            onChange={(event) => onHistorySelect(Number(event.target.value))}>
            {historyEntries.map((entry, index) => (
              <option key={entry.id} value={index}>{index + 1}. {entry.label}</option>
            ))}
          </select>
        )}
        <div className="workbench-tabs" role="group" aria-label="工具分类">
          {PANELS.map(([name, label, Icon]) => (
            <button key={name} type="button" aria-pressed={name === panel} onClick={() => {
              setPanel(name);
              if (name === "Repair" && !manualRepair.state.tool) manualRepair.onState({ tool: "heal" });
              if (name !== "Repair" && manualRepair.state.tool) manualRepair.onState({ tool: null });
              if (name !== "Local" && localEditorState.toolActive) onLocalEditorState({ toolActive: false });
            }}><Icon size={16} aria-hidden="true" />{label}</button>
          ))}
        </div>

      </div>
      <div className="adjustments-content" ref={controls}>
        <div hidden={panel !== "Portrait"}>{presetControls}</div>
        {(panel === "Light" || panel === "Color") && (
          <div className="edit-tabs edit-scopes" role="group" aria-label="调节区域">
            {(["color", "subject", "background", "clothing"] as const).map((name) => (
              <button type="button" key={name} aria-pressed={scope === name} onClick={() => setScope(name)}>
                {{ color: "全图", subject: "主体", background: "背景", clothing: "衣物" }[name]}
              </button>
            ))}
          </div>
        )}

        {scope === "clothing" && (panel === "Light" || panel === "Color") && (
          <div className="semantic-clothing-controls">
            <div className={`person-hint ${clothingCoverage !== null && clothingCoverage < 0.001 ? "text-warn" : ""}`}
              role="status">
              {clothingCoverage === null
                ? "刷新预览以检测衣物。"
                : clothingCoverage < 0.001
                  ? "未检测到可靠的衣物区域。"
                  : `衣物覆盖画面的 ${(clothingCoverage * 100).toFixed(1)}%。`}
            </div>
            <label className="geometry-toggle">
              <input type="checkbox" aria-label="显示衣物蒙版"
                disabled={!clothingMaskAvailable} checked={showClothingMask}
                onChange={(event) => onShowClothingMask(event.target.checked)} />
              显示衣物蒙版
            </label>
          </div>
        )}

        {panel === "Portrait" && (
          <>
            {personControls}
            <div className="person-hint">
              {faceRegions.length === 0
                ? "生成预览后可选择单个人物。"
                : selectedFace === null
                  ? `检测到 ${faceRegions.length} 人，可在照片上点选。`
                  : `正在调节人物 ${selectedFace + 1}。`}
            </div>
            <label
              className="geometry-toggle"
              title="成人影棚人像模式可用，儿童安全预设禁用。"
            >
              <input
                type="checkbox"
                disabled={!geometryAvailable}
                checked={geometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: {
                    ...recipe.strength_overrides,
                    allow_face_reshape: event.target.checked,
                  },
                }, "Face geometry permission")}
              />
              启用成人脸部塑形
            </label>
            {portraitSpecs.map(({ field, ...range }) => (
              <Range key={field} {...range} value={portraitValue(field)}
                onChange={(value) => updatePortrait(field, value, range.label)} />
            ))}
            <details className="edit-details facial-detail-pack" open>
              <summary>人像细节</summary>
              {FACIAL_DETAILS.map(({ field, label }) => (
                <div className="facial-detail-control" key={field}>
                  <label className="detail-toggle">
                    <input type="checkbox" checked={settings.facial_details[field].enabled}
                      onChange={(event) => updateFacial(field, { enabled: event.target.checked })} />
                    <span>{label}</span>
                  </label>
                  <Range label={`${label}强度`} min={0} max={1}
                    value={settings.facial_details[field].strength}
                    onChange={(value) => updateFacial(field, { strength: value })} />
                </div>
              ))}
            </details>
          </>
        )}

        {panel === "Body" && (
          <>
            {personControls}
            <div className="person-hint">
              {bodyUnavailable
                ? `未找到人物 ${selectedFace! + 1} 的可靠姿态。`
                : bodyFaceIndices.length > 0
                  ? `检测到 ${bodyFaceIndices.length} 个身体姿态。`
                  : "使用全身照预览可检测姿态。"}
            </div>
            {BODY_SKIN.map(({ field, ...range }) => (
              <Range key={field} {...range} value={portraitValue(field)}
                disabled={field === "body_skin_tone" ? bodyToneDisabled : bodyUnavailable}
                onChange={(value) => updatePortrait(field, value, range.label)} />
            ))}
            {!bodyToneAvailable && (
              <div role="status" className="person-hint text-warn">全身肤色统一需要安装姿态和皮肤分割模型。</div>
            )}
            {bodyToneAvailable && previewReady && !hasBodyToneSubject && (
              <div role="status" className="person-hint">全身肤色统一需要识别到同一人的脸部和身体。</div>
            )}
            <label className="geometry-toggle"
              title="成人影棚人像模式可用，儿童安全预设禁用。">
              <input type="checkbox" disabled={!geometryAvailable || bodyUnavailable}
                checked={bodyGeometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: {
                    ...recipe.strength_overrides,
                    allow_body_reshape: event.target.checked,
                  },
                }, "Body geometry permission")} />
              启用成人体态塑形
            </label>
            {bodyGeometryEnabled && (
              <>
                {BODY_RESHAPE.map(({ field, ...range }) => (
                  <Range key={field} {...range} value={portraitValue(field)} disabled={bodyUnavailable}
                    onChange={(value) => updatePortrait(field, value, range.label)} />
                ))}
              </>
            )}
          </>
        )}

        {panel === "Light" && (
          <>
            {scope === "background" && (
              <>
                <Range label="背景虚化" min={0} max={1} value={settings.background_blur}
                  onChange={(value) => onChange({
                    ...recipe, adjustments: { ...settings, background_blur: value },
                  }, "背景虚化")} />
              </>
            )}
            {histogram && <div className="exposure-histogram" role="img" aria-label="亮度直方图">
              {histogram.map((value, index) => (
                <span key={index} style={{ height: `${100 * Math.sqrt(value / peak)}%` }} />
              ))}
            </div>}
            {colorSliders(TONE)}
            <details className="edit-details">
              <summary>色阶</summary>
              {colorSliders(LEVELS)}
            </details>
            <details className="edit-details">
              <summary>曲线</summary>
              {CURVE_LABELS.map((label, index) => (
                <Range key={label} label={label} min={0} max={1} value={color.curve[index]}
                  onChange={(value) => {
                    const curve = [...color.curve] as ColorAdjustments["curve"];
                    curve[index] = value;
                    updateColor({ curve }, `Tone curve ${label}`);
                  }} />
              ))}
            </details>
          </>
        )}

        {panel === "Color" && (
          <>
            {scope === "color" && (
              <LutLibrary settings={settings.lut} onChange={(lut, label) =>
                onLocalSettings({ ...settings, lut }, label)} />
            )}
            {colorSliders(COLOR)}
            <details className="edit-details" open>
              <summary>HSL</summary>
              <div className="hue-swatches" role="group" aria-label="HSL color">
                {HUES.map(({ key, color: swatch }) => (
                  <button key={key} type="button" aria-label={key} title={key} aria-pressed={key === hue}
                    style={{ backgroundColor: swatch }} onClick={() => setHue(key)} />
                ))}
              </div>
              <Range label="色相 (°)" min={-45} max={45} step={1} scale={1} value={band.hue}
                onChange={(value) => updateBand("hue", value)} />
              <Range label="饱和度" min={-1} max={1} value={band.saturation}
                onChange={(value) => updateBand("saturation", value)} />
              <Range label="明度" min={-1} max={1} value={band.lightness}
                onChange={(value) => updateBand("lightness", value)} />
              <Range label="饱和度上限" min={0} max={1} value={band.saturation_limit}
                onChange={(value) => updateBand("saturation_limit", value)} />
            </details>
            {scope === "color" && colorMatchControls}
          </>
        )}

        {panel === "Detail" && DETAIL.map(({ field, ...range }) => (
          <Range key={field} {...range} value={settings.detail[field]}
            onChange={(value) => onChange({
              ...recipe, adjustments: { ...settings, detail: { ...settings.detail, [field]: value } },
            }, range.label)} />
        ))}

        {panel === "Local" && (
          <LocalBrushControls settings={settings} state={localEditorState}
            onState={onLocalEditorState} onChange={onLocalSettings} previewReady={previewReady} />
        )}
        {panel === "Repair" && (
          <ManualRepairControls {...manualRepair} settings={settings}
            previewReady={previewReady} faceCount={faceRegions.length} />
        )}

        {panel === "Frame" && (
          <>
            <div className="edit-fields">
              <label className="field"><span>裁剪比例</span>
                <select aria-label="裁剪比例" value={settings.framing.aspect_ratio}
                  onChange={(event) => updateFraming({ aspect_ratio: event.target.value as Framing["aspect_ratio"] })}>
                  {ASPECT_RATIOS.map((ratio) => <option key={ratio} value={ratio}>{ratio === "original" ? "原始比例" : ratio}</option>)}
                </select>
              </label>
              <label className="field"><span>旋转</span>
                <select aria-label="旋转" value={settings.framing.rotation}
                  onChange={(event) => updateFraming({ rotation: Number(event.target.value) as Framing["rotation"] })}>
                  {[0, 90, 180, 270].map((angle) => <option key={angle} value={angle}>{angle}°</option>)}
                </select>
              </label>
            </div>
            <div className="edit-checks">
              <label><input type="checkbox" checked={settings.framing.flip_horizontal}
                onChange={(event) => updateFraming({ flip_horizontal: event.target.checked })} /> 水平翻转</label>
            </div>
          </>
        )}
      </div>
    </section>
  );
}

export function ExportSettings({
  recipe, onChange,
}: Pick<EditWorkbenchProps, "recipe" | "onChange">) {
  return (
    <div className="export-settings">
      <div className="edit-fields">
        <label className="field"><span>文件格式</span>
          <select value={recipe.export_format} onChange={(event) => onChange({
            ...recipe,
            export_format: event.target.value as WorkbenchRecipe["export_format"],
            export_bit_depth: event.target.value === "jpg" ? 8 : recipe.export_bit_depth,
          }, "文件格式")}>
            <option value="jpg">JPEG 8-bit</option><option value="png">PNG</option><option value="tiff">TIFF</option>
          </select>
        </label>
        <label className="field"><span>限制最长边</span>
          <select value={recipe.export_max_edge ?? ""} onChange={(event) => onChange(
            { ...recipe, export_max_edge: Number(event.target.value) || null }, "最长边",
          )}>
            <option value="">原图尺寸</option>
            {[1080, 1920, 2560, 3840, 6000].map((size) => <option key={size} value={size}>{size} px</option>)}
          </select>
        </label>
        {recipe.export_format !== "jpg" && (
          <label className="field"><span>位深</span>
            <select value={recipe.export_bit_depth} onChange={(event) => onChange(
              { ...recipe, export_bit_depth: Number(event.target.value) as 8 | 16 }, "导出位深",
            )}>
              <option value={8}>8 位 / 通道</option><option value={16}>16 位 / 通道</option>
            </select>
          </label>
        )}
        {recipe.export_format === "tiff" && (
          <label className="field"><span>TIFF 压缩</span>
            <select value={recipe.tiff_compression} onChange={(event) => onChange(
              { ...recipe, tiff_compression: event.target.value as WorkbenchRecipe["tiff_compression"] }, "TIFF 压缩",
            )}>
              <option value="none">无</option><option value="lzw">LZW</option><option value="deflate">Deflate</option>
            </select>
          </label>
        )}
      </div>
      {recipe.export_format === "jpg" && <Range label="JPEG 质量" value={recipe.export_quality}
        min={1} max={100} step={1} scale={1}
        onChange={(value) => onChange({ ...recipe, export_quality: value }, "JPEG 质量")} />}
      <div className="edit-checks">
        <label><input type="checkbox" checked={recipe.create_proof}
          onChange={(event) => onChange({ ...recipe, create_proof: event.target.checked }, "生成对照图")} /> 生成对照图</label>
        <label><input type="checkbox" checked={recipe.create_psd}
          onChange={(event) => onChange({ ...recipe, create_psd: event.target.checked }, "生成 PSD")} /> 生成 PSD</label>
      </div>
    </div>
  );
}

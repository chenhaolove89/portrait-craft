import { useState } from "react";
import {
  Brush,
  CircleDot,
  CloudSun,
  Eraser,
  Eye,
  EyeOff,
  Image as ImageIcon,
  Pipette,
  Plus,
  Scissors,
  Shirt,
  SlidersHorizontal,
  Smile,
  Sparkles,
  Trash2,
  UserRound,
} from "lucide-react";
import { rgbNormToCss } from "../services/colorMath";
import {
  createLocalLayer,
  DEFAULT_LINEAR_GRADIENT,
  DEFAULT_RADIAL_GRADIENT,
  defaultRangeMask,
  isSemanticLocalMaskType,
  SEMANTIC_LOCAL_MASK_SPECS,
  updateLocalLayer,
} from "../services/local";
import type {
  BrushSettings,
  EditSettings,
  LocalMaskBoolOp,
  LocalMaskModifier,
  LocalMaskType,
  LocalToneAdjustments,
  RangeMaskMode,
  RangeMaskSettings,
  SemanticLocalMaskType,
} from "../types/api";
import { OpticalSlider } from "./OpticalSlider";
import { CollapsibleDetails } from "./workbench/CollapsibleDetails";

export interface LocalEditorState {
  layerId: string | null;
  toolActive: boolean;
  showMask: boolean;
  brush: BrushSettings;
  brushRefine?: boolean;
  colorRangePicker?: boolean;
  pressureSensitivity?: number;
  interactivePointLabel?: 0 | 1;
}

interface LocalBrushControlsProps {
  settings: EditSettings;
  state: LocalEditorState;
  onState: (patch: Partial<LocalEditorState>) => void;
  onChange: (settings: EditSettings, label?: string) => void;
  previewReady: boolean;
}

interface LocalSliderSpec {
  field: keyof LocalToneAdjustments;
  label: string;
  min: number;
  max: number;
  step: number;
  scale?: number;
  suffix?: string;
  hint?: string;
}

const TONE_SLIDERS: LocalSliderSpec[] = [
  { field: "exposure", label: "曝光 (EV)", min: -4, max: 4, step: 0.05, scale: 1 },
  { field: "contrast", label: "对比度", min: -1, max: 1, step: 0.01 },
  { field: "highlights", label: "高光", min: -1, max: 1, step: 0.01 },
  { field: "shadows", label: "阴影", min: -1, max: 1, step: 0.01 },
  { field: "whites", label: "白色色阶", min: -1, max: 1, step: 0.01 },
  { field: "blacks", label: "黑色色阶", min: -1, max: 1, step: 0.01 },
  { field: "temperature", label: "色温", min: -1, max: 1, step: 0.01 },
  { field: "tint", label: "色调", min: -1, max: 1, step: 0.01 },
  { field: "saturation", label: "饱和度", min: -1, max: 1, step: 0.01 },
  {
    field: "hue_shift",
    label: "色相偏移 (°)",
    min: -180,
    max: 180,
    step: 1,
    scale: 1,
    suffix: "°",
    hint: "保护低饱和灰白与高光反光，精准微调唇色/衣物/天空色相",
  },
];

const TEXTURE_SLIDERS: LocalSliderSpec[] = [
  {
    field: "clarity",
    label: "局部清晰度",
    min: -1,
    max: 1,
    step: 0.01,
    hint: "按原图物理尺寸归一化卷积核，预览与 16-bit 导出尺度 1:1 同步",
  },
  {
    field: "sharpness",
    label: "局部锐化",
    min: 0,
    max: 1,
    step: 0.01,
    hint: "边缘门控精准锐化虹膜、睫毛、发丝或服装纹理，不放大皮肤底噪",
  },
  {
    field: "dehaze",
    label: "局部去雾",
    min: -1,
    max: 1,
    step: 0.01,
    hint: "正值去除天空/远景灰雾，负值营造柔和梦幻氛围光晕",
  },
];

const MASK_TYPE_LABEL: Record<LocalMaskType, string> = {
  brush: "画笔",
  linear_gradient: "线性渐变",
  radial_gradient: "径向渐变",
  interactive_ai: "AI 点选",
  subject: "主体",
  background: "背景",
  face_skin: "面部皮肤",
  body_skin: "身体皮肤",
  hair: "头发",
  lips: "嘴唇",
  eyes: "虹膜与眼白",
  eyebrows: "眉毛",
  clothing: "衣物",
  sky: "天空",
};

const MODIFIER_KIND_OPTIONS: ReadonlyArray<{ id: Exclude<LocalMaskType, "brush">; label: string }> = [
  { id: "linear_gradient", label: "线性渐变" },
  { id: "radial_gradient", label: "径向渐变" },
  { id: "subject", label: "主体" },
  { id: "background", label: "背景" },
  ...SEMANTIC_LOCAL_MASK_SPECS.map((s) => ({ id: s.id, label: s.label })),
];

const BOOL_OP_LABELS: Record<LocalMaskBoolOp, string> = {
  add: "＋ 加选",
  subtract: "− 扣除",
  intersect: "∩ 相交",
};

const RANGE_MODE_OPTIONS: ReadonlyArray<{ id: RangeMaskMode; label: string }> = [
  { id: "none", label: "无限定" },
  { id: "luminance", label: "明度范围" },
  { id: "color", label: "颜色范围" },
];

function semanticIcon(id: SemanticLocalMaskType) {
  switch (id) {
    case "face_skin":
    case "body_skin":
      return <UserRound size={11} aria-hidden="true" />;
    case "hair":
      return <Scissors size={11} aria-hidden="true" />;
    case "lips":
      return <Smile size={11} aria-hidden="true" />;
    case "eyes":
      return <Eye size={11} aria-hidden="true" />;
    case "eyebrows":
      return <Sparkles size={11} aria-hidden="true" />;
    case "clothing":
      return <Shirt size={11} aria-hidden="true" />;
    case "sky":
      return <CloudSun size={11} aria-hidden="true" />;
  }
}

export function LocalBrushControls({
  settings, state, onState, onChange, previewReady,
}: LocalBrushControlsProps) {
  const [newModOp, setNewModOp] = useState<LocalMaskBoolOp>("subtract");
  const [newModKind, setNewModKind] = useState<Exclude<LocalMaskType, "brush">>("linear_gradient");

  const layers = settings.local_adjustments;
  const layer = layers.find((candidate) => candidate.id === state.layerId);
  const maskType: LocalMaskType = layer?.mask_type ?? "brush";
  const invert = layer?.invert === true;
  const isPureBrush = maskType === "brush";
  const isGradient = maskType === "linear_gradient" || maskType === "radial_gradient";
  const isInteractiveAi = maskType === "interactive_ai";
  const isSemantic = isSemanticLocalMaskType(maskType) || maskType === "subject" || maskType === "background" || isInteractiveAi;
  const brushRefineActive = Boolean(state.brushRefine && !isPureBrush);
  const showBrushControls = isPureBrush || brushRefineActive;
  const rangeMask: RangeMaskSettings = layer?.range_mask ?? defaultRangeMask();
  const colorPickerActive = Boolean(state.colorRangePicker && layer && rangeMask.mode === "color");
  const modifiers: LocalMaskModifier[] = layer?.modifiers ?? [];

  const update = (label: string, change: (current: NonNullable<typeof layer>) => NonNullable<typeof layer>) => {
    if (!layer) return;
    onChange({ ...settings, local_adjustments: updateLocalLayer(layers, layer.id, change) }, label);
  };

  const updateRange = (label: string, patch: Partial<RangeMaskSettings>) => {
    update(label, (current) => {
      const merged: RangeMaskSettings = {
        ...(current.range_mask ?? defaultRangeMask()),
        ...patch,
      };
      if (merged.min_luma > merged.max_luma) {
        if ("min_luma" in patch) merged.max_luma = merged.min_luma;
        else merged.min_luma = merged.max_luma;
      }
      return { ...current, range_mask: merged };
    });
  };

  const addLayer = (kind: LocalMaskType) => {
    const created = createLocalLayer(crypto.randomUUID(), layers.length, kind);
    onChange(
      { ...settings, local_adjustments: [...layers, created] },
      `新建${MASK_TYPE_LABEL[kind]}局部蒙版`,
    );
    onState({
      layerId: created.id,
      toolActive: true,
      showMask: true,
      brushRefine: false,
      colorRangePicker: false,
    });
  };

  const addModifier = () => {
    if (!layer || modifiers.length >= 8) return;
    const mod: LocalMaskModifier = {
      op: newModOp,
      kind: newModKind,
      invert: false,
      feather: isSemanticLocalMaskType(newModKind) ? 0.06 : 0,
      linear_gradient: newModKind === "linear_gradient"
        ? { start: [...DEFAULT_LINEAR_GRADIENT.start], end: [...DEFAULT_LINEAR_GRADIENT.end] }
        : null,
      radial_gradient: newModKind === "radial_gradient"
        ? { ...DEFAULT_RADIAL_GRADIENT, radii: [...DEFAULT_RADIAL_GRADIENT.radii] }
        : null,
    };
    update(`复合蒙版：${BOOL_OP_LABELS[newModOp]} ${MASK_TYPE_LABEL[newModKind]}`, (current) => ({
      ...current,
      modifiers: [...(current.modifiers ?? []), mod],
    }));
  };

  const semanticHint = SEMANTIC_LOCAL_MASK_SPECS.find((s) => s.id === maskType)?.hint;

  return (
    <div className="local-controls">
      <div className="local-layer-head">
        <label className="field person-select"><span>局部调整图层（AI 语义蒙版 2.0）</span>
          <select aria-label="局部图层" value={layer?.id ?? ""}
            onChange={(event) => onState({
              layerId: event.target.value || null,
              toolActive: !!event.target.value,
              brushRefine: false,
              colorRangePicker: false,
            })}>
            <option value="">选择图层</option>
            {layers.map((item) => {
              const kind = item.mask_type ?? "brush";
              const refineSuffix = kind !== "brush" && item.strokes.length > 0 ? `+${item.strokes.length}笔` : "";
              const modSuffix = item.modifiers && item.modifiers.length > 0 ? ` · ${item.modifiers.length}复合` : "";
              const rangeSuffix = item.range_mask && item.range_mask.mode !== "none"
                ? (item.range_mask.mode === "luminance" ? " · 明度" : " · 颜色")
                : "";
              const tag = kind === "brush"
                ? `${MASK_TYPE_LABEL[kind]} ${item.strokes.length}`
                : `${MASK_TYPE_LABEL[kind]}${refineSuffix}`;
              return (
                <option key={item.id} value={item.id}>
                  {item.name} ({tag}{modSuffix}{rangeSuffix}{item.invert ? " · 反选" : ""})
                </option>
              );
            })}
          </select>
        </label>

        <div className="local-add-group local-add-group-5" role="group" aria-label="新增基础局部蒙版图层">
          <button type="button" className="btn btn-glass btn-xs" title="新增手绘画笔局部图层"
            aria-label="新增局部图层" disabled={layers.length >= 8} onClick={() => addLayer("brush")}>
            <Plus size={11} aria-hidden="true" /> 画笔
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="新增线性渐变局部图层（天空压暗 / 地面提亮）"
            aria-label="新增线性渐变图层" disabled={layers.length >= 8} onClick={() => addLayer("linear_gradient")}>
            <SlidersHorizontal size={11} aria-hidden="true" /> 线性
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="新增径向渐变局部图层（主体聚光 / 压暗四周）"
            aria-label="新增径向渐变图层" disabled={layers.length >= 8} onClick={() => addLayer("radial_gradient")}>
            <CircleDot size={11} aria-hidden="true" /> 径向
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="一键复用发丝主体蒙版"
            aria-label="新增主体局部蒙版" disabled={layers.length >= 8} onClick={() => addLayer("subject")}>
            <UserRound size={11} aria-hidden="true" /> 主体
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="一键创建背景隔离局部蒙版"
            aria-label="新增背景局部蒙版" disabled={layers.length >= 8} onClick={() => addLayer("background")}>
            <ImageIcon size={11} aria-hidden="true" /> 背景
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="SAM 2.1 AI 点选/框选任意物体（花束/头纱/配饰/阴影）"
            aria-label="新增AI点选局部蒙版" disabled={layers.length >= 8} onClick={() => addLayer("interactive_ai")}>
            <Sparkles size={11} aria-hidden="true" /> AI点选
          </button>
        </div>

        <div className="local-semantic-box">
          <span className="local-semantic-title">AI 语义局部蒙版 2.0（8 类一键精修）</span>
          <div className="local-semantic-grid" role="group" aria-label="新增 8 类 AI 语义局部蒙版">
            {SEMANTIC_LOCAL_MASK_SPECS.map((spec) => (
              <button
                key={spec.id}
                type="button"
                className="btn btn-glass btn-xs local-semantic-btn"
                title={`${spec.label}：${spec.hint}`}
                aria-label={`新增${spec.label}AI语义蒙版`}
                disabled={layers.length >= 8}
                onClick={() => addLayer(spec.id)}
              >
                {semanticIcon(spec.id)}
                <span>{spec.shortLabel}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="person-hint">
        {!previewReady
          ? "请先生成预览。"
          : colorPickerActive
            ? "颜色范围吸管已就绪 · 请在画布点击目标颜色（如树叶绿或肤色）。"
            : brushRefineActive
              ? `笔刷修边模式（${state.brush.mode === "erase" ? "扣除擦除" : "加选补涂"}）· 支持数位板压感轻重运笔。`
              : semanticHint
                ? `${semanticHint} · 可自由羽化、反选或叠加笔刷/渐变/范围布尔加减。`
                : maskType === "linear_gradient"
                  ? "在画布拖动起/终点调整渐变；可随时开启「笔刷修边」擦除头顶误压区。"
                  : maskType === "radial_gradient"
                    ? "拖拽椭圆轴点/旋转柄精调聚光域；支持叠加笔刷加减修边。"
                    : maskType === "interactive_ai"
                      ? "SAM 2.1 交互分割：在画布左键点击目标（+）、右键/Alt点击排除（−），或拖拽框选任意花束/头纱/配饰。"
                      : maskType === "subject"
                      ? "已绑定发丝主体蒙版；可叠加画笔加选或扣除局部细节。"
                      : maskType === "background"
                        ? "已绑定背景蒙版；可叠加画笔加减或明度/颜色范围限定。"
                        : "在效果图上涂抹（支持数位板压感），可逐笔撤销。"}
      </div>

      {isPureBrush ? (
        <div className="edit-tabs" role="group" aria-label="局部笔刷模式">
          <button type="button" aria-pressed={state.brush.mode === "paint"} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: true, colorRangePicker: false, brush: { ...state.brush, mode: "paint" } })}>
            <Brush size={12} aria-hidden="true" /> 画笔
          </button>
          <button type="button" aria-pressed={state.brush.mode === "erase"} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: true, colorRangePicker: false, brush: { ...state.brush, mode: "erase" } })}>
            <Eraser size={12} aria-hidden="true" /> 橡皮
          </button>
          <button type="button" aria-pressed={state.toolActive} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: !state.toolActive, colorRangePicker: false })}>
            {state.toolActive ? "绘制中" : "开始绘制"}
          </button>
        </div>
      ) : layer ? (
        <>
          {isInteractiveAi && (
            <div className="local-refine-bar" role="group" aria-label="SAM 2.1 点选与框选控制">
              <button
                type="button"
                className={`btn btn-xs ${(state.interactivePointLabel ?? 1) === 1 && !brushRefineActive ? "btn-accent" : "btn-glass"}`}
                aria-pressed={(state.interactivePointLabel ?? 1) === 1 && !brushRefineActive}
                disabled={!previewReady}
                onClick={() => onState({ toolActive: true, showMask: true, brushRefine: false, colorRangePicker: false, interactivePointLabel: 1 })}
              >
                ＋ 正向点选
              </button>
              <button
                type="button"
                className={`btn btn-xs ${state.interactivePointLabel === 0 && !brushRefineActive ? "btn-accent" : "btn-glass"}`}
                aria-pressed={state.interactivePointLabel === 0 && !brushRefineActive}
                disabled={!previewReady}
                onClick={() => onState({ toolActive: true, showMask: true, brushRefine: false, colorRangePicker: false, interactivePointLabel: 0 })}
              >
                − 排除点选
              </button>
              {((layer.interactive_prompt?.points.length ?? 0) > 0 || Boolean(layer.interactive_prompt?.box)) && (
                <button
                  type="button"
                  className="link-btn"
                  title="清空当前 SAM 2.1 锚点与框选"
                  onClick={() =>
                    update("清空 AI 点选锚点", (current) => ({
                      ...current,
                      interactive_prompt: { points: [], labels: [], box: null },
                    }))
                  }
                >
                  重置锚点 ({layer.interactive_prompt?.points.length ?? 0})
                </button>
              )}
            </div>
          )}
          <div className="local-refine-bar" role="group" aria-label="复合蒙版笔刷加减修边">
          <button
            type="button"
            className={`btn btn-xs ${brushRefineActive && state.brush.mode === "paint" ? "btn-accent" : "btn-glass"}`}
            aria-pressed={brushRefineActive && state.brush.mode === "paint"}
            disabled={!previewReady}
            title="在当前蒙版上用画笔补涂加选"
            onClick={() => onState({
              toolActive: true,
              showMask: true,
              brushRefine: !(brushRefineActive && state.brush.mode === "paint"),
              colorRangePicker: false,
              brush: { ...state.brush, mode: "paint" },
            })}
          >
            <Brush size={11} aria-hidden="true" /> 笔刷加选
          </button>
          <button
            type="button"
            className={`btn btn-xs ${brushRefineActive && state.brush.mode === "erase" ? "btn-accent" : "btn-glass"}`}
            aria-pressed={brushRefineActive && state.brush.mode === "erase"}
            disabled={!previewReady}
            title="从当前蒙版中扣除擦除"
            onClick={() => onState({
              toolActive: true,
              showMask: true,
              brushRefine: !(brushRefineActive && state.brush.mode === "erase"),
              colorRangePicker: false,
              brush: { ...state.brush, mode: "erase" },
            })}
          >
            <Eraser size={11} aria-hidden="true" /> 笔刷扣除
          </button>
          {layer.strokes.length > 0 && (
            <button
              type="button"
              className="link-btn"
              title="清空此图层叠加的修边笔触"
              onClick={() => update("清空修边笔触", (current) => ({ ...current, strokes: [] }))}
            >
              清空修边 ({layer.strokes.length})
            </button>
          )}
        </div>
        </>
      ) : null}

      <fieldset className="local-fieldset" disabled={!layer}>
        {showBrushControls && (
          <>
            <OpticalSlider
              label="画笔大小"
              min={0.005}
              max={0.35}
              step={0.005}
              suffix="%"
              defaultValue={0.08}
              value={state.brush.size}
              disabled={!layer}
              hint="相对画面边长的笔刷直径比例"
              onChange={(val) => onState({ brush: { ...state.brush, size: val } })}
            />
            <OpticalSlider
              label="羽化"
              ariaLabel="画笔羽化"
              min={0}
              max={1}
              step={0.01}
              defaultValue={0.5}
              value={state.brush.feather}
              disabled={!layer}
              onChange={(val) => onState({ brush: { ...state.brush, feather: val } })}
            />
            <OpticalSlider
              label="流量"
              ariaLabel="笔刷流量"
              min={0.05}
              max={1}
              step={0.01}
              defaultValue={0.7}
              value={state.brush.flow}
              disabled={!layer}
              onChange={(val) => onState({ brush: { ...state.brush, flow: val } })}
            />
            <OpticalSlider
              label="数位板压感灵敏度"
              ariaLabel="数位板压感灵敏度"
              min={0}
              max={1}
              step={0.05}
              defaultValue={0.85}
              value={state.pressureSensitivity ?? 0.85}
              disabled={!layer}
              hint="接入 Wacom / 手写笔压感动态映射流量与不透明度，普通鼠标平滑回退定值"
              onChange={(val) => onState({ pressureSensitivity: val })}
            />
          </>
        )}

        {isSemantic && layer && (
          <OpticalSlider
            label="语义边缘羽化"
            ariaLabel="语义蒙版边缘羽化"
            min={0}
            max={1}
            step={0.01}
            defaultValue={
              maskType === "subject" || maskType === "background"
                ? 0
                : maskType === "interactive_ai"
                  ? 0.04
                  : 0.08
            }
            value={layer.feather ?? 0}
            onChange={(val) => update("语义蒙版羽化", (current) => ({ ...current, feather: val }))}
          />
        )}

        {maskType === "radial_gradient" && layer && !brushRefineActive && (
          <>
            <OpticalSlider
              label="径向羽化"
              min={0}
              max={1}
              step={0.01}
              defaultValue={0.5}
              value={(layer.radial_gradient ?? DEFAULT_RADIAL_GRADIENT).feather}
              onChange={(val) => update("径向渐变羽化", (current) => ({
                ...current,
                radial_gradient: { ...(current.radial_gradient ?? DEFAULT_RADIAL_GRADIENT), feather: val },
              }))}
            />
            <OpticalSlider
              label="椭圆旋转 (°)"
              min={-180}
              max={180}
              step={1}
              scale={1}
              defaultValue={0}
              value={(layer.radial_gradient ?? DEFAULT_RADIAL_GRADIENT).angle}
              onChange={(val) => update("径向渐变旋转", (current) => ({
                ...current,
                radial_gradient: { ...(current.radial_gradient ?? DEFAULT_RADIAL_GRADIENT), angle: val },
              }))}
            />
          </>
        )}

        <OpticalSlider
          label="图层不透明度"
          min={0}
          max={1}
          step={0.01}
          defaultValue={1}
          value={layer?.opacity ?? 1}
          disabled={!layer}
          onChange={(val) => update("图层不透明度", (current) => ({ ...current, opacity: val }))}
        />
      </fieldset>

      {layer && (
        <>
          <div className="local-layer-actions">
            <button type="button" className="link-btn icon-link"
              onClick={() => update(layer.visible ? "隐藏局部图层" : "显示局部图层", (current) => ({ ...current, visible: !current.visible }))}>
              {layer.visible ? <Eye size={13} aria-hidden="true" /> : <EyeOff size={13} aria-hidden="true" />} {layer.visible ? "可见" : "已隐藏"}
            </button>
            <label className="inline-check">
              <input
                type="checkbox"
                checked={invert}
                aria-label="反选蒙版"
                onChange={(event) => update(event.target.checked ? "反选局部蒙版" : "取消反选蒙版", (current) => ({
                  ...current,
                  invert: event.target.checked,
                }))}
              />
              反选蒙版
            </label>
            <label className="inline-check">
              <input type="checkbox" checked={state.showMask}
                onChange={(event) => onState({ showMask: event.target.checked })} />
              显示蒙版
            </label>
            {isPureBrush ? (
              <button type="button" className="link-btn" disabled={!layer.strokes.length}
                onClick={() => update("清空笔刷", (current) => ({ ...current, strokes: [] }))}>清空笔刷</button>
            ) : isGradient ? (
              <button
                type="button"
                className="link-btn"
                onClick={() => update("重置渐变位置", (current) => (
                  maskType === "linear_gradient"
                    ? { ...current, linear_gradient: { start: [...DEFAULT_LINEAR_GRADIENT.start], end: [...DEFAULT_LINEAR_GRADIENT.end] } }
                    : { ...current, radial_gradient: { ...DEFAULT_RADIAL_GRADIENT, radii: [...DEFAULT_RADIAL_GRADIENT.radii] } }
                ))}
              >
                重置渐变
              </button>
            ) : null}
            <button type="button" className="link-btn local-delete" title="删除图层后可撤销"
              onClick={() => {
                onChange({ ...settings, local_adjustments: layers.filter((item) => item.id !== layer.id) }, "删除局部图层");
                onState({ layerId: null, toolActive: false, brushRefine: false, colorRangePicker: false });
              }}><Trash2 size={12} aria-hidden="true" /> 删除</button>
          </div>

          <CollapsibleDetails
            className="edit-subdetails local-range-details"
            autoOpen={modifiers.length > 0}
            summary={`复合布尔蒙版（${modifiers.length > 0 ? `已叠加 ${modifiers.length} 项` : "加选 / 扣除 / 相交"}）`}
          >
            <div className="local-range-body">
              <div className="local-modifier-add-row">
                <select
                  aria-label="复合蒙版布尔运算"
                  value={newModOp}
                  onChange={(e) => setNewModOp(e.target.value as LocalMaskBoolOp)}
                >
                  <option value="subtract">− 扣除</option>
                  <option value="add">＋ 加选</option>
                  <option value="intersect">∩ 相交</option>
                </select>
                <select
                  aria-label="复合蒙版子类型"
                  value={newModKind}
                  onChange={(e) => setNewModKind(e.target.value as Exclude<LocalMaskType, "brush">)}
                >
                  {MODIFIER_KIND_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>{opt.label}</option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={modifiers.length >= 8}
                  onClick={addModifier}
                >
                  <Plus size={11} aria-hidden="true" /> 叠加
                </button>
              </div>
              {modifiers.length > 0 && (
                <div className="local-modifier-list">
                  {modifiers.map((mod, idx) => (
                    <div key={`${mod.op}-${mod.kind}-${idx}`} className="local-modifier-chip">
                      <span>{BOOL_OP_LABELS[mod.op]} · {MASK_TYPE_LABEL[mod.kind]}</span>
                      <button
                        type="button"
                        className="link-btn local-delete"
                        aria-label={`移除复合蒙版 ${MASK_TYPE_LABEL[mod.kind]}`}
                        onClick={() =>
                          update("移除复合子蒙版", (current) => ({
                            ...current,
                            modifiers: (current.modifiers ?? []).filter((_, i) => i !== idx),
                          }))
                        }
                      >
                        移除
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </CollapsibleDetails>

          <CollapsibleDetails
            className="edit-subdetails local-range-details"
            autoOpen={rangeMask.mode !== "none"}
            summary={`范围限定（${rangeMask.mode === "luminance" ? "明度范围" : rangeMask.mode === "color" ? "颜色范围" : "无"}）`}
          >
            <div className="local-range-body">
              <div className="local-range-modes" role="group" aria-label="范围蒙版模式">
                {RANGE_MODE_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`btn btn-xs ${rangeMask.mode === opt.id ? "btn-accent" : "btn-glass"}`}
                    aria-pressed={rangeMask.mode === opt.id}
                    onClick={() => {
                      updateRange(`范围蒙版：${opt.label}`, { mode: opt.id });
                      if (opt.id !== "color" && state.colorRangePicker) {
                        onState({ colorRangePicker: false });
                      }
                    }}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              {rangeMask.mode === "luminance" && (
                <div className="slider-stack">
                  <OpticalSlider
                    label="最小明度"
                    ariaLabel="范围限定最小明度"
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={0}
                    value={rangeMask.min_luma}
                    onChange={(val) => updateRange("明度范围下限", { min_luma: Math.round(val) })}
                  />
                  <OpticalSlider
                    label="最大明度"
                    ariaLabel="范围限定最大明度"
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={100}
                    value={rangeMask.max_luma}
                    onChange={(val) => updateRange("明度范围上限", { max_luma: Math.round(val) })}
                  />
                  <OpticalSlider
                    label="羽化平滑度"
                    ariaLabel="明度范围平滑度"
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={25}
                    value={rangeMask.smoothness}
                    onChange={(val) => updateRange("明度范围平滑度", { smoothness: Math.round(val) })}
                  />
                </div>
              )}

              {rangeMask.mode === "color" && (
                <div className="slider-stack">
                  <div className="color-range-picker-row">
                    <span
                      className="color-range-swatch"
                      style={{ backgroundColor: rgbNormToCss(rangeMask.target_rgb) }}
                      title={`目标 RGB: ${rangeMask.target_rgb.map((v) => Math.round(v * 255)).join(", ")}`}
                    />
                    <span className="color-range-rgb tnum">
                      RGB {rangeMask.target_rgb.map((v) => Math.round(v * 255)).join(" / ")}
                    </span>
                    <button
                      type="button"
                      className={`btn btn-xs ${colorPickerActive ? "btn-accent" : "btn-glass"}`}
                      aria-pressed={colorPickerActive}
                      disabled={!previewReady}
                      title="在画布上点选目标颜色"
                      onClick={() => onState({
                        toolActive: true,
                        showMask: true,
                        brushRefine: false,
                        colorRangePicker: !colorPickerActive,
                      })}
                    >
                      <Pipette size={11} aria-hidden="true" /> {colorPickerActive ? "画布取色中" : "画布吸管取色"}
                    </button>
                  </div>
                  <OpticalSlider
                    label="色彩容差"
                    ariaLabel="颜色范围容差"
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={35}
                    value={rangeMask.tolerance}
                    onChange={(val) => updateRange("颜色范围容差", { tolerance: Math.round(val) })}
                  />
                  <OpticalSlider
                    label="过渡平滑度"
                    ariaLabel="颜色范围平滑度"
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={25}
                    value={rangeMask.smoothness}
                    onChange={(val) => updateRange("颜色范围平滑度", { smoothness: Math.round(val) })}
                  />
                </div>
              )}
            </div>
          </CollapsibleDetails>

          <div className="local-slider-section">
            <span className="local-section-tag">局部光影与色彩</span>
            {TONE_SLIDERS.map(({ field, label, min, max, step, scale = 100, suffix, hint }) => (
              <OpticalSlider
                key={field}
                label={label}
                ariaLabel={`局部${label}`}
                min={min}
                max={max}
                step={step}
                scale={scale}
                suffix={suffix}
                hint={hint}
                defaultValue={0}
                value={layer.adjustments[field] ?? 0}
                onChange={(val) => update(`局部${label}`, (current) => ({
                  ...current, adjustments: { ...current.adjustments, [field]: val },
                }))}
              />
            ))}
          </div>

          <div className="local-slider-section">
            <span className="local-section-tag">局部质感（清晰度 / 锐化 / 去雾）</span>
            {TEXTURE_SLIDERS.map(({ field, label, min, max, step, scale = 100, hint }) => (
              <OpticalSlider
                key={field}
                label={label}
                ariaLabel={label}
                min={min}
                max={max}
                step={step}
                scale={scale}
                hint={hint}
                defaultValue={0}
                value={layer.adjustments[field] ?? 0}
                onChange={(val) => update(label, (current) => ({
                  ...current, adjustments: { ...current.adjustments, [field]: val },
                }))}
              />
            ))}
          </div>

          {layer.strokes.length >= 64 && <div className="person-hint text-warn">该图层笔触已达上限 (64)。新增图层可继续绘制。</div>}
        </>
      )}
    </div>
  );
}

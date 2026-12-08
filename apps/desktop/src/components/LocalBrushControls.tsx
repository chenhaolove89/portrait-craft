import {
  Brush,
  CircleDot,
  Eraser,
  Eye,
  EyeOff,
  Image as ImageIcon,
  Pipette,
  Plus,
  SlidersHorizontal,
  Trash2,
  UserRound,
} from "lucide-react";
import { rgbNormToCss } from "../services/colorMath";
import {
  createLocalLayer,
  DEFAULT_LINEAR_GRADIENT,
  DEFAULT_RADIAL_GRADIENT,
  defaultRangeMask,
  updateLocalLayer,
} from "../services/local";
import type {
  BrushSettings,
  EditSettings,
  LocalMaskType,
  LocalToneAdjustments,
  RangeMaskMode,
  RangeMaskSettings,
} from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

export interface LocalEditorState {
  layerId: string | null;
  toolActive: boolean;
  showMask: boolean;
  brush: BrushSettings;
  brushRefine?: boolean;
  colorRangePicker?: boolean;
}

interface LocalBrushControlsProps {
  settings: EditSettings;
  state: LocalEditorState;
  onState: (patch: Partial<LocalEditorState>) => void;
  onChange: (settings: EditSettings, label?: string) => void;
  previewReady: boolean;
}

const TONE: Array<{ field: keyof LocalToneAdjustments; label: string; scale?: number }> = [
  { field: "exposure", label: "曝光 (EV)", scale: 1 },
  { field: "contrast", label: "对比度" },
  { field: "highlights", label: "高光" },
  { field: "shadows", label: "阴影" },
  { field: "temperature", label: "色温" },
  { field: "tint", label: "色调" },
  { field: "saturation", label: "饱和度" },
];

const MASK_TYPE_LABEL: Record<LocalMaskType, string> = {
  brush: "画笔",
  linear_gradient: "线性渐变",
  radial_gradient: "径向渐变",
  subject: "主体",
  background: "背景",
};

const RANGE_MODE_OPTIONS: ReadonlyArray<{ id: RangeMaskMode; label: string }> = [
  { id: "none", label: "无限定" },
  { id: "luminance", label: "明度范围" },
  { id: "color", label: "颜色范围" },
];

export function LocalBrushControls({
  settings, state, onState, onChange, previewReady,
}: LocalBrushControlsProps) {
  const layers = settings.local_adjustments;
  const layer = layers.find((candidate) => candidate.id === state.layerId);
  const maskType: LocalMaskType = layer?.mask_type ?? "brush";
  const invert = layer?.invert === true;
  const isPureBrush = maskType === "brush";
  const isGradient = maskType === "linear_gradient" || maskType === "radial_gradient";
  const brushRefineActive = Boolean(state.brushRefine && !isPureBrush);
  const showBrushControls = isPureBrush || brushRefineActive;
  const rangeMask: RangeMaskSettings = layer?.range_mask ?? defaultRangeMask();
  const colorPickerActive = Boolean(state.colorRangePicker && layer && rangeMask.mode === "color");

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
    const labelMap: Record<LocalMaskType, string> = {
      brush: "新建手绘画笔图层",
      linear_gradient: "新建线性渐变图层",
      radial_gradient: "新建径向渐变图层",
      subject: "新建主体局部蒙版",
      background: "新建背景局部蒙版",
    };
    onChange({ ...settings, local_adjustments: [...layers, created] }, labelMap[kind]);
    onState({
      layerId: created.id,
      toolActive: true,
      showMask: true,
      brushRefine: kind === "subject" || kind === "background" ? false : false,
      colorRangePicker: false,
    });
  };

  return (
    <div className="local-controls">
      <div className="local-layer-head">
        <label className="field person-select"><span>局部调整图层</span>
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
              const rangeSuffix = item.range_mask && item.range_mask.mode !== "none"
                ? (item.range_mask.mode === "luminance" ? " · 明度" : " · 颜色")
                : "";
              const tag = kind === "brush"
                ? `${MASK_TYPE_LABEL[kind]} ${item.strokes.length}`
                : `${MASK_TYPE_LABEL[kind]}${refineSuffix}`;
              return (
                <option key={item.id} value={item.id}>
                  {item.name} ({tag}{rangeSuffix}{item.invert ? " · 反选" : ""})
                </option>
              );
            })}
          </select>
        </label>
        <div className="local-add-group local-add-group-5" role="group" aria-label="新增局部蒙版图层">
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
          <button type="button" className="btn btn-glass btn-xs" title="一键复用 BiRefNet 发丝主体蒙版"
            aria-label="新增主体局部蒙版" disabled={layers.length >= 8} onClick={() => addLayer("subject")}>
            <UserRound size={11} aria-hidden="true" /> 主体
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="一键创建背景隔离局部蒙版"
            aria-label="新增背景局部蒙版" disabled={layers.length >= 8} onClick={() => addLayer("background")}>
            <ImageIcon size={11} aria-hidden="true" /> 背景
          </button>
        </div>
      </div>

      <div className="person-hint">
        {!previewReady
          ? "请先生成预览。"
          : colorPickerActive
            ? "颜色范围吸管已就绪 · 请在画布点击目标颜色（如树叶绿或肤色）。"
            : brushRefineActive
              ? `笔刷修边模式（${state.brush.mode === "erase" ? "扣除擦除" : "加选补涂"}）· 直接在画布精细修边。`
              : maskType === "linear_gradient"
                ? "在画布拖动起/终点调整渐变；可随时开启「笔刷修边」擦除头顶误压区。"
                : maskType === "radial_gradient"
                  ? "拖拽椭圆轴点/旋转柄精调聚光域；支持叠加笔刷加减修边。"
                  : maskType === "subject"
                    ? "已绑定 BiRefNet 发丝主体蒙版；可叠加画笔加选或扣除局部细节。"
                    : maskType === "background"
                      ? "已绑定背景蒙版；可叠加画笔加减或明度/颜色范围限定。"
                      : "在效果图上涂抹，可逐笔撤销。"}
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
            title="从当前渐变/主体蒙版中扣除擦除（如擦除人物头顶渐变）"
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
      ) : null}

      <fieldset className="local-fieldset" disabled={!layer}>
        {showBrushControls && (
          <>
            <OpticalSlider
              label="画笔大小"
              min={0.005}
              max={0.35}
              step={0.005}
              defaultValue={0.08}
              value={state.brush.size}
              disabled={!layer}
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
          </>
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

          <details className="edit-subdetails local-range-details" open={rangeMask.mode !== "none"}>
            <summary>
              范围限定（{rangeMask.mode === "luminance" ? "明度范围" : rangeMask.mode === "color" ? "颜色范围" : "无"}）
            </summary>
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
          </details>

          {TONE.map(({ field, label, scale = 100 }) => {
            const min = field === "exposure" ? -4 : -1;
            const max = field === "exposure" ? 4 : 1;
            const step = field === "exposure" ? 0.05 : 0.01;
            return (
              <OpticalSlider
                key={field}
                label={label}
                ariaLabel={`局部${label}`}
                min={min}
                max={max}
                step={step}
                scale={scale}
                defaultValue={0}
                value={layer.adjustments[field]}
                onChange={(val) => update(`局部${label}`, (current) => ({
                  ...current, adjustments: { ...current.adjustments, [field]: val },
                }))}
              />
            );
          })}
          {layer.strokes.length >= 64 && <div className="person-hint text-warn">该图层笔触已达上限 (64)。新增图层可继续绘制。</div>}
        </>
      )}
    </div>
  );
}

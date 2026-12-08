import { Brush, CircleDot, Eraser, Eye, EyeOff, Plus, SlidersHorizontal, Trash2 } from "lucide-react";
import { createLocalLayer, DEFAULT_LINEAR_GRADIENT, DEFAULT_RADIAL_GRADIENT, updateLocalLayer } from "../services/local";
import type {
  BrushSettings,
  EditSettings,
  LocalMaskType,
  LocalToneAdjustments,
} from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

export interface LocalEditorState {
  layerId: string | null;
  toolActive: boolean;
  showMask: boolean;
  brush: BrushSettings;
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
};

export function LocalBrushControls({
  settings, state, onState, onChange, previewReady,
}: LocalBrushControlsProps) {
  const layers = settings.local_adjustments;
  const layer = layers.find((candidate) => candidate.id === state.layerId);
  const maskType: LocalMaskType = layer?.mask_type ?? "brush";
  const invert = layer?.invert === true;

  const update = (label: string, change: (current: NonNullable<typeof layer>) => NonNullable<typeof layer>) => {
    if (!layer) return;
    onChange({ ...settings, local_adjustments: updateLocalLayer(layers, layer.id, change) }, label);
  };

  const addLayer = (kind: LocalMaskType) => {
    const created = createLocalLayer(crypto.randomUUID(), layers.length, kind);
    const labelMap: Record<LocalMaskType, string> = {
      brush: "新建手绘画笔图层",
      linear_gradient: "新建线性渐变图层",
      radial_gradient: "新建径向渐变图层",
    };
    onChange({ ...settings, local_adjustments: [...layers, created] }, labelMap[kind]);
    onState({ layerId: created.id, toolActive: true, showMask: true });
  };

  return (
    <div className="local-controls">
      <div className="local-layer-head">
        <label className="field person-select"><span>局部调整图层</span>
          <select aria-label="局部图层" value={layer?.id ?? ""}
            onChange={(event) => onState({ layerId: event.target.value || null, toolActive: !!event.target.value })}>
            <option value="">选择图层</option>
            {layers.map((item) => {
              const kind = item.mask_type ?? "brush";
              const tag = kind === "brush"
                ? `${MASK_TYPE_LABEL[kind]} ${item.strokes.length}`
                : MASK_TYPE_LABEL[kind];
              return (
                <option key={item.id} value={item.id}>
                  {item.name} ({tag}{item.invert ? " · 反选" : ""})
                </option>
              );
            })}
          </select>
        </label>
        <div className="local-add-group" role="group" aria-label="新增局部蒙版图层">
          <button type="button" className="btn btn-glass btn-xs" title="新增手绘画笔局部图层"
            aria-label="新增局部图层" disabled={layers.length >= 8} onClick={() => addLayer("brush")}>
            <Plus size={12} aria-hidden="true" /> 画笔
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="新增线性渐变局部图层（天空压暗 / 地面提亮）"
            aria-label="新增线性渐变图层" disabled={layers.length >= 8} onClick={() => addLayer("linear_gradient")}>
            <SlidersHorizontal size={12} aria-hidden="true" /> 线性
          </button>
          <button type="button" className="btn btn-glass btn-xs" title="新增径向渐变局部图层（主体聚光 / 压暗四周）"
            aria-label="新增径向渐变图层" disabled={layers.length >= 8} onClick={() => addLayer("radial_gradient")}>
            <CircleDot size={12} aria-hidden="true" /> 径向
          </button>
        </div>
      </div>

      <div className="person-hint">
        {!previewReady
          ? "请先生成预览。"
          : maskType === "linear_gradient"
            ? "在画布拖动起/终点或中心点调整渐变方向与过渡宽度。"
            : maskType === "radial_gradient"
              ? "在画布拖拽椭圆轴点、中心或旋转柄精调主体聚光域。"
              : "在效果图上涂抹，可逐笔撤销。"}
      </div>

      {maskType === "brush" && (
        <div className="edit-tabs" role="group" aria-label="局部笔刷模式">
          <button type="button" aria-pressed={state.brush.mode === "paint"} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "paint" } })}><Brush size={12} aria-hidden="true" /> 画笔</button>
          <button type="button" aria-pressed={state.brush.mode === "erase"} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "erase" } })}><Eraser size={12} aria-hidden="true" /> 橡皮</button>
          <button type="button" aria-pressed={state.toolActive} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: !state.toolActive })}>{state.toolActive ? "绘制中" : "开始绘制"}</button>
        </div>
      )}

      <fieldset className="local-fieldset" disabled={!layer}>
        {maskType === "brush" && (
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

        {maskType === "radial_gradient" && layer && (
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
            <label className="inline-check"><input type="checkbox" checked={state.showMask}
              onChange={(event) => onState({ showMask: event.target.checked })} /> 显示蒙版</label>
            {maskType === "brush" ? (
              <button type="button" className="link-btn" disabled={!layer.strokes.length}
                onClick={() => update("清空笔刷", (current) => ({ ...current, strokes: [] }))}>清空笔刷</button>
            ) : (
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
            )}
            <button type="button" className="link-btn local-delete" title="删除图层后可撤销"
              onClick={() => {
                onChange({ ...settings, local_adjustments: layers.filter((item) => item.id !== layer.id) }, "删除局部图层");
                onState({ layerId: null, toolActive: false });
              }}><Trash2 size={12} aria-hidden="true" /> 删除</button>
          </div>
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
          {maskType === "brush" && layer.strokes.length >= 64 && <div className="person-hint text-warn">该图层已满。新增图层可继续绘制。</div>}
        </>
      )}
    </div>
  );
}

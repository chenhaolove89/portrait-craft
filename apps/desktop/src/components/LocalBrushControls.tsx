import type { CSSProperties } from "react";
import { Brush, Eraser, Eye, EyeOff, Plus, Trash2 } from "lucide-react";
import { createLocalLayer, updateLocalLayer } from "../services/local";
import type {
  BrushSettings,
  EditSettings,
  LocalToneAdjustments,
} from "../types/api";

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

export function LocalBrushControls({
  settings, state, onState, onChange, previewReady,
}: LocalBrushControlsProps) {
  const layers = settings.local_adjustments;
  const layer = layers.find((candidate) => candidate.id === state.layerId);
  const update = (label: string, change: (current: NonNullable<typeof layer>) => NonNullable<typeof layer>) => {
    if (!layer) return;
    onChange({ ...settings, local_adjustments: updateLocalLayer(layers, layer.id, change) }, label);
  };
  const addLayer = () => {
    const created = createLocalLayer(crypto.randomUUID(), layers.length);
    onChange({ ...settings, local_adjustments: [...layers, created] }, "新建局部调整");
    onState({ layerId: created.id, toolActive: true, showMask: true });
  };

  return (
    <div className="local-controls">
      <div className="local-layer-head">
        <label className="field person-select"><span>局部调整图层</span>
          <select aria-label="局部图层" value={layer?.id ?? ""}
            onChange={(event) => onState({ layerId: event.target.value || null, toolActive: !!event.target.value })}>
            <option value="">选择图层</option>
            {layers.map((item) => <option key={item.id} value={item.id}>{item.name} ({item.strokes.length})</option>)}
          </select>
        </label>
        <button type="button" className="btn btn-secondary btn-icon" title="新增局部图层"
          aria-label="新增局部图层" disabled={layers.length >= 8} onClick={addLayer}><Plus size={15} /></button>
      </div>
      <div className="person-hint">
        {previewReady
          ? "在效果图上涂抹，可逐笔撤销。"
          : "请先生成预览。"}
      </div>
      <div className="edit-tabs" role="group" aria-label="局部笔刷模式">
        <button type="button" aria-pressed={state.brush.mode === "paint"} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "paint" } })}><Brush size={12} /> 画笔</button>
        <button type="button" aria-pressed={state.brush.mode === "erase"} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "erase" } })}><Eraser size={12} /> 橡皮</button>
        <button type="button" aria-pressed={state.toolActive} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: !state.toolActive })}>{state.toolActive ? "绘制中" : "开始绘制"}</button>
      </div>
      <fieldset className="local-fieldset" disabled={!layer}>
        <label className="edit-range is-active"><span className="range-label-wrap"><span>画笔大小</span></span><output className="active-value">{Math.round(state.brush.size * 100)}</output>
          <input aria-label="画笔大小" type="range" min={0.005} max={0.35} step={0.005} value={state.brush.size}
            style={{ "--fill-start": "0%", "--fill-end": `${((state.brush.size - 0.005) / (0.35 - 0.005)) * 100}%` } as CSSProperties}
            onChange={(event) => onState({ brush: { ...state.brush, size: Number(event.target.value) } })} /></label>
        <label className="edit-range is-active"><span className="range-label-wrap"><span>羽化</span></span><output className="active-value">{Math.round(state.brush.feather * 100)}</output>
          <input aria-label="画笔羽化" type="range" min={0} max={1} step={0.01} value={state.brush.feather}
            style={{ "--fill-start": "0%", "--fill-end": `${state.brush.feather * 100}%` } as CSSProperties}
            onChange={(event) => onState({ brush: { ...state.brush, feather: Number(event.target.value) } })} /></label>
        <label className="edit-range is-active"><span className="range-label-wrap"><span>流量</span></span><output className="active-value">{Math.round(state.brush.flow * 100)}</output>
          <input aria-label="笔刷流量" type="range" min={0.05} max={1} step={0.01} value={state.brush.flow}
            style={{ "--fill-start": "0%", "--fill-end": `${((state.brush.flow - 0.05) / 0.95) * 100}%` } as CSSProperties}
            onChange={(event) => onState({ brush: { ...state.brush, flow: Number(event.target.value) } })} /></label>
        <label className="edit-range is-active"><span className="range-label-wrap"><span>图层不透明度</span></span><output className="active-value">{Math.round((layer?.opacity ?? 1) * 100)}</output>
          <input aria-label="图层不透明度" type="range" min={0} max={1} step={0.01} value={layer?.opacity ?? 1}
            style={{ "--fill-start": "0%", "--fill-end": `${(layer?.opacity ?? 1) * 100}%` } as CSSProperties}
            onChange={(event) => update("图层不透明度", (current) => ({ ...current, opacity: Number(event.target.value) }))} /></label>
      </fieldset>
      {layer && (
        <>
          <div className="local-layer-actions">
            <button type="button" className="link-btn icon-link"
              onClick={() => update(layer.visible ? "隐藏局部图层" : "显示局部图层", (current) => ({ ...current, visible: !current.visible }))}>
              {layer.visible ? <Eye size={13} /> : <EyeOff size={13} />} {layer.visible ? "可见" : "已隐藏"}
            </button>
            <label className="inline-check"><input type="checkbox" checked={state.showMask}
              onChange={(event) => onState({ showMask: event.target.checked })} /> 显示蒙版</label>
            <button type="button" className="link-btn" disabled={!layer.strokes.length}
              onClick={() => update("清空笔刷", (current) => ({ ...current, strokes: [] }))}>清空笔刷</button>
            <button type="button" className="link-btn local-delete" title="删除图层后可撤销"
              onClick={() => {
                onChange({ ...settings, local_adjustments: layers.filter((item) => item.id !== layer.id) }, "删除局部图层");
                onState({ layerId: null, toolActive: false });
              }}><Trash2 size={12} /> 删除</button>
          </div>
          {TONE.map(({ field, label, scale = 100 }) => {
            const min = field === "exposure" ? -4 : -1;
            const max = field === "exposure" ? 4 : 1;
            const value = layer.adjustments[field];
            const pct = ((value - min) / (max - min)) * 100;
            const fillStart = Math.min(50, pct);
            const fillEnd = Math.max(50, pct);
            const active = Math.abs(value) > 1e-4;
            return (
              <label className={`edit-range ${active ? "is-active" : ""}`} key={field}>
                <span className="range-label-wrap"><span>{label}</span></span>
                <output className={active ? "active-value" : undefined}>{(value * scale).toFixed(scale === 1 ? 2 : 0)}</output>
                <input aria-label={`局部${label}`} type="range" min={min}
                  max={max} step={field === "exposure" ? 0.05 : 0.01}
                  value={value}
                  style={{ "--fill-start": `${fillStart}%`, "--fill-end": `${fillEnd}%` } as CSSProperties}
                  onChange={(event) => update(`局部${label}`, (current) => ({
                    ...current, adjustments: { ...current.adjustments, [field]: Number(event.target.value) },
                  }))} />
              </label>
            );
          })}
          {layer.strokes.length >= 64 && <div className="person-hint text-warn">该图层已满。新增图层可继续绘制。</div>}
        </>
      )}
    </div>
  );
}

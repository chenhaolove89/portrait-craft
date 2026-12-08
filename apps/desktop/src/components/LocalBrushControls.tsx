import { Brush, Eraser, Eye, EyeOff, Plus, Trash2 } from "lucide-react";
import { createLocalLayer, updateLocalLayer } from "../services/local";
import type {
  BrushSettings,
  EditSettings,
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
        <button type="button" className="btn btn-glass btn-icon" title="新增局部图层"
          aria-label="新增局部图层" disabled={layers.length >= 8} onClick={addLayer}><Plus size={15} aria-hidden="true" /></button>
      </div>
      <div className="person-hint">
        {previewReady
          ? "在效果图上涂抹，可逐笔撤销。"
          : "请先生成预览。"}
      </div>
      <div className="edit-tabs" role="group" aria-label="局部笔刷模式">
        <button type="button" aria-pressed={state.brush.mode === "paint"} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "paint" } })}><Brush size={12} aria-hidden="true" /> 画笔</button>
        <button type="button" aria-pressed={state.brush.mode === "erase"} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "erase" } })}><Eraser size={12} aria-hidden="true" /> 橡皮</button>
        <button type="button" aria-pressed={state.toolActive} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: !state.toolActive })}>{state.toolActive ? "绘制中" : "开始绘制"}</button>
      </div>
      <fieldset className="local-fieldset" disabled={!layer}>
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
            <label className="inline-check"><input type="checkbox" checked={state.showMask}
              onChange={(event) => onState({ showMask: event.target.checked })} /> 显示蒙版</label>
            <button type="button" className="link-btn" disabled={!layer.strokes.length}
              onClick={() => update("清空笔刷", (current) => ({ ...current, strokes: [] }))}>清空笔刷</button>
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
          {layer.strokes.length >= 64 && <div className="person-hint text-warn">该图层已满。新增图层可继续绘制。</div>}
        </>
      )}
    </div>
  );
}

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
  { field: "exposure", label: "Exposure (EV)", scale: 1 },
  { field: "contrast", label: "Contrast" },
  { field: "highlights", label: "Highlights" },
  { field: "shadows", label: "Shadows" },
  { field: "temperature", label: "Temperature" },
  { field: "tint", label: "Tint" },
  { field: "saturation", label: "Saturation" },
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
    onChange({ ...settings, local_adjustments: [...layers, created] }, "Add local adjustment");
    onState({ layerId: created.id, toolActive: true, showMask: true });
  };

  return (
    <div className="local-controls">
      <div className="local-layer-head">
        <label className="field person-select"><span>Adjustment layer</span>
          <select aria-label="Local layer" value={layer?.id ?? ""}
            onChange={(event) => onState({ layerId: event.target.value || null, toolActive: !!event.target.value })}>
            <option value="">Choose a layer</option>
            {layers.map((item) => <option key={item.id} value={item.id}>{item.name} ({item.strokes.length})</option>)}
          </select>
        </label>
        <button type="button" className="btn btn-secondary btn-icon" title="Add local adjustment layer"
          aria-label="Add local layer" disabled={layers.length >= 8} onClick={addLayer}><Plus size={15} /></button>
      </div>
      <div className="person-hint">
        {previewReady
          ? "Paint on Adjusted Preview. Each stroke is an undo step; Preview renders the final tonal result."
          : "Select an image and render Preview before painting. Strokes stay in original-image coordinates."}
      </div>
      <div className="edit-tabs" role="group" aria-label="Local brush mode">
        <button type="button" aria-pressed={state.brush.mode === "paint"} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "paint" } })}><Brush size={12} /> Brush</button>
        <button type="button" aria-pressed={state.brush.mode === "erase"} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: true, brush: { ...state.brush, mode: "erase" } })}><Eraser size={12} /> Eraser</button>
        <button type="button" aria-pressed={state.toolActive} disabled={!layer || !previewReady}
          onClick={() => onState({ toolActive: !state.toolActive })}>{state.toolActive ? "Painting on" : "Painting off"}</button>
      </div>
      <fieldset className="local-fieldset" disabled={!layer}>
        <label className="edit-range"><span>Brush size</span><output>{Math.round(state.brush.size * 100)}</output>
          <input aria-label="Brush size" type="range" min={0.005} max={0.35} step={0.005} value={state.brush.size}
            onChange={(event) => onState({ brush: { ...state.brush, size: Number(event.target.value) } })} /></label>
        <label className="edit-range"><span>Feather</span><output>{Math.round(state.brush.feather * 100)}</output>
          <input aria-label="Brush feather" type="range" min={0} max={1} step={0.01} value={state.brush.feather}
            onChange={(event) => onState({ brush: { ...state.brush, feather: Number(event.target.value) } })} /></label>
        <label className="edit-range"><span>Flow</span><output>{Math.round(state.brush.flow * 100)}</output>
          <input aria-label="Brush flow" type="range" min={0.05} max={1} step={0.01} value={state.brush.flow}
            onChange={(event) => onState({ brush: { ...state.brush, flow: Number(event.target.value) } })} /></label>
        <label className="edit-range"><span>Layer opacity</span><output>{Math.round((layer?.opacity ?? 1) * 100)}</output>
          <input aria-label="Layer opacity" type="range" min={0} max={1} step={0.01} value={layer?.opacity ?? 1}
            onChange={(event) => update("Local layer opacity", (current) => ({ ...current, opacity: Number(event.target.value) }))} /></label>
      </fieldset>
      {layer && (
        <>
          <div className="local-layer-actions">
            <button type="button" className="link-btn icon-link"
              onClick={() => update(layer.visible ? "Hide local layer" : "Show local layer", (current) => ({ ...current, visible: !current.visible }))}>
              {layer.visible ? <Eye size={13} /> : <EyeOff size={13} />} {layer.visible ? "Visible" : "Hidden"}
            </button>
            <label className="geometry-toggle"><input type="checkbox" checked={state.showMask}
              onChange={(event) => onState({ showMask: event.target.checked })} /> Mask overlay</label>
            <button type="button" className="link-btn" disabled={!layer.strokes.length}
              onClick={() => update("Clear local strokes", (current) => ({ ...current, strokes: [] }))}>Clear strokes</button>
            <button type="button" className="link-btn local-delete" title="Delete layer; Undo restores it"
              onClick={() => {
                onChange({ ...settings, local_adjustments: layers.filter((item) => item.id !== layer.id) }, "Delete local layer");
                onState({ layerId: null, toolActive: false });
              }}><Trash2 size={12} /> Delete</button>
          </div>
          {TONE.map(({ field, label, scale = 100 }) => (
            <label className="edit-range" key={field}><span>{label}</span>
              <output>{(layer.adjustments[field] * scale).toFixed(scale === 1 ? 2 : 0)}</output>
              <input aria-label={`Local ${label}`} type="range" min={field === "exposure" ? -4 : -1}
                max={field === "exposure" ? 4 : 1} step={field === "exposure" ? 0.05 : 0.01}
                value={layer.adjustments[field]}
                onChange={(event) => update(`Local ${label}`, (current) => ({
                  ...current, adjustments: { ...current.adjustments, [field]: Number(event.target.value) },
                }))} />
            </label>
          ))}
          {layer.strokes.length >= 64 && <div className="person-hint text-warn">This layer is full. Add another layer to continue painting.</div>}
        </>
      )}
    </div>
  );
}

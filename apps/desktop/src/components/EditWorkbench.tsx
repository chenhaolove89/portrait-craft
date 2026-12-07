import { useState } from "react";
import type {
  ColorAdjustments,
  DetailAdjustments,
  FacialDetailModule,
  FacialDetailSettings,
  FolderInspection,
  Framing,
  Hue,
  RetouchStrengths,
  WorkbenchRecipe,
} from "../types/api";

type ColorScope = "color" | "subject" | "background";
type Panel = "Portrait" | "Light" | "Color" | "Detail" | "Output";
type NumberField<T> = { [K in keyof T]: T[K] extends number ? K : never }[keyof T];
type RangeSpec<K> = { field: K; label: string; min: number; max: number; step?: number; scale?: number };

const PANELS: Panel[] = ["Portrait", "Light", "Color", "Detail", "Output"];
const TONE: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "exposure", label: "Exposure (EV)", min: -4, max: 4, step: 0.05, scale: 1 },
  { field: "contrast", label: "Contrast", min: -1, max: 1 },
  { field: "highlights", label: "Highlights", min: -1, max: 1 },
  { field: "shadows", label: "Shadows", min: -1, max: 1 },
  { field: "whites", label: "Whites", min: -1, max: 1 },
  { field: "blacks", label: "Blacks", min: -1, max: 1 },
];
const LEVELS: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "black_point", label: "Black point", min: 0, max: 0.45 },
  { field: "white_point", label: "White point", min: 0.55, max: 1 },
  { field: "gamma", label: "Gamma", min: 0.5, max: 2, scale: 1 },
];
const COLOR: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "temperature", label: "Temperature", min: -1, max: 1 },
  { field: "tint", label: "Tint", min: -1, max: 1 },
  { field: "vibrance", label: "Vibrance", min: -1, max: 1 },
  { field: "saturation", label: "Saturation", min: -1, max: 1 },
];
const PORTRAIT: RangeSpec<NumberField<RetouchStrengths>>[] = [
  { field: "blemish_removal", label: "Blemish cleanup", min: 0, max: 1 },
  { field: "skin_smoothing", label: "Skin smoothing", min: 0, max: 0.35 },
  { field: "preserve_texture", label: "Preserve texture", min: 0.85, max: 1 },
  { field: "under_eye_cleanup", label: "Under-eye lift", min: 0, max: 1 },
  { field: "dodge_burn", label: "Face light", min: 0, max: 1 },
  { field: "warmth_shift", label: "Skin warmth", min: -1, max: 1 },
  { field: "shadow_lift", label: "Shadow lift", min: 0, max: 1 },
];
const FACIAL_DETAILS: { field: keyof FacialDetailSettings; label: string }[] = [
  { field: "flyaway_removal", label: "Flyaway removal" },
  { field: "teeth_whitening", label: "Teeth whitening" },
  { field: "catchlight", label: "Catchlight boost" },
];
const DETAIL: RangeSpec<keyof DetailAdjustments>[] = [
  { field: "clarity", label: "Clarity", min: -1, max: 1 },
  { field: "sharpening", label: "Sharpening", min: 0, max: 1 },
  { field: "noise_reduction", label: "Noise reduction", min: 0, max: 1 },
  { field: "grain", label: "Grain", min: 0, max: 1 },
];
const HUES: { key: Hue; color: string }[] = [
  { key: "red", color: "#e96b64" }, { key: "orange", color: "#ec9a52" },
  { key: "yellow", color: "#e7c84e" }, { key: "green", color: "#71bd73" },
  { key: "aqua", color: "#4ec1c0" }, { key: "blue", color: "#688cea" },
  { key: "purple", color: "#9b77d9" }, { key: "magenta", color: "#cf79a9" },
];
const CURVE_LABELS = ["Black", "Shadows", "Midtones", "Highlights", "White"];
const ASPECT_RATIOS: Framing["aspect_ratio"][] = ["original", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "16:9"];

function Range({
  label, value, min, max, step = 0.01, scale = 100, onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="edit-range">
      <span>{label}</span>
      <output>{(value * scale).toFixed(scale === 1 && step < 1 ? 2 : 0)}</output>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}

interface EditWorkbenchProps {
  recipe: WorkbenchRecipe;
  onChange: (recipe: WorkbenchRecipe) => void;
  onReset: () => void;
  inspection: FolderInspection | null;
  previewPath: string;
  onPreviewPath: (path: string) => void;
  previewBusy: boolean;
  onPreview: () => void;
}

export function EditWorkbench({
  recipe, onChange, onReset, inspection, previewPath, onPreviewPath, previewBusy, onPreview,
}: EditWorkbenchProps) {
  const [panel, setPanel] = useState<Panel>("Portrait");
  const [scope, setScope] = useState<ColorScope>("color");
  const [hue, setHue] = useState<Hue>("blue");
  const settings = recipe.adjustments;
  const color = settings[scope];
  const band = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...color.hsl[hue] };
  const frames = inspection?.images ?? [];
  const updateColor = (partial: Partial<ColorAdjustments>) =>
    onChange({ ...recipe, adjustments: { ...settings, [scope]: { ...color, ...partial } } });
  const updateFraming = (partial: Partial<Framing>) =>
    onChange({ ...recipe, adjustments: { ...settings, framing: { ...settings.framing, ...partial } } });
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
    });
  const updateBand = (key: keyof typeof band, value: number) =>
    updateColor({ hsl: { ...color.hsl, [hue]: { ...band, [key]: value } } });
  const colorSliders = (specs: typeof TONE) => specs.map(({ field, ...range }) => (
    <Range key={field} {...range} value={color[field]} onChange={(value) => updateColor({ [field]: value })} />
  ));

  return (
    <section className="section-card edit-workbench">
      <div className="section-header-row">
        <div className="section-label">Adjustments</div>
        <button type="button" className="link-btn" onClick={onReset}>Reset</button>
      </div>
      <div className="edit-tabs" role="group" aria-label="Editing controls">
        {PANELS.map((name) => (
          <button key={name} type="button" aria-pressed={name === panel} onClick={() => setPanel(name)}>{name}</button>
        ))}
      </div>

      {(panel === "Light" || panel === "Color") && (
        <div className="edit-tabs edit-scopes" role="group" aria-label="Adjustment area">
          {(["color", "subject", "background"] as const).map((name) => (
            <button type="button" key={name} aria-pressed={scope === name} onClick={() => setScope(name)}>
              {name === "color" ? "All" : name === "subject" ? "Subject" : "Background"}
            </button>
          ))}
        </div>
      )}

      {panel === "Portrait" && (
        <>
          {PORTRAIT.map(({ field, ...range }) => (
            <Range key={field} {...range} value={recipe.strength_overrides[field]}
              onChange={(value) => onChange({
                ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: value },
              })} />
          ))}
          <details className="edit-details facial-detail-pack" open>
            <summary>Portrait detail pack</summary>
            <p className="detail-hint">Landmark-masked, conservative local edits. No face or eye synthesis.</p>
            {FACIAL_DETAILS.map(({ field, label }) => (
              <div className="facial-detail-control" key={field}>
                <label className="detail-toggle">
                  <input type="checkbox" checked={settings.facial_details[field].enabled}
                    onChange={(event) => updateFacial(field, { enabled: event.target.checked })} />
                  <span>{label}</span>
                </label>
                <Range label={`${label} strength`} min={0} max={1}
                  value={settings.facial_details[field].strength}
                  onChange={(value) => updateFacial(field, { strength: value })} />
              </div>
            ))}
          </details>
        </>
      )}

      {panel === "Light" && (
        <>
          {colorSliders(TONE)}
          <details className="edit-details">
            <summary>Levels</summary>
            {colorSliders(LEVELS)}
          </details>
          <details className="edit-details">
            <summary>Tone Curve</summary>
            {CURVE_LABELS.map((label, index) => (
              <Range key={label} label={label} min={0} max={1} value={color.curve[index]}
                onChange={(value) => {
                  const curve = [...color.curve] as ColorAdjustments["curve"];
                  curve[index] = value;
                  updateColor({ curve });
                }} />
            ))}
          </details>
        </>
      )}

      {panel === "Color" && (
        <>
          {colorSliders(COLOR)}
          <details className="edit-details" open>
            <summary>HSL</summary>
            <div className="hue-swatches" role="group" aria-label="HSL color">
              {HUES.map(({ key, color: swatch }) => (
                <button key={key} type="button" aria-label={key} title={key} aria-pressed={key === hue}
                  style={{ backgroundColor: swatch }} onClick={() => setHue(key)} />
              ))}
            </div>
            <Range label="Hue (°)" min={-45} max={45} step={1} scale={1} value={band.hue}
              onChange={(value) => updateBand("hue", value)} />
            <Range label="Saturation" min={-1} max={1} value={band.saturation}
              onChange={(value) => updateBand("saturation", value)} />
            <Range label="Lightness" min={-1} max={1} value={band.lightness}
              onChange={(value) => updateBand("lightness", value)} />
            <Range label="Saturation limit" min={0} max={1} value={band.saturation_limit}
              onChange={(value) => updateBand("saturation_limit", value)} />
          </details>
        </>
      )}

      {panel === "Detail" && DETAIL.map(({ field, ...range }) => (
        <Range key={field} {...range} value={settings.detail[field]}
          onChange={(value) => onChange({
            ...recipe, adjustments: { ...settings, detail: { ...settings.detail, [field]: value } },
          })} />
      ))}

      {panel === "Output" && (
        <>
          <div className="edit-fields">
            <label className="field"><span>Crop</span>
              <select aria-label="Crop" value={settings.framing.aspect_ratio}
                onChange={(event) => updateFraming({ aspect_ratio: event.target.value as Framing["aspect_ratio"] })}>
                {ASPECT_RATIOS.map((ratio) => <option key={ratio} value={ratio}>{ratio === "original" ? "Original" : ratio}</option>)}
              </select>
            </label>
            <label className="field"><span>Rotation</span>
              <select aria-label="Rotation" value={settings.framing.rotation}
                onChange={(event) => updateFraming({ rotation: Number(event.target.value) as Framing["rotation"] })}>
                {[0, 90, 180, 270].map((angle) => <option key={angle} value={angle}>{angle}°</option>)}
              </select>
            </label>
            <label className="field"><span>Format</span>
              <select aria-label="Format" value={recipe.export_format}
                onChange={(event) => onChange({ ...recipe, export_format: event.target.value === "png" ? "png" : "jpg" })}>
                <option value="jpg">JPEG</option><option value="png">PNG</option>
              </select>
            </label>
            <label className="field"><span>Long edge</span>
              <select aria-label="Long edge" value={recipe.export_max_edge ?? ""}
                onChange={(event) => onChange({ ...recipe, export_max_edge: Number(event.target.value) || null })}>
                <option value="">Original</option>
                {[1080, 1920, 2560, 3840, 6000].map((size) => <option key={size} value={size}>{size} px</option>)}
              </select>
            </label>
          </div>
          {recipe.export_format === "jpg" && <Range label="JPEG quality" value={recipe.export_quality}
            min={1} max={100} step={1} scale={1} onChange={(value) => onChange({ ...recipe, export_quality: value })} />}
          <div className="edit-checks">
            <label><input type="checkbox" checked={settings.framing.flip_horizontal}
              onChange={(event) => updateFraming({ flip_horizontal: event.target.checked })} /> Flip horizontal</label>
            <label><input type="checkbox" checked={recipe.create_proof}
              onChange={(event) => onChange({ ...recipe, create_proof: event.target.checked })} /> Proofs</label>
            <label><input type="checkbox" checked={recipe.create_psd}
              onChange={(event) => onChange({ ...recipe, create_psd: event.target.checked })} /> PSD master</label>
          </div>
        </>
      )}

      <div className="workbench-preview">
        {frames.length > 0 && (
          <select aria-label="Preview image" value={previewPath} onChange={(event) => onPreviewPath(event.target.value)}>
            {frames.map((frame) => <option key={frame.path} value={frame.path}>{frame.filename}</option>)}
          </select>
        )}
        <button type="button" className="btn btn-secondary" disabled={!previewPath || previewBusy} onClick={onPreview}>
          {previewBusy ? "Rendering…" : "Preview"}
        </button>
      </div>
    </section>
  );
}

import { useEffect, useState } from "react";
import { Redo2, Undo2 } from "lucide-react";
import { clearFaceStrengths, setFaceStrength } from "../services/recipes";
import type { EditHistoryEntry } from "../services/workspace";
import { LocalBrushControls } from "./LocalBrushControls";
import type { LocalEditorState } from "./LocalBrushControls";
import { LutLibrary } from "./LutLibrary";
import type {
  ColorAdjustments,
  DetailAdjustments,
  FaceRegion,
  FaceRetouchOverrides,
  EditSettings,
  FacialDetailModule,
  FacialDetailSettings,
  FolderInspection,
  Framing,
  Hue,
  WorkbenchRecipe,
} from "../types/api";

type ColorScope = "color" | "subject" | "background" | "clothing";
type Panel = "Portrait" | "Body" | "Light" | "Color" | "Detail" | "Local" | "Output";
type NumberField<T> = { [K in keyof T]: T[K] extends number ? K : never }[keyof T];
type RangeSpec<K> = { field: K; label: string; min: number; max: number; step?: number; scale?: number };

const PANELS: Panel[] = ["Portrait", "Body", "Light", "Color", "Detail", "Local", "Output"];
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
type PortraitField = keyof FaceRetouchOverrides | "warmth_shift" | "shadow_lift";
const PORTRAIT: RangeSpec<PortraitField>[] = [
  { field: "blemish_removal", label: "Blemish cleanup", min: 0, max: 1 },
  { field: "skin_smoothing", label: "Skin smoothing", min: 0, max: 0.35 },
  { field: "preserve_texture", label: "Preserve texture", min: 0.85, max: 1 },
  { field: "under_eye_cleanup", label: "Under-eye lift", min: 0, max: 1 },
  { field: "dodge_burn", label: "Face light", min: 0, max: 1 },
  { field: "eye_white", label: "Eye whites", min: 0, max: 1 },
  { field: "teeth_whitening", label: "Teeth whitening", min: 0, max: 1 },
  { field: "lip_color", label: "Lip color", min: 0, max: 1 },
  { field: "eyebrow_detail", label: "Eyebrow detail", min: 0, max: 1 },
  { field: "warmth_shift", label: "Skin warmth", min: -1, max: 1 },
  { field: "shadow_lift", label: "Shadow lift", min: 0, max: 1 },
];
const PERSON: RangeSpec<PortraitField>[] = [
  { field: "blemish_removal", label: "Blemish cleanup", min: 0, max: 1 },
  { field: "skin_smoothing", label: "Skin smoothing", min: 0, max: 0.35 },
  { field: "preserve_texture", label: "Preserve texture", min: 0.85, max: 1 },
  { field: "under_eye_cleanup", label: "Under-eye lift", min: 0, max: 1 },
  { field: "dodge_burn", label: "Face light", min: 0, max: 1 },
  { field: "eye_white", label: "Eye whites", min: 0, max: 1 },
  { field: "teeth_whitening", label: "Teeth whitening", min: 0, max: 1 },
  { field: "lip_color", label: "Lip color", min: 0, max: 1 },
  { field: "eyebrow_detail", label: "Eyebrow detail", min: 0, max: 1 },
];
const RESHAPE: RangeSpec<PortraitField>[] = [
  { field: "eye_size", label: "Eye size", min: -1, max: 1 },
  { field: "nose_width", label: "Nose width", min: -1, max: 1 },
  { field: "mouth_width", label: "Mouth width", min: -1, max: 1 },
  { field: "jaw_slim", label: "Jaw slimming", min: 0, max: 1 },
];
const BODY_SKIN: RangeSpec<PortraitField>[] = [
  { field: "body_skin_smoothing", label: "Body skin smoothing", min: 0, max: 1 },
  { field: "body_skin_evenness", label: "Body skin evenness", min: 0, max: 1 },
];
const BODY_RESHAPE: RangeSpec<PortraitField>[] = [
  { field: "head_scale", label: "Head size", min: -1, max: 1 },
  { field: "shoulder_width", label: "Shoulder width", min: -1, max: 1 },
  { field: "waist_slim", label: "Waist slimming", min: 0, max: 1 },
  { field: "arm_slim", label: "Arm slimming", min: 0, max: 1 },
  { field: "hip_width", label: "Hip width", min: -1, max: 1 },
  { field: "leg_slim", label: "Leg slimming", min: 0, max: 1 },
  { field: "leg_length", label: "Leg length", min: -1, max: 1 },
];
const FACIAL_DETAILS: { field: keyof FacialDetailSettings; label: string }[] = [
  { field: "flyaway_removal", label: "Flyaway removal" },
  { field: "teeth_whitening", label: "Natural teeth whitening" },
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
  inspection: FolderInspection | null;
  previewPath: string;
  onPreviewPath: (path: string) => void;
  previewBusy: boolean;
  faceRegions: FaceRegion[];
  bodyFaceIndices: Array<number | null>;
  selectedFace: number | null;
  geometryAvailable: boolean;
  onSelectFace: (faceIndex: number | null) => void;
  onPreview: () => void;
  localEditorState: LocalEditorState;
  onLocalEditorState: (patch: Partial<LocalEditorState>) => void;
  onLocalSettings: (settings: EditSettings, label?: string) => void;
  previewReady: boolean;
  clothingCoverage: number | null;
  clothingMaskAvailable: boolean;
  showClothingMask: boolean;
  onShowClothingMask: (visible: boolean) => void;
}

export function EditWorkbench({
  recipe, onChange, onReset, canUndo, canRedo, onUndo, onRedo,
  historyEntries, historyIndex, onHistorySelect,
  inspection, previewPath, onPreviewPath, previewBusy, faceRegions, bodyFaceIndices,
  selectedFace, geometryAvailable,
  onSelectFace, onPreview,
  localEditorState, onLocalEditorState, onLocalSettings, previewReady,
  clothingCoverage, clothingMaskAvailable, showClothingMask, onShowClothingMask,
}: EditWorkbenchProps) {
  const [panel, setPanel] = useState<Panel>("Portrait");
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
  const frames = inspection?.images ?? [];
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
      <label className="field person-select"><span>Retouch target</span>
        <select aria-label="Retouch person" value={selectedFace ?? "all"}
          disabled={faceRegions.length === 0}
          onChange={(event) => onSelectFace(event.target.value === "all" ? null : Number(event.target.value))}>
          <option value="all">Everyone</option>
          {faceRegions.map((region) => (
            <option key={region.face_index} value={region.face_index}>
              Person {region.face_index + 1}
            </option>
          ))}
        </select>
      </label>
      {selectedFace !== null && currentFaceEdit && (
        <button type="button" className="link-btn"
          onClick={() => onChange(
            clearFaceStrengths(recipe, selectedFace),
            `Reset person ${selectedFace + 1}`,
          )}>Use global</button>
      )}
    </div>
  );

  return (
    <section className="section-card edit-workbench">
      <div className="section-header-row">
        <div className="section-label">Adjustments</div>
        <div className="edit-history-actions">
          <button type="button" className="link-btn icon-link" disabled={!canUndo} onClick={onUndo} title="Undo (Ctrl+Z)">
            <Undo2 size={13} /> Undo
          </button>
          <button type="button" className="link-btn icon-link" disabled={!canRedo} onClick={onRedo} title="Redo (Ctrl+Shift+Z)">
            <Redo2 size={13} /> Redo
          </button>
          <button type="button" className="link-btn" onClick={onReset}>Reset</button>
        </div>
      </div>
      {historyEntries.length > 1 && (
        <select className="edit-history-select" aria-label="Edit history" value={historyIndex}
          onChange={(event) => onHistorySelect(Number(event.target.value))}>
          {historyEntries.map((entry, index) => (
            <option key={entry.id} value={index}>{index + 1}. {entry.label}</option>
          ))}
        </select>
      )}
      <div className="edit-tabs" role="group" aria-label="Editing controls">
        {PANELS.map((name) => (
          <button key={name} type="button" aria-pressed={name === panel} onClick={() => setPanel(name)}>{name}</button>
        ))}
      </div>

      {(panel === "Light" || panel === "Color") && (
        <div className="edit-tabs edit-scopes" role="group" aria-label="Adjustment area">
          {(["color", "subject", "background", "clothing"] as const).map((name) => (
            <button type="button" key={name} aria-pressed={scope === name} onClick={() => setScope(name)}>
              {{ color: "All", subject: "Subject", background: "Background", clothing: "Clothes" }[name]}
            </button>
          ))}
        </div>
      )}

      {scope === "clothing" && (panel === "Light" || panel === "Color") && (
        <div className="semantic-clothing-controls">
          <div className={`person-hint ${clothingCoverage !== null && clothingCoverage < 0.001 ? "text-warn" : ""}`}
            role="status">
            {clothingCoverage === null
              ? "Render Preview to detect clothing and measure its editable area."
              : clothingCoverage < 0.001
                ? "No reliable clothing area detected. These settings will not synthesize a garment mask."
                : `Clothing mask covers ${(clothingCoverage * 100).toFixed(1)}% of this frame.`}
          </div>
          <label className="geometry-toggle">
            <input type="checkbox" aria-label="Show clothes mask"
              disabled={!clothingMaskAvailable} checked={showClothingMask}
              onChange={(event) => onShowClothingMask(event.target.checked)} />
            Show clothes mask
          </label>
          <div className="person-hint">
            Only the model's clothes class is edited; accessories and skin are excluded. Dark clothing, occlusion and distant people may be incomplete. No generative outfit replacement.
          </div>
        </div>
      )}

      {panel === "Portrait" && (
        <>
          {personControls}
          <div className="person-hint">
            {faceRegions.length === 0
              ? "Preview this image to detect and select individual people."
              : selectedFace === null
                ? `${faceRegions.length} visible ${faceRegions.length === 1 ? "person" : "people"}. Select a person for local overrides.`
                : `Person ${selectedFace + 1}: local cleanup, texture, under-eye and face-light overrides.`}
          </div>
          <label
            className="geometry-toggle"
            title="Available with Studio Portrait. Child-safe presets forbid face geometry."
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
            Adult face geometry
          </label>
          {geometryEnabled && (
            <div className="person-hint">
              Bounded local eye, nose, mouth and jaw warps; no generative synthesis.
            </div>
          )}
          {portraitSpecs.map(({ field, ...range }) => (
            <Range key={field} {...range} value={portraitValue(field)}
              onChange={(value) => updatePortrait(field, value, range.label)} />
          ))}
          <details className="edit-details facial-detail-pack" open>
            <summary>Portrait detail pack</summary>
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

      {panel === "Body" && (
        <>
          {personControls}
          <div className="person-hint">
            {bodyUnavailable
              ? `No reliable body pose is matched to Person ${selectedFace! + 1}.`
              : bodyFaceIndices.length > 0
                ? `${bodyFaceIndices.length} body ${bodyFaceIndices.length === 1 ? "pose" : "poses"}; skin edits use visible limbs and person mattes.`
                : "Preview a full-body image to detect people. Only reliable visible limbs are edited."}
          </div>
          {BODY_SKIN.map(({ field, ...range }) => (
            <Range key={field} {...range} value={portraitValue(field)} disabled={bodyUnavailable}
              onChange={(value) => updatePortrait(field, value, range.label)} />
          ))}
          <label className="geometry-toggle"
            title="Available with Studio Portrait. Child-safe presets forbid body geometry.">
            <input type="checkbox" disabled={!geometryAvailable || bodyUnavailable}
              checked={bodyGeometryEnabled}
              onChange={(event) => onChange({
                ...recipe,
                strength_overrides: {
                  ...recipe.strength_overrides,
                  allow_body_reshape: event.target.checked,
                },
              }, "Body geometry permission")} />
            Adult body geometry
          </label>
          {bodyGeometryEnabled && (
            <>
              <div className="person-hint">
                Bounded pose-guided proportions; upright leg lengthening only. No anatomy synthesis or free liquify.
              </div>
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
              <Range label="Background blur" min={0} max={1} value={settings.background_blur}
                onChange={(value) => onChange({
                  ...recipe, adjustments: { ...settings, background_blur: value },
                }, "Background blur")} />
              <div className="person-hint">
                Optical-style Gaussian blur outside the person matte, not generative background replacement. Inspect hair and occlusion boundaries before export.
              </div>
            </>
          )}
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
          }, range.label)} />
      ))}

      {panel === "Local" && (
        <LocalBrushControls settings={settings} state={localEditorState}
          onState={onLocalEditorState} onChange={onLocalSettings} previewReady={previewReady} />
      )}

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
                onChange={(event) => onChange(
                  {
                    ...recipe,
                    export_format: event.target.value as WorkbenchRecipe["export_format"],
                    export_bit_depth: event.target.value === "jpg" ? 8 : recipe.export_bit_depth,
                  },
                  "Export format",
                )}>
                <option value="jpg">JPEG 8-bit</option><option value="png">PNG</option><option value="tiff">TIFF</option>
              </select>
            </label>
            <label className="field"><span>Long edge</span>
              <select aria-label="Long edge" value={recipe.export_max_edge ?? ""}
                onChange={(event) => onChange(
                  { ...recipe, export_max_edge: Number(event.target.value) || null },
                  "Long edge",
                )}>
                <option value="">Original</option>
                {[1080, 1920, 2560, 3840, 6000].map((size) => <option key={size} value={size}>{size} px</option>)}
              </select>
            </label>
          </div>
          {recipe.export_format !== "jpg" && (
            <div className="edit-fields">
              <label className="field"><span>Bit depth</span>
                <select aria-label="Bit depth" value={recipe.export_bit_depth}
                  onChange={(event) => onChange({ ...recipe, export_bit_depth: Number(event.target.value) as 8 | 16 }, "Export bit depth")}>
                  <option value={8}>8-bit / channel</option><option value={16}>16-bit / channel</option>
                </select>
              </label>
              {recipe.export_format === "tiff" && (
                <label className="field"><span>TIFF compression</span>
                  <select aria-label="TIFF compression" value={recipe.tiff_compression}
                    onChange={(event) => onChange({ ...recipe, tiff_compression: event.target.value as WorkbenchRecipe["tiff_compression"] }, "TIFF compression")}>
                    <option value="none">None</option><option value="lzw">LZW</option><option value="deflate">Deflate</option>
                  </select>
                </label>
              )}
            </div>
          )}
          <div className="person-hint">
            16-bit PNG/TIFF retain high-precision tonal work. Local AI masks use 8-bit analysis with source-precision compositing. JPEG, preview proofs, and the current PSD handoff are 8-bit sRGB.
          </div>
          {recipe.export_format === "jpg" && <Range label="JPEG quality" value={recipe.export_quality}
            min={1} max={100} step={1} scale={1}
            onChange={(value) => onChange({ ...recipe, export_quality: value }, "JPEG quality")} />}
          <div className="edit-checks">
            <label><input type="checkbox" checked={settings.framing.flip_horizontal}
              onChange={(event) => updateFraming({ flip_horizontal: event.target.checked })} /> Flip horizontal</label>
            <label><input type="checkbox" checked={recipe.create_proof}
              onChange={(event) => onChange({ ...recipe, create_proof: event.target.checked }, "Proof export")} /> Proofs</label>
            <label><input type="checkbox" checked={recipe.create_psd}
              onChange={(event) => onChange({ ...recipe, create_psd: event.target.checked }, "PSD export")} /> PSD master</label>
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

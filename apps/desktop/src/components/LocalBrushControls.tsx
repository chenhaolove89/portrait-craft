import { historyMessage, type HistoryLabel } from "../i18n/history";
import { tr } from "../i18n";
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
  onChange: (settings: EditSettings, label?: HistoryLabel) => void;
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
  { field: "exposure", get label() { return tr("localBrushControls.exposureEv"); }, min: -4, max: 4, step: 0.05, scale: 1 },
  { field: "contrast", get label() { return tr("localBrushControls.contrast"); }, min: -1, max: 1, step: 0.01 },
  { field: "highlights", get label() { return tr("centerViewport.highlights"); }, min: -1, max: 1, step: 0.01 },
  { field: "shadows", get label() { return tr("centerViewport.shadows"); }, min: -1, max: 1, step: 0.01 },
  { field: "whites", get label() { return tr("localBrushControls.whites"); }, min: -1, max: 1, step: 0.01 },
  { field: "blacks", get label() { return tr("localBrushControls.blacks"); }, min: -1, max: 1, step: 0.01 },
  { field: "temperature", get label() { return tr("localBrushControls.temperature"); }, min: -1, max: 1, step: 0.01 },
  { field: "tint", get label() { return tr("localBrushControls.tint"); }, min: -1, max: 1, step: 0.01 },
  { field: "saturation", get label() { return tr("colorGradingWheels.saturation"); }, min: -1, max: 1, step: 0.01 },
  {
    field: "hue_shift",
    get label() { return tr("localBrushControls.hueShift"); },
    min: -180,
    max: 180,
    step: 1,
    scale: 1,
    suffix: "°",
    get hint() { return tr("localBrushControls.shiftLipsClothingOrSkyWhile"); },
  },
];

const TEXTURE_SLIDERS: LocalSliderSpec[] = [
  {
    field: "clarity",
    get label() { return tr("localBrushControls.localClarity"); },
    min: -1,
    max: 1,
    step: 0.01,
    get hint() { return tr("localBrushControls.imageRelativeFilteringKeepsPreviewAnd"); },
  },
  {
    field: "sharpness",
    get label() { return tr("localBrushControls.localSharpening"); },
    min: 0,
    max: 1,
    step: 0.01,
    get hint() { return tr("localBrushControls.sharpenIrisesLashesHairOrFabric"); },
  },
  {
    field: "dehaze",
    get label() { return tr("localBrushControls.localDehaze"); },
    min: -1,
    max: 1,
    step: 0.01,
    get hint() { return tr("localBrushControls.positiveClearsHazeNegativeAddsA"); },
  },
];

const MASK_TYPE_LABEL: Record<LocalMaskType, string> = {
  get brush() { return tr("localBrushControls.brush"); },
  get linear_gradient() { return tr("localBrushControls.linearGradient"); },
  get radial_gradient() { return tr("localBrushControls.radialGradient"); },
  get interactive_ai() { return tr("localBrushControls.aiSelect"); },
  get subject() { return tr("editWorkbench.subject"); },
  get background() { return tr("editWorkbench.background"); },
  get face_skin() { return tr("localBrushControls.facialSkin"); },
  get body_skin() { return tr("localBrushControls.bodySkin"); },
  get hair() { return tr("localBrushControls.hair"); },
  get lips() { return tr("localBrushControls.lips"); },
  get eyes() { return tr("localBrushControls.irisAndSclera"); },
  get eyebrows() { return tr("localBrushControls.brows"); },
  get clothing() { return tr("editWorkbench.clothing"); },
  get sky() { return tr("localBrushControls.sky"); },
};

const MODIFIER_KIND_OPTIONS: ReadonlyArray<{ id: Exclude<LocalMaskType, "brush">; label: string }> = [
  { id: "linear_gradient", get label() { return tr("localBrushControls.linearGradient"); } },
  { id: "radial_gradient", get label() { return tr("localBrushControls.radialGradient"); } },
  { id: "subject", get label() { return tr("editWorkbench.subject"); } },
  { id: "background", get label() { return tr("editWorkbench.background"); } },
  ...SEMANTIC_LOCAL_MASK_SPECS.map((s) => ({ id: s.id, label: s.label })),
];

const BOOL_OP_LABELS: Record<LocalMaskBoolOp, string> = {
  get add() { return tr("localBrushControls.add"); },
  get subtract() { return tr("localBrushControls.subtract"); },
  get intersect() { return tr("localBrushControls.intersect"); },
};

const RANGE_MODE_OPTIONS: ReadonlyArray<{ id: RangeMaskMode; label: string }> = [
  { id: "none", get label() { return tr("localBrushControls.unrestricted"); } },
  { id: "luminance", get label() { return tr("localBrushControls.luminanceRange"); } },
  { id: "color", get label() { return tr("localBrushControls.colorRange"); } },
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

  const update = (label: HistoryLabel, change: (current: NonNullable<typeof layer>) => NonNullable<typeof layer>) => {
    if (!layer) return;
    onChange({ ...settings, local_adjustments: updateLocalLayer(layers, layer.id, change) }, label);
  };

  const updateRange = (label: HistoryLabel, patch: Partial<RangeMaskSettings>) => {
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
      historyMessage("localBrushControls.newMask", { MASK_TYPE_LABEL: MASK_TYPE_LABEL[kind] }),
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
    update(historyMessage("localBrushControls.compositeMask", { BOOL_OP_LABELS: BOOL_OP_LABELS[newModOp], MASK_TYPE_LABEL: MASK_TYPE_LABEL[newModKind] }), (current) => ({
      ...current,
      modifiers: [...(current.modifiers ?? []), mod],
    }));
  };

  const semanticHint = SEMANTIC_LOCAL_MASK_SPECS.find((s) => s.id === maskType)?.hint;

  return (
    <div className="local-controls">
      <div className="local-layer-head">
        <label className="field person-select"><span>{tr("localBrushControls.localLayersAiMasks20")}</span>
          <select aria-label={tr("localBrushControls.localLayer")} value={layer?.id ?? ""}
            onChange={(event) => onState({
              layerId: event.target.value || null,
              toolActive: !!event.target.value,
              brushRefine: false,
              colorRangePicker: false,
            })}>
            <option value="">{tr("localBrushControls.selectLayer")}</option>
            {layers.map((item) => {
              const kind = item.mask_type ?? "brush";
              const refineSuffix = kind !== "brush" && item.strokes.length > 0 ? tr("localBrushControls.strokes", { count: item.strokes.length }) : "";
              const modSuffix = item.modifiers && item.modifiers.length > 0 ? " " + tr("localBrushControls.combined", { count: item.modifiers.length }) : "";
              const rangeSuffix = item.range_mask && item.range_mask.mode !== "none"
                ? (item.range_mask.mode === "luminance" ? " " + tr("localBrushControls.luminance") : " " + tr("localBrushControls.color"))
                : "";
              const tag = kind === "brush"
                ? `${MASK_TYPE_LABEL[kind]} ${item.strokes.length}`
                : `${MASK_TYPE_LABEL[kind]}${refineSuffix}`;
              return (
                <option key={item.id} value={item.id}>
                  {item.name} ({tag}{modSuffix}{rangeSuffix}{item.invert ? " " + tr("localBrushControls.inverted") : ""})
                </option>
              );
            })}
          </select>
        </label>

        <div className="local-add-group local-add-group-5" role="group" aria-label={tr("localBrushControls.addBaseMaskLayer")}>
          <button type="button" className="btn btn-glass btn-xs" title={tr("localBrushControls.addHandPaintedLayer")}
            aria-label={tr("localBrushControls.newLocalLayer")} disabled={layers.length >= 8} onClick={() => addLayer("brush")}>
            <Plus size={11} aria-hidden="true" /> {tr("localBrushControls.brush")}
          </button>
          <button type="button" className="btn btn-glass btn-xs" title={tr("localBrushControls.linearGradientForDarkerSkiesOr")}
            aria-label={tr("localBrushControls.addLinearGradient")} disabled={layers.length >= 8} onClick={() => addLayer("linear_gradient")}>
            <SlidersHorizontal size={11} aria-hidden="true" /> {tr("localBrushControls.linear")}
          </button>
          <button type="button" className="btn btn-glass btn-xs" title={tr("localBrushControls.radialGradientForSpotlightsOrDark")}
            aria-label={tr("localBrushControls.addRadialGradient")} disabled={layers.length >= 8} onClick={() => addLayer("radial_gradient")}>
            <CircleDot size={11} aria-hidden="true" /> {tr("localBrushControls.radial")}
          </button>
          <button type="button" className="btn btn-glass btn-xs" title={tr("localBrushControls.reuseSubjectMaskWithHair")}
            aria-label={tr("localBrushControls.addSubjectMask")} disabled={layers.length >= 8} onClick={() => addLayer("subject")}>
            <UserRound size={11} aria-hidden="true" /> {tr("editWorkbench.subject")}
          </button>
          <button type="button" className="btn btn-glass btn-xs" title={tr("localBrushControls.isolateBackground")}
            aria-label={tr("localBrushControls.addBackgroundMask")} disabled={layers.length >= 8} onClick={() => addLayer("background")}>
            <ImageIcon size={11} aria-hidden="true" /> {tr("editWorkbench.background")}
          </button>
          <button type="button" className="btn btn-glass btn-xs" title={tr("localBrushControls.clickOrBoxObjectsWithSam")}
            aria-label={tr("localBrushControls.addAiSelectionMask")} disabled={layers.length >= 8} onClick={() => addLayer("interactive_ai")}>
            <Sparkles size={11} aria-hidden="true" /> {tr("localBrushControls.aiSelect2")}
          </button>
        </div>

        <div className="local-semantic-box">
          <span className="local-semantic-title">{tr("localBrushControls.aiMasks208Regions")}</span>
          <div className="local-semantic-grid" role="group" aria-label={tr("localBrushControls.addOneOf8AiRegion")}>
            {SEMANTIC_LOCAL_MASK_SPECS.map((spec) => (
              <button
                key={spec.id}
                type="button"
                className="btn btn-glass btn-xs local-semantic-btn"
                title={`${spec.label}：${spec.hint}`}
                aria-label={tr("localBrushControls.addAiMask", { label: spec.label })}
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
          ? tr("localBrushControls.generateAPreviewFirst")
          : colorPickerActive
            ? tr("localBrushControls.colorPickerReadyClickAColor")
            : brushRefineActive
              ? tr("localBrushControls.refineEdgesPenPressureSupported", { value: state.brush.mode === "erase" ? tr("localBrushControls.erase") : tr("localBrushControls.addPaint") })
              : semanticHint
                ? tr("localBrushControls.featherInvertOrCombineWithBrushes", { semanticHint })
                : maskType === "linear_gradient"
                  ? tr("localBrushControls.dragEndpointsToAdjustUseEdge")
                  : maskType === "radial_gradient"
                    ? tr("localBrushControls.dragAxesOrRotationHandleFor")
                    : maskType === "interactive_ai"
                      ? tr("localBrushControls.sam21ClickToAdd")
                      : maskType === "subject"
                      ? tr("localBrushControls.subjectAndHairMaskActiveBrush")
                      : maskType === "background"
                        ? tr("localBrushControls.backgroundMaskActiveRefineWithBrush")
                        : tr("localBrushControls.paintOnThePreviewPenPressure")}
      </div>

      {isPureBrush ? (
        <div className="edit-tabs" role="group" aria-label={tr("localBrushControls.brushMode")}>
          <button type="button" aria-pressed={state.brush.mode === "paint"} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: true, colorRangePicker: false, brush: { ...state.brush, mode: "paint" } })}>
            <Brush size={12} aria-hidden="true" /> {tr("localBrushControls.brush")}
          </button>
          <button type="button" aria-pressed={state.brush.mode === "erase"} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: true, colorRangePicker: false, brush: { ...state.brush, mode: "erase" } })}>
            <Eraser size={12} aria-hidden="true" /> {tr("localBrushControls.eraser")}
          </button>
          <button type="button" aria-pressed={state.toolActive} disabled={!layer || !previewReady}
            onClick={() => onState({ toolActive: !state.toolActive, colorRangePicker: false })}>
            {state.toolActive ? tr("localBrushControls.painting") : tr("localBrushControls.startPainting")}
          </button>
        </div>
      ) : layer ? (
        <>
          {isInteractiveAi && (
            <div className="local-refine-bar" role="group" aria-label={tr("localBrushControls.sam21PointsAndBoxes")}>
              <button
                type="button"
                className={`btn btn-xs ${(state.interactivePointLabel ?? 1) === 1 && !brushRefineActive ? "btn-accent" : "btn-glass"}`}
                aria-pressed={(state.interactivePointLabel ?? 1) === 1 && !brushRefineActive}
                disabled={!previewReady}
                onClick={() => onState({ toolActive: true, showMask: true, brushRefine: false, colorRangePicker: false, interactivePointLabel: 1 })}
              >
                {tr("localBrushControls.include")}
              </button>
              <button
                type="button"
                className={`btn btn-xs ${state.interactivePointLabel === 0 && !brushRefineActive ? "btn-accent" : "btn-glass"}`}
                aria-pressed={state.interactivePointLabel === 0 && !brushRefineActive}
                disabled={!previewReady}
                onClick={() => onState({ toolActive: true, showMask: true, brushRefine: false, colorRangePicker: false, interactivePointLabel: 0 })}
              >
                {tr("localBrushControls.exclude")}
              </button>
              {((layer.interactive_prompt?.points.length ?? 0) > 0 || Boolean(layer.interactive_prompt?.box)) && (
                <button
                  type="button"
                  className="link-btn"
                  title={tr("localBrushControls.clearSam21PointsAnd")}
                  onClick={() =>
                    update(tr("localBrushControls.clearAiAnchors"), (current) => ({
                      ...current,
                      interactive_prompt: { points: [], labels: [], box: null },
                    }))
                  }
                >
                  {tr("localBrushControls.resetAnchors")}{layer.interactive_prompt?.points.length ?? 0})
                </button>
              )}
            </div>
          )}
          <div className="local-refine-bar" role="group" aria-label={tr("localBrushControls.brushMaskEdges")}>
          <button
            type="button"
            className={`btn btn-xs ${brushRefineActive && state.brush.mode === "paint" ? "btn-accent" : "btn-glass"}`}
            aria-pressed={brushRefineActive && state.brush.mode === "paint"}
            disabled={!previewReady}
            title={tr("localBrushControls.paintToAddToMask")}
            onClick={() => onState({
              toolActive: true,
              showMask: true,
              brushRefine: !(brushRefineActive && state.brush.mode === "paint"),
              colorRangePicker: false,
              brush: { ...state.brush, mode: "paint" },
            })}
          >
            <Brush size={11} aria-hidden="true" /> {tr("localBrushControls.addBrush")}
          </button>
          <button
            type="button"
            className={`btn btn-xs ${brushRefineActive && state.brush.mode === "erase" ? "btn-accent" : "btn-glass"}`}
            aria-pressed={brushRefineActive && state.brush.mode === "erase"}
            disabled={!previewReady}
            title={tr("localBrushControls.eraseFromMask")}
            onClick={() => onState({
              toolActive: true,
              showMask: true,
              brushRefine: !(brushRefineActive && state.brush.mode === "erase"),
              colorRangePicker: false,
              brush: { ...state.brush, mode: "erase" },
            })}
          >
            <Eraser size={11} aria-hidden="true" /> {tr("localBrushControls.subtractBrush")}
          </button>
          {layer.strokes.length > 0 && (
            <button
              type="button"
              className="link-btn"
              title={tr("localBrushControls.clearEdgeStrokesOnThisLayer")}
              onClick={() => update(tr("localBrushControls.clearEdgeStrokes"), (current) => ({ ...current, strokes: [] }))}
            >
              {tr("localBrushControls.clearEdges")}{layer.strokes.length})
            </button>
          )}
        </div>
        </>
      ) : null}

      <fieldset className="local-fieldset" disabled={!layer}>
        {showBrushControls && (
          <>
            <OpticalSlider
              label={tr("localBrushControls.brushSize")}
              min={0.005}
              max={0.35}
              step={0.005}
              suffix="%"
              defaultValue={0.08}
              value={state.brush.size}
              disabled={!layer}
              hint={tr("localBrushControls.brushDiameterRelativeToImageSize")}
              onChange={(val) => onState({ brush: { ...state.brush, size: val } })}
            />
            <OpticalSlider
              label={tr("localBrushControls.feather")}
              ariaLabel={tr("localBrushControls.brushFeather")}
              min={0}
              max={1}
              step={0.01}
              defaultValue={0.5}
              value={state.brush.feather}
              disabled={!layer}
              onChange={(val) => onState({ brush: { ...state.brush, feather: val } })}
            />
            <OpticalSlider
              label={tr("localBrushControls.flow")}
              ariaLabel={tr("localBrushControls.brushFlow")}
              min={0.05}
              max={1}
              step={0.01}
              defaultValue={0.7}
              value={state.brush.flow}
              disabled={!layer}
              onChange={(val) => onState({ brush: { ...state.brush, flow: val } })}
            />
            <OpticalSlider
              label={tr("frequencySeparationControls.penPressureSensitivity")}
              ariaLabel={tr("frequencySeparationControls.penPressureSensitivity")}
              min={0}
              max={1}
              step={0.05}
              defaultValue={0.85}
              value={state.pressureSensitivity ?? 0.85}
              disabled={!layer}
              hint={tr("localBrushControls.wacomOrPenPressureAdjustsFlow")}
              onChange={(val) => onState({ pressureSensitivity: val })}
            />
          </>
        )}

        {isSemantic && layer && (
          <OpticalSlider
            label={tr("localBrushControls.aiEdgeFeather")}
            ariaLabel={tr("localBrushControls.aiMaskEdgeFeather")}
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
            onChange={(val) => update(tr("localBrushControls.aiMaskFeather"), (current) => ({ ...current, feather: val }))}
          />
        )}

        {maskType === "radial_gradient" && layer && !brushRefineActive && (
          <>
            <OpticalSlider
              label={tr("localBrushControls.radialFeather")}
              min={0}
              max={1}
              step={0.01}
              defaultValue={0.5}
              value={(layer.radial_gradient ?? DEFAULT_RADIAL_GRADIENT).feather}
              onChange={(val) => update(tr("localBrushControls.radialGradientFeather"), (current) => ({
                ...current,
                radial_gradient: { ...(current.radial_gradient ?? DEFAULT_RADIAL_GRADIENT), feather: val },
              }))}
            />
            <OpticalSlider
              label={tr("localBrushControls.rotation")}
              min={-180}
              max={180}
              step={1}
              scale={1}
              defaultValue={0}
              value={(layer.radial_gradient ?? DEFAULT_RADIAL_GRADIENT).angle}
              onChange={(val) => update(tr("localBrushControls.radialRotation"), (current) => ({
                ...current,
                radial_gradient: { ...(current.radial_gradient ?? DEFAULT_RADIAL_GRADIENT), angle: val },
              }))}
            />
          </>
        )}

        <OpticalSlider
          label={tr("localBrushControls.layerOpacity")}
          min={0}
          max={1}
          step={0.01}
          defaultValue={1}
          value={layer?.opacity ?? 1}
          disabled={!layer}
          onChange={(val) => update(tr("localBrushControls.layerOpacity"), (current) => ({ ...current, opacity: val }))}
        />
      </fieldset>

      {layer && (
        <>
          <div className="local-layer-actions">
            <button type="button" className="link-btn icon-link"
              onClick={() => update(layer.visible ? tr("localBrushControls.hideLocalLayer") : tr("localBrushControls.showLocalLayer"), (current) => ({ ...current, visible: !current.visible }))}>
              {layer.visible ? <Eye size={13} aria-hidden="true" /> : <EyeOff size={13} aria-hidden="true" />} {layer.visible ? tr("localBrushControls.visible") : tr("localBrushControls.hidden")}
            </button>
            <label className="inline-check">
              <input
                type="checkbox"
                checked={invert}
                aria-label={tr("localBrushControls.invertMask")}
                onChange={(event) => update(event.target.checked ? tr("localBrushControls.invertLocalMask") : tr("localBrushControls.undoInversion"), (current) => ({
                  ...current,
                  invert: event.target.checked,
                }))}
              />
              {tr("localBrushControls.invertMask")}
            </label>
            <label className="inline-check">
              <input type="checkbox" checked={state.showMask}
                onChange={(event) => onState({ showMask: event.target.checked })} />
              {tr("localBrushControls.showMask")}
            </label>
            {isPureBrush ? (
              <button type="button" className="link-btn" disabled={!layer.strokes.length}
                onClick={() => update(tr("localBrushControls.clearStrokes"), (current) => ({ ...current, strokes: [] }))}>{tr("localBrushControls.clearStrokes")}</button>
            ) : isGradient ? (
              <button
                type="button"
                className="link-btn"
                onClick={() => update(tr("localBrushControls.resetGradientPosition"), (current) => (
                  maskType === "linear_gradient"
                    ? { ...current, linear_gradient: { start: [...DEFAULT_LINEAR_GRADIENT.start], end: [...DEFAULT_LINEAR_GRADIENT.end] } }
                    : { ...current, radial_gradient: { ...DEFAULT_RADIAL_GRADIENT, radii: [...DEFAULT_RADIAL_GRADIENT.radii] } }
                ))}
              >
                {tr("localBrushControls.resetGradient")}
              </button>
            ) : null}
            <button type="button" className="link-btn local-delete" title={tr("localBrushControls.layerDeletionCanBeUndone")}
              onClick={() => {
                onChange({ ...settings, local_adjustments: layers.filter((item) => item.id !== layer.id) }, tr("localBrushControls.deleteLocalLayer"));
                onState({ layerId: null, toolActive: false, brushRefine: false, colorRangePicker: false });
              }}><Trash2 size={12} aria-hidden="true" /> {tr("aiModelCenterDialog.delete2")}</button>
          </div>

          <CollapsibleDetails
            className="edit-subdetails local-range-details"
            autoOpen={modifiers.length > 0}
            summary={tr("localBrushControls.compositeMask2", { value: modifiers.length > 0 ? tr("localBrushControls.combined2", { count: modifiers.length }) : tr("localBrushControls.addSubtractIntersect") })}
          >
            <div className="local-range-body">
              <div className="local-modifier-add-row">
                <select
                  aria-label={tr("localBrushControls.maskOperation")}
                  value={newModOp}
                  onChange={(e) => setNewModOp(e.target.value as LocalMaskBoolOp)}
                >
                  <option value="subtract">{tr("localBrushControls.subtract")}</option>
                  <option value="add">{tr("localBrushControls.add")}</option>
                  <option value="intersect">{tr("localBrushControls.intersect")}</option>
                </select>
                <select
                  aria-label={tr("localBrushControls.submaskType")}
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
                  <Plus size={11} aria-hidden="true" /> {tr("localBrushControls.combine")}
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
                        aria-label={tr("localBrushControls.removeMask", { MASK_TYPE_LABEL: MASK_TYPE_LABEL[mod.kind] })}
                        onClick={() =>
                          update(tr("localBrushControls.removeSubmask"), (current) => ({
                            ...current,
                            modifiers: (current.modifiers ?? []).filter((_, i) => i !== idx),
                          }))
                        }
                      >
                        {tr("collaborationPanel.remove")}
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
            summary={tr("localBrushControls.range", { value: rangeMask.mode === "luminance" ? tr("localBrushControls.luminanceRange") : rangeMask.mode === "color" ? tr("localBrushControls.colorRange") : tr("localBrushControls.none") })}
          >
            <div className="local-range-body">
              <div className="local-range-modes" role="group" aria-label={tr("localBrushControls.rangeMaskMode")}>
                {RANGE_MODE_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`btn btn-xs ${rangeMask.mode === opt.id ? "btn-accent" : "btn-glass"}`}
                    aria-pressed={rangeMask.mode === opt.id}
                    onClick={() => {
                      updateRange(historyMessage("localBrushControls.rangeMask", { label: opt.label }), { mode: opt.id });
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
                    label={tr("localBrushControls.minLuminance")}
                    ariaLabel={tr("localBrushControls.minimumRangeLuminance")}
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={0}
                    value={rangeMask.min_luma}
                    onChange={(val) => updateRange(tr("localBrushControls.lowerLuminanceBound"), { min_luma: Math.round(val) })}
                  />
                  <OpticalSlider
                    label={tr("localBrushControls.maxLuminance")}
                    ariaLabel={tr("localBrushControls.maximumRangeLuminance")}
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={100}
                    value={rangeMask.max_luma}
                    onChange={(val) => updateRange(tr("localBrushControls.upperLuminanceBound"), { max_luma: Math.round(val) })}
                  />
                  <OpticalSlider
                    label={tr("localBrushControls.featherSmoothness")}
                    ariaLabel={tr("localBrushControls.luminanceSmoothing")}
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={25}
                    value={rangeMask.smoothness}
                    onChange={(val) => updateRange(tr("localBrushControls.luminanceSmoothing"), { smoothness: Math.round(val) })}
                  />
                </div>
              )}

              {rangeMask.mode === "color" && (
                <div className="slider-stack">
                  <div className="color-range-picker-row">
                    <span
                      className="color-range-swatch"
                      style={{ backgroundColor: rgbNormToCss(rangeMask.target_rgb) }}
                      title={tr("localBrushControls.targetRgb", { value: rangeMask.target_rgb.map((v) => Math.round(v * 255)).join(", ") })}
                    />
                    <span className="color-range-rgb tnum">
                      RGB {rangeMask.target_rgb.map((v) => Math.round(v * 255)).join(" / ")}
                    </span>
                    <button
                      type="button"
                      className={`btn btn-xs ${colorPickerActive ? "btn-accent" : "btn-glass"}`}
                      aria-pressed={colorPickerActive}
                      disabled={!previewReady}
                      title={tr("localBrushControls.sampleACanvasColor")}
                      onClick={() => onState({
                        toolActive: true,
                        showMask: true,
                        brushRefine: false,
                        colorRangePicker: !colorPickerActive,
                      })}
                    >
                      <Pipette size={11} aria-hidden="true" /> {colorPickerActive ? tr("localBrushControls.sampling") : tr("localBrushControls.canvasPicker")}
                    </button>
                  </div>
                  <OpticalSlider
                    label={tr("localBrushControls.colorTolerance")}
                    ariaLabel={tr("localBrushControls.rangeTolerance")}
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={35}
                    value={rangeMask.tolerance}
                    onChange={(val) => updateRange(tr("localBrushControls.rangeTolerance"), { tolerance: Math.round(val) })}
                  />
                  <OpticalSlider
                    label={tr("localBrushControls.transition")}
                    ariaLabel={tr("localBrushControls.rangeSmoothing")}
                    min={0}
                    max={100}
                    step={1}
                    scale={1}
                    defaultValue={25}
                    value={rangeMask.smoothness}
                    onChange={(val) => updateRange(tr("localBrushControls.rangeSmoothing"), { smoothness: Math.round(val) })}
                  />
                </div>
              )}
            </div>
          </CollapsibleDetails>

          <div className="local-slider-section">
            <span className="local-section-tag">{tr("localBrushControls.localLightAndColor")}</span>
            {TONE_SLIDERS.map(({ field, label, min, max, step, scale = 100, suffix, hint }) => (
              <OpticalSlider
                key={field}
                label={label}
                ariaLabel={tr("localBrushControls.local", { label })}
                min={min}
                max={max}
                step={step}
                scale={scale}
                suffix={suffix}
                hint={hint}
                defaultValue={0}
                value={layer.adjustments[field] ?? 0}
                onChange={(val) => update(historyMessage("localBrushControls.local", { label }), (current) => ({
                  ...current, adjustments: { ...current.adjustments, [field]: val },
                }))}
              />
            ))}
          </div>

          <div className="local-slider-section">
            <span className="local-section-tag">{tr("localBrushControls.localDetailClaritySharpeningDehaze")}</span>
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

          {layer.strokes.length >= 64 && <div className="person-hint text-warn">{tr("localBrushControls.64StrokesReachedAddALayer")}</div>}
        </>
      )}
    </div>
  );
}

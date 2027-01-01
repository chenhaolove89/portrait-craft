import { tr } from "../i18n";
import {
  Blend,
  Crosshair,
  Eye,
  EyeOff,
  Layers2,
  Pipette,
  Sparkles,
  Stamp,
  Trash2,
  Undo2,
} from "lucide-react";
import { defaultFrequencySeparation } from "../services/recipes";
import type {
  EditSettings,
  FreqSepMethod,
  FreqSepSoloView,
  FreqSepToolMode,
  FrequencySeparationSettings,
} from "../types/api";
import type { FrequencySeparationEditorState } from "./FrequencySeparationCanvas";
import { isHighFreqTool } from "./FrequencySeparationCanvas";
import { OpticalSlider } from "./OpticalSlider";

interface FrequencySeparationControlsProps {
  settings: EditSettings;
  state: FrequencySeparationEditorState;
  previewReady: boolean;
  onState: (patch: Partial<FrequencySeparationEditorState>) => void;
  onUpdateConfig: (patch: Partial<Pick<FrequencySeparationSettings, "method" | "split_radius" | "radius_px">>, label: string) => void;
  onUndoLow: () => void;
  onUndoHigh: () => void;
  onClearAll: () => void;
}

const SOLO_VIEWS: ReadonlyArray<{ id: FreqSepSoloView; label: string; hint: string }> = [
  { id: "composite", get label() { return tr("frequencySeparationControls.composite"); }, get hint() { return tr("frequencySeparationControls.combineToneAndTextureWithoutLoss"); } },
  { id: "low", get label() { return tr("frequencySeparationControls.lowTone"); }, get hint() { return tr("frequencySeparationControls.hidePoresToInspectSkinTone"); } },
  { id: "high", get label() { return tr("frequencySeparationControls.highTexture"); }, get hint() { return tr("frequencySeparationControls.inspectPoresSpotsAndFlyawaysIn"); } },
];

const METHODS: ReadonlyArray<{ id: FreqSepMethod; label: string; hint: string }> = [
  { id: "median_bilateral", get label() { return tr("frequencySeparationControls.edgePreserving"); }, get hint() { return tr("frequencySeparationControls.medianAndBilateralFiltersReduceHalos"); } },
  { id: "gaussian", get label() { return tr("frequencySeparationControls.gaussian"); }, get hint() { return tr("frequencySeparationControls.classicGaussianSeparationForSmoothTransitions"); } },
];

export function FrequencySeparationControls({
  settings,
  state,
  previewReady,
  onState,
  onUpdateConfig,
  onUndoLow,
  onUndoHigh,
  onClearAll,
}: FrequencySeparationControlsProps) {
  const fs = settings.frequency_separation ?? defaultFrequencySeparation();
  const lowCount = fs.low_strokes.length;
  const highCount = fs.high_strokes.length;
  const totalCount = lowCount + highCount;
  const highActive = isHighFreqTool(state.tool);

  const selectTool = (tool: FreqSepToolMode) => {
    const switchingToHigh = isHighFreqTool(tool);
    const defaultRadius = switchingToHigh ? Math.min(state.radius, 0.024) : Math.max(state.radius, 0.036);
    const defaultFlow = tool === "high_clone" || tool === "high_heal" ? 0.88 : 0.46;
    onState({
      active: true,
      tool,
      radius: Math.round(defaultRadius * 1000) / 1000,
      feather: switchingToHigh ? 0.45 : 0.72,
      flow: defaultFlow,
    });
  };

  return (
    <div className="freq-sep-controls" aria-label={tr("frequencySeparationControls.manualFrequencySeparation")}>
      <div className="liquify-header-row">
        <span className="liquify-count-badge tnum">
          <Layers2 size={12} aria-hidden="true" /> {tr("frequencySeparationControls.low")} {lowCount} {tr("frequencySeparationControls.high")} {highCount}
        </span>
        <button
          type="button"
          className={`btn btn-xs ${state.active ? "btn-accent" : "btn-glass"}`}
          disabled={!previewReady}
          aria-pressed={state.active}
          onClick={() => onState({ active: !state.active, ...(state.active ? { soloView: "composite" } : {}) })}
        >
          {state.active ? tr("frequencySeparationControls.exitFrequenciesF") : tr("frequencySeparationControls.separateF")}
        </button>
      </div>

      {/* ── 单频检视切换（合成 / 仅低频光影 / 仅高频 50% 灰纹理） ── */}
      <div className="freq-sep-block">
        <span className="freq-sep-sublabel">{tr("frequencySeparationControls.soloPreview")}</span>
        <div className="edit-tabs freq-sep-solo-tabs" role="group" aria-label={tr("frequencySeparationControls.frequencyView")}>
          {SOLO_VIEWS.map((view) => (
            <button
              key={view.id}
              type="button"
              aria-pressed={state.soloView === view.id}
              disabled={!previewReady}
              title={view.hint}
              onClick={() => onState({ soloView: view.id })}
            >
              {view.label}
            </button>
          ))}
        </div>
      </div>

      {/* ── 拆分核与拆分半径 ── */}
      <div className="freq-sep-block">
        <div className="freq-sep-row-head">
          <span className="freq-sep-sublabel">{tr("frequencySeparationControls.lowPassFilter")}</span>
          <span className="freq-sep-radius-chip tnum">
            {tr("frequencySeparationControls.radius")} {(fs.split_radius * 100).toFixed(2)}%
          </span>
        </div>
        <div className="edit-tabs freq-sep-method-tabs" role="group" aria-label={tr("frequencySeparationControls.separationFilter")}>
          {METHODS.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-pressed={fs.method === m.id}
              disabled={!previewReady}
              title={m.hint}
              onClick={() => onUpdateConfig({ method: m.id }, tr("frequencySeparationControls.filter", { label: m.label }))}
            >
              {m.label}
            </button>
          ))}
        </div>
        <OpticalSlider
          label={tr("frequencySeparationControls.radius0225")}
          min={0.002}
          max={0.025}
          step={0.0005}
          scale={100}
          suffix="%"
          defaultValue={0.008}
          value={fs.split_radius}
          disabled={!previewReady}
          hint={tr("frequencySeparationControls.lowerValuesRetainSubtleShadingHigher")}
          onChange={(val) =>
            onUpdateConfig(
              { split_radius: Math.round(val * 10000) / 10000, radius_px: null },
              tr("frequencySeparationControls.adjustSeparationRadius"),
            )
          }
        />
      </div>

      {/* ── 双层四态画笔工具 ── */}
      <div className="freq-sep-block">
        <span className="freq-sep-sublabel">{tr("frequencySeparationControls.lowLightAndColorPreservingPores")}</span>
        <div className="edit-tabs freq-sep-tool-tabs" role="group" aria-label={tr("frequencySeparationControls.lowFrequencyBrush")}>
          <button
            type="button"
            aria-pressed={state.active && state.tool === "mixer_smooth"}
            disabled={!previewReady}
            title={tr("frequencySeparationControls.smoothShadowsUnderEyeDarknessAnd")}
            onClick={() => selectTool("mixer_smooth")}
          >
            <Blend size={13} aria-hidden="true" /> {tr("frequencySeparationControls.mixerBrush")}
          </button>
          <button
            type="button"
            aria-pressed={state.active && state.tool === "low_sample_paint"}
            disabled={!previewReady}
            title={tr("frequencySeparationControls.altClickNearbySkinThenBrush")}
            onClick={() => selectTool("low_sample_paint")}
          >
            <Pipette size={13} aria-hidden="true" /> {tr("frequencySeparationControls.sampleAndBlend")}
          </button>
        </div>
      </div>

      <div className="freq-sep-block">
        <span className="freq-sep-sublabel">{tr("frequencySeparationControls.highTextureWithoutChangingColor")}</span>
        <div className="edit-tabs freq-sep-tool-tabs" role="group" aria-label={tr("frequencySeparationControls.highFrequencyBrush")}>
          <button
            type="button"
            aria-pressed={state.active && state.tool === "high_clone"}
            disabled={!previewReady}
            title={tr("frequencySeparationControls.altClickCleanSkinToClone")}
            onClick={() => selectTool("high_clone")}
          >
            <Stamp size={13} aria-hidden="true" /> {tr("frequencySeparationControls.cloneTextureAltToSample")}
          </button>
          <button
            type="button"
            aria-pressed={state.active && state.tool === "high_heal"}
            disabled={!previewReady}
            title={tr("frequencySeparationControls.reduceSpotsDrySkinAndStray")}
            onClick={() => selectTool("high_heal")}
          >
            <Sparkles size={13} aria-hidden="true" /> {tr("frequencySeparationControls.healDetailsAndFlyaways")}
          </button>
        </div>
      </div>

      {/* ── 模式实时提示条 ── */}
      {state.active && state.tool === "high_clone" && (
        <p className="person-hint freq-sep-tip" role="status">
          <Crosshair size={12} aria-hidden="true" />
          {state.cloneSource
            ? tr("frequencySeparationControls.textureSourceLockedPaintToClone")
            : tr("frequencySeparationControls.altClickOrClickCleanSkin")}
        </p>
      )}
      {state.active && state.tool === "low_sample_paint" && (
        <p className="person-hint freq-sep-tip" role="status">
          <Pipette size={12} aria-hidden="true" />
          {state.lowSamplePoint
            ? tr("frequencySeparationControls.colorLockedBrushOverUnevenSkin")
            : tr("frequencySeparationControls.altClickToSampleSkinOr")}
        </p>
      )}

      {/* ── 画笔光学滑块 ── */}
      <div className="slider-stack">
        <OpticalSlider
          label={tr("frequencySeparationControls.brushRadius")}
          min={0.004}
          max={highActive ? 0.25 : 0.30}
          step={0.002}
          suffix="%"
          defaultValue={highActive ? 0.018 : 0.042}
          value={Math.min(highActive ? 0.25 : 0.30, state.radius)}
          disabled={!previewReady}
          hint={tr("frequencySeparationControls.brushRadiusRelativeToImageSize")}
          onChange={(val) => onState({ radius: val })}
        />
        <OpticalSlider
          label={tr("frequencySeparationControls.feather")}
          min={0}
          max={1}
          step={0.05}
          defaultValue={highActive ? 0.45 : 0.72}
          value={state.feather}
          disabled={!previewReady}
          onChange={(val) => onState({ feather: val })}
        />
        <OpticalSlider
          label={tr("frequencySeparationControls.flow")}
          min={0.05}
          max={1}
          step={0.02}
          defaultValue={highActive ? 0.88 : 0.48}
          value={state.flow}
          disabled={!previewReady}
          onChange={(val) => onState({ flow: val })}
        />
        <OpticalSlider
          label={tr("frequencySeparationControls.penPressureSensitivity")}
          min={0}
          max={1}
          step={0.05}
          defaultValue={0.85}
          scale={100}
          suffix="%"
          value={state.pressureSensitivity ?? 0.85}
          disabled={!previewReady}
          hint={tr("frequencySeparationControls.penPressureControlsMixerAndStamp")}
          onChange={(val) => onState({ pressureSensitivity: val })}
        />
      </div>

      {(lowCount >= 128 || highCount >= 128) && (
        <p className="person-hint" role="status">{tr("frequencySeparationControls.128StrokesPerLayerReachedUndo")}</p>
      )}

      {/* ── 独立撤销与轨迹开关 ── */}
      <div className="local-layer-actions liquify-actions freq-sep-actions">
        <button
          type="button"
          className="link-btn icon-link"
          onClick={() => onState({ showOverlay: !state.showOverlay })}
        >
          {state.showOverlay ? <Eye size={12} aria-hidden="true" /> : <EyeOff size={12} aria-hidden="true" />}
          {state.showOverlay ? tr("frequencySeparationControls.hideStrokes") : tr("frequencySeparationControls.showStrokes")}
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!lowCount}
          onClick={onUndoLow}
          title={tr("frequencySeparationControls.undoLastLowFrequencyStroke")}
        >
          <Undo2 size={12} aria-hidden="true" /> {tr("frequencySeparationControls.undoLow")}
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!highCount}
          onClick={onUndoHigh}
          title={tr("frequencySeparationControls.undoLastHighFrequencyStroke")}
        >
          <Undo2 size={12} aria-hidden="true" /> {tr("frequencySeparationControls.undoHigh")}
        </button>
        <button
          type="button"
          className="link-btn local-delete"
          disabled={!totalCount}
          onClick={onClearAll}
        >
          <Trash2 size={12} aria-hidden="true" /> {tr("frequencySeparationControls.clearAll")}
        </button>
      </div>
    </div>
  );
}

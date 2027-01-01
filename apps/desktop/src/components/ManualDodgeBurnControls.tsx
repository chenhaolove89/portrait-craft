import { tr } from "../i18n";
import { Contrast, Eye, EyeOff, Moon, Sun, Trash2, Undo2 } from "lucide-react";
import type { DodgeBurnRange, EditSettings } from "../types/api";
import type { DodgeBurnEditorState } from "./DodgeBurnCanvas";
import { OpticalSlider } from "./OpticalSlider";

interface ManualDodgeBurnControlsProps {
  settings: EditSettings;
  state: DodgeBurnEditorState;
  previewReady: boolean;
  onState: (patch: Partial<DodgeBurnEditorState>) => void;
  onUndo: () => void;
  onClear: () => void;
}

const RANGES: Array<{ id: DodgeBurnRange; label: string }> = [
  { id: "shadows", get label() { return tr("centerViewport.shadows"); } },
  { id: "midtones", get label() { return tr("centerViewport.midtones"); } },
  { id: "highlights", get label() { return tr("centerViewport.highlights"); } },
];

export function ManualDodgeBurnControls({
  settings,
  state,
  previewReady,
  onState,
  onUndo,
  onClear,
}: ManualDodgeBurnControlsProps) {
  const strokes = settings.dodge_burn_strokes ?? [];
  const dodgeCount = strokes.filter((s) => s.mode === "dodge").length;
  const burnCount = strokes.filter((s) => s.mode === "burn").length;

  return (
    <div className="dodge-burn-controls">
      <div className="liquify-header-row">
        <span className="liquify-count-badge tnum">
          <Contrast size={12} aria-hidden="true" /> {tr("manualDodgeBurnControls.dodge")} {dodgeCount} {tr("manualDodgeBurnControls.burn")} {burnCount}
        </span>
        <button
          type="button"
          className={`btn btn-xs ${state.active ? "btn-accent" : "btn-glass"}`}
          disabled={!previewReady}
          aria-pressed={state.active}
          onClick={() => onState({ active: !state.active })}
        >
          {state.active ? tr("manualDodgeBurnControls.exitDodgeAndBurn") : tr("manualDodgeBurnControls.startDodgeAndBurn")}
        </button>
      </div>

      <div className="edit-tabs dodge-burn-mode-tabs" role="group" aria-label={tr("manualDodgeBurnControls.dodgeAndBurnMode")}>
        <button
          type="button"
          aria-pressed={state.active && state.mode === "dodge"}
          disabled={!previewReady}
          title={tr("manualDodgeBurnControls.lightenNoseBrowCheekbonesOrTear")}
          onClick={() => onState({ active: true, mode: "dodge" })}
        >
          <Sun size={13} aria-hidden="true" /> {tr("centerViewport.dodge")}
        </button>
        <button
          type="button"
          aria-pressed={state.active && state.mode === "burn"}
          disabled={!previewReady}
          title={tr("manualDodgeBurnControls.shadeJawNoseAndHairlineGently")}
          onClick={() => onState({ active: true, mode: "burn" })}
        >
          <Moon size={13} aria-hidden="true" /> {tr("centerViewport.burn")}
        </button>
      </div>

      <div className="edit-tabs dodge-burn-range-tabs" role="group" aria-label={tr("manualDodgeBurnControls.tonalRange")}>
        {RANGES.map((item) => (
          <button
            key={item.id}
            type="button"
            aria-pressed={state.range === item.id}
            disabled={!previewReady}
            onClick={() => onState({ range: item.id })}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="slider-stack">
        <OpticalSlider
          label={tr("frequencySeparationControls.brushRadius")}
          min={0.004}
          max={0.28}
          step={0.004}
          suffix="%"
          defaultValue={0.04}
          value={state.radius}
          disabled={!previewReady}
          hint={tr("manualDodgeBurnControls.dodgeAndBurnRadiusRelativeTo")}
          onChange={(val) => onState({ radius: val })}
        />
        <OpticalSlider
          label={tr("frequencySeparationControls.feather")}
          min={0}
          max={1}
          step={0.05}
          defaultValue={0.65}
          value={state.feather}
          disabled={!previewReady}
          onChange={(val) => onState({ feather: val })}
        />
        <OpticalSlider
          label={tr("frequencySeparationControls.flow")}
          min={0.05}
          max={1}
          step={0.02}
          defaultValue={0.35}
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
          hint={tr("manualDodgeBurnControls.penPressureAndTiltControlFlow")}
          onChange={(val) => onState({ pressureSensitivity: val })}
        />
      </div>

      {strokes.length >= 128 && (
        <p className="person-hint" role="status">{tr("manualDodgeBurnControls.128StrokesReachedUndoOrClear")}</p>
      )}

      <div className="local-layer-actions liquify-actions">
        <button
          type="button"
          className="link-btn icon-link"
          onClick={() => onState({ showOverlay: !state.showOverlay })}
        >
          {state.showOverlay ? <Eye size={12} aria-hidden="true" /> : <EyeOff size={12} aria-hidden="true" />}
          {state.showOverlay ? tr("manualDodgeBurnControls.showStrokePaths") : tr("manualDodgeBurnControls.hideStrokePaths")}
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!strokes.length}
          onClick={onUndo}
          title={tr("manualDodgeBurnControls.undoLastDodgeOrBurnStroke")}
        >
          <Undo2 size={12} aria-hidden="true" /> {tr("manualDodgeBurnControls.undoStroke")}
        </button>
        <button
          type="button"
          className="link-btn local-delete"
          disabled={!strokes.length}
          onClick={onClear}
        >
          <Trash2 size={12} aria-hidden="true" /> {tr("frequencySeparationControls.clearAll")}
        </button>
      </div>
    </div>
  );
}

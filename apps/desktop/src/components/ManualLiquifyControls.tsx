import { tr } from "../i18n";
import { Eye, EyeOff, RotateCcw, Snowflake, Sparkles, Trash2, Undo2, Waves } from "lucide-react";
import type { EditSettings } from "../types/api";
import type { LiquifyEditorState, LiquifyToolMode } from "./LiquifyCanvas";
import { OpticalSlider } from "./OpticalSlider";

interface ManualLiquifyControlsProps {
  settings: EditSettings;
  state: LiquifyEditorState;
  previewReady: boolean;
  onState: (patch: Partial<LiquifyEditorState>) => void;
  onUndoLiquify: () => void;
  onUndoFreeze: () => void;
  onClearLiquify: () => void;
  onClearFreeze: () => void;
}

const MODES: Array<{ id: LiquifyToolMode; label: string; title: string }> = [
  { id: "push", get label() { return tr("centerViewport.warp"); }, get title() { return tr("manualLiquifyControls.forwardWarpBrush"); } },
  { id: "reconstruct", get label() { return tr("manualLiquifyControls.reconstruct"); }, get title() { return tr("manualLiquifyControls.graduallyReverseLocalWarping"); } },
  { id: "freeze_paint", get label() { return tr("centerViewport.freeze"); }, get title() { return tr("manualLiquifyControls.paintProtectionToPreventUnwantedChanges"); } },
  { id: "freeze_erase", get label() { return tr("centerViewport.thaw"); }, get title() { return tr("manualLiquifyControls.eraseFreezeMask"); } },
];

export function ManualLiquifyControls({
  settings,
  state,
  previewReady,
  onState,
  onUndoLiquify,
  onUndoFreeze,
  onClearLiquify,
  onClearFreeze,
}: ManualLiquifyControlsProps) {
  const liquifyCount = settings.liquify_strokes?.length ?? 0;
  const freezeCount = settings.liquify_freeze_strokes?.length ?? 0;

  return (
    <div className="liquify-controls">
      <div className="liquify-header-row">
        <span className="liquify-count-badge tnum">
          <Waves size={12} aria-hidden="true" /> {tr("centerViewport.warp")} {liquifyCount} {tr("manualLiquifyControls.strokes")} <Snowflake size={11} aria-hidden="true" /> {tr("manualLiquifyControls.freeze")} {freezeCount} {tr("manualLiquifyControls.strokes2")}
        </span>
        <button
          type="button"
          className={`btn btn-xs ${state.active ? "btn-accent" : "btn-glass"}`}
          disabled={!previewReady}
          aria-pressed={state.active}
          onClick={() => onState({ active: !state.active })}
        >
          {state.active ? tr("manualLiquifyControls.exitLiquify") : tr("manualLiquifyControls.startLiquify")}
        </button>
      </div>

      <div className="edit-tabs liquify-mode-tabs" role="group" aria-label={tr("manualLiquifyControls.liquifyBrush")}>
        {MODES.map((item) => (
          <button
            key={item.id}
            type="button"
            title={item.title}
            aria-pressed={state.active && state.mode === item.id}
            disabled={!previewReady}
            onClick={() => onState({ active: true, mode: item.id })}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="slider-stack">
        <OpticalSlider
          label={tr("manualLiquifyControls.warpRadius")}
          min={0.008}
          max={0.28}
          step={0.004}
          suffix="%"
          defaultValue={0.06}
          value={state.radius}
          disabled={!previewReady}
          hint={tr("manualLiquifyControls.warpRadiusRelativeToImageSize")}
          onChange={(val) => onState({ radius: val })}
        />
        <OpticalSlider
          label={tr("manualLiquifyControls.warpStrength")}
          min={0.05}
          max={1}
          step={0.01}
          defaultValue={0.45}
          value={state.strength}
          disabled={!previewReady || state.mode === "freeze_paint" || state.mode === "freeze_erase"}
          onChange={(val) => onState({ strength: val })}
        />
      </div>

      <div className="local-layer-actions liquify-actions">
        <button
          type="button"
          className="link-btn icon-link"
          onClick={() => onState({ showFreezeMask: !state.showFreezeMask })}
        >
          {state.showFreezeMask ? <Eye size={12} aria-hidden="true" /> : <EyeOff size={12} aria-hidden="true" />}
          {state.showFreezeMask ? tr("manualLiquifyControls.showFrozenAreas") : tr("manualLiquifyControls.hideFrozenAreas")}
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!liquifyCount}
          onClick={onUndoLiquify}
          title={tr("manualLiquifyControls.undoLastWarp")}
        >
          <Undo2 size={12} aria-hidden="true" /> {tr("manualLiquifyControls.undoWarp")}
        </button>
        {freezeCount > 0 && (
          <button
            type="button"
            className="link-btn icon-link"
            onClick={onUndoFreeze}
            title={tr("manualLiquifyControls.undoLastFreezeStroke")}
          >
            <RotateCcw size={12} aria-hidden="true" /> {tr("manualLiquifyControls.undoFreeze")}
          </button>
        )}
        <button
          type="button"
          className="link-btn local-delete"
          disabled={!liquifyCount}
          onClick={onClearLiquify}
        >
          <Trash2 size={12} aria-hidden="true" /> {tr("manualLiquifyControls.clearWarps")}
        </button>
        {freezeCount > 0 && (
          <button
            type="button"
            className="link-btn local-delete"
            onClick={onClearFreeze}
          >
            <Sparkles size={12} aria-hidden="true" /> {tr("manualLiquifyControls.clearFreeze")}
          </button>
        )}
      </div>
    </div>
  );
}

import { tr } from "../../i18n";
import { useEffect, useRef, useState } from "react";
import { useAutoPilot } from "../../services/useAutoPilot";
import type { AutoPilotScope } from "../../services/useAutoPilot";
import { defaultRestoreSettings } from "../../services/recipes";
import type { AutoColorMix, AutoPilotResponse, EditSettings, WorkbenchRecipe } from "../../types/api";
import { OpticalSlider } from "../OpticalSlider";
import "./cleanup.css";

type Props = {
  inputPath?: string;
  recipe: WorkbenchRecipe;
  disabled?: boolean;
  autoPilotBusy?: boolean;
  autoPilotScope?: AutoPilotScope;
  onChange: (recipe: WorkbenchRecipe, label: string) => void;
};

export function autoColorMix(result: AutoPilotResponse, strength: number): AutoColorMix {
  const { exposure, contrast, highlights, shadows, whites, blacks, temperature, tint } = result;
  return { exposure, contrast, highlights, shadows, whites, blacks, temperature, tint, strength };
}

function Control({ name, value, initial, disabled, pending, onToggle, onSlide }: {
  name: string;
  value: number | null | undefined;
  initial: number;
  disabled?: boolean;
  pending?: boolean;
  onToggle: (enable: boolean) => void;
  onSlide: (value: number) => void;
}) {
  return (
    <div className="ai-quick-row">
      <label className="atelier-switch-row">
        <span>{name}</span>
        {pending && <span role="status">{tr("editWorkbench.analyzing")}</span>}
        <input type="checkbox" role="switch" aria-label={name} checked={value != null}
          disabled={disabled || pending} onChange={(event) => onToggle(event.target.checked)} />
      </label>
      {value != null && <OpticalSlider label={tr("manualRepairControls.strength")} ariaLabel={name + tr("manualRepairControls.strength")} value={value} scale={1}
        min={0} max={100} step={1} defaultValue={initial} suffix="%" disabled={disabled} onChange={onSlide} />}
    </div>
  );
}

export function AiAdjustmentPanel(props: Props) {
  const { recipe, inputPath, disabled, autoPilotBusy, autoPilotScope, onChange } = props;
  const settings = recipe.adjustments;
  const restore = settings.restore ?? defaultRestoreSettings();
  const previousRestore = useRef(restore.mode === "denoise" ? null : restore);
  const remembered = useRef({ denoise: 40, skin: 40, color: 65 });
  const [error, setError] = useState("");
  useEffect(() => setError(""), [inputPath, settings.cleanup_id, disabled, autoPilotBusy]);

  function change(patch: Partial<EditSettings>, label: string) {
    onChange({ ...recipe, adjustments: { ...settings, ...patch } }, label);
  }

  // A full initial adjustment replaces the additive AI color layer. Do not let a
  // delayed color request re-enable the layer on top of that adjustment.
  const { autoPilotBusy: busy, handleRunAutoPilot: enableColor } = useAutoPilot(
    { ...autoPilotScope, source: inputPath ?? "", recipe },
    (result) => change({ ai_color: autoColorMix(result, remembered.current.color) }, tr("aiAdjustmentPanel.enableAiColor")),
    setError,
    disabled || autoPilotBusy,
  );

  return (
    <section className="inspector-card ai-quick-panel" aria-label={tr("aiAdjustmentPanel.aiRetouch")}>
      <Control name={tr("aiAdjustmentPanel.aiDenoise")} value={restore.mode === "denoise" ? restore.strength : null} initial={40}
        disabled={disabled || !inputPath}
        onToggle={(enabled) => {
          if (enabled) previousRestore.current = restore;
          else remembered.current.denoise = restore.strength || 40;
          change({ restore: {
            ...restore,
            mode: enabled ? "denoise" : previousRestore.current?.mode ?? "off",
            strength: enabled ? remembered.current.denoise : previousRestore.current?.strength ?? 0,
          } }, enabled ? tr("aiAdjustmentPanel.enableAiDenoise") : tr("aiAdjustmentPanel.disableAiDenoise"));
        }}
        onSlide={(strength) => change({ restore: { ...restore, strength } }, tr("aiAdjustmentPanel.aiDenoiseStrength"))} />
      <Control name={tr("aiAdjustmentPanel.aiSkinRefinement")} value={settings.ai_skin} initial={40} disabled={disabled || !inputPath}
        onToggle={(enabled) => {
          if (!enabled) remembered.current.skin = settings.ai_skin || 40;
          change({ ai_skin: enabled ? remembered.current.skin : undefined }, enabled ? tr("aiAdjustmentPanel.enableAiSkinRefinement") : tr("aiAdjustmentPanel.disableAiSkinRefinement"));
        }}
        onSlide={(ai_skin) => change({ ai_skin }, tr("aiAdjustmentPanel.aiSkinStrength"))} />
      <Control name={tr("aiAdjustmentPanel.aiColor")} value={settings.ai_color?.strength} initial={65}
        disabled={disabled || !inputPath || (autoPilotBusy && !settings.ai_color)} pending={busy}
        onToggle={(enabled) => {
          if (enabled) {
            setError("");
            enableColor();
            return;
          }
          remembered.current.color = settings.ai_color?.strength || 65;
          change({ ai_color: undefined }, tr("aiAdjustmentPanel.disableAiColor"));
        }}
        onSlide={(strength) => {
          if (settings.ai_color) change({ ai_color: { ...settings.ai_color, strength } }, tr("aiAdjustmentPanel.aiColorStrength"));
        }} />
      {error && <span role="alert">{error}</span>}
    </section>
  );
}

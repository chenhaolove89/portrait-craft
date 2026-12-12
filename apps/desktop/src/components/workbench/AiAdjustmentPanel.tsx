import { useEffect, useRef, useState } from "react";
import { analyzeAutoPilot } from "../../services/client";
import { defaultRestoreSettings } from "../../services/recipes";
import type { AutoColorMix, AutoPilotResponse, EditSettings, WorkbenchRecipe } from "../../types/api";
import { OpticalSlider } from "../OpticalSlider";
import "./cleanup.css";

type Props = {
  inputPath?: string;
  recipe: WorkbenchRecipe;
  disabled?: boolean;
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
        {pending && <span role="status">分析中…</span>}
        <input type="checkbox" role="switch" aria-label={name} checked={value != null}
          disabled={disabled || pending} onChange={(event) => onToggle(event.target.checked)} />
      </label>
      {value != null && <OpticalSlider label="强度" ariaLabel={name + "强度"} value={value} scale={1}
        min={0} max={100} step={1} defaultValue={initial} suffix="%" disabled={disabled} onChange={onSlide} />}
    </div>
  );
}

export function AiAdjustmentPanel(props: Props) {
  const { recipe, inputPath, disabled, onChange } = props;
  const settings = recipe.adjustments;
  const restore = settings.restore ?? defaultRestoreSettings();
  const request = useRef<AbortController | null>(null);
  const latest = useRef(props);
  const previousRestore = useRef(restore.mode === "denoise" ? null : restore);
  const remembered = useRef({ denoise: 40, skin: 40, color: 65 });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => { latest.current = props; });
  useEffect(() => () => request.current?.abort(), [inputPath, settings.cleanup_id, disabled]);

  function change(patch: Partial<EditSettings>, label: string) {
    onChange({ ...recipe, adjustments: { ...settings, ...patch } }, label);
  }

  async function enableColor() {
    if (!inputPath || busy) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setError("");
    try {
      const result = await analyzeAutoPilot(inputPath, controller.signal, settings.cleanup_id);
      const current = latest.current;
      if (controller.signal.aborted || current.disabled || current.inputPath !== inputPath) return;
      const active = current.recipe;
      if (active.adjustments.cleanup_id !== settings.cleanup_id) return;
      current.onChange({
        ...active, adjustments: { ...active.adjustments, ai_color: autoColorMix(result, remembered.current.color) },
      }, "开启 AI 调色");
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (request.current === controller) setBusy(false);
    }
  }

  return (
    <section className="inspector-card ai-quick-panel" aria-label="AI 精修">
      <Control name="AI 降噪" value={restore.mode === "denoise" ? restore.strength : null} initial={40}
        disabled={disabled || !inputPath}
        onToggle={(enabled) => {
          if (enabled) previousRestore.current = restore;
          else remembered.current.denoise = restore.strength || 40;
          change({ restore: {
            ...restore,
            mode: enabled ? "denoise" : previousRestore.current?.mode ?? "off",
            strength: enabled ? remembered.current.denoise : previousRestore.current?.strength ?? 0,
          } }, enabled ? "开启 AI 降噪" : "关闭 AI 降噪");
        }}
        onSlide={(strength) => change({ restore: { ...restore, strength } }, "AI 降噪强度")} />
      <Control name="AI 肤质优化" value={settings.ai_skin} initial={40} disabled={disabled || !inputPath}
        onToggle={(enabled) => {
          if (!enabled) remembered.current.skin = settings.ai_skin || 40;
          change({ ai_skin: enabled ? remembered.current.skin : undefined }, enabled ? "开启 AI 肤质优化" : "关闭 AI 肤质优化");
        }}
        onSlide={(ai_skin) => change({ ai_skin }, "AI 肤质强度")} />
      <Control name="AI 调色" value={settings.ai_color?.strength} initial={65}
        disabled={disabled || !inputPath} pending={busy}
        onToggle={(enabled) => {
          if (enabled) return void enableColor();
          remembered.current.color = settings.ai_color?.strength || 65;
          change({ ai_color: undefined }, "关闭 AI 调色");
        }}
        onSlide={(strength) => {
          if (settings.ai_color) change({ ai_color: { ...settings.ai_color, strength } }, "AI 调色强度");
        }} />
      {error && <span role="alert">{error}</span>}
    </section>
  );
}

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
  { id: "shadows", label: "阴影" },
  { id: "midtones", label: "中间调" },
  { id: "highlights", label: "高光" },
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
          <Contrast size={12} aria-hidden="true" /> 减淡 {dodgeCount} · 加深 {burnCount}
        </span>
        <button
          type="button"
          className={`btn btn-xs ${state.active ? "btn-accent" : "btn-glass"}`}
          disabled={!previewReady}
          aria-pressed={state.active}
          onClick={() => onState({ active: !state.active })}
        >
          {state.active ? "退出中性灰" : "进入中性灰画笔"}
        </button>
      </div>

      <div className="edit-tabs dodge-burn-mode-tabs" role="group" aria-label="中性灰光影模式">
        <button
          type="button"
          aria-pressed={state.active && state.mode === "dodge"}
          disabled={!previewReady}
          title="柔和提亮鼻梁、眉骨、苹果肌或泪沟暗影"
          onClick={() => onState({ active: true, mode: "dodge" })}
        >
          <Sun size={13} aria-hidden="true" /> 减淡提亮 (Dodge)
        </button>
        <button
          type="button"
          aria-pressed={state.active && state.mode === "burn"}
          disabled={!previewReady}
          title="柔和压暗下颌缘、鼻侧与发际修容阴影"
          onClick={() => onState({ active: true, mode: "burn" })}
        >
          <Moon size={13} aria-hidden="true" /> 加深修容 (Burn)
        </button>
      </div>

      <div className="edit-tabs dodge-burn-range-tabs" role="group" aria-label="作用色调范围">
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
          label="画笔半径 ([ / ])"
          min={0.004}
          max={0.28}
          step={0.004}
          suffix="%"
          defaultValue={0.04}
          value={state.radius}
          disabled={!previewReady}
          hint="相对画面边长的中性灰画笔半径比例"
          onChange={(val) => onState({ radius: val })}
        />
        <OpticalSlider
          label="边缘羽化"
          min={0}
          max={1}
          step={0.05}
          defaultValue={0.65}
          value={state.feather}
          disabled={!previewReady}
          onChange={(val) => onState({ feather: val })}
        />
        <OpticalSlider
          label="笔触流量"
          min={0.05}
          max={1}
          step={0.02}
          defaultValue={0.35}
          value={state.flow}
          disabled={!previewReady}
          onChange={(val) => onState({ flow: val })}
        />
        <OpticalSlider
          label="数位板压感灵敏度"
          min={0}
          max={1}
          step={0.05}
          defaultValue={0.85}
          scale={100}
          suffix="%"
          value={state.pressureSensitivity ?? 0.85}
          disabled={!previewReady}
          hint="Wacom/手写笔动态压感控制单步流量与倾角柔化；鼠标绘制自动保持恒定流量"
          onChange={(val) => onState({ pressureSensitivity: val })}
        />
      </div>

      {strokes.length >= 128 && (
        <p className="person-hint" role="status">已达 128 笔上限，撤销或清空后可继续绘制。</p>
      )}

      <div className="local-layer-actions liquify-actions">
        <button
          type="button"
          className="link-btn icon-link"
          onClick={() => onState({ showOverlay: !state.showOverlay })}
        >
          {state.showOverlay ? <Eye size={12} aria-hidden="true" /> : <EyeOff size={12} aria-hidden="true" />}
          {state.showOverlay ? "显示笔触轨迹" : "隐藏笔触轨迹"}
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!strokes.length}
          onClick={onUndo}
          title="撤销最后一笔中性灰加深/减淡"
        >
          <Undo2 size={12} aria-hidden="true" /> 单笔撤销
        </button>
        <button
          type="button"
          className="link-btn local-delete"
          disabled={!strokes.length}
          onClick={onClear}
        >
          <Trash2 size={12} aria-hidden="true" /> 清空全部
        </button>
      </div>
    </div>
  );
}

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
  { id: "push", label: "推拉", title: "向前变形推拉刷（Forward Warp）" },
  { id: "reconstruct", label: "重建", title: "局部衰减回弹复原已液化区域" },
  { id: "freeze_paint", label: "冻结保护", title: "涂抹冻结保护区，防止背景或脸型被误推拉" },
  { id: "freeze_erase", label: "擦除冻结", title: "擦除冻结保护蒙版" },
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
          <Waves size={12} aria-hidden="true" /> 推拉 {liquifyCount} 笔 · <Snowflake size={11} aria-hidden="true" /> 冻结 {freezeCount} 笔
        </span>
        <button
          type="button"
          className={`btn btn-xs ${state.active ? "btn-accent" : "btn-glass"}`}
          disabled={!previewReady}
          aria-pressed={state.active}
          onClick={() => onState({ active: !state.active })}
        >
          {state.active ? "退出液化" : "进入画布液化"}
        </button>
      </div>

      <div className="edit-tabs liquify-mode-tabs" role="group" aria-label="液化笔刷工具">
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
          label="液化半径 ([ / ])"
          min={0.008}
          max={0.28}
          step={0.004}
          suffix="%"
          defaultValue={0.06}
          value={state.radius}
          disabled={!previewReady}
          hint="相对画面边长的液化推拉半径比例"
          onChange={(val) => onState({ radius: val })}
        />
        <OpticalSlider
          label="推拉力度"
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
          {state.showFreezeMask ? "显示冻结区" : "隐藏冻结区"}
        </button>
        <button
          type="button"
          className="link-btn icon-link"
          disabled={!liquifyCount}
          onClick={onUndoLiquify}
          title="撤销最后一笔液化"
        >
          <Undo2 size={12} aria-hidden="true" /> 撤销推拉
        </button>
        {freezeCount > 0 && (
          <button
            type="button"
            className="link-btn icon-link"
            onClick={onUndoFreeze}
            title="撤销最后一笔冻结蒙版"
          >
            <RotateCcw size={12} aria-hidden="true" /> 撤销冻结
          </button>
        )}
        <button
          type="button"
          className="link-btn local-delete"
          disabled={!liquifyCount}
          onClick={onClearLiquify}
        >
          <Trash2 size={12} aria-hidden="true" /> 清空液化
        </button>
        {freezeCount > 0 && (
          <button
            type="button"
            className="link-btn local-delete"
            onClick={onClearFreeze}
          >
            <Sparkles size={12} aria-hidden="true" /> 清空冻结
          </button>
        )}
      </div>
    </div>
  );
}

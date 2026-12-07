import type { CSSProperties } from "react";
import { Eraser, ScanFace, Stamp, WandSparkles } from "lucide-react";
import { maskForTool } from "../services/manualRepair";
import type { RepairEditorState, RepairTool } from "../services/manualRepair";
import type { EditSettings } from "../types/api";

export interface ManualRepairActions {
  state: RepairEditorState;
  onState: (patch: Partial<RepairEditorState>) => void;
  onClear: () => void;
}

interface ManualRepairControlsProps extends ManualRepairActions {
  settings: EditSettings;
  previewReady: boolean;
  faceCount: number;
}

const TOOLS = [
  { value: "heal", label: "修复瑕疵", Icon: WandSparkles },
  { value: "clone", label: "仿制图章", Icon: Stamp },
  { value: "skin", label: "皮肤蒙版", Icon: ScanFace },
  { value: "hairline", label: "发际蒙版", Icon: ScanFace },
] as const;

export function ManualRepairControls({
  state, onState, onClear, settings, previewReady, faceCount,
}: ManualRepairControlsProps) {
  const { brush, tool } = state;
  const mask = maskForTool(tool);
  const count = mask
    ? settings.mask_corrections[mask].length
    : settings.repairs.filter((stroke) => stroke.kind === tool).length;
  const atLimit = (mask ? count : settings.repairs.length) >= 64;
  const selectTool = (next: RepairTool) => onState({
    tool: next, brush: { ...brush, mode: "paint" },
  });
  let instruction: string | null = null;
  if (!previewReady) instruction = "请先生成预览。";
  else if (mask && faceCount === 0) instruction = "检测到人脸后可编辑此蒙版。";
  else if (tool === "hairline" &&
    (!settings.facial_details.flyaway_removal.enabled || !settings.facial_details.flyaway_removal.strength))
    instruction = "请先在「人像」中启用祛碎发。";
  else if (atLimit) instruction = "已达 64 笔。撤销或清空笔刷后可继续。";
  else if (tool === "clone" && !state.cloneSource) instruction = "点击照片取样，按住 Alt 可重新取样。";

  return (
    <div className="manual-repair-controls">
      <div className="edit-tabs repair-tool-tabs" role="group" aria-label="修复工具">
        {TOOLS.map(({ value, label, Icon }) => (
          <button key={value} type="button" aria-pressed={tool === value} onClick={() => selectTool(value)}>
            <Icon size={14} />{label}
          </button>
        ))}
      </div>
      {mask && (
        <div className="edit-tabs" role="group" aria-label="蒙版笔刷模式">
          <button type="button" aria-pressed={brush.mode === "paint"}
            onClick={() => onState({ brush: { ...brush, mode: "paint" } })}>增加</button>
          <button type="button" aria-pressed={brush.mode === "erase"}
            onClick={() => onState({ brush: { ...brush, mode: "erase" } })}>
            <Eraser size={14} />擦除
          </button>
          <button type="button" aria-pressed={state.showMask}
            onClick={() => onState({ showMask: !state.showMask })}>显示蒙版</button>
        </div>
      )}
      {tool === "clone" && state.cloneSource && (
        <button type="button" className="btn btn-secondary" onClick={() => onState({ cloneSource: null })}>
          重新取样
        </button>
      )}
      {([
        ["size", "画笔大小", 0.002, 0.20, 0.002],
        ["feather", "羽化", 0, 1, 0.05],
        ["flow", "强度", 0.05, 1, 0.05],
      ] as const).map(([field, label, min, max, step]) => {
        const pct = Math.max(0, Math.min(100, ((brush[field] - min) / (max - min)) * 100));
        return (
          <label className="edit-range is-active" key={field}>
            <span className="range-label-wrap"><span>{label}</span></span>
            <output className="active-value">{Math.round(brush[field] * 100)}%</output>
            <input type="range" min={min} max={max} step={step} value={brush[field]}
              style={{ "--fill-start": "0%", "--fill-end": `${pct}%` } as CSSProperties}
              onChange={(event) => onState({ brush: { ...brush, [field]: Number(event.target.value) } })} />
          </label>
        );
      })}
      {instruction && <p className="person-hint" role="status">{instruction}</p>}
      <button type="button" className="btn btn-secondary" disabled={!count} onClick={onClear}>清空当前笔刷</button>
    </div>
  );
}

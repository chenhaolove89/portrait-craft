import { Cpu, Eraser, ScanFace, ShieldCheck, Stamp, Undo2, WandSparkles } from "lucide-react";
import { maskForTool } from "../services/manualRepair";
import type { RepairEditorState, RepairTool } from "../services/manualRepair";
import type { EditSettings } from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

export interface ManualRepairActions {
  state: RepairEditorState;
  onState: (patch: Partial<RepairEditorState>) => void;
  onUndo?: () => void;
  onClear: () => void;
}

interface ManualRepairControlsProps extends ManualRepairActions {
  settings: EditSettings;
  previewReady: boolean;
  faceCount: number;
  aiInpaintAvailable?: boolean;
  aiInpaintModelName?: string | null;
  onOpenModelCenter?: () => void;
}

const TOOLS = [
  { value: "protect", label: "护痣保护", Icon: ShieldCheck },
  { value: "heal", label: "修复瑕疵", Icon: WandSparkles },
  { value: "clone", label: "仿制图章", Icon: Stamp },
  { value: "skin", label: "皮肤蒙版", Icon: ScanFace },
  { value: "hairline", label: "发际蒙版", Icon: ScanFace },
] as const;

export function ManualRepairControls({
  state,
  onState,
  onUndo,
  onClear,
  settings,
  previewReady,
  faceCount,
  aiInpaintAvailable = false,
  aiInpaintModelName = null,
  onOpenModelCenter,
}: ManualRepairControlsProps) {
  const { brush, tool } = state;
  const healEngine = state.healEngine ?? "auto";
  const mask = maskForTool(tool);
  const count = mask
    ? (settings.mask_corrections[mask]?.length ?? 0)
    : settings.repairs.filter((stroke) => stroke.kind === tool).length;
  const atLimit = (mask ? count : settings.repairs.length) >= 64;
  const selectTool = (next: RepairTool) => onState({
    tool: tool === next ? null : next,
    brush: { ...brush, mode: "paint" },
    ...(next === "protect" ? { showMask: true } : {}),
  });
  let instruction: string | null = null;
  if (!previewReady) instruction = "请先生成预览。";
  else if (mask && mask !== "protect" && faceCount === 0) instruction = "检测到人脸后可编辑此蒙版。";
  else if (tool === "protect") instruction = "涂抹酒窝、美人痣、贴纸、眼妆或胡茬，绿色保护区彻底免疫 AI 误修。";
  else if (tool === "hairline" &&
    (!settings.facial_details.flyaway_removal.enabled || !settings.facial_details.flyaway_removal.strength))
    instruction = "请先在「祛纹、护妆与细节」中启用祛额前碎发。";
  else if (atLimit) instruction = "已达 64 笔。撤销或清空笔刷后可继续。";
  else if (tool === "clone" && !state.cloneSource) instruction = "点击照片取样，按住 Alt 可重新取样。";

  return (
    <div className="manual-repair-controls">
      <div className="edit-tabs repair-tool-tabs" role="group" aria-label="修复工具">
        {TOOLS.map(({ value, label, Icon }) => (
          <button key={value} type="button" aria-pressed={tool === value} onClick={() => selectTool(value)}>
            <Icon size={14} aria-hidden="true" />{label}
          </button>
        ))}
      </div>
      {(tool === "heal" || tool === null) && (
        <div className="ai-repair-engine-box">
          <div className="ai-repair-engine-head">
            <span className="ai-repair-engine-label">
              <Cpu size={12} aria-hidden="true" /> AI 结构消除 (LaMa)
            </span>
            <span className={`ai-mini-badge ${aiInpaintAvailable ? "ready" : "fallback"}`}>
              {aiInpaintAvailable ? (aiInpaintModelName || "LaMa 就绪") : "未下载 · 回退 CV"}
            </span>
          </div>
          <div className="edit-tabs ai-engine-mode-tabs" role="group" aria-label="修复引擎模式">
            {(
              [
                ["auto", "智能自适应"],
                ["ai", "AI 结构消除"],
                ["cv", "经典纹理"],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                aria-pressed={healEngine === mode}
                onClick={() => onState({ healEngine: mode })}
              >
                {label}
              </button>
            ))}
          </div>
          {!aiInpaintAvailable && onOpenModelCenter && (
            <button
              type="button"
              className="link-btn ai-inline-link"
              onClick={onOpenModelCenter}
            >
              前往 AI 模型中心下载 LaMa / MI-GAN 结构修复模型
            </button>
          )}
        </div>
      )}
      {mask && (
        <div className="edit-tabs" role="group" aria-label="蒙版笔刷模式">
          <button type="button" aria-pressed={brush.mode === "paint"}
            onClick={() => onState({ brush: { ...brush, mode: "paint" } })}>增加</button>
          <button type="button" aria-pressed={brush.mode === "erase"}
            onClick={() => onState({ brush: { ...brush, mode: "erase" } })}>
            <Eraser size={14} aria-hidden="true" />擦除
          </button>
          <button type="button" aria-pressed={state.showMask}
            onClick={() => onState({ showMask: !state.showMask })}>显示蒙版</button>
        </div>
      )}
      {tool === "clone" && state.cloneSource && (
        <button type="button" className="btn btn-glass btn-xs" onClick={() => onState({ cloneSource: null })}>
          重新取样
        </button>
      )}
      {([
        ["size", "画笔大小", 0.002, 0.20, 0.002, 0.02],
        ["feather", "羽化", 0, 1, 0.05, 0.4],
        ["flow", "强度", 0.05, 1, 0.05, 1],
      ] as const).map(([field, label, min, max, step, def]) => (
        <OpticalSlider
          key={field}
          label={label}
          min={min}
          max={max}
          step={step}
          defaultValue={def}
          suffix="%"
          value={brush[field]}
          onChange={(val) => onState({ brush: { ...brush, [field]: val } })}
        />
      ))}
      <OpticalSlider
        label="数位板压感灵敏度"
        min={0}
        max={1}
        step={0.05}
        defaultValue={0.85}
        scale={100}
        suffix="%"
        value={state.pressureSensitivity ?? 0.85}
        hint="Wacom/手写笔动态压感与倾角映射护痣/消除/图章单步流量，鼠标自动回退定值"
        onChange={(val) => onState({ pressureSensitivity: val })}
      />
      {instruction && <p className="person-hint" role="status">{instruction}</p>}
      <div className="repair-footer-actions">
        {onUndo && (
          <button type="button" className="btn btn-glass btn-xs" disabled={!count} onClick={onUndo}>
            <Undo2 size={12} aria-hidden="true" /> 单笔撤销
          </button>
        )}
        <button type="button" className="btn btn-glass btn-xs" disabled={!count} onClick={onClear}>
          清空当前笔刷 ({count})
        </button>
      </div>
    </div>
  );
}

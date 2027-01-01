import { tr } from "../i18n";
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
  onOpenCleanup?: () => void;
}

const TOOLS = [
  { value: "protect", get label() { return tr("manualRepairControls.moleProtection"); }, Icon: ShieldCheck },
  { value: "heal", get label() { return tr("centerViewport.heal"); }, Icon: WandSparkles },
  { value: "clone", get label() { return tr("centerViewport.cloneStamp"); }, Icon: Stamp },
  { value: "skin", get label() { return tr("centerViewport.skinMask"); }, Icon: ScanFace },
  { value: "hairline", get label() { return tr("centerViewport.hairlineMask"); }, Icon: ScanFace },
] as const;

export function ManualRepairControls({
  state,
  onState,
  onUndo,
  onClear,
  settings,
  previewReady,
  faceCount,
  onOpenCleanup,
}: ManualRepairControlsProps) {
  const { brush, tool } = state;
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
  if (!previewReady) instruction = tr("localBrushControls.generateAPreviewFirst");
  else if (mask && mask !== "protect" && faceCount === 0) instruction = tr("manualRepairControls.detectAFaceToEditThis");
  else if (tool === "protect") instruction = tr("manualRepairControls.paintOverDimplesMolesStickersMakeup");
  else if (tool === "hairline" &&
    (!settings.facial_details.flyaway_removal.enabled || !settings.facial_details.flyaway_removal.strength))
    instruction = tr("manualRepairControls.enableForeheadFlyawayRemovalInFacial");
  else if (atLimit) instruction = tr("manualRepairControls.64StrokesReachedUndoOrClear");
  else if (tool === "clone" && !state.cloneSource) instruction = tr("manualRepairControls.clickToSampleAltClickTo");

  return (
    <div className="manual-repair-controls">
      <div className="edit-tabs repair-tool-tabs" role="group" aria-label={tr("centerViewport.repairTools")}>
        {TOOLS.map(({ value, label, Icon }) => (
          <button key={value} type="button" aria-pressed={tool === value} onClick={() => selectTool(value)}>
            <Icon size={14} aria-hidden="true" />{label}
          </button>
        ))}
      </div>
      {(tool === "heal" || tool === null) && onOpenCleanup && (
        <button type="button" className="btn btn-glass btn-xs" onClick={onOpenCleanup}>
          <Cpu size={12} aria-hidden="true" /> {tr("editWorkbench.aiRemoval")}
        </button>
      )}
      {mask && (
        <div className="edit-tabs" role="group" aria-label={tr("manualRepairControls.maskBrushMode")}>
          <button type="button" aria-pressed={brush.mode === "paint"}
            onClick={() => onState({ brush: { ...brush, mode: "paint" } })}>{tr("manualRepairControls.add")}</button>
          <button type="button" aria-pressed={brush.mode === "erase"}
            onClick={() => onState({ brush: { ...brush, mode: "erase" } })}>
            <Eraser size={14} aria-hidden="true" />{tr("manualRepairControls.erase")}
          </button>
          <button type="button" aria-pressed={state.showMask}
            onClick={() => onState({ showMask: !state.showMask })}>{tr("localBrushControls.showMask")}</button>
        </div>
      )}
      {tool === "clone" && state.cloneSource && (
        <button type="button" className="btn btn-glass btn-xs" onClick={() => onState({ cloneSource: null })}>
          {tr("manualRepairControls.resample")}
        </button>
      )}
      {([
        ["size", tr("localBrushControls.brushSize"), 0.002, 0.20, 0.002, 0.02],
        ["feather", tr("localBrushControls.feather"), 0, 1, 0.05, 0.4],
        ["flow", tr("manualRepairControls.strength"), 0.05, 1, 0.05, 1],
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
        label={tr("frequencySeparationControls.penPressureSensitivity")}
        min={0}
        max={1}
        step={0.05}
        defaultValue={0.85}
        scale={100}
        suffix="%"
        value={state.pressureSensitivity ?? 0.85}
        hint={tr("manualRepairControls.pressureAndTiltAdjustProtectionRemoval")}
        onChange={(val) => onState({ pressureSensitivity: val })}
      />
      {instruction && <p className="person-hint" role="status">{instruction}</p>}
      <div className="repair-footer-actions">
        {onUndo && (
          <button type="button" className="btn btn-glass btn-xs" disabled={!count} onClick={onUndo}>
            <Undo2 size={12} aria-hidden="true" /> {tr("manualDodgeBurnControls.undoStroke")}
          </button>
        )}
        <button type="button" className="btn btn-glass btn-xs" disabled={!count} onClick={onClear}>
          {tr("manualRepairControls.clearBrush")}{count})
        </button>
      </div>
    </div>
  );
}

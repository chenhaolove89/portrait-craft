import type { BrushSettings, EditSettings, PortraitMask, RepairStroke, SourcePoint } from "../types/api";

export type RepairTool = RepairStroke["kind"] | PortraitMask;

export interface RepairEditorState {
  tool: RepairTool | null;
  brush: BrushSettings;
  cloneSource: SourcePoint | null;
  showMask: boolean;
  healEngine?: "auto" | "ai" | "cv";
}

export function maskForTool(tool: RepairTool | null): PortraitMask | undefined {
  return tool === "skin" || tool === "hairline" ? tool : undefined;
}

export function hasManualEdits(settings: EditSettings): boolean {
  return !!(
    settings.repairs?.length ||
    settings.mask_corrections?.skin.length ||
    settings.mask_corrections?.hairline.length ||
    settings.liquify_strokes?.length ||
    settings.liquify_freeze_strokes?.length
  );
}

export function withoutManualEdits(settings: EditSettings): EditSettings {
  return {
    ...settings,
    repairs: [],
    mask_corrections: { skin: [], hairline: [] },
    liquify_strokes: [],
    liquify_freeze_strokes: [],
  };
}

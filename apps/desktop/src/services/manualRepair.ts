import type { BrushSettings, EditSettings, PortraitMask, RepairStroke, SourcePoint } from "../types/api";

export type RepairTool = RepairStroke["kind"] | PortraitMask;

export interface RepairEditorState {
  tool: RepairTool | null;
  brush: BrushSettings;
  cloneSource: SourcePoint | null;
  showMask: boolean;
  healEngine?: "auto" | "ai" | "cv";
  pressureSensitivity?: number;
}

export function maskForTool(tool: RepairTool | null): PortraitMask | undefined {
  return tool === "skin" || tool === "hairline" || tool === "protect" ? tool : undefined;
}

export function hasManualEdits(settings: EditSettings): boolean {
  return !!(
    settings.cleanup_id ||
    settings.repairs?.length ||
    settings.mask_corrections?.skin?.length ||
    settings.mask_corrections?.hairline?.length ||
    settings.mask_corrections?.protect?.length ||
    settings.dodge_burn_strokes?.length ||
    settings.frequency_separation?.low_strokes?.length ||
    settings.frequency_separation?.high_strokes?.length ||
    settings.liquify_strokes?.length ||
    settings.liquify_freeze_strokes?.length
  );
}

export function withoutManualEdits(settings: EditSettings): EditSettings {
  return {
    ...settings,
    cleanup_id: undefined,
    repairs: [],
    mask_corrections: { skin: [], hairline: [], protect: [] },
    dodge_burn_strokes: [],
    frequency_separation: settings.frequency_separation
      ? {
          ...settings.frequency_separation,
          low_strokes: [],
          high_strokes: [],
        }
      : {
          method: "median_bilateral",
          split_radius: 0.008,
          radius_px: null,
          low_strokes: [],
          high_strokes: [],
        },
    liquify_strokes: [],
    liquify_freeze_strokes: [],
  };
}

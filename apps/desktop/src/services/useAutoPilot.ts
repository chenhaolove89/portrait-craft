import { tr } from "../i18n";
import { useEffect, useState } from "react";
import type { ActivePresetSlot, AutoPilotResponse, PresetStackState, WorkbenchRecipe } from "../types/api";
import { analyzeAutoPilot } from "./client";

const toneFields = [
  "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temperature", "tint",
] as const;

export interface AutoPilotScope {
  projectId?: string;
  copyId?: string;
  mode?: string;
  isTrialActive?: boolean;
  presetStack?: PresetStackState;
}

interface EditTarget extends AutoPilotScope {
  source: string;
  recipe: WorkbenchRecipe;
}

type Outcome = { result: AutoPilotResponse } | { error: string };
interface Request {
  key: string;
  source: string;
  cleanupId?: string | null;
}

// Include the destination and exactly the settings the reply can replace. A brush
// stroke or a change to an unrelated slider should not discard a pending analysis.
export function autoPilotTargetKey(target: EditTarget): string {
  const { recipe, presetStack } = target;
  const { color, ai_color, cleanup_id } = recipe.adjustments;
  const slot = (s?: ActivePresetSlot | null) => s && [s.presetId, s.enabled, s.strength, s.childSafe];
  return JSON.stringify([
    target.source, target.projectId, target.copyId, target.mode, target.isTrialActive,
    cleanup_id, recipe.preset, slot(presetStack?.portrait), slot(presetStack?.scene),
    recipe.strength_overrides.auto_subject_adaptation,
    toneFields.map((field) => color[field]),
    ai_color && [ai_color.strength, ...toneFields.map((field) => ai_color[field])],
  ]);
}

export function applyAutoPilot(recipe: WorkbenchRecipe, result: AutoPilotResponse): WorkbenchRecipe {
  const color = { ...recipe.adjustments.color };
  for (const field of toneFields) color[field] = result[field];
  return {
    ...recipe,
    strength_overrides: {
      ...recipe.strength_overrides,
      auto_subject_adaptation: result.auto_subject_adaptation,
    },
    adjustments: { ...recipe.adjustments, ai_color: undefined, color },
  };
}

export function useAutoPilot(
  target: EditTarget,
  onResult: (result: AutoPilotResponse) => void,
  onError: (message: string) => void,
  disabled = false,
) {
  const [pending, setPending] = useState<{ request: Request; outcome?: Outcome } | null>(null);
  const request = !disabled && pending && pending.request.key === autoPilotTargetKey(target) ? pending.request : null;

  useEffect(() => {
    if (!request) return;
    const controller = new AbortController();
    const finish = (outcome: Outcome) => {
      if (controller.signal.aborted) return;
      setPending((job) => job?.request === request ? { request, outcome } : job);
    };
    void analyzeAutoPilot(request.source, controller.signal, request.cleanupId).then(
      (result) => finish({ result }),
      (err) => finish({ error: err instanceof Error ? err.message : tr("useAutoPilot.aiFirstPassAnalysisFailedTry") }),
    );
    return () => controller.abort();
  }, [request]);

  // Resolve after React has applied any edits queued in the same event loop turn.
  // Rebase on that render's current recipe, including unrelated local changes.
  useEffect(() => {
    if (!pending) return;
    if (!request) {
      setPending(null);
      return;
    }
    if (!pending.outcome) return;
    setPending(null);
    if ("error" in pending.outcome) {
      onError(pending.outcome.error);
    } else {
      onResult(pending.outcome.result);
    }
  }, [pending, request, onResult, onError]);

  const handleRunAutoPilot = () => {
    if (disabled || pending || !target.source) return;
    setPending({
      request: {
        key: autoPilotTargetKey(target),
        source: target.source,
        cleanupId: target.recipe.adjustments.cleanup_id,
      },
    });
  };
  return { autoPilotBusy: Boolean(pending), handleRunAutoPilot };
}

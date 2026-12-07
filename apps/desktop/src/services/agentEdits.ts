import type { WorkbenchRecipe } from "../types/api";

export interface AgentEditProposal {
  id: string;
  sourcePath: string;
  recipe: WorkbenchRecipe;
  changes: string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Only backend-validated proposal envelopes become actionable edit candidates. */
export function parseAgentEditProposal(payload: unknown): AgentEditProposal | null {
  if (!isRecord(payload) || payload.kind !== "portrait-craft.edit-proposal" ||
    payload.version !== 1 || payload.requires_confirmation !== true ||
    typeof payload.id !== "string" || !/^[0-9a-f]{32}$/.test(payload.id) ||
    typeof payload.input_path !== "string" || !isRecord(payload.recipe) ||
    typeof payload.recipe.preset !== "string" ||
    !isRecord(payload.recipe.strength_overrides) || !isRecord(payload.recipe.adjustments) ||
    !Array.isArray(payload.changes) || payload.changes.length === 0 ||
    !payload.changes.every((change) => typeof change === "string")) return null;
  return {
    id: payload.id,
    sourcePath: payload.input_path,
    recipe: payload.recipe as unknown as WorkbenchRecipe,
    changes: payload.changes,
  };
}

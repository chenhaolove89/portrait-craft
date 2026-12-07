import type { ColorAdjustments, EditSettings, PresetConfig, WorkbenchRecipe } from "../types/api";

const STORAGE_KEY = "portrait-craft.recipes.v1";

export interface SavedRecipe {
  name: string;
  recipe: WorkbenchRecipe;
}

function neutralColor(): ColorAdjustments {
  return {
    exposure: 0, contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0,
    temperature: 0, tint: 0, vibrance: 0, saturation: 0,
    black_point: 0, white_point: 1, gamma: 1, curve: [0, 0.25, 0.5, 0.75, 1], hsl: {},
  };
}

function neutralEdits(): EditSettings {
  return {
    color: neutralColor(), subject: neutralColor(), background: neutralColor(),
    detail: { clarity: 0, sharpening: 0, noise_reduction: 0, grain: 0 },
    facial_details: {
      flyaway_removal: { enabled: false, strength: 0.15 },
      teeth_whitening: { enabled: false, strength: 0.16 },
      catchlight: { enabled: false, strength: 0.12 },
    },
    framing: { rotation: 0, flip_horizontal: false, aspect_ratio: "original" },
  };
}

export function fromPreset(preset: PresetConfig): WorkbenchRecipe {
  const adjustments = preset.adjustments ? structuredClone(preset.adjustments) : neutralEdits();
  if (!preset.adjustments) {
    adjustments.facial_details.flyaway_removal = {
      enabled: true,
      strength: preset.name === "child_safe" ? 0.1 : 0.18,
    };
  }
  return {
    preset: preset.name,
    strength_overrides: { ...preset.strengths },
    adjustments,
    export_format: preset.export_format,
    export_quality: preset.export_quality,
    export_max_edge: preset.export_max_edge ?? null,
    create_psd: preset.create_psd,
    create_proof: preset.create_proof,
    color_match: null,
  };
}

export function loadRecipes(): SavedRecipe[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    if (!Array.isArray(stored)) return [];
    return stored.filter((entry) =>
      typeof entry?.name === "string" && typeof entry.recipe?.preset === "string" &&
      entry.recipe.strength_overrides && entry.recipe.adjustments,
    ).map((entry) => ({
      ...entry,
      recipe: {
        ...entry.recipe,
        adjustments: {
          ...entry.recipe.adjustments,
          facial_details: entry.recipe.adjustments.facial_details ?? neutralEdits().facial_details,
        },
        color_match: entry.recipe.color_match ?? null,
      },
    }));
  } catch {
    return [];
  }
}

export function storeRecipes(recipes: SavedRecipe[]): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(recipes));
}

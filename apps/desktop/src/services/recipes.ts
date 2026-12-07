import type {
  ColorAdjustments,
  EditSettings,
  FaceRetouchOverrides,
  PresetConfig,
  WorkbenchRecipe,
} from "../types/api";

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
    background_blur: 0, clothing: neutralColor(),
    detail: { clarity: 0, sharpening: 0, noise_reduction: 0, grain: 0 },
    framing: { rotation: 0, flip_horizontal: false, aspect_ratio: "original" },
  };
}

export function normalizeRecipe(recipe: WorkbenchRecipe): WorkbenchRecipe {
  return {
    ...recipe,
    strength_overrides: {
      ...recipe.strength_overrides,
      eye_white: recipe.strength_overrides.eye_white ?? 0,
      teeth_whitening: recipe.strength_overrides.teeth_whitening ?? 0,
      lip_color: recipe.strength_overrides.lip_color ?? 0,
      eyebrow_detail: recipe.strength_overrides.eyebrow_detail ?? 0,
      eye_size: recipe.strength_overrides.eye_size ?? 0,
      nose_width: recipe.strength_overrides.nose_width ?? 0,
      mouth_width: recipe.strength_overrides.mouth_width ?? 0,
      jaw_slim: recipe.strength_overrides.jaw_slim ?? 0,
      body_skin_smoothing: recipe.strength_overrides.body_skin_smoothing ?? 0,
      body_skin_evenness: recipe.strength_overrides.body_skin_evenness ?? 0,
      head_scale: recipe.strength_overrides.head_scale ?? 0,
      shoulder_width: recipe.strength_overrides.shoulder_width ?? 0,
      waist_slim: recipe.strength_overrides.waist_slim ?? 0,
      arm_slim: recipe.strength_overrides.arm_slim ?? 0,
      hip_width: recipe.strength_overrides.hip_width ?? 0,
      leg_slim: recipe.strength_overrides.leg_slim ?? 0,
      leg_length: recipe.strength_overrides.leg_length ?? 0,
      allow_face_reshape: recipe.strength_overrides.allow_face_reshape ?? false,
      allow_body_reshape: recipe.strength_overrides.allow_body_reshape ?? false,
    },
    face_edits: recipe.face_edits ?? [],
    adjustments: {
      ...recipe.adjustments,
      background_blur: recipe.adjustments.background_blur ?? 0,
      clothing: { ...neutralColor(), ...recipe.adjustments.clothing },
    },
    export_bit_depth: recipe.export_bit_depth ?? 8,
    tiff_compression: recipe.tiff_compression ?? "none",
    color_match: recipe.color_match ?? null,
  };
}

export function fromPreset(preset: PresetConfig): WorkbenchRecipe {
  return normalizeRecipe({
    preset: preset.name,
    strength_overrides: { ...preset.strengths },
    adjustments: preset.adjustments ? structuredClone(preset.adjustments) : neutralEdits(),
    face_edits: [],
    export_format: preset.export_format,
    export_bit_depth: preset.export_bit_depth ?? 8,
    tiff_compression: preset.tiff_compression ?? "none",
    export_quality: preset.export_quality,
    export_max_edge: preset.export_max_edge ?? null,
    create_psd: preset.create_psd,
    create_proof: preset.create_proof,
    color_match: null,
  });
}

export function setFaceStrength(
  recipe: WorkbenchRecipe,
  faceIndex: number,
  field: keyof FaceRetouchOverrides,
  value: number,
): WorkbenchRecipe {
  const current = recipe.face_edits.find((edit) => edit.face_index === faceIndex)?.overrides ?? {};
  const faceEdits = recipe.face_edits.filter((edit) => edit.face_index !== faceIndex);
  faceEdits.push({ face_index: faceIndex, overrides: { ...current, [field]: value } });
  faceEdits.sort((left, right) => left.face_index - right.face_index);
  return { ...recipe, face_edits: faceEdits };
}

export function clearFaceStrengths(recipe: WorkbenchRecipe, faceIndex: number): WorkbenchRecipe {
  return {
    ...recipe,
    face_edits: recipe.face_edits.filter((edit) => edit.face_index !== faceIndex),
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
      recipe: normalizeRecipe(entry.recipe as WorkbenchRecipe),
    }));
  } catch {
    return [];
  }
}

export function storeRecipes(recipes: SavedRecipe[]): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(recipes));
}

import { tr } from "../i18n";
import type {
  ComputeMode,
  DeliveryItem,
  FolderInspection,
  PresetConfig,
  WorkbenchRecipe,
} from "../types/api";
import { getCulling } from "./culling";
import type { CullingState } from "./culling";
import type { ImageEditHistory } from "./workspace";
import { isPhotoEdited, recipeForNewPhoto } from "./workflowPipeline";

export const MAX_DELIVERY_ITEMS = 500;
export type DeliveryRule = "selected" | "keep" | "edited" | "fourPlus" | "five" | "all";
export type ImportScope = "folder" | "paths";

export interface DeliveryPlan {
  items: DeliveryItem[];
  savedRecipes: number;
  defaultRecipes: number;
}

export function buildBatchItemsFromImages(
  images: FolderInspection["images"],
  culling: CullingState,
  recipe: WorkbenchRecipe,
): DeliveryItem[] {
  const sharedRecipe = structuredClone(recipeForNewPhoto(recipe));
  if (sharedRecipe.watermark) {
    sharedRecipe.watermark = sanitizeWatermark(sharedRecipe.watermark);
  }
  if (sharedRecipe.filename_template) {
    sharedRecipe.filename_template = sanitizeFilenameTemplate(sharedRecipe.filename_template);
  }
  return images.map((image) => {
    const entry = getCulling(culling, image.path);
    return {
      input_path: image.path,
      recipe: structuredClone(sharedRecipe),
      rating: entry.rating,
      flag: entry.flag,
    };
  });
}

export function selectDeliveryImages<T extends { path: string }>(
  images: readonly T[],
  culling: CullingState,
  rule: DeliveryRule,
  selectedPaths?: ReadonlySet<string>,
  histories?: Record<string, ImageEditHistory>,
): T[] {
  return images.filter(({ path }) => {
    if (rule === "selected") return selectedPaths?.has(path) === true;
    const entry = getCulling(culling, path);
    if (entry.flag === "reject") return false;
    if (rule === "keep") return entry.flag === "keep";
    if (rule === "edited") {
      return Boolean(histories && isPhotoEdited(histories, path));
    }
    if (rule === "fourPlus") return entry.rating >= 4;
    if (rule === "five") return entry.rating === 5;
    return true;
  });
}

export function buildDeliveryPlan(
  images: FolderInspection["images"],
  culling: CullingState,
  histories: Record<string, ImageEditHistory>,
  fallback: WorkbenchRecipe,
  rule: DeliveryRule,
  selectedPaths?: ReadonlySet<string>,
): DeliveryPlan {
  const selected = selectDeliveryImages(images, culling, rule, selectedPaths, histories);
  const sharedRecipe = recipeForNewPhoto(fallback);
  let savedRecipes = 0;
  const items = selected.map((image) => {
    const entry = getCulling(culling, image.path);
    const history = histories[image.path];
    const saved = history?.entries[history.index]?.recipe;
    if (saved) savedRecipes += 1;
    const recipe = structuredClone(saved ?? sharedRecipe);
    recipe.export_format = fallback.export_format;
    recipe.export_bit_depth = fallback.export_bit_depth;
    recipe.export_color_space = fallback.export_color_space;
    recipe.preserve_exif = fallback.preserve_exif;
    recipe.tiff_compression = fallback.tiff_compression;
    recipe.export_quality = fallback.export_quality;
    recipe.export_max_edge = fallback.export_max_edge;
    recipe.create_psd = fallback.create_psd;
    recipe.create_proof = fallback.create_proof;
    if (fallback.watermark) {
      recipe.watermark = sanitizeWatermark(fallback.watermark);
    }
    if (fallback.filename_template) {
      recipe.filename_template = sanitizeFilenameTemplate(fallback.filename_template);
    }
    if (fallback.art_frame) {
      recipe.art_frame = structuredClone(fallback.art_frame);
    }
    if (fallback.webp_lossless !== undefined) {
      recipe.webp_lossless = fallback.webp_lossless;
    }
    if (fallback.export_before_after !== undefined) {
      recipe.export_before_after = fallback.export_before_after;
    }
    if (fallback.before_after_layout) {
      recipe.before_after_layout = fallback.before_after_layout;
    }
    return { input_path: image.path, recipe, rating: entry.rating, flag: entry.flag };
  });
  return { items, savedRecipes, defaultRecipes: items.length - savedRecipes };
}

export function sanitizeWatermark(
  wm: NonNullable<WorkbenchRecipe["watermark"]>,
): NonNullable<WorkbenchRecipe["watermark"]> {
  const cloned = structuredClone(wm);
  if (typeof cloned.logo_path === "string") {
    const cleaned = cloned.logo_path.trim().replace(/^"(.*)"$/, "$1").trim();
    cloned.logo_path = cleaned || null;
  }
  return cloned;
}

export function sanitizeFilenameTemplate(
  tpl: NonNullable<WorkbenchRecipe["filename_template"]>,
): NonNullable<WorkbenchRecipe["filename_template"]> {
  return {
    ...structuredClone(tpl),
    pattern: (typeof tpl.pattern === "string" ? tpl.pattern.trim() : "") || "{orig}",
    seq_start: Math.max(0, Math.min(999999, Math.floor(Number(tpl.seq_start) || 0))),
  };
}

function fileStem(path: string): string {
  const basename = path.split(/[\\/]/).pop() ?? path;
  const dotIndex = basename.lastIndexOf(".");
  return dotIndex > 0 ? basename.slice(0, dotIndex) : basename;
}

/** Detects colliding output filename stems across an entire multi-chunk delivery list. */
export function findDuplicateOutputStem(items: readonly { input_path: string }[]): string | null {
  const seen = new Set<string>();
  for (const item of items) {
    const stem = fileStem(item.input_path);
    const normalized = stem.toLowerCase();
    if (seen.has(normalized)) {
      return stem;
    }
    seen.add(normalized);
  }
  return null;
}

/** Splits delivery exports into backend-accepted chunks without exceeding request limits. */
export function chunkDeliveryItems<T>(
  items: readonly T[],
  maxItems: number = MAX_DELIVERY_ITEMS,
): T[][] {
  if (maxItems <= 0) {
    throw new Error(tr("delivery.chunkSizeMustBePositive"));
  }
  const chunks: T[][] = [];
  for (let i = 0; i < items.length; i += maxItems) {
    chunks.push(items.slice(i, i + maxItems));
  }
  return chunks;
}

export interface ChunkedDeliverySessionContext {
  sessionSourcePaths?: string[];
  sessionWhiteningStrength?: number;
}

/** Resolves full-session reference paths & average whitening across multi-chunk (>500) deliveries. */
export function resolveChunkedDeliverySessionContext(params: {
  items: readonly DeliveryItem[];
  batchCount: number;
  sessionToneConsistency: boolean;
  sessionExposureWbSync: boolean;
  presets: readonly PresetConfig[];
}): ChunkedDeliverySessionContext {
  const { items, batchCount, sessionToneConsistency, sessionExposureWbSync, presets } = params;
  if (!(sessionToneConsistency || sessionExposureWbSync) || batchCount <= 1) {
    return {};
  }
  const sessionSourcePaths = Array.from(new Set(items.map((item) => item.input_path))).slice(0, 20000);
  if (sessionSourcePaths.length < 2) {
    return {};
  }
  const sessionWhiteningStrength = sessionToneConsistency
    ? items.reduce((sum, item) => {
      const presetMeta = presets.find((p) => p.name === item.recipe.preset);
      const rawWhiten = item.recipe.strength_overrides.skin_whitening ?? presetMeta?.strengths.skin_whitening ?? 0;
      return sum + (presetMeta?.child_safe ? Math.min(0.25, rawWhiten) : rawWhiten);
    }, 0) / Math.max(1, items.length)
    : undefined;
  return {
    sessionSourcePaths,
    ...(sessionWhiteningStrength !== undefined ? { sessionWhiteningStrength } : {}),
  };
}

/** Builds a batch retouch submission that preserves explicit file-list scope beyond delivery limits. */
export function buildBatchPayload(params: {
  importScope: ImportScope;
  inputDir: string;
  images: readonly { path: string }[];
  outputDir: string;
  recipe: WorkbenchRecipe;
  computeMode: ComputeMode;
  recursive: boolean;
  sessionToneConsistency?: boolean;
  sessionToneStrength?: number;
  sessionExposureWbSync?: boolean;
  sessionExposureWbStrength?: number;
}): WorkbenchRecipe & {
  input_dir: string;
  input_paths?: string[];
  output_dir: string;
  compute_mode: ComputeMode;
  recursive: boolean;
  session_tone_consistency?: boolean;
  session_tone_strength?: number;
  session_exposure_wb_sync?: boolean;
  session_exposure_wb_strength?: number;
} {
  const {
    importScope, inputDir, images, outputDir, recipe, computeMode, recursive,
    sessionToneConsistency, sessionToneStrength,
    sessionExposureWbSync, sessionExposureWbStrength,
  } = params;
  const sanitizedRecipe = recipeForNewPhoto(recipe);
  if (sanitizedRecipe.watermark) {
    sanitizedRecipe.watermark = sanitizeWatermark(sanitizedRecipe.watermark);
  }
  if (sanitizedRecipe.filename_template) {
    sanitizedRecipe.filename_template = sanitizeFilenameTemplate(sanitizedRecipe.filename_template);
  }
  const extra = {
    ...(sessionToneConsistency !== undefined ? {
      session_tone_consistency: sessionToneConsistency,
      ...(sessionToneStrength !== undefined ? { session_tone_strength: sessionToneStrength } : {}),
    } : {}),
    ...(sessionExposureWbSync !== undefined ? {
      session_exposure_wb_sync: sessionExposureWbSync,
      ...(sessionExposureWbStrength !== undefined ? { session_exposure_wb_strength: sessionExposureWbStrength } : {}),
    } : {}),
  };
  if (importScope === "paths") {
    return {
      ...sanitizedRecipe,
      input_dir: inputDir,
      input_paths: images.map((image) => image.path),
      output_dir: outputDir,
      compute_mode: computeMode,
      recursive: false,
      ...extra,
    };
  }
  return {
    ...sanitizedRecipe,
    input_dir: inputDir,
    output_dir: outputDir,
    compute_mode: computeMode,
    recursive,
    ...extra,
  };
}

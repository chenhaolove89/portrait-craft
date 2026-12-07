import type { DeliveryItem, FolderInspection, WorkbenchRecipe } from "../types/api";
import { getCulling } from "./culling";
import type { CullingState } from "./culling";
import type { ImageEditHistory } from "./workspace";
import { withoutManualEdits } from "./manualRepair";

export type DeliveryRule = "selected" | "keep" | "fourPlus" | "five" | "all";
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
  const sharedRecipe: WorkbenchRecipe = structuredClone({
    ...recipe,
    adjustments: withoutManualEdits(recipe.adjustments),
  });
  return images.map((image) => {
    const entry = getCulling(culling, image.path);
    return {
      input_path: image.path,
      recipe: sharedRecipe,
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
): T[] {
  return images.filter(({ path }) => {
    if (rule === "selected") return selectedPaths?.has(path) === true;
    const entry = getCulling(culling, path);
    if (entry.flag === "reject") return false;
    if (rule === "keep") return entry.flag === "keep";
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
  const selected = selectDeliveryImages(images, culling, rule, selectedPaths);
  let savedRecipes = 0;
  const items = selected.map((image) => {
    const entry = getCulling(culling, image.path);
    const history = histories[image.path];
    const saved = history?.entries[history.index]?.recipe;
    if (saved) savedRecipes += 1;
    const recipe = structuredClone(saved ?? fallback);
    if (!saved) {
      // Never leak a mask from another composition into an unedited photo.
      recipe.adjustments = withoutManualEdits({ ...recipe.adjustments, local_adjustments: [] });
    }
    return { input_path: image.path, recipe, rating: entry.rating, flag: entry.flag };
  });
  return { items, savedRecipes, defaultRecipes: items.length - savedRecipes };
}

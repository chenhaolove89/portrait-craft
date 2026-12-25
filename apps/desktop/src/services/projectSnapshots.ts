import type { FolderInspection, WorkbenchRecipe } from "../types/api";
import type {
  ProjectImageInput,
  ProjectImageSnapshot,
  ProjectSummary,
  ProjectVersionSnapshot,
} from "../types/project";
import type { CullingState } from "./culling";
import type { ImportScope } from "./delivery";
import { normalizeRecipe } from "./recipes";
import { createHistory } from "./useEditHistory";
import { isPhotoEdited, recipeForNewPhoto } from "./workflowPipeline";
import type { ImageEditHistory } from "./workspace";

const RAW_EXTENSIONS = new Set([".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2"]);

export function projectPathKey(path: string): string {
  const normalized = path.trim().replaceAll("\\", "/").replace(/\/+$/, "");
  return /^(?:[a-z]:\/|\/\/)/i.test(normalized) ? normalized.toLocaleLowerCase() : normalized;
}

export function projectForFolder(projects: ProjectSummary[], inputDir: string): ProjectSummary | null {
  const key = projectPathKey(inputDir);
  if (!key) return null;
  return projects.find((project) => projectPathKey(project.input_dir) === key) ?? null;
}

export function collectProjectImages(params: {
  images: Array<{ path: string }>;
  previewPath: string;
  histories: Record<string, ImageEditHistory>;
  fallbackRecipe: WorkbenchRecipe;
  culling: CullingState;
}): ProjectImageInput[] {
  const { images, previewPath, histories, fallbackRecipe, culling } = params;
  const paths = new Map<string, string>();
  for (const path of [...images.map((image) => image.path), ...(previewPath ? [previewPath] : [])]) {
    if (!paths.has(projectPathKey(path))) paths.set(projectPathKey(path), path);
  }
  const sharedRecipe = recipeForNewPhoto(fallbackRecipe);
  return [...paths.values()].map((path) => {
    const history = histories[path];
    const selection = culling[path];
    return {
      source_path: path,
      recipe: structuredClone(history?.entries[history.index]?.recipe ?? sharedRecipe),
      edited: isPhotoEdited(histories, path),
      rating: selection?.rating ?? 0,
      flag: selection?.flag ?? "none",
      color_label: selection?.color_label ?? "none",
      comment: selection?.comment ?? "",
    };
  });
}

export function mergeProjectHistories(
  current: Record<string, ImageEditHistory>,
  snapshot: ProjectVersionSnapshot,
): Record<string, ImageEditHistory> {
  const restored = { ...current };
  for (const image of snapshot.images) {
    restored[image.source_path] = {
      ...createHistory(normalizeRecipe(image.recipe), snapshot.created_at),
      initial_edited: image.edited === true,
    };
  }
  return restored;
}

export function mergeProjectCulling(
  current: CullingState,
  snapshot: ProjectVersionSnapshot,
): CullingState {
  const restored = { ...current };
  for (const image of snapshot.images) {
    delete restored[image.source_path];
    const colorLabel = image.color_label && image.color_label !== "none" ? image.color_label : "none";
    if (image.rating || image.flag !== "none" || colorLabel !== "none" || image.comment) {
      restored[image.source_path] = {
        rating: image.rating as 0 | 1 | 2 | 3 | 4 | 5,
        flag: image.flag,
        ...(colorLabel !== "none" ? { color_label: colorLabel } : {}),
        ...(image.comment ? { comment: image.comment } : {}),
        updated_at: snapshot.created_at,
      };
    }
  }
  return restored;
}

export function inspectionFromSnapshot(
  snapshot: ProjectVersionSnapshot,
  inspected?: FolderInspection | null,
): FolderInspection {
  const actual = new Map(inspected?.images.map((image) => [projectPathKey(image.path), image]) ?? []);
  const images = snapshot.images.map((image: ProjectImageSnapshot) => {
    const found = actual.get(projectPathKey(image.source_path));
    return {
      path: image.source_path,
      filename: image.filename,
      is_raw: found?.is_raw ?? RAW_EXTENSIONS.has(
        image.filename.slice(image.filename.lastIndexOf(".")).toLocaleLowerCase(),
      ),
    };
  });
  return {
    folder: snapshot.input_dir,
    exists: true,
    total_files: images.length,
    supported_images: images.length,
    raw_count: images.filter((image) => image.is_raw).length,
    raster_count: images.filter((image) => !image.is_raw).length,
    images,
    warnings: [],
  };
}

export function snapshotRestoreScope(snapshot: ProjectVersionSnapshot): {
  importScope: ImportScope;
  importedPaths: string[];
} {
  const seen = new Map<string, string>();
  for (const image of snapshot.images) {
    const cleaned = image.source_path.trim();
    if (!cleaned) continue;
    const key = projectPathKey(cleaned);
    if (!seen.has(key)) seen.set(key, cleaned);
  }
  const importedPaths = [...seen.values()];
  return importedPaths.length > 0
    ? { importScope: "paths", importedPaths }
    : { importScope: "folder", importedPaths: [] };
}

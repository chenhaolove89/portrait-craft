import { historyMessage } from "../i18n/history";
import { tr } from "../i18n";
import type { WorkbenchRecipe } from "../types/api";
import type {
  PendingSharedImage,
  SharedImage,
  SharedImageUpdate,
  SourceFingerprint,
} from "../types/collaboration";
import { getCulling, updateCulling, type CullingState, type ImageCulling } from "./culling";
import { normalizeRecipe } from "./recipes";
import { appendHistory, createHistory } from "./useEditHistory";
import type { ImageEditHistory } from "./workspace";

export interface LocalImageContent {
  recipe: WorkbenchRecipe;
  rating: number;
  flag: ImageCulling["flag"];
  comment: string;
}

export interface SharedImageState {
  server?: SharedImage;
  base?: SharedImage;
  localPath?: string;
  pending?: PendingSharedImage;
}

export interface SharedImagePlan {
  state: SharedImageState;
  apply: boolean;
}

function sharedRecipe(recipe: WorkbenchRecipe): WorkbenchRecipe {
  return normalizeRecipe({ ...recipe, color_match: null });
}

export function normalizeSharedImage(image: SharedImage): SharedImage {
  return { ...image, original_available: image.original_available ?? false, recipe: sharedRecipe(image.recipe) };
}

export function localImageContent(
  recipe: WorkbenchRecipe,
  culling: CullingState,
  path: string,
): LocalImageContent {
  const selection = getCulling(culling, path);
  return {
    recipe: sharedRecipe(recipe),
    rating: selection.rating,
    flag: selection.flag,
    comment: selection.comment ?? "",
  };
}

export function sharedImageContent(image: SharedImage): LocalImageContent {
  return {
    recipe: sharedRecipe(image.recipe),
    rating: image.rating ?? 0,
    flag: image.flag ?? "none",
    comment: image.comment ?? "",
  };
}

export function sameImageContent(left: LocalImageContent, right: LocalImageContent): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
}

/** Match original bytes, not just filenames. Ambiguous duplicate bytes remain unmatched. */
export function matchSharedSources(
  images: readonly SharedImage[],
  sources: readonly SourceFingerprint[],
): Record<string, string> {
  const result: Record<string, string> = {};
  for (const image of [...images].sort((left, right) => left.image_id.localeCompare(right.image_id))) {
    const candidates = sources.filter((source) =>
      source.source_sha256 === image.source_sha256 &&
      source.source_size_bytes === image.source_size_bytes);
    const named = candidates.filter((source) =>
      source.filename.toLocaleLowerCase() === image.filename.toLocaleLowerCase());
    const match = candidates.length === 1 ? candidates[0] : named.length === 1 ? named[0] : undefined;
    if (match && !Object.values(result).includes(match.source_path)) {
      result[image.image_id] = match.source_path;
    }
  }
  return result;
}

/**
 * Only a clean local base can advance automatically. Local work is never silently
 * discarded; accepting a conflict later adds an undoable remote history step.
 */
export function planSharedImage(
  current: SharedImageState,
  value: SharedImage,
  localPath: string | undefined,
  local: LocalImageContent | undefined,
): SharedImagePlan {
  const image = normalizeSharedImage(value);
  if (current.server && current.server.revision > image.revision) {
    return { state: { ...current, localPath: localPath ?? current.localPath }, apply: false };
  }
  const next: SharedImageState = {
    server: image,
    base: current.base,
    localPath: localPath ?? current.localPath,
  };
  if (!next.localPath) {
    next.pending = { image, reason: "missing_original" };
    return { state: next, apply: false };
  }
  const remote = sharedImageContent(image);
  if (local && sameImageContent(local, remote)) {
    next.base = image;
    return { state: next, apply: false };
  }
  if (local && current.base && current.base.revision >= image.revision && current.pending?.reason !== "missing_original") {
    return { state: next, apply: false };
  }
  if (local && current.base && sameImageContent(local, sharedImageContent(current.base))) {
    next.base = image;
    return { state: next, apply: true };
  }
  if (!local) {
    next.base = image;
    return { state: next, apply: true };
  }
  next.pending = { image, reason: "local_changes" };
  return { state: next, apply: false };
}

export function appendRemoteHistory(
  histories: Record<string, ImageEditHistory>,
  path: string,
  value: SharedImage,
): Record<string, ImageEditHistory> {
  const image = normalizeSharedImage(value);
  const current = histories[path];
  if (!current) return { ...histories, [path]: createHistory(image.recipe, image.updated_at) };
  const recipe = current.entries[current.index]?.recipe;
  if (recipe && JSON.stringify(sharedRecipe(recipe)) === JSON.stringify(image.recipe)) return histories;
  return {
    ...histories,
    [path]: appendHistory(
      current, { ...image.recipe, color_match: recipe?.color_match ?? null },
      historyMessage("collaborationSync.collaborativeEdit", { display_name: image.updated_by.display_name }), image.updated_at, false,
    ),
  };
}

export function applyRemoteCulling(
  culling: CullingState,
  path: string,
  image: SharedImage,
): CullingState {
  return updateCulling(culling, path, {
    rating: image.rating as ImageCulling["rating"], flag: image.flag, comment: image.comment,
  }, image.updated_at);
}

export function createSharedImageId(): string {
  return globalThis.crypto.randomUUID().replaceAll("-", "");
}

export function createSharedImageUpdate(options: {
  imageId?: string;
  base?: SharedImage;
  fingerprint: SourceFingerprint;
  local: LocalImageContent;
  forceRevision?: number;
  originalUploadId?: string;
}): SharedImageUpdate & { imageId: string } {
  const { base, fingerprint, local } = options;
  if (base && (base.source_sha256 !== fingerprint.source_sha256 ||
    base.source_size_bytes !== fingerprint.source_size_bytes)) {
    throw new Error(tr("collaborationSync.originalBytesChangedImportAsA"));
  }
  return {
    imageId: options.imageId ?? createSharedImageId(),
    base_revision: options.forceRevision ?? base?.revision ?? 0,
    filename: fingerprint.filename,
    source_sha256: fingerprint.source_sha256,
    source_size_bytes: fingerprint.source_size_bytes,
    original_upload_id: options.originalUploadId,
    recipe: sharedRecipe(local.recipe),
    rating: local.rating,
    flag: local.flag,
    comment: local.comment,
  };
}

import { historyMessage, readHistoryLabel } from "../i18n/history";
import { tr } from "../i18n";
/** Pure adapters bridging backend isolated `ProjectWorkspaceState` and desktop `App` state. */

import type { CullRating, CullingState, ImageCulling } from "./culling";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { enforceChildSafeOnRecipe } from "./presetStack";
import { projectPathKey } from "./projectSnapshots";
import { fromPreset, normalizeRecipe } from "./recipes";
import { parseRecipeSyncBatch, type RecipeSyncBatch } from "./recipeSync";
import { isHistoryEdited } from "./workflowPipeline";
import type { ImageEditHistory, PersistedWorkspace } from "./workspace";
import type { ComputeMode, FolderInspection, WorkbenchRecipe } from "../types/api";
import type {
  ProjectSummary,
  ProjectWorkspacePhoto,
  ProjectWorkspaceState,
  ProjectWorkspaceUpdateRequest,
} from "../types/project";

/** Sync backend-confirmed workspace directory metadata back onto the active project summary without churn. */
export function syncProjectMetadataFromSavedWorkspace(
  project: ProjectSummary,
  saved: Pick<ProjectWorkspaceState, "input_dir" | "source_dirs" | "output_dir">,
): ProjectSummary {
  const nextInputDir = typeof saved.input_dir === "string" ? saved.input_dir : project.input_dir;
  const nextOutputDir = typeof saved.output_dir === "string" ? saved.output_dir : project.output_dir;
  const nextSourceDirs = Array.isArray(saved.source_dirs)
    ? saved.source_dirs.filter((dir): dir is string => typeof dir === "string" && dir.trim().length > 0)
    : (project.source_dirs ?? []);
  const prevSourceDirs = project.source_dirs ?? [];
  const sourceDirsSame =
    prevSourceDirs.length === nextSourceDirs.length &&
    prevSourceDirs.every((dir, idx) => dir === nextSourceDirs[idx]);
  if (
    nextInputDir === project.input_dir &&
    nextOutputDir === project.output_dir &&
    sourceDirsSame
  ) {
    return project;
  }
  return {
    ...project,
    input_dir: nextInputDir,
    output_dir: nextOutputDir,
    source_dirs: nextSourceDirs,
  };
}

function defaultFallbackRecipe(presetName?: string | null): WorkbenchRecipe {
  const found =
    (presetName && FALLBACK_PRESETS.find((p) => p.name === presetName)) ||
    FALLBACK_PRESETS.find((p) => p.name === "natural_family") ||
    FALLBACK_PRESETS[0];
  return fromPreset(found);
}

function coercePhotoRecipe(raw: unknown, fallback: WorkbenchRecipe): WorkbenchRecipe {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return fallback;
  const rec = raw as Record<string, unknown>;
  if (!rec.preset && !rec.adjustments && !rec.strength_overrides) return fallback;
  return normalizeRecipe({
    ...fallback,
    ...rec,
    preset: typeof rec.preset === "string" && rec.preset.trim() ? rec.preset : fallback.preset,
    strength_overrides: {
      ...fallback.strength_overrides,
      ...((rec.strength_overrides as Record<string, number | boolean> | undefined) ?? {}),
    },
    adjustments: {
      ...fallback.adjustments,
      ...((rec.adjustments as Record<string, unknown> | undefined) ?? {}),
    },
  } as WorkbenchRecipe);
}

function coerceCullingEntry(raw: unknown, fallbackUpdatedAt: string): ImageCulling | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const rec = raw as Record<string, unknown>;
  const rating = (
    typeof rec.rating === "number" && Number.isFinite(rec.rating)
      ? Math.max(0, Math.min(5, Math.round(rec.rating)))
      : 0
  ) as CullRating;
  const flag =
    rec.flag === "keep" || rec.flag === "reject" || rec.flag === "none" ? rec.flag : "none";
  const colorLabel =
    rec.color_label === "red" ||
    rec.color_label === "yellow" ||
    rec.color_label === "green" ||
    rec.color_label === "blue" ||
    rec.color_label === "purple" ||
    rec.color_label === "none"
      ? rec.color_label
      : "none";
  const comment = typeof rec.comment === "string" ? rec.comment : "";
  if (rating === 0 && flag === "none" && colorLabel === "none" && !comment) return null;
  return {
    rating,
    flag,
    color_label: colorLabel,
    comment,
    updated_at: typeof rec.updated_at === "string" ? rec.updated_at : fallbackUpdatedAt,
  };
}

/** Hydrate `PersistedWorkspace` + isolated `CullingState` when entering a desktop project. */
export function projectWorkspaceToAppInitialState(
  project: ProjectSummary,
  ws: ProjectWorkspaceState,
): {
  workspace: PersistedWorkspace;
  culling: CullingState;
  offlinePaths: string[];
} {
  const fallback = defaultFallbackRecipe(project.default_presets?.legacy_preset);
  const histories: Record<string, ImageEditHistory> = {};
  const culling: CullingState = {};
  const photoEntries = Object.values(ws.photos ?? {});
  const photoPaths: string[] = [];

  const ensureChildSafeIfStacked = (
    recipe: WorkbenchRecipe,
    stack?: { portrait?: { childSafe?: boolean } | null } | null,
  ): WorkbenchRecipe => {
    const childSafe = Boolean(stack?.portrait?.childSafe) || recipe.preset === "child_safe";
    if (!childSafe) return recipe;
    const withPreset =
      stack?.portrait?.childSafe && recipe.preset !== "child_safe"
        ? { ...recipe, preset: "child_safe" }
        : recipe;
    return enforceChildSafeOnRecipe(withPreset, true);
  };

  for (const photo of photoEntries) {
    if (!photo?.source_path) continue;
    photoPaths.push(photo.source_path);

    const coercedRecipe = ensureChildSafeIfStacked(
      coercePhotoRecipe(photo.recipe, fallback),
      photo.preset_stack,
    );
    const rawHistory = photo.history && typeof photo.history === "object"
      ? (photo.history as { entries?: unknown; index?: unknown; initial_edited?: unknown; updated_at?: unknown })
      : null;
    const sanitizedEntries = Array.isArray(rawHistory?.entries)
      ? rawHistory.entries.flatMap((rawEntry, idx): ImageEditHistory["entries"] => {
          if (!rawEntry || typeof rawEntry !== "object" || Array.isArray(rawEntry)) return [];
          const rec = rawEntry as Record<string, unknown>;
          const id = typeof rec.id === "string" && rec.id.trim()
            ? rec.id
            : `proj_${photo.filename || "hist"}_${idx}`;
          const label = typeof rec.label === "string" && rec.label.trim() ? rec.label : tr("projectWorkspaceAdapter.history");
          const createdAt = typeof rec.created_at === "string" && rec.created_at
            ? rec.created_at
            : (photo.updated_at || ws.updated_at);
          const presetStack =
            rec.preset_stack && typeof rec.preset_stack === "object" && !Array.isArray(rec.preset_stack)
              ? (rec.preset_stack as ImageEditHistory["entries"][number]["preset_stack"])
              : undefined;
          const entryRecipe = ensureChildSafeIfStacked(
            coercePhotoRecipe(
              rec.recipe && typeof rec.recipe === "object" && !Array.isArray(rec.recipe)
                ? (rec.recipe as Record<string, unknown>)
                : undefined,
              fallback,
            ),
            presetStack,
          );
          const virtualCopyId = typeof rec.virtual_copy_id === "string" && rec.virtual_copy_id.trim()
            ? rec.virtual_copy_id.slice(0, 64)
            : undefined;
          return [{
            id,
            ...readHistoryLabel(rec, label),
            created_at: createdAt,
            recipe: entryRecipe,
            ...(presetStack ? { preset_stack: presetStack } : {}),
            ...(virtualCopyId ? { virtual_copy_id: virtualCopyId } : {}),
          }];
        })
      : [];
    if (sanitizedEntries.length > 0) {
      const rawIdx = typeof rawHistory?.index === "number" && Number.isFinite(rawHistory.index)
        ? Math.trunc(rawHistory.index)
        : sanitizedEntries.length - 1;
      const clampedIndex = Math.max(0, Math.min(rawIdx, sanitizedEntries.length - 1));
      const historyUpdatedAt =
        typeof rawHistory?.updated_at === "string" && rawHistory.updated_at
          ? rawHistory.updated_at
          : (sanitizedEntries[sanitizedEntries.length - 1]?.created_at || photo.updated_at || ws.updated_at);
      const mobileSyncedMs = Date.parse(photo.mobile_synced_at ?? "");
      const historyUpdatedMs = Date.parse(historyUpdatedAt ?? "");
      const currentEntry = sanitizedEntries[clampedIndex];
      const mobileHasNewerDiff =
        Number.isFinite(mobileSyncedMs) &&
        (!Number.isFinite(historyUpdatedMs) || mobileSyncedMs > historyUpdatedMs) &&
        (JSON.stringify(coercedRecipe) !== JSON.stringify(currentEntry?.recipe) ||
          JSON.stringify(photo.preset_stack ?? null) !== JSON.stringify(currentEntry?.preset_stack ?? null));
      if (mobileHasNewerDiff && photo.mobile_synced_at) {
        const syncedEntry = {
          id: `mobile_sync_${photo.filename || "photo"}_${sanitizedEntries.length}`,
          ...historyMessage("projectWorkspaceAdapter.mobileSyncUpdate"),
          created_at: photo.mobile_synced_at,
          recipe: coercedRecipe,
          virtual_copy_id: currentEntry?.virtual_copy_id ?? "master",
          ...(photo.preset_stack ? { preset_stack: photo.preset_stack } : {}),
        };
        const mergedEntries = [...sanitizedEntries, syncedEntry];
        histories[photo.source_path] = {
          ...(rawHistory?.initial_edited === true ? { initial_edited: true } : {}),
          entries: mergedEntries,
          index: mergedEntries.length - 1,
          updated_at: photo.mobile_synced_at,
        };
      } else {
        histories[photo.source_path] = {
          ...(rawHistory?.initial_edited === true ? { initial_edited: true } : {}),
          entries: sanitizedEntries,
          index: clampedIndex,
          updated_at: historyUpdatedAt,
        };
      }
    } else if (
      photo.origin === "mobile_upload" ||
      photo.preset_stack ||
      Object.keys(photo.recipe ?? {}).length > 0
    ) {
      histories[photo.source_path] = {
        initial_edited:
          photo.edited === true ||
          (photo.edited == null &&
            (photo.origin === "mobile_upload" ||
              Boolean(photo.preset_stack?.portrait || photo.preset_stack?.scene) ||
              Object.keys(photo.recipe ?? {}).length > 0)),
        index: 0,
        updated_at: photo.updated_at || ws.updated_at,
        entries: [
          {
            id: `proj_${photo.filename || "init"}`,
            ...historyMessage(photo.origin === "mobile_upload" ? "projectWorkspaceAdapter.initialMobileRecipe" : "projectWorkspaceAdapter.projectRecipe"),
            created_at: photo.updated_at || ws.updated_at,
            recipe: coercedRecipe,
            virtual_copy_id: "master",
            ...(photo.preset_stack ? { preset_stack: photo.preset_stack } : {}),
          },
        ],
      };
    }

    const c = coerceCullingEntry(photo.culling, photo.updated_at || ws.updated_at);
    if (c) culling[photo.source_path] = c;
  }

  // Photos outside a restored version can still have history without belonging to its delivery list.
  const importedPaths = ws.imported_paths?.length ? ws.imported_paths : photoPaths;
  const useExplicitPaths =
    importedPaths.length > 0 &&
    (ws.import_scope === "files" || ws.import_scope === "mixed" || !ws.input_dir);
  const inputDir = ws.input_dir || project.input_dir || "";
  const baseDirKey = projectPathKey(inputDir);
  const hasNestedSubdirPhotos =
    !useExplicitPaths &&
    Boolean(baseDirKey) &&
    photoPaths.some((p) => {
      const pk = projectPathKey(p);
      return pk.startsWith(`${baseDirKey}/`) && pk.slice(baseDirKey.length + 1).includes("/");
    });
  const selectedPath = ws.selected_path || importedPaths[0] || "";
  const selectedPhoto = selectedPath
    ? photoEntries.find((photo) => photo?.source_path === selectedPath)
    : undefined;
  const selectedEntry = selectedPath && histories[selectedPath]
    ? histories[selectedPath].entries[histories[selectedPath].index]
    : undefined;
  const activeRecipe = selectedEntry
    ? selectedEntry.recipe
    : ws.active_recipe
      ? ensureChildSafeIfStacked(coercePhotoRecipe(ws.active_recipe, fallback), selectedPhoto?.preset_stack)
      : fallback;

  const lastSync = parseRecipeSyncBatch(ws.last_sync);

  return {
    workspace: {
      version: 1,
      input_dir: inputDir,
      output_dir: typeof project.output_dir === "string" ? project.output_dir : (ws.output_dir || ""),
      compute_mode: ws.compute_mode || "local",
      preview_path: selectedPath,
      ...(hasNestedSubdirPhotos ? { recursive: true } : {}),
      import_scope: useExplicitPaths ? "paths" : "folder",
      ...(useExplicitPaths ? { imported_paths: importedPaths } : {}),
      active_recipe: activeRecipe,
      histories,
      ...(lastSync ? { last_sync: lastSync } : {}),
    },
    culling,
    offlinePaths: ws.offline_paths ?? [],
  };
}

/** Package live desktop workbench state back into an isolated backend project workspace update. */
export function buildProjectWorkspaceUpdatePayload(params: {
  inputDir: string;
  sourceDirs?: string[];
  outputDir: string;
  computeMode: ComputeMode;
  previewPath: string;
  importScope: "folder" | "paths";
  importedPaths: string[];
  images: FolderInspection["images"];
  activeRecipe: WorkbenchRecipe;
  histories: Record<string, ImageEditHistory>;
  culling: CullingState;
  lastSync?: RecipeSyncBatch | null;
  existingPhotos?: Record<string, ProjectWorkspacePhoto>;
}): ProjectWorkspaceUpdateRequest {
  const photos: Record<string, ProjectWorkspacePhoto> = {};
  const knownPaths = new Set<string>();
  const nowIso = new Date().toISOString();

  for (const img of params.images) knownPaths.add(img.path);
  for (const p of params.importedPaths) {
    if (p.trim()) knownPaths.add(p);
  }
  for (const p of Object.keys(params.histories)) {
    if (p && p !== "__workspace__") knownPaths.add(p);
  }
  const activePaths = new Set(knownPaths);
  if (params.existingPhotos) {
    for (const p of Object.keys(params.existingPhotos)) knownPaths.add(p);
  }

  for (const sourcePath of knownPaths) {
    const prev = params.existingPhotos?.[sourcePath];
    const hist = params.histories[sourcePath];
    const activeEntry = hist?.entries?.[hist.index];
    const recipe =
      activeEntry?.recipe ??
      (sourcePath === params.previewPath ? params.activeRecipe : undefined) ??
      prev?.recipe ??
      {};
    const presetStack = (activeEntry ? activeEntry.preset_stack : prev?.preset_stack) ?? null;
    // Removing the last flag deletes its culling entry. Do not revive it on save.
    const cull = params.culling[sourcePath] ?? (activePaths.has(sourcePath) ? {} : prev?.culling ?? {});
    const filename =
      prev?.filename ||
      params.images.find((i) => i.path === sourcePath)?.filename ||
      sourcePath.split(/[/\\]/).pop() ||
      "photo";

    photos[sourcePath] = {
      photo_id: prev?.photo_id,
      source_path: sourcePath,
      filename,
      origin: prev?.origin ?? (params.importScope === "paths" ? "local_file" : "local_folder"),
      mobile_photo_id: prev?.mobile_photo_id ?? null,
      source_sha256: prev?.source_sha256 ?? null,
      recipe: recipe as unknown as Record<string, unknown>,
      edited: hist ? isHistoryEdited(hist) : prev?.edited ?? false,
      preset_stack: presetStack,
      culling: cull as unknown as Record<string, unknown>,
      history: (hist as unknown as Record<string, unknown>) ?? prev?.history ?? null,
      mobile_synced_at: prev?.mobile_synced_at ?? null,
      updated_at: hist?.updated_at ?? prev?.updated_at ?? nowIso,
    };
  }

  const trimmedInputDir = params.inputDir.trim();
  const dirs = new Set<string>();
  if (trimmedInputDir) dirs.add(trimmedInputDir);
  if (params.importScope === "paths") {
    for (const d of params.sourceDirs ?? []) {
      if (d.trim()) dirs.add(d.trim());
    }
  }

  return {
    input_dir: trimmedInputDir,
    source_dirs: Array.from(dirs),
    output_dir: params.outputDir.trim(),
    compute_mode: params.computeMode,
    selected_path: params.previewPath,
    import_scope:
      params.importScope === "folder"
        ? "folder"
        : dirs.size > 1
          ? "mixed"
          : "files",
    imported_paths: params.importScope === "paths" ? params.importedPaths : null,
    active_recipe: params.activeRecipe as unknown as Record<string, unknown>,
    photos,
    last_sync: params.lastSync
      ? (params.lastSync as unknown as Record<string, unknown>)
      : null,
  };
}

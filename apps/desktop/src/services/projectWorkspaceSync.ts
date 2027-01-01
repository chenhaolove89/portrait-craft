import { historyMessage } from "../i18n/history";
import type {
  ProjectWorkspacePhoto as Photo,
  ProjectWorkspaceState as Workspace,
  ProjectWorkspaceUpdateRequest as Draft,
} from "../types/project";
import { fetchProjectWorkspace, ProjectRequestError, saveProjectWorkspace } from "./projects";

const same = (a: unknown, b: unknown) => a === b || JSON.stringify(a) === JSON.stringify(b);

function mergeCulling(base: Photo | undefined, local: Photo, remote: Photo) {
  const result = { ...remote.culling };
  const defaults: Record<string, unknown> = { rating: 0, flag: "none", color_label: "none", comment: "" };
  for (const key of [...Object.keys(defaults), "updated_at"]) {
    if ((base?.culling[key] ?? defaults[key]) === (local.culling[key] ?? defaults[key])) continue;
    if (local.culling[key] === undefined) delete result[key];
    else result[key] = local.culling[key];
  }
  return result;
}

type Entry = Record<string, unknown>;
function historyEntries(photo: Photo): Entry[] {
  const entries = photo.history?.entries;
  return Array.isArray(entries) ? entries.filter((item) => item && typeof item === "object") : [];
}

function mergeEdits(base: Photo | undefined, local: Photo, remote: Photo): Photo {
  const culling = mergeCulling(base, local, remote);
  if (base && same(local.history, base.history) && same(local.recipe, base.recipe)
    && same(local.preset_stack, base.preset_stack)) return { ...remote, culling };

  const entries = historyEntries(local);
  const ids = new Set(entries.map((entry) => entry.id));
  // Undo + edit discards a redo branch, and old entries can expire from the
  // editor's bounded history. Only import entries added by another writer.
  if (base) for (const entry of historyEntries(base)) ids.add(entry.id);
  const extra = historyEntries(remote).filter((entry) => !ids.has(entry.id));
  // A phone can publish a recipe without any undo history. Keep it reachable
  // even when both editors changed this photo before the first autosave.
  if (!same(remote.recipe, base?.recipe) && !same(remote.recipe, local.recipe)
    && ![...entries, ...extra].some((entry) => same(entry.recipe, remote.recipe))) {
    extra.push({
      id: `sync_${remote.photo_id}_${remote.updated_at}`, ...historyMessage("projectWorkspaceSync.syncRecipe"),
      created_at: remote.updated_at, recipe: remote.recipe, preset_stack: remote.preset_stack,
    });
  }
  let history = local.history;
  if (extra.length) {
    if (!entries.length) entries.push({
      id: `local_${local.updated_at}`, ...historyMessage("projectWorkspaceSync.localRecipe"), created_at: local.updated_at,
      recipe: local.recipe, preset_stack: local.preset_stack,
    });
    const index = Math.max(0, Math.min(Number(local.history?.index) || 0, entries.length - 1));
    entries.splice(index, 0, ...extra);
    history = { ...local.history, entries, index: index + extra.length, updated_at: local.updated_at };
  }
  return {
    ...remote, recipe: local.recipe, preset_stack: local.preset_stack, edited: local.edited,
    updated_at: local.updated_at, history, culling,
  };
}

/** Apply only changes made in this editor since its previous acknowledged draft. */
export function rebaseWorkspace(base: Draft, local: Draft, latest: Workspace): Draft {
  const photos = { ...latest.photos };
  const byId = new Map<string, Photo>();
  const byPhone = new Map<string, Photo>();
  for (const photo of Object.values(photos)) {
    if (photo.photo_id) byId.set(photo.photo_id, photo);
    if (photo.mobile_photo_id) byPhone.set(photo.mobile_photo_id, photo);
  }
  const moved = new Map<string, string>();
  const removed = new Set<string>();
  for (const [path, draft] of Object.entries(local.photos)) {
    const before = base.photos[path];
    const id = before?.photo_id ?? draft.photo_id;
    const atPath = latest.photos[path];
    const remote = byId.get(id ?? "")
      ?? byPhone.get(before?.mobile_photo_id ?? draft.mobile_photo_id ?? "")
      ?? (!id || !atPath?.photo_id ? atPath : undefined);
    if (!remote) {
      if (atPath) continue; // A different photo now occupies the old path.
      if (before) removed.add(path);
      else photos[path] = draft;
      continue;
    }
    if (path !== remote.source_path) moved.set(path, remote.source_path);
    photos[remote.source_path] = mergeEdits(before, draft, remote);
  }
  const mapPath = (path: string) => moved.get(path) ?? path;
  const sameScope = local.import_scope === base.import_scope && local.input_dir === base.input_dir
    && same(local.imported_paths, base.imported_paths);
  const selected = local.selected_path === base.selected_path || removed.has(local.selected_path)
    ? latest.selected_path : mapPath(local.selected_path);
  let imported = sameScope ? latest.imported_paths : local.imported_paths;
  let dirs = sameScope ? latest.source_dirs : local.source_dirs;
  let scope = sameScope ? latest.import_scope : local.import_scope;
  if (!sameScope && local.imported_paths) {
    const previous = new Set(base.imported_paths ?? Object.keys(base.photos));
    const current = new Set(local.imported_paths);
    const additions = local.imported_paths.filter((path) => !previous.has(path));
    // A local append must not hide an upload that arrived at the same time.
    // A restored subset or a different folder is a deliberate scope change.
    if (additions.length && [...previous].every((path) => current.has(path))) {
      imported = [...(latest.imported_paths ?? Object.keys(latest.photos)), ...additions];
      dirs = [...new Set([...latest.source_dirs, ...local.source_dirs])];
      if (dirs.length > 1) scope = "mixed";
    }
  }
  return {
    ...local, photos,
    input_dir: sameScope ? latest.input_dir : local.input_dir,
    import_scope: scope,
    imported_paths: imported ? [...new Set(imported.filter((p) => !removed.has(p)).map(mapPath))] : null,
    source_dirs: dirs,
    output_dir: local.output_dir === base.output_dir ? latest.output_dir : local.output_dir,
    compute_mode: local.compute_mode === base.compute_mode ? latest.compute_mode : local.compute_mode,
    selected_path: selected,
    active_recipe: photos[selected]?.recipe ?? (selected ? local.active_recipe : null),
    last_sync: same(local.last_sync, base.last_sync) ? latest.last_sync : local.last_sync,
  };
}

export interface WorkspaceCheckpoint {
  server: Workspace;
  editor: Draft;
  merged: boolean;
}

// WorkspaceWriter serializes calls. Keep separate bases until the editor reloads:
// an autosave queued during a conflict still contains the old gallery and recipes.
export async function persistWorkspace(
  checkpoint: WorkspaceCheckpoint, draft: Draft,
): Promise<WorkspaceCheckpoint> {
  let { server, merged } = checkpoint;
  for (let attempt = 0; ; attempt++) {
    const payload = merged ? rebaseWorkspace(checkpoint.editor, draft, server) : draft;
    try {
      const saved = await saveProjectWorkspace(server.project_id, { ...payload, base_revision: server.revision });
      return { server: saved, editor: draft, merged };
    } catch (error) {
      if (!(error instanceof ProjectRequestError) || error.status !== 409 || attempt >= 2) throw error;
      server = await fetchProjectWorkspace(server.project_id);
      merged = true;
    }
  }
}

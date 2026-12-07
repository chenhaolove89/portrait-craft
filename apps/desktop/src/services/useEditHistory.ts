import { useCallback, useRef, useState } from "react";
import type { SessionFaceIdentity, WorkbenchRecipe } from "../types/api";
import { syncRecipeFields, undoSelectiveRecipeSync } from "./recipeSync";
import type { RecipeSyncBatch, SyncField } from "./recipeSync";
import type { EditHistoryEntry, ImageEditHistory } from "./workspace";

const MAX_HISTORY_ENTRIES = 50;
const COLLAPSE_WINDOW_MS = 700;

function snapshot(recipe: WorkbenchRecipe, label: string, createdAt: string): EditHistoryEntry {
  return {
    id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 9)}`,
    label,
    created_at: createdAt,
    recipe: structuredClone(recipe),
  };
}

export function createHistory(recipe: WorkbenchRecipe, createdAt = new Date().toISOString()): ImageEditHistory {
  return { entries: [snapshot(recipe, "Initial state", createdAt)], index: 0, updated_at: createdAt };
}

export function appendHistory(
  history: ImageEditHistory,
  recipe: WorkbenchRecipe,
  label: string,
  createdAt = new Date().toISOString(),
  coalesce = true,
): ImageEditHistory {
  const entries = history.entries.slice(0, history.index + 1);
  const previous = entries[entries.length - 1];
  const next = snapshot(recipe, label, createdAt);
  const elapsed = previous ? Date.parse(createdAt) - Date.parse(previous.created_at) : Infinity;
  const collapse = coalesce && previous && previous.label === label && elapsed >= 0 && elapsed <= COLLAPSE_WINDOW_MS;
  if (collapse) entries[entries.length - 1] = next;
  else entries.push(next);
  const trimmed = entries.slice(-MAX_HISTORY_ENTRIES);
  return { entries: trimmed, index: trimmed.length - 1, updated_at: createdAt };
}

export function jumpHistory(
  history: ImageEditHistory,
  index: number,
  updatedAt = new Date().toISOString(),
): ImageEditHistory {
  if (!Number.isInteger(index) || index < 0 || index >= history.entries.length || index === history.index) {
    return history;
  }
  return { ...history, index, updated_at: updatedAt };
}

type Histories = Record<string, ImageEditHistory>;

export interface PhotoSyncRequest {
  sourcePath: string;
  sourceRecipe: WorkbenchRecipe;
  targets: readonly string[];
  fields: SyncField[];
  defaultRecipe: WorkbenchRecipe;
  childSafePresets?: ReadonlySet<string>;
  matchFaceByIdentity?: boolean;
  identityByPath?: Record<string, readonly SessionFaceIdentity[]>;
}

export function syncPhotoHistories(histories: Histories, request: PhotoSyncRequest, now = new Date().toISOString()) {
  const {
    sourcePath, sourceRecipe, targets, fields, defaultRecipe, childSafePresets,
    matchFaceByIdentity, identityByPath,
  } = request;
  const source = histories[sourcePath];
  const recipe = source?.entries[source.index]?.recipe ?? sourceRecipe;
  const sourceIdentities = identityByPath?.[sourcePath];
  const entries: RecipeSyncBatch["entries"] = [];
  if (!fields.length && !matchFaceByIdentity) return { histories, batch: null };
  const next = { ...histories };
  for (const path of new Set(targets)) {
    if (path === sourcePath) continue;
    const saved = histories[path];
    const before = saved ?? createHistory(defaultRecipe, now);
    const previous = before.entries[before.index];
    const syncOptions = {
      ...(childSafePresets ? { childSafePresets } : {}),
      ...(matchFaceByIdentity ? {
        matchFaceByIdentity: true,
        sourceFaceIdentities: sourceIdentities,
        targetFaceIdentities: identityByPath?.[path],
      } : {}),
    };
    const synced = syncRecipeFields(previous.recipe, recipe, fields, undefined, syncOptions);
    if (saved && synced === previous.recipe) continue;
    const updated = appendHistory(before, synced, "分项同步", now, false);
    next[path] = updated;
    entries.push({ path, beforeId: previous.id, afterId: updated.entries[updated.index].id });
  }
  return entries.length
    ? {
        histories: next,
        batch: {
          sourcePath,
          fields,
          ...(matchFaceByIdentity ? { matchFaceByIdentity: true } : {}),
          entries,
        },
      }
    : { histories, batch: null };
}

export function undoPhotoSync(
  histories: Histories,
  batch: RecipeSyncBatch,
  now = new Date().toISOString(),
  childSafePresets?: ReadonlySet<string>,
) {
  const next = { ...histories };
  const syncOptions = childSafePresets ? { childSafePresets } : undefined;
  let reverted = 0;
  let unavailable = 0;
  for (const { path, beforeId, afterId } of batch.entries) {
    const current = histories[path];
    const appliedIndex = current?.entries.findIndex((entry) => entry.id === afterId) ?? -1;
    const beforeIndex = current?.entries.findIndex((entry) => entry.id === beforeId) ?? -1;
    if (!current || appliedIndex < 0 || beforeIndex < 0) {
      unavailable += 1;
      continue;
    }
    if (current.index < appliedIndex) continue;
    if (current.index === appliedIndex) {
      next[path] = jumpHistory(current, beforeIndex, now);
    } else {
      const active = current.entries[current.index].recipe;
      const restored = undoSelectiveRecipeSync(
        active,
        current.entries[beforeIndex].recipe,
        batch.fields,
        current.entries[appliedIndex].recipe,
        {
          ...(syncOptions ?? {}),
          ...(batch.matchFaceByIdentity ? { matchFaceByIdentity: true } : {}),
        },
      );
      if (restored === active) continue;
      next[path] = appendHistory(current, restored, "撤销分项同步", now, false);
    }
    reverted += 1;
  }
  return { histories: reverted ? next : histories, reverted, unavailable };
}

export function useEditHistory(
  imageKey: string,
  fallbackRecipe: WorkbenchRecipe,
  initialHistories: Histories,
  initialBatch: RecipeSyncBatch | null = null,
) {
  const [state, setState] = useState({
    histories: initialHistories,
    lastSync: initialBatch,
    syncNotice: null as { text: string } | null,
  });
  const { histories, lastSync, syncNotice } = state;
  const key = imageKey || "__workspace__";
  const active = histories[key];
  const recipe = active?.entries[active.index]?.recipe ?? fallbackRecipe;

  const replaceHistories = useCallback((update: Histories | ((current: Histories) => Histories)) => {
    setState((current) => {
      const next = typeof update === "function" ? update(current.histories) : update;
      return next === current.histories ? current : { ...current, histories: next };
    });
  }, []);

  const commit = useCallback((updated: WorkbenchRecipe, label = "Adjustments", coalesce = true) => {
    replaceHistories((current) => {
      const createdAt = new Date().toISOString();
      const history = current[key] ?? createHistory(fallbackRecipe, createdAt);
      return { ...current, [key]: appendHistory(history, updated, label, createdAt, coalesce) };
    });
  }, [fallbackRecipe, key, replaceHistories]);

  const jump = useCallback((index: number) => {
    replaceHistories((current) => {
      const history = current[key];
      if (!history) return current;
      const updated = jumpHistory(history, index);
      return updated === history ? current : { ...current, [key]: updated };
    });
  }, [key, replaceHistories]);

  const undo = useCallback(() => {
    replaceHistories((current) => {
      const history = current[key];
      if (!history || history.index <= 0) return current;
      return { ...current, [key]: jumpHistory(history, history.index - 1) };
    });
  }, [key, replaceHistories]);

  const redo = useCallback(() => {
    replaceHistories((current) => {
      const history = current[key];
      if (!history || history.index >= history.entries.length - 1) return current;
      return { ...current, [key]: jumpHistory(history, history.index + 1) };
    });
  }, [key, replaceHistories]);

  const lastChildSafePresetsRef = useRef<ReadonlySet<string> | undefined>(undefined);

  const syncSelected = useCallback((request: PhotoSyncRequest) => {
    lastChildSafePresetsRef.current = request.childSafePresets;
    setState((current) => {
      const { histories, batch } = syncPhotoHistories(current.histories, request);
      return {
        histories, lastSync: batch ?? current.lastSync,
        syncNotice: { text: batch ? `已同步 ${batch.entries.length} 张照片。` : "所选参数已一致。" },
      };
    });
  }, []);

  const undoLastSync = useCallback(() => {
    setState((current) => {
      if (!current.lastSync) return current;
      const { histories, reverted, unavailable } = undoPhotoSync(
        current.histories, current.lastSync, undefined, lastChildSafePresetsRef.current,
      );
      const text = unavailable > 0
        ? `已撤销 ${reverted} 张照片的同步。${unavailable} 张照片的同步记录已失效。`
        : reverted > 0 ? `已撤销 ${reverted} 张照片的同步。` : "同步参数已修改或撤销。";
      return { histories, lastSync: null, syncNotice: { text } };
    });
  }, []);

  return {
    recipe,
    histories,
    historyEntries: active?.entries ?? [],
    historyIndex: active?.index ?? 0,
    canUndo: !!active && active.index > 0,
    canRedo: !!active && active.index < active.entries.length - 1,
    lastSync,
    syncNotice,
    syncSelected,
    undoLastSync,
    commit,
    undo,
    redo,
    jump,
    replaceHistories,
  };
}

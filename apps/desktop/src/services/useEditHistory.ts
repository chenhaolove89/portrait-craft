import { historyMessage, newHistoryLabel, type HistoryLabel } from "../i18n/history";
import { tr } from "../i18n";
import { useCallback, useRef, useState } from "react";
import type { PresetStackState, SessionFaceIdentity, WorkbenchRecipe } from "../types/api";
import { createEmptyPresetStack, reconcileStackForRecipeChange } from "./presetStack";
import { syncRecipeFields, undoSelectiveRecipeSync } from "./recipeSync";
import type { RecipeSyncBatch, SyncField } from "./recipeSync";
import type { EditHistoryEntry, ImageEditHistory } from "./workspace";
import { isHistoryEdited } from "./workflowPipeline";

const MAX_HISTORY_ENTRIES = 50;
const COLLAPSE_WINDOW_MS = 700;

function snapshot(
  recipe: WorkbenchRecipe,
  label: HistoryLabel,
  createdAt: string,
  presetStack?: PresetStackState,
  virtualCopyId?: string,
): EditHistoryEntry {
  return {
    id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 9)}`,
    ...newHistoryLabel(label),
    created_at: createdAt,
    recipe: structuredClone(recipe),
    ...(presetStack && (presetStack.portrait || presetStack.scene)
      ? { preset_stack: structuredClone(presetStack) }
      : {}),
    ...(virtualCopyId ? { virtual_copy_id: virtualCopyId } : {}),
  };
}

export function createHistory(
  recipe: WorkbenchRecipe,
  createdAt = new Date().toISOString(),
  presetStack?: PresetStackState,
  virtualCopyId = "master",
): ImageEditHistory {
  return { entries: [snapshot(recipe, historyMessage("useEditHistory.initialState"), createdAt, presetStack, virtualCopyId)], index: 0, updated_at: createdAt };
}

export function appendHistory(
  history: ImageEditHistory,
  recipe: WorkbenchRecipe,
  label: HistoryLabel,
  createdAt = new Date().toISOString(),
  coalesce = true,
  presetStack?: PresetStackState,
  virtualCopyId?: string,
): ImageEditHistory {
  const entries = history.entries.slice(0, history.index + 1);
  const previous = entries[entries.length - 1];
  const next = snapshot(recipe, label, createdAt, presetStack, virtualCopyId ?? previous?.virtual_copy_id);
  const elapsed = previous ? Date.parse(createdAt) - Date.parse(previous.created_at) : Infinity;
  const collapse =
    coalesce &&
    previous &&
    (previous.label_key && next.label_key
      ? previous.label_key === next.label_key && JSON.stringify(previous.label_params) === JSON.stringify(next.label_params)
      : previous.label === next.label) &&
    previous.virtual_copy_id === next.virtual_copy_id &&
    elapsed >= 0 &&
    elapsed <= COLLAPSE_WINDOW_MS;
  if (collapse) entries[entries.length - 1] = next;
  else entries.push(next);
  const trimmed = entries.slice(-MAX_HISTORY_ENTRIES);
  const initialEdited = isHistoryEdited({ ...history, entries, index: entries.length - trimmed.length });
  return {
    ...(initialEdited ? { initial_edited: true } : {}),
    entries: trimmed, index: trimmed.length - 1, updated_at: createdAt,
  };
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
    // An identity-only sync with no match must not create a saved recipe or an undo entry.
    if (synced === previous.recipe && (saved || !fields.length)) continue;
    const reconciledSyncedStack = previous.preset_stack
      ? reconcileStackForRecipeChange(previous.recipe, synced, previous.preset_stack)
      : undefined;
    const syncedStack =
      reconciledSyncedStack && (reconciledSyncedStack.portrait || reconciledSyncedStack.scene)
        ? reconciledSyncedStack
        : undefined;
    const updated = appendHistory(before, synced, historyMessage("useEditHistory.syncSelectedSettings"), now, false, syncedStack);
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
      const activeEntry = current.entries[current.index];
      const reconciledRestoredStack = activeEntry.preset_stack
        ? reconcileStackForRecipeChange(active, restored, activeEntry.preset_stack)
        : undefined;
      const restoredStack =
        reconciledRestoredStack && (reconciledRestoredStack.portrait || reconciledRestoredStack.scene)
          ? reconciledRestoredStack
          : undefined;
      next[path] = appendHistory(current, restored, historyMessage("useEditHistory.undoSelectiveSync"), now, false, restoredStack);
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
  activeVirtualCopyIdRef?: { readonly current: string | undefined },
) {
  const [state, setState] = useState({
    histories: initialHistories,
    lastSync: initialBatch,
    syncNotice: null as { text: string } | null,
    trial: null as {
      key: string;
      recipe: WorkbenchRecipe;
      presetStack: PresetStackState;
      label: string;
    } | null,
  });
  const { histories, lastSync, syncNotice, trial } = state;
  const key = imageKey || "__workspace__";
  const active = histories[key];
  const activeEntry = active?.entries[active.index];
  const committedRecipe = activeEntry?.recipe ?? fallbackRecipe;
  // A fresh empty stack on every render would keep the virtual-copy sync effect running.
  const [emptyStack] = useState(createEmptyPresetStack);
  const committedPresetStack: PresetStackState = activeEntry?.preset_stack ?? emptyStack;
  const isTrialActive = Boolean(trial && trial.key === key);
  const recipe = isTrialActive && trial ? trial.recipe : committedRecipe;
  const presetStack: PresetStackState = isTrialActive && trial ? trial.presetStack : committedPresetStack;

  const setTrialPreview = useCallback(
    (nextRecipe: WorkbenchRecipe, nextStack: PresetStackState, label: HistoryLabel = historyMessage("useEditHistory.communityPreview")) => {
      setState((current) => ({
        ...current,
        trial: {
          key,
          recipe: structuredClone(nextRecipe),
          presetStack: structuredClone(nextStack),
          label: typeof label === "string" ? label : label.label,
        },
      }));
    },
    [key],
  );

  const clearTrialPreview = useCallback(() => {
    setState((current) => (current.trial === null ? current : { ...current, trial: null }));
  }, []);

  const replaceHistories = useCallback((update: Histories | ((current: Histories) => Histories)) => {
    setState((current) => {
      const next = typeof update === "function" ? update(current.histories) : update;
      if (next === current.histories) return current;
      const shouldClearTrial =
        current.trial !== null && next[current.trial.key] !== current.histories[current.trial.key];
      return {
        ...current,
        histories: next,
        trial: shouldClearTrial ? null : current.trial,
      };
    });
  }, []);

  const commit = useCallback((
    updated: WorkbenchRecipe,
    label: HistoryLabel = historyMessage("app.adjustments"),
    coalesce = true,
    nextStack?: PresetStackState,
    copyMeta?: { activeCopyId?: string; prevCopyId?: string },
  ) => {
    setState((current) => {
      const createdAt = new Date().toISOString();
      const initialCopyId = copyMeta?.prevCopyId ?? activeVirtualCopyIdRef?.current ?? "master";
      const baseHistory = current.histories[key] ?? createHistory(fallbackRecipe, createdAt, undefined, initialCopyId);
      const prevEntry = baseHistory.entries[baseHistory.index];
      const history =
        copyMeta?.prevCopyId && prevEntry && !prevEntry.virtual_copy_id
          ? {
              ...baseHistory,
              entries: baseHistory.entries.map((entry, idx) =>
                idx === baseHistory.index
                  ? { ...entry, virtual_copy_id: copyMeta.prevCopyId }
                  : entry,
              ),
            }
          : baseHistory;
      const reconciledCommitStack = prevEntry?.preset_stack
        ? reconcileStackForRecipeChange(prevEntry.recipe, updated, prevEntry.preset_stack)
        : undefined;
      const effectiveStack = nextStack !== undefined
        ? nextStack
        : (reconciledCommitStack && (reconciledCommitStack.portrait || reconciledCommitStack.scene)
          ? reconciledCommitStack
          : undefined);
      const effectiveCopyId =
        copyMeta?.activeCopyId ?? activeVirtualCopyIdRef?.current ?? prevEntry?.virtual_copy_id ?? "master";
      return {
        ...current,
        histories: {
          ...current.histories,
          [key]: appendHistory(history, updated, label, createdAt, coalesce, effectiveStack, effectiveCopyId),
        },
        trial: null,
      };
    });
  }, [activeVirtualCopyIdRef, fallbackRecipe, key]);

  const jump = useCallback((index: number) => {
    setState((current) => {
      const history = current.histories[key];
      if (!history) {
        return current.trial === null ? current : { ...current, trial: null };
      }
      const updated = jumpHistory(history, index);
      if (updated === history && current.trial === null) return current;
      return {
        ...current,
        histories: updated === history ? current.histories : { ...current.histories, [key]: updated },
        trial: null,
      };
    });
  }, [key]);

  const undo = useCallback(() => {
    setState((current) => {
      const history = current.histories[key];
      if (!history || history.index <= 0) {
        return current.trial === null ? current : { ...current, trial: null };
      }
      return {
        ...current,
        histories: { ...current.histories, [key]: jumpHistory(history, history.index - 1) },
        trial: null,
      };
    });
  }, [key]);

  const redo = useCallback(() => {
    setState((current) => {
      const history = current.histories[key];
      if (!history || history.index >= history.entries.length - 1) {
        return current.trial === null ? current : { ...current, trial: null };
      }
      return {
        ...current,
        histories: { ...current.histories, [key]: jumpHistory(history, history.index + 1) },
        trial: null,
      };
    });
  }, [key]);

  const lastChildSafePresetsRef = useRef<ReadonlySet<string> | undefined>(undefined);

  const syncSelected = useCallback((request: PhotoSyncRequest) => {
    lastChildSafePresetsRef.current = request.childSafePresets;
    setState((current) => {
      const { histories, batch } = syncPhotoHistories(current.histories, request);
      const shouldClearTrial =
        current.trial !== null && histories[current.trial.key] !== current.histories[current.trial.key];
      return {
        histories,
        lastSync: batch ?? current.lastSync,
        syncNotice: { text: batch ? tr("useEditHistory.syncedPhotos", { count: batch.entries.length }) : tr("useEditHistory.selectedSettingsAlreadyMatch") },
        trial: shouldClearTrial ? null : current.trial,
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
        ? tr("useEditHistory.undidSyncForPhotosSyncHistory", { reverted, unavailable })
        : reverted > 0 ? tr("useEditHistory.undidSyncForPhotos", { reverted }) : tr("useEditHistory.syncedSettingsHaveChangedOrWere");
      const shouldClearTrial =
        current.trial !== null && histories[current.trial.key] !== current.histories[current.trial.key];
      return {
        histories,
        lastSync: null,
        syncNotice: { text },
        trial: shouldClearTrial ? null : current.trial,
      };
    });
  }, []);

  return {
    recipe,
    presetStack,
    committedRecipe,
    committedPresetStack,
    isTrialActive,
    trialLabel: isTrialActive && trial ? trial.label : null,
    setTrialPreview,
    clearTrialPreview,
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

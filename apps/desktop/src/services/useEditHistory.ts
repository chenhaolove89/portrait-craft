import { useCallback, useState } from "react";
import type { WorkbenchRecipe } from "../types/api";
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

export function useEditHistory(
  imageKey: string,
  fallbackRecipe: WorkbenchRecipe,
  initialHistories: Record<string, ImageEditHistory>,
) {
  const [histories, setHistories] = useState<Record<string, ImageEditHistory>>(initialHistories);
  const key = imageKey || "__workspace__";
  const active = histories[key];
  const recipe = active?.entries[active.index]?.recipe ?? fallbackRecipe;

  const commit = useCallback((updated: WorkbenchRecipe, label = "Adjustments", coalesce = true) => {
    setHistories((current) => {
      const createdAt = new Date().toISOString();
      const history = current[key] ?? createHistory(fallbackRecipe, createdAt);
      return { ...current, [key]: appendHistory(history, updated, label, createdAt, coalesce) };
    });
  }, [fallbackRecipe, key]);

  const jump = useCallback((index: number) => {
    setHistories((current) => {
      const history = current[key];
      if (!history) return current;
      return { ...current, [key]: jumpHistory(history, index) };
    });
  }, [key]);

  const undo = useCallback(() => {
    setHistories((current) => {
      const history = current[key];
      if (!history || history.index <= 0) return current;
      return { ...current, [key]: jumpHistory(history, history.index - 1) };
    });
  }, [key]);

  const redo = useCallback(() => {
    setHistories((current) => {
      const history = current[key];
      if (!history || history.index >= history.entries.length - 1) return current;
      return { ...current, [key]: jumpHistory(history, history.index + 1) };
    });
  }, [key]);

  return {
    recipe,
    histories,
    historyEntries: active?.entries ?? [],
    historyIndex: active?.index ?? 0,
    canUndo: !!active && active.index > 0,
    canRedo: !!active && active.index < active.entries.length - 1,
    commit,
    undo,
    redo,
    jump,
    replaceHistories: setHistories,
  };
}

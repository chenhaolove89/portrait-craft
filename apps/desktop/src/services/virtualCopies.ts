import { tr } from "../i18n";
import { createEmptyPresetStack } from "./presetStack";
import { normalizeRecipe } from "./recipes";
import { sanitizePresetStack } from "./workspace";
import type { PresetStackState, WorkbenchRecipe } from "../types/api";

const STORAGE_KEY = "portrait-craft.virtual-copies.v1";
const MAX_COPIES_PER_PHOTO = 12;
const MAX_STORED_PHOTOS = 64;

export interface VirtualCopy {
  id: string;
  name: string;
  isOriginal: boolean;
  createdAt: string;
  updatedAt: string;
  recipe: WorkbenchRecipe;
  presetStack?: PresetStackState;
}

export interface PhotoVirtualCopiesState {
  activeId: string;
  copies: VirtualCopy[];
}

export type VirtualCopiesStore = Record<string, PhotoVirtualCopiesState>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function cloneOptionalStack(stack?: PresetStackState): PresetStackState | undefined {
  if (!stack || (!stack.portrait && !stack.scene)) return undefined;
  return structuredClone(stack);
}

function restoreStack(stack?: PresetStackState): PresetStackState {
  return stack && (stack.portrait || stack.scene) ? structuredClone(stack) : createEmptyPresetStack();
}

function storageKeyForProject(projectId?: string | null): string {
  const cleaned = typeof projectId === "string" ? projectId.trim() : "";
  return cleaned ? `${STORAGE_KEY}.${cleaned}` : STORAGE_KEY;
}

export function loadVirtualCopies(projectId?: string | null): VirtualCopiesStore {
  try {
    const parsed = JSON.parse(localStorage.getItem(storageKeyForProject(projectId)) || "null") as unknown;
    if (!isRecord(parsed)) return {};
    const store: VirtualCopiesStore = {};
    for (const [path, entry] of Object.entries(parsed)) {
      if (!isRecord(entry) || !Array.isArray(entry.copies)) continue;
      const copies = entry.copies.flatMap((raw): VirtualCopy[] => {
        if (!isRecord(raw) || typeof raw.id !== "string" || typeof raw.name !== "string" || !isRecord(raw.recipe)) {
          return [];
        }
        try {
          const normalized = normalizeRecipe(raw.recipe as unknown as WorkbenchRecipe);
          const presetStack = sanitizePresetStack(raw.presetStack);
          return [{
            id: raw.id.slice(0, 64),
            name: raw.name.trim().slice(0, 48) || tr("virtualCopies.version"),
            isOriginal: raw.isOriginal === true,
            createdAt: typeof raw.createdAt === "string" ? raw.createdAt : new Date().toISOString(),
            updatedAt: typeof raw.updatedAt === "string" ? raw.updatedAt : new Date().toISOString(),
            recipe: normalized,
            ...(presetStack ? { presetStack } : {}),
          }];
        } catch {
          return [];
        }
      }).slice(0, MAX_COPIES_PER_PHOTO);
      if (!copies.length) continue;
      const activeId = typeof entry.activeId === "string" && copies.some((c) => c.id === entry.activeId)
        ? entry.activeId
        : copies[0].id;
      store[path] = { activeId, copies };
    }
    return store;
  } catch {
    return {};
  }
}

export function saveVirtualCopies(store: VirtualCopiesStore, projectId?: string | null): void {
  try {
    const entries = Object.entries(store).slice(-MAX_STORED_PHOTOS);
    localStorage.setItem(storageKeyForProject(projectId), JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // Ignore storage quota errors cleanly so editing is never interrupted.
  }
}

export function ensurePhotoVirtualCopies(
  store: VirtualCopiesStore,
  photoPath: string,
  currentRecipe: WorkbenchRecipe,
  currentPresetStack?: PresetStackState,
): PhotoVirtualCopiesState {
  const existing = store[photoPath];
  if (existing && existing.copies.length > 0) {
    return existing;
  }
  const now = new Date().toISOString();
  const baseId = "master";
  const clonedStack = cloneOptionalStack(currentPresetStack);
  return {
    activeId: baseId,
    copies: [
      {
        id: baseId,
        name: tr("virtualCopies.originalVersion"),
        isOriginal: true,
        createdAt: now,
        updatedAt: now,
        recipe: structuredClone(currentRecipe),
        ...(clonedStack ? { presetStack: clonedStack } : {}),
      },
    ],
  };
}

export function createVirtualCopy(
  store: VirtualCopiesStore,
  photoPath: string,
  currentRecipe: WorkbenchRecipe,
  customName?: string,
  currentPresetStack?: PresetStackState,
  options?: { saveCurrent?: boolean },
): { store: VirtualCopiesStore; created: VirtualCopy } {
  const base = ensurePhotoVirtualCopies(store, photoPath, currentRecipe, currentPresetStack);
  const saveCurrent = options?.saveCurrent !== false;
  const now = new Date().toISOString();
  const clonedStack = currentPresetStack !== undefined ? cloneOptionalStack(currentPresetStack) : undefined;
  // Persist current edits on the currently active copy before branching a new copy.
  const syncedCopies = saveCurrent
    ? base.copies.map((copy) => {
        if (copy.id !== base.activeId) return copy;
        const nextStack = currentPresetStack !== undefined ? clonedStack : copy.presetStack;
        const { presetStack: _prevStack, ...rest } = copy;
        return {
          ...rest,
          recipe: structuredClone(currentRecipe),
          updatedAt: now,
          ...(nextStack ? { presetStack: structuredClone(nextStack) } : {}),
        };
      })
    : base.copies;
  if (syncedCopies.length >= MAX_COPIES_PER_PHOTO) {
    const activeCopy = syncedCopies.find((copy) => copy.id === base.activeId) ?? syncedCopies[0];
    return {
      store: {
        ...store,
        [photoPath]: {
          activeId: activeCopy.id,
          copies: syncedCopies,
        },
      },
      created: activeCopy,
    };
  }
  const existingNames = new Set(syncedCopies.map((copy) => copy.name));
  let defaultName = tr("virtualCopies.copy", { fromCharCode: String.fromCharCode(64 + Math.min(26, syncedCopies.length)) });
  for (let i = 1; i <= 26; i += 1) {
    const candidate = tr("virtualCopies.copy", { fromCharCode: String.fromCharCode(64 + i) });
    if (!existingNames.has(candidate)) {
      defaultName = candidate;
      break;
    }
  }
  const name = customName?.trim().slice(0, 48) || defaultName;
  const activeCopy = syncedCopies.find((copy) => copy.id === base.activeId);
  const createdStack = currentPresetStack !== undefined ? clonedStack : activeCopy?.presetStack;
  const created: VirtualCopy = {
    id: `vc_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    name,
    isOriginal: false,
    createdAt: now,
    updatedAt: now,
    recipe: structuredClone(currentRecipe),
    ...(createdStack ? { presetStack: structuredClone(createdStack) } : {}),
  };
  const nextCopies = [...syncedCopies, created];
  return {
    store: {
      ...store,
      [photoPath]: {
        activeId: created.id,
        copies: nextCopies,
      },
    },
    created,
  };
}

export function switchVirtualCopy(
  store: VirtualCopiesStore,
  photoPath: string,
  currentRecipe: WorkbenchRecipe,
  targetCopyId: string,
  currentPresetStack?: PresetStackState,
  options?: { saveCurrent?: boolean },
): {
  store: VirtualCopiesStore;
  recipe: WorkbenchRecipe | null;
  presetStack: PresetStackState | null;
  target: VirtualCopy | null;
} {
  const base = ensurePhotoVirtualCopies(store, photoPath, currentRecipe, currentPresetStack);
  const target = base.copies.find((copy) => copy.id === targetCopyId) ?? null;
  if (!target) return { store, recipe: null, presetStack: null, target: null };
  const saveCurrent = options?.saveCurrent !== false;
  const now = new Date().toISOString();
  const clonedStack = currentPresetStack !== undefined ? cloneOptionalStack(currentPresetStack) : undefined;
  const syncedCopies = saveCurrent
    ? base.copies.map((copy) => {
        if (copy.id !== base.activeId) return copy;
        const nextStack = currentPresetStack !== undefined ? clonedStack : copy.presetStack;
        const { presetStack: _prevStack, ...rest } = copy;
        return {
          ...rest,
          recipe: structuredClone(currentRecipe),
          updatedAt: now,
          ...(nextStack ? { presetStack: structuredClone(nextStack) } : {}),
        };
      })
    : base.copies;
  const nextTarget = syncedCopies.find((copy) => copy.id === targetCopyId) ?? target;
  return {
    store: {
      ...store,
      [photoPath]: {
        activeId: nextTarget.id,
        copies: syncedCopies,
      },
    },
    recipe: structuredClone(nextTarget.recipe),
    presetStack: restoreStack(nextTarget.presetStack),
    target: nextTarget,
  };
}

/**
 * Reconcile a photo's virtual-copy store when edit history points to `historyCopyId`
 * (including undo back into a previously deleted copy, which is re-materialized so it
 * never overwrites a surviving copy).
 */
export function reconcileVirtualCopyFromHistory(
  store: VirtualCopiesStore,
  photoPath: string,
  historyCopyId: string | undefined,
  committedRecipe: WorkbenchRecipe,
  committedPresetStack?: PresetStackState,
): VirtualCopiesStore {
  if (!historyCopyId && store[photoPath]) {
    return store;
  }
  const ensured = ensurePhotoVirtualCopies(store, photoPath, committedRecipe, committedPresetStack);
  if (historyCopyId) {
    const now = new Date().toISOString();
    const clonedStack = committedPresetStack !== undefined ? cloneOptionalStack(committedPresetStack) : undefined;
    const targetExists = ensured.copies.some((copy) => copy.id === historyCopyId);
    if (!targetExists) {
      const restoredCopy: VirtualCopy = {
        id: historyCopyId,
        name: historyCopyId === "master" ? tr("virtualCopies.originalVersion") : tr("virtualCopies.restoredCopy"),
        isOriginal: historyCopyId === "master",
        recipe: structuredClone(committedRecipe),
        createdAt: now,
        updatedAt: now,
        ...(clonedStack ? { presetStack: structuredClone(clonedStack) } : {}),
      };
      return {
        ...store,
        [photoPath]: {
          activeId: historyCopyId,
          copies: [...ensured.copies, restoredCopy],
        },
      };
    }
    if (historyCopyId !== ensured.activeId) {
      const nextCopies = ensured.copies.map((copy) => {
        if (copy.id !== historyCopyId) return copy;
        const nextStack = committedPresetStack !== undefined ? clonedStack : copy.presetStack;
        const { presetStack: _prevStack, ...rest } = copy;
        return {
          ...rest,
          recipe: structuredClone(committedRecipe),
          updatedAt: now,
          ...(nextStack ? { presetStack: structuredClone(nextStack) } : {}),
        };
      });
      return {
        ...store,
        [photoPath]: { activeId: historyCopyId, copies: nextCopies },
      };
    }
  }
  return syncActiveVirtualCopyRecipe(store, photoPath, committedRecipe, committedPresetStack);
}

export function syncActiveVirtualCopyRecipe(
  store: VirtualCopiesStore,
  photoPath: string,
  currentRecipe: WorkbenchRecipe,
  currentPresetStack?: PresetStackState,
): VirtualCopiesStore {
  const existing = store[photoPath];
  if (!existing) return store;
  const now = new Date().toISOString();
  const clonedStack = currentPresetStack !== undefined ? cloneOptionalStack(currentPresetStack) : undefined;
  return {
    ...store,
    [photoPath]: {
      ...existing,
      copies: existing.copies.map((copy) => {
        if (copy.id !== existing.activeId) return copy;
        const nextStack = currentPresetStack !== undefined ? clonedStack : copy.presetStack;
        const { presetStack: _prevStack, ...rest } = copy;
        return {
          ...rest,
          recipe: structuredClone(currentRecipe),
          updatedAt: now,
          ...(nextStack ? { presetStack: structuredClone(nextStack) } : {}),
        };
      }),
    },
  };
}

export function renameVirtualCopy(
  store: VirtualCopiesStore,
  photoPath: string,
  copyId: string,
  nextName: string,
): VirtualCopiesStore {
  const existing = store[photoPath];
  const cleaned = nextName.trim().slice(0, 48);
  if (!existing || !cleaned) return store;
  return {
    ...store,
    [photoPath]: {
      ...existing,
      copies: existing.copies.map((copy) =>
        copy.id === copyId ? { ...copy, name: cleaned, updatedAt: new Date().toISOString() } : copy,
      ),
    },
  };
}

export function deleteVirtualCopy(
  store: VirtualCopiesStore,
  photoPath: string,
  copyId: string,
): {
  store: VirtualCopiesStore;
  nextRecipe: WorkbenchRecipe | null;
  nextPresetStack: PresetStackState | null;
} {
  const existing = store[photoPath];
  if (!existing || existing.copies.length <= 1) {
    return { store, nextRecipe: null, nextPresetStack: null };
  }
  const remaining = existing.copies.filter((copy) => copy.id !== copyId);
  if (!remaining.length) return { store, nextRecipe: null, nextPresetStack: null };
  const removedActive = existing.activeId === copyId;
  const nextActive = removedActive ? remaining[0] : existing.copies.find((c) => c.id === existing.activeId) ?? remaining[0];
  return {
    store: {
      ...store,
      [photoPath]: {
        activeId: nextActive.id,
        copies: remaining,
      },
    },
    nextRecipe: removedActive ? structuredClone(nextActive.recipe) : null,
    nextPresetStack: removedActive ? restoreStack(nextActive.presetStack) : null,
  };
}

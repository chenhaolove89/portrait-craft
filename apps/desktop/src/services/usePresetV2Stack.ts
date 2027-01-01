import { historyMessage, type HistoryLabel } from "../i18n/history";
import { tr, locale } from "../i18n";
import { slotName, presetText } from "./presetText";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fetchPresetsV2,
  fetchPresetThumbnails,
  fetchPresetV2Thumbnails,
  migrateLegacyPresetsV2,
} from "./client";
import { FALLBACK_PRESETS_V2 } from "./fallbackPresetsV2";
import {
  applyPresetV2ToRecipe,
  clearPresetSlot,
  createEmptyPresetStack,
  reconcileManualEdit,
  resetPresetSlotToBaseline,
  setPresetSlotStrength,
  togglePresetSlotEnabled,
} from "./presetStack";
import { loadRecipes } from "./recipes";
import { useDeepLinkInstall } from "./useDeepLinkInstall";
import type {
  HealthReport,
  PresetKind,
  PresetStackState,
  PresetV2,
  WorkbenchRecipe,
} from "../types/api";

interface UsePresetV2StackOptions {
  recipe: WorkbenchRecipe;
  activeStack: PresetStackState;
  committedRecipe?: WorkbenchRecipe;
  committedStack?: PresetStackState;
  isTrialActive?: boolean;
  onSetTrialPreview?: (recipe: WorkbenchRecipe, stack: PresetStackState, label?: string) => void;
  onClearTrialPreview?: () => void;
  onCancelPrefetch: () => void;
  onCommitRecipe: (
    recipe: WorkbenchRecipe,
    label: HistoryLabel,
    coalesce?: boolean,
    nextStack?: PresetStackState,
  ) => void;
  onNotice: (message: string) => void;
}

export function usePresetV2Stack({
  recipe,
  activeStack,
  committedRecipe,
  committedStack,
  isTrialActive = false,
  onSetTrialPreview,
  onClearTrialPreview,
  onCancelPrefetch,
  onCommitRecipe,
  onNotice,
}: UsePresetV2StackOptions) {
  const [presetsV2, setPresetsV2] = useState<PresetV2[]>(FALLBACK_PRESETS_V2);
  const [libraryRoot, setLibraryRoot] = useState<string>("");
  const [activeTab, setActiveTab] = useState<PresetKind>("portrait");
  const [trialEntryId, setTrialEntryId] = useState<string | null>(null);
  const [trialEntryName, setTrialEntryName] = useState<string>("");
  const legacyMigrationRanRef = useRef(false);

  const effectiveTrialId = isTrialActive ? trialEntryId : null;

  const presetsById = useMemo(
    () => new Map(presetsV2.map((item) => [item.id, item])),
    [presetsV2],
  );

  const activeSlotSummary = useMemo(() => {
    const parts: string[] = [];
    if (activeStack.portrait) {
      parts.push(`${slotName(activeStack.portrait)}${activeStack.portrait.modified ? tr("usePresetV2Stack.fineTune") : ""}`);
    }
    if (activeStack.scene) {
      parts.push(`${slotName(activeStack.scene)}${activeStack.scene.modified ? tr("usePresetV2Stack.fineTune") : ""}`);
    }
    return parts.join(" + ");
  }, [locale(), activeStack]);

  const hydratePresetsV2 = useCallback(() => {
    void fetchPresetsV2()
      .then(async (res) => {
        setPresetsV2(res.presets);
        setLibraryRoot(res.library_root);
        if (!legacyMigrationRanRef.current) {
          legacyMigrationRanRef.current = true;
          try {
            const migratedKey = "portrait-craft.recipes.v1.migrated";
            if (!localStorage.getItem(migratedKey)) {
              const legacySaved = loadRecipes();
              if (legacySaved.length > 0) {
                const migration = await migrateLegacyPresetsV2(legacySaved);
                localStorage.setItem(migratedKey, new Date().toISOString());
                if (migration.migrated_count > 0) {
                  const refreshed = await fetchPresetsV2();
                  setPresetsV2(refreshed.presets);
                  setLibraryRoot(refreshed.library_root);
                  onNotice(tr("usePresetV2Stack.migratedLegacyPresetsToTheLocal", { migrated_count: migration.migrated_count }));
                }
              } else {
                localStorage.setItem(migratedKey, new Date().toISOString());
              }
            }
          } catch {
            // Keep legacy localStorage untouched when offline or migration fails
          }
        }
      })
      .catch(() => {
        // Retain offline fallback matrix
      });
  }, [onNotice]);

  const computeReconciledStack = useCallback(
    (prevRecipe: WorkbenchRecipe, nextRecipe: WorkbenchRecipe): PresetStackState => {
      const baseStack = isTrialActive && committedStack ? committedStack : activeStack;
      return reconcileManualEdit(prevRecipe, nextRecipe, baseStack);
    },
    [activeStack, committedStack, isTrialActive],
  );

  const clearTrialIfActive = useCallback(() => {
    if (!isTrialActive) return;
    setTrialEntryId(null);
    setTrialEntryName("");
    onClearTrialPreview?.();
  }, [isTrialActive, onClearTrialPreview]);

  const applyPresetV2 = useCallback(
    (preset: PresetV2) => {
      onCancelPrefetch();
      clearTrialIfActive();
      const baseRecipe = isTrialActive && committedRecipe ? committedRecipe : recipe;
      const baseStack = isTrialActive && committedStack ? committedStack : activeStack;
      const lookup = new Map(presetsById);
      lookup.set(preset.id, preset);
      const { recipe: nextRecipe, stack: nextStack, history: label } = applyPresetV2ToRecipe(
        baseRecipe,
        baseStack,
        preset,
        lookup,
      );
      onCommitRecipe(nextRecipe, label, false, nextStack);
    },
    [activeStack, clearTrialIfActive, committedRecipe, committedStack, isTrialActive, onCancelPrefetch, onCommitRecipe, presetsById, recipe],
  );

  const applyPresetsV2Batch = useCallback(
    (presets: PresetV2[]) => {
      if (!presets.length) return;
      onCancelPrefetch();
      clearTrialIfActive();
      let nextRecipe = isTrialActive && committedRecipe ? committedRecipe : recipe;
      let nextStack = isTrialActive && committedStack ? committedStack : activeStack;
      const lookup = new Map(presetsById);
      for (const preset of presets) lookup.set(preset.id, preset);
      let lastLabel: HistoryLabel = "";
      for (const preset of presets) {
        const res = applyPresetV2ToRecipe(nextRecipe, nextStack, preset, lookup);
        nextRecipe = res.recipe;
        nextStack = res.stack;
        lastLabel = res.history;
      }
      const label =
        presets.length > 1
          ? historyMessage("usePresetV2Stack.stackPreset", { value: presets.map((item) => presetText(item).name).join(" + ") })
          : lastLabel;
      onCommitRecipe(nextRecipe, label, false, nextStack);
    },
    [activeStack, clearTrialIfActive, committedRecipe, committedStack, isTrialActive, onCancelPrefetch, onCommitRecipe, presetsById, recipe],
  );

  const setSlotStrength = useCallback(
    (slotKind: "portrait" | "scene", strength: number) => {
      onCancelPrefetch();
      if (isTrialActive && onSetTrialPreview) {
        const { recipe: nextRecipe, stack: nextStack } = setPresetSlotStrength(
          recipe,
          activeStack,
          slotKind,
          strength,
        );
        onSetTrialPreview(nextRecipe, nextStack, trialEntryName ? tr("usePresetV2Stack.try", { trialEntryName }) : tr("useEditHistory.communityPreview"));
        return;
      }
      const { recipe: nextRecipe, stack: nextStack } = setPresetSlotStrength(
        recipe,
        activeStack,
        slotKind,
        strength,
      );
      // Use a stable label so continuous range dragging coalesces cleanly into one undo entry.
      onCommitRecipe(
        nextRecipe,
        slotKind === "portrait" ? tr("usePresetV2Stack.portraitStrength") : tr("usePresetV2Stack.sceneColorStrength"),
        true,
        nextStack,
      );
    },
    [activeStack, isTrialActive, onCancelPrefetch, onCommitRecipe, onSetTrialPreview, recipe, trialEntryName],
  );

  const toggleSlotEnabled = useCallback(
    (slotKind: "portrait" | "scene", enabled: boolean) => {
      onCancelPrefetch();
      if (isTrialActive && onSetTrialPreview) {
        const { recipe: nextRecipe, stack: nextStack } = togglePresetSlotEnabled(
          recipe,
          activeStack,
          slotKind,
          enabled,
        );
        onSetTrialPreview(nextRecipe, nextStack, trialEntryName ? tr("usePresetV2Stack.try", { trialEntryName }) : tr("useEditHistory.communityPreview"));
        return;
      }
      const { recipe: nextRecipe, stack: nextStack } = togglePresetSlotEnabled(
        recipe,
        activeStack,
        slotKind,
        enabled,
      );
      onCommitRecipe(
        nextRecipe,
        `${enabled ? tr("presetStackPanel.enable") : tr("firstRunModelSetupDialog.close")}${slotKind === "portrait" ? tr("deepLinkInstallDialog.portraitPreset") : tr("deepLinkInstallDialog.sceneColor")}`,
        false,
        nextStack,
      );
    },
    [activeStack, isTrialActive, onCancelPrefetch, onCommitRecipe, onSetTrialPreview, recipe, trialEntryName],
  );

  const resetSlot = useCallback(
    (slotKind: "portrait" | "scene") => {
      onCancelPrefetch();
      if (isTrialActive && onSetTrialPreview) {
        const { recipe: nextRecipe, stack: nextStack } = resetPresetSlotToBaseline(
          recipe,
          activeStack,
          slotKind,
        );
        onSetTrialPreview(nextRecipe, nextStack, trialEntryName ? tr("usePresetV2Stack.try", { trialEntryName }) : tr("useEditHistory.communityPreview"));
        return;
      }
      const { recipe: nextRecipe, stack: nextStack } = resetPresetSlotToBaseline(
        recipe,
        activeStack,
        slotKind,
      );
      onCommitRecipe(
        nextRecipe,
        historyMessage("usePresetV2Stack.resetToBaseline", { value: slotKind === "portrait" ? tr("deepLinkInstallDialog.portraitPreset") : tr("deepLinkInstallDialog.sceneColor") }),
        false,
        nextStack,
      );
    },
    [activeStack, isTrialActive, onCancelPrefetch, onCommitRecipe, onSetTrialPreview, recipe, trialEntryName],
  );

  const resetAllActiveSlots = useCallback((): boolean => {
    if (!activeStack.portrait && !activeStack.scene) return false;
    onCancelPrefetch();
    let nextRecipe = recipe;
    let nextStack = activeStack;
    if (nextStack.portrait) {
      const res = resetPresetSlotToBaseline(nextRecipe, nextStack, "portrait");
      nextRecipe = res.recipe;
      nextStack = res.stack;
    }
    if (nextStack.scene) {
      const res = resetPresetSlotToBaseline(nextRecipe, nextStack, "scene");
      nextRecipe = res.recipe;
      nextStack = res.stack;
    }
    if (isTrialActive && onSetTrialPreview) {
      onSetTrialPreview(nextRecipe, nextStack, trialEntryName ? tr("usePresetV2Stack.try", { trialEntryName }) : tr("useEditHistory.communityPreview"));
      return true;
    }
    onCommitRecipe(nextRecipe, tr("usePresetV2Stack.resetPresetStackToBaseline"), false, nextStack);
    return true;
  }, [activeStack, isTrialActive, onCancelPrefetch, onCommitRecipe, onSetTrialPreview, recipe, trialEntryName]);

  const clearSlot = useCallback(
    (slotKind: "portrait" | "scene") => {
      onCancelPrefetch();
      const { recipe: nextRecipe, stack: nextStack } = clearPresetSlot(
        recipe,
        activeStack,
        slotKind,
      );
      if (isTrialActive && onSetTrialPreview) {
        const baseStack = committedStack ?? createEmptyPresetStack();
        const baseRecipe = committedRecipe ?? recipe;
        const returnedToCommitted =
          JSON.stringify(nextStack) === JSON.stringify(baseStack) &&
          JSON.stringify(nextRecipe) === JSON.stringify(baseRecipe);
        if (returnedToCommitted) {
          clearTrialIfActive();
        } else {
          onSetTrialPreview(
            nextRecipe,
            nextStack,
            trialEntryName ? tr("usePresetV2Stack.try", { trialEntryName }) : tr("useEditHistory.communityPreview"),
          );
        }
        return;
      }
      onCommitRecipe(
        nextRecipe,
        historyMessage("usePresetV2Stack.clearSlot", { value: slotKind === "portrait" ? tr("deepLinkInstallDialog.portraitPreset") : tr("deepLinkInstallDialog.sceneColor") }),
        false,
        nextStack,
      );
    },
    [
      activeStack,
      clearTrialIfActive,
      committedRecipe,
      committedStack,
      isTrialActive,
      onCancelPrefetch,
      onCommitRecipe,
      onSetTrialPreview,
      recipe,
      trialEntryName,
    ],
  );

  const updatePresetsV2 = useCallback((next: PresetV2[], root?: string) => {
    setPresetsV2(next);
    if (root) setLibraryRoot(root);
  }, []);

  const startCommunityTrial = useCallback(
    (entryId: string, trialPreset: PresetV2) => {
      onCancelPrefetch();
      const baseRecipe = committedRecipe ?? recipe;
      const baseStack = committedStack ?? activeStack;
      const tempLookup = new Map(presetsById);
      tempLookup.set(trialPreset.id, trialPreset);
      const { recipe: nextRecipe, stack: nextStack } = applyPresetV2ToRecipe(
        baseRecipe,
        baseStack,
        trialPreset,
        tempLookup,
      );
      setTrialEntryId(entryId);
      setTrialEntryName(trialPreset.name);
      onSetTrialPreview?.(nextRecipe, nextStack, tr("usePresetV2Stack.try", { trialEntryName: trialPreset.name }));
    },
    [activeStack, committedRecipe, committedStack, onCancelPrefetch, onSetTrialPreview, presetsById, recipe],
  );

  const cancelCommunityTrial = useCallback(() => {
    setTrialEntryId(null);
    setTrialEntryName("");
    onClearTrialPreview?.();
  }, [onClearTrialPreview]);

  const installAndApplyCommunityPreset = useCallback(
    (installed: PresetV2) => {
      setTrialEntryId(null);
      setTrialEntryName("");
      onClearTrialPreview?.();
      setPresetsV2((prev) => {
        const merged = new Map(prev.map((item) => [item.id, item]));
        merged.set(installed.id, installed);
        return [...merged.values()];
      });
      setActiveTab(installed.kind);
      const baseRecipe = committedRecipe ?? recipe;
      const baseStack = committedStack ?? activeStack;
      const tempLookup = new Map(presetsById);
      tempLookup.set(installed.id, installed);
      const { recipe: nextRecipe, stack: nextStack, history: label } = applyPresetV2ToRecipe(
        baseRecipe,
        baseStack,
        installed,
        tempLookup,
      );
      onCommitRecipe(nextRecipe, label, false, nextStack);
    },
    [activeStack, committedRecipe, committedStack, onClearTrialPreview, onCommitRecipe, presetsById, recipe],
  );

  const deepLink = useDeepLinkInstall({
    onInstalled: installAndApplyCommunityPreset,
    onNotice,
  });

  const community = useMemo(
    () => ({
      activeTrialId: effectiveTrialId,
      activeTrialName: effectiveTrialId ? trialEntryName : "",
      onStartTrial: startCommunityTrial,
      onCancelTrial: cancelCommunityTrial,
      onInstalledPreset: installAndApplyCommunityPreset,
      onOpenInstallPreview: deepLink.openInstallPreview,
    }),
    [
      cancelCommunityTrial,
      deepLink.openInstallPreview,
      effectiveTrialId,
      installAndApplyCommunityPreset,
      startCommunityTrial,
      trialEntryName,
    ],
  );

  return {
    presetsV2,
    libraryRoot,
    activeStack,
    activeSlotSummary,
    activeTab,
    setActiveTab,
    hydratePresetsV2,
    computeReconciledStack,
    applyPresetV2,
    applyPresetsV2Batch,
    setSlotStrength,
    toggleSlotEnabled,
    resetSlot,
    resetAllActiveSlots,
    clearSlot,
    updatePresetsV2,
    community,
    deepLink,
  };
}

export function usePresetV2Thumbnails({
  mode,
  previewSource,
  health,
  healthError,
  previewCurrent,
  previewBusy,
  presetsV2,
  activeTab,
  enabled = true,
}: {
  mode: string;
  previewSource: string;
  health: HealthReport | null;
  healthError: string | null;
  previewCurrent: boolean;
  previewBusy: boolean;
  presetsV2: PresetV2[];
  activeTab: PresetKind;
  enabled?: boolean;
}): {
  classicThumbs?: Record<string, string>;
  classicLoading: boolean;
  v2Thumbs?: Record<string, string>;
} {
  const [classicByPath, setClassicByPath] = useState<Record<string, Record<string, string>>>({});
  const [classicLoading, setClassicLoading] = useState(false);
  const classicAbortRef = useRef<AbortController | null>(null);
  const [thumbsByPath, setThumbsByPath] = useState<
    Record<string, Record<string, { url: string; updatedAt: string }>>
  >({});
  const attemptedKeysRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    if (!enabled || mode !== "edit" || !health || healthError || !previewSource) {
      classicAbortRef.current?.abort();
      setClassicLoading(false);
      return;
    }
    if (classicByPath[previewSource]) {
      setClassicLoading(false);
      return;
    }
    if (!previewCurrent || previewBusy) {
      classicAbortRef.current?.abort();
      classicAbortRef.current = null;
      setClassicLoading(false);
      return;
    }

    classicAbortRef.current?.abort();
    const controller = new AbortController();
    classicAbortRef.current = controller;
    setClassicLoading(true);
    const targetPath = previewSource;
    const timer = window.setTimeout(() => {
      void fetchPresetThumbnails(targetPath, { maxEdge: 180, signal: controller.signal })
        .then((res) => {
          if (controller.signal.aborted) return;
          setClassicByPath((prev) => {
            const entries = Object.entries(prev).slice(-15);
            return { ...Object.fromEntries(entries), [targetPath]: res.thumbnails };
          });
        })
        .catch(() => {
          // Fallback gradient swatches stay displayed if thumbnail generation fails or aborts.
        })
        .finally(() => {
          if (classicAbortRef.current === controller) {
            classicAbortRef.current = null;
            setClassicLoading(false);
          }
        });
    }, 60);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
      if (classicAbortRef.current === controller) {
        classicAbortRef.current = null;
        setClassicLoading(false);
      }
    };
  }, [classicByPath, enabled, health, healthError, mode, previewBusy, previewCurrent, previewSource]);

  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!enabled || mode !== "edit" || !previewSource || !health || healthError) return;
    if (!previewCurrent || previewBusy) return;
    const existing = thumbsByPath[previewSource] ?? {};
    const targetIds = presetsV2
      .filter((item) => {
        if (item.kind !== activeTab || item.thumbnail) return false;
        if (existing[item.id]?.updatedAt === item.updated_at) return false;
        return !attemptedKeysRef.current.has(`${previewSource}::${item.id}@${item.updated_at}`);
      })
      .map((item) => item.id)
      .slice(0, 16);
    if (!targetIds.length) return;
    const targetPath = previewSource;
    const targetStamp = new Map(presetsV2.map((p) => [p.id, p.updated_at]));
    const timer = window.setTimeout(() => {
      if (!mountedRef.current) return;
      if (attemptedKeysRef.current.size > 1024) attemptedKeysRef.current.clear();
      const batchKeys = targetIds.map((id) => `${targetPath}::${id}@${targetStamp.get(id) ?? ""}`);
      for (const key of batchKeys) {
        attemptedKeysRef.current.add(key);
      }
      void fetchPresetV2Thumbnails(targetPath, targetIds, 160)
        .then((res) => {
          if (!mountedRef.current) return;
          const stamped: Record<string, { url: string; updatedAt: string }> = {};
          for (const [id, url] of Object.entries(res.thumbnails)) {
            stamped[id] = { url, updatedAt: targetStamp.get(id) ?? "" };
          }
          setThumbsByPath((prev) => {
            const merged = { ...(prev[targetPath] ?? {}), ...stamped };
            const restEntries = Object.entries(prev).filter(([path]) => path !== targetPath);
            const evicted = restEntries.slice(0, Math.max(0, restEntries.length - 11));
            for (const [evictedPath] of evicted) {
              const prefix = `${evictedPath}::`;
              for (const k of Array.from(attemptedKeysRef.current)) {
                if (k.startsWith(prefix)) attemptedKeysRef.current.delete(k);
              }
            }
            const keptEntries = restEntries.slice(-11);
            return { ...Object.fromEntries(keptEntries), [targetPath]: merged };
          });
        })
        .catch(() => {
          // Keep curated gradient swatches if thumbnail generation fails
        });
    }, 120);
    return () => {
      window.clearTimeout(timer);
    };
  }, [activeTab, enabled, health, healthError, mode, presetsV2, previewBusy, previewCurrent, previewSource, thumbsByPath]);

  const rawV2Thumbs = thumbsByPath[previewSource];
  const v2Thumbs = useMemo(() => {
    if (!rawV2Thumbs) return undefined;
    const projected: Record<string, string> = {};
    for (const [id, entry] of Object.entries(rawV2Thumbs)) {
      projected[id] = entry.url;
    }
    return projected;
  }, [rawV2Thumbs]);

  return {
    classicThumbs: classicByPath[previewSource],
    classicLoading,
    v2Thumbs,
  };
}

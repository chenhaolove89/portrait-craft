import { useEffect, useRef } from "react";
import { prefetchPreview } from "./client";
import { NeighborPrefetchScheduler } from "./previewPrefetch";

export interface UseNeighborPrefetchParams {
  enabled: boolean;
  mode: "library" | "edit" | "delivery";
  previewSource: string;
  visiblePaths: readonly string[];
  previewBusy: boolean;
  previewCurrent: boolean;
  cropMode: boolean;
  hasStagedPreview: boolean;
}

/**
 * Manage a single-concurrency, immediately preemptible ±1 filmstrip neighbor prefetch scheduler.
 */
export function useNeighborPrefetch({
  enabled,
  mode,
  previewSource,
  visiblePaths,
  previewBusy,
  previewCurrent,
  cropMode,
  hasStagedPreview,
}: UseNeighborPrefetchParams): NeighborPrefetchScheduler {
  const ref = useRef<NeighborPrefetchScheduler | null>(null);
  if (!ref.current) {
    ref.current = new NeighborPrefetchScheduler(
      (targetPath, signal) => prefetchPreview(targetPath, { signal }),
      { idleDelayMs: 280, maxWarmCache: 32 },
    );
  }
  const scheduler = ref.current;

  useEffect(() => () => {
    scheduler.cancelAll();
  }, [scheduler]);

  useEffect(() => {
    if (!enabled || !previewSource || visiblePaths.length < 2 || mode === "delivery") {
      scheduler.cancelAll();
      return;
    }
    if (mode === "edit" && (previewBusy || !previewCurrent || cropMode || hasStagedPreview)) {
      scheduler.cancelAll();
      return;
    }
    scheduler.scheduleNeighbors(visiblePaths, previewSource);
    return () => {
      scheduler.cancelAll();
    };
  }, [cropMode, enabled, hasStagedPreview, mode, previewBusy, previewCurrent, previewSource, scheduler, visiblePaths]);

  return scheduler;
}

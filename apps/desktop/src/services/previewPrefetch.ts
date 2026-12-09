import type { PreviewPrefetchResponse } from "../types/api";

export type PrefetchInvoker = (
  path: string,
  signal: AbortSignal,
) => Promise<PreviewPrefetchResponse>;

export interface PrefetchSchedulerStats {
  completed: number;
  cancelled: number;
  cacheSkipped: number;
  activePath: string | null;
  queuedCount: number;
  lastDurationMs: number | null;
}

/**
 * Resolve adjacent ±1 neighbor paths in priority order: next (idx + 1), then previous (idx - 1).
 */
export function resolveAdjacentNeighborPaths(
  paths: readonly string[],
  currentPath: string,
): string[] {
  if (!currentPath || paths.length < 2) return [];
  const idx = paths.indexOf(currentPath);
  if (idx < 0) return [];
  const neighbors: string[] = [];
  if (idx + 1 < paths.length) {
    neighbors.push(paths[idx + 1]);
  }
  if (idx - 1 >= 0) {
    neighbors.push(paths[idx - 1]);
  }
  return neighbors.filter((candidate, index) => (
    candidate !== currentPath && neighbors.indexOf(candidate) === index
  ));
}

/**
 * Low-priority, strictly single-concurrency (concurrency = 1), immediately preemptible
 * ±1 filmstrip neighbor prefetcher.
 *
 * Any foreground interaction (photo switch, slider drag, brush edit, or foreground preview)
 * calls `cancelAll()` to immediately abort in-flight prefetch requests via AbortController and
 * clear pending neighbor queues so foreground CPU/VRAM is never starved.
 */
export class NeighborPrefetchScheduler {
  private readonly invoke: PrefetchInvoker;
  private readonly idleDelayMs: number;
  private readonly maxWarmCache: number;
  private queue: string[] = [];
  private activeController: AbortController | null = null;
  private activePath: string | null = null;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private generation = 0;
  private running = false;
  private warmedSet = new Set<string>();
  private completed = 0;
  private cancelled = 0;
  private cacheSkipped = 0;
  private lastDurationMs: number | null = null;

  constructor(
    invoke: PrefetchInvoker,
    options?: {
      idleDelayMs?: number;
      maxWarmCache?: number;
    },
  ) {
    this.invoke = invoke;
    this.idleDelayMs = Math.max(0, options?.idleDelayMs ?? 280);
    this.maxWarmCache = Math.max(4, options?.maxWarmCache ?? 32);
  }

  /** Immediately abort any in-flight prefetch and discard all queued neighbor work. */
  cancelAll(): void {
    this.generation += 1;
    if (this.idleTimer !== null) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
    this.queue = [];
    if (this.activeController) {
      this.activeController.abort();
      this.activeController = null;
      this.activePath = null;
      this.cancelled += 1;
    }
    this.running = false;
  }

  /** Mark a path as already decoded/warmed (for example after a foreground render succeeds). */
  markWarmed(path: string): void {
    if (!path) return;
    if (this.warmedSet.has(path)) {
      this.warmedSet.delete(path);
    }
    this.warmedSet.add(path);
    while (this.warmedSet.size > this.maxWarmCache) {
      const oldest = this.warmedSet.values().next().value;
      if (oldest === undefined) break;
      this.warmedSet.delete(oldest);
    }
  }

  /** Invalidate warmed cache entries (e.g. after switching folder or reloading models). */
  clearCache(): void {
    this.warmedSet.clear();
  }

  isWarmed(path: string): boolean {
    return this.warmedSet.has(path);
  }

  /**
   * Schedule silent low-priority prefetch for `[idx + 1, idx - 1]` after a quiet idle window.
   * Always cancels previous pending work before queuing new neighbors.
   */
  scheduleNeighbors(paths: readonly string[], currentPath: string): string[] {
    this.cancelAll();
    const candidates = resolveAdjacentNeighborPaths(paths, currentPath);
    if (!candidates.length) return [];

    const pending: string[] = [];
    for (const candidate of candidates) {
      if (this.warmedSet.has(candidate)) {
        this.cacheSkipped += 1;
        continue;
      }
      pending.push(candidate);
    }
    if (!pending.length) return [];

    const ticket = this.generation;
    const scheduled = [...pending];
    this.queue = [...pending];

    const kick = () => {
      this.idleTimer = null;
      if (ticket !== this.generation) return;
      void this.drain(ticket);
    };

    if (this.idleDelayMs === 0) {
      kick();
    } else {
      this.idleTimer = setTimeout(kick, this.idleDelayMs);
    }
    return scheduled;
  }

  getStats(): PrefetchSchedulerStats {
    return {
      completed: this.completed,
      cancelled: this.cancelled,
      cacheSkipped: this.cacheSkipped,
      activePath: this.activePath,
      queuedCount: this.queue.length,
      lastDurationMs: this.lastDurationMs,
    };
  }

  private async drain(ticket: number): Promise<void> {
    if (this.running || ticket !== this.generation) return;
    this.running = true;
    try {
      while (ticket === this.generation && this.queue.length > 0) {
        const nextPath = this.queue.shift()!;
        if (this.warmedSet.has(nextPath)) {
          this.cacheSkipped += 1;
          continue;
        }
        const controller = new AbortController();
        this.activeController = controller;
        this.activePath = nextPath;
        try {
          const result = await this.invoke(nextPath, controller.signal);
          if (ticket !== this.generation || controller.signal.aborted) {
            return;
          }
          if (result.cancelled) {
            this.cancelled += 1;
            return;
          }
          if (result.warmed) {
            this.markWarmed(nextPath);
            this.completed += 1;
            this.lastDurationMs = result.duration_ms;
          }
        } catch (error) {
          if (controller.signal.aborted || (error instanceof Error && error.name === "AbortError")) {
            return;
          }
          // Non-fatal silent background prefetch failure: do not disturb foreground workflow.
        } finally {
          if (this.activeController === controller) {
            this.activeController = null;
            this.activePath = null;
          }
        }
      }
    } finally {
      if (ticket === this.generation) {
        this.running = false;
      }
    }
  }
}

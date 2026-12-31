import type { MobilePhotoSource } from "../types/mobile";
import type { PhotoEdits } from "./mobileProjectStore";

// Hydration and selecting another photo can produce fresh objects without any edit.
export function hasPhotoEdits(photo: MobilePhotoSource, edits: PhotoEdits): boolean {
  return (Object.keys(edits) as (keyof PhotoEdits)[]).some((key) =>
    photo[key] !== edits[key] && JSON.stringify(photo[key]) !== JSON.stringify(edits[key]),
  );
}

type PhotoWrite = () => Promise<void>;
interface Entry {
  projectId: string;
  pending?: { timer: ReturnType<typeof setTimeout>; write: PhotoWrite };
  active?: Promise<void>;
}

/** Coalesce rapid edits to one photo while letting other photos finish independently. */
export class PhotoWriteQueue {
  private readonly entries = new Map<string, Entry>();

  constructor(
    private readonly delay: number,
    private readonly onError: (projectId: string) => void,
  ) {}

  schedule(projectId: string, photoId: string, write: PhotoWrite): void {
    const key = JSON.stringify([projectId, photoId]);
    const entry = this.entries.get(key) ?? { projectId };
    if (entry.pending) clearTimeout(entry.pending.timer);
    entry.pending = { write, timer: setTimeout(() => void this.start(key, entry), this.delay) };
    this.entries.set(key, entry);
  }

  async writeNow(projectId: string, photoId: string, write: PhotoWrite): Promise<void> {
    this.schedule(projectId, photoId, write);
    const key = JSON.stringify([projectId, photoId]);
    await this.start(key, this.entries.get(key)!);
  }

  private start(key: string, entry: Entry): Promise<void> {
    if (!entry.pending) return entry.active ?? Promise.resolve();
    const { timer, write } = entry.pending;
    clearTimeout(timer);
    entry.pending = undefined;
    const active = (entry.active ?? Promise.resolve())
      .then(write)
      .catch(() => this.onError(entry.projectId))
      .finally(() => {
        if (entry.active !== active) return;
        entry.active = undefined;
        if (!entry.pending) this.entries.delete(key);
      });
    entry.active = active;
    return active;
  }

  async flush(projectId?: string): Promise<void> {
    await Promise.all(Array.from(this.entries, ([key, entry]) =>
      !projectId || projectId === entry.projectId ? this.start(key, entry) : undefined,
    ));
  }

  cancel(projectId: string, photoId?: string): void {
    for (const [key, entry] of this.entries) {
      if (entry.projectId !== projectId || (photoId && key !== JSON.stringify([projectId, photoId]))) continue;
      if (entry.pending) clearTimeout(entry.pending.timer);
      entry.pending = undefined;
      if (!entry.active) this.entries.delete(key);
    }
  }
}

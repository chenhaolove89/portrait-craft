import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createDefaultColorRecipe, createDefaultPortraitStrengths } from "../types/mobile";
import { MobileProjectStore } from "./mobileProjectStore";
import { hasPhotoEdits, PhotoWriteQueue } from "./photoWriteQueue";

const edits = {
  recipe: createDefaultColorRecipe(), strengths: createDefaultPortraitStrengths(),
  presetId: null, backendPreset: "natural_family",
};

const capture = {
  ...edits, id: "frame", name: "frame.jpg", isRaw: false, origin: "phone_local" as const,
  localFile: null, localPreviewUrl: null, remotePath: null, remoteAfterUrl: null, remoteBeforeUrl: null,
  addedAt: "2026-12-05T10:10:00.000Z",
};

describe("per-photo mobile autosave", () => {
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });

  it("does not publish a newly selected or rehydrated photo", () => {
    expect(hasPhotoEdits(capture, structuredClone(edits))).toBe(false);
    expect(hasPhotoEdits(capture, { ...edits, presetId: "golden_film" })).toBe(true);
    expect(hasPhotoEdits(capture, { ...edits, recipe: { ...edits.recipe, exposure: 0.3 } })).toBe(true);
    expect(hasPhotoEdits({ ...capture, presetId: "golden_film" }, edits)).toBe(true);
  });

  it("keeps the last change on each photo through quick switches and project reloads", async () => {
    const queue = new PhotoWriteQueue(420, vi.fn());
    const writes: string[] = [];
    const save = (name: string) => async () => { writes.push(name); };
    queue.schedule("one", "a", save("old"));
    queue.schedule("one", "b", save("b"));
    queue.schedule("two", "a", save("other"));
    queue.schedule("one", "a", save("new"));
    await queue.flush("one");
    expect(writes.sort()).toEqual(["b", "new"]);
    await vi.advanceTimersByTimeAsync(500);
    expect(writes).toEqual(["b", "new", "other"]);
  });

  it("serializes writes to one photo and lets an independent photo finish first", async () => {
    const queue = new PhotoWriteQueue(1200, vi.fn());
    const writes: string[] = [];
    let release!: () => void;
    const blocked = new Promise<void>((resolve) => { release = resolve; });
    queue.schedule("one", "a", async () => { await blocked; writes.push("first"); });
    await vi.advanceTimersByTimeAsync(1200);
    queue.schedule("one", "a", async () => { writes.push("discard"); });
    const latest = queue.writeNow("one", "a", async () => { writes.push("last"); });
    await queue.writeNow("one", "b", async () => { writes.push("b"); });
    expect(writes).toEqual(["b"]);
    release();
    await latest;
    await vi.advanceTimersByTimeAsync(1200);
    expect(writes).toEqual(["b", "first", "last"]);
  });

  it("cancels unsent drafts on deletion and does not strand writes after an error", async () => {
    const error = vi.fn();
    const queue = new PhotoWriteQueue(420, error);
    const save = vi.fn(async () => {});
    queue.schedule("one", "a", save);
    queue.schedule("two", "a", save);
    queue.cancel("two");
    queue.cancel("one", "a");
    await vi.advanceTimersByTimeAsync(420);
    expect(save).not.toHaveBeenCalled();
    await queue.writeNow("one", "a", async () => { throw new Error("offline"); });
    expect(error).toHaveBeenCalledWith("one");
    await queue.writeNow("one", "a", save);
    expect(save).toHaveBeenCalledTimes(1);
  });

  it("late uploads keep the original order and the newer edit, including its actual timestamp", async () => {
    const store = new MobileProjectStore(true);
    const project = await store.createProject("外景");
    await store.upsertProjectPhoto({ ...capture, projectId: project.id });
    const editedAt = "2026-12-05T10:11:00.000Z";
    const grade = { ...edits, presetId: "golden_film" };
    await store.savePhotoEdits(project.id, capture.id, grade, editedAt);
    const upload = { remotePath: "frame.jpg", remoteSha256: "a".repeat(64), uploadedFullRaw: true };
    expect(await store.savePhotoUpload("another", capture.id, upload)).toBeNull();
    await store.savePhotoUpload(project.id, capture.id, { ...capture, ...upload });
    expect(await store.loadProjectPhotos(project.id)).toMatchObject([
      { ...upload, ...grade, addedAt: capture.addedAt, editedAt },
    ]);
  });
});

import { describe, expect, it, vi } from "vitest";
import { WorkspaceWriter } from "./workspaceWriter";

describe("workspace autosave", () => {
  it("waits for the in-flight save and writes only the latest pending edit before leaving", async () => {
    let finish!: () => void;
    const first = new Promise<void>((resolve) => { finish = resolve; });
    const saved: number[] = [];
    const writer = new WorkspaceWriter<{ id: number }>(async ({ id }) => {
      if (id === 1) await first;
      saved.push(id);
    });
    writer.stage({ id: 1 });
    const autosave = writer.flush();
    await Promise.resolve();
    writer.stage({ id: 2 });
    writer.stage({ id: 3 });
    const leaving = writer.flush();
    await Promise.resolve();
    expect(writer.dirty).toBe(true);
    expect(saved).toEqual([]);
    finish();
    await leaving;
    expect(saved).toEqual([1, 3]);
    expect(writer.dirty).toBe(false);
    await autosave;
  });

  it("retains failed saves for retry without overwriting a newer edit", async () => {
    const save = vi.fn<(item: { id: number }) => Promise<void>>()
      .mockRejectedValueOnce(new Error("disk full"))
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValue(undefined);
    const writer = new WorkspaceWriter(save);
    writer.stage({ id: 1 });
    await expect(writer.flush()).rejects.toThrow("disk full");
    expect(writer.dirty).toBe(true);
    const retry = writer.flush();
    writer.stage({ id: 2 });
    await expect(retry).rejects.toThrow("offline");
    await writer.flush();
    expect(save.mock.calls.map(([item]) => item.id)).toEqual([1, 1, 2]);
    expect(writer.dirty).toBe(false);
  });
});

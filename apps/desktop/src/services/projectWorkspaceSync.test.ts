import { beforeEach, describe, expect, it, vi } from "vitest";
import { persistWorkspace, rebaseWorkspace } from "./projectWorkspaceSync";
import { fetchProjectWorkspace, ProjectRequestError, saveProjectWorkspace } from "./projects";
import type { ProjectWorkspacePhoto as Photo, ProjectWorkspaceState as Workspace } from "../types/project";

vi.mock("./projects", () => ({
  fetchProjectWorkspace: vi.fn(), saveProjectWorkspace: vi.fn(),
  ProjectRequestError: class extends Error {
    constructor(message: string, readonly status: number) { super(message); }
  },
}));

const photo = (path: string, exposure: number): Photo => ({
  photo_id: path, source_path: path, filename: path, origin: "mobile_upload",
  recipe: { exposure }, culling: {}, updated_at: "2026-12-20T12:00:00Z",
});
const workspace = (revision: number, ...photos: Photo[]): Workspace => ({
  project_id: "abcdef0123456789", schema_version: 1, revision, input_dir: "inbox", source_dirs: ["inbox"],
  output_dir: "", compute_mode: "local", selected_path: photos[0].source_path,
  import_scope: "files", imported_paths: photos.map((p) => p.source_path), active_recipe: photos[0].recipe,
  photos: Object.fromEntries(photos.map((p) => [p.source_path, p])), offline_paths: [], updated_at: "",
});

describe("concurrent project saves", () => {
  const a = photo("a", 0.15);
  const b = photo("b", 0.45);
  const base = workspace(1, a);
  const conflict = new ProjectRequestError("changed", 409);
  beforeEach(() => vi.resetAllMocks());

  it("keeps the merged import and phone edits on an already queued second save", async () => {
    const remote = workspace(2, { ...photo("a", 0.7), culling: { flag: "keep" } }, b);
    vi.mocked(fetchProjectWorkspace).mockResolvedValue(remote);
    const put = vi.mocked(saveProjectWorkspace).mockRejectedValueOnce(conflict)
      .mockImplementation(async (_, request) => ({ ...remote, ...request, revision: request.base_revision! + 1 }));
    const draft = (rating: number) => workspace(1, { ...a, culling: { rating, flag: "none" } });
    const first = await persistWorkspace({ editor: base, server: base, merged: false }, draft(4));
    const next = await persistWorkspace(first, draft(5));
    expect(put.mock.calls.map(([, request]) => request.base_revision)).toEqual([1, 2, 3]);
    expect(next.server.imported_paths).toEqual(["a", "b"]);
    expect(next.server.photos.b).toEqual(b);
    expect(next.server.photos.a.culling).toEqual({ rating: 5, flag: "keep" });
    expect(next.server.active_recipe).toEqual({ exposure: 0.7 });
  });

  it("retains conflicting recipes in undo history exactly once even after a relink", () => {
    const moved = { ...photo("new", 0.8), photo_id: a.photo_id };
    const local = workspace(1, photo("a", 0.4));
    const latest = workspace(2, moved, b);
    const merged = rebaseWorkspace(base, local, latest);
    expect(Object.keys(merged.photos)).toEqual(["new", "b"]);
    expect(merged.active_recipe).toEqual({ exposure: 0.4 });
    expect(merged.photos.new.history?.entries).toMatchObject([
      { recipe: { exposure: 0.8 } }, { recipe: { exposure: 0.4 } },
    ]);
    expect(merged.photos.new.history?.index).toBe(1);
    const again = rebaseWorkspace(local, local, { ...latest, ...merged });
    expect(again.photos.new.history).toEqual(merged.photos.new.history);
  });

  it("respects a restored delivery subset and clearing the last rating", () => {
    const before = workspace(1, { ...a, culling: { rating: 5 } }, b);
    const restored = { ...workspace(1, a, b), imported_paths: ["a"] };
    const result = rebaseWorkspace(before, restored, workspace(2, before.photos.a, b, photo("c", 0.1)));
    expect(result.imported_paths).toEqual(["a"]);
    expect(result.photos.a.culling).toEqual({});
    expect(Object.keys(result.photos)).toEqual(["a", "b", "c"]);
  });

  it("keeps concurrent additions visible without expanding a remote selection to its whole library", () => {
    const c = photo("c", 0.1);
    const latest = {
      ...workspace(2, a, b, photo("hidden", 0.8)), imported_paths: ["a", "b"],
      source_dirs: ["inbox", "phone"],
    };
    const local = { ...workspace(1, a, c), source_dirs: ["inbox", "card"], selected_path: "c" };
    const result = rebaseWorkspace(base, local, latest);
    expect(result.imported_paths).toEqual(["a", "b", "c"]);
    expect(result.source_dirs).toEqual(["inbox", "phone", "card"]);
    expect(result.import_scope).toBe("mixed");
    expect(result.photos.hidden).toEqual(latest.photos.hidden);
    expect(result.selected_path).toBe("c");
    expect(result.active_recipe).toEqual(c.recipe);
    const next = rebaseWorkspace(local, local, { ...latest, ...result });
    expect(next.imported_paths).toEqual(result.imported_paths);
  });

  it("does not apply stale edits to another photo occupying the same path", () => {
    const replacement = { ...photo("a", 0.9), photo_id: "replacement" };
    const local = workspace(1, { ...a, culling: { rating: 5 }, recipe: { exposure: 1 } });
    const result = rebaseWorkspace(base, local, workspace(2, replacement));
    expect(result.photos.a).toEqual(replacement);
    expect(result.imported_paths).toEqual(["a"]);
  });

  it("does not resurrect abandoned redo entries on a later autosave", () => {
    const entry = { id: "original", recipe: a.recipe };
    const redo = { id: "discarded", recipe: { exposure: 0.55 } };
    const next = { id: "new", recipe: { exposure: 0.35 } };
    const before = { ...a, history: { entries: [entry, redo], index: 0 } };
    const edit = { ...a, recipe: next.recipe, history: { entries: [entry, next], index: 1 } };
    const result = rebaseWorkspace(workspace(1, before), workspace(1, edit), workspace(2, before, b));
    expect(result.photos.a.history).toEqual(edit.history);
  });

  it("bounds conflict retries and lets the writer retain unsaved edits on failure", async () => {
    const put = vi.mocked(saveProjectWorkspace).mockRejectedValue(conflict);
    vi.mocked(fetchProjectWorkspace).mockResolvedValue(workspace(2, a, b));
    const checkpoint = { editor: base, server: base, merged: false };
    await expect(persistWorkspace(checkpoint, base)).rejects.toBe(conflict);
    expect(put).toHaveBeenCalledTimes(3);
    put.mockRejectedValue(new ProjectRequestError("offline", 0));
    await expect(persistWorkspace(checkpoint, base)).rejects.toThrow("offline");
    expect(put).toHaveBeenCalledTimes(4);
    expect(fetchProjectWorkspace).toHaveBeenCalledTimes(2);
  });
});

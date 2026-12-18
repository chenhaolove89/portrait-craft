import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { makeRecipe } from "./testFixtures";
import { appendHistory, createHistory } from "./useEditHistory";
import { loadWorkspace, resolveWorkspaceRestoreAction, selectInspectedPreview, storeWorkspace } from "./workspace";
import type { PersistedWorkspace } from "./workspace";
import { createLocalLayer } from "./local";
import { draftWriter, saveWorkbench } from "./desktopWorkspace";
import type { BrushStroke } from "../types/api";

const values = new Map<string, string>();
const start = Date.parse("2026-12-06T12:00:00.000Z");

function workspace(): PersistedWorkspace {
  const recipe = makeRecipe();
  return {
    version: 1,
    input_dir: "D:\\Photos\\Shoot",
    output_dir: "D:\\Exports\\Shoot",
    compute_mode: "local",
    preview_path: "D:\\Photos\\Shoot\\portrait.jpg",
    active_recipe: recipe,
    histories: {
      "D:\\Photos\\Shoot\\portrait.jpg": appendHistory(
        createHistory(recipe, new Date(start).toISOString()),
        makeRecipe(1.25),
        "Exposure (EV)",
        new Date(start + 1000).toISOString(),
      ),
    },
  };
}

describe("workspace persistence", () => {
  beforeEach(() => {
    values.clear();
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, value),
    });
  });

  afterEach(() => vi.unstubAllGlobals());

  it("keeps an unsaved draft when the browser runs out of storage and retries on exit", async () => {
    const storage = localStorage;
    vi.stubGlobal("localStorage", { setItem: () => { throw new Error("quota"); } });
    const draft = workspace();
    await expect(saveWorkbench(draft)).rejects.toThrow("quota");
    expect(draftWriter.dirty).toBe(true);
    vi.stubGlobal("localStorage", storage);
    await draftWriter.flush();
    expect(draftWriter.dirty).toBe(false);
    expect(loadWorkspace()?.preview_path).toEqual(draft.preview_path);
  });

  it("restores the workspace and the selected history entry", () => {
    storeWorkspace(workspace());
    const restored = loadWorkspace();
    expect(restored).not.toBeNull();
    expect(restored?.input_dir).toBe("D:\\Photos\\Shoot");
    expect(restored?.preview_path).toBe("D:\\Photos\\Shoot\\portrait.jpg");
    const history = restored?.histories["D:\\Photos\\Shoot\\portrait.jpg"];
    expect(history?.index).toBe(1);
    expect(history?.entries[history.index].recipe.adjustments.color.exposure).toBe(1.25);
    expect(restored?.active_recipe.adjustments.color.exposure).toBe(0);
  });

  it("retains per-person edits and supplies defaults for legacy recipes", () => {
    const stored = workspace();
    stored.active_recipe.face_edits = [{ face_index: 1, overrides: { dodge_burn: 0.65 } }];
    storeWorkspace(stored);
    expect(loadWorkspace()?.active_recipe.face_edits[0].overrides.dodge_burn).toBe(0.65);

    const legacy = JSON.parse(JSON.stringify(workspace())) as { active_recipe: Record<string, unknown> };
    delete legacy.active_recipe.face_edits;
    delete (legacy.active_recipe.strength_overrides as Record<string, unknown>).eye_white;
    delete (legacy.active_recipe.strength_overrides as Record<string, unknown>).eye_size;
    delete (legacy.active_recipe.strength_overrides as Record<string, unknown>).body_skin_smoothing;
    delete (legacy.active_recipe.strength_overrides as Record<string, unknown>).allow_body_reshape;
    delete (legacy.active_recipe.adjustments as Record<string, unknown>).local_adjustments;
    values.set("portrait-craft.workspace.v1", JSON.stringify(legacy));
    expect(loadWorkspace()?.active_recipe.face_edits).toEqual([]);
    expect(loadWorkspace()?.active_recipe.strength_overrides.eye_white).toBe(0);
    expect(loadWorkspace()?.active_recipe.strength_overrides.eye_size).toBe(0);
    expect(loadWorkspace()?.active_recipe.strength_overrides.body_skin_smoothing).toBe(0);
    expect(loadWorkspace()?.active_recipe.strength_overrides.allow_body_reshape).toBe(false);
    expect(loadWorkspace()?.active_recipe.adjustments.local_adjustments).toEqual([]);
  });

  it("restores substantial local brush work and trims old history before current masks", () => {
    const stored = workspace();
    const layer = createLocalLayer("mask", 0);
    const stroke = (offset: number, count: number): BrushStroke => ({
      mode: "paint", size: 0.06, feather: 0.5, flow: 0.7,
      points: Array.from({ length: count }, (_, index) => [
        Math.min(1, offset / 20 + index / 1000), index / count,
      ]),
    });
    let history = createHistory(makeRecipe(), new Date(start).toISOString());
    for (let step = 1; step <= 50; step += 1) {
      const recipe = makeRecipe();
      const current = structuredClone(layer);
      current.strokes = Array.from({ length: 12 }, (_, index) => stroke(index, 400));
      recipe.adjustments.local_adjustments = [current];
      history = appendHistory(history, recipe, `Stroke ${step}`, new Date(start + step * 1000).toISOString());
    }
    stored.histories[stored.preview_path] = history;
    const selectedEntry = history.entries.at(-1);
    const normal = storeWorkspace(stored);
    expect(normal.trimmed).toBe(false);
    expect(normal.characters).toBeLessThanOrEqual(4_500_000);
    const fullyRestored = loadWorkspace()?.histories[stored.preview_path];
    expect(fullyRestored?.entries[fullyRestored.index].recipe.adjustments.local_adjustments[0].strokes)
      .toEqual(history.entries.at(-1)?.recipe.adjustments.local_adjustments[0].strokes);

    const result = storeWorkspace(stored, 2_000_000);
    expect(result.trimmed).toBe(true);
    expect(result.characters).toBeLessThanOrEqual(2_000_000);
    expect(history.entries.at(-1)).toBe(selectedEntry);
    expect(() => storeWorkspace(stored, 1000)).toThrow(/之前的存档已保留/);
    const restored = loadWorkspace()?.histories[stored.preview_path];
    expect(restored?.entries[restored.index].recipe.adjustments.local_adjustments[0].strokes)
      .toEqual(history.entries.at(-1)?.recipe.adjustments.local_adjustments[0].strokes);
  });

  it("keeps the selected edits on every image and limits full undo histories to 24", () => {
    const stored = workspace();
    stored.histories = Object.fromEntries(Array.from({ length: 26 }, (_, image) => {
      const entries = Array.from({ length: 55 }, (__, step) => ({
        id: `${image}-${step}`,
        label: `Step ${step}`,
        created_at: new Date(start + step * 1000).toISOString(),
        recipe: makeRecipe(step / 10),
      }));
      return [`D:\\Photos\\Shoot\\${image}.jpg`, {
        entries,
        index: image === 0 || image === 25 ? 2 : 54,
        updated_at: new Date(start + image * 100_000).toISOString(),
      }];
    }));
    storeWorkspace(stored);
    const restored = loadWorkspace();
    const histories = Object.entries(restored?.histories ?? {});
    expect(histories).toHaveLength(26);
    for (const [path, history] of histories) {
      const older = path.endsWith("\\0.jpg") || path.endsWith("\\1.jpg");
      const undone = path.endsWith("\\0.jpg") || path.endsWith("\\25.jpg");
      expect(history.entries).toHaveLength(older ? 1 : 50);
      if (older) expect(history.initial_edited).toBe(true);
      expect(history.entries[history.index].label).toBe(undone ? "Step 2" : "Step 54");
    }
  });

  it("ignores malformed history entries and invalid persisted data", () => {
    const stored = workspace();
    const valid = stored.histories[stored.preview_path];
    stored.histories = {
      valid,
      malformed: {
        index: 0,
        updated_at: "2026-12-06T12:00:00.000Z",
        entries: [{ id: "bad", label: "Bad", created_at: "2026-12-06T12:00:00.000Z", recipe: { preset: "broken" } }],
      },
    } as unknown as PersistedWorkspace["histories"];
    values.set("portrait-craft.workspace.v1", JSON.stringify(stored));
    expect(Object.keys(loadWorkspace()?.histories ?? {})).toEqual(["valid"]);

    values.set("portrait-craft.workspace.v1", "{not-json");
    expect(loadWorkspace()).toBeNull();
    values.set("portrait-craft.workspace.v1", JSON.stringify({ version: 1, active_recipe: { preset: "broken" } }));
    expect(loadWorkspace()).toBeNull();
  });

  it("persists explicit multi-folder import scopes across restart and routes restore through explicit paths", () => {
    const stored: PersistedWorkspace = {
      ...workspace(),
      input_dir: "D:\\ShootA",
      preview_path: "E:\\ShootB\\two.cr3",
      import_scope: "paths",
      imported_paths: ["D:\\ShootA\\one.jpg", "E:\\ShootB\\two.cr3", "D:\\ShootA\\one.jpg"],
    };
    storeWorkspace(stored);
    const restored = loadWorkspace();
    expect(restored?.import_scope).toBe("paths");
    expect(restored?.imported_paths).toEqual(["D:\\ShootA\\one.jpg", "E:\\ShootB\\two.cr3"]);
    expect(resolveWorkspaceRestoreAction(restored)).toEqual({
      kind: "paths",
      paths: ["D:\\ShootA\\one.jpg", "E:\\ShootB\\two.cr3"],
    });

    // Empty explicit paths fall back cleanly without misrouting a folder workspace
    const brokenScope = { ...stored, import_scope: "paths" as const, imported_paths: ["  ", ""] };
    values.set("portrait-craft.workspace.v1", JSON.stringify(brokenScope));
    const fallback = loadWorkspace();
    expect(fallback?.import_scope).toBeUndefined();
    expect(fallback?.imported_paths).toBeUndefined();
    expect(resolveWorkspaceRestoreAction(fallback)).toEqual({
      kind: "folder",
      folder: "D:\\ShootA",
      recursive: false,
    });
  });
});


describe("restored tether selection", () => {
  it("preserves a restored imported capture while inspecting its original watch folder", () => {
    expect(selectInspectedPreview("D:/captures/shot-002.jpg", ["D:/camera/baseline.jpg"], true))
      .toBe("D:/captures/shot-002.jpg");
  });

  it("uses the first inspected photo when there is no one-time restore or saved photo", () => {
    expect(selectInspectedPreview("D:/old/removed.jpg", ["D:/camera/baseline.jpg"], false))
      .toBe("D:/camera/baseline.jpg");
    expect(selectInspectedPreview("", [], true)).toBe("");
  });
});

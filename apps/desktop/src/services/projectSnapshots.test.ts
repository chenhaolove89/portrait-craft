import { afterEach, describe, expect, it, vi } from "vitest";
import type { ProjectImageSnapshot, ProjectSummary, ProjectVersionSnapshot } from "../types/project";
import { prepareProjectRestore } from "./projects";
import {
  collectProjectImages,
  inspectionFromSnapshot,
  mergeProjectCulling,
  mergeProjectHistories,
  projectForFolder,
  snapshotRestoreScope,
} from "./projectSnapshots";
import { createHistory } from "./useEditHistory";
import { makeRecipe } from "./testFixtures";

function image(recipe = makeRecipe(0.7)): ProjectImageSnapshot {
  return {
    source_path: "D:\\Photos\\one.jpg", filename: "one.jpg",
    source_size_bytes: 100, source_sha256: "a".repeat(64),
    rating: 5, flag: "keep", color_label: "red", comment: "保留自然肤质", recipe,
  };
}

function snapshot(images = [image()]): ProjectVersionSnapshot {
  return {
    schema_version: 1, version_id: "b".repeat(16), project_id: "c".repeat(16), version: 2,
    project_name: "夏日人像", note: "客户意见前", created_at: "2026-12-06T12:00:00Z",
    input_dir: "D:\\Photos", output_dir: "D:\\Exports", compute_mode: "local",
    selected_path: "D:\\Photos\\one.jpg", images,
  };
}

afterEach(() => vi.unstubAllGlobals());

describe("project version snapshots", () => {
  it("captures each inspected image's recipe and culling without unrelated histories", () => {
    const edited = makeRecipe(0.8);
    edited.adjustments.local_adjustments = [{
      id: "face", name: "面部", visible: true, opacity: 1,
      adjustments: { exposure: 0.3, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0 },
      strokes: [{ mode: "paint", size: 0.1, feather: 0.5, flow: 0.8, points: [[0.2, 0.4]] }],
    }];
    const imported = "D:\\Capture\\new.arw";
    const result = collectProjectImages({
      images: [{ path: "D:\\Photos\\one.jpg" }, { path: "D:\\Photos\\two.jpg" }],
      previewPath: imported,
      histories: {
        "D:\\Photos\\one.jpg": createHistory(edited),
        "D:\\Other\\old.jpg": createHistory(makeRecipe(-2)),
      },
      fallbackRecipe: makeRecipe(0.25),
      culling: {
        "D:\\Photos\\one.jpg": { rating: 5, flag: "keep", color_label: "green", comment: "客户意见", updated_at: "now" },
        "D:\\Photos\\two.jpg": { rating: 4, flag: "none", color_label: "blue", updated_at: "now" },
      },
    });
    expect(result.map((item) => item.source_path)).toEqual([
      "D:\\Photos\\one.jpg", "D:\\Photos\\two.jpg", imported,
    ]);
    expect(result[0].recipe.adjustments.color.exposure).toBe(0.8);
    expect(result[0].recipe.adjustments.local_adjustments[0].strokes[0].points).toEqual([[0.2, 0.4]]);
    expect(result[0].color_label).toBe("green");
    expect(result[0].comment).toBe("客户意见");
    expect(result[1].recipe.adjustments.color.exposure).toBe(0.25);
    expect(result[1].rating).toBe(4);
    expect(result[1].color_label).toBe("blue");
    expect(result[2].color_label).toBe("none");
    expect(result[2].comment).toBe("");
  });

  it("restores only the snapshot's images and preserves unrelated project state", () => {
    const second = image(makeRecipe(-0.4));
    second.source_path = "D:\\Photos\\two.ARW";
    second.filename = "two.ARW";
    second.rating = 0;
    second.flag = "none";
    second.color_label = "purple";
    second.comment = "";
    const saved = snapshot([image(), second]);
    const histories = mergeProjectHistories({ "D:\\Other\\old.jpg": createHistory(makeRecipe(1)) }, saved);
    expect(Object.keys(histories)).toEqual(["D:\\Other\\old.jpg", image().source_path, second.source_path]);
    expect(histories[image().source_path].entries).toHaveLength(1);
    expect(histories[image().source_path].entries[0].recipe.adjustments.color.exposure).toBe(0.7);
    const culling = mergeProjectCulling({
      [image().source_path]: { rating: 1, flag: "reject", updated_at: "old" },
      "D:\\Other\\old.jpg": { rating: 3, flag: "keep", updated_at: "old" },
    }, saved);
    expect(culling["D:\\Other\\old.jpg"].rating).toBe(3);
    expect(culling[image().source_path]).toMatchObject({ rating: 5, flag: "keep", color_label: "red", comment: "保留自然肤质" });
    expect(culling[second.source_path]).toMatchObject({ rating: 0, flag: "none", color_label: "purple" });
    const inspection = inspectionFromSnapshot(saved, {
      folder: "D:\\Photos", exists: true, total_files: 3, supported_images: 3,
      raw_count: 1, raster_count: 2,
      images: [
        { path: image().source_path, filename: "one.jpg", is_raw: false },
        { path: "D:\\Photos\\not-in-version.jpg", filename: "not-in-version.jpg", is_raw: false },
      ], warnings: [],
    });
    expect(inspection.images.map((item) => item.path)).toEqual([image().source_path, second.source_path]);
    expect(inspection.raw_count).toBe(1);
    expect(projectForFolder([], "D:\\Photos")).toBeNull();
  });

  it("matches Windows project paths and sends an encoded restore request", async () => {
    const saved = snapshot();
    const project: ProjectSummary = {
      project_id: saved.project_id,
      project_name: saved.project_name,
      input_dir: saved.input_dir,
      created_at: saved.created_at,
      updated_at: saved.created_at,
      versions: [],
    };
    expect(projectForFolder([project], "d:/photos/")).toBe(project);
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) });
    vi.stubGlobal("fetch", fetchMock);
    await prepareProjectRestore("project id", "version/id");
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8765/projects/project%20id/versions/version%2Fid/restore",
      { method: "POST", headers: { "Content-Type": "application/json" } },
    );
  });

  it("restores an explicit path scope from snapshot images so multi-folder and scoped batches match", () => {
    const crossA = { ...image(), source_path: "D:\\ShootA\\one.jpg", filename: "one.jpg" };
    const crossB = { ...image(makeRecipe(-0.2)), source_path: "E:\\ShootB\\two.cr3", filename: "two.cr3" };
    const crossDup = { ...image(), source_path: "d:/shoota/one.jpg", filename: "one.jpg" };
    const restored = snapshot([crossA, crossB, crossDup]);
    restored.input_dir = "D:\\ShootA";

    expect(snapshotRestoreScope(restored)).toEqual({
      importScope: "paths",
      importedPaths: ["D:\\ShootA\\one.jpg", "E:\\ShootB\\two.cr3"],
    });
    expect(snapshotRestoreScope(snapshot([]))).toEqual({
      importScope: "folder",
      importedPaths: [],
    });
  });
});

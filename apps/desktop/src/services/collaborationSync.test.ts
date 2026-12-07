import { describe, expect, it } from "vitest";
import type { CollaborationUser, SharedImage, SourceFingerprint } from "../types/collaboration";
import {
  appendRemoteHistory,
  createSharedImageId,
  createSharedImageUpdate,
  localImageContent,
  matchSharedSources,
  normalizeSharedImage,
  planSharedImage,
  sameImageContent,
  sharedImageContent,
  type SharedImageState,
} from "./collaborationSync";
import { createHistory, jumpHistory } from "./useEditHistory";
import { makeRecipe } from "./testFixtures";

const actor: CollaborationUser = {
  user_id: "a".repeat(32), username: "editor", display_name: "修图师乙", is_admin: false,
};

function image(revision = 1, exposure = 0.5, source = "a"): SharedImage {
  return {
    image_id: "b".repeat(32), filename: "portrait.jpg",
    source_sha256: source.repeat(64), source_size_bytes: 1234,
    original_available: false,
    recipe: makeRecipe(exposure), rating: 0, flag: "none", comment: "",
    revision, updated_by: actor, updated_at: `2026-12-06T12:00:0${Math.min(revision, 9)}Z`,
  };
}

function source(filename = "portrait.jpg", hash = "a"): SourceFingerprint {
  return {
    source_path: `D:\\Photos\\${filename}`, filename,
    source_sha256: hash.repeat(64), source_size_bytes: 1234,
  };
}

describe("collaboration source matching and normalized content", () => {
  it("matches original hashes and only uses filenames to resolve duplicate bytes", () => {
    const second = { ...image(1, 0, "b"), image_id: "c".repeat(32), filename: "second.jpg" };
    expect(matchSharedSources([image(), second], [
      source("copy.jpg"), source("portrait.jpg"), source("second.jpg", "b"),
    ])).toEqual({
      [image().image_id]: "D:\\Photos\\portrait.jpg",
      [second.image_id]: "D:\\Photos\\second.jpg",
    });
    expect(matchSharedSources([image()], [source("copy.jpg"), source("other.jpg")])).toEqual({});
    expect(matchSharedSources([image()], [{ ...source(), source_size_bytes: 999 }])).toEqual({});
    expect(matchSharedSources([image()], [source("different-name.jpg")])).toEqual({
      [image().image_id]: "D:\\Photos\\different-name.jpg",
    });
  });

  it("normalizes recipes and defaults selection before comparing versions", () => {
    const remote = image();
    const legacy = structuredClone(remote) as unknown as { recipe: { adjustments: { local_adjustments?: unknown } } };
    delete legacy.recipe.adjustments.local_adjustments;
    const normalized = normalizeSharedImage(legacy as unknown as SharedImage);
    expect(normalized.recipe.adjustments.local_adjustments).toEqual([]);
    expect(sameImageContent(
      localImageContent(makeRecipe(0.5), {}, "D:\\Photos\\portrait.jpg"),
      sharedImageContent(remote),
    )).toBe(true);
    expect(sharedImageContent(remote)).toMatchObject({ rating: 0, flag: "none", comment: "" });
  });

  it("keeps local color references out of shared updates and preserves them when receiving edits", () => {
    const path = source().source_path;
    const recipe = makeRecipe(0.5);
    recipe.color_match = {
      reference_path: "D:/PrivateShots/reference.jpg", strength: 0.7,
      histogram_match: false, protect_skin: true, method: "reinhard",
    };
    const local = localImageContent(recipe, {}, path);
    expect(createSharedImageUpdate({ fingerprint: source(), local }).recipe.color_match).toBeNull();
    const remote = image(2, 0.7);
    const history = appendRemoteHistory({ [path]: createHistory(recipe) }, path, remote)[path];
    expect(history.entries[history.index]?.recipe.color_match).toEqual(recipe.color_match);
    expect(history.entries[history.index]?.recipe.adjustments.color.exposure).toBe(0.7);
  });
});

describe("collaboration save and conflict planning", () => {
  it("creates a UUID photo ID with base revision zero and complete local edits", () => {
    const recipe = makeRecipe(0.8);
    recipe.adjustments.local_adjustments = [{
      id: "face", name: "面部", visible: true, opacity: 1,
      adjustments: { exposure: 0.3, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0 },
      strokes: [{ mode: "paint", size: 0.1, feather: 0.5, flow: 0.7, points: [[0.2, 0.4]] }],
    }];
    const local = localImageContent(recipe, {
      [source().source_path]: { rating: 5, flag: "keep", comment: "保留肤质", updated_at: "now" },
    }, source().source_path);
    const update = createSharedImageUpdate({ fingerprint: source(), local });
    expect(update.imageId).toMatch(/^[a-f0-9]{32}$/);
    expect(update.imageId).not.toBe(createSharedImageId());
    expect(update.base_revision).toBe(0);
    expect(update.recipe.adjustments.local_adjustments[0].strokes[0].points).toEqual([[0.2, 0.4]]);
    expect(update).toMatchObject({ rating: 5, flag: "keep", comment: "保留肤质" });
    const uploaded = createSharedImageUpdate({
      fingerprint: source(), local, originalUploadId: "e".repeat(32),
    });
    expect(uploaded.original_upload_id).toBe("e".repeat(32));
    expect(uploaded.source_sha256).toBe(source().source_sha256);
    expect(() => createSharedImageUpdate({
      base: image(), fingerprint: source("portrait.jpg", "f"), local,
    })).toThrow("原图字节已变化");
    expect(createSharedImageUpdate({ base: image(), fingerprint: source(), local, forceRevision: 4 }).base_revision).toBe(4);
  });

  it("advances a clean base and appends remote work without losing local undo", () => {
    const original = image();
    const updated = image(2, 1.2);
    const path = source().source_path;
    const local = localImageContent(makeRecipe(0.5), {}, path);
    const plan = planSharedImage({ base: original, server: original, localPath: path }, updated, path, local);
    expect(plan.apply).toBe(true);
    expect(plan.state.base?.revision).toBe(2);
    expect(plan.state.pending).toBeUndefined();
    const localHistory = createHistory(makeRecipe(-0.3), "2026-12-06T10:00:00Z");
    const withLocal = { ...localHistory, entries: [...localHistory.entries, {
      id: "local", label: "Local adjustment", created_at: "2026-12-06T11:00:00Z", recipe: makeRecipe(0.5),
    }], index: 1 };
    const merged = appendRemoteHistory({ [path]: withLocal, "D:\\Other.jpg": createHistory(makeRecipe()) }, path, updated);
    expect(merged[path].entries.map((entry) => entry.label)).toEqual([
      "Initial state", "Local adjustment", "协作更新 · 修图师乙",
    ]);
    expect(merged[path].entries).toHaveLength(3);
    expect(jumpHistory(merged[path], 1).entries[1].recipe.adjustments.color.exposure).toBe(0.5);
    expect(merged["D:\\Other.jpg"]).toBeDefined();
  });

  it("never overwrites local edits or invents a library entry for a missing original", () => {
    const base = image();
    const updated = image(2, 1.2);
    const path = source().source_path;
    const dirty = localImageContent(makeRecipe(-0.7), {}, path);
    const conflict = planSharedImage({ base, server: base, localPath: path }, updated, path, dirty);
    expect(conflict.apply).toBe(false);
    expect(conflict.state.base?.revision).toBe(1);
    expect(conflict.state.server?.revision).toBe(2);
    expect(conflict.state.pending).toEqual({ image: updated, reason: "local_changes" });
    const missing = planSharedImage({}, updated, undefined, undefined);
    expect(missing.apply).toBe(false);
    expect(missing.state.localPath).toBeUndefined();
    expect(missing.state.pending?.reason).toBe("missing_original");
  });

  it("requires an explicit accept for divergent work and ignores stale events", () => {
    const base = image();
    const remote = image(2, 1.2);
    const path = source().source_path;
    const current: SharedImageState = {
      base, server: remote, localPath: path,
      pending: { image: remote, reason: "local_changes" },
    };
    const stillDirty = planSharedImage(current, remote, path, localImageContent(makeRecipe(-0.7), {}, path));
    expect(stillDirty.apply).toBe(false);
    expect(stillDirty.state.pending?.reason).toBe("local_changes");
    const accepted = planSharedImage(current, remote, path, sharedImageContent(remote));
    expect(accepted.state.base?.revision).toBe(2);
    expect(accepted.state.pending).toBeUndefined();
    const stale = planSharedImage(accepted.state, image(1, -3), path, sharedImageContent(remote));
    expect(stale.state.server?.revision).toBe(2);
    expect(stale.apply).toBe(false);
  });
});

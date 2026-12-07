import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  filterLibrary,
  getCulling,
  loadCulling,
  storeCulling,
  updateCulling,
} from "./culling";

const first = "D:\\Photos\\Shoot\\first.jpg";
const second = "D:\\Photos\\Shoot\\second.arw";
const third = "D:\\Photos\\Shoot\\third.png";
const images = [{ path: first }, { path: second }, { path: third }];

describe("photo culling", () => {
  beforeEach(() => {
    const values = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, value),
    });
  });

  afterEach(() => vi.unstubAllGlobals());

  it("updates one image immutably and clears neutral metadata", () => {
    const rated = updateCulling({}, first, { rating: 4 }, "2026-12-06T12:00:00.000Z");
    const kept = updateCulling(rated, second, { flag: "keep" }, "2026-12-06T12:01:00.000Z");
    expect(getCulling(kept, first)).toEqual({
      rating: 4,
      flag: "none",
      updated_at: "2026-12-06T12:00:00.000Z",
    });
    expect(getCulling(kept, second).flag).toBe("keep");
    expect(getCulling(kept, third).rating).toBe(0);
    expect(rated[second]).toBeUndefined();

    expect(updateCulling(kept, first, { rating: 0 })[first]).toBeUndefined();
    expect(updateCulling(kept, second, { flag: "none" })[second]).toBeUndefined();
    expect(updateCulling(kept, "", { rating: 5 })).toBe(kept);
  });

  it("filters ratings and keep/reject decisions without changing source images", () => {
    let state = updateCulling({}, first, { rating: 5, flag: "keep" });
    state = updateCulling(state, second, { rating: 3, flag: "reject" });
    expect(filterLibrary(images, state, "all")).toHaveLength(3);
    expect(filterLibrary(images, state, "unrated")).toEqual([{ path: third }]);
    expect(filterLibrary(images, state, "keep")).toEqual([{ path: first }]);
    expect(filterLibrary(images, state, "reject")).toEqual([{ path: second }]);
    expect(filterLibrary(images, state, "fourPlus")).toEqual([{ path: first }]);
    expect(filterLibrary(images, state, "five")).toEqual([{ path: first }]);
    expect(images).toHaveLength(3);
  });

  it("persists metadata by full image path and discards malformed entries", () => {
    let state = updateCulling({}, first, { rating: 4 });
    state = updateCulling(state, second, { flag: "keep" });
    storeCulling(state);
    expect(loadCulling()).toEqual(state);

    localStorage.setItem("portrait-craft.culling.v1", JSON.stringify({
      version: 1,
      images: {
        valid: { rating: 5, flag: "reject", updated_at: "now" },
        badRating: { rating: 9, flag: "keep" },
        badFlag: { rating: 3, flag: "delete" },
        neutral: { rating: 0, flag: "none" },
      },
    }));
    expect(loadCulling()).toEqual({ valid: { rating: 5, flag: "reject", updated_at: "now" } });
    localStorage.setItem("portrait-craft.culling.v1", "not-json");
    expect(loadCulling()).toEqual({});
  });
});

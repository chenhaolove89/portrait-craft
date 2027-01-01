import { afterEach, describe, expect, it, vi } from "vitest";
import {
  initialReviewDraft,
  loadReviewDraft,
  reviewClientId,
  storeReviewDraft,
} from "./reviewDrafts";
import { fetchPublicReview } from "./reviewShares";
import type { ReviewPublicGallery } from "../types/review";

function memoryStorage(): Storage {
  const values = new Map<string, string>();
  return {
    get length() { return values.size; },
    clear: () => values.clear(),
    getItem: (key) => values.get(key) ?? null,
    key: (index) => [...values.keys()][index] ?? null,
    removeItem: (key) => values.delete(key),
    setItem: (key, value) => values.set(key, value),
  };
}

function gallery(): ReviewPublicGallery {
  return {
    title: "Wedding", expires_at: "2026-12-13T10:00:00Z", submission: null,
    images: [{ image_id: "a".repeat(16), filename: "one.jpg", photographer_rating: 3,
      photographer_flag: "keep", width: 800, height: 1000, preview_url: "/public/one" }],
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("customer review drafts", () => {
  it("keeps one client identity per share and restores only that client's draft", () => {
    const storage = memoryStorage();
    vi.spyOn(crypto, "randomUUID").mockReturnValue("12345678-1234-1234-1234-123456789012");
    const id = reviewClientId("share-token", storage);
    expect(id).toBe("12345678123412341234123456789012");
    expect(reviewClientId("share-token", storage)).toBe(id);
    const draft = initialReviewDraft(gallery());
    draft.clientName = "陈女士";
    draft.selections["a".repeat(16)] = { image_id: "a".repeat(16), rating: 5, flag: "keep", comment: "保留自然肤质" };
    storeReviewDraft("share-token", id, draft, storage);
    expect(loadReviewDraft("share-token", id, gallery(), storage)).toEqual(draft);
    expect(loadReviewDraft("share-token", "another-client-123", gallery(), storage)).toEqual(initialReviewDraft(gallery()));
  });

  it("rejects stale image ids and malformed versions", () => {
    const storage = memoryStorage();
    const id = "12345678123412341234123456789012";
    storeReviewDraft("share-token", id, { clientName: "A", baseVersion: 0,
      selections: { wrong: { image_id: "wrong", rating: 5, flag: "keep", comment: "" } } }, storage);
    expect(loadReviewDraft("share-token", id, gallery(), storage)).toEqual(initialReviewDraft(gallery()));
    const draft = initialReviewDraft(gallery());
    storeReviewDraft("share-token", id, { ...draft, baseVersion: Number.POSITIVE_INFINITY }, storage);
    expect(loadReviewDraft("share-token", id, gallery(), storage).baseVersion).toBe(0);
  });

  it("uses same-origin public requests rather than a device-local backend address", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => gallery() });
    vi.stubGlobal("fetch", fetchMock);
    await fetchPublicReview("safe-token", "client-1234567890");
    expect(fetchMock).toHaveBeenCalledWith(
      "/public/shares/safe-token?client_id=client-1234567890",
      { headers: { "Accept-Language": "zh-CN", "Content-Type": "application/json" } },
    );
  });
});

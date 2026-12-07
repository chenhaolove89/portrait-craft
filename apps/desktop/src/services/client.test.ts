import { describe, expect, it, vi } from "vitest";
import {
  fetchPresetThumbnails,
  inspectSessionIdentities,
  waitForNativeBackendReady,
} from "./client";

describe("waitForNativeBackendReady", () => {
  it("polls until a managed autostarted backend becomes reachable", async () => {
    const checkStatus = vi
      .fn()
      .mockResolvedValueOnce({ auto_started: true, managed_running: true, reachable: false })
      .mockResolvedValueOnce({ auto_started: true, managed_running: true, reachable: true })
      .mockResolvedValueOnce({ auto_started: true, managed_running: true, reachable: true });
    const checkHealth = vi
      .fn()
      .mockResolvedValueOnce(false)
      .mockResolvedValueOnce(true);

    const ready = await waitForNativeBackendReady({
      timeoutMs: 1000,
      pollIntervalMs: 5,
      checkStatus,
      checkHealth,
    });

    expect(ready).toBe(true);
    expect(checkStatus).toHaveBeenCalledTimes(3);
    expect(checkHealth).toHaveBeenCalledTimes(2);
  });

  it("stops immediately when no managed backend is starting", async () => {
    const checkStatus = vi.fn().mockResolvedValue({
      auto_started: false,
      managed_running: false,
      reachable: false,
    });

    const ready = await waitForNativeBackendReady({
      timeoutMs: 500,
      pollIntervalMs: 5,
      checkStatus,
    });

    expect(ready).toBe(false);
    expect(checkStatus).toHaveBeenCalledTimes(1);
  });
});

describe("preset thumbnails and session identities API client", () => {
  it("posts preset thumbnail and identity clustering requests to the backend", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          input_path: "D:/shoot/a.jpg",
          thumbnails: { commercial_portrait: "data:image/jpeg;base64,AAAA" },
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          photos: [{ input_path: "D:/shoot/a.jpg", path: "D:/shoot/a.jpg", faces: [] }],
          clusters: [],
        }),
      });
    vi.stubGlobal("fetch", fetchMock);

    const thumbs = await fetchPresetThumbnails("D:/shoot/a.jpg", { maxEdge: 180 });
    expect(thumbs.thumbnails.commercial_portrait).toContain("data:image/jpeg");
    expect(fetchMock.mock.calls[0][0]).toMatch(/\/presets\/thumbnails$/);

    const ids = await inspectSessionIdentities(["D:/shoot/a.jpg"]);
    expect(ids.photos).toHaveLength(1);
    expect(fetchMock.mock.calls[1][0]).toMatch(/\/session\/identities$/);

    vi.unstubAllGlobals();
  });
});

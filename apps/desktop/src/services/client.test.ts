import { describe, expect, it, vi } from "vitest";
import {
  fetchPresetThumbnails,
  inspectSessionIdentities,
  inspectSessionIdentitiesForSync,
  MAX_SESSION_IDENTITY_PATHS,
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

  it("chunks session identity inspection to stay within the 500-path API bound", async () => {
    const sourcePath = "D:/shoot/source.jpg";
    const targets = Array.from({ length: 502 }, (_, i) => `D:/shoot/t_${i}.jpg`);
    const calls: string[][] = [];

    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const payload = JSON.parse(String(init?.body ?? "{}")) as { paths: string[] };
      calls.push(payload.paths);
      const chunkIndex = calls.length - 1;
      return {
        ok: true,
        json: async () => ({
          photos: payload.paths.map((p) => ({
            input_path: p,
            path: p,
            faces: [
              {
                face_index: 0,
                person_id: chunkIndex === 0 ? "person_a" : "person_reordered",
                person_label: chunkIndex === 0 ? "人物 A" : "人物 Z",
                similarity: 0.96,
                l_med: 68,
                ita_deg: 55,
                box: { face_index: 0, x: 0.2, y: 0.2, width: 0.2, height: 0.2 },
              },
            ],
          })),
          clusters: [],
        }),
      };
    });
    vi.stubGlobal("fetch", fetchMock);

    const byPath = await inspectSessionIdentitiesForSync(sourcePath, targets);
    expect(calls).toHaveLength(2);
    expect(calls[0]).toHaveLength(MAX_SESSION_IDENTITY_PATHS);
    expect(calls[1]).toHaveLength(4); // [sourcePath, t_499, t_500, t_501]
    expect(byPath[sourcePath][0].person_id).toBe("person_a");
    expect(byPath[targets[501]][0].person_id).toBe("person_a");

    vi.unstubAllGlobals();
  });
});

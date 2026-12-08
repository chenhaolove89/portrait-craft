import { describe, expect, it, vi } from "vitest";
import {
  analyzeCulling,
  applyCullingStrategy,
  fetchPresetThumbnails,
  getEyeCropUrl,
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

  it("analyzes culling with async progress, applies strategy, and builds eye-crop URLs", async () => {
    const progressUpdates: number[] = [];
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          job_id: "job_cull_1",
          status: "running",
          completed: 1,
          total: 2,
          current_file: "a.jpg",
          error: null,
          report: null,
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          job_id: "job_cull_1",
          status: "completed",
          completed: 2,
          total: 2,
          current_file: null,
          error: null,
          report: {
            target: "D:/shoot",
            photos: [],
            groups: [],
            summary: {
              total_photos: 2,
              burst_groups: 1,
              recommended_keep: 1,
              recommended_reject: 1,
              closed_eye_count: 1,
              blurry_count: 0,
              avg_score: 72,
            },
            duration_ms: 120,
          },
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          strategy: "best_per_burst",
          updated: { "D:/shoot/a.jpg": { flag: "keep", rating: 5 } },
          previous_snapshot: { "D:/shoot/a.jpg": { flag: "none", rating: 0 } },
          applied_count: 1,
          kept_count: 1,
          rejected_count: 0,
        }),
      });
    vi.stubGlobal("fetch", fetchMock);

    const report = await analyzeCulling({
      paths: ["D:/shoot/a.jpg", "D:/shoot/b.jpg"],
      onProgress: (p) => progressUpdates.push(p.completed),
    });
    expect(report.summary.total_photos).toBe(2);
    expect(progressUpdates).toEqual([1, 2]);
    expect(fetchMock.mock.calls[0][0]).toMatch(/\/api\/culling\/analyze$/);
    expect(fetchMock.mock.calls[1][0]).toMatch(/\/api\/culling\/jobs\/job_cull_1$/);

    const applied = await applyCullingStrategy({
      paths: ["D:/shoot/a.jpg"],
      strategy: "best_per_burst",
    });
    expect(applied.kept_count).toBe(1);
    expect(fetchMock.mock.calls[2][0]).toMatch(/\/api\/culling\/apply$/);

    const cropUrl = getEyeCropUrl("D:/shoot/a.jpg", [0.2, 0.3, 0.15, 0.08], 320);
    expect(cropUrl).toContain("/api/culling/eye-crop?");
    expect(cropUrl).toContain("max_edge=320");
    expect(cropUrl).toContain("x=0.2");

    vi.unstubAllGlobals();
  });
});

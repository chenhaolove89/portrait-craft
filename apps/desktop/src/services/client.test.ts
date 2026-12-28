import { describe, expect, it, vi } from "vitest";
import {
  __setNativeSessionBindingForTests,
  ApiHttpError,
  analyzeCulling,
  applyCullingStrategy,
  connectJobWebSocket,
  downloadHaldClutBlob,
  exportPresetPackV2,
  fetchPresetThumbnails,
  getEyeCropUrl,
  importCommercialPresetsV2,
  importPresetPackV2,
  inspectSessionIdentities,
  inspectSessionIdentitiesForSync,
  MAX_CULL_APPLY_BATCH,
  MAX_SESSION_IDENTITY_PATHS,
  swapBurstOpenEyes,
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
      starting: false,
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

  it("keeps waiting while restarting an existing backend and ignores stale reachability", async () => {
    const checkStatus = vi
      .fn()
      .mockResolvedValueOnce({ auto_started: true, managed_running: false, starting: true, reachable: true })
      .mockResolvedValueOnce({ auto_started: true, managed_running: false, starting: true, reachable: false })
      .mockResolvedValueOnce({ auto_started: true, managed_running: true, starting: false, reachable: false })
      .mockResolvedValueOnce({ auto_started: true, managed_running: true, starting: false, reachable: true });
    const checkHealth = vi.fn().mockResolvedValueOnce(true);

    const ready = await waitForNativeBackendReady({
      timeoutMs: 1000,
      pollIntervalMs: 5,
      checkStatus,
      checkHealth,
    });

    expect(ready).toBe(true);
    expect(checkStatus).toHaveBeenCalledTimes(4);
    expect(checkHealth).toHaveBeenCalledTimes(1);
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

  it("ignores request-local identities that collide with IDs from a previous chunk", async () => {
    const source = "source.jpg";
    const targets = Array.from({ length: MAX_SESSION_IDENTITY_PATHS + 1 }, (_, i) => i + ".jpg");
    const photo = (path: string, person_id: string) => ({
      path, faces: [{ face_index: 0, person_id, person_label: person_id }],
    });
    const reply = (photos: unknown[]) => ({ ok: true, json: async () => ({ photos, clusters: [] }) });
    vi.stubGlobal("fetch", vi.fn()
      .mockResolvedValueOnce(reply([photo(source, "a")]))
      .mockResolvedValueOnce(reply([photo(source, "b"), photo("499.jpg", "a"), photo("500.jpg", "b")]))
      .mockResolvedValueOnce(reply([photo("other.jpg", "a")])));
    try {
      const result = await inspectSessionIdentitiesForSync(source, targets);
      expect(result["499.jpg"]).toEqual([]);
      expect(result["500.jpg"][0].person_id).toEqual("a");
      const missing = await inspectSessionIdentitiesForSync(source, ["other.jpg"]);
      expect(missing[source]).toEqual([]);
      expect(missing["other.jpg"]).toEqual([]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("skips ambiguous faces and changed detections before normalizing identities across chunks", async () => {
    const source = "source.jpg";
    const targets = Array.from({ length: MAX_SESSION_IDENTITY_PATHS }, (_, i) => i + ".jpg");
    const face = (face_index: number, person_id: string, x: number) => ({
      face_index, person_id, person_label: person_id, box: { x, y: 0.2, width: 0.15, height: 0.2 },
    });
    const a = face(0, "a", 0.2);
    const b = face(1, "b", 0.6);
    const reply = (sourceFaces: typeof a[], path: string, faces: typeof a[]) => ({
      ok: true, json: async () => ({ photos: [{ path: source, faces: sourceFaces }, { path, faces }] }),
    });
    for (const changed of [
      [a, { ...b, person_id: "a" }], [a, { ...b, face_index: 0 }], [a],
      [{ ...a, box: b.box }, { ...b, box: a.box }],
    ]) {
      vi.stubGlobal("fetch", vi.fn()
        .mockResolvedValueOnce(reply([a, b], "0.jpg", [a, face(0, "other", 0.8)]))
        .mockResolvedValueOnce(reply(changed, "499.jpg", [a, b])));
      try {
        const result = await inspectSessionIdentitiesForSync(source, targets);
        expect(result["0.jpg"]).toEqual([]);
        expect(result["499.jpg"]).toEqual([]);
      } finally {
        vi.unstubAllGlobals();
      }
    }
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

  it("supports folder-wide culling analysis and chunks >2000 apply requests seamlessly", async () => {
    const applyBatches: number[] = [];
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/api/culling/analyze")) {
        const body = JSON.parse(String(init?.body ?? "{}")) as { folder?: string; recursive?: boolean };
        expect(body.folder).toBe("D:/mega_shoot");
        expect(body.recursive).toBe(true);
        return {
          ok: true,
          json: async () => ({
            target: "D:/mega_shoot",
            photos: [],
            groups: [],
            summary: {
              total_photos: 2500,
              burst_groups: 500,
              recommended_keep: 500,
              recommended_reject: 200,
              closed_eye_count: 50,
              blurry_count: 20,
              avg_score: 78,
            },
            duration_ms: 900,
          }),
        };
      }
      const payload = JSON.parse(String(init?.body ?? "{}")) as {
        analyses: Array<{ path: string }>;
        current_culling?: Record<string, { flag: string; rating: number }>;
      };
      applyBatches.push(payload.analyses.length);
      const updated = Object.fromEntries(
        payload.analyses.map((a) => [a.path, { flag: "keep", rating: 4 }]),
      );
      const previous_snapshot = Object.fromEntries(
        payload.analyses.map((a) => [a.path, { flag: "none", rating: 0 }]),
      );
      return {
        ok: true,
        json: async () => ({
          strategy: "best_per_burst",
          updated,
          previous_snapshot,
          applied_count: payload.analyses.length,
          kept_count: payload.analyses.length,
          rejected_count: 0,
        }),
      };
    });
    vi.stubGlobal("fetch", fetchMock);

    const folderReport = await analyzeCulling({ folder: "D:/mega_shoot", recursive: true });
    expect(folderReport.summary.total_photos).toBe(2500);

    const hugeAnalyses = Array.from({ length: MAX_CULL_APPLY_BATCH + 5 }, (_, idx) => ({
      path: `D:/mega_shoot/IMG_${idx}.jpg`,
      filename: `IMG_${idx}.jpg`,
      is_raw: false,
      width: 1200,
      height: 800,
      captured_at: null,
      overall_score: 84,
      eye_open_score: 90,
      focus_score: 85,
      expression_score: 80,
      exposure_composition_score: 88,
      face_count: 1,
      closed_eye_faces: [],
      blurry_eye_faces: [],
      awkward_mouth_faces: [],
      has_closed_eye: false,
      has_blurry_eye: false,
      has_awkward_mouth: false,
      burst_group_id: `g_${idx}`,
      burst_rank: 1,
      burst_role: "recommended_best" as const,
      recommended_flag: "keep" as const,
      recommended_rating: 4,
      recommendation_reason: "",
      tags: [],
      faces: [],
      cached: false,
      duration_ms: 1,
    }));

    const merged = await applyCullingStrategy({
      analyses: hugeAnalyses,
      strategy: "best_per_burst",
      currentCulling: Object.fromEntries(
        hugeAnalyses.map((item) => [item.path, { flag: "none", rating: 0 }]),
      ),
    });
    expect(applyBatches).toEqual([MAX_CULL_APPLY_BATCH, 5]);
    expect(merged.applied_count).toBe(MAX_CULL_APPLY_BATCH + 5);
    expect(Object.keys(merged.updated)).toHaveLength(MAX_CULL_APPLY_BATCH + 5);

    vi.unstubAllGlobals();
  });

  it("routes preset upload/download through requestResponse without bogus JSON Content-Type and extracts clean error detail", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, init });
      if (url.endsWith("/api/presets/v2/export-pack")) {
        return new Response(new Uint8Array([80, 75, 3, 4]), { status: 200 });
      }
      if (url.endsWith("/api/presets/v2/import-pack")) {
        return new Response(JSON.stringify({ detail: "无效 ZIP 预设包" }), {
          status: 422,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/presets/v2/import")) {
        return new Response(
          JSON.stringify({ imported: [], skipped: [], warnings: [], errors: [], total_files: 1 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/presets/v2/migration/hald-clut")) {
        return new Response(new Uint8Array([137, 80, 78, 71]), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const exported = await exportPresetPackV2(["p1"], "pack");
    expect(exported.size).toBe(4);
    expect((calls[0].init?.headers as Record<string, string>)["Content-Type"]).toBe("application/json");

    await expect(importPresetPackV2(new ArrayBuffer(8))).rejects.toThrow(ApiHttpError);
    try {
      await importPresetPackV2(new ArrayBuffer(8));
    } catch (err) {
      expect(err).toBeInstanceOf(ApiHttpError);
      expect((err as ApiHttpError).message).toBe("无效 ZIP 预设包");
      expect((err as ApiHttpError).message).not.toContain('{"detail"');
    }
    expect((calls[1].init?.headers as Record<string, string>)["Content-Type"]).toBe("application/zip");

    const file = new File(["x"], "warm.xmp", { type: "application/xml" });
    await importCommercialPresetsV2([file]);
    expect((calls[3].init?.headers as Record<string, string>)["Content-Type"]).toBeUndefined();

    const hald = await downloadHaldClutBlob(6, true);
    expect(hald.size).toBe(4);

    vi.unstubAllGlobals();
  });

  it("forwards AbortSignal in swapBurstOpenEyes", async () => {
    let seenSignal: AbortSignal | null | undefined;
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      seenSignal = init?.signal;
      return new Response(
        JSON.stringify({
          ok: true,
          target_path: "a.jpg",
          output_path: "a_open.jpg",
          swapped_faces: 1,
          skipped_faces: 0,
          message: "ok",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const controller = new AbortController();
    await swapBurstOpenEyes(
      { target_path: "a.jpg", donor_paths: ["b.jpg"], output_dir: null },
      controller.signal,
    );
    expect(seenSignal).toBe(controller.signal);

    vi.unstubAllGlobals();
  });

  it("rebuilds WebSocket URL with updated nativeSessionToken on connectJobWebSocket reconnect", () => {
    vi.useFakeTimers();
    const urls: string[] = [];
    const sockets: Array<{ onclose: (() => void) | null; close: () => void }> = [];
    class FakeWebSocket {
      onmessage: ((event: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      constructor(url: string) {
        urls.push(url);
        sockets.push(this);
      }
      close() {}
    }
    vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);
    __setNativeSessionBindingForTests("http://127.0.0.1:8765", "token_old_012345678901234567890123");

    const handle = connectJobWebSocket("job_token_refresh", vi.fn(), vi.fn());
    expect(urls).toHaveLength(1);
    expect(urls[0]).toContain("admin_token=token_old_012345678901234567890123");

    // Rotate session token before reconnect fires
    __setNativeSessionBindingForTests("http://127.0.0.1:8765", "token_new_012345678901234567890123");
    sockets[0].onclose?.();
    vi.advanceTimersByTime(650);

    expect(urls).toHaveLength(2);
    expect(urls[1]).toContain("admin_token=token_new_012345678901234567890123");

    handle.close();
    __setNativeSessionBindingForTests(undefined, undefined);
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });
});

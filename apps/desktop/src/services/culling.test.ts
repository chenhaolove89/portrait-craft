import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BurstGroup, PhotoCullAnalysis } from "../types/api";
import {
  applyAiDecisions,
  buildEffectiveCullView,
  EMPTY_MANUAL_OVERRIDES,
  filterLibrary,
  getCulling,
  loadCulling,
  mergePathsIntoBurstGroup,
  mergeUndoSnapshot,
  reconcilePendingAiDecisions,
  resolveBurstCompareCandidates,
  resolveBurstCompareSelection,
  resolveCullAnalyzeTarget,
  resolveVisibleLibraryTarget,
  restoreCullingSnapshot,
  splitPathFromBurstGroup,
  storeCulling,
  toCullingDecisionSnapshots,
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

  it("filters AI smart-cull flags, resolves compare candidates, and restores apply snapshots", () => {
    const mkAnalysis = (
      path: string,
      overrides: Partial<PhotoCullAnalysis>,
    ): PhotoCullAnalysis => ({
      path,
      filename: path.split("\\").pop() ?? path,
      is_raw: false,
      width: 1200,
      height: 800,
      captured_at: null,
      overall_score: 85,
      eye_open_score: 92,
      focus_score: 88,
      expression_score: 76,
      exposure_composition_score: 90,
      face_count: 1,
      closed_eye_faces: [],
      blurry_eye_faces: [],
      awkward_mouth_faces: [],
      has_closed_eye: false,
      has_blurry_eye: false,
      has_awkward_mouth: false,
      burst_group_id: "burst_1",
      burst_rank: 1,
      burst_role: "recommended_best",
      recommended_flag: "keep",
      recommended_rating: 5,
      recommendation_reason: "最佳",
      tags: ["全员睁眼"],
      faces: [],
      cached: false,
      duration_ms: 10,
      ...overrides,
    });

    const aiByPath: Record<string, PhotoCullAnalysis> = {
      [first]: mkAnalysis(first, { burst_rank: 1, burst_role: "recommended_best", recommended_flag: "keep" }),
      [second]: mkAnalysis(second, {
        burst_rank: 2,
        burst_role: "reject_candidate",
        recommended_flag: "reject",
        has_closed_eye: true,
        closed_eye_faces: [0],
      }),
      [third]: mkAnalysis(third, {
        burst_group_id: "burst_2",
        burst_rank: 1,
        burst_role: "reject_candidate",
        recommended_flag: "reject",
        has_blurry_eye: true,
        blurry_eye_faces: [0],
      }),
    };
    const groups: BurstGroup[] = [
      {
        group_id: "burst_1",
        label: "连拍组 #1",
        photo_paths: [first, second],
        best_path: first,
        backup_paths: [],
        reject_paths: [second],
        reason: "组内最佳",
        avg_score: 70,
        is_burst: true,
      },
    ];

    expect(filterLibrary(images, {}, "ai_keep", aiByPath)).toEqual([{ path: first }]);
    expect(filterLibrary(images, {}, "ai_closed_eye", aiByPath)).toEqual([{ path: second }]);
    expect(filterLibrary(images, {}, "ai_blurry", aiByPath)).toEqual([{ path: third }]);
    expect(filterLibrary(images, {}, "ai_reject", aiByPath)).toEqual([{ path: second }, { path: third }]);

    expect(resolveBurstCompareCandidates(images, second, groups, aiByPath, 4)).toEqual([
      { path: first },
      { path: second },
    ]);

    const initial = updateCulling({}, first, { rating: 3, flag: "none" });
    const prevSnapshot = toCullingDecisionSnapshots(initial, [first, second]);
    const applied = applyAiDecisions(initial, {
      [first]: { flag: "keep", rating: 5 },
      [second]: { flag: "reject", rating: 1 },
    });
    expect(getCulling(applied, first)).toMatchObject({ flag: "keep", rating: 5 });
    expect(getCulling(applied, second)).toMatchObject({ flag: "reject", rating: 1 });

    const undone = restoreCullingSnapshot(applied, prevSnapshot);
    expect(getCulling(undone, first)).toMatchObject({ flag: "none", rating: 3 });
    expect(getCulling(undone, second)).toMatchObject({ flag: "none", rating: 0 });
  });

  it("supports full manual takeover: color labels, forced best override, dismiss AI tags, merge and split bursts", () => {
    let state = updateCulling({}, first, { color_label: "red" }, "2026-12-07T00:00:00.000Z");
    state = updateCulling(state, second, { color_label: "purple" }, "2026-12-07T00:00:00.000Z");
    expect(filterLibrary(images, state, "color_red")).toEqual([{ path: first }]);
    expect(filterLibrary(images, state, "color_purple")).toEqual([{ path: second }]);

    storeCulling(state);
    expect(loadCulling()[first].color_label).toBe("red");
    const cleared = updateCulling(state, first, { color_label: "none" });
    expect(cleared[first]).toBeUndefined();

    const baseGroups: BurstGroup[] = [
      {
        group_id: "burst_1",
        label: "连拍组 #1",
        photo_paths: [first, second],
        best_path: first,
        backup_paths: [second],
        reject_paths: [],
        reason: "AI 冠军",
        avg_score: 82,
        is_burst: true,
      },
      {
        group_id: "burst_2",
        label: "单拍 #2",
        photo_paths: [third],
        best_path: third,
        backup_paths: [],
        reject_paths: [],
        reason: "单拍",
        avg_score: 75,
        is_burst: false,
      },
    ];
    const baseAi: Record<string, PhotoCullAnalysis> = {
      [first]: {
        path: first, filename: "first.jpg", is_raw: false, width: 1000, height: 800, captured_at: null,
        overall_score: 88, eye_open_score: 95, focus_score: 88, expression_score: 80, exposure_composition_score: 90,
        face_count: 1, closed_eye_faces: [], blurry_eye_faces: [], awkward_mouth_faces: [],
        has_closed_eye: false, has_blurry_eye: false, has_awkward_mouth: false,
        burst_group_id: "burst_1", burst_rank: 1, burst_role: "recommended_best",
        recommended_flag: "keep", recommended_rating: 5, recommendation_reason: "AI",
        tags: ["全员睁眼"], faces: [], cached: false, duration_ms: 5,
      },
      [second]: {
        path: second, filename: "second.arw", is_raw: true, width: 1000, height: 800, captured_at: null,
        overall_score: 48, eye_open_score: 12, focus_score: 80, expression_score: 70, exposure_composition_score: 90,
        face_count: 1, closed_eye_faces: [0], blurry_eye_faces: [], awkward_mouth_faces: [],
        has_closed_eye: true, has_blurry_eye: false, has_awkward_mouth: false,
        burst_group_id: "burst_1", burst_rank: 2, burst_role: "reject_candidate",
        recommended_flag: "reject", recommended_rating: 1, recommendation_reason: "闭眼",
        tags: ["人物1闭眼"], faces: [], cached: false, duration_ms: 5,
      },
    };

    const libImgs = [
      { path: first, filename: "first.jpg" },
      { path: second, filename: "second.arw" },
      { path: third, filename: "third.png" },
    ];

    // Manual override: force second as best & dismiss AI warnings on second
    const overridden = buildEffectiveCullView(libImgs, baseGroups, baseAi, {
      ...EMPTY_MANUAL_OVERRIDES,
      forcedBestByGroup: { burst_1: second },
      dismissedAiPaths: { [second]: true },
    });
    expect(overridden.groups[0].best_path).toBe(second);
    expect(overridden.aiByPath[second].burst_role).toBe("recommended_best");
    expect(overridden.aiByPath[second].has_closed_eye).toBe(false);
    expect(overridden.manualBestPaths.has(second)).toBe(true);
    expect(overridden.dismissedPaths.has(second)).toBe(true);
    expect(overridden.aiByPath[first].burst_role).toBe("backup");

    // Dismissing AI tags on an unmarked reject_candidate removes it from ai_reject filter and demotes burst_role
    const dismissedReject = buildEffectiveCullView(libImgs, baseGroups, baseAi, {
      ...EMPTY_MANUAL_OVERRIDES,
      dismissedAiPaths: { [second]: true },
    });
    expect(dismissedReject.aiByPath[second].burst_role).toBe("backup");
    expect(dismissedReject.aiByPath[second].recommended_flag).toBe("none");
    expect(filterLibrary(libImgs, {}, "ai_reject", dismissedReject.aiByPath)).toEqual([]);

    // Merging two champions leaves exactly one recommended_best in the merged group
    const twoChampionsAi: Record<string, PhotoCullAnalysis> = {
      [first]: { ...baseAi[first], burst_group_id: "g1", burst_role: "recommended_best" },
      [third]: { ...baseAi[first], path: third, filename: "third.png", overall_score: 79, burst_group_id: "g2", burst_role: "recommended_best" },
      [second]: { ...baseAi[second], burst_group_id: "g1", burst_role: "backup", has_closed_eye: false, overall_score: 82 },
    };
    const twoChampGroups: BurstGroup[] = [
      { group_id: "g1", label: "组1", photo_paths: [first, second], best_path: first, backup_paths: [second], reject_paths: [], reason: "", avg_score: 85, is_burst: true },
      { group_id: "g2", label: "组2", photo_paths: [third], best_path: third, backup_paths: [], reject_paths: [], reason: "", avg_score: 79, is_burst: false },
    ];
    const mergedChamps = mergePathsIntoBurstGroup(libImgs, twoChampGroups, twoChampionsAi, new Set([first, third]));
    const mergedView = buildEffectiveCullView(libImgs, baseGroups, twoChampionsAi, {
      ...EMPTY_MANUAL_OVERRIDES,
      customGroups: mergedChamps,
    });
    expect(mergedView.aiByPath[first].burst_role).toBe("recommended_best");
    expect(mergedView.aiByPath[third].burst_role).toBe("backup");
    expect(mergedView.aiByPath[third].recommended_flag).toBe("none");

    // Splitting a healthy backup out promotes it to singleton recommended_best
    const splitBackupGroups = splitPathFromBurstGroup(libImgs, twoChampGroups, twoChampionsAi, second);
    const splitView = buildEffectiveCullView(libImgs, baseGroups, twoChampionsAi, {
      ...EMPTY_MANUAL_OVERRIDES,
      customGroups: splitBackupGroups,
    });
    expect(splitView.aiByPath[second].burst_role).toBe("recommended_best");
    expect(splitView.aiByPath[second].recommended_flag).toBe("keep");

    // Manual merge [second, third] into one burst group, then split third out
    const merged = mergePathsIntoBurstGroup(libImgs, baseGroups, baseAi, new Set([second, third]));
    const customBurst = merged.find((g) => g.photo_paths.length === 2);
    expect(customBurst?.photo_paths).toEqual([second, third]);
    expect(merged.some((g) => g.photo_paths.length === 1 && g.photo_paths[0] === first)).toBe(true);

    const split = splitPathFromBurstGroup(libImgs, merged, baseAi, third);
    expect(split.every((g) => g.photo_paths.length === 1)).toBe(true);
  });

  it("propagates manual_best flag, slides 4-slot compare window to active photo, and preserves undo snapshot on repeat apply", () => {
    const baseGroups: BurstGroup[] = [
      {
        group_id: "burst_long",
        label: "6张连拍组",
        photo_paths: ["p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg", "p5.jpg", "p6.jpg"],
        best_path: "p1.jpg",
        backup_paths: ["p2.jpg", "p3.jpg", "p4.jpg", "p5.jpg"],
        reject_paths: ["p6.jpg"],
        reason: "AI 冠军",
        avg_score: 80,
        is_burst: true,
      },
    ];
    const mkAnalysis = (path: string, hasClosed = false): PhotoCullAnalysis => ({
      path,
      filename: path,
      is_raw: false,
      width: 1200,
      height: 800,
      captured_at: null,
      overall_score: hasClosed ? 42 : 85,
      eye_open_score: hasClosed ? 10 : 92,
      focus_score: 86,
      expression_score: 82,
      exposure_composition_score: 88,
      face_count: 1,
      closed_eye_faces: hasClosed ? [0] : [],
      blurry_eye_faces: [],
      awkward_mouth_faces: [],
      has_closed_eye: hasClosed,
      has_blurry_eye: false,
      has_awkward_mouth: false,
      burst_group_id: "burst_long",
      burst_rank: hasClosed ? 6 : 1,
      burst_role: hasClosed ? "reject_candidate" : (path === "p1.jpg" ? "recommended_best" : "backup"),
      recommended_flag: path === "p1.jpg" ? "keep" : (hasClosed ? "reject" : "none"),
      recommended_rating: path === "p1.jpg" ? 5 : 3,
      recommendation_reason: "",
      tags: [],
      faces: [],
      cached: false,
      duration_ms: 4,
    });
    const longImages = ["p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg", "p5.jpg", "p6.jpg"].map((path) => ({ path, filename: path }));
    const longAi: Record<string, PhotoCullAnalysis> = {
      "p1.jpg": mkAnalysis("p1.jpg", false),
      "p2.jpg": mkAnalysis("p2.jpg", false),
      "p3.jpg": mkAnalysis("p3.jpg", false),
      "p4.jpg": mkAnalysis("p4.jpg", false),
      "p5.jpg": mkAnalysis("p5.jpg", false),
      "p6.jpg": mkAnalysis("p6.jpg", true),
    };

    // 1. Forced manual best on a blink photo carries manual_best=true and demotes others cleanly
    const overridden = buildEffectiveCullView(longImages, baseGroups, longAi, {
      ...EMPTY_MANUAL_OVERRIDES,
      forcedBestByGroup: { burst_long: "p6.jpg" },
    });
    expect(overridden.aiByPath["p6.jpg"].manual_best).toBe(true);
    expect(overridden.aiByPath["p6.jpg"].burst_role).toBe("recommended_best");
    expect(overridden.aiByPath["p1.jpg"].manual_best).toBe(false);
    expect(overridden.aiByPath["p1.jpg"].burst_role).toBe("backup");

    // 2. Compare window always includes active 5th / 6th photo when burst > 4 shots
    expect(
      resolveBurstCompareCandidates(longImages, "p2.jpg", overridden.groups, overridden.aiByPath, 4).map((x) => x.path),
    ).toEqual(["p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg"]);
    expect(
      resolveBurstCompareCandidates(longImages, "p5.jpg", overridden.groups, overridden.aiByPath, 4).map((x) => x.path),
    ).toEqual(["p2.jpg", "p3.jpg", "p4.jpg", "p5.jpg"]);
    expect(
      resolveBurstCompareCandidates(longImages, "p6.jpg", overridden.groups, overridden.aiByPath, 4).map((x) => x.path),
    ).toEqual(["p3.jpg", "p4.jpg", "p5.jpg", "p6.jpg"]);

    // 3. Repeated or incremental AI apply never wipes or overwrites original undo snapshot
    const snap1 = mergeUndoSnapshot(null, {
      "p1.jpg": { flag: "none", rating: 0 },
      "p2.jpg": { flag: "none", rating: 0 },
    });
    const snapRepeatEmpty = mergeUndoSnapshot(snap1, {});
    expect(snapRepeatEmpty).toEqual(snap1);

    const snapIncremental = mergeUndoSnapshot(snapRepeatEmpty, {
      "p1.jpg": { flag: "keep", rating: 5 },
      "p3.jpg": { flag: "none", rating: 2 },
    });
    expect(snapIncremental).toEqual({
      "p1.jpg": { flag: "none", rating: 0 },
      "p2.jpg": { flag: "none", rating: 0 },
      "p3.jpg": { flag: "none", rating: 2 },
    });

    // 4. Keyboard targeting restricts marking to visible paths and drops stale project analyses
    expect(resolveVisibleLibraryTarget("p1.jpg", ["p2.jpg", "p3.jpg"])).toBe("p2.jpg");
    expect(resolveVisibleLibraryTarget("p2.jpg", ["p2.jpg", "p3.jpg"])).toBe("p2.jpg");
    expect(resolveVisibleLibraryTarget("p1.jpg", [])).toBe("");

    const projectBView = buildEffectiveCullView(
      [{ path: third, filename: "third.png" }],
      overridden.groups,
      overridden.aiByPath,
      { ...EMPTY_MANUAL_OVERRIDES, forcedBestByGroup: { burst_long: "p6.jpg" } },
    );
    expect(projectBView.groups).toEqual([]);
    expect(Object.keys(projectBView.aiByPath)).toEqual([]);

    // 5. Concurrent manual edits made while applyCullingStrategy is in flight are preserved
    const submitted = toCullingDecisionSnapshots(
      updateCulling({}, "p2.jpg", { flag: "none", rating: 0 }),
      ["p1.jpg", "p2.jpg"],
    );
    const latestAfterUserEditedP1 = updateCulling({}, "p1.jpg", { flag: "reject", rating: 1 });
    const reconciled = reconcilePendingAiDecisions(
      latestAfterUserEditedP1,
      submitted,
      {
        "p1.jpg": { flag: "keep", rating: 5 },
        "p2.jpg": { flag: "keep", rating: 4 },
      },
      {
        "p1.jpg": { flag: "none", rating: 0 },
        "p2.jpg": { flag: "none", rating: 0 },
      },
    );
    expect(reconciled.skippedConcurrentCount).toBe(1);
    expect(reconciled.safeUpdates).toEqual({ "p2.jpg": { flag: "keep", rating: 4 } });
    expect(reconciled.safePrevious).toEqual({ "p2.jpg": { flag: "none", rating: 0 } });

    // 6. Culling analysis target prefers the active inspection folder (e.g. after tether redirect)
    expect(
      resolveCullAnalyzeTarget({
        importScope: "folder",
        inspectionFolder: "D:\\Tether\\SessionB",
        inputDir: "D:\\Imports\\ShootA",
        recursive: false,
        paths: ["D:\\Tether\\SessionB\\cap_1.jpg"],
      }),
    ).toEqual({ folder: "D:\\Tether\\SessionB", recursive: false });
    expect(
      resolveCullAnalyzeTarget({
        importScope: "paths",
        inspectionFolder: "D:\\Imports\\ShootA",
        inputDir: "D:\\Imports\\ShootA",
        recursive: true,
        paths: ["D:\\Imports\\ShootA\\one.jpg"],
      }),
    ).toEqual({ paths: ["D:\\Imports\\ShootA\\one.jpg"] });

    // 7. Filtered burst compare selection picks a visible group member when champion is excluded
    expect(resolveBurstCompareSelection("b1.jpg", ["b2.jpg", "b3.jpg"])).toBe("b2.jpg");
    expect(resolveBurstCompareSelection("b1.jpg", ["b1.jpg", "b2.jpg"])).toBe("b1.jpg");

    // 8. Restored snapshots constrain analysis to paths and pruned groups promote top visible candidate
    expect(
      resolveCullAnalyzeTarget({
        importScope: "folder",
        inspectionFolder: "D:\\ShootA",
        inputDir: "D:\\ShootA",
        recursive: false,
        paths: ["D:\\ShootA\\one.jpg"],
        constrainToPaths: true,
      }),
    ).toEqual({ paths: ["D:\\ShootA\\one.jpg"] });

    const prunedView = buildEffectiveCullView(
      [{ path: "p2.jpg", filename: "p2.jpg" }, { path: "p3.jpg", filename: "p3.jpg" }],
      baseGroups,
      {
        "p1.jpg": { ...mkAnalysis("p1.jpg", false), overall_score: 92, burst_role: "recommended_best", recommended_flag: "keep" },
        "p2.jpg": { ...mkAnalysis("p2.jpg", false), overall_score: 84, burst_role: "backup", recommended_flag: "none" },
        "p3.jpg": { ...mkAnalysis("p3.jpg", false), overall_score: 88, burst_role: "backup", recommended_flag: "none" },
      },
      EMPTY_MANUAL_OVERRIDES,
    );
    expect(prunedView.groups[0].best_path).toBe("p3.jpg");
    expect(prunedView.aiByPath["p3.jpg"].burst_role).toBe("recommended_best");
    expect(prunedView.aiByPath["p3.jpg"].recommended_flag).toBe("keep");

    // 9. Splitting or moving a burst's champion out re-ranks healthy replacement over closed-eye photo
    const abcImages = [
      { path: "a_champ.jpg", filename: "a_champ.jpg" },
      { path: "b_blink.jpg", filename: "b_blink.jpg" },
      { path: "c_backup.jpg", filename: "c_backup.jpg" },
      { path: "d_other.jpg", filename: "d_other.jpg" },
    ];
    const abcGroups: BurstGroup[] = [
      {
        group_id: "g_abc",
        label: "3张连拍",
        photo_paths: ["a_champ.jpg", "b_blink.jpg", "c_backup.jpg"],
        best_path: "a_champ.jpg",
        backup_paths: ["c_backup.jpg"],
        reject_paths: ["b_blink.jpg"],
        reason: "",
        avg_score: 72,
        is_burst: true,
      },
      {
        group_id: "g_d",
        label: "单拍",
        photo_paths: ["d_other.jpg"],
        best_path: "d_other.jpg",
        backup_paths: [],
        reject_paths: [],
        reason: "",
        avg_score: 78,
        is_burst: false,
      },
    ];
    const abcAi: Record<string, PhotoCullAnalysis> = {
      "a_champ.jpg": { ...mkAnalysis("a_champ.jpg", false), overall_score: 92, burst_group_id: "g_abc", burst_role: "recommended_best", recommended_flag: "keep" },
      "b_blink.jpg": { ...mkAnalysis("b_blink.jpg", true), overall_score: 48, burst_group_id: "g_abc", burst_role: "reject_candidate", recommended_flag: "reject" },
      "c_backup.jpg": { ...mkAnalysis("c_backup.jpg", false), overall_score: 84, burst_group_id: "g_abc", burst_role: "backup", recommended_flag: "none" },
      "d_other.jpg": { ...mkAnalysis("d_other.jpg", false), overall_score: 78, burst_group_id: "g_d", burst_role: "recommended_best", recommended_flag: "keep" },
    };

    const afterSplitChamp = splitPathFromBurstGroup(abcImages, abcGroups, abcAi, "a_champ.jpg");
    const splitView = buildEffectiveCullView(abcImages, abcGroups, abcAi, {
      ...EMPTY_MANUAL_OVERRIDES,
      customGroups: afterSplitChamp,
    });
    const remainingBurst = splitView.groups.find((g) => g.group_id === "g_abc");
    expect(remainingBurst?.best_path).toBe("c_backup.jpg");
    expect(splitView.aiByPath["c_backup.jpg"].burst_role).toBe("recommended_best");
    expect(splitView.aiByPath["b_blink.jpg"].burst_role).toBe("reject_candidate");

    const afterMoveChamp = mergePathsIntoBurstGroup(abcImages, abcGroups, abcAi, new Set(["a_champ.jpg", "d_other.jpg"]));
    const movedLeftover = afterMoveChamp.find((g) => g.group_id === "g_abc");
    expect(movedLeftover?.best_path).toBe("c_backup.jpg");

    // 10. Batch applyAiDecisions / restoreCullingSnapshot runs in O(N) without per-entry state copies
    const initialLabeled = updateCulling({}, "D:\\Bulk\\photo_0.jpg", { color_label: "red", comment: "keep raw" });
    const bulkUpdates: Record<string, { flag: "keep" | "reject"; rating: number }> = {};
    const bulkRestore: Record<string, { flag: "none"; rating: number }> = {};
    for (let i = 0; i < 5000; i += 1) {
      const p = `D:\\Bulk\\photo_${i}.jpg`;
      bulkUpdates[p] = { flag: i % 2 === 0 ? "keep" : "reject", rating: i % 2 === 0 ? 5 : 1 };
      bulkRestore[p] = { flag: "none", rating: 0 };
    }
    const t0 = performance.now();
    const bulkApplied = applyAiDecisions(initialLabeled, bulkUpdates, "2026-12-08T00:00:00.000Z");
    const bulkUndone = restoreCullingSnapshot(bulkApplied, bulkRestore, "2026-12-08T00:01:00.000Z");
    const elapsedMs = performance.now() - t0;

    expect(elapsedMs).toBeLessThan(1000);
    expect(bulkApplied["D:\\Bulk\\photo_0.jpg"]).toMatchObject({
      flag: "keep",
      rating: 5,
      color_label: "red",
      comment: "keep raw",
    });
    expect(bulkUndone["D:\\Bulk\\photo_0.jpg"]).toMatchObject({
      flag: "none",
      rating: 0,
      color_label: "red",
      comment: "keep raw",
    });
    expect(bulkUndone["D:\\Bulk\\photo_1.jpg"]).toBeUndefined();
  });
});

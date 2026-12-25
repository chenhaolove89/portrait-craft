import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ShortcutsDialog } from "./ShortcutsDialog";
import { buildBatchItemsFromImages } from "../services/delivery";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import { toFramedPointUnclamped } from "../services/framing";
import { applyPresetV2ToRecipe, createEmptyPresetStack } from "../services/presetStack";
import { projectWorkspaceToAppInitialState } from "../services/projectWorkspaceAdapter";
import { fromPreset } from "../services/recipes";
import { createVirtualCopy, loadVirtualCopies, saveVirtualCopies } from "../services/virtualCopies";
import { computeDarkroomGpuDelta } from "../services/webglDarkroom";
import { parseWorkspace, resolveWorkspaceRestoreAction } from "../services/workspace";
import type { FolderInspection, Framing, PresetV2 } from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

function makePhoto(path: string): FolderInspection["images"][number] {
  return {
    path,
    filename: path.split("/").pop() ?? path,
    is_raw: false,
  };
}

describe("Strict Audit Round 4 regression tests", () => {
  const originalLocalStorage = globalThis.localStorage;

  afterEach(() => {
    Object.defineProperty(globalThis, "localStorage", {
      value: originalLocalStorage,
      configurable: true,
      writable: true,
    });
  });

  it("preserves combo child_safe protection even when combo_refs.portrait_id points to a non-child-safe portrait preset", () => {
    const baseRecipe = fromPreset(FALLBACK_PRESETS[0]);
    const adultPortrait = FALLBACK_PRESETS_V2.find(
      (preset) => preset.kind === "portrait" && !preset.child_safe,
    )!;
    const scenePreset = FALLBACK_PRESETS_V2.find((preset) => preset.kind === "scene")!;
    const lookup = new Map<string, PresetV2>([
      [adultPortrait.id, adultPortrait],
      [scenePreset.id, scenePreset],
    ]);

    const childSafeCombo: PresetV2 = {
      schema: "portrait-craft.preset",
      version: 2,
      id: "user:combo:child_safe_guarded",
      kind: "combo",
      name: "护童组合测试",
      category: "护童",
      tags: [],
      description: "",
      builtin: false,
      favorite: false,
      author: { name: "QA" },
      origin: { source: "native" },
      scopes: [...adultPortrait.scopes, ...scenePreset.scopes],
      default_strength: 1,
      child_safe: true,
      payload: { strengths: {}, adjustments: {} },
      combo_refs: {
        portrait_id: adultPortrait.id,
        portrait_strength: 1,
        scene_id: scenePreset.id,
        scene_strength: 1,
      },
      created_at: "2026-12-18T00:00:00Z",
      updated_at: "2026-12-18T00:00:00Z",
    };

    const applied = applyPresetV2ToRecipe(baseRecipe, createEmptyPresetStack(), childSafeCombo, lookup);
    expect(applied.stack.portrait?.childSafe).toBe(true);
    expect(applied.recipe.preset).toBe("child_safe");
    expect(applied.recipe.strength_overrides.allow_face_reshape).toBe(false);
    expect(applied.recipe.strength_overrides.allow_body_reshape).toBe(false);
  });

  it("preserves recursive folder scanning flag through parseWorkspace and resolveWorkspaceRestoreAction", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    const parsedRecursive = parseWorkspace({
      version: 1,
      input_dir: "/studio/session_nested",
      output_dir: "/studio/out",
      compute_mode: "local",
      preview_path: "/studio/session_nested/day1/IMG_001.jpg",
      recursive: true,
      active_recipe: base,
      histories: {},
    });
    expect(parsedRecursive?.recursive).toBe(true);
    expect(resolveWorkspaceRestoreAction(parsedRecursive)).toEqual({
      kind: "folder",
      folder: "/studio/session_nested",
      recursive: true,
    });

    const parsedFlat = parseWorkspace({
      version: 1,
      input_dir: "/studio/session_flat",
      output_dir: "/studio/out",
      compute_mode: "local",
      preview_path: "/studio/session_flat/IMG_001.jpg",
      active_recipe: base,
      histories: {},
    });
    expect(parsedFlat?.recursive).toBeUndefined();
    expect(resolveWorkspaceRestoreAction(parsedFlat)).toEqual({
      kind: "folder",
      folder: "/studio/session_flat",
      recursive: false,
    });
  });

  it("infers recursive=true in projectWorkspaceToAppInitialState only when folder-scoped project photos live in nested subdirectories", () => {
    const project = {
      project_id: "proj-nested",
      project_name: "Nested Wedding",
      input_dir: "/shoots/wedding",
      output_dir: "/shoots/out",
      source_dirs: ["/shoots/wedding"],
      status: "editing",
      photo_count: 1,
      edited_count: 1,
      kept_count: 1,
      updated_at: "2026-12-18T00:00:00Z",
      created_at: "2026-12-18T00:00:00Z",
      latest_version: 1,
      version_count: 1,
      cover_path: "",
    } as unknown as ProjectSummary;

    const nestedWs = {
      project_id: "proj-nested",
      input_dir: "/shoots/wedding",
      output_dir: "/shoots/out",
      import_scope: "folder",
      imported_paths: [],
      selected_path: "/shoots/wedding/ceremony/DSC_0001.jpg",
      compute_mode: "local",
      updated_at: "2026-12-18T00:00:00Z",
      offline_paths: [],
      photos: {
        "/shoots/wedding/ceremony/DSC_0001.jpg": {
          source_path: "/shoots/wedding/ceremony/DSC_0001.jpg",
          filename: "DSC_0001.jpg",
          edited: true,
          updated_at: "2026-12-18T00:00:00Z",
          recipe: fromPreset(FALLBACK_PRESETS[0]),
        },
      },
    } as unknown as ProjectWorkspaceState;

    const hydratedNested = projectWorkspaceToAppInitialState(project, nestedWs);
    expect(hydratedNested.workspace.recursive).toBe(true);

    const flatWs = {
      ...nestedWs,
      selected_path: "/shoots/wedding/DSC_0001.jpg",
      photos: {
        "/shoots/wedding/DSC_0001.jpg": {
          source_path: "/shoots/wedding/DSC_0001.jpg",
          filename: "DSC_0001.jpg",
          edited: true,
          updated_at: "2026-12-18T00:00:00Z",
          recipe: fromPreset(FALLBACK_PRESETS[0]),
        },
      },
    } as unknown as ProjectWorkspaceState;

    const hydratedFlat = projectWorkspaceToAppInitialState(project, flatWs);
    expect(hydratedFlat.workspace.recursive).toBeUndefined();
  });

  it("isolates virtual copies storage by projectId so projects sharing photo paths never overwrite each other", () => {
    const bag = new Map<string, string>();
    Object.defineProperty(globalThis, "localStorage", {
      value: {
        getItem: (k: string) => bag.get(k) ?? null,
        setItem: (k: string, v: string) => {
          bag.set(k, v);
        },
        removeItem: (k: string) => {
          bag.delete(k);
        },
      },
      configurable: true,
      writable: true,
    });

    const base = fromPreset(FALLBACK_PRESETS[0]);
    const photo = "/shared/IMG_001.jpg";
    const { store: storeA } = createVirtualCopy({}, photo, base, "电影暖色版");
    saveVirtualCopies(storeA, "project-alpha");

    const loadedA = loadVirtualCopies("project-alpha");
    const loadedB = loadVirtualCopies("project-beta");

    expect(loadedA[photo]?.copies.length).toBe(2);
    expect(loadedA[photo]?.copies.some((c) => c.name === "电影暖色版")).toBe(true);
    expect(loadedB[photo]).toBeUndefined();
  });

  it("sanitizes blank filename_template patterns and clones recipes per item in buildBatchItemsFromImages", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);
    base.filename_template = {
      enabled: true,
      pattern: "   ",
      seq_start: -5,
    };
    const items = buildBatchItemsFromImages(
      [makePhoto("/a/001.jpg"), makePhoto("/a/002.jpg")],
      {},
      base,
    );
    expect(items).toHaveLength(2);
    expect(items[0].recipe.filename_template?.pattern).toBe("{orig}");
    expect(items[0].recipe.filename_template?.seq_start).toBe(0);
    expect(items[0].recipe).not.toBe(items[1].recipe);
    items[0].recipe.adjustments.color.exposure = 1.5;
    expect(items[1].recipe.adjustments.color.exposure).not.toBe(1.5);
  });

  it("falls back to backend when HSL saturation_limit changes on an active band and ignores no-op saturation_limit changes on zero bands", () => {
    const rendered = fromPreset(FALLBACK_PRESETS[0]);
    rendered.adjustments.color.hsl = {
      red: { hue: 0, saturation: 0.3, lightness: 0, saturation_limit: 1 },
      blue: { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1 },
    };

    const activeBandSatLimitChanged = structuredClone(rendered);
    activeBandSatLimitChanged.adjustments.color.hsl.red = {
      hue: 0,
      saturation: 0.3,
      lightness: 0,
      saturation_limit: 0.5,
    };
    expect(computeDarkroomGpuDelta(activeBandSatLimitChanged, rendered)).toBeNull();

    const zeroBandSatLimitChanged = structuredClone(rendered);
    zeroBandSatLimitChanged.adjustments.color.hsl.blue = {
      hue: 0,
      saturation: 0,
      lightness: 0,
      saturation_limit: 0.4,
    };
    expect(computeDarkroomGpuDelta(zeroBandSatLimitChanged, rendered)).toBeNull();
  });

  it("projects all 4 corners of an interactive mask box under 45-degree straighten without collapsing to a degenerate sliver", () => {
    const sourceSize: [number, number] = [1000, 1000];
    const framing: Framing = {
      rotation: 0,
      flip_horizontal: false,
      flip_vertical: false,
      aspect_ratio: "free",
      straighten_angle: 45,
      perspective_horizontal: 0,
      perspective_vertical: 0,
      lens_distortion: 0,
      crop_box: null,
    };
    const [bx0, by0, bx1, by1] = [0.25, 0.25, 0.75, 0.75];
    const twoCorners = [
      toFramedPointUnclamped([bx0, by0], sourceSize, framing),
      toFramedPointUnclamped([bx1, by1], sourceSize, framing),
    ];
    const fourCorners = [
      toFramedPointUnclamped([bx0, by0], sourceSize, framing),
      toFramedPointUnclamped([bx1, by0], sourceSize, framing),
      toFramedPointUnclamped([bx1, by1], sourceSize, framing),
      toFramedPointUnclamped([bx0, by1], sourceSize, framing),
    ];
    const twoWidth = Math.abs(twoCorners[1][0] - twoCorners[0][0]);
    const fourXs = fourCorners.map((p) => p[0]);
    const fourYs = fourCorners.map((p) => p[1]);
    const fourWidth = Math.max(...fourXs) - Math.min(...fourXs);
    const fourHeight = Math.max(...fourYs) - Math.min(...fourYs);

    expect(twoWidth).toBeLessThan(0.01);
    expect(fourWidth).toBeGreaterThan(0.5);
    expect(fourHeight).toBeGreaterThan(0.5);
  });

  it("renders ShortcutsDialog with closedby=any and accessible heading", () => {
    const html = renderToStaticMarkup(<ShortcutsDialog onClose={vi.fn()} />);
    expect(html).toContain('closedby="any"');
    expect(html).toContain('aria-labelledby="shortcuts-title"');
    expect(html).toContain("快捷键");
  });
});

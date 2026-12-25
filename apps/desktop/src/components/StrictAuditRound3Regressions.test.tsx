import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { DeliveryPanel } from "./DeliveryPanel";
import { PhotoLibrary } from "./PhotoLibrary";
import { PresetMigrationDialog } from "./PresetMigrationDialog";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { projectForFolder } from "../services/projectSnapshots";
import { projectWorkspaceToAppInitialState } from "../services/projectWorkspaceAdapter";
import {
  defaultRelightSettings,
  defaultRestoreSettings,
  fromPreset,
  normalizeRecipe,
} from "../services/recipes";
import { createHistory } from "../services/useEditHistory";
import { computeDarkroomGpuDelta } from "../services/webglDarkroom";
import type { BurstGroup, FolderInspection } from "../types/api";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

function makePhoto(path: string): FolderInspection["images"][number] {
  return {
    path,
    filename: path.split("/").pop() ?? path,
    is_raw: false,
  };
}

describe("Strict Audit Round 3 regression tests", () => {
  it("renders PresetMigrationDialog cleanly in both closed and open states without conditional hook crashes", () => {
    const closedMarkup = renderToStaticMarkup(
      <PresetMigrationDialog
        open={false}
        onClose={vi.fn()}
        onPresetsImported={vi.fn()}
      />,
    );
    expect(closedMarkup).toBe("");

    const openMarkup = renderToStaticMarkup(
      <PresetMigrationDialog
        open={true}
        onClose={vi.fn()}
        onPresetsImported={vi.fn()}
      />,
    );
    expect(openMarkup).toContain('role="dialog"');
    expect(openMarkup).toContain("modal-backdrop");
  });

  it("never matches an empty inputDir against an empty-path project in projectForFolder", () => {
    const emptyProject = {
      project_id: "proj-empty",
      project_name: "Draft Without Folder",
      input_dir: "",
      output_dir: "",
      source_dirs: [],
      status: "editing",
      photo_count: 0,
      edited_count: 0,
      kept_count: 0,
      updated_at: "2026-12-18T00:00:00Z",
      created_at: "2026-12-18T00:00:00Z",
      latest_version: 1,
      version_count: 1,
      cover_path: "",
    } as unknown as ProjectSummary;

    expect(projectForFolder([emptyProject], "")).toBeNull();
    expect(projectForFolder([emptyProject], "   ")).toBeNull();
  });

  it("validates export_bit_depth against the normalized export_format in normalizeRecipe", () => {
    const base = fromPreset(FALLBACK_PRESETS[0]);

    const invalidFormat = normalizeRecipe({
      ...base,
      export_format: "bmp" as unknown as "jpg",
      export_bit_depth: 16,
    });
    expect(invalidFormat.export_format).toBe("jpg");
    expect(invalidFormat.export_bit_depth).toBe(8);

    const invalidPngDepth = normalizeRecipe({
      ...base,
      export_format: "png",
      export_bit_depth: 12 as unknown as 8,
    });
    expect(invalidPngDepth.export_format).toBe("png");
    expect(invalidPngDepth.export_bit_depth).toBe(8);

    const validTiff16 = normalizeRecipe({
      ...base,
      export_format: "tiff",
      export_bit_depth: 16,
    });
    expect(validTiff16.export_format).toBe("tiff");
    expect(validTiff16.export_bit_depth).toBe(16);

    const webpClamped = normalizeRecipe({
      ...base,
      export_format: "webp",
      export_bit_depth: 16,
    });
    expect(webpClamped.export_format).toBe("webp");
    expect(webpClamped.export_bit_depth).toBe(8);
  });

  it("tracks face_restore_fidelity fractional deltas and relight shadow_contrast/preset-off defaults accurately in InspectorCategoryRail", () => {
    const defaults = fromPreset(FALLBACK_PRESETS[0]);

    // 0.05 fidelity tweak when face_restore_enabled is active must mark color category dirty
    const faceRestoreBase = structuredClone(defaults);
    faceRestoreBase.adjustments.restore = {
      ...defaultRestoreSettings(),
      face_restore_enabled: true,
      face_restore_fidelity: 0.8,
    };
    const fidelityTweaked = structuredClone(faceRestoreBase);
    fidelityTweaked.adjustments.restore = {
      ...faceRestoreBase.adjustments.restore!,
      face_restore_fidelity: 0.75,
    };
    expect(computeCategoryDirtyMap(fidelityTweaked, faceRestoreBase, {}).color).toBe(true);

    // Relight preset "none" with residual shadow_contrast=35 or warmth=20 must stay clean
    const relightOffWithResiduals = structuredClone(defaults);
    relightOffWithResiduals.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "none",
      shadow_contrast: 35,
      warmth: 20,
    };
    expect(computeCategoryDirtyMap(relightOffWithResiduals, defaults, {}).color).toBe(false);

    // Active relight preset matching default shadow_contrast (35) stays clean against same preset
    const activeDefault = structuredClone(defaults);
    activeDefault.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "softbox_key",
      strength: 55,
      shadow_contrast: 35,
    };
    const activeUnchanged = structuredClone(activeDefault);
    expect(computeCategoryDirtyMap(activeUnchanged, activeDefault, {}).color).toBe(false);

    const activeChangedShadow = structuredClone(activeDefault);
    activeChangedShadow.adjustments.relight = {
      ...activeDefault.adjustments.relight!,
      shadow_contrast: 60,
    };
    expect(computeCategoryDirtyMap(activeChangedShadow, activeDefault, {}).color).toBe(true);
  });

  it("falls back to backend preview when more than one semantic scope has simultaneous HSL deltas", () => {
    const rendered = fromPreset(FALLBACK_PRESETS[0]);

    // Single scope HSL delta -> supported by GPU fast path when semantic mask is uploaded
    const singleScope = structuredClone(rendered);
    singleScope.adjustments.subject = {
      ...(singleScope.adjustments.subject ?? {
        exposure: 0,
        contrast: 0,
        highlights: 0,
        shadows: 0,
        temperature: 0,
        tint: 0,
        saturation: 0,
        vibrance: 0,
        clarity: 0,
        dehaze: 0,
        hsl: {},
      }),
      hsl: { red: { hue: 12, saturation: 10, lightness: 0, saturation_limit: 100 } },
    };
    const singleDelta = computeDarkroomGpuDelta(singleScope, rendered, { hasSemanticMask: true });
    expect(singleDelta).not.toBeNull();
    expect(singleDelta?.hasHslDelta).toBe(true);

    // Multi-scope HSL deltas (subject + background) -> must return null instead of dropping 2nd scope
    const multiScope = structuredClone(singleScope);
    multiScope.adjustments.background = {
      ...(multiScope.adjustments.background ?? {
        exposure: 0,
        contrast: 0,
        highlights: 0,
        shadows: 0,
        temperature: 0,
        tint: 0,
        saturation: 0,
        vibrance: 0,
        clarity: 0,
        dehaze: 0,
        blur: 0,
        hsl: {},
      }),
      hsl: { blue: { hue: -15, saturation: 20, lightness: -5, saturation_limit: 100 } },
    };
    expect(computeDarkroomGpuDelta(multiScope, rendered, { hasSemanticMask: true })).toBeNull();
  });

  it("stamps virtual_copy_id='master' on initial history entries in createHistory and projectWorkspaceToAppInitialState", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const hist = createHistory(recipe);
    expect(hist.entries[0].virtual_copy_id).toBe("master");

    const project = {
      project_id: "proj-1",
      project_name: "Studio Shoot",
      input_dir: "/photos",
      output_dir: "/exports",
      source_dirs: [],
      status: "editing",
      photo_count: 1,
      edited_count: 0,
      kept_count: 1,
      updated_at: "2026-12-18T00:00:00Z",
      created_at: "2026-12-18T00:00:00Z",
      latest_version: 1,
      version_count: 1,
      cover_path: "/photos/a.jpg",
    } as unknown as ProjectSummary;

    const workspace = {
      project_id: "proj-1",
      input_dir: "/photos",
      output_dir: "/exports",
      source_dirs: [],
      recursive: false,
      compute_mode: "auto",
      selected_path: "/photos/a.jpg",
      photos: [
        {
          source_path: "/photos/a.jpg",
          recipe,
          edited: false,
          rating: 0,
          flag: "keep",
          color_label: "none",
          comment: "",
        },
      ],
    } as unknown as ProjectWorkspaceState;

    const initial = projectWorkspaceToAppInitialState(project, workspace);
    expect(initial.workspace.histories?.["/photos/a.jpg"]?.entries[0]?.virtual_copy_id).toBe("master");
  });

  it("counts only selectedPaths that belong to current images in DeliveryPanel", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    const images = [makePhoto("/folder-a/1.jpg"), makePhoto("/folder-a/2.jpg")];

    const staleMarkup = renderToStaticMarkup(
      <DeliveryPanel
        images={images}
        culling={{}}
        histories={{}}
        fallbackRecipe={recipe}
        selectedPaths={new Set(["/other-folder/9.jpg", "/other-folder/10.jpg"])}
        rule="selected"
        onRule={vi.fn()}
        isSubmitting={false}
        canExport={true}
        job={null}
        verification={null}
        onExport={vi.fn()}
        onVerify={vi.fn()}
        onApplyReview={vi.fn()}
        onNotice={vi.fn()}
      />,
    );
    expect(staleMarkup).toContain("当前选中 (0 张)");

    const mixedMarkup = renderToStaticMarkup(
      <DeliveryPanel
        images={images}
        culling={{}}
        histories={{}}
        fallbackRecipe={recipe}
        selectedPaths={new Set(["/folder-a/1.jpg", "/other-folder/9.jpg"])}
        rule="selected"
        onRule={vi.fn()}
        isSubmitting={false}
        canExport={true}
        job={null}
        verification={null}
        onExport={vi.fn()}
        onVerify={vi.fn()}
        onApplyReview={vi.fn()}
        onNotice={vi.fn()}
      />,
    );
    expect(mixedMarkup).toContain("当前选中 (1 张)");
  });

  it("omits burst compare, eye-matrix, set-best, and split controls for synthetic ungrouped items in PhotoLibrary", () => {
    const img1 = makePhoto("/shoot/a.jpg");
    const img2 = makePhoto("/shoot/b.jpg");
    const img3 = makePhoto("/shoot/u1.jpg");
    const img4 = makePhoto("/shoot/u2.jpg");
    const realBurst: BurstGroup = {
      group_id: "burst_1",
      label: "连拍组 #1",
      photo_paths: [img1.path, img2.path],
      best_path: img1.path,
      backup_paths: [img2.path],
      reject_paths: [],
      avg_score: 0.88,
      is_burst: true,
      reason: "同场景连拍",
    };

    const markup = renderToStaticMarkup(
      <PhotoLibrary
        images={[img1, img2, img3, img4]}
        currentPath={img1.path}
        selectedPaths={new Set([img1.path])}
        culling={{}}
        filter="all"
        onFilter={vi.fn()}
        onCull={vi.fn()}
        onSelect={vi.fn()}
        onEdit={vi.fn()}
        viewMode="burst"
        effectiveGroups={[realBurst]}
        onSetManualBest={vi.fn()}
        onSplitFromBurst={vi.fn()}
      />,
    );

    const groupSections = markup.split('<section class="cull-burst-group ').slice(1);
    expect(groupSections.length).toBe(2);

    const [realBurstSection, ungroupedSection] = groupSections;
    expect(realBurstSection).toContain("连拍组 #1");
    expect(realBurstSection).toContain("组内对比");
    expect(realBurstSection).toContain("眼部矩阵");
    expect(realBurstSection).toContain("手工设为组内最佳");
    expect(realBurstSection).toContain("拆分为独立组");

    expect(ungroupedSection).toContain("未分组");
    expect(ungroupedSection).not.toContain("组内对比");
    expect(ungroupedSection).not.toContain("眼部矩阵");
    expect(ungroupedSection).not.toContain("手工设为组内最佳");
    expect(ungroupedSection).not.toContain("拆分为独立组");
  });
});

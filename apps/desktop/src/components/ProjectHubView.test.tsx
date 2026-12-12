import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CreateProjectDialog } from "./CreateProjectDialog";
import { ProjectHubView } from "./ProjectHubView";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import { formatDefaultProjectName } from "../services/projects";
import {
  buildProjectWorkspaceUpdatePayload,
  projectWorkspaceToAppInitialState,
} from "../services/projectWorkspaceAdapter";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { fromPreset } from "../services/recipes";
import type { ProjectSummary, ProjectWorkspaceState } from "../types/project";

const SAMPLE_PROJECTS: ProjectSummary[] = [
  {
    project_id: "0123456789abcdef",
    project_name: "2026-12-10 公园日系外拍",
    client_name: "林女士",
    status: "retouching",
    origin: "mobile_sync",
    mobile_project_id: "mproj_01",
    input_dir: "D:/Workspace/_mobile_remote/inbox/0123456789abcdef",
    source_dirs: ["D:/Workspace/_mobile_remote/inbox/0123456789abcdef"],
    output_dir: "D:/Exports/lin",
    default_presets: { portrait_preset_id: "builtin_portrait_editorial", portrait_strength: 1 },
    has_cover_thumb: true,
    cover_url: "/projects/0123456789abcdef/cover",
    cover_urls: [
      "/projects/0123456789abcdef/cover?slot=0",
      "/projects/0123456789abcdef/cover?slot=1",
      "/projects/0123456789abcdef/cover?slot=2",
    ],
    stats: { total_images: 18, kept_images: 9, rejected_images: 2, edited_images: 6 },
    created_at: "2026-12-10T01:00:00Z",
    updated_at: "2026-12-10T01:20:00Z",
    versions: [],
  },
  {
    project_id: "fedcba9876543210",
    project_name: "2026-12-09 棚拍商业大片",
    status: "delivered",
    origin: "desktop",
    input_dir: "D:/Photos/Studio09",
    has_cover_thumb: true,
    cover_url: "/projects/fedcba9876543210/cover",
    stats: { total_images: 42, kept_images: 20, rejected_images: 5, edited_images: 20 },
    created_at: "2026-12-09T09:00:00Z",
    updated_at: "2026-12-09T18:00:00Z",
    versions: [{ version_id: "aaaaaaaaaaaaaaaa", version: 1, note: "初修版", created_at: "2026-12-09T17:00:00Z", image_count: 42 }],
  },
];

describe("Desktop Project Hub & isolated project workspace workflow", () => {
  it("renders Atelier Obsidian Project Hub with hero cards, quick features, 3-photo collage cover, and clean gallery cards", () => {
    const html = renderToStaticMarkup(
      <ProjectHubView
        projects={SAMPLE_PROJECTS}
        loading={false}
        openingProjectId={null}
        error={null}
        lastProjectId="0123456789abcdef"
        autoOpenLastProject={false}
        mobileP2pActive
        onToggleAutoOpenLast={vi.fn()}
        onRefresh={vi.fn()}
        onOpenCreate={vi.fn()}
        onOpenProject={vi.fn()}
        onOpenSettings={vi.fn()}
        onChangeStatus={vi.fn(async () => {})}
        onDeleteProject={vi.fn(async () => {})}
        onOpenMobileP2p={vi.fn()}
        onOpenAiToolbox={vi.fn()}
        onOpenAiAssistant={vi.fn()}
      />,
    );

    expect(html).toContain("照片导入");
    expect(html).toContain("联机拍摄");
    expect(html).toContain("AI 工具箱");
    expect(html).toContain("AI 修图助手");
    expect(html).toContain("快捷功能");
    expect(html).toContain("影棚高定");
    expect(html).toContain("专业证件照");
    expect(html).toContain("继续：2026-12-10 公园日系外拍");
    expect(html).toContain("手机同步");
    expect(html).toContain("已修 6 张，共 18 张");
    expect(html).toContain("已修 20 张，共 42 张");
    expect(html).toContain("is-collage-3");
    expect(html).toContain("is-collage-1");
    expect(html).toContain("slot=2");
    expect(html).toContain("2026-12-09 棚拍商业大片");
  });

  it("renders CreateProjectDialog with optional source folder, V2 default presets, and export dir", () => {
    const html = renderToStaticMarkup(
      <CreateProjectDialog
        open
        existingNames={["2026-12-10 客片项目"]}
        presetsV2={FALLBACK_PRESETS_V2}
        onClose={vi.fn()}
        onCreate={vi.fn(async () => {})}
      />,
    );

    expect(html).toContain("新建修图项目");
    expect(html).toContain("初始源文件夹");
    expect(html).toContain("默认人像预设");
    expect(html).toContain("默认场景调色预设");
    expect(html).toContain("项目默认导出目录");
  });

  it("deduplicates date-based default project names cleanly", () => {
    const date = new Date(2026, 11, 10);
    expect(formatDefaultProjectName(date, [])).toBe("2026-12-10 客片项目");
    expect(formatDefaultProjectName(date, ["2026-12-10 客片项目"])).toBe("2026-12-10 客片项目 (2)");
  });

  it("hydrates isolated project workspace (including mobile-synced recipes & presets) and serializes back losslessly", () => {
    const ws: ProjectWorkspaceState = {
      schema_version: 1,
      project_id: "0123456789abcdef",
      input_dir: "D:/Workspace/_mobile_remote/inbox/0123456789abcdef",
      source_dirs: ["D:/Workspace/_mobile_remote/inbox/0123456789abcdef"],
      output_dir: "D:/Exports/lin",
      compute_mode: "local",
      selected_path: "D:/Workspace/_mobile_remote/inbox/0123456789abcdef/ZV_01.jpg",
      import_scope: "files",
      photos: {
        "D:/Workspace/_mobile_remote/inbox/0123456789abcdef/ZV_01.jpg": {
          source_path: "D:/Workspace/_mobile_remote/inbox/0123456789abcdef/ZV_01.jpg",
          filename: "ZV_01.jpg",
          origin: "mobile_upload",
          mobile_photo_id: "mphoto_1",
          recipe: {
            preset: "cool_glow_portrait",
            strength_overrides: { skin_smoothing: 0.45 },
            adjustments: { color: { exposure: 0.6 } },
          },
          preset_stack: {
            portrait: null,
            scene: {
              presetId: "mobile:fresh_jp",
              name: "日系清透 (手机同步)",
              kind: "scene",
              scopes: ["scene.tone_color", "scene.hsl_grading"],
              strength: 1,
              enabled: true,
              childSafe: false,
              baseline: { strengths: {}, adjustments: {} },
              manualDelta: {},
              modified: false,
            },
          },
          culling: { flag: "keep", rating: 5, color_label: "green", comment: "客户首选" },
          updated_at: "2026-12-10T01:15:00Z",
        },
      },
      offline_paths: [],
      updated_at: "2026-12-10T01:20:00Z",
    };

    const hydrated = projectWorkspaceToAppInitialState(SAMPLE_PROJECTS[0], ws);
    const p = "D:/Workspace/_mobile_remote/inbox/0123456789abcdef/ZV_01.jpg";
    expect(hydrated.workspace.import_scope).toBe("paths");
    expect(hydrated.workspace.imported_paths).toEqual([p]);
    expect(hydrated.workspace.histories[p]?.entries[0]?.recipe.adjustments.color.exposure).toBe(0.6);
    expect(hydrated.workspace.histories[p]?.entries[0]?.preset_stack?.scene?.name).toBe(
      "日系清透 (手机同步)",
    );
    expect(hydrated.culling[p]?.flag).toBe("keep");
    expect(hydrated.culling[p]?.rating).toBe(5);

    const serialized = buildProjectWorkspaceUpdatePayload({
      inputDir: hydrated.workspace.input_dir,
      outputDir: hydrated.workspace.output_dir,
      computeMode: "local",
      previewPath: p,
      importScope: "paths",
      importedPaths: [p],
      images: [],
      activeRecipe: fromPreset(FALLBACK_PRESETS[0]),
      histories: hydrated.workspace.histories,
      culling: hydrated.culling,
      existingPhotos: ws.photos,
    });
    expect(serialized.photos[p].origin).toBe("mobile_upload");
    expect(serialized.photos[p].mobile_photo_id).toBe("mphoto_1");
    expect(serialized.photos[p].culling.flag).toBe("keep");
    delete hydrated.workspace.histories[p].entries[0].preset_stack;
    const cleared = buildProjectWorkspaceUpdatePayload({
      inputDir: hydrated.workspace.input_dir, outputDir: hydrated.workspace.output_dir,
      computeMode: "local", previewPath: p, importScope: "paths", importedPaths: [p],
      images: [], activeRecipe: hydrated.workspace.active_recipe, histories: hydrated.workspace.histories,
      culling: {}, existingPhotos: serialized.photos,
    });
    expect(cleared.photos[p].culling).toEqual({});
    expect(cleared.photos[p].preset_stack).toBeNull();

    const other = "D:/Workspace/other.jpg";
    const subset = buildProjectWorkspaceUpdatePayload({
      inputDir: hydrated.workspace.input_dir, outputDir: hydrated.workspace.output_dir,
      computeMode: "local", previewPath: other, importScope: "paths", importedPaths: [other],
      images: [], activeRecipe: fromPreset(FALLBACK_PRESETS[0]), histories: hydrated.workspace.histories,
      culling: hydrated.culling, existingPhotos: cleared.photos,
    });
    const reopened = projectWorkspaceToAppInitialState(SAMPLE_PROJECTS[0], { ...ws, ...subset });
    expect(reopened.workspace.imported_paths).toEqual([other]);
    expect(reopened.workspace.histories[p].entries[0].recipe.adjustments.color.exposure).toBe(0.6);
    expect(reopened.workspace.preview_path).toBe(other);
  });
});

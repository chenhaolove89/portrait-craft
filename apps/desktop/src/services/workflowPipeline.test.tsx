import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { DeliveryPanel } from "../components/DeliveryPanel";
import { EditQueueGate } from "../components/EditQueueGate";
import { computeFilmstripWheelDelta, Filmstrip } from "../components/Filmstrip";
import { buildDeliveryPlan, selectDeliveryImages } from "./delivery";
import { makeRecipe } from "./testFixtures";
import {
  batchFlagPhotos,
  resolveWorkflowCounts,
  selectEditPoolImages,
} from "./workflowPipeline";
import type { CullingState } from "./culling";
import type { ImageEditHistory } from "./workspace";

const PHOTOS = [
  { path: "D:/shoot/01.jpg", filename: "01.jpg", size_bytes: 1000, is_raw: false, companion_raw: null },
  { path: "D:/shoot/02.jpg", filename: "02.jpg", size_bytes: 1000, is_raw: false, companion_raw: null },
  { path: "D:/shoot/03.jpg", filename: "03.jpg", size_bytes: 1000, is_raw: false, companion_raw: null },
  { path: "D:/shoot/04.jpg", filename: "04.jpg", size_bytes: 1000, is_raw: false, companion_raw: null },
];

describe("Three-stage curated funnel workflow (Library -> Edit Pool -> Delivery)", () => {
  it("isolates Edit Pool strictly to kept photos and never dumps unflagged/rejected raws", () => {
    const emptyCulling: CullingState = {};
    expect(selectEditPoolImages(PHOTOS, emptyCulling)).toEqual([]);

    const culling: CullingState = {
      "D:/shoot/01.jpg": { flag: "keep", rating: 5, updated_at: "2026-12-11T00:00:00Z" },
      "D:/shoot/02.jpg": { flag: "reject", rating: 1, updated_at: "2026-12-11T00:00:00Z" },
      "D:/shoot/03.jpg": { flag: "none", rating: 4, updated_at: "2026-12-11T00:00:00Z" },
      "D:/shoot/04.jpg": { flag: "keep", rating: 0, updated_at: "2026-12-11T00:00:00Z" },
    };

    const pool = selectEditPoolImages(PHOTOS, culling);
    expect(pool.map((p) => p.filename)).toEqual(["01.jpg", "04.jpg"]);

    const baseRecipe = makeRecipe();
    const editedRecipe = makeRecipe(0.35);
    const exportOnlyRecipe = { ...makeRecipe(), export_quality: 98, export_format: "png" as const };
    const histories: Record<string, ImageEditHistory> = {
      "D:/shoot/01.jpg": {
        index: 1,
        updated_at: "2026-12-11T00:01:00Z",
        entries: [
          { id: "h0", label: "初始", recipe: baseRecipe, created_at: "2026-12-11T00:00:00Z" },
          { id: "h1", label: "肤质精修", recipe: editedRecipe, created_at: "2026-12-11T00:01:00Z" },
        ],
      },
      "D:/shoot/04.jpg": {
        index: 1,
        updated_at: "2026-12-11T00:02:00Z",
        entries: [
          { id: "e0", label: "初始", recipe: baseRecipe, created_at: "2026-12-11T00:00:00Z" },
          { id: "e1", label: "文件格式", recipe: exportOnlyRecipe, created_at: "2026-12-11T00:02:00Z" },
        ],
      },
    };
    const counts = resolveWorkflowCounts(PHOTOS, culling, histories);
    expect(counts).toEqual({
      total: 4,
      kept: 2,
      rejected: 1,
      nonRejected: 3,
      editedInPool: 1,
      uneditedInPool: 1,
      editedTotal: 1,
    });

    // Delivery rule "edited" strictly selects edited non-rejected photos
    expect(selectDeliveryImages(PHOTOS, culling, "edited", undefined, histories).map((p) => p.filename)).toEqual(["01.jpg"]);
    const plan = buildDeliveryPlan(PHOTOS, culling, histories, baseRecipe, "edited");
    expect(plan.items).toHaveLength(1);
    expect(plan.savedRecipes).toBe(1);
    expect(plan.defaultRecipes).toBe(0);
  });

  it("batch-flags selected photos into Edit Pool cleanly", () => {
    const next = batchFlagPhotos({}, ["D:/shoot/01.jpg", "D:/shoot/03.jpg"], "keep");
    expect(selectEditPoolImages(PHOTOS, next).map((p) => p.filename)).toEqual(["01.jpg", "03.jpg"]);
  });

  it("renders EditQueueGate when library has photos but none are curated yet", () => {
    const html = renderToStaticMarkup(
      <EditQueueGate
        totalCount={48}
        nonRejectedCount={42}
        rejectedCount={6}
        aiRecommendedCount={12}
        onGoLibrary={vi.fn()}
        onSendAllToEdit={vi.fn()}
        onSendAiKeptToEdit={vi.fn()}
      />,
    );
    expect(html).toContain("请先在图库精选照片再进入精修");
    expect(html).toContain("返回图库选片");
    expect(html).toContain("采纳 AI 推荐进入精修 (12 张)");
    expect(html).toContain("跳过选片，全部送入精修 (42 张)");
  });

  it("renders curated Edit Pool Filmstrip with remove-from-pool and back-to-library controls", () => {
    const culling: CullingState = {
      "D:/shoot/01.jpg": { flag: "keep", rating: 4, updated_at: "2026-12-11T00:00:00Z" },
    };
    const html = renderToStaticMarkup(
      <Filmstrip
        images={[PHOTOS[0]]}
        totalLibraryCount={18}
        currentPath={PHOTOS[0].path}
        selectedPaths={new Set([PHOTOS[0].path])}
        culling={culling}
        histories={{}}
        collapsed={false}
        onToggleCollapse={vi.fn()}
        onSelect={vi.fn()}
        onNavigate={vi.fn()}
        onSelectAll={vi.fn()}
        onRemoveFromPool={vi.fn()}
        onBackToLibrary={vi.fn()}
      />,
    );
    expect(html).toContain("精修池");
    expect(html).toContain("图库 18");
    expect(html).toContain("移出精修");
    expect(html).toContain("图库补选");

    // Vertical mouse wheel delta translates cleanly to horizontal filmstrip scroll delta
    expect(computeFilmstripWheelDelta({ deltaX: 0, deltaY: 120, deltaMode: 0 }, 600)).toBe(120);
    expect(computeFilmstripWheelDelta({ deltaX: 0, deltaY: 3, deltaMode: 1 }, 600)).toBe(96);
    expect(computeFilmstripWheelDelta({ deltaX: -80, deltaY: 10, deltaMode: 0 }, 600)).toBe(-80);
  });

  it("keeps the export button enabled for deliveries that span multiple backend batches", () => {
    const images = Array.from({ length: 501 }, (_, i) => ({
      ...PHOTOS[0], path: `D:/shoot/${i}.jpg`, filename: `${i}.jpg`,
    }));
    const html = renderToStaticMarkup(
      <DeliveryPanel images={images} culling={{}} histories={{}} fallbackRecipe={makeRecipe()}
        selectedPaths={new Set(images.map((img) => img.path))} rule="selected" onRule={vi.fn()}
        isSubmitting={false} canExport job={null} verification={null}
        onExport={vi.fn()} onVerify={vi.fn()} onApplyReview={vi.fn()} onNotice={vi.fn()} />,
    );
    const button = html.match(/<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?导出 501 张<\/button>/)?.[0];
    expect(button).toBeDefined();
    expect(button).not.toContain("disabled");
  });

  it("renders DeliveryPanel with three-stage funnel progress and visual delivery queue thumbnails", () => {
    const baseRecipe = makeRecipe();
    const editedRecipe = makeRecipe(0.25);
    const culling: CullingState = {
      "D:/shoot/01.jpg": { flag: "keep", rating: 5, updated_at: "2026-12-11T00:00:00Z" },
      "D:/shoot/04.jpg": { flag: "keep", rating: 0, updated_at: "2026-12-11T00:00:00Z" },
    };
    const histories: Record<string, ImageEditHistory> = {
      "D:/shoot/01.jpg": {
        index: 1,
        updated_at: "2026-12-11T00:01:00Z",
        entries: [
          { id: "h0", label: "初始", recipe: baseRecipe, created_at: "2026-12-11T00:00:00Z" },
          { id: "h1", label: "精修", recipe: editedRecipe, created_at: "2026-12-11T00:01:00Z" },
        ],
      },
    };
    const html = renderToStaticMarkup(
      <DeliveryPanel
        images={PHOTOS}
        culling={culling}
        histories={histories}
        fallbackRecipe={baseRecipe}
        selectedPaths={new Set()}
        rule="keep"
        onRule={vi.fn()}
        isSubmitting={false}
        canExport
        job={null}
        verification={null}
        onExport={vi.fn()}
        onVerify={vi.fn()}
        onApplyReview={vi.fn()}
        onNotice={vi.fn()}
        onEditPhoto={vi.fn()}
        onGoLibrary={vi.fn()}
        onGoEdit={vi.fn()}
      />,
    );
    expect(html).toContain("图库原片");
    expect(html).toContain("精修池");
    expect(html).toContain("仅已精修成片");
    expect(html).toContain("待交付清单");
    expect(html).toContain("01.jpg");
    expect(html).toContain("04.jpg");
    expect(html).toContain("已修");
    expect(html).toContain("默认");
  });
});

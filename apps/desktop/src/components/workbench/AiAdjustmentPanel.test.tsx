import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { analyzeAutoPilot, selectCleanupRegion } from "../../services/client";
import { defaultRestoreSettings, normalizeRecipe } from "../../services/recipes";
import { makeRecipe } from "../../services/testFixtures";
import { appendHistory, createHistory, jumpHistory } from "../../services/useEditHistory";
import { computeDarkroomGpuDelta } from "../../services/webglDarkroom";
import { isHistoryEdited, recipeForNewPhoto, withPhotoCleanup } from "../../services/workflowPipeline";
import type { AutoPilotResponse, CleanupOutline } from "../../types/api";
import { AiAdjustmentPanel, autoColorMix } from "./AiAdjustmentPanel";
import { outlinePath } from "./GenerativeStudioPanel";

const recommendation: AutoPilotResponse = {
  exposure: .4, contrast: .1, highlights: -.2, shadows: .2, whites: .08, blacks: -.02,
  temperature: .1, tint: .02, scene_kind: "balanced", scene_diagnosis: "", faces_detected: 1,
  recommended_preset: "natural_portrait", auto_subject_adaptation: true,
  face_luma_median: null, background_luma_median: null,
};
afterEach(() => vi.unstubAllGlobals());

describe("AI tools", () => {
  it("renders three independent switches and shows only enabled sliders including zero", () => {
    const recipe = makeRecipe();
    const html = () => renderToStaticMarkup(
      <AiAdjustmentPanel inputPath="a.jpg" recipe={recipe} onChange={vi.fn()} />,
    );
    expect(html().match(/role="switch"/g)).toHaveLength(3);
    expect(html()).not.toContain('type="range"');
    recipe.adjustments.ai_skin = 0;
    expect(html().match(/type="range"/g)).toHaveLength(1);
    recipe.adjustments.ai_color = autoColorMix(recommendation, 65);
    recipe.adjustments.restore = { ...defaultRestoreSettings(), mode: "denoise", strength: 40 };
    const active = html();
    expect(active.match(/type="range"/g)).toHaveLength(3);
    for (const name of ["AI 肤质优化", "AI 降噪", "AI 调色"]) {
      expect(active).toContain('aria-label="' + name + '强度"');
    }
  });

  it("excludes zero strength effects from edited-only delivery", () => {
    const original = makeRecipe();
    const zero = makeRecipe();
    zero.adjustments.ai_skin = 0;
    zero.adjustments.ai_color = autoColorMix(recommendation, 0);
    zero.adjustments.restore = { ...defaultRestoreSettings(), mode: "denoise", strength: 0 };
    const history = appendHistory(createHistory(original), zero, "归零");
    expect(isHistoryEdited(history)).toBe(false);
    zero.adjustments.ai_skin = 1;
    expect(isHistoryEdited(appendHistory(history, zero, "AI 肤质强度"))).toBe(true);
  });

  it("preserves manual settings, history and scene-specific recommendations separately", () => {
    const before = makeRecipe(.38);
    const edited = makeRecipe(.38);
    edited.adjustments.ai_skin = 45;
    edited.adjustments.ai_color = autoColorMix(recommendation, 70);
    const current = normalizeRecipe(edited);
    expect(current.adjustments.ai_color).not.toHaveProperty("scene_kind");
    expect(current.adjustments.color.exposure).toBe(.38);
    const history = appendHistory(createHistory(before), current, "开启 AI 调色");
    expect(jumpHistory(history, 0).entries[0].recipe.adjustments.ai_color).toBeUndefined();
    expect(history.entries[1].recipe.adjustments.ai_color?.strength).toBe(70);
    expect(recipeForNewPhoto(current).adjustments.ai_color).toBeUndefined();
    expect(withPhotoCleanup(current, before).adjustments.ai_color).toBeUndefined();
    expect(withPhotoCleanup(before, current).adjustments.ai_color).toEqual(current.adjustments.ai_color);
    const changed = makeRecipe(.6);
    changed.adjustments.ai_skin = 30;
    expect(computeDarkroomGpuDelta(changed, before)).toBeNull();
    changed.adjustments.ai_skin = undefined;
    changed.adjustments.ai_color = autoColorMix(recommendation, 80);
    expect(computeDarkroomGpuDelta(changed, before)).toBeNull();
  });

  it("binds color analysis and both selection tools to the active cleanup without requesting generation", async () => {
    const paths: CleanupOutline = [
      [[.1, .2], [.2, .2], [.2, .5]], [[.12, .22], [.18, .22], [.18, .4]],
    ];
    expect(outlinePath(paths)).toBe("M0.1,0.2L0.2,0.2L0.2,0.5ZM0.12,0.22L0.18,0.22L0.18,0.4Z");
    const source = { input_path: "a.jpg", cleanup_id: "b".repeat(64) };
    const sha = "e".repeat(64);
    const mock = vi.fn()
      .mockResolvedValueOnce(Response.json(recommendation))
      .mockResolvedValueOnce(Response.json({ model_id: "pose", outlines: [paths] }))
      .mockResolvedValueOnce(Response.json({ model_id: "sam", outlines: [paths] }));
    vi.stubGlobal("fetch", mock);
    await analyzeAutoPilot(source.input_path, undefined, source.cleanup_id);
    expect((await selectCleanupRegion(source, sha)).outlines).toEqual([paths]);
    await selectCleanupRegion(source, sha, [.14, .34]);
    expect(mock.mock.calls.map(([, init]) => JSON.parse(init.body))).toEqual([
      source, { ...source, source_sha256: sha }, { ...source, source_sha256: sha, point: [.14, .34] },
    ]);
    expect(mock.mock.calls[1][0]).toMatch(/generative\/select$/);
    expect(mock.mock.calls[2][0]).toMatch(/generative\/select$/);
  });

  it("assigns distinct sibling keys to AiAdjustmentPanel and GenerativeStudioPanel across photos and cleanups", async () => {
    const { buildGenerativePanelKeys } = await import("../EditWorkbench");
    const photoA = buildGenerativePanelKeys("D:/a.jpg", undefined);
    const photoB = buildGenerativePanelKeys("D:/b.jpg", undefined);
    const photoACleanup = buildGenerativePanelKeys("D:/a.jpg", "cid-1");
    expect(photoA.quick).not.toBe(photoA.cleanup);
    expect(photoB.quick).not.toBe(photoB.cleanup);
    expect(photoA.quick).not.toBe(photoB.quick);
    expect(photoA.quick).not.toBe(photoACleanup.quick);
    expect(photoA.cleanup).not.toBe(photoACleanup.cleanup);
  });
});

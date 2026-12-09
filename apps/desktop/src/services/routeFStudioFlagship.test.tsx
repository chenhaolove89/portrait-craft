import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { EditWorkbench } from "../components/EditWorkbench";
import { DarkroomTonePanel } from "../components/workbench/DarkroomTonePanel";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import { normalizeRetouchStrengths } from "./parameterRegistry";
import { defaultBackdropSettings, fromPreset } from "./recipes";
import { syncRecipeFields } from "./recipeSync";

function makeBaseRecipe() {
  return fromPreset(FALLBACK_PRESETS[0]);
}

describe("Route F — studio flagship retouch controls & parameter sync", () => {
  it("normalizes Route F defaults and syncs hand/hair/lip flagship parameters across recipes", () => {
    const normalized = normalizeRetouchStrengths({});
    expect(normalized.lip_wrinkle_smooth).toBe(0);
    expect(normalized.white_hair_darken).toBe(0);
    expect(normalized.hair_root_touchup).toBe(0);
    expect(normalized.hand_beautify).toBe(0);
    expect(defaultBackdropSettings().edge_extend).toBe(0);

    const commercial = fromPreset(FALLBACK_PRESETS.find((p) => p.name === "commercial_portrait")!);
    const source = {
      ...commercial,
      strength_overrides: {
        ...commercial.strength_overrides,
        hand_beautify: 0.72,
        lip_wrinkle_smooth: 0.65,
        white_hair_darken: 0.8,
        hair_root_touchup: 0.55,
      },
    };
    const target = makeBaseRecipe();

    const syncedSkin = syncRecipeFields(target, source, ["skinAndWhitening"]);
    expect(syncedSkin.strength_overrides.hand_beautify).toBeCloseTo(0.72, 3);

    const syncedDetails = syncRecipeFields(target, source, ["wrinklesAndDetails"]);
    expect(syncedDetails.strength_overrides.lip_wrinkle_smooth).toBeCloseTo(0.65, 3);
    expect(syncedDetails.strength_overrides.white_hair_darken).toBeCloseTo(0.8, 3);
    expect(syncedDetails.strength_overrides.hair_root_touchup).toBeCloseTo(0.55, 3);
  });

  it("renders all five Route F studio flagship controls across EditWorkbench and DarkroomTonePanel", () => {
    const recipe = makeBaseRecipe();
    const workbenchHtml = renderToStaticMarkup(
      <EditWorkbench
        recipe={recipe}
        presetDefaults={recipe}
        presets={FALLBACK_PRESETS}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        onReset={vi.fn()}
        historyEntries={[]}
        historyIndex={0}
        onHistorySelect={vi.fn()}
        presetLibraryControls={null}
        colorMatchControls={null}
        faceRegions={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={true}
        onSelectFace={vi.fn()}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: true,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
        }}
        onLocalEditorState={vi.fn()}
        onLocalSettings={vi.fn()}
        manualRepair={{
          state: {
            tool: null,
            brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
            cloneSource: null,
            showMask: true,
            healEngine: "auto",
          },
          onState: vi.fn(),
          onUndo: vi.fn(),
          onClear: vi.fn(),
        }}
        previewReady={true}
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
      />,
    );

    expect(workbenchHtml).toContain("手部美肤与关节匀色");
    expect(workbenchHtml).toContain("祛唇纹与干裂死皮");
    expect(workbenchHtml).toContain("白发自然转黑");
    expect(workbenchHtml).toContain("染发发根补色");

    const bgPanelHtml = renderToStaticMarkup(
      <DarkroomTonePanel
        recipe={recipe}
        presetDefaults={recipe}
        scope="background"
        previewReady={true}
        wbEyedropperActive={false}
        acceleration={null}
        onChange={vi.fn()}
        updateColor={vi.fn()}
        updateFraming={vi.fn()}
      />,
    );
    expect(bgPanelHtml).toContain("背景纸穿帮自动延展");
  });
});

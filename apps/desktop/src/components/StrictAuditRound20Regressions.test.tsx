import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { buildBatchItemsFromImages } from "../services/delivery";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import {
  createNeutralRecipe,
  defaultWatermarkSettings,
  fromPreset,
  isNetworkOrDevicePath,
  normalizeRecipe,
  parseRecipeBundle,
} from "../services/recipes";
import type { WorkbenchRecipe } from "../types/api";
import { EditWorkbench } from "./EditWorkbench";

function makeBaseRecipe(): WorkbenchRecipe {
  return createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
}

describe("Strict Audit Round 20 regressions", () => {
  it("sanitizes quoted watermark logo_path inside buildBatchItemsFromImages", () => {
    const base = makeBaseRecipe();
    const withQuotedLogo: WorkbenchRecipe = {
      ...base,
      watermark: {
        ...defaultWatermarkSettings(),
        enabled: true,
        kind: "logo",
        logo_path: '"D:\\My Studio\\brand logo.png"',
      },
    };
    const items = buildBatchItemsFromImages(
      [{ path: "/photos/a.jpg", filename: "a.jpg", is_raw: false }],
      {},
      withQuotedLogo,
    );
    expect(items[0]?.recipe.watermark?.logo_path).toBe("D:\\My Studio\\brand logo.png");

    const withBlankLogo: WorkbenchRecipe = {
      ...base,
      watermark: {
        ...defaultWatermarkSettings(),
        enabled: true,
        kind: "logo",
        logo_path: '  "   "  ',
      },
    };
    const blankItems = buildBatchItemsFromImages(
      [{ path: "/photos/a.jpg", filename: "a.jpg", is_raw: false }],
      {},
      withBlankLogo,
    );
    expect(blankItems[0]?.recipe.watermark?.logo_path).toBeNull();
  });

  it("blocks quoted UNC/HTTP/device paths in isNetworkOrDevicePath, normalizeRecipe, and parseRecipeBundle", () => {
    expect(isNetworkOrDevicePath('"\\\\attacker\\share\\ref.jpg"')).toBe(true);
    expect(isNetworkOrDevicePath('"http://attacker.example/ref.jpg"')).toBe(true);
    expect(isNetworkOrDevicePath('"\\??\\C:\\Windows\\system.ini"')).toBe(true);
    expect(isNetworkOrDevicePath('"D:\\My Studio\\ref.jpg"')).toBe(false);

    const base = makeBaseRecipe();
    const normalizedAttack = normalizeRecipe({
      ...base,
      color_match: {
        reference_path: '"\\\\attacker\\share\\ref.jpg"',
        strength: 0.75,
        histogram_match: false,
        protect_skin: true,
        method: "reinhard",
      },
    });
    expect(normalizedAttack.color_match).toBeNull();

    const normalizedLocal = normalizeRecipe({
      ...base,
      color_match: {
        reference_path: '" D:\\My Studio\\ref.jpg "',
        strength: 0.75,
        histogram_match: false,
        protect_skin: true,
        method: "reinhard",
      },
    });
    expect(normalizedLocal.color_match?.reference_path).toBe("D:\\My Studio\\ref.jpg");

    expect(() =>
      parseRecipeBundle(
        JSON.stringify({
          schema: "portrait-craft.recipe",
          version: 1,
          recipe: {
            ...base,
            color_match: {
              reference_path: '"\\\\attacker\\share\\ref.jpg"',
              strength: 0.75,
              histogram_match: false,
              protect_skin: true,
              method: "reinhard",
            },
          },
        }),
      ),
    ).toThrow();
  });

  it("keeps Reset enabled and displays active child_safe preset when neutral sliders have child_safe lock or muted V2 slot", () => {
    const childPreset = FALLBACK_PRESETS.find((p) => p.child_safe) ?? FALLBACK_PRESETS[0];
    const neutralChild = createNeutralRecipe(fromPreset(childPreset));
    neutralChild.preset = "child_safe";

    const commonProps = {
      presets: FALLBACK_PRESETS,
      presetLibraryControls: null,
      colorMatchControls: null,
      previewReady: true,
      faceRegions: [],
      faceDiagnostics: [],
      bodyFaceIndices: [],
      bodyToneAvailable: true,
      geometryAvailable: false,
      selectedFace: null,
      onSelectFace: vi.fn(),
      onSelectPreset: vi.fn(),
      onChange: vi.fn(),
      onReset: vi.fn(),
      historyEntries: [],
      historyIndex: 0,
      onHistorySelect: vi.fn(),
      clothingCoverage: null,
      clothingMaskAvailable: false,
      showClothingMask: false,
      onShowClothingMask: vi.fn(),
      syncAvailableCount: 0,
      onOpenSync: vi.fn(),
      onGoDelivery: vi.fn(),
      localEditorState: {
        layerId: null,
        toolActive: false,
        showMask: false,
        brush: { mode: "paint" as const, size: 0.08, feather: 0.5, flow: 0.7 },
      },
      onLocalEditorState: vi.fn(),
      onLocalSettings: vi.fn(),
      manualRepair: {
        state: {
          tool: null,
          brush: { mode: "paint" as const, size: 0.04, feather: 0.6, flow: 1 },
          cloneSource: null,
          showMask: false,
        },
        onState: vi.fn(),
        onUndo: vi.fn(),
        onClear: vi.fn(),
      },
      acceleration: null,
    };

    const htmlChild = renderToStaticMarkup(
      <EditWorkbench
        {...commonProps}
        recipe={neutralChild}
        presetDefaults={neutralChild}
      />,
    );
    const resetBtnStart = htmlChild.lastIndexOf("<button", htmlChild.indexOf("重置全部参数"));
    const resetBtnEnd = htmlChild.indexOf("</button>", resetBtnStart);
    const resetBtnHtml = htmlChild.slice(resetBtnStart, resetBtnEnd);
    expect(resetBtnHtml).not.toContain("disabled");

    const badgeStart = htmlChild.indexOf("preset-badge-pill");
    const badgeEnd = htmlChild.indexOf("</button>", badgeStart);
    expect(htmlChild.slice(badgeStart, badgeEnd)).not.toContain("原图");

    // Also verify neutral natural_portrait with an active muted V2 slot keeps Reset enabled
    const neutralNatural = makeBaseRecipe();
    const htmlMutedSlot = renderToStaticMarkup(
      <EditWorkbench
        {...commonProps}
        geometryAvailable={true}
        recipe={neutralNatural}
        presetDefaults={neutralNatural}
        activeSlotSummary="人物: 清透底妆(已静音)"
      />,
    );
    const mutedResetStart = htmlMutedSlot.lastIndexOf("<button", htmlMutedSlot.indexOf("重置全部参数"));
    const mutedResetEnd = htmlMutedSlot.indexOf("</button>", mutedResetStart);
    expect(htmlMutedSlot.slice(mutedResetStart, mutedResetEnd)).not.toContain("disabled");
  });
});

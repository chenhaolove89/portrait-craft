import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { createNeutralRecipe, defaultRelightSettings, fromPreset } from "../services/recipes";
import { DarkroomAiEnhancePanels } from "./workbench/DarkroomAiEnhancePanels";

describe("Strict Audit Round 21 regressions", () => {
  it("toggles 3D relight gizmo visibility without mutating physical or classic relight presets", () => {
    const base = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
    const flashRecipe = structuredClone(base);
    flashRecipe.adjustments.relight = {
      ...defaultRelightSettings(),
      preset: "direct_flash",
      strength: 62,
      ambient_dim: 0,
    };

    const onChange = vi.fn();
    const onToggleRelightGizmo = vi.fn();
    let capturedTree: ReactElement | null = null;

    function CapturePanel() {
      capturedTree = DarkroomAiEnhancePanels({
        recipe: flashRecipe,
        presetDefaults: base,
        acceleration: null,
        relightGizmoVisible: false,
        onToggleRelightGizmo,
        onChange,
      });
      return capturedTree;
    }

    const html = renderToStaticMarkup(<CapturePanel />);
    expect(html).toContain("画布拖拽 3D 光源定位");

    const findButtonByText = (node: unknown, needle: string): { onClick?: () => void } | null => {
      if (!node || typeof node !== "object") return null;
      if (Array.isArray(node)) {
        for (const child of node) {
          const hit = findButtonByText(child, needle);
          if (hit) return hit;
        }
        return null;
      }
      const el = node as { type?: unknown; props?: { children?: unknown; onClick?: () => void } };
      if (el.type === "button") {
        const text = JSON.stringify(el.props?.children ?? "");
        if (text.includes(needle)) return el.props ?? null;
      }
      if (el.props?.children) return findButtonByText(el.props.children, needle);
      return null;
    };

    const toggleBtn = findButtonByText(capturedTree, "画布拖拽 3D 光源定位");
    expect(toggleBtn?.onClick).toBeTypeOf("function");
    toggleBtn?.onClick?.();

    expect(onToggleRelightGizmo).toHaveBeenCalledTimes(1);
    expect(onToggleRelightGizmo).toHaveBeenCalledWith(true);
    expect(onChange).not.toHaveBeenCalled();
  });
});

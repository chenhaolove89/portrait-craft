import { describe, expect, it } from "vitest";
import { extractShortcutContext, resolveEditorKeyDown, resolveLibraryKeyDown } from "./shortcuts";

describe("retoucher keyboard shortcuts", () => {
  it("resolves canvas zoom, navigation, hold-compare, pan, and help shortcuts in edit mode", () => {
    const editCtx = extractShortcutContext(null, false, "edit");
    expect(resolveEditorKeyDown({ key: "0", code: "Digit0", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "zoom", mode: "fit" });
    expect(resolveEditorKeyDown({ key: "1", code: "Digit1", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "zoom", mode: "100" });
    expect(resolveEditorKeyDown({ key: "2", code: "Digit2", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "zoom", mode: "200" });
    expect(resolveEditorKeyDown({ key: "\\", code: "Backslash", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "hold_before_start" });
    expect(resolveEditorKeyDown({ key: " ", code: "Space", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "hold_pan_start" });
    expect(resolveEditorKeyDown({ key: "ArrowRight", code: "ArrowRight", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "navigate", delta: 1 });
    expect(resolveEditorKeyDown({ key: "?", code: "Slash", ctrlKey: false, metaKey: false, altKey: false, shiftKey: true, repeat: false }, editCtx)).toEqual({ type: "toggle_shortcuts_help" });
  });

  it("suppresses shortcuts when typing in text inputs or when modal/non-edit guards apply", () => {
    const sliderCtx = { isEditingText: false, isRangeSlider: true, hasModalOpen: false, mode: "edit" as const };
    expect(resolveEditorKeyDown({ key: "ArrowLeft", code: "ArrowLeft", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, sliderCtx)).toBeNull();
    expect(resolveEditorKeyDown({ key: "1", code: "Digit1", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, sliderCtx)).toEqual({ type: "zoom", mode: "100" });

    const inputCtx = { isEditingText: true, isRangeSlider: false, hasModalOpen: false, mode: "edit" as const };
    expect(resolveEditorKeyDown({ key: "?", code: "Slash", ctrlKey: false, metaKey: false, altKey: false, shiftKey: true, repeat: false }, inputCtx)).toBeNull();
    expect(resolveEditorKeyDown({ key: "\\", code: "Backslash", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, inputCtx)).toBeNull();

    const modalCtx = { isEditingText: false, isRangeSlider: false, hasModalOpen: true, mode: "edit" as const };
    expect(resolveEditorKeyDown({ key: "1", code: "Digit1", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, modalCtx)).toBeNull();
    expect(resolveEditorKeyDown({ key: "?", code: "Slash", ctrlKey: false, metaKey: false, altKey: false, shiftKey: true, repeat: false }, modalCtx)).toEqual({ type: "toggle_shortcuts_help" });
  });

  it("leaves Space free to activate focused interactive form controls and ARIA widgets", () => {
    const spaceKey = {
      key: " ",
      code: "Space",
      ctrlKey: false,
      metaKey: false,
      altKey: false,
      shiftKey: false,
      repeat: false,
    };

    const controls: EventTarget[] = [
      { tagName: "BUTTON" } as unknown as EventTarget,
      { tagName: "INPUT", type: "checkbox" } as unknown as EventTarget,
      { tagName: "INPUT", type: "radio" } as unknown as EventTarget,
      { tagName: "SELECT" } as unknown as EventTarget,
      { tagName: "SUMMARY" } as unknown as EventTarget,
      { tagName: "A", href: "#top" } as unknown as EventTarget,
      { tagName: "DIV", role: "switch" } as unknown as EventTarget,
      { tagName: "SPAN", getAttribute: (attr: string) => (attr === "role" ? "tab" : null) } as unknown as EventTarget,
      { tagName: "DIV", closest: () => ({ tagName: "BUTTON" }) } as unknown as EventTarget,
    ];

    for (const control of controls) {
      const ctx = extractShortcutContext(control, false, "edit");
      expect(ctx.isInteractiveControl).toBe(true);
      expect(resolveEditorKeyDown(spaceKey, ctx)).toBeNull();
    }

    const canvasCtx = extractShortcutContext({ tagName: "DIV" } as unknown as EventTarget, false, "edit");
    expect(canvasCtx.isInteractiveControl).toBe(false);
    expect(resolveEditorKeyDown(spaceKey, canvasCtx)).toEqual({ type: "hold_pan_start" });
  });

  it("exempts custom ARIA role=slider dividers from Left/Right photo navigation", () => {
    const leftKey = { key: "ArrowLeft", code: "ArrowLeft", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false };
    const rightKey = { key: "ArrowRight", code: "ArrowRight", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false };

    const sliders: EventTarget[] = [
      { tagName: "DIV", role: "slider" } as unknown as EventTarget,
      { tagName: "DIV", getAttribute: (attr: string) => (attr === "role" ? "slider" : null) } as unknown as EventTarget,
      { tagName: "SPAN", closest: (selector: string) => (selector.includes("slider") ? { tagName: "DIV" } : null) } as unknown as EventTarget,
    ];

    for (const slider of sliders) {
      const ctx = extractShortcutContext(slider, false, "edit");
      expect(ctx.isRangeSlider).toBe(true);
      expect(ctx.isInteractiveControl).toBe(true);
      expect(resolveEditorKeyDown(leftKey, ctx)).toBeNull();
      expect(resolveEditorKeyDown(rightKey, ctx)).toBeNull();
    }

    const canvasCtx = extractShortcutContext({ tagName: "DIV" } as unknown as EventTarget, false, "edit");
    expect(resolveEditorKeyDown(leftKey, canvasCtx)).toEqual({ type: "navigate", delta: -1 });
    expect(resolveEditorKeyDown(rightKey, canvasCtx)).toEqual({ type: "navigate", delta: 1 });
  });

  it("resolves P/X/U/1-5 and Arrow navigation shortcuts in library culling mode", () => {
    const libCtx = extractShortcutContext({ tagName: "DIV" } as unknown as EventTarget, false, "library");
    expect(resolveLibraryKeyDown({ key: "p", code: "KeyP", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, libCtx)).toEqual({ type: "flag", flag: "keep" });
    expect(resolveLibraryKeyDown({ key: "X", code: "KeyX", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, libCtx)).toEqual({ type: "flag", flag: "reject" });
    expect(resolveLibraryKeyDown({ key: "u", code: "KeyU", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, libCtx)).toEqual({ type: "flag", flag: "none" });
    expect(resolveLibraryKeyDown({ key: "5", code: "Digit5", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, libCtx)).toEqual({ type: "rating", rating: 5 });
    expect(resolveLibraryKeyDown({ key: "6", code: "Digit6", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, libCtx)).toEqual({ type: "color_label", colorLabel: "red" });
    expect(resolveLibraryKeyDown({ key: "0", code: "Digit0", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, libCtx)).toEqual({ type: "color_label", colorLabel: "purple" });
    expect(resolveLibraryKeyDown({ key: "ArrowRight", code: "ArrowRight", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, libCtx)).toEqual({ type: "navigate", delta: 1 });

    const typingCtx = { isEditingText: true, isRangeSlider: false, hasModalOpen: false, mode: "library" as const };
    expect(resolveLibraryKeyDown({ key: "p", code: "KeyP", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, typingCtx)).toBeNull();
  });

  it("resolves P0 manual tooling shortcuts C, L, I, [, ], Enter, and Escape", () => {
    const editCtx = extractShortcutContext({ tagName: "DIV" } as unknown as EventTarget, false, "edit");
    expect(resolveEditorKeyDown({ key: "c", code: "KeyC", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "tool", tool: "crop" });
    expect(resolveEditorKeyDown({ key: "l", code: "KeyL", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "tool", tool: "liquify" });
    expect(resolveEditorKeyDown({ key: "i", code: "KeyI", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "tool", tool: "eyedropper" });
    expect(resolveEditorKeyDown({ key: "[", code: "BracketLeft", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "brush_size", delta: -1 });
    expect(resolveEditorKeyDown({ key: "]", code: "BracketRight", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "brush_size", delta: 1 });
    expect(resolveEditorKeyDown({ key: "Escape", code: "Escape", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "cancel_active_tool" });
    expect(resolveEditorKeyDown({ key: "Enter", code: "Enter", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, repeat: false }, editCtx)).toEqual({ type: "confirm_active_tool" });
  });
});

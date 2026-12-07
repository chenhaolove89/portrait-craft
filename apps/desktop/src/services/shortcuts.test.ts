import { describe, expect, it } from "vitest";
import { extractShortcutContext, resolveEditorKeyDown } from "./shortcuts";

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
});

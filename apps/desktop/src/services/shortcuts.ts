import { tr } from "../i18n";
import type { CullColorLabel } from "./culling";

export interface ShortcutContext {
  isEditingText: boolean;
  isRangeSlider: boolean;
  isInteractiveControl?: boolean;
  hasModalOpen: boolean;
  mode: "library" | "edit" | "delivery";
}

const INTERACTIVE_ROLES = new Set([
  "button",
  "checkbox",
  "radio",
  "switch",
  "tab",
  "menuitem",
  "option",
  "slider",
]);
const INTERACTIVE_SELECTOR =
  'button, summary, a[href], select, input[type="checkbox"], input[type="radio"], ' +
  'input[type="button"], input[type="submit"], input[type="reset"], ' +
  '[role="button"], [role="checkbox"], [role="radio"], [role="switch"], ' +
  '[role="tab"], [role="menuitem"], [role="option"], [role="slider"]';

export function extractShortcutContext(target: EventTarget | null, hasModalOpen: boolean, mode: "library" | "edit" | "delivery"): ShortcutContext {
  const hasDom = typeof HTMLElement !== "undefined";
  const el =
    hasDom && target instanceof HTMLElement
      ? target
      : target && typeof target === "object" && "tagName" in target
        ? (target as {
            tagName?: string;
            type?: string;
            href?: string;
            role?: string | null;
            isContentEditable?: boolean;
            getAttribute?: (name: string) => string | null;
            closest?: (selector: string) => unknown;
          })
        : null;
  const tag = (el?.tagName ?? "").toUpperCase();
  const inputType = tag === "INPUT" && el && "type" in el ? String(el.type ?? "").toLowerCase() : "";
  const roleAttr = (
    el && "getAttribute" in el && typeof el.getAttribute === "function"
      ? el.getAttribute("role")
      : el && "role" in el
        ? el.role
        : null
  )?.toLowerCase();
  const hasAncestor = (selector: string) =>
    Boolean(el && "closest" in el && typeof el.closest === "function" && el.closest(selector));
  const isRangeSlider = Boolean(
    (tag === "INPUT" && inputType === "range") ||
      roleAttr === "slider" ||
      hasAncestor('[role="slider"]'),
  );
  const isInteractiveControl = Boolean(
    el &&
      (tag === "BUTTON" ||
        tag === "SELECT" ||
        tag === "SUMMARY" ||
        (tag === "A" && Boolean(
          ("getAttribute" in el && typeof el.getAttribute === "function" && el.getAttribute("href") !== null) ||
          ("href" in el && Boolean(el.href)),
        )) ||
        (tag === "INPUT" && ["checkbox", "radio", "button", "submit", "reset", "range"].includes(inputType)) ||
        (roleAttr ? INTERACTIVE_ROLES.has(roleAttr) : false) ||
        hasAncestor(INTERACTIVE_SELECTOR)),
  );
  const isEditingText = Boolean(
    el &&
      (el.isContentEditable ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        (tag === "INPUT" && !isRangeSlider && !["checkbox", "radio", "button", "submit", "reset"].includes(inputType))),
  );
  return { isEditingText, isRangeSlider, isInteractiveControl, hasModalOpen, mode };
}

export type WorkbenchShortcutAction =
  | { type: "zoom"; mode: "fit" | "100" | "200" }
  | { type: "navigate"; delta: -1 | 1 }
  | { type: "toggle_shortcuts_help" }
  | { type: "hold_before_start" }
  | { type: "hold_pan_start" }
  | { type: "brush_size"; delta: -1 | 1 }
  | { type: "tool"; tool: "crop" | "liquify" | "eyedropper" | "frequency_separation" }
  | { type: "toggle_clipping_warning" }
  | { type: "cancel_active_tool" }
  | { type: "confirm_active_tool" };

export type LibraryShortcutAction =
  | { type: "toggle_shortcuts_help" }
  | { type: "navigate"; delta: -1 | 1 }
  | { type: "flag"; flag: "keep" | "reject" | "none" }
  | { type: "rating"; rating: 1 | 2 | 3 | 4 | 5 }
  | { type: "color_label"; colorLabel: Exclude<CullColorLabel, "none"> };

const COLOR_SHORTCUTS: Record<string, Exclude<CullColorLabel, "none">> = {
  "6": "red",
  "7": "yellow",
  "8": "green",
  "9": "blue",
  "0": "purple",
};

export function resolveLibraryKeyDown(
  event: Pick<KeyboardEvent, "key" | "code" | "ctrlKey" | "metaKey" | "altKey" | "shiftKey" | "repeat">,
  ctx: ShortcutContext,
): LibraryShortcutAction | null {
  if (ctx.isEditingText) return null;
  if (event.key === "?" || (event.shiftKey && event.code === "Slash")) {
    if (!event.ctrlKey && !event.metaKey && !event.altKey) {
      return { type: "toggle_shortcuts_help" };
    }
  }
  if (ctx.hasModalOpen || ctx.mode !== "library") return null;
  if (event.ctrlKey || event.metaKey || event.altKey) return null;

  const lower = event.key.toLowerCase();
  if (!event.repeat) {
    if (lower === "p") return { type: "flag", flag: "keep" };
    if (lower === "x") return { type: "flag", flag: "reject" };
    if (lower === "u") return { type: "flag", flag: "none" };
    if (!event.shiftKey && ["1", "2", "3", "4", "5"].includes(event.key)) {
      return { type: "rating", rating: Number(event.key) as 1 | 2 | 3 | 4 | 5 };
    }
    if (!event.shiftKey && event.key in COLOR_SHORTCUTS) {
      return { type: "color_label", colorLabel: COLOR_SHORTCUTS[event.key] };
    }
  }
  if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && !ctx.isRangeSlider) {
    return { type: "navigate", delta: event.key === "ArrowLeft" ? -1 : 1 };
  }
  return null;
}

export function resolveEditorKeyDown(
  event: Pick<KeyboardEvent, "key" | "code" | "ctrlKey" | "metaKey" | "altKey" | "shiftKey" | "repeat">,
  ctx: ShortcutContext,
): WorkbenchShortcutAction | null {
  if (ctx.isEditingText) return null;
  if (event.key === "?" || (event.shiftKey && event.code === "Slash")) {
    if (!event.ctrlKey && !event.metaKey && !event.altKey) {
      return { type: "toggle_shortcuts_help" };
    }
  }
  if (ctx.hasModalOpen || ctx.mode !== "edit") return null;
  if (event.ctrlKey || event.metaKey || event.altKey) return null;

  if (event.key === "\\" || event.code === "Backslash") {
    return { type: "hold_before_start" };
  }
  if (event.code === "Space" && !ctx.isRangeSlider && !ctx.isInteractiveControl) {
    return { type: "hold_pan_start" };
  }
  if (!event.shiftKey && !event.repeat) {
    if (event.key === "0") return { type: "zoom", mode: "fit" };
    if (event.key === "1") return { type: "zoom", mode: "100" };
    if (event.key === "2") return { type: "zoom", mode: "200" };
    const lower = event.key.toLowerCase();
    if (lower === "c") return { type: "tool", tool: "crop" };
    if (lower === "l") return { type: "tool", tool: "liquify" };
    if (lower === "f") return { type: "tool", tool: "frequency_separation" };
    if (lower === "i") return { type: "tool", tool: "eyedropper" };
    if (lower === "j") return { type: "toggle_clipping_warning" };
  }
  if ((event.key === "[" || event.code === "BracketLeft") && !event.altKey) {
    return { type: "brush_size", delta: -1 };
  }
  if ((event.key === "]" || event.code === "BracketRight") && !event.altKey) {
    return { type: "brush_size", delta: 1 };
  }
  if (event.key === "Escape") {
    return { type: "cancel_active_tool" };
  }
  if (event.key === "Enter" && !ctx.isInteractiveControl && !ctx.isRangeSlider) {
    return { type: "confirm_active_tool" };
  }
  if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && !ctx.isRangeSlider) {
    return { type: "navigate", delta: event.key === "ArrowLeft" ? -1 : 1 };
  }
  return null;
}

export const SHORTCUT_GROUPS = [
  {
    get title() { return tr("shortcuts.canvasView"); },
    items: [
      { keys: ["\\"], get desc() { return tr("shortcuts.holdToCompareWithTheOriginal"); } },
      { get keys() { return ["Space", tr("shortcuts.drag")]; }, get desc() { return tr("shortcuts.panTheZoomedCanvasOnBoth"); } },
      { get keys() { return [tr("shortcuts.scrollWheel")]; }, get desc() { return tr("shortcuts.zoomAroundThePointer"); } },
      { keys: ["0"], get desc() { return tr("shortcuts.fitToScreen"); } },
      { keys: ["1"], get desc() { return tr("shortcuts.toggle100NativeDetailView"); } },
      { keys: ["2"], get desc() { return tr("shortcuts.toggle200PixelView"); } },
      { keys: ["C"], get desc() { return tr("shortcuts.toggleCropAndStraighten"); } },
      { keys: ["L"], get desc() { return tr("shortcuts.toggleManualLiquify"); } },
      { keys: ["F"], get desc() { return tr("shortcuts.toggleTwoLayerFrequencySeparationBrushes"); } },
      { keys: ["I"], get desc() { return tr("shortcuts.toggleWhiteBalanceEyedropper"); } },
      { keys: ["J"], get desc() { return tr("shortcuts.toggleHighlightAndShadowClippingWarnings"); } },
      { keys: ["[" , "]"], get desc() { return tr("shortcuts.decreaseOrIncreaseLiquifyDodgeAnd"); } },
    ],
  },
  {
    get title() { return tr("shortcuts.cullingAndRetouching"); },
    items: [
      { keys: ["P"], get desc() { return tr("shortcuts.togglePickInTheLibrary"); } },
      { keys: ["X"], get desc() { return tr("shortcuts.toggleRejectInTheLibrary"); } },
      { keys: ["U"], get desc() { return tr("shortcuts.clearPickOrRejectInThe"); } },
      { keys: ["1–5"], get desc() { return tr("shortcuts.rateTheCurrentLibraryPhotoFrom"); } },
      { keys: ["6–0"], get desc() { return tr("shortcuts.toggleRedYellowGreenBlueOr"); } },
      { keys: ["←", "→"], get desc() { return tr("shortcuts.previousOrNextPhoto"); } },
      { get keys() { return [tr("shortcuts.doubleClickNameOrDot")]; }, get desc() { return tr("shortcuts.resetThisParameterToTheCurrent"); } },
      { keys: ["Ctrl", "A"], get desc() { return tr("shortcuts.selectAllVisiblePhotos"); } },
      { keys: ["Ctrl", "Shift", "C"], get desc() { return tr("shortcuts.copyEditsExceptPerPhotoBrush"); } },
      { keys: ["Ctrl", "Shift", "V"], get desc() { return tr("shortcuts.pasteEditsToTheCurrentPhoto"); } },
      { keys: ["Ctrl", "Z"], get desc() { return tr("shortcuts.undoLastAdjustment"); } },
      { keys: ["Ctrl", "Shift", "Z"], get desc() { return tr("shortcuts.redoAdjustmentOrCtrlY"); } },
      { keys: ["?"], get desc() { return tr("shortcuts.toggleShortcutReference"); } },
    ],
  },
] as const;

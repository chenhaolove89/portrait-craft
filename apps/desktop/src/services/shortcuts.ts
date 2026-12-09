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
    title: "画布与比对",
    items: [
      { keys: ["\\"], desc: "按住瞬间对比原图，松手恢复" },
      { keys: ["Space", "拖拽"], desc: "抓手平移放大画布（双屏联动）" },
      { keys: ["滚轮"], desc: "以指针为中心平滑缩放画布" },
      { keys: ["0"], desc: "适应屏幕全局预览" },
      { keys: ["1"], desc: "切换 100% 原生高清 ROI" },
      { keys: ["2"], desc: "切换 200% 超清像素检视" },
      { keys: ["C"], desc: "进入 / 退出裁切与拉直工具" },
      { keys: ["L"], desc: "进入 / 退出手工液化工具" },
      { keys: ["F"], desc: "进入 / 退出手工高低频分离双层画笔" },
      { keys: ["I"], desc: "开启 / 关闭白平衡吸管取点" },
      { keys: ["J"], desc: "开启 / 关闭高光死白与阴影死黑警示" },
      { keys: ["[" , "]"], desc: "缩小 / 放大液化、中性灰或局部画笔半径" },
    ],
  },
  {
    title: "选片与精修",
    items: [
      { keys: ["P"], desc: "图库中快速标为留片（再次按下取消）" },
      { keys: ["X"], desc: "图库中快速标为弃片（再次按下取消）" },
      { keys: ["U"], desc: "图库中快速取消留片 / 弃片标记" },
      { keys: ["1–5"], desc: "图库中为当前照片评 1 至 5 星" },
      { keys: ["6–0"], desc: "图库中快速切换红/黄/绿/蓝/紫色标" },
      { keys: ["←", "→"], desc: "快速切换上一张 / 下一张照片" },
      { keys: ["双击名称 / 圆点"], desc: "一键恢复该参数的当前预设默认值" },
      { keys: ["Ctrl", "A"], desc: "全选当前可见照片" },
      { keys: ["Ctrl", "Shift", "C"], desc: "复制当前照片精修参数（不含单图笔刷）" },
      { keys: ["Ctrl", "Shift", "V"], desc: "粘贴已复制的精修参数到当前照片" },
      { keys: ["Ctrl", "Z"], desc: "撤销上一步调节" },
      { keys: ["Ctrl", "Shift", "Z"], desc: "重做调节（或 Ctrl+Y）" },
      { keys: ["?"], desc: "打开 / 关闭快捷键速查" },
    ],
  },
] as const;

export interface ShortcutContext {
  isEditingText: boolean;
  isRangeSlider: boolean;
  hasModalOpen: boolean;
  mode: "library" | "edit" | "delivery";
}

export function extractShortcutContext(target: EventTarget | null, hasModalOpen: boolean, mode: "library" | "edit" | "delivery"): ShortcutContext {
  const hasDom = typeof HTMLElement !== "undefined";
  const el =
    hasDom && target instanceof HTMLElement
      ? target
      : target && typeof target === "object" && "tagName" in target
        ? (target as { tagName?: string; type?: string; isContentEditable?: boolean })
        : null;
  const tag = (el?.tagName ?? "").toUpperCase();
  const inputType = tag === "INPUT" && el && "type" in el ? String(el.type ?? "") : "";
  const isRangeSlider = tag === "INPUT" && inputType === "range";
  const isEditingText = Boolean(
    el &&
      (el.isContentEditable ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        (tag === "INPUT" && !isRangeSlider && !["checkbox", "radio", "button", "submit"].includes(inputType))),
  );
  return { isEditingText, isRangeSlider, hasModalOpen, mode };
}

export type WorkbenchShortcutAction =
  | { type: "zoom"; mode: "fit" | "100" | "200" }
  | { type: "navigate"; delta: -1 | 1 }
  | { type: "toggle_shortcuts_help" }
  | { type: "hold_before_start" }
  | { type: "hold_pan_start" };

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
  if (event.code === "Space" && !ctx.isRangeSlider) {
    return { type: "hold_pan_start" };
  }
  if (!event.shiftKey && !event.repeat) {
    if (event.key === "0") return { type: "zoom", mode: "fit" };
    if (event.key === "1") return { type: "zoom", mode: "100" };
    if (event.key === "2") return { type: "zoom", mode: "200" };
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
    ],
  },
  {
    title: "选片与精修",
    items: [
      { keys: ["←", "→"], desc: "在胶片带快速切换上一张 / 下一张" },
      { keys: ["双击名称 / 圆点"], desc: "一键恢复该参数的当前预设默认值" },
      { keys: ["Ctrl", "A"], desc: "全选当前可见胶片照片" },
      { keys: ["Ctrl", "Z"], desc: "撤销上一步调节" },
      { keys: ["Ctrl", "Shift", "Z"], desc: "重做调节（或 Ctrl+Y）" },
      { keys: ["?"], desc: "打开 / 关闭快捷键速查" },
    ],
  },
] as const;

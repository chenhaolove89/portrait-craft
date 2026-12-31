import { useEffect, useState } from "react";

// Native range inputs keep producing changes during a stationary press and
// may release outside the panel. Only defer the automatic full render. The
// recipe, GPU preview, keyboard and explicit refresh still update normally.
export function watchPreviewSliders(host: Window, onDrag: (active: boolean) => void) {
  let drag: { id: number; input: HTMLInputElement } | null = null;
  function finish() {
    if (drag) {
      drag = null;
      onDrag(false);
    }
  }
  function down(event: PointerEvent) {
    if (event.button !== 0 || !event.isPrimary) return;
    const input = event.target;
    if (!(input instanceof HTMLInputElement) || input.type !== "range" ||
        input.disabled || !input.closest('[data-preview-on-release="true"]')) {
      finish();
      return;
    }
    drag = { id: event.pointerId, input };
    onDrag(true);
  }
  function release(event: PointerEvent) {
    if (drag?.id === event.pointerId) finish();
  }
  function move(event: PointerEvent) {
    // A native range can deliver zero-button moves while its thumb is still
    // tracking. Only infer a missed release after leaving the inactive range.
    if (drag?.id !== event.pointerId || event.buttons !== 0) return;
    const { input } = drag;
    if (event.target !== input && !input.hasPointerCapture(event.pointerId) && !input.matches(":active")) finish();
  }
  function key(event: KeyboardEvent) {
    if (drag && event.target === drag.input && /^(Arrow(Left|Right|Up|Down)|Home|End|PageUp|PageDown)$/.test(event.key)) {
      finish();
    }
  }
  const capture = { capture: true };
  host.addEventListener("pointerdown", down, capture);
  host.addEventListener("pointerup", release, capture);
  host.addEventListener("pointercancel", release, capture);
  host.addEventListener("lostpointercapture", release, capture);
  host.addEventListener("pointermove", move, capture);
  host.addEventListener("keydown", key, capture);
  host.addEventListener("blur", finish);
  host.document.addEventListener("visibilitychange", finish);
  return () => {
    host.removeEventListener("pointerdown", down, capture);
    host.removeEventListener("pointerup", release, capture);
    host.removeEventListener("pointercancel", release, capture);
    host.removeEventListener("lostpointercapture", release, capture);
    host.removeEventListener("pointermove", move, capture);
    host.removeEventListener("keydown", key, capture);
    host.removeEventListener("blur", finish);
    host.document.removeEventListener("visibilitychange", finish);
    finish();
  };
}

export function usePreviewSliderDrag(source: string | null | undefined): boolean {
  const [dragging, setDragging] = useState(false);
  useEffect(() => {
    if (!source) return;
    return watchPreviewSliders(window, setDragging);
  }, [source]);
  return dragging;
}

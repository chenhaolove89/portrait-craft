// Exercise production range tracking with trusted AppKit events before the
// expensive model download. No simulated button flags, no page network calls.
import { watchPreviewSliders } from "../apps/desktop/src/services/usePreviewSliderDrag";

type Bridge = { postMessage(value: unknown): Promise<unknown> };
type TestWindow = Window & { webkit: { messageHandlers: { hold: Bridge; release: Bridge } } };
const wait = (ms: number) => new Promise(resolve => window.setTimeout(resolve, ms));

export async function run() {
  const bridge = (window as unknown as TestWindow).webkit.messageHandlers;
  const input = document.querySelector<HTMLInputElement>("input[type=range]")!;
  const events: unknown[] = [];
  const changes: boolean[] = [];
  const values: number[] = [];
  const trace = (e: PointerEvent) => {
    if (e.isTrusted && events.length < 32) {
      events.push({
        type: e.type, pointer: e.pointerType, id: e.pointerId, button: e.button,
        buttons: e.buttons, primary: e.isPrimary, range: e.target === input,
        captured: input.hasPointerCapture(e.pointerId), active: input.matches(":active"),
      });
    }
  };
  const types = ["pointerdown", "pointermove", "pointerup", "pointercancel", "gotpointercapture", "lostpointercapture"] as const;
  for (const type of types) window.addEventListener(type, trace, true);
  input.addEventListener("input", e => { if (e.isTrusted) values.push(input.valueAsNumber); });
  const stop = watchPreviewSliders(window, active => {
    changes.push(active);
    events.push({ tracking: active });
  });
  await wait(250);
  const r = input.getBoundingClientRect();
  const y = r.y + r.height / 2;
  let held: boolean[] = [];
  try {
    await bridge.hold.postMessage([r.right - 7, y, r.left + 1, y]);
    try {
      for (let t = 0; values.at(-1) !== 0 && t < 100; t++) await wait(50);
      await wait(750);
      held = changes.slice();
    } finally {
      await bridge.release.postMessage(true);
    }
    for (let t = 0; !changes.includes(false) && t < 100; t++) await wait(50);
    await wait(100);
    return { events, held, released: changes.slice(), values };
  } finally {
    stop();
    for (const type of types) window.removeEventListener(type, trace, true);
  }
}

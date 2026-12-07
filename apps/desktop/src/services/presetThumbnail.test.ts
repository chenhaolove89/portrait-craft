import { afterEach, describe, expect, it, vi } from "vitest";
import { createPresetThumbnail } from "./recipes";

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("preset thumbnail generation", () => {
  it("bounds a decoded preview to 160 × 100 without upscaling distortion", async () => {
    class FakeImage {
      naturalWidth = 320;
      naturalHeight = 200;
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    const drawImage = vi.fn();
    const context = { fillStyle: "", fillRect: vi.fn(), drawImage };
    vi.stubGlobal("Image", FakeImage);
    vi.stubGlobal("document", { createElement: () => ({
      width: 0, height: 0, getContext: () => context,
      toDataURL: () => "data:image/jpeg;base64,AAAA",
    }) });
    await expect(createPresetThumbnail("data:image/png;base64,AAAA")).resolves.toBe("data:image/jpeg;base64,AAAA");
    expect(drawImage).toHaveBeenCalledWith(expect.any(FakeImage), 0, 0, 160, 100);
    await expect(createPresetThumbnail("https://example.invalid/image")).resolves.toBeUndefined();
  });

  it("times out unavailable image decoding so saving can continue", async () => {
    vi.useFakeTimers();
    class UnavailableImage {
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      set src(_value: string) { /* Simulate a renderer that cannot decode in the background. */ }
    }
    vi.stubGlobal("Image", UnavailableImage);
    const result = createPresetThumbnail("data:image/jpeg;base64,AAAA");
    const assertion = expect(result).rejects.toThrow(/timed out/);
    await vi.advanceTimersByTimeAsync(2501);
    await assertion;
  });
});

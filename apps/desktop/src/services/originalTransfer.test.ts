import { describe, expect, it, vi } from "vitest";
import { saveOriginalFile } from "./originalTransfer";

describe("original file download", () => {
  it("streams the response into the file the user explicitly chose", async () => {
    const received: number[] = [];
    const createWritable = vi.fn().mockResolvedValue(new WritableStream<Uint8Array>({
      write(chunk) { received.push(...chunk); },
    }));
    const download = vi.fn().mockResolvedValue(new Response(Uint8Array.from([255, 216, 255, 224])));
    const picker = vi.fn(async () => {
      expect(download).not.toHaveBeenCalled();
      return { createWritable };
    });
    const saved = await saveOriginalFile(
      download, "外 景.jpg", picker,
    );
    expect(saved).toBe(true);
    expect(picker).toHaveBeenCalledWith({ suggestedName: "外 景.jpg" });
    expect(createWritable).toHaveBeenCalledOnce();
    expect(received).toEqual([255, 216, 255, 224]);
  });

  it("does not fall back to another destination when the user cancels", async () => {
    const picker = vi.fn().mockRejectedValue(new DOMException("Cancelled", "AbortError"));
    const download = vi.fn();
    await expect(saveOriginalFile(download, "portrait.dng", picker)).resolves.toBe(false);
    expect(picker).toHaveBeenCalledOnce();
    expect(download).not.toHaveBeenCalled();
  });

  it("requires a readable response stream for the streaming save path", async () => {
    const picker = vi.fn().mockResolvedValue({
      createWritable: () => Promise.resolve(new WritableStream()),
    });
    const response = new Response(null);
    Object.defineProperty(response, "body", { value: null });
    await expect(saveOriginalFile(async () => response, "portrait.dng", picker)).rejects.toThrow("流式读取");
  });
});

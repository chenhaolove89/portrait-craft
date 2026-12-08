import { describe, expect, it } from "vitest";
import { previewDeliveryFilenames, renderExportStem, sanitizeFilenameStem } from "./deliveryNaming";

describe("deliveryNaming", () => {
  it("renders composable tokens with zero-padded sequence, date, preset and rating", () => {
    const stem = renderExportStem(
      { enabled: true, pattern: "{date}_{preset}_{rating}_{seq:03}_{orig}", seq_start: 1, date_str: "20261208" },
      { origStem: "DSC08211", seq: 3, presetName: "commercial_portrait", rating: 5 },
    );
    expect(stem).toBe("20261208_commercial_portrait_5star_003_DSC08211");
  });

  it("sanitizes path traversal, illegal characters and Windows reserved device names", () => {
    const cleaned = renderExportStem(
      { enabled: true, pattern: "../../evil:name*?<>{orig}", seq_start: 1 },
      { origStem: "IMG_01", seq: 1, presetName: "studio", rating: 0 },
    );
    expect(cleaned).not.toContain("..");
    expect(cleaned).not.toMatch(/[\\/:*?"<>|]/);
    expect(sanitizeFilenameStem("CON")).toBe("_CON");
    expect(sanitizeFilenameStem("   ...   ", "fallback_name")).toBe("fallback_name");
  });

  it("previews first 3 filenames and auto-deduplicates collisions within one batch", () => {
    const list = previewDeliveryFilenames(
      [
        { path: "D:/shoot/A.ARW", presetName: "studio", rating: 5 },
        { path: "D:/shoot/B.ARW", presetName: "studio", rating: 5 },
        { path: "D:/shoot/C.ARW", presetName: "studio", rating: 4 },
        { path: "D:/shoot/D.ARW", presetName: "studio", rating: 3 },
      ],
      { enabled: true, pattern: "CLIENT_{rating}", seq_start: 1 },
      "jpg",
      { limit: 3 },
    );
    expect(list).toHaveLength(3);
    expect(list.map((item) => item.outputName)).toEqual([
      "CLIENT_5star.jpg",
      "CLIENT_5star_2.jpg",
      "CLIENT_4star.jpg",
    ]);
  });
});

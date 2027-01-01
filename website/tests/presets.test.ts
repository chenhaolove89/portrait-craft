import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parsePresetInputAsync, toPc2PresetData, encodeShareCode } from "../src/data/presets";
import { buildPcPresetV2Json, encodePc2ShareCode, decodePc2ShareCode, type Pc2PresetData } from "../src/data/shareCodeV2";
import { officialDisplay } from "../src/data/officialPresets";

const feed = JSON.parse(readFileSync("public/community-presets-feed.json", "utf8"));
const preset: Pc2PresetData = {
  name: "落日余晖", kind: "scene", category: "春の色", tags: ["夜景"], description: "やさしい光",
  author: { name: "摄影师小林", license: null }, scopes: ["scene.tone_color"],
  default_strength: 1, child_safe: false, strengths: {}, adjustments: { contrast: 0.08 },
};

describe("preset data stays separate from translated display text", () => {
  it.each(["落日余晖", "花びらの光", "未命名预设", "社区分享"])("preserves %s through PC1, PC2, URL and file export", async (name) => {
    const payload = { ...preset, name };
    const code = await encodePc2ShareCode(payload);
    const card = await parsePresetInputAsync("https://example.test/ja/?preset=" + code + "#download");
    expect(officialDisplay(feed, code, "ja")).toBeUndefined();
    expect(toPc2PresetData(card)).toMatchObject(payload);
    const file = buildPcPresetV2Json(toPc2PresetData(card));
    const parsed = JSON.parse(file);
    expect(parsed).toMatchObject({ name, category: preset.category, author: preset.author, tags: preset.tags });
    expect(parsed.id).toMatch(/^community:scene:preset_[a-f\d]+$/);
    expect((await parsePresetInputAsync(file)).name).toBe(name);
    expect((await parsePresetInputAsync(encodeShareCode(card))).name).toBe(name);
  });

  it("keeps ASCII ids compatible and non-Latin names distinct", () => {
    const id = (name: string) => JSON.parse(buildPcPresetV2Json({ ...preset, name })).id;
    expect(id("Soft light")).toBe("community:scene:soft_light");
    expect(id("青空")).not.toBe(id("落日"));
    expect(id("青空")).toBe(id("青空"));
  });

  it("applies official metadata only to exact codes and leaves their author and payload intact", async () => {
    for (const entry of feed.entries) {
      const raw = await decodePc2ShareCode(entry.share_code);
      const original = structuredClone(raw);
      for (const lang of ["en", "ja"] as const) {
        const display = officialDisplay(feed, entry.share_code, lang);
        expect(display?.name).toBe(feed.display[entry.id][lang].name);
        expect(display).not.toHaveProperty("author");
        expect(display?.name).not.toBe(raw.name);
      }
      expect(raw).toEqual(original);
      expect(JSON.parse(buildPcPresetV2Json(raw))).toMatchObject({ name: raw.name, author: raw.author });
    }
  });

  it("classifies invalid presets without embedding translated errors", async () => {
    await expect(parsePresetInputAsync("")).rejects.toMatchObject({ code: "empty" });
    await expect(parsePresetInputAsync("{}")).rejects.toMatchObject({ code: "missingPayload" });
    await expect(decodePc2ShareCode("PC2-")).rejects.toMatchObject({ code: "invalidPc2" });
    await expect(decodePc2ShareCode("PC2-" + "A".repeat(65536))).rejects.toMatchObject({ code: "tooLong" });
  });
});

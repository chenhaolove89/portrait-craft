/// <reference types="vite/client" />
import { afterEach, describe, expect, it, vi } from "vitest";
import ts from "typescript";
import {
  formatDate, formatNumber, initializeLanguage, finishLanguageMigration, locale,
  messages, photoUnit, refreshSystemLanguage, resolveLanguage, setLanguage, tr, type Locale,
} from "./index";
import { historyMessage, readHistoryLabel, renderHistoryLabel } from "./history";
import { nativeMessage } from "./native";
import { hasIssue, manualTags, tagTone, wasManual } from "./cullLegacy";
import { cullTags, recommendation } from "../services/cullPresentation";
import { errorDetail } from "../services/errorDetail";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import { catalogText, modelText } from "../services/modelText";
import { SKIN_WHITENING_SPECS } from "../services/parameterRegistry";
import { presetText, builtins, classicDescription } from "../services/presetText";
import { CLASSIC_PRESET_NAMES, createRecipeBundle, createSavedRecipe, encodePresetShareCode,
  parsePresetShareCode, parseRecipeBundle } from "../services/recipes";
import { encodePc2ShareCode, decodePc2ShareCodeOffline } from "../services/shareCodeV2";
import { makeRecipe } from "../services/testFixtures";
import { createHistory, appendHistory } from "../services/useEditHistory";
import type { BurstGroup, PhotoCullAnalysis } from "../types/api";

const locales: Locale[] = ["en", "zh-CN", "ja"];
const han = /\p{Script=Han}/u;
const fields = (text: string) => (text.match(/\{[\w:]+\}/g) ?? []).sort().join(" ");
const languageKey = "portrait-craft.language.v1";

afterEach(() => {
  vi.unstubAllGlobals();
  initializeLanguage(false);
  setLanguage("zh-CN");
});

describe("offline catalogs", () => {
  it("aligns all names and every placeholder, including repeated arguments", () => {
    const keys = Object.keys(messages.en).sort();
    expect(keys.length).toBeGreaterThan(4500);
    for (const lang of locales) {
      const catalog = messages[lang];
      expect(Object.keys(catalog).sort()).toEqual(keys);
      const issues = Object.entries(catalog).filter(([key, text]) =>
        !text.trim() || fields(text) !== fields(messages.en[key as keyof typeof catalog]));
      expect(issues).toEqual([]);
    }
    // This is an executable example in the source application's input vocabulary.
    expect(Object.keys(messages.en).filter(key => han.test(messages.en[key as keyof typeof messages.en])))
      .toEqual(["presetMigrationDialog.oneSourceNameAndValuePer"]);
  });

  it("does not embed untranslated Han text in workbench, review or service code", () => {
    const files = import.meta.glob<string>([
      "../*.tsx", "../components/**/*.tsx", "../services/**/*.ts", "../types/**/*.ts",
      "!../**/*.test.*", "!../services/fallbackPresets*.ts", "!../services/testFixtures.ts",
    ], { query: "?raw", import: "default", eager: true });
    expect(Object.keys(files).length).toBeGreaterThan(100);
    const issues: string[] = [];
    for (const [file, code] of Object.entries(files)) {
      if (!han.test(code)) continue;
      const tree = ts.createSourceFile(file, code, ts.ScriptTarget.Latest, true);
      const visit = (node: ts.Node) => {
        if ((ts.isStringLiteralLike(node) || ts.isJsxText(node) || ts.isTemplateLiteralToken(node)) && han.test(node.text)) {
          issues.push(file + " " + node.text.trim().slice(0, 80));
        }
        ts.forEachChild(node, visit);
      };
      visit(tree);
    }
    expect(issues).toEqual([]);
  });

  it("keeps the native error code set covered without interpreting diagnostic details", () => {
    const files = import.meta.glob<string>("../../src-tauri/src/*.rs", { query: "?raw", import: "default", eager: true });
    const codes = new Set(Object.values(files).flatMap(raw => raw.match(/native\.\w+/g) ?? []));
    expect(codes.size).toBeGreaterThan(80);
    for (const code of codes) expect(messages.en).toHaveProperty([code]);
    setLanguage("ja");
    expect(nativeMessage("native.file: D:\\原片\\a.jpg")).toBe(messages.ja["native.file"] + ": D:\\原片\\a.jpg");
    expect(nativeMessage("other: detail")).toBe("other: detail");
  });

  it("updates parameter metadata and Intl output without re-importing modules", () => {
    const option = SKIN_WHITENING_SPECS[0];
    const labels = new Set<string>();
    for (const lang of locales) {
      setLanguage(lang);
      labels.add(option.label);
      expect(option.hint).toBeTruthy();
      const date = new Date("2026-05-12T06:35:00Z");
      expect(formatDate(date)).toBe(new Intl.DateTimeFormat(lang, { dateStyle: "medium", timeStyle: "short" }).format(date));
      expect(formatNumber(32100.45)).toBe(new Intl.NumberFormat(lang).format(32100.45));
      expect(formatDate("invalid")).toBe("—");
    }
    expect(labels.size).toBe(3);
    setLanguage("en");
    expect([0, 1, 2].map(photoUnit)).toEqual(["photos", "photo", "photos"]);
  });
});

describe("language selection before mounting", () => {
  it("normalizes system preferences in order", () => {
    for (const tag of ["zh-Hans", "zh-CN", "zh-SG", "zh-Hant", "zh-TW", "zh-HK", "zh-MO"]) {
      expect(resolveLanguage([tag])).toBe("zh-CN");
    }
    expect(resolveLanguage(["de", "ja_JP", "en"])).toBe("ja");
    expect(resolveLanguage(["en-GB", "ja"])).toBe("en");
    expect(resolveLanguage(["fr"])).toBe("en");
  });

  it("isolates visitor language from studio storage, and respects manual choices during async migration", () => {
    const data = new Map([["portrait-craft.workspace.v1", "{}"]]);
    const storage = { getItem: vi.fn((key: string) => data.get(key)), setItem: (k: string, v: string) => data.set(k, v) };
    const doc = { documentElement: { lang: "" }, title: "" };
    vi.stubGlobal("localStorage", storage);
    vi.stubGlobal("navigator", { languages: ["ja-JP"], language: "en" });
    vi.stubGlobal("document", doc);
    initializeLanguage(false);
    expect(data.get(languageKey)).toBe("zh-CN");
    storage.getItem.mockClear();
    initializeLanguage(true);
    expect(storage.getItem).not.toHaveBeenCalled();
    expect(doc.documentElement.lang).toBe("ja");
    expect(doc.title).toBe(messages.ja["review.title"]);
    setLanguage("en");
    expect(data.get(languageKey)).toBe("zh-CN");
    initializeLanguage(false);
    expect(doc.title).toBe(messages["zh-CN"]["app.title"]);
    data.clear();
    initializeLanguage(false);
    expect(locale()).toBe("ja");
    setLanguage("en");
    finishLanguageMigration(true);
    expect(locale()).toBe("en");
    data.clear();
    initializeLanguage(false);
    finishLanguageMigration(true);
    expect(locale()).toBe("zh-CN");
    setLanguage("system");
    vi.stubGlobal("navigator", { language: "en-US" });
    refreshSystemLanguage();
    expect(locale()).toBe("en");
    expect(data.get(languageKey)).toBe("system");
  });
});

describe("display metadata, never author or recipe data", () => {
  it("covers the full catalog and distinguishes duplicate ids in separate model manifests", () => {
    expect(Object.keys(CLASSIC_PRESET_NAMES)).toHaveLength(16);
    expect(Object.keys(builtins)).toHaveLength(74);
    expect(Object.keys(catalogText.models)).toHaveLength(35);
    expect(Object.keys(catalogText.personal_models)).toHaveLength(28);
    expect(Object.keys(catalogText.extended_onnx)).toHaveLength(14);
    for (const lang of locales) {
      setLanguage(lang);
      expect(new Set(Object.values(builtins).map(p => p.category)).size).toBe(18);
      for (const item of FALLBACK_PRESETS) {
        expect(CLASSIC_PRESET_NAMES[item.name]).toBeTruthy();
        expect(classicDescription(item)).toBeTruthy();
      }
      for (const item of Object.values(builtins)) {
        expect(item.name && item.description && item.tags.length).toBeTruthy();
      }
      for (const catalog of Object.values(catalogText)) for (const model of Object.values(catalog)) {
        expect(model.name && model.description && model.licenseNotice).toBeTruthy();
      }
      const id = "insightface-antelopev2-glintr100";
      const matches = Object.values(catalogText).flatMap(catalog => catalog[id] ? [catalog[id]] : []);
      expect(matches).toHaveLength(2);
      expect(matches[0].description).not.toBe(matches[1].description);
      expect(modelText(id, "personal_models")).toBe(catalogText.personal_models[id]);
    }
  });

  it("round-trips naming tokens, custom metadata and PC1/PC2 unchanged across languages", async () => {
    const pattern = "{orig}_{date}_{preset}_{rating}_{seq:03}";
    const recipe = { ...makeRecipe(), filename_template: { enabled: true, pattern, seq_start: 3 } };
    const preset = { ...FALLBACK_PRESETS_V2[0], builtin: false, name: "私の预设", category: "项目 A", author: { name: "作者 青" } };
    expect(presetText(preset)).toBe(preset);
    const before = JSON.stringify(preset);
    const pc1 = encodePresetShareCode({ name: preset.name, recipe });
    const pc2 = await encodePc2ShareCode(preset);
    for (const lang of locales) {
      setLanguage(lang);
      expect(encodePresetShareCode({ name: preset.name, recipe })).toBe(pc1);
      expect(parsePresetShareCode(pc1).name).toBe(preset.name);
      expect(await encodePc2ShareCode(preset)).toBe(pc2);
      expect(await decodePc2ShareCodeOffline(pc2)).toMatchObject({ name: preset.name, author: preset.author, category: preset.category });
      const bundle = createRecipeBundle([createSavedRecipe(preset.name, recipe)]);
      expect(parseRecipeBundle(bundle)[0].recipe).toMatchObject({ filename_template: { pattern, seq_start: 3 } });
    }
    expect(JSON.stringify(preset)).toBe(before);
  });
});

describe("language-neutral state", () => {
  it("prefers structured flags and codes, with exact legacy behavior for old Chinese labels", () => {
    const old = { tags: ["人物1闭眼", "主体跑焦", "张嘴抓拍", "人工最佳", "建议弃片"] } as PhotoCullAnalysis;
    expect(hasIssue(old, "blurry_eye")).toBe(true);
    expect(hasIssue(old, "closed_eye")).toBe(true);
    expect(hasIssue(old, "awkward_mouth")).toBe(true);
    expect(manualTags(old, true).tags).toEqual(["人工最佳", "人物1闭眼", "主体跑焦", "张嘴抓拍"]);
    expect(wasManual({ reason: "人工指定冠军：a.jpg" } as BurstGroup)).toBe(true);
    expect(wasManual({ reason: "人工指定冠军：a.jpg", reason_codes: ["best_overall"] } as BurstGroup)).toBe(false);
    setLanguage("en");
    const current = { ...old, tags: ["closed", "旧内容"], reason_codes: ["eyes_closed", "eyes_blurry"], has_closed_eye: false };
    expect(hasIssue(current, "closed_eye")).toBe(false);
    expect(hasIssue(current, "blurry_eye")).toBe(true);
    expect(cullTags(current).map(tag => tag.tone)).toEqual(["warn", "warn"]);
    expect(tagTone("awkward_mouth")).toBe("info");
    expect(recommendation({ ...current, recommendation_code: "reject_mouth" })).toBe(tr("cullPresentation.awkwardOpenMouthBelowGroupBest"));
  });

  it("stores keys and parameters, coalesces sliders and leaves pre-upgrade labels verbatim", () => {
    const initial = createHistory(makeRecipe(), "2026-05-12T06:00:00.000Z");
    const label = historyMessage("app.createVirtualCopy", { name: "客户 $& {name}" });
    const edited = appendHistory(initial, makeRecipe(1), label, "2026-05-12T06:00:01.000Z");
    const again = appendHistory(edited, makeRecipe(2), label, "2026-05-12T06:00:01.100Z");
    expect(again.entries).toHaveLength(2);
    const entry = JSON.parse(JSON.stringify(again.entries[1]));
    expect(entry.label_key).toBe("app.createVirtualCopy");
    setLanguage("ja");
    expect(renderHistoryLabel(readHistoryLabel(entry, entry.label))).toBe(tr("app.createVirtualCopy", { name: "客户 $& {name}" }));
    expect(renderHistoryLabel({ label: "初始状态" })).toBe("初始状态");
    expect(renderHistoryLabel(readHistoryLabel({ label_key: "unknown" }, "legacy"))).toBe("legacy");
  });

  it("accepts old detail, 422 rows, 409 image state, 402 licensing and optional code/params", () => {
    setLanguage("ja");
    const image = { id: "abc" };
    expect(errorDetail({ detail: "old detail" }, "fallback").message).toBe("old detail");
    expect(errorDetail({ detail: [{ loc: ["body", "items", 1], msg: "invalid" }] }, "").message).toBe("items.1: invalid");
    expect(errorDetail({ detail: { code: "request.conflict", current_image: image } }, "").currentImage).toBe(image);
    expect(errorDetail({ detail: "blocked", license_reason: "expired" }, "").licenseReason).toBe("expired");
    expect(errorDetail({ code: "update.http", params: { status: 503 }, detail: "legacy" }, "").message)
      .toBe(tr("backend.update.http", { status: 503 }));
  });
});

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { COPY, LANGUAGES } from "../src/i18n/index.ts";

function flatten(obj, prefix = "", messages = new Map()) {
  for (const [key, value] of Object.entries(obj)) {
    const path = prefix + key;
    if (typeof value === "string") {
      assert(value.trim() && !/\b(TODO|FIXME|TBD)\b/.test(value), `Missing text at ${path}`);
      assert(!messages.has(path), `Duplicate path ${path}`);
      messages.set(path, value);
    } else {
      assert(value && Object.keys(value).length, `Missing group ${path}`);
      flatten(value, path + ".", messages);
    }
  }
  return messages;
}

const shared = new Set(["btnWindows", "btnMac", "btnAndroid", "dlWinName", "dlSha", "preset.scopes.scene.lut"]);
const parameters = (text) => [...text.matchAll(/\{(\w+)\}/g)].map((match) => match[1]).sort();
const english = flatten(COPY.en);
const chinese = flatten(COPY["zh-CN"]);
for (const lang of LANGUAGES) {
  const messages = flatten(COPY[lang]);
  assert.deepEqual([...messages.keys()].sort(), [...english.keys()].sort(), `${lang} key mismatch`);
  for (const [key, value] of messages) {
    const field = `${lang}.${key}`;
    assert.deepEqual(parameters(value), parameters(english.get(key)), `${field} parameters`);
    assert.doesNotMatch(value.replace(/\{\w+\}/g, ""), /[{}]/, `${field} invalid parameter`);
    if (lang === "en") assert.doesNotMatch(value, /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u, field);
    if (shared.has(key)) continue;
    if (lang !== "en") assert.notEqual(value, english.get(key), `${field} still in English`);
    if (lang === "ja") assert.notEqual(value, chinese.get(key), `${field} still in Chinese`);
  }
  console.log(`${lang}: ${messages.size} messages, keys and parameters match`);
}

const feed = JSON.parse(readFileSync("public/community-presets-feed.json", "utf8"));
const official = feed.entries.filter(({ id }) => id.startsWith("official-plaza:"));
assert.deepEqual(Object.keys(feed.display).sort(), [feed.id, ...official.map(({ id }) => id)].sort());
for (const original of [feed, ...official]) {
  const fields = original === feed ? ["name", "description"] : ["name", "category", "description", "tags"];
  for (const lang of ["en", "ja"]) {
    const display = feed.display[original.id][lang];
    assert.deepEqual(Object.keys(display).sort(), [...fields].sort());
    for (const key of fields) {
      assert(display[key].length > 0);
      assert.notDeepEqual(display[key], original[key], `${lang}.${original.id}.${key}`);
    }
  }
}
console.log(`${official.length} official presets have localized metadata`);

for (const path of readdirSync("src", { recursive: true })) {
  if (!/\.tsx?$/.test(path) || /^i18n[\\/]/.test(path)) continue;
  const text = readFileSync("src/" + path, "utf8");
  assert.doesNotMatch(text, /\blang\s*===?\s*["'](?:en|zh|zh-CN|ja)["']|[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u, path);
}

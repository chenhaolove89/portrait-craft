import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";
import { COPY, LANGUAGES, LOCALES } from "../src/i18n/index.ts";

const base = "https://chenhaolove89.github.io/portrait-craft/";
const paths = { en: "", "zh-CN": "zh-CN/", ja: "ja/", "x-default": "" };
const image = "assets/portrait-craft-social.jpg";
const jpeg = readFileSync("dist/" + image);
assert(jpeg.length < 1_000_000);
assert.equal(jpeg.readUInt16BE(0), 0xffd8);
let offset = 2;
while (jpeg.readUInt16BE(offset) !== 0xffc2 && jpeg.readUInt16BE(offset) !== 0xffc0) {
  offset += 2 + jpeg.readUInt16BE(offset + 2);
}
assert.equal(jpeg.readUInt16BE(offset + 5), 630);
assert.equal(jpeg.readUInt16BE(offset + 7), 1200);
console.log(`Social image: 1200×630, ${jpeg.length} bytes`);

for (const lang of LANGUAGES) {
  const path = paths[lang] + "index.html";
  const { document } = new JSDOM(readFileSync("dist/" + path, "utf8")).window;
  const seo = COPY[lang].seo;
  const check = (selector, attr, expected) => {
    const nodes = document.head.querySelectorAll(selector);
    assert.equal(nodes.length, 1, path + " " + selector);
    assert.equal(nodes[0].getAttribute(attr), expected, path + " " + selector);
  };
  assert.equal(document.documentElement.lang, lang);
  assert.equal(document.title, seo.title);
  check('link[rel="canonical"]', "href", base + paths[lang]);
  for (const [other, suffix] of Object.entries(paths)) {
    check(`link[rel="alternate"][hreflang="${other}"]`, "href", base + suffix);
  }
  const meta = {
    description: seo.description, "og:title": seo.title, "og:description": seo.description,
    "og:locale": LOCALES[lang].og, "og:url": base + paths[lang], "og:type": "website",
    "og:image": base + image, "og:image:alt": seo.imageAlt, "og:image:width": "1200", "og:image:height": "630",
    "twitter:card": "summary_large_image", "twitter:title": seo.title, "twitter:description": seo.description,
    "twitter:image": base + image, "twitter:image:alt": seo.imageAlt,
  };
  for (const [key, value] of Object.entries(meta)) {
    check(`meta[${key.startsWith("og:") ? "property" : "name"}="${key}"]`, "content", value);
  }
  if (lang !== "zh-CN") {
    for (const value of Object.values(COPY["zh-CN"].seo)) assert(!document.head.innerHTML.includes(value));
    assert.doesNotMatch(document.head.innerHTML, /开源|默认|精修|宣传片|处理|离线|原片/);
  }
  assert.equal(document.querySelector("#download h2")?.textContent, COPY[lang].dlHeading);
  assert(document.querySelector("#faq")?.textContent.includes(COPY[lang].faq.privacy.answer));
  assert.equal(document.querySelector("nav a[aria-current]")?.lang, lang);
  console.log(`${path}: canonical, alternates, Open Graph, X card and no-script content verified`);
}

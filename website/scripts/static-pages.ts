import { COPY, LANGUAGES, LOCALES, SITE_BASE, type Lang } from "../src/i18n/index.ts";
import { METAL_BUILD, METAL_TAG, RELEASES_URL, REPO_URL } from "../src/data/links.ts";

const origin = "https://chenhaolove89.github.io";
const page = (lang: Lang) => origin + LOCALES[lang].path;
const image = origin + SITE_BASE + "assets/portrait-craft-social.jpg";
const escape = (text: string) => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll('"', "&quot;");

export function renderPage(template: string, lang: Lang) {
  const t = COPY[lang];
  const title = escape(t.seo.title);
  const description = escape(t.seo.description);
  const alt = escape(t.seo.imageAlt);
  const metadata = [
    `<title>${title}</title>`,
    `<meta name="description" content="${description}" />`,
    `<link rel="canonical" href="${page(lang)}" />`,
    ...LANGUAGES.map((code) => `<link rel="alternate" hreflang="${code}" href="${page(code)}" />`),
    `<link rel="alternate" hreflang="x-default" href="${page("en")}" />`,
    '<meta property="og:type" content="website" />',
    `<meta property="og:title" content="${title}" />`,
    `<meta property="og:description" content="${description}" />`,
    `<meta property="og:url" content="${page(lang)}" />`,
    `<meta property="og:locale" content="${LOCALES[lang].og}" />`,
    `<meta property="og:image" content="${image}" />`,
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
    `<meta property="og:image:alt" content="${alt}" />`,
    '<meta name="twitter:card" content="summary_large_image" />',
    `<meta name="twitter:title" content="${title}" />`,
    `<meta name="twitter:description" content="${description}" />`,
    `<meta name="twitter:image" content="${image}" />`,
    `<meta name="twitter:image:alt" content="${alt}" />`,
  ].join("\n    ");

  // Plain links also work when scripts, the releases snapshot or GitHub's API are blocked.
  const content = `
    <main class="container static-page">
      <nav aria-label="${escape(t.language)}">${LANGUAGES.map((code) =>
        `<a href="${LOCALES[code].path}" lang="${code}" hreflang="${code}"${code === lang ? ' aria-current="page"' : ""}>${LOCALES[code].label}</a>`
      ).join(" · ")}</nav>
      <h1>Portrait Craft</h1>
      <p>${description}</p>
      <section id="download">
        <h2>${escape(t.dlHeading)}</h2>
        <p>${escape(t.clientLanguage)}</p>
        <p><a href="${RELEASES_URL}/latest">${escape(t.dlStable)} · Windows / ${escape(t.dlMacName)} / Android</a></p>
        <p>${escape(t.dlMacMeta)}</p>
        <p><a href="${RELEASES_URL}/tag/v0.4.2-beta.2">Windows / Android · v0.4.2-beta.2</a></p>
        <p><a href="${RELEASES_URL}/tag/${METAL_TAG}">${escape(t.dlBetaMacMetal)} · ${METAL_BUILD}</a></p>
      </section>
      <section id="highlights">
        <h2>${escape(t.highlightsHeading)}</h2>
        ${Object.values(t.highlights).map((item) => `<h3>${escape(item.title)}</h3><p>${escape(item.description)}</p>`).join("\n")}
      </section>
      <section id="faq">
        <h2>${escape(t.faqSummary)}</h2>
        ${Object.values(t.faq).map((item) => `<h3>${escape(item.question)}</h3><p>${escape(item.answer)}</p>`).join("\n")}
      </section>
      <a id="feedback" href="${REPO_URL}/blob/main/SUPPORT.md">${escape(t.navFeedback)}</a> · <a href="${REPO_URL}">${escape(t.repository)}</a> · <a href="${RELEASES_URL}">${escape(t.allReleases)}</a>
    </main>`;
  return template.replace('<html lang="en">', `<html lang="${lang}">`)
    .replace("<!-- metadata -->", metadata)
    .replace("<!-- content -->", content);
}

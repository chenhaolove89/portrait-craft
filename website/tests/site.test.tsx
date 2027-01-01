// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";
import { FeedbackWidget } from "../src/components/FeedbackWidget";
import { LanguageMenu } from "../src/components/LanguageMenu";
import { COPY, LANGUAGES, LANGUAGE_KEY, LOCALES, format } from "../src/i18n";

let root: Root;
const locationFor = (lang: keyof typeof COPY) => LOCALES[lang].path + "?preset=PC2-t%2Bst&from=share#download";
const query = (selector: string) => document.querySelector<HTMLElement>(selector)!;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", () => ({ matches: true, addEventListener() {}, removeEventListener() {} }));
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
  localStorage.clear();
  document.body.innerHTML = '<div id="root"></div>';
  root = createRoot(query("#root"));
});
afterEach(() => {
  act(() => root.unmount());
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("language entries", () => {
  it.each(LANGUAGES)("honors the %s document and ignores the old automatically written language", async (lang) => {
    document.documentElement.lang = lang;
    history.replaceState(null, "", LOCALES[lang].path);
    localStorage.setItem("pc-site-lang", lang === "zh-CN" ? "en" : "zh");
    const old = localStorage.getItem("pc-site-lang");
    await act(async () => root.render(<App />));
    expect(query("#download-title").textContent).toBe(COPY[lang].dlHeading);
    expect(query("#faq dt").textContent).toBe(COPY[lang].faq.privacy.question);
    expect(query(".nav-github").getAttribute("aria-label")).toBe(COPY[lang].repository);
    expect(query(".language-menu [aria-current]").lang).toBe(lang);
    expect(localStorage.getItem("pc-site-lang")).toBe(old);
    expect(localStorage.getItem(LANGUAGE_KEY)).toBeNull();
    if (lang === "zh-CN") {
      expect(query("video").getAttribute("poster")).toMatch(/\/portrait-craft\/videos\/promo-brand-poster.jpg$/);
    } else {
      expect(query("video")).toBeNull();
      expect(query(".intro-still img").getAttribute("src")).toBe("/portrait-craft/assets/window-light.jpg");
      act(() => query(".intro-copy button").click());
      expect(query("video")).toBeTruthy();
      expect(query("video[poster]")).toBeNull();
    }
  });

  it.each(LANGUAGES)("provides real %s links preserving the query and current hash", (lang) => {
    history.replaceState(null, "", locationFor(lang));
    act(() => root.render(<LanguageMenu lang={lang} />));
    const links = [...document.querySelectorAll<HTMLAnchorElement>(".language-options a")];
    expect(links.map((link) => link.textContent)).toEqual(["English", "简体中文", "日本語"]);
    expect(links.map((link) => link.getAttribute("href"))).toEqual(LANGUAGES.map(locationFor));
    expect(localStorage.getItem(LANGUAGE_KEY)).toBeNull();
    history.replaceState(null, "", "#faq");
    act(() => window.dispatchEvent(new HashChangeEvent("hashchange")));
    expect(links[1].hash).toBe("#faq");
    links[2].addEventListener("click", (event) => event.preventDefault());
    act(() => links[2].click());
    expect(localStorage.getItem(LANGUAGE_KEY)).toBe("ja");
  });

  it("leaves parameter values intact", () => {
    expect(format("Preset {name}", { name: "$& {name} 窓" })).toBe("Preset $& {name} 窓");
  });
});

describe("private feedback form", () => {
  it.each(LANGUAGES)("sends a clean source and renders the %s error instead of a server string", async (lang) => {
    history.replaceState(null, "", locationFor(lang));
    const mock = vi.fn().mockResolvedValue({
      ok: false, json: async () => ({ code: "RATE_LIMITED", error: "legacy server message" }),
    });
    vi.stubGlobal("fetch", mock);
    act(() => root.render(
      <FeedbackWidget lang={lang} latestTag="v0.4.1" open={false} onClose={vi.fn()} onToast={vi.fn()} />
    ));
    for (const [id, value] of [["fb-message", "private draft"], ["fb-contact", "user@example.test"]]) {
      const el = query("#" + id);
      Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), "value")!.set!.call(el, value);
      act(() => el.dispatchEvent(new Event("input", { bubbles: true })));
    }
    expect(decodeURIComponent(query(".fb-gh-fallback").getAttribute("href")!)).not.toMatch(/PC2|private|user@/);
    await act(async () => {
      query("form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    const options = mock.mock.calls[0][1];
    expect(options.referrerPolicy).toBe("no-referrer");
    expect(JSON.parse(options.body)).toMatchObject({
      pageUrl: location.origin + LOCALES[lang].path, message: "private draft", contact: "user@example.test",
    });
    expect(query("[role=alert]").textContent).toBe(COPY[lang].feedback.errors.RATE_LIMITED);
  });
});

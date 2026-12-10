import { useCallback, useEffect, useRef, useState } from "react";
import { DownloadSection } from "./components/DownloadSection";
import { EcosystemSection } from "./components/EcosystemSection";
import { EngineShowcase } from "./components/EngineShowcase";
import { FeedbackWidget } from "./components/FeedbackWidget";
import { Footer } from "./components/Footer";
import { HeroDarkroom } from "./components/HeroDarkroom";
import { Navbar } from "./components/Navbar";
import { PresetGallery } from "./components/PresetGallery";
import { PromoCinema } from "./components/PromoCinema";
import { COPY, type Lang } from "./data/i18n";
import { useGitHubSync } from "./hooks/useGitHubSync";

export default function App() {
  const [lang, setLang] = useState<Lang>(() => {
    try {
      return localStorage.getItem("pc-site-lang") === "en" ? "en" : "zh";
    } catch {
      return "zh";
    }
  });

  const [toastMsg, setToastMsg] = useState("");
  const [toastVisible, setToastVisible] = useState(false);
  const toastTimerRef = useRef<number | null>(null);

  const gh = useGitHubSync();

  useEffect(() => {
    document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
    try {
      localStorage.setItem("pc-site-lang", lang);
    } catch {
      // ignore storage errors
    }
  }, [lang]);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    setToastVisible(true);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToastVisible(false), 2400);
  }, []);

  const copyText = useCallback(
    async (text: string, successMsg?: string) => {
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      if (successMsg) showToast(successMsg);
    },
    [showToast]
  );

  const handleToggleLang = useCallback(() => {
    setLang((prev) => {
      const next: Lang = prev === "zh" ? "en" : "zh";
      showToast(COPY[next].toastLang);
      return next;
    });
  }, [showToast]);

  return (
    <>
      <a href="#main-content" className="skip-link">
        {COPY[lang].skipMain}
      </a>
      <div className="stage-ambient" aria-hidden="true" />

      <Navbar lang={lang} onToggleLang={handleToggleLang} stars={gh.stars} />

      <main id="main-content" tabIndex={-1}>
        <PromoCinema lang={lang} gh={gh} onCopy={copyText} />
        <HeroDarkroom lang={lang} latestTag={gh.latestTag} onToast={showToast} />
        <EngineShowcase lang={lang} />
        <EcosystemSection lang={lang} onCopy={copyText} />
        <PresetGallery
          lang={lang}
          presets={gh.presets}
          communityCount={gh.communityCount}
          onCopy={copyText}
          onToast={showToast}
        />
        <DownloadSection lang={lang} gh={gh} onCopy={copyText} />
      </main>

      <Footer lang={lang} />

      <FeedbackWidget lang={lang} latestTag={gh.latestTag} onToast={showToast} />

      <div className={`site-toast${toastVisible ? " is-visible" : ""}`} role="status" aria-live="polite">
        {toastMsg}
      </div>
    </>
  );
}

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FeedbackWidget } from "./components/FeedbackWidget";
import { Footer } from "./components/Footer";
import { HighlightsSection } from "./components/HighlightsSection";
import { Navbar } from "./components/Navbar";
import { PresetDeepLinkModal } from "./components/PresetDeepLinkModal";
import { PromoCinema } from "./components/PromoCinema";
import { QrDownloadDialog } from "./components/QrDownloadDialog";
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

  const [qrOpen, setQrOpen] = useState(false);
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [toastMsg, setToastMsg] = useState("");
  const [toastVisible, setToastVisible] = useState(false);
  const toastTimerRef = useRef<number | null>(null);

  const gh = useGitHubSync();

  const presetParam = useMemo(() => {
    if (typeof window === "undefined") return "";
    return new URLSearchParams(window.location.search).get("preset")?.trim() || "";
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
    try {
      localStorage.setItem("pc-site-lang", lang);
    } catch {
      // ignore storage errors
    }
  }, [lang]);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    };
  }, []);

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

      <Navbar lang={lang} onToggleLang={handleToggleLang} stars={gh.stars} />

      <main id="main-content" tabIndex={-1}>
        <PromoCinema lang={lang} gh={gh} onOpenQr={() => setQrOpen(true)} />
        <HighlightsSection
          lang={lang}
          gh={gh}
          onOpenQr={() => setQrOpen(true)}
          onCopy={copyText}
        />
      </main>

      <Footer lang={lang} onOpenFeedback={() => setFeedbackOpen(true)} />

      <QrDownloadDialog
        lang={lang}
        gh={gh}
        open={qrOpen}
        onClose={() => setQrOpen(false)}
        onCopy={copyText}
      />

      <FeedbackWidget
        lang={lang}
        latestTag={gh.latestTag}
        open={feedbackOpen}
        onClose={() => setFeedbackOpen(false)}
        onToast={showToast}
      />

      {presetParam && (
        <PresetDeepLinkModal
          lang={lang}
          presetParam={presetParam}
          onCopy={copyText}
          onToast={showToast}
        />
      )}

      <div className={`site-toast${toastVisible ? " is-visible" : ""}`} role="status" aria-live="polite">
        {toastMsg}
      </div>
    </>
  );
}

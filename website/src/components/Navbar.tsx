import { useEffect, useState } from "react";
import { Star } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { REPO_URL } from "../hooks/useGitHubSync";

interface NavbarProps {
  lang: Lang;
  onToggleLang: () => void;
  stars: number | null;
}

export function Navbar({ lang, onToggleLang, stars }: NavbarProps) {
  const t = COPY[lang];
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 12);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const starText =
    stars && stars > 0 ? new Intl.NumberFormat(lang === "en" ? "en-US" : "zh-CN").format(stars) : null;

  return (
    <header className={`site-header${scrolled ? " is-scrolled" : ""}`}>
      <div className="container">
        <nav className="nav-shell" aria-label={lang === "en" ? "Primary" : "主导航"}>
          <a href="#top" className="brand">
            <img src="./assets/favicon.png" alt="" width={20} height={20} className="brand-icon" aria-hidden="true" />
            <span className="brand-name" translate="no">
              Portrait Craft
            </span>
          </a>

          <div className="nav-right">
            <a href="#highlights" className="nav-link">
              {t.navHighlights}
            </a>
            <a href="#download" className="nav-link">
              {t.navDownload}
            </a>

            <span className="nav-sep" aria-hidden="true" />

            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="nav-link nav-github"
              aria-label="GitHub Repository"
            >
              <Star size={13} className="nav-star-icon" aria-hidden="true" />
              <span translate="no">{starText ?? "GitHub"}</span>
            </a>

            <button
              type="button"
              className="nav-lang"
              onClick={onToggleLang}
              aria-label={lang === "en" ? "切换到简体中文" : "Switch to English"}
            >
              {lang === "en" ? "中" : "EN"}
            </button>
          </div>
        </nav>
      </div>
    </header>
  );
}

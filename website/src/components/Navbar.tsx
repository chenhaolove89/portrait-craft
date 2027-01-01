import { useEffect, useState } from "react";
import { Star } from "lucide-react";
import { COPY, type Lang } from "../i18n";
import { REPO_URL } from "../hooks/useGitHubSync";
import { LanguageMenu } from "./LanguageMenu";

interface NavbarProps {
  lang: Lang;
  stars: number | null;
}

export function Navbar({ lang, stars }: NavbarProps) {
  const t = COPY[lang];
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 12);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const starText =
    stars && stars > 0 ? new Intl.NumberFormat(lang).format(stars) : null;

  return (
    <header className={`site-header${scrolled ? " is-scrolled" : ""}`}>
      <div className="container">
        <nav className="nav-shell" aria-label={t.navigation}>
          <a href="#top" className="brand">
            <img src={`${import.meta.env.BASE_URL}assets/favicon.png`} alt="" width={20} height={20} className="brand-icon" aria-hidden="true" />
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
              aria-label={t.repository}
            >
              <Star size={13} className="nav-star-icon" aria-hidden="true" />
              <span translate="no">{starText ?? "GitHub"}</span>
            </a>

            <LanguageMenu lang={lang} />
          </div>
        </nav>
      </div>
    </header>
  );
}

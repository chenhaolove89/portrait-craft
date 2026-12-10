import { useEffect, useState } from "react";
import { Menu, Star, X } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { REPO_URL } from "../hooks/useGitHubSync";

interface NavbarProps {
  lang: Lang;
  onToggleLang: () => void;
  stars: number | null;
}

const SECTION_IDS = ["darkroom", "engine", "workflow", "presets", "download"] as const;

export function Navbar({ lang, onToggleLang, stars }: NavbarProps) {
  const t = COPY[lang];
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [activeSection, setActiveSection] = useState<string>("");

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 18);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (!("IntersectionObserver" in window)) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) setActiveSection(entry.target.id);
        }
      },
      { rootMargin: "-32% 0px -56% 0px", threshold: 0 }
    );
    SECTION_IDS.forEach((id) => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const navItems = [
    { id: "darkroom", label: t.navDarkroom },
    { id: "engine", label: t.navFeatures },
    { id: "workflow", label: t.navWorkflow },
    { id: "presets", label: t.navPresets },
    { id: "download", label: t.navDownload },
  ];

  const starText =
    stars && stars > 0 ? new Intl.NumberFormat(lang === "en" ? "en-US" : "zh-CN").format(stars) : "GitHub";

  return (
    <header className={`site-header${scrolled ? " is-scrolled" : ""}`}>
      <div className="container">
        <nav className="nav-shell" aria-label={lang === "en" ? "Primary" : "主导航"}>
          <a href="#top" className="brand">
            <span className="brand-mark">
              <img src="./assets/favicon.png" alt="" width={21} height={21} aria-hidden="true" />
            </span>
            <span className="brand-name" translate="no">
              Portrait Craft
            </span>
          </a>

          <ul className={`nav-links${mobileOpen ? " is-open" : ""}`} id="nav-links">
            {navItems.map((item) => (
              <li key={item.id}>
                <a
                  href={`#${item.id}`}
                  className={activeSection === item.id ? "is-active" : undefined}
                  onClick={() => setMobileOpen(false)}
                >
                  {item.label}
                </a>
              </li>
            ))}
          </ul>

          <div className="nav-actions">
            <button
              type="button"
              className="lang-toggle"
              onClick={onToggleLang}
              aria-label={lang === "en" ? "切换到简体中文" : "Switch to English"}
            >
              {lang === "en" ? "中" : "EN"}
            </button>

            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="nav-star-pill"
              aria-label="GitHub Repository"
            >
              <Star size={13} fill="currentColor" className="nav-star-icon" aria-hidden="true" />
              <span translate="no">{starText}</span>
            </a>

            <a href="#download" className="btn btn--primary btn--sm">
              {t.navCta}
            </a>

            <button
              type="button"
              className="nav-mobile-toggle"
              onClick={() => setMobileOpen((prev) => !prev)}
              aria-label={lang === "en" ? "Toggle navigation menu" : "展开或收起导航菜单"}
              aria-expanded={mobileOpen}
              aria-controls="nav-links"
            >
              {mobileOpen ? <X size={18} aria-hidden="true" /> : <Menu size={18} aria-hidden="true" />}
            </button>
          </div>
        </nav>
      </div>
    </header>
  );
}

import { COPY, type Lang } from "../data/i18n";
import { RELEASES_URL, REPO_URL } from "../hooks/useGitHubSync";

interface FooterProps {
  lang: Lang;
  onOpenFeedback: () => void;
}

export function Footer({ lang, onOpenFeedback }: FooterProps) {
  const t = COPY[lang];

  return (
    <footer className="site-footer">
      <div className="container">
        <div className="footer-inner">
          <p className="footer-copy">
            <span translate="no">Portrait Craft</span>
            <span className="footer-dot" aria-hidden="true">
              ·
            </span>
            <span>{t.footerCopy}</span>
          </p>

          <nav className="footer-links" aria-label={lang === "en" ? "Footer" : "页脚链接"}>
            <a href={REPO_URL} target="_blank" rel="noopener noreferrer" translate="no">
              GitHub
            </a>
            <a href={RELEASES_URL} target="_blank" rel="noopener noreferrer" translate="no">
              Releases
            </a>
            <a
              href={`${REPO_URL}/blob/main/docs/architecture-and-usage.md`}
              target="_blank"
              rel="noopener noreferrer"
            >
              {t.ftDocs}
            </a>
            <button type="button" className="footer-action" onClick={onOpenFeedback}>
              {t.ftFeedback}
            </button>
          </nav>
        </div>
      </div>
    </footer>
  );
}

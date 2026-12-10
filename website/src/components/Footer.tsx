import { COPY, type Lang } from "../data/i18n";
import { RELEASES_URL, REPO_URL } from "../hooks/useGitHubSync";

interface FooterProps {
  lang: Lang;
}

export function Footer({ lang }: FooterProps) {
  const t = COPY[lang];

  return (
    <footer className="site-footer">
      <div className="container">
        <div className="footer-inner">
          <div className="footer-left">
            <a href="#top" className="brand">
              <span className="brand-mark">
                <img src="./assets/favicon.png" alt="" width={20} height={20} aria-hidden="true" />
              </span>
              <span className="brand-name" translate="no">
                Portrait Craft
              </span>
            </a>
            <p className="footer-copy">{t.footerCopy}</p>
          </div>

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
            <a href={`${REPO_URL}/blob/main/LICENSE`} target="_blank" rel="noopener noreferrer">
              {t.ftLic}
            </a>
          </nav>
        </div>
      </div>
    </footer>
  );
}

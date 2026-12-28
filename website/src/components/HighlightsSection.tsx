import { useLayoutEffect } from "react";
import { Download, FlaskConical, QrCode } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { FAQ_ITEMS, HIGHLIGHTS, RELEASES_STATIC } from "../data/showcase";
import { RELEASES_URL, REPO_URL, type GitHubSyncState } from "../hooks/useGitHubSync";

interface HighlightsSectionProps {
  lang: Lang;
  gh: GitHubSyncState;
  onOpenQr: () => void;
  onCopy: (text: string, msg?: string) => void;
}

export function HighlightsSection({ lang, gh, onOpenQr, onCopy }: HighlightsSectionProps) {
  const t = COPY[lang];
  const mac = gh.macPreview;
  const isEn = lang === "en";

  // Shared download links can arrive before React has mounted the fragment target.
  useLayoutEffect(() => {
    const id = window.location.hash.slice(1);
    if (id === "download" || id === "download-mac") {
      document.getElementById(id)?.scrollIntoView({ behavior: "instant" });
    }
  }, []);

  const dlCount =
    gh.totalDownloads !== null
      ? new Intl.NumberFormat(isEn ? "en-US" : "zh-CN").format(gh.totalDownloads)
      : null;

  return (
    <div className="minimal-lower">
      <section className="section-block" id="highlights" aria-labelledby="highlights-title">
        <div className="container">
          <h2 id="highlights-title" className="section-heading">
            {t.highlightsHeading}
          </h2>

          <div className="highlights-grid">
            {HIGHLIGHTS.map((item) => (
              <article key={item.id} className="highlight-cell">
                <h3>{isEn ? item.titleEn : item.titleZh}</h3>
                <p>{isEn ? item.descEn : item.descZh}</p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="section-block" id="download" aria-labelledby="download-title">
        <div className="container">
          <div className="download-head-row">
            <h2 id="download-title" className="section-heading">
              {t.dlHeading}
            </h2>
            {dlCount && (
              <span className="download-stat">
                {t.dlTotalDownloads} <strong className="mono-num">{dlCount}</strong>
              </span>
            )}
          </div>

          <div className="download-rows">
            <div className="download-row">
              <div className="download-info">
                <div className="download-platform">
                  <span translate="no">{t.dlWinName}</span>
                  <span className="version-tag" translate="no">
                    {gh.latestTag}
                  </span>
                </div>
                <p className="download-sub">{t.dlWinMeta}</p>
              </div>

              <div className="download-controls">
                <a href={gh.msiUrl} target="_blank" rel="noopener noreferrer" className="btn btn--primary btn--sm">
                  <Download size={14} aria-hidden="true" />
                  <span>{gh.msiSize ? `${t.dlWinMsi} (${gh.msiSize})` : t.dlWinMsi}</span>
                </a>
                <a href={gh.exeUrl} target="_blank" rel="noopener noreferrer" className="btn btn--surface btn--sm">
                  <span>{gh.exeSize ? `${t.dlWinExe} (${gh.exeSize})` : t.dlWinExe}</span>
                </a>
                <span className="download-aux-links">
                  <a href={gh.shaUrl} target="_blank" rel="noopener noreferrer" className="inline-link">
                    {t.dlSha}
                    <span className="visually-hidden"> ({gh.latestTag})</span>
                  </a>
                </span>
              </div>
            </div>

            <div className="download-row" id="download-mac">
              <div className="download-info">
                <div className="download-platform">
                  <span translate="no">{t.dlMacName}</span>
                  <span className="version-tag" translate="no">v{mac.version}</span>
                </div>
                <p className="download-sub" id="mac-signing">{t.dlMacMeta}</p>
              </div>

              <div className="download-controls">
                <a
                  href={mac.dmgUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn--primary btn--sm"
                  aria-describedby="mac-signing"
                >
                  <Download size={14} aria-hidden="true" />
                  <span>
                    <span className="visually-hidden">Mac </span>
                    {mac.dmgSize ? `${t.dlMacDmg} (${mac.dmgSize})` : t.dlMacDmg}
                  </span>
                </a>
                <span className="download-aux-links">
                  <a href={mac.releaseUrl} target="_blank" rel="noopener noreferrer" className="inline-link">
                    {t.dlMacGuide}
                  </a>
                  {mac.shaUrl && (
                    <a href={mac.shaUrl} target="_blank" rel="noopener noreferrer" className="inline-link">
                      {t.dlSha}
                      <span className="visually-hidden"> (Mac v{mac.version})</span>
                    </a>
                  )}
                </span>
              </div>
            </div>

            <div className="download-row">
              <div className="download-info">
                <div className="download-platform">
                  <span translate="no">{t.dlMobName}</span>
                  <span className="version-tag" translate="no">
                    {gh.apkTag}
                  </span>
                </div>
                <p className="download-sub">{t.dlMobMeta}</p>
              </div>

              <div className="download-controls">
                <a href={gh.apkUrl} target="_blank" rel="noopener noreferrer" className="btn btn--surface btn--sm">
                  <Download size={14} aria-hidden="true" />
                  <span>{gh.apkSize ? `${t.dlApk} (${gh.apkSize})` : t.dlApk}</span>
                </a>
                <button type="button" className="btn btn--ghost btn--sm" onClick={onOpenQr}>
                  <QrCode size={14} aria-hidden="true" />
                  <span>{t.dlQrBtn}</span>
                </button>
                <span className="download-aux-links">
                  <button
                    type="button"
                    className="inline-link"
                    onClick={() => onCopy(gh.apkUrl, t.toastCopiedApk)}
                  >
                    {t.dlCopyApk}
                  </button>
                  <a
                    href={`${REPO_URL}/blob/main/apps/mobile/README.md`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-link"
                  >
                    {t.dlMobGuide}
                  </a>
                </span>
              </div>
            </div>

            {gh.beta && (
              <div className="download-row download-row--beta" id="download-beta">
                <div className="download-info">
                  <div className="download-platform">
                    <FlaskConical size={15} className="beta-icon" aria-hidden="true" />
                    <span>{t.dlBetaName}</span>
                    <span className="beta-badge" translate="no">
                      {t.dlBetaBadge}
                    </span>
                    <span className="version-tag" translate="no">
                      {gh.beta.tag}
                    </span>
                  </div>
                  <p className="download-sub">{t.dlBetaMeta}</p>
                </div>

                <div className="download-controls">
                  {gh.beta.winUrl && (
                    <a
                      href={gh.beta.winUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn btn--surface btn--sm"
                    >
                      <Download size={14} aria-hidden="true" />
                      <span>
                        {gh.beta.winSize
                          ? `${gh.beta.winExt === ".msi" ? t.dlBetaWinMsi : t.dlBetaWinExe} (${gh.beta.winSize})`
                          : gh.beta.winExt === ".msi"
                            ? t.dlBetaWinMsi
                            : t.dlBetaWinExe}
                      </span>
                    </a>
                  )}
                  {gh.beta.apkUrl && (
                    <a
                      href={gh.beta.apkUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn btn--ghost btn--sm"
                    >
                      <Download size={14} aria-hidden="true" />
                      <span>{gh.beta.apkSize ? `${t.dlBetaApk} (${gh.beta.apkSize})` : t.dlBetaApk}</span>
                    </a>
                  )}
                  <span className="download-aux-links">
                    <a href={gh.beta.shaUrl} target="_blank" rel="noopener noreferrer" className="inline-link">
                      {t.dlSha}
                      <span className="visually-hidden"> ({gh.beta.tag})</span>
                    </a>
                    <a href={gh.beta.releaseUrl} target="_blank" rel="noopener noreferrer" className="inline-link">
                      {t.dlBetaNotes}
                      <span className="visually-hidden"> ({gh.beta.tag})</span>
                    </a>
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="disclosure-group" aria-label={isEn ? "FAQ and Release Notes" : "常见问题与更新日志"}>
            <details className="minimal-details" id="faq">
              <summary>{t.faqSummary}</summary>
              <div className="details-body">
                <dl className="faq-list">
                  {FAQ_ITEMS.map((item) => (
                    <div key={item.qZh} className="faq-row">
                      <dt>{isEn ? item.qEn : item.qZh}</dt>
                      <dd>{isEn ? item.aEn : item.aZh}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            </details>

            <details className="minimal-details" id="changelog">
              <summary>
                {t.changelogSummary}
                <span className="summary-meta" translate="no">
                  {gh.latestTag}
                </span>
              </summary>
              <div className="details-body">
                <ul className="changelog-list">
                  {RELEASES_STATIC.map((rel) => (
                    <li key={rel.version} className="changelog-row">
                      <div className="changelog-meta">
                        <span className="changelog-ver" translate="no">
                          {rel.version}
                        </span>
                        <time className="changelog-date" dateTime={rel.date}>
                          {rel.date}
                        </time>
                      </div>
                      <p>{isEn ? rel.en : rel.zh}</p>
                    </li>
                  ))}
                </ul>
                <a href={RELEASES_URL} target="_blank" rel="noopener noreferrer" className="changelog-more">
                  {t.allReleases}
                </a>
              </div>
            </details>
          </div>
        </div>
      </section>
    </div>
  );
}

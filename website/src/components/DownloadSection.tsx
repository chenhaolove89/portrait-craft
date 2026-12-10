import { ChevronDown, Download, Monitor, Smartphone } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { FAQ_ITEMS, RELEASES_STATIC } from "../data/showcase";
import { REPO_URL, type GitHubSyncState } from "../hooks/useGitHubSync";

interface DownloadSectionProps {
  lang: Lang;
  gh: GitHubSyncState;
  onCopy: (text: string, msg?: string) => void;
}

export function DownloadSection({ lang, gh, onCopy }: DownloadSectionProps) {
  const t = COPY[lang];
  const dlCount =
    gh.totalDownloads !== null
      ? new Intl.NumberFormat(lang === "en" ? "en-US" : "zh-CN").format(gh.totalDownloads)
      : "—";

  return (
    <section className="section section--tinted" id="download">
      <div className="container">
        <div className="section-header-center">
          <h2 className="section-title">{t.dlTitle}</h2>
          <p className="section-desc">{t.dlDesc}</p>
        </div>

        <div className="download-grid">
          <article className="surface-panel download-card download-card--featured">
            <div className="download-card-top">
              <span className="platform-label">
                <Monitor size={17} className="platform-icon" aria-hidden="true" />
                <span translate="no">Windows 10 / 11 (x64)</span>
              </span>
              <span className="release-pill">
                {gh.latestTag} · {t.dlWinOffline}
              </span>
            </div>

            <h3>{t.dlWinTitle}</h3>
            <p>{t.dlWinDesc}</p>

            <div className="download-actions">
              <a href={gh.msiUrl} target="_blank" rel="noopener noreferrer" className="btn btn--primary">
                <Download size={16} aria-hidden="true" />
                <span>{gh.msiSize ? `${t.dlWinMsi} (${gh.msiSize})` : t.dlWinMsi}</span>
              </a>
              <a href={gh.exeUrl} target="_blank" rel="noopener noreferrer" className="btn btn--surface">
                <span>{gh.exeSize ? `${t.dlWinExe} (${gh.exeSize})` : t.dlWinExe}</span>
              </a>
            </div>

            <div className="download-meta">
              <span>
                Apache 2.0 · {t.dlTotalDownloads} <strong>{dlCount}</strong>
              </span>
              <a href={gh.shaUrl} target="_blank" rel="noopener noreferrer">
                {gh.shaName ? `下载 ${gh.shaName}` : t.dlShaLink}
              </a>
            </div>
          </article>

          <article className="surface-panel download-card" id="download-mobile">
            <div className="download-card-top">
              <span className="platform-label">
                <Smartphone size={17} className="platform-icon" aria-hidden="true" />
                <span translate="no">Android 9.0+ (arm64-v8a)</span>
              </span>
              <span className="release-pill">
                {gh.apkTag} · {t.dlMobSigned}
              </span>
            </div>

            <h3>{t.dlMobTitle}</h3>

            <div className="mobile-qr-box">
              <div className="mobile-qr-frame">
                <img
                  src="./assets/mobile-apk-qr.svg"
                  width={116}
                  height={116}
                  alt={lang === "en" ? "QR code to download Portrait Craft Android APK" : "扫码下载 Portrait Craft Android APK"}
                  loading="lazy"
                />
                <span className="mobile-qr-caption">{t.dlQrCaption}</span>
              </div>

              <div className="mobile-qr-info">
                <div className="mobile-qr-actions">
                  <a href={gh.apkUrl} target="_blank" rel="noopener noreferrer" className="btn btn--primary">
                    <span>{gh.apkSize ? `${t.dlApkBtn} (${gh.apkSize})` : t.dlApkBtn}</span>
                  </a>
                  <button
                    type="button"
                    className="btn btn--surface btn--sm"
                    onClick={() => onCopy(gh.apkUrl, t.toastCopiedApk)}
                  >
                    {t.dlCopyApk}
                  </button>
                </div>
                <p className="mobile-qr-tip">{t.dlQrTip}</p>
              </div>
            </div>

            <div className="download-meta">
              <span>{t.dlMobMeta}</span>
              <a href={`${REPO_URL}/blob/main/apps/mobile/README.md`} target="_blank" rel="noopener noreferrer">
                {t.dlMobGuide}
              </a>
            </div>
          </article>
        </div>

        <div className="bottom-accordions" id="changelog">
          <details className="compact-drawer">
            <summary>
              <span>{t.clDrawer}</span>
              <ChevronDown size={17} className="faq-chevron" aria-hidden="true" />
            </summary>
            <div className="compact-drawer-body">
              <div className="mini-timeline">
                {RELEASES_STATIC.map((rel) => (
                  <div key={rel.version} className="mini-release">
                    <div className="mini-release-head">
                      <span className="release-version" translate="no">
                        {rel.version}
                      </span>
                      <time className="release-date" dateTime={rel.date}>
                        {rel.date}
                      </time>
                    </div>
                    <p>{lang === "en" ? rel.en : rel.zh}</p>
                  </div>
                ))}
              </div>
            </div>
          </details>

          <details className="compact-drawer" id="faq">
            <summary>
              <span>{t.faqDrawer}</span>
              <ChevronDown size={17} className="faq-chevron" aria-hidden="true" />
            </summary>
            <div className="compact-drawer-body faq-grid">
              {FAQ_ITEMS.map((item) => (
                <div key={item.qZh} className="faq-cell">
                  <h4>{lang === "en" ? item.qEn : item.qZh}</h4>
                  <p>{lang === "en" ? item.aEn : item.aZh}</p>
                </div>
              ))}
            </div>
          </details>
        </div>
      </div>
    </section>
  );
}

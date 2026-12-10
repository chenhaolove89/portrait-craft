import { useState } from "react";
import { ChevronDown } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import {
  ID_BACKDROPS,
  ID_SPECS,
  RAW_GRADES,
  SHOWCASE_ITEMS,
  type IdBackdropKey,
  type RawGradeKey,
  type ShowcaseKey,
} from "../data/showcase";

interface EngineShowcaseProps {
  lang: Lang;
}

export function EngineShowcase({ lang }: EngineShowcaseProps) {
  const t = COPY[lang];
  const [mode, setMode] = useState<ShowcaseKey>("skin");
  const [rawHold, setRawHold] = useState(false);
  const [grade, setGrade] = useState<RawGradeKey>("warm");
  const [backdrop, setBackdrop] = useState<IdBackdropKey>("blue");

  const active = SHOWCASE_ITEMS.find((item) => item.key === mode) || SHOWCASE_ITEMS[0];
  const activeBackdrop = ID_BACKDROPS.find((b) => b.key === backdrop) || ID_BACKDROPS[0];
  const displaySrc = mode === "idphoto" ? activeBackdrop.src : active.src;

  return (
    <section className="section" id="engine">
      <div className="container">
        <div className="showcase-header">
          <h2 className="section-title">{t.engTitle}</h2>

          <div className="showcase-pill-tabs" role="tablist" aria-label={t.engTitle}>
            {SHOWCASE_ITEMS.map((item) => (
              <button
                key={item.key}
                type="button"
                role="tab"
                aria-selected={mode === item.key}
                className={`showcase-pill${mode === item.key ? " is-active" : ""}`}
                onClick={() => {
                  setMode(item.key);
                  setRawHold(false);
                }}
              >
                {lang === "en" ? item.tabEn : item.tabZh}
              </button>
            ))}
          </div>
        </div>

        <div className="showcase-cinema" role="tabpanel" aria-live="polite">
          <div
            className={`showcase-media-wrap${rawHold && mode === "skin" ? " is-raw-hold" : ""}`}
            data-mode={mode}
            data-grade={mode === "raw" ? grade : undefined}
          >
            <img
              src={displaySrc}
              alt={lang === "en" ? active.altEn : active.altZh}
              width={1152}
              height={864}
              loading="lazy"
            />
            <div className="showcase-bottom-scrim" aria-hidden="true" />

            <div className="showcase-hud">
              <div className="showcase-hud-copy">
                <h3>{lang === "en" ? active.titleEn : active.titleZh}</h3>
                <p>{lang === "en" ? active.capEn : active.capZh}</p>
              </div>

              <div className="showcase-hud-controls">
                {mode === "skin" && (
                  <div className="showcase-ctrl">
                    <button
                      type="button"
                      className={`pill-action${rawHold ? " is-active" : ""}`}
                      onPointerDown={() => setRawHold(true)}
                      onPointerUp={() => setRawHold(false)}
                      onPointerLeave={() => setRawHold(false)}
                      onPointerCancel={() => setRawHold(false)}
                      onKeyDown={(e) => {
                        if (e.key === " " || e.key === "Enter") {
                          e.preventDefault();
                          setRawHold((v) => !v);
                        }
                      }}
                    >
                      {t.scHoldRaw}
                    </button>
                  </div>
                )}

                {mode === "raw" && (
                  <div className="showcase-ctrl">
                    {RAW_GRADES.map((g) => (
                      <button
                        key={g.key}
                        type="button"
                        className={`pill-action${grade === g.key ? " is-active" : ""}`}
                        onClick={() => setGrade(g.key)}
                      >
                        {lang === "en" ? g.en : g.zh}
                      </button>
                    ))}
                  </div>
                )}

                {mode === "idphoto" && (
                  <div className="showcase-ctrl">
                    {ID_BACKDROPS.map((bg) => (
                      <button
                        key={bg.key}
                        type="button"
                        className={`swatch-btn${backdrop === bg.key ? " is-active" : ""}`}
                        onClick={() => setBackdrop(bg.key)}
                      >
                        <span className="swatch-chip" style={{ backgroundColor: bg.color }} />
                        <span>{lang === "en" ? bg.en : bg.zh}</span>
                      </button>
                    ))}
                  </div>
                )}

                {mode === "safety" && (
                  <div className="showcase-ctrl">
                    <span className="safety-badge">{t.scSafeBadge}</span>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        <details className="compact-drawer" id="id-specs">
          <summary>
            <span>{t.idSpecsDrawer}</span>
            <ChevronDown size={17} className="faq-chevron" aria-hidden="true" />
          </summary>
          <div className="compact-drawer-body">
            <div className="spec-table-scroll">
              <table className="spec-table">
                <caption className="visually-hidden">{t.idSpecsDrawer}</caption>
                <thead>
                  <tr>
                    <th scope="col">{t.thSpec}</th>
                    <th scope="col">{t.thMm}</th>
                    <th scope="col">{t.thPx}</th>
                    <th scope="col">{t.thYield}</th>
                    <th scope="col">{t.thBackdrop}</th>
                  </tr>
                </thead>
                <tbody>
                  {ID_SPECS.map((row) => (
                    <tr key={row.name}>
                      <th scope="row" className="spec-name">
                        {row.name}
                      </th>
                      <td className="spec-mono">{row.mm}</td>
                      <td className="spec-mono">{row.px}</td>
                      <td>
                        <span className="spec-yield">{row.yield}</span>
                      </td>
                      <td>
                        <span className="backdrop-swatches">
                          {row.colors.map((c) => (
                            <i key={c} className="swatch-dot" style={{ backgroundColor: c }} />
                          ))}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </details>
      </div>
    </section>
  );
}

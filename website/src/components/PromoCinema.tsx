import { useEffect, useRef, useState } from "react";
import { Play, RotateCcw, SkipForward } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { PROMO_FILMS } from "../data/showcase";

interface PromoCinemaProps {
  lang: Lang;
}

export function PromoCinema({ lang }: PromoCinemaProps) {
  const t = COPY[lang];
  const videoRef = useRef<HTMLVideoElement>(null);

  const [activeIndex, setActiveIndex] = useState(0);
  const [started, setStarted] = useState(false);
  const [ended, setEnded] = useState(false);

  const activeFilm = PROMO_FILMS[activeIndex] || PROMO_FILMS[0];
  const isEn = lang === "en";

  useEffect(() => {
    if (!started || !videoRef.current) return;
    const v = videoRef.current;
    v.load();
    v.play().catch(() => {
      // Autoplay fallback handled by native video controls
    });
  }, [activeIndex, started]);

  const playFilmAt = (idx: number) => {
    setEnded(false);
    setActiveIndex(idx);
    setStarted(true);
    if (idx === activeIndex && started && videoRef.current) {
      videoRef.current.currentTime = 0;
      videoRef.current.play().catch(() => {});
    }
  };

  const playNext = () => {
    const nextIdx = (activeIndex + 1) % PROMO_FILMS.length;
    playFilmAt(nextIdx);
  };

  return (
    <section className="section section--tinted" id="films">
      <div className="container">
        <div className="section-header-inline">
          <h2 className="section-title">{t.filmsTitle}</h2>
          <p className="section-desc">{t.filmsDesc}</p>
        </div>

        {/* Main 16:9 Cinema Stage */}
        <div className="cinema-stage">
          {!started ? (
            <button
              type="button"
              className="cinema-poster-trigger"
              onClick={() => playFilmAt(activeIndex)}
              aria-label={`${isEn ? "Play film: " : "播放宣传片："}${isEn ? activeFilm.titleEn : activeFilm.titleZh}`}
            >
              <img
                src={activeFilm.poster}
                alt={isEn ? activeFilm.titleEn : activeFilm.titleZh}
                width={1280}
                height={720}
                loading="lazy"
              />
              <div className="cinema-poster-scrim" aria-hidden="true" />

              <span className="cinema-top-tag">{isEn ? activeFilm.tagEn : activeFilm.tagZh}</span>

              <span className="cinema-duration-pill" translate="no">
                {activeFilm.duration} · HD
              </span>

              <span className="cinema-play-orb" aria-hidden="true">
                <Play size={28} fill="currentColor" className="cinema-play-icon" />
              </span>
            </button>
          ) : (
            <div className="cinema-video-shell">
              <video
                ref={videoRef}
                key={activeFilm.id}
                className="cinema-video"
                src={activeFilm.src}
                poster={activeFilm.poster}
                controls
                playsInline
                preload="metadata"
                onEnded={() => setEnded(true)}
                onPlay={() => setEnded(false)}
              />
              {ended && (
                <div className="cinema-end-overlay">
                  <span className="cinema-tag">{isEn ? activeFilm.tagEn : activeFilm.tagZh}</span>
                  <h3>{isEn ? activeFilm.titleEn : activeFilm.titleZh}</h3>
                  <div className="cinema-end-actions">
                    <button
                      type="button"
                      className="btn btn--surface btn--sm"
                      onClick={() => playFilmAt(activeIndex)}
                    >
                      <RotateCcw size={14} aria-hidden="true" />
                      <span>{t.filmsReplay}</span>
                    </button>
                    <button type="button" className="btn btn--primary btn--sm" onClick={playNext}>
                      <SkipForward size={14} aria-hidden="true" />
                      <span>{t.filmsNext}</span>
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* 4-Reel Cinema Playlist Selector */}
        <div className="cinema-reel-grid" role="list" aria-label={t.filmsTitle}>
          {PROMO_FILMS.map((film, idx) => {
            const isActive = idx === activeIndex;
            return (
              <button
                key={film.id}
                type="button"
                role="listitem"
                className={`reel-card${isActive ? " is-active" : ""}`}
                onClick={() => playFilmAt(idx)}
              >
                <div className="reel-thumb">
                  <img
                    src={film.poster}
                    alt=""
                    width={320}
                    height={180}
                    loading="lazy"
                    aria-hidden="true"
                  />
                  <span className="reel-badge" translate="no">
                    {isActive && started && !ended ? t.filmsPlaying : film.duration}
                  </span>
                </div>
                <div className="reel-info">
                  <span className="reel-tag">{isEn ? film.tagEn : film.tagZh}</span>
                  <strong className="reel-title">{isEn ? film.titleEn : film.titleZh}</strong>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}

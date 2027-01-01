import { useCallback, useEffect, useRef, useState, type PointerEvent } from "react";
import { Laptop, Monitor, Pause, Play, QrCode, Smartphone, Volume2, VolumeX } from "lucide-react";
import { COPY, LOCALES, type Lang } from "../i18n";
import { PROMO_FILMS } from "../data/showcase";
import type { GitHubSyncState } from "../hooks/useGitHubSync";

interface PromoCinemaProps {
  lang: Lang;
  gh: GitHubSyncState;
  onOpenQr: () => void;
}

const TOTAL_FILMS = PROMO_FILMS.length;

function playSafe(video: HTMLVideoElement | null) {
  if (!video) return;
  const p = video.play();
  if (p && typeof p.catch === "function") {
    void p.catch(() => {});
  }
}

function handleButtonSpotlight(e: PointerEvent<HTMLElement>) {
  const rect = e.currentTarget.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * 100;
  const y = ((e.clientY - rect.top) / rect.height) * 100;
  e.currentTarget.style.setProperty("--spot-x", `${x.toFixed(1)}%`);
  e.currentTarget.style.setProperty("--spot-y", `${y.toFixed(1)}%`);
}

export function PromoCinema({ lang, gh, onOpenQr }: PromoCinemaProps) {
  const t = COPY[lang];
  const { autoplayOriginal } = LOCALES[lang];
  const [showFilm, setShowFilm] = useState(autoplayOriginal);
  const [muted, setMuted] = useState(true);
  const [playing, setPlaying] = useState(false);

  const stageRef = useRef<HTMLDivElement>(null);
  const progressBarRef = useRef<HTMLDivElement>(null);
  const videoRefs = useRef<[HTMLVideoElement | null, HTMLVideoElement | null]>([null, null]);
  const swapTimerRef = useRef<number | null>(null);

  // Double-buffered slot state for seamless auto-cycling through all 4 films
  const [activeSlot, setActiveSlot] = useState<0 | 1>(0);
  const [slotFilms, setSlotFilms] = useState<[number, number]>([0, 1 % TOTAL_FILMS]);
  const [preloadNext, setPreloadNext] = useState(false);

  const [visible, setVisible] = useState(true);
  const [canAutoplay, setCanAutoplay] = useState(false);
  const [playbackMode, setPlaybackMode] = useState<"auto" | "play" | "pause">("auto");

  const activeFilmIndex = slotFilms[activeSlot];
  const activeFilm = PROMO_FILMS[activeFilmIndex] || PROMO_FILMS[0];

  // Observe viewport visibility to pause offscreen playback
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage || typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(
      ([entry]) => setVisible(entry.isIntersecting),
      { threshold: 0.15 }
    );
    observer.observe(stage);
    return () => observer.disconnect();
  }, []);

  // Respect prefers-reduced-motion and Save-Data
  useEffect(() => {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const connection = (navigator as Navigator & { connection?: EventTarget & { saveData?: boolean } }).connection;
    const sync = () => setCanAutoplay(!reducedMotion.matches && !connection?.saveData);
    sync();
    reducedMotion.addEventListener("change", sync);
    connection?.addEventListener("change", sync);
    return () => {
      reducedMotion.removeEventListener("change", sync);
      connection?.removeEventListener("change", sync);
    };
  }, []);

  const shouldPlay = showFilm && visible && (playbackMode === "play" || (playbackMode === "auto" && canAutoplay));

  // Sync play/pause on the active slot
  useEffect(() => {
    const activeVideo = videoRefs.current[activeSlot];
    const inactiveVideo = videoRefs.current[activeSlot === 0 ? 1 : 0];
    if (inactiveVideo && !inactiveVideo.paused) {
      inactiveVideo.pause();
    }
    if (!activeVideo) return;
    activeVideo.muted = muted;
    if (!shouldPlay) {
      activeVideo.pause();
    } else if (activeVideo.paused) {
      playSafe(activeVideo);
    }
  }, [activeSlot, slotFilms, shouldPlay, muted]);

  useEffect(() => {
    return () => {
      if (swapTimerRef.current) window.clearTimeout(swapTimerRef.current);
    };
  }, []);

  const advanceToNext = useCallback(() => {
    const nextSlot: 0 | 1 = activeSlot === 0 ? 1 : 0;
    const nextFilmIndex = slotFilms[nextSlot];
    const upcomingFilmIndex = (nextFilmIndex + 1) % TOTAL_FILMS;

    const nextVideo = videoRefs.current[nextSlot];
    if (nextVideo) {
      nextVideo.muted = muted;
      try {
        nextVideo.currentTime = 0;
      } catch {
        // ignore seek error before metadata ready
      }
      playSafe(nextVideo);
    }

    if (progressBarRef.current) {
      progressBarRef.current.style.setProperty("--film-progress", "0");
    }

    setActiveSlot(nextSlot);

    if (swapTimerRef.current) window.clearTimeout(swapTimerRef.current);
    swapTimerRef.current = window.setTimeout(() => {
      setSlotFilms((prev) => {
        const updated: [number, number] = [prev[0], prev[1]];
        updated[activeSlot] = upcomingFilmIndex;
        return updated;
      });
    }, 460);
  }, [activeSlot, slotFilms, muted]);

  const togglePlay = () => {
    const activeVideo = videoRefs.current[activeSlot];
    if (!activeVideo) return;
    if (activeVideo.paused) {
      setPlaybackMode("play");
      playSafe(activeVideo);
    } else {
      setPlaybackMode("pause");
      activeVideo.pause();
    }
  };

  const handleTimeUpdate = (slot: 0 | 1, video: HTMLVideoElement) => {
    if (slot !== activeSlot || !progressBarRef.current) return;
    if (video.duration > 0 && Number.isFinite(video.duration)) {
      const ratio = Math.min(1, Math.max(0, video.currentTime / video.duration));
      progressBarRef.current.style.setProperty("--film-progress", ratio.toFixed(4));
    }
  };

  return (
    <section
      className="hero-cinema"
      id="top"
      aria-label={showFilm ? t.films[activeFilm.id] : t.heroTitle}
    >
      <div className="container">
        <div className="hero-stage-wrap">
          <div ref={stageRef} className={showFilm ? "cinema-frame" : "cinema-frame intro-still"}>
            {!showFilm && (
              <>
                <img src={`${import.meta.env.BASE_URL}assets/window-light.jpg`} alt="" width={1280} height={580} />
                <div className="intro-copy">
                  <h1>{t.heroTitle}</h1>
                  <p>{t.heroSubtitle}</p>
                  <button
                    className="btn btn--surface btn--sm"
                    onClick={() => {
                      setPlaybackMode("play");
                      setShowFilm(true);
                    }}
                  >
                    <Play size={14} aria-hidden="true" />
                    {t.watchDemo}
                  </button>
                </div>
              </>
            )}
            {showFilm && <h1 className="visually-hidden">{t.heroTitle}</h1>}
            {showFilm && ([0, 1] as const).map((slot) => {
              const filmIdx = slotFilms[slot];
              const film = PROMO_FILMS[filmIdx] || PROMO_FILMS[0];
              const isActive = slot === activeSlot;
              const shouldAttachSrc = isActive || preloadNext;

              return (
                <video
                  key={`${slot}-${film.id}`}
                  ref={(el) => {
                    videoRefs.current[slot] = el;
                  }}
                  className={`cinema-video${isActive ? " is-active" : ""}`}
                  src={shouldAttachSrc ? film.src : undefined}
                  poster={autoplayOriginal ? film.poster : undefined}
                  muted={muted}
                  playsInline
                  preload={isActive ? "auto" : preloadNext ? "auto" : "none"}
                  aria-hidden={!isActive}
                  onPause={() => { if (isActive) setPlaying(false); }}
                  onPlaying={() => {
                    if (isActive) setPlaying(true);
                    if (isActive && !preloadNext) {
                      setPreloadNext(true);
                    }
                  }}
                  onTimeUpdate={(e) => handleTimeUpdate(slot, e.currentTarget)}
                  onEnded={() => {
                    if (isActive) advanceToNext();
                  }}
                  onError={() => {
                    if (isActive) {
                      advanceToNext();
                    }
                  }}
                  onClick={isActive ? togglePlay : undefined}
                />
              );
            })}

            {showFilm && (
              <>
                <div className="film-controls">
                  <button type="button" aria-label={playing ? t.videoPause : t.videoPlay} onClick={togglePlay}>
                    {playing ? <Pause size={16} /> : <Play size={16} />}
                  </button>
                  <button type="button" aria-label={muted ? t.videoUnmute : t.videoMute} onClick={() => setMuted(!muted)}>
                    {muted ? <VolumeX size={16} /> : <Volume2 size={16} />}
                  </button>
                </div>
                <div className="cinema-progress-track" aria-hidden="true">
                  <div ref={progressBarRef} className="cinema-progress-fill" />
                </div>
              </>
            )}
          </div>

          <div className="cinema-bar">
            <div className="cinema-actions">
              <a
                href={gh.msiUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn--primary btn--hero"
                onPointerMove={handleButtonSpotlight}
                aria-label={t.windowsAria}
              >
                <Monitor size={16} strokeWidth={2.1} aria-hidden="true" />
                <span>{t.btnWindows}</span>
              </a>

              <a
                href={gh.macStable.dmgUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn--primary btn--hero"
                onPointerMove={handleButtonSpotlight}
                aria-label={t.macAria}
                aria-describedby="mac-signing"
                title={`${t.dlMacName} · ${t.dlMacMeta}`}
              >
                <Laptop size={16} strokeWidth={2.1} aria-hidden="true" />
                <span>{t.btnMac}</span>
              </a>

              <a
                href={gh.apkUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn--surface btn--hero"
                onPointerMove={handleButtonSpotlight}
                aria-label={t.androidAria}
              >
                <Smartphone size={16} strokeWidth={1.9} aria-hidden="true" />
                <span>{t.btnAndroid}</span>
              </a>

              <button
                type="button"
                className="btn btn--icon btn--hero-icon"
                onPointerMove={handleButtonSpotlight}
                onClick={onOpenQr}
                aria-label={t.btnQrAria}
                title={t.btnQrAria}
              >
                <QrCode size={17} strokeWidth={1.9} aria-hidden="true" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

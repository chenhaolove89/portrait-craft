import { useEffect, useRef, useState } from "react";
import { Download, Monitor, Pause, Play, QrCode, Smartphone, Volume2, VolumeX, X } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { PROMO_FILMS } from "../data/showcase";
import type { GitHubSyncState } from "../hooks/useGitHubSync";

interface PromoCinemaProps {
  lang: Lang;
  gh: GitHubSyncState;
  onCopy: (text: string, msg?: string) => void;
}

export function PromoCinema({ lang, gh, onCopy }: PromoCinemaProps) {
  const t = COPY[lang];
  const isEn = lang === "en";

  const videoRef = useRef<HTMLVideoElement>(null);
  const qrDialogRef = useRef<HTMLDialogElement>(null);

  const [activeIndex, setActiveIndex] = useState(0);
  const [videoReady, setVideoReady] = useState(false);
  const [muted, setMuted] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [qrOpen, setQrOpen] = useState(false);

  const activeFilm = PROMO_FILMS[activeIndex] || PROMO_FILMS[0];
  const prefersReducedMotion =
    typeof window !== "undefined" && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

  // Autoplay cleanly (respecting prefers-reduced-motion) while keeping poster visible until frames play
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    setVideoReady(false);

    if (prefersReducedMotion) {
      v.pause();
      setPlaying(false);
      return;
    }

    v.muted = muted;
    v.play()
      .then(() => setPlaying(true))
      .catch(() => {
        // Fallback if browser still blocks unmuted autoplay
        v.muted = true;
        setMuted(true);
        v.play()
          .then(() => setPlaying(true))
          .catch(() => setPlaying(false));
      });
  }, [activeIndex, prefersReducedMotion]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.muted = muted;
    }
  }, [muted]);

  useEffect(() => {
    const dlg = qrDialogRef.current;
    if (!dlg) return;
    if (qrOpen) {
      if (!dlg.open) dlg.showModal();
    } else if (dlg.open) {
      dlg.close();
    }
  }, [qrOpen]);

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play()
        .then(() => setPlaying(true))
        .catch(() => {});
    } else {
      v.pause();
      setPlaying(false);
    }
  };

  const toggleMute = () => {
    const next = !muted;
    setMuted(next);
    const v = videoRef.current;
    if (v) {
      v.muted = next;
      if (!next && v.paused) {
        v.play()
          .then(() => setPlaying(true))
          .catch(() => {});
      }
    }
  };

  return (
    <section className="hero-cinema" id="top" aria-label={isEn ? "Portrait Craft showcase film" : "Portrait Craft 官方宣传片"}>
      <h1 className="visually-hidden">
        {isEn ? "Portrait Craft — Local AI Commercial Portrait Workstation" : "Portrait Craft — 本地 AI 商业人像精修工作站"}
      </h1>
      <div className="container">
        <div className="hero-cinema-shell">
          {/* Main Auto-Playing 16:9 Film Stage (Zero Title / Zero Clutter) */}
          <div className="hero-video-frame">
            {/* High-priority crisp poster shown until video stream frames are actually playing */}
            <img
              src={activeFilm.poster}
              alt={isEn ? activeFilm.titleEn : activeFilm.titleZh}
              width={1280}
              height={720}
              fetchPriority="high"
              className={`hero-video-poster${videoReady ? " is-hidden" : ""}`}
            />

            <video
              ref={videoRef}
              key={activeFilm.id}
              className={`hero-video-el${videoReady ? " is-ready" : ""}`}
              src={activeFilm.src}
              poster={activeFilm.poster}
              autoPlay={!prefersReducedMotion}
              muted={muted}
              loop
              playsInline
              preload="auto"
              onPlaying={() => {
                setVideoReady(true);
                setPlaying(true);
              }}
              onPause={() => setPlaying(false)}
              onClick={togglePlay}
            />

            {/* Minimal Floating Playback & Sound Controls */}
            <div className="hero-video-controls">
              <button
                type="button"
                className="hero-vid-btn"
                onClick={togglePlay}
                aria-label={playing ? (isEn ? "Pause film" : "暂停宣传片") : isEn ? "Play film" : "播放宣传片"}
              >
                {playing ? <Pause size={15} aria-hidden="true" /> : <Play size={15} fill="currentColor" aria-hidden="true" />}
                <span>{playing ? (isEn ? "Pause" : "暂停") : isEn ? "Play" : "播放"}</span>
              </button>

              <button
                type="button"
                className={`hero-vid-btn${!muted ? " is-active" : ""}`}
                onClick={toggleMute}
                aria-label={muted ? (isEn ? "Unmute film" : "开启声音") : isEn ? "Mute film" : "静音"}
              >
                {muted ? <VolumeX size={15} aria-hidden="true" /> : <Volume2 size={15} aria-hidden="true" />}
                <span>{muted ? (isEn ? "Sound" : "开启声音") : isEn ? "Mute" : "静音"}</span>
              </button>
            </div>
          </div>

          {/* Bottom Dock: Direct Download Actions (Windows + Android + Expandable QR) & Film Reel Switcher */}
          <div className="hero-cinema-dock">
            <div className="hero-dl-cluster">
              <a
                href={gh.msiUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn--primary"
                aria-label={isEn ? "Download Windows installer" : "直接下载 Windows 安装包"}
              >
                <Monitor size={16} aria-hidden="true" />
                <span translate="no">Windows</span>
              </a>

              <div className="android-dl-group">
                <a
                  href={gh.apkUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn--surface"
                  aria-label={isEn ? "Download Android APK" : "直接下载 Android APK"}
                >
                  <Smartphone size={16} aria-hidden="true" />
                  <span translate="no">Android</span>
                </a>

                <button
                  type="button"
                  className="mini-qr-trigger"
                  onClick={() => setQrOpen(true)}
                  aria-label={isEn ? "Enlarge Android APK QR code" : "点击放大 Android 下载二维码"}
                  title={isEn ? "Click to enlarge QR code" : "点击放大扫码下载"}
                >
                  <img src="./assets/mobile-apk-qr.svg" alt="" width={34} height={34} aria-hidden="true" />
                </button>
              </div>
            </div>

            <div className="hero-reel-pills" role="tablist" aria-label={isEn ? "Switch showcase film" : "切换官方宣传片"}>
              {PROMO_FILMS.map((film, idx) => {
                const active = idx === activeIndex;
                return (
                  <button
                    key={film.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    className={`hero-reel-pill${active ? " is-active" : ""}`}
                    onClick={() => setActiveIndex(idx)}
                  >
                    <img src={film.poster} alt="" width={44} height={25} loading="lazy" aria-hidden="true" />
                    <span>{isEn ? film.tagEn : film.tagZh}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Enlarged Android QR Code Modal Dialog */}
      <dialog
        ref={qrDialogRef}
        className="qr-modal-dialog"
        aria-labelledby="qr-modal-title"
        onCancel={(e) => {
          e.preventDefault();
          setQrOpen(false);
        }}
        onClick={(e) => {
          if (e.target === qrDialogRef.current) setQrOpen(false);
        }}
      >
        <div className="qr-modal-sheet">
          <div className="qr-modal-head">
            <div className="qr-modal-title-wrap">
              <QrCode size={18} className="platform-icon" aria-hidden="true" />
              <h2 id="qr-modal-title">{isEn ? "Android APK Download" : "Android 手机扫码下载"}</h2>
            </div>
            <button
              type="button"
              className="feedback-close"
              onClick={() => setQrOpen(false)}
              aria-label={isEn ? "Close QR modal" : "关闭二维码弹窗"}
            >
              <X size={18} aria-hidden="true" />
            </button>
          </div>

          <div className="qr-modal-body">
            <a
              href={gh.apkUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="qr-modal-card"
              title={isEn ? "Click to download Android APK directly" : "点击直接下载 Android .apk"}
            >
              <img
                src="./assets/mobile-apk-qr.svg"
                width={220}
                height={220}
                alt={isEn ? "Portrait Craft Android APK QR code" : "Portrait Craft Android APK 下载二维码"}
              />
              <span>{isEn ? "Scan or click QR to download .apk" : "扫码或点击二维码直接下载 .apk"}</span>
            </a>

            <p className="qr-modal-tip">{t.dlQrTip}</p>

            <div className="qr-modal-actions">
              <a href={gh.apkUrl} target="_blank" rel="noopener noreferrer" className="btn btn--primary">
                <Download size={16} aria-hidden="true" />
                <span>{gh.apkSize ? `Android .apk (${gh.apkSize})` : "Android .apk"}</span>
              </a>
              <button
                type="button"
                className="btn btn--surface btn--sm"
                onClick={() => onCopy(gh.apkUrl, t.toastCopiedApk)}
              >
                {t.dlCopyApk}
              </button>
            </div>
          </div>
        </div>
      </dialog>
    </section>
  );
}

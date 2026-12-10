import { useCallback, useMemo, useRef, useState } from "react";
import { ArrowLeftRight, ZoomIn } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { MOODS, RAW_FILTER, SCENES, type MoodKey, type SceneKey } from "../data/showcase";

interface HeroDarkroomProps {
  lang: Lang;
  latestTag: string;
  onToast: (msg: string) => void;
}

interface LoupeState {
  visible: boolean;
  x: number;
  y: number;
  bgSize: string;
  bgPos: string;
  isRaw: boolean;
}

export function HeroDarkroom({ lang, latestTag, onToast }: HeroDarkroomProps) {
  const t = COPY[lang];
  const stageRef = useRef<HTMLDivElement>(null);
  const afterImgRef = useRef<HTMLImageElement>(null);
  const draggingRef = useRef(false);

  const [sceneKey, setSceneKey] = useState<SceneKey>("studio");
  const [moodKey, setMoodKey] = useState<MoodKey>("commercial");
  const [split, setSplit] = useState(50);
  const [luma, setLuma] = useState(MOODS.commercial.luma);
  const [contrast, setContrast] = useState(MOODS.commercial.contrast);
  const [warmth, setWarmth] = useState(MOODS.commercial.warmth);
  const [loupeEnabled, setLoupeEnabled] = useState(false);
  const [loupe, setLoupe] = useState<LoupeState>({
    visible: false,
    x: 0,
    y: 0,
    bgSize: "0px 0px",
    bgPos: "0px 0px",
    isRaw: false,
  });

  const activeScene = useMemo(() => SCENES.find((s) => s.key === sceneKey) || SCENES[0], [sceneKey]);
  const activeMood = MOODS[moodKey];

  const afterFilter = useMemo(() => {
    const b = (0.92 + (luma / 100) * 0.19).toFixed(3);
    const c = (0.93 + (contrast / 100) * 0.2).toFixed(3);
    const s = (0.98 + (contrast - 50) * 0.0018 - Math.abs(warmth) * 0.0015).toFixed(3);
    const sep = warmth > 0 ? (warmth * 0.0026).toFixed(3) : "0";
    const hue = (warmth * -0.1).toFixed(1);
    return `brightness(${b}) contrast(${c}) saturate(${s}) sepia(${sep}) hue-rotate(${hue}deg)`;
  }, [luma, contrast, warmth]);

  const liveIta = (activeMood.ita + (luma - activeMood.luma) * 0.14 - warmth * 0.08).toFixed(1);
  const livePores = Math.min(98, Math.max(76, Math.round(activeScene.pores - (luma - 50) * 0.08)));

  const selectMood = useCallback((next: MoodKey) => {
    setMoodKey(next);
    setLuma(MOODS[next].luma);
    setContrast(MOODS[next].contrast);
    setWarmth(MOODS[next].warmth);
  }, []);

  const selectScene = useCallback(
    (next: SceneKey) => {
      const target = SCENES.find((s) => s.key === next);
      if (!target) return;
      setSceneKey(next);
      selectMood(target.defaultPreset);
    },
    [selectMood]
  );

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || !rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(Math.min(95, Math.max(5, pct)));
  }, []);

  const updateLoupe = useCallback(
    (clientX: number, clientY: number) => {
      const rect = stageRef.current?.getBoundingClientRect();
      const img = afterImgRef.current;
      if (!rect || !img) return;

      const x = clientX - rect.left;
      const y = clientY - rect.top;
      if (x < 0 || y < 0 || x > rect.width || y > rect.height) {
        setLoupe((prev) => (prev.visible ? { ...prev, visible: false } : prev));
        return;
      }

      const loupeSize = 160;
      const zoom = 2.15;
      const natW = img.naturalWidth || 1152;
      const natH = img.naturalHeight || 864;
      const stageRatio = rect.width / rect.height;
      const imgRatio = natW / natH;

      let renderW = rect.width;
      let renderH = rect.height;
      let offsetX = 0;
      let offsetY = 0;
      if (stageRatio > imgRatio) {
        renderW = rect.width;
        renderH = rect.width / imgRatio;
        offsetY = (rect.height - renderH) * 0.2;
      } else {
        renderH = rect.height;
        renderW = rect.height * imgRatio;
        offsetX = (rect.width - renderW) * 0.5;
      }

      setLoupe({
        visible: true,
        x: x - loupeSize / 2,
        y: y - loupeSize / 2,
        bgSize: `${renderW * zoom}px ${renderH * zoom}px`,
        bgPos: `${-((x - offsetX) * zoom - loupeSize / 2)}px ${-((y - offsetY) * zoom - loupeSize / 2)}px`,
        isRaw: (x / rect.width) * 100 < split,
      });
    },
    [split]
  );

  const lumaSigned = luma - 38;
  const contSigned = contrast - 40;

  return (
    <section className="section section--tinted" id="darkroom">
      <div className="container">
        <div className="section-header-inline">
          <h2 className="section-title">{t.darkroomTitle}</h2>
          <p className="section-desc">{t.darkroomDesc}</p>
        </div>

        <div className="darkroom-theater" aria-label={lang === "en" ? "Interactive portrait darkroom" : "交互式商业人像暗房工作台"}>
          <div className="theater-topbar">
            <div className="theater-filemeta">
              <span className="theater-status-led" aria-hidden="true" />
              <span className="theater-filename" translate="no">
                {activeScene.filename}
              </span>
            </div>

            <div className="theater-tools">
              <button
                type="button"
                className={`theater-tool-btn${loupeEnabled ? " is-active" : ""}`}
                aria-pressed={loupeEnabled}
                onClick={() => {
                  const next = !loupeEnabled;
                  setLoupeEnabled(next);
                  if (!next) setLoupe((prev) => ({ ...prev, visible: false }));
                  else onToast(t.toastLoupe);
                }}
              >
                <ZoomIn size={14} aria-hidden="true" />
                <span>{t.toolLoupe}</span>
              </button>
              <a href="#changelog" className="theater-engine-pill" translate="no">
                {latestTag} · WebGL2 60fps
              </a>
            </div>
          </div>

          <div className="theater-workspace">
            <div className="theater-canvas-col">
              <div
                ref={stageRef}
                className={`compare-stage${loupeEnabled ? " loupe-enabled" : ""}`}
                role="slider"
                tabIndex={0}
                aria-label={lang === "en" ? "Drag to compare RAW original and retouched portrait" : "左右拖动或使用方向键对比 RAW 原片与精修效果"}
                aria-valuemin={5}
                aria-valuemax={95}
                aria-valuenow={Math.round(split)}
                onPointerDown={(e) => {
                  if (loupeEnabled) return;
                  draggingRef.current = true;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  updateSplitFromClientX(e.clientX);
                }}
                onPointerMove={(e) => {
                  if (loupeEnabled) {
                    updateLoupe(e.clientX, e.clientY);
                    return;
                  }
                  if (draggingRef.current) updateSplitFromClientX(e.clientX);
                }}
                onPointerUp={() => {
                  draggingRef.current = false;
                }}
                onPointerCancel={() => {
                  draggingRef.current = false;
                }}
                onPointerLeave={() => {
                  setLoupe((prev) => (prev.visible ? { ...prev, visible: false } : prev));
                }}
                onKeyDown={(e) => {
                  if (e.key === "ArrowLeft") {
                    e.preventDefault();
                    setSplit((v) => Math.max(5, v - 4));
                  } else if (e.key === "ArrowRight") {
                    e.preventDefault();
                    setSplit((v) => Math.min(95, v + 4));
                  }
                }}
              >
                <div className="compare-layer compare-layer--before">
                  <img
                    src={activeScene.src}
                    alt={lang === "en" ? "Unretouched linear RAW portrait" : "未修饰的商业人像 RAW 原片"}
                    width={1152}
                    height={864}
                    loading="lazy"
                  />
                </div>

                <div
                  className="compare-layer compare-layer--after"
                  style={{ clipPath: `inset(0 0 0 ${split.toFixed(1)}%)` }}
                >
                  <img
                    ref={afterImgRef}
                    src={activeScene.src}
                    alt={lang === "en" ? "Commercial retouched portrait" : "经 Portrait Craft 商业级中性灰精修后的人像效果"}
                    width={1152}
                    height={864}
                    loading="lazy"
                    style={{ filter: afterFilter }}
                  />
                </div>

                {loupeEnabled && loupe.visible && (
                  <div
                    className="optical-loupe"
                    style={{ transform: `translate(${loupe.x}px, ${loupe.y}px)` }}
                    aria-hidden="true"
                  >
                    <div
                      className="loupe-lens"
                      style={{
                        backgroundImage: `url("${activeScene.src}")`,
                        backgroundSize: loupe.bgSize,
                        backgroundPosition: loupe.bgPos,
                        filter: loupe.isRaw ? RAW_FILTER : afterFilter,
                      }}
                    />
                    <div className="loupe-crosshair" />
                    <span className="loupe-readout" translate="no">
                      {loupe.isRaw ? "200% · RAW" : "200% · PORES"}
                    </span>
                  </div>
                )}

                <span className="compare-badge compare-badge--before">{t.compareRaw}</span>
                <span className="compare-badge compare-badge--after">
                  {lang === "en"
                    ? `${activeMood.labelEn} · Web Demo`
                    : `${activeMood.labelZh} · 交互演示`}
                </span>

                <div className="compare-divider" style={{ left: `${split.toFixed(1)}%` }} aria-hidden="true">
                  <div className="compare-handle">
                    <ArrowLeftRight size={15} />
                  </div>
                </div>
              </div>

              <div className="filmstrip-bar" role="group" aria-label={lang === "en" ? "Sample portrait scenes" : "切换商业人像样片场景"}>
                {SCENES.map((scene) => (
                  <button
                    key={scene.key}
                    type="button"
                    className={`film-thumb${scene.key === sceneKey ? " is-active" : ""}`}
                    onClick={() => selectScene(scene.key)}
                  >
                    <img src={scene.src} alt="" width={80} height={60} loading={scene.key === "studio" ? "eager" : "lazy"} aria-hidden="true" />
                    <span>{lang === "en" ? scene.nameEn : scene.nameZh}</span>
                  </button>
                ))}
              </div>
            </div>

            <aside className="theater-inspector" aria-label={lang === "en" ? "Live retouch inspector" : "实时精修参数控制台"}>
              <div className="inspector-block">
                <div className="inspector-head">
                  <span className="inspector-title">{t.inspPresetTitle}</span>
                  <button
                    type="button"
                    className="inspector-reset"
                    onClick={() => {
                      selectMood(moodKey);
                      onToast(t.toastReset);
                    }}
                  >
                    {t.inspReset}
                  </button>
                </div>
                <div className="mood-grid" role="group" aria-label={t.inspPresetTitle}>
                  {(Object.keys(MOODS) as MoodKey[]).map((key) => (
                    <button
                      key={key}
                      type="button"
                      className={`mood-btn${moodKey === key ? " is-active" : ""}`}
                      onClick={() => selectMood(key)}
                    >
                      {lang === "en" ? MOODS[key].nameEn : MOODS[key].nameZh}
                    </button>
                  ))}
                </div>
              </div>

              <div className="inspector-block">
                <div className="inspector-head">
                  <span className="inspector-title">{t.inspSlidersTitle}</span>
                </div>

                <div className="slider-stack">
                  <div className="slider-row">
                    <div className="slider-meta">
                      <label htmlFor="slider-luma">{t.slLuma}</label>
                      <output htmlFor="slider-luma">{lumaSigned > 0 ? `+${lumaSigned}` : lumaSigned}</output>
                    </div>
                    <input
                      id="slider-luma"
                      type="range"
                      min={0}
                      max={100}
                      value={luma}
                      onChange={(e) => setLuma(Number(e.target.value))}
                      className="darkroom-slider"
                    />
                  </div>

                  <div className="slider-row">
                    <div className="slider-meta">
                      <label htmlFor="slider-contrast">{t.slContrast}</label>
                      <output htmlFor="slider-contrast">{contSigned > 0 ? `+${contSigned}` : contSigned}</output>
                    </div>
                    <input
                      id="slider-contrast"
                      type="range"
                      min={0}
                      max={100}
                      value={contrast}
                      onChange={(e) => setContrast(Number(e.target.value))}
                      className="darkroom-slider"
                    />
                  </div>

                  <div className="slider-row">
                    <div className="slider-meta">
                      <label htmlFor="slider-warmth">{t.slWarmth}</label>
                      <output htmlFor="slider-warmth">{warmth > 0 ? `+${warmth}` : warmth}</output>
                    </div>
                    <input
                      id="slider-warmth"
                      type="range"
                      min={-50}
                      max={50}
                      value={warmth}
                      onChange={(e) => setWarmth(Number(e.target.value))}
                      className="darkroom-slider"
                    />
                  </div>
                </div>
              </div>

              <div className="inspector-block inspector-telemetry">
                <div className="inspector-head">
                  <span className="inspector-title">
                    {lang === "en" ? "Interactive Demo Preview" : "网页交互演示示意"}
                  </span>
                </div>
                <div className="telemetry-row">
                  <span translate="no">
                    {lang === "en" ? "Simulated ITA°" : "模拟 CIE LAB ITA°"}
                  </span>
                  <strong>{liveIta}°</strong>
                </div>
                <div className="telemetry-row">
                  <span>{lang === "en" ? `Simulated ${t.telPores}` : `模拟${t.telPores}`}</span>
                  <strong>{livePores}%</strong>
                </div>
                <div className="telemetry-row">
                  <span>{t.telEye}</span>
                  <strong>{lang === "en" ? activeScene.catchlightEn : activeScene.catchlightZh}</strong>
                </div>
                <p className="telemetry-demo-note" style={{ margin: "6px 0 0", fontSize: "11px", opacity: 0.72, lineHeight: 1.45 }}>
                  {lang === "en"
                    ? "Browser-side CSS demo for quick preview; download the desktop app for true 16-bit local AI retouching and measured CIE LAB metrics."
                    : "注：本区为浏览器端 CSS 实时交互演示与滑块模拟读数；真实 16-bit 本地精修对比与实测指标请使用桌面客户端体验。"}
                </p>
              </div>
            </aside>
          </div>
        </div>
      </div>
    </section>
  );
}

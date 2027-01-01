import { tr } from "../../i18n";
import { Camera } from "lucide-react";
import type { PhotoExifSummary, RgbHistogram256 } from "../../types/api";

const VIEW_W = 256;
const VIEW_H = 68;

function buildSmoothAreaPath(bins: number[], peak: number): string {
  const n = bins.length;
  if (n === 0 || peak <= 0) return "";
  const safePeak = Math.max(peak, 1);
  const parts: string[] = [`M 0 ${VIEW_H}`];
  for (let i = 0; i < n; i += 1) {
    const x = n > 1 ? (i / (n - 1)) * VIEW_W : 0;
    const norm = Math.sqrt(Math.max(0, bins[i]) / safePeak);
    const y = VIEW_H - Math.min(1, norm) * (VIEW_H - 4);
    parts.push(`L ${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  parts.push(`L ${VIEW_W} ${VIEW_H} Z`);
  return parts.join(" ");
}

function buildLinePath(bins: number[], peak: number): string {
  const n = bins.length;
  if (n === 0 || peak <= 0) return "";
  const safePeak = Math.max(peak, 1);
  const parts: string[] = [];
  for (let i = 0; i < n; i += 1) {
    const x = n > 1 ? (i / (n - 1)) * VIEW_W : 0;
    const norm = Math.sqrt(Math.max(0, bins[i]) / safePeak);
    const y = VIEW_H - Math.min(1, norm) * (VIEW_H - 4);
    parts.push(`${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  return parts.join(" ");
}

function classifySkinHueHint(hueDeg: number): string {
  if (hueDeg >= 10 && hueDeg <= 32) return tr("darkroomHistogram.warmSkin");
  if (hueDeg < 10 || hueDeg >= 340) return tr("darkroomHistogram.redMagenta");
  if (hueDeg > 32 && hueDeg <= 58) return tr("darkroomHistogram.yellowGold");
  return tr("darkroomHistogram.ambientCast");
}

export interface DarkroomHistogramProps {
  histogram?: number[];
  histogramRgb?: RgbHistogram256 | null;
  exif?: PhotoExifSummary | null;
}

export function DarkroomHistogram({
  histogram,
  histogramRgb,
  exif,
}: DarkroomHistogramProps) {
  const hasRgb = Boolean(
    histogramRgb &&
      histogramRgb.r.length === 256 &&
      histogramRgb.g.length === 256 &&
      histogramRgb.b.length === 256,
  );
  if (!hasRgb && (!histogram || histogram.length === 0) && !exif?.display_line) {
    return null;
  }

  let peak = 1;
  if (hasRgb && histogramRgb) {
    // Ignore extreme 0 / 255 solid-backdrop spikes when scaling inner histogram body
    const inner = [
      ...histogramRgb.r.slice(2, 254),
      ...histogramRgb.g.slice(2, 254),
      ...histogramRgb.b.slice(2, 254),
    ];
    const maxInner = inner.length ? Math.max(...inner) : 0;
    const maxAll = Math.max(...histogramRgb.r, ...histogramRgb.g, ...histogramRgb.b, 1);
    peak = maxInner > maxAll * 0.08 ? maxInner : maxAll;
  } else if (histogram && histogram.length > 0) {
    peak = Math.max(...histogram, 1);
  }

  const shadowClip = histogramRgb?.shadow_clip_pct ?? 0;
  const highlightClip = histogramRgb?.highlight_clip_pct ?? 0;
  const skinLuma = histogramRgb?.skin_luma_pct ?? null;
  const skinHue = histogramRgb?.skin_hue_deg ?? null;
  const skinX = skinLuma !== null ? (Math.max(0, Math.min(100, skinLuma)) / 100) * VIEW_W : null;

  return (
    <div className="darkroom-scope-card" aria-label={tr("darkroomHistogram.histogramAndCaptureSettings")}>
      {(hasRgb || (histogram && histogram.length > 0)) && (
        <div className="darkroom-hist-box">
          <div className="darkroom-hist-badges">
            <span
              className={`hist-clip-badge ${shadowClip >= 1.5 ? "is-warn" : ""}`}
              title={tr("darkroomHistogram.clippedShadows", { value: shadowClip.toFixed(1) })}
            >
              {tr("darkroomHistogram.darks")} {shadowClip.toFixed(1)}%
            </span>
            {skinLuma !== null && (
              <span
                className="hist-skin-badge"
                title={
                  skinHue !== null
                    ? tr("darkroomHistogram.skinLightnessHue", { value: skinLuma.toFixed(0), value2: skinHue.toFixed(0), classifySkinHueHint: classifySkinHueHint(skinHue) })
                    : tr("darkroomHistogram.skinLightnessSuggested5876", { value: skinLuma.toFixed(0) })
                }
              >
                {tr("darkroomHistogram.skinL")} {skinLuma.toFixed(0)}%
                {skinHue !== null ? ` · ${skinHue.toFixed(0)}° ${classifySkinHueHint(skinHue)}` : ""}
              </span>
            )}
            <span
              className={`hist-clip-badge ${highlightClip >= 1.5 ? "is-warn" : ""}`}
              title={tr("darkroomHistogram.clippedHighlights", { value: highlightClip.toFixed(1) })}
            >
              {tr("centerViewport.highlights")} {highlightClip.toFixed(1)}%
            </span>
          </div>

          <svg
            className="darkroom-hist-svg"
            viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
            preserveAspectRatio="none"
            role="img"
            aria-label={hasRgb ? tr("darkroomHistogram.256LevelRgbHistogram") : tr("darkroomHistogram.luminanceHistogram")}
          >
            {/* Subtle exposure zone gridlines (25% / 50% / 75%) */}
            <line x1="64" y1="0" x2="64" y2={VIEW_H} className="hist-grid-line" />
            <line x1="128" y1="0" x2="128" y2={VIEW_H} className="hist-grid-line" />
            <line x1="192" y1="0" x2="192" y2={VIEW_H} className="hist-grid-line" />

            {/* Portrait skin golden exposure band (58% - 76%) */}
            {skinX !== null && (
              <rect
                x={(0.58 * VIEW_W).toFixed(1)}
                y="0"
                width={(0.18 * VIEW_W).toFixed(1)}
                height={VIEW_H}
                className="hist-skin-zone"
              />
            )}

            {hasRgb && histogramRgb ? (
              <g className="hist-rgb-group">
                <path d={buildSmoothAreaPath(histogramRgb.r, peak)} className="hist-ch-r" />
                <path d={buildSmoothAreaPath(histogramRgb.g, peak)} className="hist-ch-g" />
                <path d={buildSmoothAreaPath(histogramRgb.b, peak)} className="hist-ch-b" />
                <path d={buildLinePath(histogramRgb.l, peak)} className="hist-ch-l-stroke" />
              </g>
            ) : (
              histogram && (
                <path d={buildSmoothAreaPath(histogram, peak)} className="hist-ch-l-fallback" />
              )
            )}

            {skinX !== null && (
              <line
                x1={skinX.toFixed(1)}
                y1="0"
                x2={skinX.toFixed(1)}
                y2={VIEW_H}
                className="hist-skin-needle"
              />
            )}
          </svg>
        </div>
      )}

      {exif?.display_line && (
        <div className="darkroom-exif-bar" title={exif.display_line}>
          <Camera size={11} aria-hidden="true" className="darkroom-exif-icon" />
          <span className="darkroom-exif-text">{exif.display_line}</span>
        </div>
      )}
    </div>
  );
}

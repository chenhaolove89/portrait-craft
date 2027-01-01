import { t } from "../i18n";
import React from "react";
import { RotateCcw } from "lucide-react";

export interface SliderFillGeometry {
  leftPercent: number;
  widthPercent: number;
  anchorPercent: number;
  isBipolar: boolean;
  isModified: boolean;
}

/**
 * Compute fill bar geometry for both unipolar (0..max) and bipolar (-min..+max)
 * precision tick sliders so active values grow smoothly from the zero anchor.
 */
export function computeSliderFillGeometry(
  value: number,
  min: number,
  max: number,
  defaultValue = 0,
): SliderFillGeometry {
  const span = max - min;
  if (!Number.isFinite(span) || span <= 0) {
    return {
      leftPercent: 0,
      widthPercent: 0,
      anchorPercent: 0,
      isBipolar: false,
      isModified: false,
    };
  }
  const clamped = Math.min(max, Math.max(min, value));
  const isBipolar = min < 0 && max > 0;
  const anchorValue = isBipolar ? 0 : min;
  const anchorPercent = ((anchorValue - min) / span) * 100;
  const valuePercent = ((clamped - min) / span) * 100;
  const leftPercent = Math.min(anchorPercent, valuePercent);
  const widthPercent = Math.abs(valuePercent - anchorPercent);
  const isModified = Math.abs(clamped - defaultValue) > 1e-4;

  return {
    leftPercent: Number(leftPercent.toFixed(3)),
    widthPercent: Number(widthPercent.toFixed(3)),
    anchorPercent: Number(anchorPercent.toFixed(3)),
    isBipolar,
    isModified,
  };
}

export interface PixCakeTickSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue?: number;
  displayValue: string;
  trackVariant?: "default" | "temp" | "tint";
  onChange: (next: number) => void;
  sectionResetLabel?: string;
  onResetSection?: () => void;
}

const TICK_INDICES = Array.from({ length: 41 }, (_, idx) => idx);

export const PixCakeTickSlider: React.FC<PixCakeTickSliderProps> = ({
  label,
  value,
  min,
  max,
  step,
  defaultValue = 0,
  displayValue,
  trackVariant = "default",
  onChange,
  sectionResetLabel,
  onResetSection,
}) => {
  const geom = computeSliderFillGeometry(value, min, max, defaultValue);
  const anchorTickIdx = Math.round((geom.anchorPercent / 100) * (TICK_INDICES.length - 1));

  return (
    <div className="pc-tick-slider">
      <div className="pc-tick-head">
        <div className="pc-tick-title-group">
          <span
            className="pc-tick-label"
            onDoubleClick={() => onChange(defaultValue)}
            title={t("slider.default")}
          >
            {label}
          </span>
          <span className={`pc-tick-value ${geom.isModified ? "is-modified" : ""}`}>
            {displayValue}
          </span>
        </div>

        <div className="pc-tick-actions">
          <button
            type="button"
            className="pc-tick-reset-btn"
            disabled={!geom.isModified}
            onClick={() => onChange(defaultValue)}
            title={t("slider.resetLabel", { label })}
            aria-label={t("slider.resetLabel", { label })}
          >
            <RotateCcw size={12} />
            <span>{t("slider.reset")}</span>
          </button>
          {onResetSection && sectionResetLabel && (
            <button
              type="button"
              className="pc-tick-section-reset"
              onClick={onResetSection}
              title={sectionResetLabel}
            >
              {sectionResetLabel}
            </button>
          )}
        </div>
      </div>

      <div className={`pc-tick-track-wrap is-variant-${trackVariant}`}>
        <div className="pc-tick-ruler" aria-hidden="true">
          {TICK_INDICES.map((idx) => {
            const isAnchor = geom.isBipolar && idx === anchorTickIdx;
            const isMajor = idx % 5 === 0;
            return (
              <span
                key={idx}
                className={`pc-tick-mark ${isMajor ? "is-major" : ""} ${isAnchor ? "is-anchor" : ""}`}
              />
            );
          })}
        </div>

        <div className="pc-tick-rail" aria-hidden="true">
          <div
            className="pc-tick-fill"
            style={{
              left: `${geom.leftPercent}%`,
              width: `${geom.widthPercent}%`,
            }}
          />
          {geom.isBipolar && (
            <span
              className="pc-tick-zero-dot"
              style={{ left: `${geom.anchorPercent}%` }}
            />
          )}
        </div>

        <input
          type="range"
          className="pc-tick-input"
          aria-label={label}
          aria-valuetext={displayValue}
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          onDoubleClick={() => onChange(defaultValue)}
        />
      </div>
    </div>
  );
};

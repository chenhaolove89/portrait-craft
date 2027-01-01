import { tr } from "../i18n";
import { useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";

export interface OpticalSliderProps {
  label: string;
  ariaLabel?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  decimals?: number;
  suffix?: string;
  capLabel?: string;
  capTitle?: string;
  disabled?: boolean;
  defaultValue?: number;
  hint?: string;
  onChange: (value: number) => void;
  onResetDefault?: () => void;
}

/**
 * 精密暗房光学滑块组件：
 * - 保留原生 <input type="range"> 与 aria-valuetext 保障键盘及无障碍体验
 * - 根据 scaledStep 智能推导显示小数位，避免 0.2%–2.5% 等精细滑块截断为整数
 * - 支持单击数值直接键入精确数值（Enter/失焦提交、Esc 取消），双击标题/轨道/数值一键复位
 */
export function OpticalSlider({
  label,
  ariaLabel,
  value,
  min,
  max,
  step = 0.01,
  scale = 100,
  decimals,
  suffix = "",
  capLabel,
  capTitle,
  disabled = false,
  defaultValue = 0,
  hint,
  onChange,
  onResetDefault,
}: OpticalSliderProps) {
  const [editing, setEditing] = useState(false);
  const [draftText, setDraftText] = useState("");
  const clickTimerRef = useRef<number | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => {
      if (clickTimerRef.current !== null) {
        window.clearTimeout(clickTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (clickTimerRef.current !== null) {
      window.clearTimeout(clickTimerRef.current);
      clickTimerRef.current = null;
    }
    setEditing(false);
  }, [disabled, label, value]);

  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editing]);

  const clampedDefault = Math.max(min, Math.min(max, defaultValue));
  const span = Math.max(1e-6, max - min);
  const pct = Math.max(0, Math.min(100, ((value - min) / span) * 100));
  const bipolar = min < 0 && max > 0;
  const zeroPct = bipolar ? ((0 - min) / span) * 100 : ((clampedDefault - min) / span) * 100;
  const fillStart = bipolar ? Math.min(zeroPct, pct) : 0;
  const fillEnd = bipolar ? Math.max(zeroPct, pct) : pct;
  const modifiedFromDefault = Math.abs(value - clampedDefault) > step * 0.45;
  const active = Math.abs(value - (bipolar ? 0 : clampedDefault)) > step * 0.45 || modifiedFromDefault;

  const scaledStep = Math.abs(step * scale);
  const resolvedDecimals =
    decimals !== undefined
      ? decimals
      : Math.abs(scaledStep - Math.round(scaledStep)) < 1e-6
        ? 0
        : scaledStep >= 0.095
          ? 1
          : 2;

  const formatted = (value * scale).toFixed(resolvedDecimals);
  const defaultFormatted = (clampedDefault * scale).toFixed(resolvedDecimals);
  const valueText = `${bipolar && value > 0 ? `+${formatted}` : formatted}${suffix}`;

  const cancelPendingClick = () => {
    if (clickTimerRef.current !== null) {
      window.clearTimeout(clickTimerRef.current);
      clickTimerRef.current = null;
    }
  };

  const handleReset = () => {
    cancelPendingClick();
    setEditing(false);
    if (disabled) return;
    if (onResetDefault) onResetDefault();
    else if (Math.abs(value - clampedDefault) > 1e-6) onChange(clampedDefault);
  };

  const handleOutputClick = () => {
    if (disabled) return;
    cancelPendingClick();
    clickTimerRef.current = window.setTimeout(() => {
      clickTimerRef.current = null;
      setDraftText(formatted);
      setEditing(true);
    }, 180);
  };

  const commitDraft = () => {
    setEditing(false);
    if (disabled) return;
    const cleaned = draftText.trim().replace(/[%°+]/g, "");
    if (!cleaned) return;
    const parsed = Number.parseFloat(cleaned);
    if (!Number.isFinite(parsed)) return;
    const scaled = scale !== 0 ? parsed / scale : parsed;
    const clamped = Math.max(min, Math.min(max, scaled));
    const snapped = step > 0 ? Math.round((clamped - min) / step) * step + min : clamped;
    const finalVal = Math.max(min, Math.min(max, Number(snapped.toFixed(6))));
    if (Math.abs(finalVal - value) > 1e-6) {
      onChange(finalVal);
    }
  };

  const sliderStyle = {
    "--fill-start": `${fillStart}%`,
    "--fill-end": `${fillEnd}%`,
  } as CSSProperties;

  const showZeroTick = bipolar || (clampedDefault > min + span * 0.03 && clampedDefault < max - span * 0.03);
  const baseHint = hint
    ? tr("opticalSlider.clickToEnterDoubleClickTo", { hint, defaultFormatted, suffix })
    : tr("opticalSlider.clickValueToTypeDoubleClick", { defaultFormatted, suffix });
  const resolvedCapTitle = capLabel ? (capTitle ?? tr("opticalSlider.limited", { capLabel })) : undefined;

  return (
    <div
      className={`edit-range pc-optical-range ${active ? "is-active" : ""} ${modifiedFromDefault ? "is-modified" : ""} ${bipolar ? "is-bipolar" : ""}`}
      title={resolvedCapTitle ? `${baseHint} · ${resolvedCapTitle}` : baseHint}
    >
      <span className="range-label-wrap" onDoubleClick={handleReset}>
        <span>{label}</span>
        {capLabel && (
          <span className="pc-slider-cap-tag" title={resolvedCapTitle}>
            {capLabel}
          </span>
        )}
        {modifiedFromDefault && !disabled && (
          <button
            type="button"
            className="range-reset-dot"
            aria-label={tr("opticalSlider.resetToDefault", { label })}
            title={tr("opticalSlider.restoreDefault", { defaultFormatted, suffix })}
            onClick={handleReset}
            onDoubleClick={handleReset}
          />
        )}
      </span>
      {editing ? (
        <input
          ref={inputRef}
          type="text"
          inputMode="decimal"
          className="pc-slider-num-input tnum"
          aria-label={tr("opticalSlider.enterValue", { label })}
          disabled={disabled}
          value={draftText}
          onChange={(event) => setDraftText(event.target.value)}
          onBlur={commitDraft}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              commitDraft();
            } else if (event.key === "Escape") {
              event.preventDefault();
              event.stopPropagation();
              setEditing(false);
            }
          }}
        />
      ) : (
        <output
          className={modifiedFromDefault ? "active-value" : undefined}
          onClick={handleOutputClick}
          onDoubleClick={handleReset}
        >
          {valueText}
        </output>
      )}
      <div className="pc-slider-track-wrap" onDoubleClick={handleReset}>
        <span className="pc-slider-ticks" aria-hidden="true" />
        {showZeroTick && (
          <span
            className="pc-slider-zero-tick"
            style={{ left: `${zeroPct}%` }}
            aria-hidden="true"
          />
        )}
        <input
          type="range"
          aria-label={ariaLabel ?? label}
          aria-valuetext={valueText}
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          style={sliderStyle}
          onChange={(event) => onChange(Number(event.target.value))}
        />
      </div>
    </div>
  );
}

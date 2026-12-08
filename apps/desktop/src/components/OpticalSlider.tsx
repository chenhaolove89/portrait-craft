import type { CSSProperties } from "react";

export interface OpticalSliderProps {
  label: string;
  ariaLabel?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  suffix?: string;
  disabled?: boolean;
  defaultValue?: number;
  hint?: string;
  onChange: (value: number) => void;
  onResetDefault?: () => void;
}

/**
 * 2px 精密光学滑块组件：
 * - 保留原生 <input type="range"> 保障键盘及无障碍体验
 * - 支持单向与双向 0 点中心微刻度
 * - 等宽 tabular-nums 右对齐数值显示，双击标题/数值/轨道均可复位
 */
export function OpticalSlider({
  label,
  ariaLabel,
  value,
  min,
  max,
  step = 0.01,
  scale = 100,
  suffix = "",
  disabled = false,
  defaultValue = 0,
  hint,
  onChange,
  onResetDefault,
}: OpticalSliderProps) {
  const clampedDefault = Math.max(min, Math.min(max, defaultValue));
  const span = Math.max(1e-6, max - min);
  const pct = Math.max(0, Math.min(100, ((value - min) / span) * 100));
  const bipolar = min < 0 && max > 0;
  const zeroPct = bipolar ? ((0 - min) / span) * 100 : ((clampedDefault - min) / span) * 100;
  const fillStart = bipolar ? Math.min(zeroPct, pct) : 0;
  const fillEnd = bipolar ? Math.max(zeroPct, pct) : pct;
  const modifiedFromDefault = Math.abs(value - clampedDefault) > step * 0.45;
  const active = Math.abs(value - (bipolar ? 0 : clampedDefault)) > step * 0.45 || modifiedFromDefault;
  const decimals = scale === 1 && step < 1 ? 2 : 0;
  const formatted = (value * scale).toFixed(decimals);
  const defaultFormatted = (clampedDefault * scale).toFixed(decimals);

  const handleReset = () => {
    if (disabled) return;
    if (onResetDefault) onResetDefault();
    else if (Math.abs(value - clampedDefault) > 1e-6) onChange(clampedDefault);
  };

  const sliderStyle = {
    "--fill-start": `${fillStart}%`,
    "--fill-end": `${fillEnd}%`,
  } as CSSProperties;

  const showZeroTick = bipolar || (clampedDefault > min + span * 0.03 && clampedDefault < max - span * 0.03);

  return (
    <div
      className={`edit-range pc-optical-range ${active ? "is-active" : ""} ${modifiedFromDefault ? "is-modified" : ""}`}
      title={hint ? `${hint} · 双击名称或数值恢复默认 (${defaultFormatted}${suffix})` : `双击名称或数值恢复默认 (${defaultFormatted}${suffix})`}
    >
      <span className="range-label-wrap" onDoubleClick={handleReset}>
        <span>{label}</span>
        {modifiedFromDefault && !disabled && (
          <button
            type="button"
            className="range-reset-dot"
            aria-label={`恢复 ${label} 默认值`}
            title={`恢复默认值 (${defaultFormatted}${suffix})`}
            onClick={handleReset}
            onDoubleClick={handleReset}
          />
        )}
      </span>
      <output className={modifiedFromDefault ? "active-value" : undefined} onDoubleClick={handleReset}>
        {bipolar && value > 0 ? `+${formatted}` : formatted}{suffix}
      </output>
      <div className="pc-slider-track-wrap" onDoubleClick={handleReset}>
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

import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { RotateCcw } from "lucide-react";
import { defaultColorGrading } from "../services/recipes";
import type { ColorGradingSettings, ColorWheelSettings } from "../types/api";
import { OpticalSlider } from "./OpticalSlider";

type WheelKey = "shadows" | "midtones" | "highlights";
type WheelViewMode = "all" | WheelKey;

const WHEEL_META: ReadonlyArray<{ key: WheelKey; label: string; shortLabel: string }> = [
  { key: "shadows", label: "阴影", shortLabel: "阴影" },
  { key: "midtones", label: "中间调", shortLabel: "中灰" },
  { key: "highlights", label: "高光", shortLabel: "高光" },
];

interface SingleWheelProps {
  wheelKey: WheelKey;
  label: string;
  value: ColorWheelSettings;
  defaultValue: ColorWheelSettings;
  size: number;
  expanded?: boolean;
  onChange: (next: ColorWheelSettings) => void;
  onReset: () => void;
}

export function wheelDotPosition(hue: number, saturation: number, radius: number): { x: number; y: number } {
  const rad = ((hue - 90) * Math.PI) / 180;
  const dist = (Math.max(0, Math.min(100, saturation)) / 100) * radius;
  return {
    x: Math.cos(rad) * dist,
    y: Math.sin(rad) * dist,
  };
}

export function pointerToWheelHueSat(
  clientX: number,
  clientY: number,
  rect: Pick<DOMRect, "left" | "top" | "width" | "height">,
): { hue: number; saturation: number } {
  const cx = rect.left + rect.width * 0.5;
  const cy = rect.top + rect.height * 0.5;
  const radius = Math.max(1, Math.min(rect.width, rect.height) * 0.5 - 4);
  const dx = clientX - cx;
  const dy = clientY - cy;
  const dist = Math.min(radius, Math.hypot(dx, dy));
  const saturation = Math.round((dist / radius) * 100);
  if (saturation === 0) {
    return { hue: 0, saturation: 0 };
  }
  const rawDeg = (Math.atan2(dy, dx) * 180) / Math.PI + 90;
  const hue = Math.round(((rawDeg % 360) + 360) % 360) % 360;
  return { hue, saturation };
}

function normalizeWheelHue(hue: number): number {
  return ((Math.round(hue) % 360) + 360) % 360;
}

function wheelValuesDiffer(a: ColorWheelSettings, b: ColorWheelSettings): boolean {
  return (
    ((a.saturation > 0 || b.saturation > 0) && normalizeWheelHue(a.hue) !== normalizeWheelHue(b.hue)) ||
    Math.round(a.saturation) !== Math.round(b.saturation) ||
    Math.round(a.luminance) !== Math.round(b.luminance)
  );
}

function SingleColorWheel({
  wheelKey,
  label,
  value,
  defaultValue,
  size,
  expanded = false,
  onChange,
  onReset,
}: SingleWheelProps) {
  const wheelRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);
  const [draftValue, setDraftValue] = useState<ColorWheelSettings | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    didDrag: boolean;
    lastEmitted: ColorWheelSettings;
  } | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const pendingEmitRef = useRef<ColorWheelSettings | null>(null);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  const cancelPendingFrame = () => {
    if (rafIdRef.current !== null && typeof window !== "undefined") {
      window.cancelAnimationFrame(rafIdRef.current);
    }
    rafIdRef.current = null;
    pendingEmitRef.current = null;
  };

  useEffect(() => () => cancelPendingFrame(), []);

  const displayValue = draftValue ?? value;
  const activeRadius = size * 0.5 - 4;
  const dot = wheelDotPosition(displayValue.hue, displayValue.saturation, activeRadius);
  const modified = wheelValuesDiffer(displayValue, defaultValue);
  const swatchColor = displayValue.saturation > 0
    ? `hsl(${Math.round(displayValue.hue)}, ${Math.min(88, Math.max(24, Math.round(displayValue.saturation * 0.85)))}%, 62%)`
    : "#eceef2";

  const computeFromPointer = (event: ReactPointerEvent<HTMLDivElement>): ColorWheelSettings | null => {
    const node = wheelRef.current;
    if (!node) return null;
    const rect = node.getBoundingClientRect();
    const { hue, saturation } = pointerToWheelHueSat(event.clientX, event.clientY, rect);
    return { ...value, hue: saturation === 0 ? value.hue : hue, saturation };
  };

  const releaseCapture = (target: HTMLDivElement, pointerId: number) => {
    try {
      if (target.hasPointerCapture?.(pointerId)) {
        target.releasePointerCapture(pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
  };

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || !event.isPrimary || dragRef.current) return;
    event.preventDefault();
    event.currentTarget.focus?.();
    cancelPendingFrame();
    dragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      didDrag: false,
      lastEmitted: value,
    };
    setDragging(true);
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture is unavailable.
    }
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    if (!drag.didDrag && Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) < 2) {
      return;
    }
    drag.didDrag = true;
    const next = computeFromPointer(event);
    if (!next) return;
    setDraftValue(next);
    pendingEmitRef.current = next;
    if (rafIdRef.current === null && typeof window !== "undefined") {
      rafIdRef.current = window.requestAnimationFrame(() => {
        rafIdRef.current = null;
        const pending = pendingEmitRef.current;
        pendingEmitRef.current = null;
        const activeDrag = dragRef.current;
        if (!pending || !activeDrag) return;
        if (!wheelValuesDiffer(pending, activeDrag.lastEmitted)) return;
        activeDrag.lastEmitted = pending;
        onChangeRef.current(pending);
      });
    }
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    cancelPendingFrame();
    dragRef.current = null;
    setDragging(false);
    setDraftValue(null);
    releaseCapture(event.currentTarget, event.pointerId);
    if (!drag.didDrag) return;
    const next = computeFromPointer(event);
    if (next && wheelValuesDiffer(next, drag.lastEmitted)) {
      onChangeRef.current(next);
    }
  };

  const handlePointerCancel = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    cancelPendingFrame();
    dragRef.current = null;
    setDragging(false);
    setDraftValue(null);
    releaseCapture(event.currentTarget, event.pointerId);
  };

  return (
    <div className={`cg-wheel-card ${expanded ? "is-expanded" : ""} ${modified ? "is-modified" : ""}`}>
      <div className="cg-wheel-head">
        <span className="cg-wheel-title">{label}</span>
        <span className="cg-wheel-readout tnum">
          H {Math.round(displayValue.hue)}° · S {Math.round(displayValue.saturation)}
        </span>
      </div>

      <div
        ref={wheelRef}
        className={`cg-wheel-disc ${dragging ? "is-dragging" : ""}`}
        style={{ width: `${size}px`, height: `${size}px` }}
        role="application"
        aria-label={`${label}色轮（拖拽调色，双击复位）`}
        data-wheel={wheelKey}
        tabIndex={0}
        title="拖拽调整色相与饱和度 · 双击复位该色轮"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerCancel}
        onLostPointerCapture={handlePointerCancel}
        onDoubleClick={(event) => {
          event.stopPropagation();
          if (wheelValuesDiffer(value, defaultValue)) {
            onReset();
          }
        }}
        onKeyDown={(event) => {
          if (event.key === "Backspace" || event.key === "Delete" || event.key === "0") {
            event.preventDefault();
            event.stopPropagation();
            if (wheelValuesDiffer(value, defaultValue)) {
              onReset();
            }
          }
        }}
      >
        <span className="cg-wheel-spectrum" aria-hidden="true" />
        <span className="cg-wheel-core-vignette" aria-hidden="true" />
        <span className="cg-wheel-crosshair-x" aria-hidden="true" />
        <span className="cg-wheel-crosshair-y" aria-hidden="true" />
        <svg
          className="cg-wheel-vector"
          width={size}
          height={size}
          viewBox={`${-size * 0.5} ${-size * 0.5} ${size} ${size}`}
          aria-hidden="true"
        >
          <line
            x1={0}
            y1={0}
            x2={dot.x}
            y2={dot.y}
            stroke="rgba(236, 238, 242, 0.52)"
            strokeWidth={1.15}
            strokeDasharray={displayValue.saturation > 0 ? undefined : "2 2"}
          />
        </svg>
        <span
          className="cg-wheel-handle"
          style={{
            transform: `translate(${dot.x}px, ${dot.y}px)`,
            backgroundColor: swatchColor,
          }}
          aria-hidden="true"
        />
      </div>

      <div className="cg-wheel-luma">
        <OpticalSlider
          label={expanded ? `${label}明度` : "明度"}
          ariaLabel={`${label}明度`}
          min={-100}
          max={100}
          step={1}
          scale={1}
          defaultValue={defaultValue.luminance}
          value={value.luminance}
          onChange={(lum) => onChange({ ...value, luminance: Math.round(lum) })}
        />
      </div>

      {expanded && (
        <div className="slider-stack cg-wheel-fine-sliders">
          <OpticalSlider
            label="色相 (°)"
            ariaLabel={`${label}色相`}
            min={0}
            max={360}
            step={1}
            scale={1}
            suffix="°"
            defaultValue={normalizeWheelHue(defaultValue.hue)}
            value={normalizeWheelHue(value.hue)}
            onChange={(hue) => onChange({ ...value, hue: normalizeWheelHue(hue) })}
          />
          <OpticalSlider
            label="饱和度"
            ariaLabel={`${label}饱和度`}
            min={0}
            max={100}
            step={1}
            scale={1}
            defaultValue={defaultValue.saturation}
            value={value.saturation}
            onChange={(sat) => onChange({ ...value, saturation: Math.round(sat) })}
          />
        </div>
      )}
    </div>
  );
}

interface ColorGradingWheelsProps {
  value: ColorGradingSettings;
  defaultValue?: ColorGradingSettings;
  onChange: (next: ColorGradingSettings, label: string) => void;
}

export function ColorGradingWheels({
  value,
  defaultValue = defaultColorGrading(),
  onChange,
}: ColorGradingWheelsProps) {
  const [viewMode, setViewMode] = useState<WheelViewMode>("all");

  const hasAnyChange =
    wheelValuesDiffer(value.shadows, defaultValue.shadows) ||
    wheelValuesDiffer(value.midtones, defaultValue.midtones) ||
    wheelValuesDiffer(value.highlights, defaultValue.highlights) ||
    value.blending !== defaultValue.blending ||
    value.balance !== defaultValue.balance;

  const updateWheel = (key: WheelKey, nextWheel: ColorWheelSettings, label: string) => {
    onChange({ ...value, [key]: nextWheel }, label);
  };

  return (
    <div className="cg-container" aria-label="颜色分级三色轮">
      <div className="cg-toolbar">
        <div className="cg-view-tabs" role="tablist" aria-label="三色轮视图切换">
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "all"}
            className={`cg-tab-btn ${viewMode === "all" ? "is-active" : ""}`}
            onClick={() => setViewMode("all")}
          >
            三轮
          </button>
          {WHEEL_META.map((item) => {
            const activeWheel = wheelValuesDiffer(value[item.key], defaultValue[item.key]);
            return (
              <button
                key={item.key}
                type="button"
                role="tab"
                aria-selected={viewMode === item.key}
                className={`cg-tab-btn ${viewMode === item.key ? "is-active" : ""} ${activeWheel ? "has-edit" : ""}`}
                onClick={() => setViewMode(item.key)}
              >
                {item.shortLabel}
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="link-btn cg-reset-all"
          disabled={!hasAnyChange}
          title="复位颜色分级三色轮全部参数"
          onClick={() =>
            onChange(
              {
                shadows: { ...defaultValue.shadows },
                midtones: { ...defaultValue.midtones },
                highlights: { ...defaultValue.highlights },
                blending: defaultValue.blending,
                balance: defaultValue.balance,
              },
              "复位颜色分级三色轮",
            )
          }
        >
          <RotateCcw size={11} aria-hidden="true" /> 复位
        </button>
      </div>

      {viewMode === "all" ? (
        <div className="cg-wheels-trio">
          {WHEEL_META.map((item) => (
            <SingleColorWheel
              key={item.key}
              wheelKey={item.key}
              label={item.shortLabel}
              value={value[item.key]}
              defaultValue={defaultValue[item.key]}
              size={76}
              onChange={(next) => updateWheel(item.key, next, `颜色分级·${item.label}`)}
              onReset={() => updateWheel(item.key, { ...defaultValue[item.key] }, `复位颜色分级·${item.label}`)}
            />
          ))}
        </div>
      ) : (
        <div className="cg-wheel-single">
          {(() => {
            const meta = WHEEL_META.find((item) => item.key === viewMode) ?? WHEEL_META[0];
            return (
              <SingleColorWheel
                key={meta.key}
                wheelKey={meta.key}
                label={meta.label}
                value={value[meta.key]}
                defaultValue={defaultValue[meta.key]}
                size={156}
                expanded
                onChange={(next) => updateWheel(meta.key, next, `颜色分级·${meta.label}`)}
                onReset={() => updateWheel(meta.key, { ...defaultValue[meta.key] }, `复位颜色分级·${meta.label}`)}
              />
            );
          })()}
        </div>
      )}

      <div className="slider-stack cg-global-sliders">
        <OpticalSlider
          label="混合 (Blending)"
          min={0}
          max={100}
          step={1}
          scale={1}
          defaultValue={defaultValue.blending}
          value={value.blending}
          hint="控制阴影 / 中间调 / 高光三段色轮的重叠平滑宽度"
          onChange={(blending) => onChange({ ...value, blending: Math.round(blending) }, "颜色分级·混合")}
        />
        <OpticalSlider
          label="平衡 (Balance)"
          min={-100}
          max={100}
          step={1}
          scale={1}
          defaultValue={defaultValue.balance}
          value={value.balance}
          hint="负值扩展阴影着色域，正值扩展高光着色域"
          onChange={(balance) => onChange({ ...value, balance: Math.round(balance) }, "颜色分级·平衡")}
        />
      </div>
    </div>
  );
}

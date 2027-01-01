import { historyMessage, type HistoryLabel } from "../i18n/history";
import { tr } from "../i18n";
import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { RotateCcw } from "lucide-react";
import type { ColorAdjustments, ToneCurve } from "../types/api";

export type CurveChannel = "rgb" | "red" | "green" | "blue";

interface ToneCurveEditorProps {
  color: ColorAdjustments;
  defaultColor: ColorAdjustments;
  histogram?: number[];
  onChange: (patch: Partial<ColorAdjustments>, label: HistoryLabel) => void;
}

const DEFAULT_CURVE: ToneCurve = [0, 0.25, 0.5, 0.75, 1];
const KNOT_X = [0, 0.25, 0.5, 0.75, 1] as const;
const knotLabels = () => [tr("toneCurveEditor.blackPoint"), tr("centerViewport.shadows"), tr("centerViewport.midtones"), tr("centerViewport.highlights"), tr("toneCurveEditor.whitePoint")] as const;

const CHANNELS: Array<{
  key: CurveChannel;
  field: "curve" | "curve_red" | "curve_green" | "curve_blue";
  label: string;
  stroke: string;
}> = [
  { key: "rgb", field: "curve", label: "RGB", stroke: "#eceef2" },
  { key: "red", field: "curve_red", get label() { return tr("editWorkbench.red"); }, stroke: "#e07874" },
  { key: "green", field: "curve_green", get label() { return tr("editWorkbench.green"); }, stroke: "#6bc284" },
  { key: "blue", field: "curve_blue", get label() { return tr("editWorkbench.blue"); }, stroke: "#6c9be0" },
];

/** Evaluate C1 monotonic PCHIP interpolation matching backend adjustments._pchip_curve_lut and WebGL2 buildPchipCurveLut. */
export function evaluatePchipCurve(curve: ToneCurve, samples = 64): Array<[number, number]> {
  const xs = KNOT_X;
  const ys = curve;
  const n = 5;
  const h = 0.25;
  const deltas = [
    (ys[1] - ys[0]) / h,
    (ys[2] - ys[1]) / h,
    (ys[3] - ys[2]) / h,
    (ys[4] - ys[3]) / h,
  ];
  const d = [0, 0, 0, 0, 0];

  for (let i = 1; i < n - 1; i += 1) {
    if (deltas[i - 1] * deltas[i] > 0) {
      d[i] = (2 * deltas[i - 1] * deltas[i]) / (deltas[i - 1] + deltas[i]);
    } else {
      d[i] = 0;
    }
  }

  const endpointSlope = (d0: number, d1: number): number => {
    const val = 1.5 * d0 - 0.5 * d1;
    if (val * d0 <= 0) return 0;
    if (d0 * d1 <= 0 && Math.abs(val) > 3 * Math.abs(d0)) return 3 * d0;
    return val;
  };
  d[0] = endpointSlope(deltas[0], deltas[1]);
  d[4] = endpointSlope(deltas[3], deltas[2]);

  const pts: Array<[number, number]> = [];
  for (let s = 0; s <= samples; s += 1) {
    const x = s / samples;
    const seg = Math.min(3, Math.floor(x / h));
    const t = Math.max(0, Math.min(1, (x - xs[seg]) / h));
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    const y = h00 * ys[seg] + h10 * h * d[seg] + h01 * ys[seg + 1] + h11 * h * d[seg + 1];
    pts.push([x, Math.max(0, Math.min(1, y))]);
  }
  return pts;
}

export function ToneCurveEditor({
  color,
  defaultColor,
  histogram,
  onChange,
}: ToneCurveEditorProps) {
  const [channel, setChannel] = useState<CurveChannel>("rgb");
  const [activeKnot, setActiveKnot] = useState<number | null>(null);
  const [draftCurve, setDraftCurve] = useState<ToneCurve | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const capturedElRef = useRef<SVGCircleElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    index: number;
    field: "curve" | "curve_red" | "curve_green" | "curve_blue";
    label: HistoryLabel;
    startY: number;
    didDrag: boolean;
    draft: ToneCurve;
    lastEmitted: ToneCurve;
  } | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const pendingEmitRef = useRef<{
    field: "curve" | "curve_red" | "curve_green" | "curve_blue";
    curve: ToneCurve;
    label: HistoryLabel;
  } | null>(null);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  function cancelPendingFrame() {
    if (rafIdRef.current !== null && typeof window !== "undefined") {
      window.cancelAnimationFrame(rafIdRef.current);
    }
    rafIdRef.current = null;
    pendingEmitRef.current = null;
  }

  useEffect(() => () => cancelPendingFrame(), []);

  const channelMeta = CHANNELS.find((item) => item.key === channel) ?? CHANNELS[0];
  const savedCurve = (color[channelMeta.field] ?? DEFAULT_CURVE) as ToneCurve;
  const defaultChannelCurve = (defaultColor[channelMeta.field] ?? DEFAULT_CURVE) as ToneCurve;
  const currentCurve = draftCurve ?? savedCurve;

  const isDirty = (meta: (typeof CHANNELS)[number]) => {
    const cur = (color[meta.field] ?? DEFAULT_CURVE) as ToneCurve;
    const def = (defaultColor[meta.field] ?? DEFAULT_CURVE) as ToneCurve;
    return cur.some((v, idx) => Math.abs(v - def[idx]) > 0.002);
  };

  const curvePath = useMemo(() => {
    const samples = evaluatePchipCurve(currentCurve, 64);
    return samples
      .map(([x, y], index) => {
        const px = (x * 200).toFixed(2);
        const py = ((1 - y) * 200).toFixed(2);
        return `${index === 0 ? "M" : "L"}${px},${py}`;
      })
      .join(" ");
  }, [currentCurve]);

  const histogramPath = useMemo(() => {
    if (!histogram || histogram.length < 4) return "";
    const maxVal = Math.max(1e-5, ...histogram);
    const step = 200 / (histogram.length - 1);
    const pts = histogram.map((val, i) => `${(i * step).toFixed(1)},${(200 - (val / maxVal) * 188).toFixed(1)}`);
    return `M0,200 L${pts.join(" L")} L200,200 Z`;
  }, [histogram]);

  function clientYToValue(clientY: number): number {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.height <= 0) return 0.5;
    const normY = 1 - (clientY - rect.top) / rect.height;
    return Math.round(Math.max(0, Math.min(1, normY)) * 1000) / 1000;
  }

  function handleKnotPointerDown(index: number, event: ReactPointerEvent<SVGCircleElement>) {
    if (event.button !== 0 || !event.isPrimary || dragRef.current) return;
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.focus?.();
    cancelPendingFrame();
    const initial = [...savedCurve] as ToneCurve;
    dragRef.current = {
      pointerId: event.pointerId,
      index,
      field: channelMeta.field,
      label: historyMessage("toneCurveEditor.curve", { label: channelMeta.label, KNOT_LABELS: knotLabels()[index] }),
      startY: event.clientY,
      didDrag: false,
      draft: initial,
      lastEmitted: initial,
    };
    setActiveKnot(index);
    setDraftCurve(initial);
    try {
      event.currentTarget.setPointerCapture?.(event.pointerId);
      capturedElRef.current = event.currentTarget;
    } catch {
      capturedElRef.current = null;
    }
  }

  function handleSvgPointerMove(event: ReactPointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    if (!drag.didDrag && Math.abs(event.clientY - drag.startY) < 2) return;
    drag.didDrag = true;
    const val = clientYToValue(event.clientY);
    const next = [...drag.draft] as ToneCurve;
    next[drag.index] = val;
    drag.draft = next;
    setDraftCurve(next);
    pendingEmitRef.current = { field: drag.field, curve: next, label: drag.label };
    if (rafIdRef.current === null && typeof window !== "undefined") {
      rafIdRef.current = window.requestAnimationFrame(() => {
        rafIdRef.current = null;
        const pending = pendingEmitRef.current;
        pendingEmitRef.current = null;
        const activeDrag = dragRef.current;
        if (!pending || !activeDrag) return;
        if (Math.abs(pending.curve[activeDrag.index] - activeDrag.lastEmitted[activeDrag.index]) <= 1e-4) return;
        activeDrag.lastEmitted = pending.curve;
        onChangeRef.current({ [pending.field]: pending.curve }, pending.label);
      });
    }
  }

  function releaseKnotCapture(pointerId?: number) {
    const capturedEl = capturedElRef.current;
    capturedElRef.current = null;
    if (pointerId === undefined || !capturedEl) return;
    try {
      if (capturedEl.hasPointerCapture?.(pointerId)) {
        capturedEl.releasePointerCapture(pointerId);
      }
    } catch {
      // Ignore already-released capture.
    }
  }

  function handleSvgPointerUp(event: ReactPointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    cancelPendingFrame();
    dragRef.current = null;
    setActiveKnot(null);
    setDraftCurve(null);
    releaseKnotCapture(event.pointerId);
    if (!drag.didDrag) return;
    const finalVal = clientYToValue(event.clientY);
    const next = [...drag.draft] as ToneCurve;
    next[drag.index] = finalVal;
    if (Math.abs(next[drag.index] - drag.lastEmitted[drag.index]) <= 1e-4) return;
    onChangeRef.current({ [drag.field]: next }, drag.label);
  }

  function handleSvgPointerCancel(event: ReactPointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    cancelPendingFrame();
    dragRef.current = null;
    setActiveKnot(null);
    setDraftCurve(null);
    releaseKnotCapture(event.pointerId);
  }

  function resetCurrentChannel() {
    cancelPendingFrame();
    dragRef.current = null;
    setDraftCurve(null);
    setActiveKnot(null);
    onChange({ [channelMeta.field]: [...defaultChannelCurve] as ToneCurve }, historyMessage("toneCurveEditor.resetCurve", { label: channelMeta.label }));
  }

  return (
    <div className="tone-curve-editor">
      <div className="tone-curve-head">
        <div className="tone-curve-channels" role="tablist" aria-label={tr("toneCurveEditor.rgbChannels")}>
          {CHANNELS.map((item) => (
            <button
              key={item.key}
              type="button"
              role="tab"
              aria-selected={channel === item.key}
              className={`curve-channel-btn ${channel === item.key ? "active" : ""} ${isDirty(item) ? "is-dirty" : ""}`}
              style={{ "--channel-color": item.stroke } as React.CSSProperties}
              onClick={() => {
                cancelPendingFrame();
                dragRef.current = null;
                setActiveKnot(null);
                setDraftCurve(null);
                setChannel(item.key);
              }}
            >
              <span className="curve-channel-dot" aria-hidden="true" />
              {item.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="link-btn curve-reset-btn"
          aria-label={tr("toneCurveEditor.resetCurve", { label: channelMeta.label })}
          title={tr("toneCurveEditor.resetChannelCurve", { label: channelMeta.label })}
          disabled={!isDirty(channelMeta)}
          onClick={resetCurrentChannel}
        >
          <RotateCcw size={12} aria-hidden="true" />
        </button>
      </div>

      <div className="tone-curve-canvas-wrap">
        <svg
          ref={svgRef}
          viewBox="0 0 200 200"
          className="tone-curve-svg"
          role="application"
          aria-label={tr("toneCurveEditor.toneCurveEditor", { label: channelMeta.label })}
          onPointerMove={handleSvgPointerMove}
          onPointerUp={handleSvgPointerUp}
          onPointerCancel={handleSvgPointerCancel}
          onLostPointerCapture={handleSvgPointerCancel}
        >
          {histogramPath && <path d={histogramPath} className="tone-curve-hist" />}
          <g className="tone-curve-grid" aria-hidden="true">
            <line x1="50" y1="0" x2="50" y2="200" />
            <line x1="100" y1="0" x2="100" y2="200" />
            <line x1="150" y1="0" x2="150" y2="200" />
            <line x1="0" y1="50" x2="200" y2="50" />
            <line x1="0" y1="100" x2="200" y2="100" />
            <line x1="0" y1="150" x2="200" y2="150" />
          </g>
          <line x1="0" y1="200" x2="200" y2="0" className="tone-curve-baseline" aria-hidden="true" />
          <path
            d={curvePath}
            fill="none"
            stroke={channelMeta.stroke}
            strokeWidth="2"
            strokeLinecap="round"
          />
          {KNOT_X.map((kx, index) => {
            const cx = kx * 200;
            const cy = (1 - currentCurve[index]) * 200;
            const isActive = activeKnot === index;
            return (
              <circle
                key={index}
                cx={cx}
                cy={cy}
                r={isActive ? 6.5 : 5}
                className={`tone-curve-knot ${isActive ? "active" : ""}`}
                fill={isActive ? "var(--pc-accent)" : "#14161a"}
                stroke={channelMeta.stroke}
                strokeWidth="2"
                role="slider"
                tabIndex={0}
                aria-label={tr("toneCurveEditor.curve2", { label: channelMeta.label, KNOT_LABELS: knotLabels()[index] })}
                aria-valuemin={0}
                aria-valuemax={1}
                aria-valuenow={Math.round(currentCurve[index] * 100) / 100}
                onPointerDown={(event) => handleKnotPointerDown(index, event)}
                onDoubleClick={(event) => {
                  event.stopPropagation();
                  if (Math.abs(savedCurve[index] - defaultChannelCurve[index]) <= 1e-4) return;
                  const next = [...savedCurve] as ToneCurve;
                  next[index] = defaultChannelCurve[index];
                  onChange({ [channelMeta.field]: next }, historyMessage("toneCurveEditor.reset", { label: channelMeta.label, KNOT_LABELS: knotLabels()[index] }));
                }}
                onKeyDown={(event) => {
                  const delta = event.key === "ArrowUp" ? 0.02 : event.key === "ArrowDown" ? -0.02 : 0;
                  if (!delta) return;
                  event.preventDefault();
                  const clamped = Math.round(Math.max(0, Math.min(1, savedCurve[index] + delta)) * 1000) / 1000;
                  if (Math.abs(clamped - savedCurve[index]) <= 1e-4) return;
                  const next = [...savedCurve] as ToneCurve;
                  next[index] = clamped;
                  onChange({ [channelMeta.field]: next }, historyMessage("toneCurveEditor.curve", { label: channelMeta.label, KNOT_LABELS: knotLabels()[index] }));
                }}
              />
            );
          })}
        </svg>
        <div className="tone-curve-readout tnum">
          {knotLabels().map((label, idx) => (
            <span key={label} className={activeKnot === idx ? "active" : ""}>
              <em>{label.slice(0, 1)}</em> {Math.round(currentCurve[idx] * 255)}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
